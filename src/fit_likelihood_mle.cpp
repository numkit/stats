// src/fit_likelihood_mle.cpp — Likelihood functions & maximum likelihood estimation (10 functions).

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

constexpr keel::f64 kDefaultAlpha = 0.05;
constexpr keel::f64 kBigPenalty = 1e100;

[[nodiscard]] Value makeRow2(keel::f64 a, keel::f64 b, keel::Allocator *mr)
{
    const keel::f64 vals[2] = {a, b};
    return fromRow<keel::f64>(keel::ArrayRef<keel::f64>(vals, 2u), mr);
}

[[nodiscard]] Value makeNanSquare(keel::usize dim, keel::Allocator *mr)
{
    Value av = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
    keel::fill_n(av.dataMut<keel::f64>(), dim * dim, keel::Limits<keel::f64>::quiet_nan());
    return av;
}

void checkCensFreqLen(const Value &censoring, const Value &freq, keel::usize n,
                      const char *fn)
{
    if (!censoring.isUnset() && !censoring.isEmpty() && censoring.numel() != n) {
        throw Error(keel::format("{}: censoring vector length must match data length.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:cens", fn));
    }
    if (!freq.isUnset() && !freq.isEmpty() && freq.numel() != n) {
        throw Error(keel::format("{}: frequency vector length must match data length.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:freq", fn));
    }
}

bool prepareCensFreq(const Value &censoring, const Value &freq, keel::ArenaTemp &scratch,
                     keel::Array<keel::u8> &censU8, keel::ArrayRef<keel::f64> &censRaw,
                     keel::ArrayRef<keel::f64> &freqRaw)
{
    const bool hasCens = !censoring.isUnset() && !censoring.isEmpty();
    const bool hasFreq = !freq.isUnset() && !freq.isEmpty();
    if (hasCens) {
        censRaw = coerce::viewDouble(censoring, scratch);
        if (!keel::all_of(censRaw, [](keel::f64 v) noexcept { return keel::is_finite(v); }))
            return false;
        censU8.resize(censRaw.size());
        keel::transform(censRaw,
                        [](keel::f64 v) noexcept -> keel::u8 { return (v != 0.0) ? 1u : 0u; },
                        censU8.as_mut_ref());
    }
    if (hasFreq) freqRaw = coerce::viewDouble(freq, scratch);
    return true;
}

void emitLikeNan(keel::MutArrayRef<Value> outs, keel::usize avarDim, keel::Allocator *mr)
{
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    if (!outs.empty()) outs[0] = Value::scalar(nan, mr);
    if (outs.size() >= 2u) {
        outs[1] = (avarDim <= 1u) ? Value::scalar(nan, mr) : makeNanSquare(avarDim, mr);
    }
}

void emitAvarSquare(keel::f64 nL, const keel::f64 *avar, bool ok, keel::usize dim,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
    if (outs.size() >= 2u) {
        if (!ok || !keel::is_finite(nL)) {
            outs[1] = makeNanSquare(dim, mr);
            return;
        }
        Value av = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
        keel::copy_n(avar, dim * dim, av.dataMut<keel::f64>());
        outs[1] = keel::move(av);
    }
}

[[nodiscard]] Value evalCustomLikeValue(PluginContext *ctx, const Value &customFh,
                                        const Value &data, const Value &censV,
                                        const Value &freqV, const char *kind,
                                        keel::ArrayRef<keel::f64> theta,
                                        keel::Allocator *mr)
{
    const keel::usize k = theta.size();
    Value pVec = Value::matrix(1u, k, ValueType::DOUBLE, mr);
    keel::copy_n(theta.data(), k, pVec.dataMut<keel::f64>());
    if (keel::StringRef(kind) == "nloglf") {
        try {
            const Value cargs4[4] = {pVec, data, censV, freqV};
            return detail::invokeCallbackScalar(
                ctx, customFh, keel::ArrayRef<Value>(cargs4, 4u), "mle", mr);
        } catch (...) {
            const Value cargs2[2] = {pVec, data};
            return detail::invokeCallbackScalar(
                ctx, customFh, keel::ArrayRef<Value>(cargs2, 2u), "mle", mr);
        }
    }
    try {
        keel::Array<Value> cargs(1u + k);
        cargs[0] = data;
        keel::Array<keel::usize> pIdx(k);
        keel::iota(pIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(pIdx.as_ref(), [&](keel::usize j) {
            cargs[1u + j] = Value::scalar(theta[j], mr);
        });
        return detail::invokeCallbackScalar(
            ctx, customFh, keel::ArrayRef<Value>(cargs.data(), cargs.size()), "mle", mr);
    } catch (...) {
        const Value cargs2[2] = {data, pVec};
        return detail::invokeCallbackScalar(
            ctx, customFh, keel::ArrayRef<Value>(cargs2, 2u), "mle", mr);
    }
}

void runCustomMle(const Value &data, const Value &startVal, const Value &lowerVal,
                  const Value &upperVal, const Value &censVal, const Value &freqVal,
                  const Value &customFh, const char *customKind, keel::f64 alpha,
                  PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (startVal.isUnset() || startVal.isEmpty() || startVal.numel() == 0u) {
        throw Error(keel::format("mle: custom '{}' requires a non-empty 'start' vector.", customKind),
                    0, 0, "mle", "", "numkit:mle:missingStart");
    }
    const keel::usize n = data.numel();
    const keel::usize k = startVal.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    const auto p0 = coerce::viewDouble(startVal, scratch);
    keel::Array<keel::f64> lb(k, -keel::Limits<keel::f64>::infinity(), scratch.allocator());
    keel::Array<keel::f64> ub(k,  keel::Limits<keel::f64>::infinity(), scratch.allocator());
    if (!lowerVal.isUnset() && !lowerVal.isEmpty()) {
        if (lowerVal.numel() == 1u) {
            keel::fill_n(lb.data(), k, lowerVal.toScalar());
        } else if (lowerVal.numel() == k) {
            keel::copy_n(coerce::viewDouble(lowerVal, scratch).data(), k, lb.data());
        } else {
            throw Error("mle: 'lowerbound' length must match 'start'.",
                        0, 0, "mle", "", "numkit:mle:badBounds");
        }
    }
    if (!upperVal.isUnset() && !upperVal.isEmpty()) {
        if (upperVal.numel() == 1u) {
            keel::fill_n(ub.data(), k, upperVal.toScalar());
        } else if (upperVal.numel() == k) {
            keel::copy_n(coerce::viewDouble(upperVal, scratch).data(), k, ub.data());
        } else {
            throw Error("mle: 'upperbound' length must match 'start'.",
                        0, 0, "mle", "", "numkit:mle:badBounds");
        }
    }

    Value censV;
    if (!censVal.isUnset() && !censVal.isEmpty()) {
        if (censVal.numel() != n)
            throw Error("mle: 'censoring' length must match data length.",
                        0, 0, "mle", "", "numkit:mle:badCens");
        censV = censVal;
    } else {
        censV = Value::matrix(data.dims().rows(), data.dims().cols(), ValueType::DOUBLE, mr);
        keel::fill_n(censV.dataMut<keel::f64>(), n, 0.0);
    }

    Value freqV;
    if (!freqVal.isUnset() && !freqVal.isEmpty()) {
        if (freqVal.numel() != n)
            throw Error("mle: 'frequency' length must match data length.",
                        0, 0, "mle", "", "numkit:mle:badFreq");
        freqV = freqVal;
    } else {
        freqV = Value::matrix(data.dims().rows(), data.dims().cols(), ValueType::DOUBLE, mr);
        keel::fill_n(freqV.dataMut<keel::f64>(), n, 1.0);
    }
    const auto fv = coerce::viewDouble(freqV, scratch);
    if (!keel::all_of(fv, [](keel::f64 w) noexcept { return w >= 0.0; }))
        throw Error("mle: 'frequency' values must be non-negative.",
                    0, 0, "mle", "", "numkit:mle:badFreq");

    keel::Array<keel::usize> pIdx(k, scratch.allocator());
    keel::iota(pIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> dIdx(n, scratch.allocator());
    keel::iota(dIdx.as_mut_ref(), keel::usize{0});
    const bool isNloglf = (keel::StringRef(customKind) == "nloglf");
    const bool isLogPdf = (keel::StringRef(customKind) == "logpdf");

    auto evalNll = [&](keel::ArrayRef<keel::f64> theta) -> keel::f64 {
        const bool inBounds = keel::all_of(pIdx.as_ref(), [&](keel::usize j) noexcept {
            return keel::is_finite(theta[j]) && theta[j] >= lb[j] && theta[j] <= ub[j];
        });
        if (!inBounds) return kBigPenalty;
        try {
            const Value res = evalCustomLikeValue(
                ctx, customFh, data, censV, freqV, customKind, theta, mr);
            if (isNloglf) {
                const keel::f64 v = res.toScalar();
                return keel::is_finite(v) ? v : kBigPenalty;
            }
            keel::ArenaTemp iterScratch = keel::get_scratch(mr);
            const auto vv = coerce::viewDouble(res, iterScratch);
            const bool singleVal = (vv.size() == 1u);
            if (!singleVal && vv.size() != n) return kBigPenalty;
            keel::f64 nll = 0.0;
            const bool ok = keel::all_of(dIdx.as_ref(), [&](keel::usize i) noexcept {
                const keel::f64 fi = fv[i];
                if (fi == 0.0) return true;
                const keel::f64 v = vv[singleVal ? 0u : i];
                if (isLogPdf) {
                    if (!keel::is_finite(v)) return false;
                    nll -= fi * v;
                } else {
                    if (!(v > 0.0) || !keel::is_finite(v)) return false;
                    nll -= fi * keel::log(v);
                }
                return true;
            });
            return (ok && keel::is_finite(nll)) ? nll : kBigPenalty;
        } catch (...) {
            return kBigPenalty;
        }
    };

    Value phat = Value::matrix(1u, k, ValueType::DOUBLE, mr);
    const bool needCi = (outs.size() >= 2u);
    Value pci = needCi ? Value::matrix(2u, k, ValueType::DOUBLE, mr) : Value();
    keel::MutMatRef<keel::f64> pciRef = needCi
        ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(pci.dataMut<keel::f64>(), 2u * k), 2u, k)
        : keel::MutMatRef<keel::f64>();

    const keel::Error err = stem::stats::mle_nelder_mead(
        p0, lb.as_ref(), ub.as_ref(), evalNll, alpha,
        keel::MutArrayRef<keel::f64>(phat.dataMut<keel::f64>(), k), pciRef, needCi,
        scratch.allocator());
    if (!err.is_ok()) {
        throw Error("mle: custom likelihood optimization failed.",
                    0, 0, "mle", "", "numkit:mle:optFailed");
    }
    if (!outs.empty()) outs[0] = keel::move(phat);
    if (needCi) outs[1] = keel::move(pci);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. normlike
// ---------------------------------------------------------------------------
void normlike(const Value &params, const Value &data, const Value &censoring,
              const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("normlike: params must have at least 2 numeric elements [mu, sigma].",
                    0, 0, "normlike", "", "numkit:normlike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 mu = pv[0];
    const keel::f64 sigma = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::usize n = xv.size();
    if (n > 0u && sigma > 0.0) checkCensFreqLen(censoring, freq, n, "normlike");

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::ArrayRef<keel::f64> cvRaw, fv;
    if (!prepareCensFreq(censoring, freq, scratch, cv, cvRaw, fv)) {
        emitLikeNan(outs, 2u, mr);
        return;
    }

    const keel::f64 nL = stem::stats::normlike(mu, sigma, xv, cv.as_ref(), fv);
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
    if (outs.size() >= 2u) {
        if (!keel::is_finite(nL) || (!cvRaw.empty() && cvRaw.size() != n) ||
            (!fv.empty() && fv.size() != n)) {
            outs[1] = makeNanSquare(2u, mr);
            return;
        }
        Value av = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
        stem::stats::normlike_fisher_avar(mu, sigma, xv, cvRaw, fv, av.dataMut<keel::f64>());
        outs[1] = keel::move(av);
    }
}

Value normlike(const Value &params, const Value &data, const Value &censoring,
               const Value &freq, keel::Allocator *mr)
{
    Value out;
    normlike(params, data, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 2. explike
// ---------------------------------------------------------------------------
void explike(const Value &params, const Value &data, const Value &censoring,
             const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() != 1u) {
        throw Error("explike: params must have 1 numeric element [mu].",
                    0, 0, "explike", "", "numkit:explike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 mu = coerce::viewDouble(params, scratch)[0];
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::usize n = xv.size();
    if (n > 0u && mu > 0.0) checkCensFreqLen(censoring, freq, n, "explike");

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::ArrayRef<keel::f64> cvRaw, fv;
    if (!prepareCensFreq(censoring, freq, scratch, cv, cvRaw, fv)) {
        emitLikeNan(outs, 1u, mr);
        return;
    }

    if (outs.size() >= 2u) {
        const auto res = stem::stats::explike_with_avar(mu, xv, cv.as_ref(), fv);
        if (!res.is_ok()) { emitLikeNan(outs, 1u, mr); return; }
        outs[0] = Value::scalar(res->nll, mr);
        outs[1] = Value::scalar(res->avar, mr);
        return;
    }
    if (!outs.empty()) {
        outs[0] = Value::scalar(stem::stats::explike(mu, xv, cv.as_ref(), fv), mr);
    }
}

Value explike(const Value &params, const Value &data, const Value &censoring,
              const Value &freq, keel::Allocator *mr)
{
    Value out;
    explike(params, data, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 3. lognlike
// ---------------------------------------------------------------------------
void lognlike(const Value &params, const Value &data, const Value &censoring,
              const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("lognlike: params must have at least 2 numeric elements [mu, sigma].",
                    0, 0, "lognlike", "", "numkit:lognlike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 mu = pv[0];
    const keel::f64 sigma = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::usize n = xv.size();
    if (n > 0u && sigma > 0.0) checkCensFreqLen(censoring, freq, n, "lognlike");

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::ArrayRef<keel::f64> cvRaw, fv;
    if (!prepareCensFreq(censoring, freq, scratch, cv, cvRaw, fv)) {
        emitLikeNan(outs, 2u, mr);
        return;
    }

    if (outs.size() >= 2u) {
        const auto res = stem::stats::lognlike_with_avar(mu, sigma, xv, cv.as_ref(), fv);
        if (!res.is_ok()) { emitLikeNan(outs, 2u, mr); return; }
        outs[0] = Value::scalar(res->nll, mr);
        Value av = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
        keel::copy_n(res->avar, 4u, av.dataMut<keel::f64>());
        outs[1] = keel::move(av);
        return;
    }
    if (!outs.empty()) {
        outs[0] = Value::scalar(stem::stats::lognlike(mu, sigma, xv, cv.as_ref(), fv), mr);
    }
}

Value lognlike(const Value &params, const Value &data, const Value &censoring,
               const Value &freq, keel::Allocator *mr)
{
    Value out;
    lognlike(params, data, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 4. gamlike
// ---------------------------------------------------------------------------
void gamlike(const Value &params, const Value &data, const Value &censoring,
             const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("gamlike: params must have at least 2 numeric elements [a, b].",
                    0, 0, "gamlike", "", "numkit:gamlike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 a = pv[0];
    const keel::f64 b = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::usize n = xv.size();
    if (n > 0u && a > 0.0 && b > 0.0) checkCensFreqLen(censoring, freq, n, "gamlike");

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::ArrayRef<keel::f64> cvRaw, fv;
    if (!prepareCensFreq(censoring, freq, scratch, cv, cvRaw, fv)) {
        emitLikeNan(outs, 2u, mr);
        return;
    }

    const keel::f64 nL = stem::stats::gamlike(a, b, xv, cv.as_ref(), fv);
    if (outs.size() >= 2u) {
        const auto res = stem::stats::gamlike_with_avar(a, b, xv, cv.as_ref(), fv);
        emitAvarSquare(nL, res.is_ok() ? res->avar : nullptr, res.is_ok(), 2u, outs, mr);
        return;
    }
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
}

Value gamlike(const Value &params, const Value &data, const Value &censoring,
              const Value &freq, keel::Allocator *mr)
{
    Value out;
    gamlike(params, data, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 5. betalike
// ---------------------------------------------------------------------------
void betalike(const Value &params, const Value &data, keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("betalike: params must have at least 2 numeric elements [a, b].",
                    0, 0, "betalike", "", "numkit:betalike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 a = pv[0];
    const keel::f64 b = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);

    const keel::f64 nL = stem::stats::betalike(a, b, xv);
    if (outs.size() >= 2u) {
        const auto res = stem::stats::betalike_with_avar(a, b, xv);
        emitAvarSquare(nL, res.is_ok() ? res->avar : nullptr, res.is_ok(), 2u, outs, mr);
        return;
    }
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
}

Value betalike(const Value &params, const Value &data, keel::Allocator *mr)
{
    Value out;
    betalike(params, data, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 6. wbllike
// ---------------------------------------------------------------------------
void wbllike(const Value &params, const Value &data, const Value &censoring,
             const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("wbllike: params must have at least 2 numeric elements [A, B].",
                    0, 0, "wbllike", "", "numkit:wbllike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 scale = pv[0];
    const keel::f64 shape = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::usize n = xv.size();
    if (n > 0u && scale > 0.0 && shape > 0.0) checkCensFreqLen(censoring, freq, n, "wbllike");

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::ArrayRef<keel::f64> cvRaw, fv;
    if (!prepareCensFreq(censoring, freq, scratch, cv, cvRaw, fv)) {
        emitLikeNan(outs, 2u, mr);
        return;
    }

    const keel::f64 nL = stem::stats::wbllike(scale, shape, xv, cv.as_ref(), fv);
    if (outs.size() >= 2u) {
        const auto res = stem::stats::wbllike_with_avar(scale, shape, xv, cv.as_ref(), fv);
        emitAvarSquare(nL, res.is_ok() ? res->avar : nullptr, res.is_ok(), 2u, outs, mr);
        return;
    }
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
}

Value wbllike(const Value &params, const Value &data, const Value &censoring,
              const Value &freq, keel::Allocator *mr)
{
    Value out;
    wbllike(params, data, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 7. evlike
// ---------------------------------------------------------------------------
void evlike(const Value &params, const Value &data, const Value &censoring,
            const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("evlike: params must have at least 2 numeric elements [mu, sigma].",
                    0, 0, "evlike", "", "numkit:evlike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 mu = pv[0];
    const keel::f64 sigma = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::usize n = xv.size();
    if (n > 0u && sigma > 0.0) checkCensFreqLen(censoring, freq, n, "evlike");

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::ArrayRef<keel::f64> cvRaw, fv;
    if (!prepareCensFreq(censoring, freq, scratch, cv, cvRaw, fv)) {
        emitLikeNan(outs, 2u, mr);
        return;
    }

    const keel::f64 nL = stem::stats::evlike(mu, sigma, xv, cv.as_ref(), fv);
    if (outs.size() >= 2u) {
        const auto res = stem::stats::evlike_with_avar(mu, sigma, xv, cv.as_ref(), fv);
        emitAvarSquare(nL, res.is_ok() ? res->avar : nullptr, res.is_ok(), 2u, outs, mr);
        return;
    }
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
}

Value evlike(const Value &params, const Value &data, const Value &censoring,
             const Value &freq, keel::Allocator *mr)
{
    Value out;
    evlike(params, data, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 8. gevlike
// ---------------------------------------------------------------------------
void gevlike(const Value &params, const Value &data, keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 3u) {
        throw Error("gevlike: params must have at least 3 numeric elements [k, sigma, mu].",
                    0, 0, "gevlike", "", "numkit:gevlike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 k = pv[0];
    const keel::f64 sigma = pv[1];
    const keel::f64 mu = pv[2];
    const auto xv = coerce::viewDouble(data, scratch);

    const keel::f64 nL = stem::stats::gevlike(k, sigma, mu, xv);
    if (outs.size() >= 2u) {
        const auto res = stem::stats::gevlike_with_avar(k, sigma, mu, xv);
        emitAvarSquare(nL, res.is_ok() ? res->avar : nullptr, res.is_ok(), 3u, outs, mr);
        return;
    }
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
}

Value gevlike(const Value &params, const Value &data, keel::Allocator *mr)
{
    Value out;
    gevlike(params, data, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 9. gplike
// ---------------------------------------------------------------------------
void gplike(const Value &params, const Value &data, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    if (!params.isNumeric() || params.numel() < 2u) {
        throw Error("gplike: params must have at least 2 numeric elements [k, sigma].",
                    0, 0, "gplike", "", "numkit:gplike:nargin");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(params, scratch);
    const keel::f64 k = pv[0];
    const keel::f64 sigma = pv[1];
    const auto xv = coerce::viewDouble(data, scratch);

    const keel::f64 nL = stem::stats::gplike(k, sigma, xv);
    if (outs.size() >= 2u) {
        const auto res = stem::stats::gplike_with_avar(k, sigma, xv);
        emitAvarSquare(nL, res.is_ok() ? res->avar : nullptr, res.is_ok(), 2u, outs, mr);
        return;
    }
    if (!outs.empty()) outs[0] = Value::scalar(nL, mr);
}

Value gplike(const Value &params, const Value &data, keel::Allocator *mr)
{
    Value out;
    gplike(params, data, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ---------------------------------------------------------------------------
// 10. mle
// ---------------------------------------------------------------------------
void mle(const Value &data, keel::ArrayRef<Value> opts, PluginContext *ctx,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize n = data.numel();
    if (n < 2u) {
        throw Error("mle: need at least 2 observations.",
                    0, 0, "mle", "", "numkit:mle:tooSmall");
    }

    Value distVal, alphaVal, pdfVal, logpdfVal, nloglfVal;
    Value startVal, lowerVal, upperVal, censVal, freqVal, optVal, ntrialsVal;
    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, "mle", 2u);
        parser.parse(
            argcheck::optValue(distVal, "distribution"),
            argcheck::optValue(alphaVal, "alpha"),
            argcheck::optValue(pdfVal, "pdf"),
            argcheck::optValue(logpdfVal, "logpdf"),
            argcheck::optValue(nloglfVal, "nloglf"),
            argcheck::optValue(startVal, "start"),
            argcheck::optValue(lowerVal, "lowerbound"),
            argcheck::optValue(upperVal, "upperbound"),
            argcheck::optValue(censVal, "censoring"),
            argcheck::optValue(freqVal, "frequency"),
            argcheck::optValue(ntrialsVal, "ntrials"),
            argcheck::optValue(optVal, "options"));
    }

    keel::f64 alpha = kDefaultAlpha;
    if (!alphaVal.isUnset() && !alphaVal.isEmpty()) {
        if (!alphaVal.isNumeric() || alphaVal.numel() != 1u)
            throw Error("mle: 'alpha' must be a scalar in (0, 1).",
                        0, 0, "mle", "", "numkit:mle:badOption");
        alpha = alphaVal.toScalar();
        if (!(alpha > 0.0 && alpha < 1.0))
            throw Error("mle: 'alpha' must be strictly between 0 and 1.",
                        0, 0, "mle", "", "numkit:mle:badOption");
    }

    auto checkHandle = [](const Value &v, const char *name) {
        if (!v.isUnset() && !v.isEmpty() && !v.isFuncHandle()) {
            throw Error(keel::format("mle: '{}' value must be a function handle.", name),
                        0, 0, "mle", "", "numkit:mle:badFuncHandle");
        }
    };
    checkHandle(pdfVal, "pdf");
    checkHandle(logpdfVal, "logpdf");
    checkHandle(nloglfVal, "nloglf");

    if (!nloglfVal.isUnset() && !nloglfVal.isEmpty()) {
        runCustomMle(data, startVal, lowerVal, upperVal, censVal, freqVal,
                     nloglfVal, "nloglf", alpha, ctx, outs, mr);
        return;
    }
    if (!logpdfVal.isUnset() && !logpdfVal.isEmpty()) {
        runCustomMle(data, startVal, lowerVal, upperVal, censVal, freqVal,
                     logpdfVal, "logpdf", alpha, ctx, outs, mr);
        return;
    }
    if (!pdfVal.isUnset() && !pdfVal.isEmpty()) {
        runCustomMle(data, startVal, lowerVal, upperVal, censVal, freqVal,
                     pdfVal, "pdf", alpha, ctx, outs, mr);
        return;
    }

    if (!distVal.isUnset() && !distVal.isEmpty() && !distVal.isText()) {
        throw Error("mle: 'distribution' must be a distribution-name string.",
                    0, 0, "mle", "", "numkit:mle:dist");
    }

    const bool hasCens = !censVal.isUnset() && !censVal.isEmpty();
    const bool hasFreq = !freqVal.isUnset() && !freqVal.isEmpty();
    if (hasCens && censVal.numel() != n)
        throw Error("mle: 'censoring' length must match data length.",
                    0, 0, "mle", "", "numkit:mle:badCens");
    if (hasFreq && freqVal.numel() != n)
        throw Error("mle: 'frequency' length must match data length.",
                    0, 0, "mle", "", "numkit:mle:badFreq");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(data, scratch);
    const keel::String rawDist = (!distVal.isUnset() && !distVal.isEmpty())
        ? distVal.toString() : keel::String::from("normal");
    keel::String low = rawDist.clone();
    low.to_ascii_lower_in_place();
    const Value alphaSc = Value::scalar(alpha, mr);

    if (low == "normal" || low == "norm") {
        Value normOuts[4];
        normfit(data, alphaSc, censVal, freqVal, optVal, keel::MutArrayRef<Value>(normOuts, 4u), mr);
        const keel::f64 muHat = normOuts[0].toScalar();
        const keel::f64 sigmaHat = (!hasCens && !hasFreq)
            ? stem::stats::stddev(xv, true)
            : normOuts[1].toScalar();
        if (!outs.empty()) outs[0] = makeRow2(muHat, sigmaHat, mr);
        if (outs.size() >= 2u) {
            Value pci = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
            keel::f64 *pd = pci.dataMut<keel::f64>();
            keel::ArenaTemp ciScratch = keel::get_scratch(mr);
            const auto muCi = coerce::viewDouble(normOuts[2], ciScratch);
            const auto sdCi = coerce::viewDouble(normOuts[3], ciScratch);
            pd[0] = muCi[0];
            pd[1] = muCi[1];
            pd[2] = sdCi[0];
            pd[3] = sdCi[1];
            outs[1] = keel::move(pci);
        }
        return;
    }

    if (low == "lognormal" || low == "logn") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; }))
            throw Error("mle: lognormal requires strictly positive data.",
                        0, 0, "mle", "", "numkit:mle:badData");
        Value lognOuts[2];
        lognfit(data, alphaSc, censVal, freqVal, optVal, keel::MutArrayRef<Value>(lognOuts, 2u), mr);
        if (!hasCens && !hasFreq) {
            keel::Array<keel::f64> lx(n, scratch.allocator());
            keel::transform(xv, [](keel::f64 v) noexcept { return keel::log(v); }, lx.as_mut_ref());
            const auto ph = coerce::viewDouble(lognOuts[0], scratch);
            if (!outs.empty()) outs[0] = makeRow2(ph[0], stem::stats::stddev(lx.as_ref(), true), mr);
        } else {
            if (!outs.empty()) outs[0] = keel::move(lognOuts[0]);
        }
        if (outs.size() >= 2u) outs[1] = keel::move(lognOuts[1]);
        return;
    }

    if (low == "exponential" || low == "exp") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v >= 0.0; }))
            throw Error("mle: exponential requires non-negative data.",
                        0, 0, "mle", "", "numkit:mle:badData");
        Value expOuts[2];
        expfit(data, alphaSc, censVal, freqVal, keel::MutArrayRef<Value>(expOuts, 2u), mr);
        if (!outs.empty()) outs[0] = keel::move(expOuts[0]);
        if (outs.size() >= 2u) outs[1] = keel::move(expOuts[1]);
        return;
    }

    if (low == "poisson" || low == "poiss") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v >= 0.0 && v == keel::floor(v); }))
            throw Error("mle: poisson requires non-negative integer data.",
                        0, 0, "mle", "", "numkit:mle:badData");
        Value poissOuts[2];
        poissfit(data, alphaSc, keel::MutArrayRef<Value>(poissOuts, 2u), mr);
        if (!outs.empty()) outs[0] = keel::move(poissOuts[0]);
        if (outs.size() >= 2u) outs[1] = keel::move(poissOuts[1]);
        return;
    }

    if (low == "binomial" || low == "bino") {
        if (ntrialsVal.isUnset() || ntrialsVal.isEmpty())
            throw Error("mle: binomial distribution requires 'NTrials'.",
                        0, 0, "mle", "", "numkit:mle:ntrials");
        const auto ntv = coerce::viewDouble(ntrialsVal, scratch);
        const bool scalarNt = (ntv.size() == 1u);
        if (!scalarNt && ntv.size() != n)
            throw Error("mle: 'NTrials' length must match data length.",
                        0, 0, "mle", "", "numkit:mle:ntrials");
        const auto fv = hasFreq ? coerce::viewDouble(freqVal, scratch) : keel::ArrayRef<keel::f64>{};
        keel::f64 sumX = 0.0, sumN = 0.0;
        bool badData = false;
        detail::eachIndex(n, scratch.allocator(), [&](keel::usize i) noexcept {
            const keel::f64 xi = xv[i], ni = scalarNt ? ntv[0] : ntv[i];
            const keel::f64 fi = hasFreq ? fv[i] : 1.0;
            if (!keel::is_finite(xi) || xi < 0.0 || xi != keel::floor(xi) ||
                !keel::is_finite(ni) || ni <= 0.0 || ni != keel::floor(ni) || xi > ni ||
                !keel::is_finite(fi) || fi < 0.0) {
                badData = true;
                return;
            }
            sumX += fi * xi;
            sumN += fi * ni;
        });
        if (badData)
            throw Error("mle: binomial data and NTrials must be valid counts.",
                        0, 0, "mle", "", "numkit:mle:badData");
        const auto res = stem::stats::binofit_scalar(sumX, sumN, alpha);
        if (!res.is_ok())
            throw Error("mle: binomial fit failed.", 0, 0, "mle", "", "numkit:mle:badData");
        if (!outs.empty()) outs[0] = Value::scalar(res->p1, mr);
        if (outs.size() >= 2u) {
            Value pci = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
            keel::f64 *pd = pci.dataMut<keel::f64>();
            pd[0] = res->ci_lo;
            pd[1] = res->ci_hi;
            outs[1] = keel::move(pci);
        }
        return;
    }

    throw Error(keel::format("mle: distribution '{}' not supported.", rawDist),
                0, 0, "mle", "", "numkit:mle:dist");
}

Value mle(const Value &data, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    mle(data, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
