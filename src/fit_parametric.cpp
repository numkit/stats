// src/fit_parametric.cpp — Parametric distribution fitting & fitdist (15 functions).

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
#include <keel/vmath.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

constexpr keel::f64 kDefaultAlpha = 0.05;

[[nodiscard]] keel::f64 parseAlphaOrDefault(const Value &v)
{
    if (v.isUnset() || v.isEmpty() || v.isText()) return kDefaultAlpha;
    return v.toScalar();
}

[[nodiscard]] Value makeColCI(keel::f64 lo, keel::f64 hi, keel::Allocator *mr)
{
    Value v = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
    keel::f64 *d = v.dataMut<keel::f64>();
    d[0] = lo;
    d[1] = hi;
    return v;
}

[[nodiscard]] Value makeRow2(keel::f64 p1, keel::f64 p2, keel::Allocator *mr)
{
    const keel::f64 vals[2] = {p1, p2};
    return fromRow<keel::f64>(keel::ArrayRef<keel::f64>(vals, 2u), mr);
}

[[nodiscard]] Value makeCi2x2(const stem::stats::Fit2Result &r, keel::Allocator *mr)
{
    Value out = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
    od[0] = r.ci1_lo;
    od[1] = r.ci1_hi;
    od[2] = r.ci2_lo;
    od[3] = r.ci2_hi;
    return out;
}

void extractCensStrict(const Value &censoring, const Value &freq, keel::usize n,
                       keel::StringRef fn, keel::StringRef censMsg, keel::StringRef freqMsg,
                       keel::ArenaTemp &scratch,
                       keel::Array<keel::u8> &censOut, keel::ArrayRef<keel::f64> &freqOut)
{
    if (!censoring.isUnset() && !censoring.isEmpty()) {
        if (censoring.numel() != n)
            throw Error(censMsg, 0, 0, fn, "", keel::format("numkit:{}:censLen", fn));
        const auto cv = coerce::viewDouble(censoring, scratch);
        censOut.resize(n);
        keel::transform(cv,
                        [](keel::f64 v) noexcept -> keel::u8 { return (v != 0.0) ? 1u : 0u; },
                        censOut.as_mut_ref());
    }
    if (!freq.isUnset() && !freq.isEmpty()) {
        if (freq.numel() != n)
            throw Error(freqMsg, 0, 0, fn, "", keel::format("numkit:{}:freqLen", fn));
        freqOut = coerce::viewDouble(freq, scratch);
        if (!keel::all_of(freqOut, [](keel::f64 w) noexcept { return w >= 0.0; }))
            throw Error(keel::format("{}: freq must be non-negative.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:freqNeg", fn));
    }
}

bool extractCensSoft(const Value &censoring, keel::ArenaTemp &scratch, keel::Array<keel::u8> &out,
                     bool requireFinite, keel::f64 threshold)
{
    if (censoring.isUnset() || censoring.isEmpty()) return true;
    const auto cv = coerce::viewDouble(censoring, scratch);
    if (requireFinite && !keel::all_of(cv, [](keel::f64 v) noexcept { return keel::is_finite(v); }))
        return false;
    out.resize(cv.size());
    keel::transform(cv,
                    [threshold](keel::f64 v) noexcept -> keel::u8 { return (v > threshold) ? 1u : 0u; },
                    out.as_mut_ref());
    return true;
}

void emitFit2(const stem::stats::Fit2Result &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!outs.empty()) outs[0] = makeRow2(r.p1, r.p2, mr);
    if (outs.size() >= 2u) outs[1] = makeCi2x2(r, mr);
}

void emitFit1(const stem::stats::Fit1Result &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!outs.empty()) outs[0] = Value::scalar(r.p1, mr);
    if (outs.size() >= 2u) outs[1] = makeColCI(r.ci_lo, r.ci_hi, mr);
}

void emitFit1Nan(keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    if (!outs.empty()) outs[0] = Value::scalar(nan, mr);
    if (outs.size() >= 2u) outs[1] = makeColCI(nan, nan, mr);
}

Value gatherColMask(keel::ArrayRef<keel::f64> src, keel::ArrayRef<keel::f64> grp,
                    keel::f64 target, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> tmp(scratch.allocator());
    detail::eachIndex(src.size(), scratch.allocator(), [&](keel::usize i) {
        if (grp[i] == target) tmp.push_back(src[i]);
    });
    return fromCol<keel::f64>(tmp.as_ref(), mr);
}

} // namespace

void normfit(const Value &x, const Value &alpha, const Value &censoring,
             const Value &freq, const Value &options,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    auto emitFail = [&]() {
        if (outs.size() >= 1u) outs[0] = Value::scalar(nan, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(nan, mr);
        if (outs.size() >= 3u) outs[2] = makeColCI(nan, nan, mr);
        if (outs.size() >= 4u) outs[3] = makeColCI(nan, nan, mr);
    };

    const keel::usize n = x.numel();
    const bool hasCens = !censoring.isUnset() && !censoring.isEmpty();
    const bool hasFreq = !freq.isUnset() && !freq.isEmpty();
    if ((hasCens && censoring.numel() != n) || (hasFreq && freq.numel() != n))
        throw Error("normfit: censoring or frequency length must match data length.",
                    0, 0, "normfit", "", "numkit:normfit:censFreqLen");
    if (n == 0u) {
        emitFail();
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::Array<keel::u8> cv(scratch.allocator());
    keel::discard(extractCensSoft(censoring, scratch, cv, false, 0.5));
    const keel::ArrayRef<keel::f64> fv = hasFreq ? coerce::viewDouble(freq, scratch) : keel::ArrayRef<keel::f64>{};
    const keel::f64 alphaVal = parseAlphaOrDefault(alpha);

    if (x.dims().ndims() == 2u && x.dims().rows() > 1u && x.dims().cols() > 1u) {
        const keel::usize r = x.dims().rows(), c = x.dims().cols();
        Value mOut = Value::matrix(1u, c, ValueType::DOUBLE, mr);
        Value sOut = Value::matrix(1u, c, ValueType::DOUBLE, mr);
        Value mCi = Value::matrix(2u, c, ValueType::DOUBLE, mr);
        Value sCi = Value::matrix(2u, c, ValueType::DOUBLE, mr);
        keel::f64 *md = mOut.dataMut<keel::f64>(), *sd = sOut.dataMut<keel::f64>();
        keel::f64 *mcd = mCi.dataMut<keel::f64>(), *scd = sCi.dataMut<keel::f64>();
        detail::eachIndex(c, scratch.allocator(), [&](keel::usize j) {
            const auto cSub = cv.empty() ? keel::ArrayRef<keel::u8>{} : cv.as_ref().slice(j * r, r);
            const auto fSub = fv.empty() ? keel::ArrayRef<keel::f64>{} : fv.slice(j * r, r);
            const auto res = stem::stats::normfit(xv.slice(j * r, r), cSub, fSub, alphaVal);
            md[j] = res.is_ok() ? res->p1 : nan;
            sd[j] = res.is_ok() ? res->p2 : nan;
            mcd[2u * j] = res.is_ok() ? res->ci1_lo : nan;
            mcd[2u * j + 1u] = res.is_ok() ? res->ci1_hi : nan;
            scd[2u * j] = res.is_ok() ? res->ci2_lo : nan;
            scd[2u * j + 1u] = res.is_ok() ? res->ci2_hi : nan;
        });
        if (outs.size() >= 1u) outs[0] = keel::move(mOut);
        if (outs.size() >= 2u) outs[1] = keel::move(sOut);
        if (outs.size() >= 3u) outs[2] = keel::move(mCi);
        if (outs.size() >= 4u) outs[3] = keel::move(sCi);
        return;
    }

    const auto res = stem::stats::normfit(xv, cv.as_ref(), fv, alphaVal);
    if (!res.is_ok()) {
        emitFail();
        return;
    }
    if (outs.size() >= 1u) outs[0] = Value::scalar(res->p1, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(res->p2, mr);
    if (outs.size() >= 3u) outs[2] = makeColCI(res->ci1_lo, res->ci1_hi, mr);
    if (outs.size() >= 4u) outs[3] = makeColCI(res->ci2_lo, res->ci2_hi, mr);
}

Value normfit(const Value &x, const Value &alpha, const Value &censoring,
              const Value &freq, const Value &options, keel::Allocator *mr)
{
    Value out;
    normfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void poissfit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::poissfit(coerce::viewDouble(x, scratch), parseAlphaOrDefault(alpha));
    if (!res.is_ok()) { emitFit1Nan(outs, mr); return; }
    emitFit1(*res, outs, mr);
}

Value poissfit(const Value &x, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    poissfit(x, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void expfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const bool hasCens = !censoring.isUnset() && !censoring.isEmpty();
    const bool hasFreq = !freq.isUnset() && !freq.isEmpty();
    if ((hasCens && censoring.numel() != n) || (hasFreq && freq.numel() != n))
        throw Error("expfit: censoring or frequency length must match data length.",
                    0, 0, "expfit", "", "numkit:expfit:censFreqLen");
    if (n == 0u) {
        emitFit1Nan(outs, mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> cv(scratch.allocator());
    if (!extractCensSoft(censoring, scratch, cv, true, 0.0)) {
        emitFit1Nan(outs, mr);
        return;
    }
    const auto xv = coerce::viewDouble(x, scratch);
    const keel::ArrayRef<keel::f64> fv = hasFreq ? coerce::viewDouble(freq, scratch) : keel::ArrayRef<keel::f64>{};
    const keel::f64 alphaVal = parseAlphaOrDefault(alpha);

    if (x.dims().ndims() == 2u && x.dims().rows() > 1u && x.dims().cols() > 1u) {
        const keel::usize r = x.dims().rows(), c = x.dims().cols();
        const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
        Value muOut = Value::matrix(1u, c, ValueType::DOUBLE, mr);
        Value ciOut = Value::matrix(2u, c, ValueType::DOUBLE, mr);
        keel::f64 *md = muOut.dataMut<keel::f64>(), *cd = ciOut.dataMut<keel::f64>();
        detail::eachIndex(c, scratch.allocator(), [&](keel::usize j) {
            const auto cSub = cv.empty() ? keel::ArrayRef<keel::u8>{} : cv.as_ref().slice(j * r, r);
            const auto fSub = fv.empty() ? keel::ArrayRef<keel::f64>{} : fv.slice(j * r, r);
            const auto res = stem::stats::expfit(xv.slice(j * r, r), cSub, fSub, alphaVal);
            md[j] = res.is_ok() ? res->p1 : nan;
            cd[2u * j] = res.is_ok() ? res->ci_lo : nan;
            cd[2u * j + 1u] = res.is_ok() ? res->ci_hi : nan;
        });
        if (!outs.empty()) outs[0] = keel::move(muOut);
        if (outs.size() >= 2u) outs[1] = keel::move(ciOut);
        return;
    }

    const auto res = stem::stats::expfit(xv, cv.as_ref(), fv, alphaVal);
    if (!res.is_ok()) { emitFit1Nan(outs, mr); return; }
    emitFit1(*res, outs, mr);
}

Value expfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
             keel::Allocator *mr)
{
    Value out;
    expfit(x, alpha, censoring, freq, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void unifit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 alphaVal = parseAlphaOrDefault(alpha);
    if (x.dims().ndims() == 2u && x.dims().rows() > 1u && x.dims().cols() > 1u) {
        const keel::usize r = x.dims().rows(), c = x.dims().cols();
        const auto xv = coerce::viewDouble(x, scratch);
        Value aOut = Value::matrix(1u, c, ValueType::DOUBLE, mr);
        Value bOut = Value::matrix(1u, c, ValueType::DOUBLE, mr);
        Value aCi = Value::matrix(2u, c, ValueType::DOUBLE, mr);
        Value bCi = Value::matrix(2u, c, ValueType::DOUBLE, mr);
        keel::f64 *ad = aOut.dataMut<keel::f64>(), *bd = bOut.dataMut<keel::f64>();
        keel::f64 *acd = aCi.dataMut<keel::f64>(), *bcd = bCi.dataMut<keel::f64>();
        detail::eachIndex(c, scratch.allocator(), [&](keel::usize j) {
            const auto res = stem::stats::unifit(xv.slice(j * r, r), alphaVal);
            ad[j] = res.is_ok() ? res->p1 : nan;
            bd[j] = res.is_ok() ? res->p2 : nan;
            acd[2u * j] = res.is_ok() ? res->ci1_lo : nan;
            acd[2u * j + 1u] = res.is_ok() ? res->ci1_hi : nan;
            bcd[2u * j] = res.is_ok() ? res->ci2_lo : nan;
            bcd[2u * j + 1u] = res.is_ok() ? res->ci2_hi : nan;
        });
        if (outs.size() >= 1u) outs[0] = keel::move(aOut);
        if (outs.size() >= 2u) outs[1] = keel::move(bOut);
        if (outs.size() >= 3u) outs[2] = keel::move(aCi);
        if (outs.size() >= 4u) outs[3] = keel::move(bCi);
        return;
    }

    const auto res = stem::stats::unifit(coerce::viewDouble(x, scratch), alphaVal);
    if (!res.is_ok()) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(nan, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(nan, mr);
        if (outs.size() >= 3u) outs[2] = makeColCI(nan, nan, mr);
        if (outs.size() >= 4u) outs[3] = makeColCI(nan, nan, mr);
        return;
    }
    if (outs.size() >= 1u) outs[0] = Value::scalar(res->p1, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(res->p2, mr);
    if (outs.size() >= 3u) outs[2] = makeColCI(res->ci1_lo, res->ci1_hi, mr);
    if (outs.size() >= 4u) outs[3] = makeColCI(res->ci2_lo, res->ci2_hi, mr);
}

Value unifit(const Value &x, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    unifit(x, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void lognfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
             const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    auto emitFail = [&]() {
        if (outs.size() >= 1u) outs[0] = makeRow2(nan, nan, mr);
        if (outs.size() >= 2u) outs[1] = makeCi2x2({nan, nan, nan, nan, nan, nan}, mr);
    };

    const keel::usize n = x.numel();
    const bool hasCens = !censoring.isUnset() && !censoring.isEmpty();
    const bool hasFreq = !freq.isUnset() && !freq.isEmpty();
    if ((hasCens && censoring.numel() != n) || (hasFreq && freq.numel() != n))
        throw Error("lognfit: censoring or frequency length must match data length.",
                    0, 0, "lognfit", "", "numkit:lognfit:censFreqLen");
    if (n < 2u) {
        emitFail();
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; }))
        throw Error("lognfit: all data values must be positive.",
                    0, 0, "lognfit", "", "numkit:lognfit:notPositive");
    keel::Array<keel::f64> logX(n, 0.0, scratch.allocator());
    keel::vmath::log(xv, logX.as_mut_ref());

    keel::Array<keel::u8> cv(scratch.allocator());
    keel::discard(extractCensSoft(censoring, scratch, cv, false, 0.5));
    const keel::ArrayRef<keel::f64> fv = hasFreq ? coerce::viewDouble(freq, scratch) : keel::ArrayRef<keel::f64>{};
    const auto res = stem::stats::normfit(logX.as_ref(), cv.as_ref(), fv, parseAlphaOrDefault(alpha));
    if (!res.is_ok()) {
        emitFail();
        return;
    }
    emitFit2(*res, outs, mr);
}

Value lognfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
              const Value &options, keel::Allocator *mr)
{
    Value out;
    lognfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void gamfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
            const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const keel::usize n = xv.size();
    if (n < 2u)
        throw Error("gamfit: need at least 2 observations.", 0, 0, "gamfit", "", "numkit:gamfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; }))
        throw Error("gamfit: all observations must be positive.", 0, 0, "gamfit", "", "numkit:gamfit:notPositive");

    keel::Array<keel::u8> cens(scratch.allocator());
    keel::ArrayRef<keel::f64> wf;
    extractCensStrict(censoring, freq, n, "gamfit",
                      "gamfit: censoring length mismatch.", "gamfit: freq length mismatch.",
                      scratch, cens, wf);
    const auto res = stem::stats::gamfit(xv, cens.as_ref(), wf, parseAlphaOrDefault(alpha), outs.size() >= 2u);
    if (!res.is_ok())
        throw Error("gamfit: need at least 2 uncensored observations.",
                    0, 0, "gamfit", "", "numkit:gamfit:tooFewUncens");
    emitFit2(*res, outs, mr);
}

Value gamfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
             const Value &options, keel::Allocator *mr)
{
    Value out;
    gamfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void wblfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
            const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const keel::usize n = xv.size();
    if (n < 2u)
        throw Error("wblfit: need at least 2 observations.", 0, 0, "wblfit", "", "numkit:wblfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; }))
        throw Error("wblfit: all observations must be positive.", 0, 0, "wblfit", "", "numkit:wblfit:notPositive");

    keel::Array<keel::u8> cens(scratch.allocator());
    keel::ArrayRef<keel::f64> wf;
    extractCensStrict(censoring, freq, n, "wblfit",
                      "wblfit: censoring length mismatch.", "wblfit: freq length mismatch.",
                      scratch, cens, wf);
    const auto res = stem::stats::wblfit(xv, cens.as_ref(), wf, parseAlphaOrDefault(alpha),
                                         outs.size() >= 2u, scratch.allocator());
    emitFit2(res.value_or(stem::stats::Fit2Result{}), outs, mr);
}

Value wblfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
             const Value &options, keel::Allocator *mr)
{
    Value out;
    wblfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void betafit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (xv.size() < 2u)
        throw Error("betafit: need at least 2 observations.", 0, 0, "betafit", "", "numkit:betafit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0 && v < 1.0; }))
        throw Error("betafit: all observations must be in (0, 1).", 0, 0, "betafit", "", "numkit:betafit:outOfRange");

    const auto res = stem::stats::betafit(xv, parseAlphaOrDefault(alpha), outs.size() >= 2u);
    emitFit2(res.value_or(stem::stats::Fit2Result{}), outs, mr);
}

Value betafit(const Value &x, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    betafit(x, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void nbinfit(const Value &x, const Value &alpha, const Value &options,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (xv.size() < 2u)
        throw Error("nbinfit: need at least 2 observations.", 0, 0, "nbinfit", "", "numkit:nbinfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept {
            return v >= 0.0 && keel::abs(v - keel::round(v)) <= 1e-9;
        }))
        throw Error("nbinfit: observations must be non-negative integers.",
                    0, 0, "nbinfit", "", "numkit:nbinfit:notInteger");

    const auto res = stem::stats::nbinfit(xv, parseAlphaOrDefault(alpha), outs.size() >= 2u);
    if (res.is_err() && res.error().code == keel::ErrorCode::Singular)
        throw Error("nbinfit: sample is under-dispersed (var <= mean); MLE undefined for negative binomial.",
                    0, 0, "nbinfit", "", "numkit:nbinfit:underDispersed");
    emitFit2(res.value_or(stem::stats::Fit2Result{}), outs, mr);
}

Value nbinfit(const Value &x, const Value &alpha, const Value &options, keel::Allocator *mr)
{
    Value out;
    nbinfit(x, alpha, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void evfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
           const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const keel::usize n = xv.size();
    if (n < 2u)
        throw Error("evfit: need at least 2 observations.", 0, 0, "evfit", "", "numkit:evfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return keel::is_finite(v); }))
        throw Error("evfit: observations must be finite.", 0, 0, "evfit", "", "numkit:evfit:notFinite");

    keel::Array<keel::u8> cens(scratch.allocator());
    keel::ArrayRef<keel::f64> wf;
    extractCensStrict(censoring, freq, n, "evfit",
                      "evfit: censoring must match data length.", "evfit: freq must match data length.",
                      scratch, cens, wf);
    const auto res = stem::stats::evfit(xv, cens.as_ref(), wf, parseAlphaOrDefault(alpha), outs.size() >= 2u);
    if (res.is_err()) {
        if (res.error().code == keel::ErrorCode::Singular)
            throw Error("evfit: zero variance (data constant).", 0, 0, "evfit", "", "numkit:evfit:zeroVariance");
        throw Error("evfit: need at least 2 uncensored observations.",
                    0, 0, "evfit", "", "numkit:evfit:tooFewUncens");
    }
    emitFit2(*res, outs, mr);
}

Value evfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq,
            const Value &options, keel::Allocator *mr)
{
    Value out;
    evfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void gpfit(const Value &x, const Value &alpha, const Value &options,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (xv.size() < 2u)
        throw Error("gpfit: need at least 2 observations.", 0, 0, "gpfit", "", "numkit:gpfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return keel::is_finite(v) && v >= 0.0; }))
        throw Error("gpfit: observations must be finite and >= 0 (threshold theta = 0 assumed).",
                    0, 0, "gpfit", "", "numkit:gpfit:invalidData");

    const auto res = stem::stats::gpfit(xv, parseAlphaOrDefault(alpha), outs.size() >= 2u, scratch.allocator());
    emitFit2(res.value_or(stem::stats::Fit2Result{}), outs, mr);
}

Value gpfit(const Value &x, const Value &alpha, const Value &options, keel::Allocator *mr)
{
    Value out;
    gpfit(x, alpha, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void gevfit(const Value &x, const Value &alpha, const Value &options,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(options);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (xv.size() < 3u)
        throw Error("gevfit: need at least 3 observations.", 0, 0, "gevfit", "", "numkit:gevfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return keel::is_finite(v); }))
        throw Error("gevfit: observations must be finite.", 0, 0, "gevfit", "", "numkit:gevfit:notFinite");

    const auto res = stem::stats::gevfit(xv, parseAlphaOrDefault(alpha), outs.size() >= 2u, scratch.allocator());
    const auto r = res.value_or(stem::stats::Fit3Result{});
    if (!outs.empty()) {
        const keel::f64 vals[3] = {r.p1, r.p2, r.p3};
        outs[0] = fromRow<keel::f64>(keel::ArrayRef<keel::f64>(vals, 3u), mr);
    }
    if (outs.size() >= 2u) {
        Value pci = Value::matrix(2u, 3u, ValueType::DOUBLE, mr);
        keel::f64 *od = pci.dataMut<keel::f64>();
        od[0] = r.ci1_lo; od[1] = r.ci1_hi;
        od[2] = r.ci2_lo; od[3] = r.ci2_hi;
        od[4] = r.ci3_lo; od[5] = r.ci3_hi;
        outs[1] = keel::move(pci);
    }
}

Value gevfit(const Value &x, const Value &alpha, const Value &options, keel::Allocator *mr)
{
    Value out;
    gevfit(x, alpha, options, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void binofit(const Value &x, const Value &n, const Value &alpha,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize nx = x.numel();
    const keel::usize nn = n.numel();
    const bool scalarN = (nn == 1u);
    const bool scalarX = (nx == 1u);
    if (!scalarN && !scalarX && nn != nx)
        throw Error("binofit: x and n must be the same length.", 0, 0, "binofit", "", "numkit:binofit:size");

    const keel::f64 alphaVal = parseAlphaOrDefault(alpha);
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    const keel::usize len = keel::max(nx, nn);
    const Dims phatDims = (scalarX && nn > 1u) ? n.dims() : x.dims();
    Value phat = Value::forDimsUninit(phatDims, ValueType::DOUBLE, mr);
    Value pci = (outs.size() >= 2u) ? Value::matrix(len, 2u, ValueType::DOUBLE, mr) : Value();
    keel::f64 *pd = phat.dataMut<keel::f64>();
    keel::f64 *cd = (outs.size() >= 2u) ? pci.dataMut<keel::f64>() : nullptr;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const auto nv = coerce::viewDouble(n, scratch);
    detail::eachIndex(len, scratch.allocator(), [&](keel::usize i) {
        const keel::f64 xi = scalarX ? xv[0] : xv[i];
        const keel::f64 ni = scalarN ? nv[0] : nv[i];
        const auto res = stem::stats::binofit_scalar(xi, ni, alphaVal);
        if (res.is_ok()) {
            pd[i] = res->p1;
            if (cd) { cd[i] = res->ci_lo; cd[i + len] = res->ci_hi; }
        } else {
            pd[i] = nan;
            if (cd) { cd[i] = nan; cd[i + len] = nan; }
        }
    });

    if (!outs.empty()) outs[0] = (len == 1u) ? Value::scalar(pd[0], mr) : keel::move(phat);
    if (outs.size() >= 2u) outs[1] = keel::move(pci);
}

Value binofit(const Value &x, const Value &n, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    binofit(x, n, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void raylfit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::raylfit(coerce::viewDouble(x, scratch), parseAlphaOrDefault(alpha));
    if (!res.is_ok()) { emitFit1Nan(outs, mr); return; }
    emitFit1(*res, outs, mr);
}

Value raylfit(const Value &x, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    raylfit(x, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

namespace {

Value fitdistSingle(const Value &x, const keel::String &raw, const keel::String &low,
                    const Value &censVal, const Value &freqVal, const Value &optVal,
                    keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const auto xv = coerce::viewDouble(x, scratch);
    if (low == "normal" || low == "norm") {
        Value normOuts[2];
        normfit(x, Value(), censVal, freqVal, optVal, keel::MutArrayRef<Value>(normOuts, 2u), mr);
        const keel::StringRef names[2] = {"mu", "sigma"};
        return detail::makeProbDistObject("prob.NormalDistribution", "Normal", names,
                                          makeRow2(normOuts[0].toScalar(), normOuts[1].toScalar(), mr), n, mr);
    }
    if (low == "exponential" || low == "exp") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v >= 0.0; }))
            throw Error("fitdist: exponential requires non-negative data.", 0, 0, "fitdist", "", "numkit:fitdist:badData");
        const keel::StringRef names[1] = {"mu"};
        return detail::makeProbDistObject("prob.ExponentialDistribution", "Exponential", names,
                                          Value::scalar(expfit(x, Value(), censVal, freqVal, mr).toScalar(), mr), n, mr);
    }
    if (low == "poisson" || low == "poiss") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v >= 0.0 && v == keel::floor(v); }))
            throw Error("fitdist: poisson requires non-negative integer data.", 0, 0, "fitdist", "", "numkit:fitdist:badData");
        const keel::StringRef names[1] = {"lambda"};
        return detail::makeProbDistObject("prob.PoissonDistribution", "Poisson", names,
                                          Value::scalar(poissfit(x, Value(), mr).toScalar(), mr), n, mr);
    }
    if (low == "lognormal" || low == "logn") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; }))
            throw Error("fitdist: lognormal requires strictly positive data.", 0, 0, "fitdist", "", "numkit:fitdist:badData");
        const keel::StringRef names[2] = {"mu", "sigma"};
        return detail::makeProbDistObject("prob.LognormalDistribution", "Lognormal", names,
                                          lognfit(x, Value(), censVal, freqVal, optVal, mr), n, mr);
    }
    if (low == "gamma" || low == "gam") {
        const keel::StringRef names[2] = {"a", "b"};
        return detail::makeProbDistObject("prob.GammaDistribution", "Gamma", names,
                                          gamfit(x, Value(), censVal, freqVal, optVal, mr), n, mr);
    }
    if (low == "weibull" || low == "wbl") {
        const keel::StringRef names[2] = {"a", "b"};
        return detail::makeProbDistObject("prob.WeibullDistribution", "Weibull", names,
                                          wblfit(x, Value(), censVal, freqVal, optVal, mr), n, mr);
    }
    if (low == "beta") {
        const keel::StringRef names[2] = {"a", "b"};
        return detail::makeProbDistObject("prob.BetaDistribution", "Beta", names,
                                          betafit(x, Value(), mr), n, mr);
    }
    if (low == "rayleigh" || low == "rayl") {
        const keel::StringRef names[1] = {"b"};
        return detail::makeProbDistObject("prob.RayleighDistribution", "Rayleigh", names,
                                          Value::scalar(raylfit(x, Value(), mr).toScalar(), mr), n, mr);
    }
    if (low == "extremevalue" || low == "extreme value" || low == "ev") {
        const keel::StringRef names[2] = {"mu", "sigma"};
        return detail::makeProbDistObject("prob.ExtremeValueDistribution", "ExtremeValue", names,
                                          evfit(x, Value(), censVal, freqVal, optVal, mr), n, mr);
    }
    if (low == "generalizedextremevalue" || low == "generalized extreme value" || low == "gev") {
        const keel::StringRef names[3] = {"k", "sigma", "mu"};
        return detail::makeProbDistObject("prob.GeneralizedExtremeValueDistribution", "GeneralizedExtremeValue",
                                          names, gevfit(x, Value(), optVal, mr), n, mr);
    }
    if (low == "generalizedpareto" || low == "generalized pareto" || low == "gp") {
        const keel::StringRef names[2] = {"k", "sigma"};
        return detail::makeProbDistObject("prob.GeneralizedParetoDistribution", "GeneralizedPareto",
                                          names, gpfit(x, Value(), optVal, mr), n, mr);
    }
    if (low == "negativebinomial" || low == "negative binomial" || low == "nbin") {
        const keel::StringRef names[2] = {"R", "p"};
        return detail::makeProbDistObject("prob.NegativeBinomialDistribution", "NegativeBinomial",
                                          names, nbinfit(x, Value(), optVal, mr), n, mr);
    }
    throw Error(keel::format("fitdist: distribution '{}' not supported.", raw),
                0, 0, "fitdist", "", "numkit:fitdist:dist");
}

} // namespace

Value fitdist(const Value &x, const Value &distname, const Value &censoring,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isUnset()) {
        static constexpr keel::StringRef kDistNames[] = {
            "Beta", "Binomial", "BirnbaumSaunders", "Burr", "Exponential",
            "ExtremeValue", "Gamma", "GeneralizedExtremeValue",
            "GeneralizedPareto", "HalfNormal", "InverseGaussian", "Logistic",
            "Loglogistic", "Lognormal", "Nakagami", "NegativeBinomial",
            "Normal", "Poisson", "Rayleigh", "Rician", "Stable",
            "tLocationScale", "Weibull"
        };
        constexpr keel::usize nDists = sizeof(kDistNames) / sizeof(kDistNames[0]);
        Value cell = cells::create(nDists, 1u, mr);
        detail::eachIndex(nDists, nullptr, [&](keel::usize i) {
            cells::atMut(cell, i) = Value::fromString(kDistNames[i], mr);
        });
        return cell;
    }

    if (distname.isUnset() || distname.isEmpty())
        throw Error("fitdist: distribution name is required.", 0, 0, "fitdist", "", "numkit:fitdist:nargin");
    if (!distname.isText())
        throw Error("fitdist: 2nd argument must be a distribution-name string.",
                    0, 0, "fitdist", "", "numkit:fitdist:badName");
    if (x.dims().ndims() != 2u || x.dims().cols() != 1u || x.numel() < 2u)
        throw Error("fitdist: X must be a column vector with at least 2 observations.",
                    0, 0, "fitdist", "", "numkit:fitdist:notColVec");
    const keel::usize n = x.numel();

    Value censVal, freqVal, optVal, byVal;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!censoring.isUnset() && censoring.isText()) {
        keel::Array<Value> nvAll(scratch.allocator());
        nvAll.reserve(1u + opts.size());
        nvAll.push_back(censoring);
        keel::for_each(opts, [&](const Value &v) { nvAll.push_back(v); });
        argcheck::ArgParser parser(nvAll.as_ref(), "fitdist", 3u);
        parser.parse(
            argcheck::optValue(censVal, "Censoring"),
            argcheck::optValue(freqVal, "Frequency"),
            argcheck::optValue(byVal, "By"),
            argcheck::optValue(optVal, "Options"));
    } else {
        if (!censoring.isUnset() && !censoring.isEmpty()) censVal = censoring;
        if (!opts.empty()) {
            argcheck::ArgParser parser(opts, "fitdist", 4u);
            parser.parse(
                argcheck::optValue(censVal, "Censoring"),
                argcheck::optValue(freqVal, "Frequency"),
                argcheck::optValue(byVal, "By"),
                argcheck::optValue(optVal, "Options"));
        }
    }

    const keel::String raw = distname.toString();
    keel::String low = raw.clone();
    low.to_ascii_lower_in_place();

    if (!byVal.isUnset() && !byVal.isEmpty()) {
        if (byVal.numel() != n)
            throw Error("fitdist: 'By' grouping variable length must match data length.",
                        0, 0, "fitdist", "", "numkit:fitdist:byLen");
        const Value gVal = grp2idx(byVal, mr);
        const auto gv = coerce::viewDouble(gVal, scratch);
        keel::usize maxG = 0u;
        keel::for_each(gv, [&](keel::f64 g) noexcept {
            if (keel::is_finite(g) && g > 0.0) {
                const keel::usize gi = keel::as<keel::usize>(g);
                if (gi > maxG) maxG = gi;
            }
        });
        const auto xv = coerce::viewDouble(x, scratch);
        const bool hasC = !censVal.isUnset() && !censVal.isEmpty();
        const bool hasF = !freqVal.isUnset() && !freqVal.isEmpty();
        const auto cv = hasC ? coerce::viewDouble(censVal, scratch) : keel::ArrayRef<keel::f64>{};
        const auto fv = hasF ? coerce::viewDouble(freqVal, scratch) : keel::ArrayRef<keel::f64>{};
        Value outCell = cells::create(1u, maxG, mr);
        detail::eachIndex(maxG, scratch.allocator(), [&](keel::usize gIdx) {
            const keel::f64 target = keel::as<keel::f64>(gIdx + 1u);
            Value xSub = gatherColMask(xv, gv, target, mr);
            Value cSub = hasC ? gatherColMask(cv, gv, target, mr) : Value();
            Value fSub = hasF ? gatherColMask(fv, gv, target, mr) : Value();
            cells::atMut(outCell, gIdx) = fitdistSingle(xSub, raw, low, cSub, fSub, optVal, scratch, mr);
        });
        return outCell;
    }

    return fitdistSingle(x, raw, low, censVal, freqVal, optVal, scratch, mr);
}

} // namespace numkit::stats
