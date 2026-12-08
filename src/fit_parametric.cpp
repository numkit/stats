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
    keel::f64 *d = v.doubleDataMut();
    d[0] = lo;
    d[1] = hi;
    return v;
}

[[nodiscard]] Value makeRow2(keel::f64 p1, keel::f64 p2, keel::Allocator *mr)
{
    const keel::f64 vals[2] = {p1, p2};
    return Value::fromRow<keel::f64>(keel::ArrayRef<keel::f64>(vals, 2u), mr);
}

[[nodiscard]] Value makeCi2x2(const stem::stats::Fit2Result &r, keel::Allocator *mr)
{
    Value out = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    od[0] = r.ci1_lo;
    od[1] = r.ci1_hi;
    od[2] = r.ci2_lo;
    od[3] = r.ci2_hi;
    return out;
}

void extractCensStrict(const Value &censoring, const Value &freq, keel::usize n,
                       const char *fn, const char *censMsg, const char *freqMsg,
                       keel::ArenaTemp &scratch,
                       keel::Array<keel::u8> &censOut, keel::ArrayRef<keel::f64> &freqOut)
{
    if (!censoring.isUnset() && !censoring.isEmpty()) {
        if (censoring.numel() != n)
            throw Error(censMsg, 0, 0, fn, "", keel::format("numkit:{}:censLen", fn));
        const auto cv = censoring.viewDouble(scratch);
        censOut.resize(n);
        keel::transform(cv,
                        [](keel::f64 v) noexcept -> keel::u8 { return (v != 0.0) ? 1u : 0u; },
                        censOut.as_mut_ref());
    }
    if (!freq.isUnset() && !freq.isEmpty()) {
        if (freq.numel() != n)
            throw Error(freqMsg, 0, 0, fn, "", keel::format("numkit:{}:freqLen", fn));
        freqOut = freq.viewDouble(scratch);
        if (!keel::all_of(freqOut, [](keel::f64 w) noexcept { return w >= 0.0; }))
            throw Error(keel::format("{}: freq must be non-negative.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:freqNeg", fn));
    }
}

bool extractCensSoft(const Value &censoring, keel::ArenaTemp &scratch, keel::Array<keel::u8> &out,
                     bool requireFinite, keel::f64 threshold)
{
    if (censoring.isUnset() || censoring.isEmpty()) return true;
    const auto cv = censoring.viewDouble(scratch);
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

} // namespace

void normfit(const Value &x, const Value &alpha, const Value &censoring,
             const Value &freq, const Value &options,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)options;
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
    if (n == 0u || (hasCens && censoring.numel() != n) || (hasFreq && freq.numel() != n)) {
        emitFail();
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    keel::Array<keel::u8> cv(scratch.allocator());
    (void)extractCensSoft(censoring, scratch, cv, false, 0.5);
    const keel::ArrayRef<keel::f64> fv = hasFreq ? freq.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto res = stem::stats::normfit(xv, cv.as_ref(), fv, parseAlphaOrDefault(alpha));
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
    const auto res = stem::stats::poissfit(x.viewDouble(scratch), parseAlphaOrDefault(alpha));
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
    if (n == 0u || (hasCens && censoring.numel() != n) || (hasFreq && freq.numel() != n)) {
        emitFit1Nan(outs, mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> cv(scratch.allocator());
    if (!extractCensSoft(censoring, scratch, cv, true, 0.0)) {
        emitFit1Nan(outs, mr);
        return;
    }
    const keel::ArrayRef<keel::f64> fv = hasFreq ? freq.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto res = stem::stats::expfit(x.viewDouble(scratch), cv.as_ref(), fv, parseAlphaOrDefault(alpha));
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
    const auto res = stem::stats::unifit(x.viewDouble(scratch), parseAlphaOrDefault(alpha));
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
    (void)options;
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    auto emitFail = [&]() {
        if (outs.size() >= 1u) outs[0] = makeRow2(nan, nan, mr);
        if (outs.size() >= 2u) outs[1] = makeCi2x2({nan, nan, nan, nan, nan, nan}, mr);
    };

    const keel::usize n = x.numel();
    const bool hasCens = !censoring.isUnset() && !censoring.isEmpty();
    const bool hasFreq = !freq.isUnset() && !freq.isEmpty();
    if (n < 2u || (hasCens && censoring.numel() != n) || (hasFreq && freq.numel() != n)) {
        emitFail();
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; })) {
        emitFail();
        return;
    }
    keel::Array<keel::f64> logX(n, 0.0, scratch.allocator());
    keel::vmath::log(xv, logX.as_mut_ref());

    keel::Array<keel::u8> cv(scratch.allocator());
    (void)extractCensSoft(censoring, scratch, cv, false, 0.5);
    const keel::ArrayRef<keel::f64> fv = hasFreq ? freq.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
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
    (void)options;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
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
    (void)options;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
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
    const auto xv = x.viewDouble(scratch);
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
    (void)options;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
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
    (void)options;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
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
    (void)options;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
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
    (void)options;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (xv.size() < 3u)
        throw Error("gevfit: need at least 3 observations.", 0, 0, "gevfit", "", "numkit:gevfit:tooFewObs");
    if (!keel::all_of(xv, [](keel::f64 v) noexcept { return keel::is_finite(v); }))
        throw Error("gevfit: observations must be finite.", 0, 0, "gevfit", "", "numkit:gevfit:notFinite");

    const auto res = stem::stats::gevfit(xv, parseAlphaOrDefault(alpha), outs.size() >= 2u, scratch.allocator());
    const auto r = res.value_or(stem::stats::Fit3Result{});
    if (!outs.empty()) {
        const keel::f64 vals[3] = {r.p1, r.p2, r.p3};
        outs[0] = Value::fromRow<keel::f64>(keel::ArrayRef<keel::f64>(vals, 3u), mr);
    }
    if (outs.size() >= 2u) {
        Value pci = Value::matrix(2u, 3u, ValueType::DOUBLE, mr);
        keel::f64 *od = pci.doubleDataMut();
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
    if (!scalarN && nn != nx)
        throw Error("binofit: x and n must be the same length.", 0, 0, "binofit", "", "numkit:binofit:size");

    const keel::f64 alphaVal = parseAlphaOrDefault(alpha);
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    Value phat = Value::matrix(nx, 1u, ValueType::DOUBLE, mr);
    Value pci = (outs.size() >= 2u) ? Value::matrix(nx, 2u, ValueType::DOUBLE, mr) : Value();
    keel::f64 *pd = phat.doubleDataMut();
    keel::f64 *cd = (outs.size() >= 2u) ? pci.doubleDataMut() : nullptr;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto nv = n.viewDouble(scratch);
    keel::Array<keel::usize> idx(nx, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    keel::for_each(idx.as_ref(), [&](keel::usize i) {
        const keel::f64 ni = scalarN ? nv[0] : nv[i];
        const auto res = stem::stats::binofit_scalar(xv[i], ni, alphaVal);
        if (res.is_ok()) {
            pd[i] = res->p1;
            if (cd) { cd[i] = res->ci_lo; cd[i + nx] = res->ci_hi; }
        } else {
            pd[i] = nan;
            if (cd) { cd[i] = nan; cd[i + nx] = nan; }
        }
    });

    if (!outs.empty()) outs[0] = (nx == 1u) ? Value::scalar(pd[0], mr) : keel::move(phat);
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
    const auto res = stem::stats::raylfit(x.viewDouble(scratch), parseAlphaOrDefault(alpha));
    if (!res.is_ok()) { emitFit1Nan(outs, mr); return; }
    emitFit1(*res, outs, mr);
}

Value raylfit(const Value &x, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    raylfit(x, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value fitdist(const Value &x, const Value &distname, const Value &censoring,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isUnset()) {
        static const char *const kDistNames[] = {
            "Beta", "Binomial", "BirnbaumSaunders", "Burr", "Exponential",
            "ExtremeValue", "Gamma", "GeneralizedExtremeValue",
            "GeneralizedPareto", "HalfNormal", "InverseGaussian", "Logistic",
            "Loglogistic", "Lognormal", "Nakagami", "NegativeBinomial",
            "Normal", "Poisson", "Rayleigh", "Rician", "Stable",
            "tLocationScale", "Weibull"
        };
        constexpr keel::usize nDists = sizeof(kDistNames) / sizeof(kDistNames[0]);
        Value cell = Value::cell(nDists, 1u, mr);
        keel::Array<keel::usize> idx(nDists);
        keel::iota(idx.as_mut_ref(), keel::usize{0});
        keel::for_each(idx.as_ref(), [&](keel::usize i) {
            cell.cellAt(i) = Value::fromString(kDistNames[i], mr);
        });
        return cell;
    }

    if (!distname.isUnset() && !distname.isEmpty() && !distname.isText())
        throw Error("fitdist: 2nd argument must be a distribution-name string.",
                    0, 0, "fitdist", "", "numkit:fitdist:badName");
    const keel::usize n = x.numel();
    if (n < 2u)
        throw Error("fitdist: need at least 2 observations.",
                    0, 0, "fitdist", "", "numkit:fitdist:tooSmall");

    Value censVal;
    Value freqVal;
    Value optVal;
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
            argcheck::optValue(optVal, "Options"));
    } else {
        if (!censoring.isUnset() && !censoring.isEmpty()) censVal = censoring;
        if (!opts.empty()) {
            argcheck::ArgParser parser(opts, "fitdist", 4u);
            parser.parse(
                argcheck::optValue(censVal, "Censoring"),
                argcheck::optValue(freqVal, "Frequency"),
                argcheck::optValue(optVal, "Options"));
        }
    }

    const keel::String raw = (!distname.isUnset() && !distname.isEmpty())
        ? distname.toString() : keel::String::from("Normal");
    keel::String low = raw.clone();
    low.to_ascii_lower_in_place();

    keel::StringRef canonical;
    keel::Array<keel::StringRef> paramNames(scratch.allocator());
    Value params;
    const auto xv = x.viewDouble(scratch);

    if (low == "normal" || low == "norm") {
        canonical = "Normal";
        paramNames = {"mu", "sigma"};
        Value normOuts[2];
        normfit(x, Value(), censVal, freqVal, optVal, keel::MutArrayRef<Value>(normOuts, 2u), mr);
        params = makeRow2(normOuts[0].toScalar(), normOuts[1].toScalar(), mr);
    } else if (low == "exponential" || low == "exp") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v >= 0.0; }))
            throw Error("fitdist: exponential requires non-negative data.",
                        0, 0, "fitdist", "", "numkit:fitdist:badData");
        canonical = "Exponential";
        paramNames = {"mu"};
        params = Value::scalar(expfit(x, Value(), censVal, freqVal, mr).toScalar(), mr);
    } else if (low == "poisson" || low == "poiss") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v >= 0.0 && v == keel::floor(v); }))
            throw Error("fitdist: poisson requires non-negative integer data.",
                        0, 0, "fitdist", "", "numkit:fitdist:badData");
        canonical = "Poisson";
        paramNames = {"lambda"};
        params = Value::scalar(poissfit(x, Value(), mr).toScalar(), mr);
    } else if (low == "lognormal" || low == "logn") {
        if (!keel::all_of(xv, [](keel::f64 v) noexcept { return v > 0.0; }))
            throw Error("fitdist: lognormal requires strictly positive data.",
                        0, 0, "fitdist", "", "numkit:fitdist:badData");
        canonical = "Lognormal";
        paramNames = {"mu", "sigma"};
        params = lognfit(x, Value(), censVal, freqVal, optVal, mr);
    } else {
        throw Error(keel::format("fitdist: distribution '{}' not supported "
                                 "(supported: 'Normal', 'Exponential', 'Poisson', 'Lognormal').", raw),
                    0, 0, "fitdist", "", "numkit:fitdist:dist");
    }

    Value pd = Value::structure(mr);
    pd.field("DistributionName") = Value::fromString(canonical, mr);
    pd.field("ParameterValues") = keel::move(params);
    Value namesCell = Value::cell(1u, paramNames.size(), mr);
    keel::Array<keel::usize> pIdx(paramNames.size(), scratch.allocator());
    keel::iota(pIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(pIdx.as_ref(), [&](keel::usize i) {
        namesCell.cellAt(i) = Value::fromString(paramNames[i], mr);
    });
    pd.field("ParameterNames") = keel::move(namesCell);
    pd.field("NumObservations") = Value::scalar(keel::as<keel::f64>(n), mr);
    return pd;
}

} // namespace numkit::stats
