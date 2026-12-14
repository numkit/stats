// src/dist_beta_gamma_exp.cpp — Beta, Gamma, randg, Exponential, Lognormal, Weibull distributions.

#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/ref.h>
#include <keel/tuple.h>

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "stats_internal.hpp"

namespace numkit::stats {
namespace {

inline const Value &defaultParam(const Value &v, keel::f64 def, keel::Allocator *mr, Value &holder)
{
    if (!v.isUnset() && !v.isEmpty()) return v;
    holder = Value::scalar(def, mr);
    return holder;
}

inline const Value &defaultScalarEmptyParam(const Value &v, keel::f64 def, keel::Allocator *mr, Value &holder)
{
    if (!v.isUnset() && !(v.isEmpty() && v.dims().rows() == 0u && v.dims().cols() == 0u)) return v;
    holder = Value::scalar(def, mr);
    return holder;
}

inline const Value &optParam(keel::ArrayRef<Value> opts, keel::usize idx, keel::f64 def,
                             keel::Allocator *mr, Value &holder)
{
    if (idx < opts.size() && !opts[idx].isUnset() && !opts[idx].isEmpty()) return opts[idx];
    holder = Value::scalar(def, mr);
    return holder;
}

inline void emitStatPair(keel::Tuple<Value, Value> pair, keel::MutArrayRef<Value> outs)
{
    auto [m, v] = keel::move(pair);
    if (!outs.empty()) outs[0] = keel::move(m);
    if (outs.size() >= 2u) outs[1] = keel::move(v);
}

} // namespace

// ── Beta ────────────────────────────────────────────────────────────────────

Value betapdf(const Value &x, const Value &a, const Value &b, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::beta_pdf, mr, "betapdf", x, a, b);
}

Value betacdf(const Value &x, const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    bool upper = false;
    keel::discard(detail::stripStrictUpper(opts, 0u, "betacdf", upper));
    Value out = numkit::mapSameNumelDouble(stem::stats::beta_cdf, mr, "betacdf", x, a, b);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value betainv(const Value &p, const Value &a, const Value &b, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::beta_inv, mr, "betainv", p, a, b);
}

Value betarnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pa, keel::f64 pb) {
            if (!(pa > 0.0 && pb > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            return keel::random::beta_f64(r, pa, pb);
        },
        opts, mr, "betarnd", a, b);
}

void betastat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::beta_stat, mr, "betastat", a, b), outs);
}

Value betastat(const Value &a, const Value &b, keel::Allocator *mr)
{
    Value out;
    betastat(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Gamma & randg ───────────────────────────────────────────────────────────

Value gampdf(const Value &x, const Value &a, const Value &b, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::gam_pdf, mr, "gampdf", x, a, b);
}

void gamcdf(const Value &x, const Value &a, const Value &b,
            const Value &arg4, const Value &arg5,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    bool upper = false;
    bool bIsUpper = false;
    Value pcov, alpha;
    if (!arg5.isUnset()) {
        if (arg5.isText()) {
            upper = detail::parseStrictUpperFlag(arg5, "gamcdf");
            pcov = arg4;
        } else {
            pcov = arg4;
            alpha = arg5;
        }
    } else if (!arg4.isUnset()) {
        if (arg4.isText()) {
            upper = detail::parseStrictUpperFlag(arg4, "gamcdf");
        } else {
            pcov = arg4;
        }
    } else if (!b.isUnset() && b.isText()) {
        upper = detail::parseStrictUpperFlag(b, "gamcdf");
        bIsUpper = true;
    }
    Value hb;
    const Value &bVal = bIsUpper ? (hb = Value::scalar(1.0, mr), hb) : defaultParam(b, 1.0, mr, hb);
    if (outs.size() == 1u) {
        Value out = numkit::mapSameNumelDouble(stem::stats::gam_cdf, mr, "gamcdf", x, a, bVal);
        if (upper) detail::applyUpperComplementInPlace(out);
        outs[0] = keel::move(out);
        return;
    }
    detail::emitDistCi2Param(
        [upper](keel::f64 xv, keel::f64 pa, keel::f64 pb, keel::f64 v11, keel::f64 v12, keel::f64 v22, keel::f64 al) noexcept {
            return stem::stats::gam_cdf_ci(xv, pa, pb, v11, v12, v22, al, upper);
        },
        x, a, bVal, pcov, alpha, outs, "gamcdf", mr);
}

Value gamcdf(const Value &x, const Value &a, const Value &b,
             const Value &arg4, const Value &arg5, keel::Allocator *mr)
{
    Value out;
    gamcdf(x, a, b, arg4, arg5, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void gaminv(const Value &p, const Value &a, const Value &b,
            const Value &pcov, const Value &alpha,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (outs.size() == 1u) {
        outs[0] = numkit::mapSameNumelDouble(stem::stats::gam_inv, mr, "gaminv", p, a, b);
        return;
    }
    detail::emitDistCi2Param(stem::stats::gam_inv_ci, p, a, b, pcov, alpha, outs, "gaminv", mr);
}

Value gaminv(const Value &p, const Value &a, const Value &b,
             const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    gaminv(p, a, b, pcov, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value gamrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 pa, keel::f64 pb) {
            if (pb == 0.0 && pa >= 0.0 && !keel::is_nan(pa)) return 0.0;
            if (!(pb > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            return pb * stem::stats::rand_gamma_unit(streams, pa);
        },
        opts, mr, "gamrnd", a, b);
}

Value randg(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    Value hShape;
    const Value &shape = opts.empty() ? (hShape = Value::scalar(1.0, mr), hShape) : opts[0];
    const keel::ArrayRef<Value> sizeOpts = (opts.size() > 1u) ? opts.slice(1u) : keel::ArrayRef<Value>{};
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 a) {
            return stem::stats::rand_gamma_unit(streams, a);
        },
        sizeOpts, mr, "randg", shape);
}

void gamstat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value hb;
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::gam_stat, mr, "gamstat", a,
                                           defaultParam(b, 1.0, mr, hb)),
                 outs);
}

Value gamstat(const Value &a, const Value &b, keel::Allocator *mr)
{
    Value out;
    gamstat(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Exponential ─────────────────────────────────────────────────────────────

Value exppdf(const Value &x, const Value &mu, keel::Allocator *mr)
{
    Value hmu;
    return numkit::mapSameNumelDouble(stem::stats::exp_pdf, mr, "exppdf", x, defaultParam(mu, 1.0, mr, hmu));
}

void expcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "expcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = detail::stripStrictUpper(opts, 3u, "expcdf", upper);
    Value hmu;
    const Value &mu = optParam(a, 0u, 1.0, mr, hmu);
    if (outs.size() == 1u) {
        Value out = numkit::mapSameNumelDouble(stem::stats::exp_cdf, mr, "expcdf", x, mu);
        if (upper) detail::applyUpperComplementInPlace(out);
        outs[0] = keel::move(out);
        return;
    }
    const Value pcov = (a.size() >= 2u) ? a[1] : Value();
    const Value alpha = (a.size() >= 3u) ? a[2] : Value();
    detail::emitDistCi1Param(
        [upper](keel::f64 xv, keel::f64 m, keel::f64 v11, keel::f64 al) noexcept {
            return stem::stats::exp_cdf_ci(xv, m, v11, al, upper);
        },
        x, mu, pcov, alpha, outs, "expcdf", mr);
}

Value expcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    expcdf(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void expinv(const Value &p, const Value &mu, const Value &pcov, const Value &alpha,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    Value hmu;
    const Value &mVal = defaultParam(mu, 1.0, mr, hmu);
    if (outs.size() == 1u) {
        outs[0] = numkit::mapSameNumelDouble(stem::stats::exp_inv, mr, "expinv", p, mVal);
        return;
    }
    detail::emitDistCi1Param(stem::stats::exp_inv_ci, p, mVal, pcov, alpha, outs, "expinv", mr);
}

Value expinv(const Value &p, const Value &mu, const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    expinv(p, mu, pcov, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value exprnd(const Value &mu, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 m) {
            if (m == 0.0) return 0.0;
            if (!(m > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 u = r.nextUniform();
            const keel::f64 safe = (u > 0.0) ? u : keel::Limits<keel::f64>::kMin;
            return -m * keel::log(safe);
        },
        opts, mr, "exprnd", mu);
}

void expstat(const Value &mu, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::exp_stat, mr, "expstat", mu), outs);
}

Value expstat(const Value &mu, keel::Allocator *mr)
{
    Value out;
    expstat(mu, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Lognormal ───────────────────────────────────────────────────────────────

Value lognpdf(const Value &x, const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    Value hmu, hsig;
    return numkit::mapSameNumelDouble(stem::stats::logn_pdf, mr, "lognpdf", x,
                                     defaultParam(mu, 0.0, mr, hmu),
                                     defaultParam(sigma, 1.0, mr, hsig));
}

void logncdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "logncdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = detail::stripStrictUpper(opts, 4u, "logncdf", upper);
    Value hmu, hsig;
    const Value &mu = optParam(a, 0u, 0.0, mr, hmu);
    const Value &sig = optParam(a, 1u, 1.0, mr, hsig);
    if (outs.size() == 1u) {
        Value out = numkit::mapSameNumelDouble(stem::stats::logn_cdf, mr, "logncdf", x, mu, sig);
        if (upper) detail::applyUpperComplementInPlace(out);
        outs[0] = keel::move(out);
        return;
    }
    const Value pcov = (a.size() >= 3u) ? a[2] : Value();
    const Value alpha = (a.size() >= 4u) ? a[3] : Value();
    detail::emitDistCi2Param(
        [upper](keel::f64 xv, keel::f64 m, keel::f64 s, keel::f64 v11, keel::f64 v12, keel::f64 v22, keel::f64 al) noexcept {
            return stem::stats::logn_cdf_ci(xv, m, s, v11, v12, v22, al, upper);
        },
        x, mu, sig, pcov, alpha, outs, "logncdf", mr);
}

Value logncdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    logncdf(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void logninv(const Value &p, const Value &mu, const Value &sigma,
             const Value &pcov, const Value &alpha,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    Value hmu, hsig;
    const Value &mVal = defaultParam(mu, 0.0, mr, hmu);
    const Value &sVal = defaultParam(sigma, 1.0, mr, hsig);
    if (outs.size() == 1u) {
        outs[0] = numkit::mapSameNumelDouble(stem::stats::logn_inv, mr, "logninv", p, mVal, sVal);
        return;
    }
    detail::emitDistCi2Param(stem::stats::logn_inv_ci, p, mVal, sVal, pcov, alpha, outs, "logninv", mr);
}

Value logninv(const Value &p, const Value &mu, const Value &sigma,
              const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    logninv(p, mu, sigma, pcov, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value lognrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    Value hmu, hsig;
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 m, keel::f64 s) {
            if (s == 0.0) return keel::is_finite(m) ? keel::exp(m) : keel::Limits<keel::f64>::quiet_nan();
            if (!(s > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            return keel::exp(m + s * r.nextNormal());
        },
        opts, mr, "lognrnd",
        defaultScalarEmptyParam(mu, 0.0, mr, hmu),
        defaultScalarEmptyParam(sigma, 1.0, mr, hsig));
}

void lognstat(const Value &mu, const Value &sigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::logn_stat, mr, "lognstat", mu, sigma), outs);
}

Value lognstat(const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    Value out;
    lognstat(mu, sigma, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Weibull ─────────────────────────────────────────────────────────────────

Value wblpdf(const Value &x, const Value &a, const Value &b, keel::Allocator *mr)
{
    Value ha, hb;
    return numkit::mapSameNumelDouble(stem::stats::wbl_pdf, mr, "wblpdf", x,
                                     defaultParam(a, 1.0, mr, ha),
                                     defaultParam(b, 1.0, mr, hb));
}

void wblcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "wblcdf");
    bool upper = false;
    const keel::ArrayRef<Value> s = detail::stripStrictUpper(opts, 4u, "wblcdf", upper);
    Value ha, hb;
    const Value &a = optParam(s, 0u, 1.0, mr, ha);
    const Value &b = optParam(s, 1u, 1.0, mr, hb);
    if (outs.size() == 1u) {
        Value out = numkit::mapSameNumelDouble(stem::stats::wbl_cdf, mr, "wblcdf", x, a, b);
        if (upper) detail::applyUpperComplementInPlace(out);
        outs[0] = keel::move(out);
        return;
    }
    const Value pcov = (s.size() >= 3u) ? s[2] : Value();
    const Value alpha = (s.size() >= 4u) ? s[3] : Value();
    detail::emitDistCi2Param(
        [upper](keel::f64 xv, keel::f64 pa, keel::f64 pb, keel::f64 v11, keel::f64 v12, keel::f64 v22, keel::f64 al) noexcept {
            return stem::stats::wbl_cdf_ci(xv, pa, pb, v11, v12, v22, al, upper);
        },
        x, a, b, pcov, alpha, outs, "wblcdf", mr);
}

Value wblcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    wblcdf(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void wblinv(const Value &p, const Value &a, const Value &b,
            const Value &pcov, const Value &alpha,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    Value ha, hb;
    const Value &aVal = defaultParam(a, 1.0, mr, ha);
    const Value &bVal = defaultParam(b, 1.0, mr, hb);
    if (outs.size() == 1u) {
        outs[0] = numkit::mapSameNumelDouble(stem::stats::wbl_inv, mr, "wblinv", p, aVal, bVal);
        return;
    }
    detail::emitDistCi2Param(stem::stats::wbl_inv_ci, p, aVal, bVal, pcov, alpha, outs, "wblinv", mr);
}

Value wblinv(const Value &p, const Value &a, const Value &b,
             const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    wblinv(p, a, b, pcov, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value wblrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    Value ha, hb;
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pa, keel::f64 pb) {
            if (!(pa > 0.0 && pb > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            return keel::random::weibull_f64(r, pb, pa);
        },
        opts, mr, "wblrnd",
        defaultScalarEmptyParam(a, 1.0, mr, ha),
        defaultScalarEmptyParam(b, 1.0, mr, hb));
}

void wblstat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::wbl_stat, mr, "wblstat", a, b), outs);
}

Value wblstat(const Value &a, const Value &b, keel::Allocator *mr)
{
    Value out;
    wblstat(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
