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

inline bool isUpperText(const Value &v)
{
    return argcheck::isTextScalar(v) && v.asStringRef().equals_ignore_ascii_case("upper");
}

inline keel::ArrayRef<Value> stripUpper(keel::ArrayRef<Value> opts, bool &upper)
{
    upper = false;
    if (opts.empty()) return opts;
    if (isUpperText(opts[opts.size() - 1u])) {
        upper = true;
        return opts.slice(0u, opts.size() - 1u);
    }
    return opts;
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
    (void)stripUpper(opts, upper);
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

Value gamcdf(const Value &x, const Value &a, const Value &b,
             const Value &arg4, const Value &arg5, keel::Allocator *mr)
{
    bool upper = false;
    bool bIsUpper = false;
    if (!arg5.isUnset()) {
        upper = isUpperText(arg5);
    } else if (!arg4.isUnset()) {
        upper = isUpperText(arg4);
    } else if (!b.isUnset() && isUpperText(b)) {
        upper = true;
        bIsUpper = true;
    }
    Value hb;
    const Value &bVal = bIsUpper ? (hb = Value::scalar(1.0, mr), hb) : defaultParam(b, 1.0, mr, hb);
    Value out = numkit::mapSameNumelDouble(stem::stats::gam_cdf, mr, "gamcdf", x, a, bVal);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value gaminv(const Value &p, const Value &a, const Value &b,
             const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    (void)pcov;
    (void)alpha;
    return numkit::mapSameNumelDouble(stem::stats::gam_inv, mr, "gaminv", p, a, b);
}

Value gamrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 pa, keel::f64 pb) {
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

Value expcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "expcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    Value hmu;
    Value out = numkit::mapSameNumelDouble(stem::stats::exp_cdf, mr, "expcdf", x,
                                        optParam(a, 0u, 1.0, mr, hmu));
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value expinv(const Value &p, const Value &mu, const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    (void)pcov;
    (void)alpha;
    Value hmu;
    return numkit::mapSameNumelDouble(stem::stats::exp_inv, mr, "expinv", p, defaultParam(mu, 1.0, mr, hmu));
}

Value exprnd(const Value &mu, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 m) {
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

Value logncdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "logncdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    Value hmu, hsig;
    Value out = numkit::mapSameNumelDouble(stem::stats::logn_cdf, mr, "logncdf", x,
                                        optParam(a, 0u, 0.0, mr, hmu),
                                        optParam(a, 1u, 1.0, mr, hsig));
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value logninv(const Value &p, const Value &mu, const Value &sigma,
              const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    (void)pcov;
    (void)alpha;
    Value hmu, hsig;
    return numkit::mapSameNumelDouble(stem::stats::logn_inv, mr, "logninv", p,
                                     defaultParam(mu, 0.0, mr, hmu),
                                     defaultParam(sigma, 1.0, mr, hsig));
}

Value lognrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    Value hmu, hsig;
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 m, keel::f64 s) {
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

Value wblcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "wblcdf");
    bool upper = false;
    const keel::ArrayRef<Value> s = stripUpper(opts, upper);
    Value ha, hb;
    Value out = numkit::mapSameNumelDouble(stem::stats::wbl_cdf, mr, "wblcdf", x,
                                        optParam(s, 0u, 1.0, mr, ha),
                                        optParam(s, 1u, 1.0, mr, hb));
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value wblinv(const Value &p, const Value &a, const Value &b,
             const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    (void)pcov;
    (void)alpha;
    Value ha, hb;
    return numkit::mapSameNumelDouble(stem::stats::wbl_inv, mr, "wblinv", p,
                                     defaultParam(a, 1.0, mr, ha),
                                     defaultParam(b, 1.0, mr, hb));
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
