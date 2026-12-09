// src/dist_extreme_radio.cpp — EV, GEV, GP, Nakagami, Rician, Noncentral Chi-square, Uniform, Rayleigh distributions.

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
#include <numkit/value/error.hpp>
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

// ── Extreme Value (Gumbel minimum) ──────────────────────────────────────────

Value evpdf(const Value &x, const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    Value hmu, hsig;
    return numkit::mapSameNumelDouble(stem::stats::ev_pdf, mr, "evpdf", x,
                                     defaultParam(mu, 0.0, mr, hmu),
                                     defaultParam(sigma, 1.0, mr, hsig));
}

Value evcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "evcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    Value hmu, hsig;
    Value out = numkit::mapSameNumelDouble(stem::stats::ev_cdf, mr, "evcdf", x,
                                        optParam(a, 0u, 0.0, mr, hmu),
                                        optParam(a, 1u, 1.0, mr, hsig));
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value evinv(const Value &p, const Value &mu, const Value &sigma,
            const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    (void)pcov;
    (void)alpha;
    Value hmu, hsig;
    return numkit::mapSameNumelDouble(stem::stats::ev_inv, mr, "evinv", p,
                                     defaultParam(mu, 0.0, mr, hmu),
                                     defaultParam(sigma, 1.0, mr, hsig));
}

Value evrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts,
            sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 m, keel::f64 s) {
            if (!(s > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 u = r.genRes53();
            const keel::f64 safe = (u > 0.0) ? u : keel::Limits<keel::f64>::kMin;
            return m + s * keel::log(-keel::log(safe));
        },
        opts, mr, "evrnd", mu, sigma);
}

void evstat(const Value &mu, const Value &sigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::ev_stat, mr, "evstat", mu, sigma), outs);
}

Value evstat(const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    Value out;
    evstat(mu, sigma, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Generalized Extreme Value ───────────────────────────────────────────────

Value gevpdf(const Value &x, const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::gev_pdf, mr, "gevpdf", x, k, sigma, mu);
}

Value gevcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "gevcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    if (a.size() != 3u) {
        throw Error("gevcdf: requires (x, k, sigma, mu[, 'upper'])",
                    0, 0, "gevcdf", "", "numkit:gevcdf:nargin");
    }
    Value out = numkit::mapSameNumelDouble(stem::stats::gev_cdf, mr, "gevcdf", x, a[0], a[1], a[2]);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value gevinv(const Value &p, const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::gev_inv, mr, "gevinv", p, k, sigma, mu);
}

Value gevrnd(const Value &k, const Value &sigma, const Value &mu, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pk, keel::f64 ps, keel::f64 pm) {
            if (!(ps > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            keel::f64 u = r.genRes53();
            if (u <= 0.0) u = keel::Limits<keel::f64>::kMin;
            return stem::stats::gev_inv(u, pk, ps, pm);
        },
        opts, mr, "gevrnd", k, sigma, mu);
}

void gevstat(const Value &k, const Value &sigma, const Value &mu,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::gev_stat, mr, "gevstat", k, sigma, mu), outs);
}

Value gevstat(const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr)
{
    Value out;
    gevstat(k, sigma, mu, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Generalized Pareto ──────────────────────────────────────────────────────

Value gppdf(const Value &x, const Value &k, const Value &sigma, const Value &theta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::gp_pdf, mr, "gppdf", x, k, sigma, theta);
}

Value gpcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "gpcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    if (a.size() != 3u) {
        throw Error("gpcdf: requires (x, k, sigma, theta[, 'upper'])",
                    0, 0, "gpcdf", "", "numkit:gpcdf:nargin");
    }
    Value out = numkit::mapSameNumelDouble(stem::stats::gp_cdf, mr, "gpcdf", x, a[0], a[1], a[2]);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value gpinv(const Value &p, const Value &k, const Value &sigma, const Value &theta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::gp_inv, mr, "gpinv", p, k, sigma, theta);
}

Value gprnd(const Value &k, const Value &sigma, const Value &theta, keel::ArrayRef<Value> opts,
            sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pk, keel::f64 ps, keel::f64 pt) {
            if (!(ps > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            keel::f64 u = r.genRes53();
            if (u <= 0.0) u = keel::Limits<keel::f64>::kMin;
            return (pk == 0.0) ? (pt - ps * keel::log(u))
                               : (pt + ps * (keel::pow(u, -pk) - 1.0) / pk);
        },
        opts, mr, "gprnd", k, sigma, theta);
}

void gpstat(const Value &k, const Value &sigma, const Value &theta,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value htheta;
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::gp_stat, mr, "gpstat", k, sigma,
                                           defaultParam(theta, 0.0, mr, htheta)),
                 outs);
}

Value gpstat(const Value &k, const Value &sigma, const Value &theta, keel::Allocator *mr)
{
    Value out;
    gpstat(k, sigma, theta, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Nakagami ────────────────────────────────────────────────────────────────

Value nakapdf(const Value &x, const Value &mu, const Value &omega,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return numkit::mapSameNumelDouble(stem::stats::naka_pdf, mr, "nakapdf", x, mu, omega);
}

Value nakacdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    if (a.size() < 2u) {
        throw Error("nakacdf: requires (x, mu, omega[, 'upper'])",
                    0, 0, "nakacdf", "", "numkit:nakacdf:nargin");
    }
    Value out = numkit::mapSameNumelDouble(stem::stats::naka_cdf, mr, "nakacdf", x, a[0], a[1]);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value nakainv(const Value &p, const Value &mu, const Value &omega,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return numkit::mapSameNumelDouble(stem::stats::naka_inv, mr, "nakainv", p, mu, omega);
}

Value nakarnd(const Value &mu, const Value &omega, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pm, keel::f64 po) {
            if (!(pm > 0.0 && po > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            return keel::sqrt(keel::random::gamma_f64(r, pm, po / pm));
        },
        opts, mr, "nakarnd", mu, omega);
}

void nakastat(const Value &mu, const Value &omega, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opts;
    if (omega.isUnset()) {
        throw Error("nakastat: requires 2 args", 0, 0, "nakastat", "", "numkit:nargin");
    }
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::naka_stat, mr, "nakastat", mu, omega), outs);
}

Value nakastat(const Value &mu, const Value &omega, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    nakastat(mu, omega, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Rician ──────────────────────────────────────────────────────────────────

Value ricepdf(const Value &x, const Value &s, const Value &sigma,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return numkit::mapSameNumelDouble(stem::stats::rice_pdf, mr, "ricepdf", x, s, sigma);
}

Value ricecdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    if (a.size() < 2u) {
        throw Error("ricecdf: requires (x, s, sigma[, 'upper'])",
                    0, 0, "ricecdf", "", "numkit:ricecdf:nargin");
    }
    Value out = numkit::mapSameNumelDouble(stem::stats::rice_cdf, mr, "ricecdf", x, a[0], a[1]);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value riceinv(const Value &p, const Value &s, const Value &sigma,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    (void)opts;
    return numkit::mapSameNumelDouble(stem::stats::rice_inv, mr, "riceinv", p, s, sigma);
}

Value ricernd(const Value &s, const Value &sigma, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 ps, keel::f64 psig) {
            if (!(ps >= 0.0 && psig > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 a = keel::random::normal_f64(r, ps, psig);
            const keel::f64 b = keel::random::normal_f64(r, 0.0, psig);
            return keel::sqrt(a * a + b * b);
        },
        opts, mr, "ricernd", s, sigma);
}

void ricestat(const Value &s, const Value &sigma, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)opts;
    if (sigma.isUnset()) {
        throw Error("ricestat: requires 2 args", 0, 0, "ricestat", "", "numkit:nargin");
    }
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::rice_stat, mr, "ricestat", s, sigma), outs);
}

Value ricestat(const Value &s, const Value &sigma, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    ricestat(s, sigma, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Noncentral Chi-square ───────────────────────────────────────────────────

Value ncx2pdf(const Value &x, const Value &v, const Value &delta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::ncx2_pdf, mr, "ncx2pdf", x, v, delta);
}

Value ncx2cdf(const Value &x, const Value &v, const Value &delta, const Value &flag, keel::Allocator *mr)
{
    Value out = numkit::mapSameNumelDouble(stem::stats::ncx2_cdf, mr, "ncx2cdf", x, v, delta);
    if (isUpperText(flag)) detail::applyUpperComplementInPlace(out);
    return out;
}

Value ncx2inv(const Value &p, const Value &v, const Value &delta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::ncx2_inv, mr, "ncx2inv", p, v, delta);
}

Value ncx2rnd(const Value &v, const Value &delta, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 df, keel::f64 lam) {
            return stem::stats::rand_ncx2(streams, df, lam);
        },
        opts, mr, "ncx2rnd", v, delta);
}

void ncx2stat(const Value &v, const Value &delta, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::ncx2_stat, mr, "ncx2stat", v, delta), outs);
}

Value ncx2stat(const Value &v, const Value &delta, keel::Allocator *mr)
{
    Value out;
    ncx2stat(v, delta, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Continuous Uniform ──────────────────────────────────────────────────────

Value unifpdf(const Value &x, const Value &a, const Value &b, keel::Allocator *mr)
{
    Value ha, hb;
    return numkit::mapSameNumelDouble(stem::stats::unif_pdf, mr, "unifpdf", x,
                                     defaultParam(a, 0.0, mr, ha),
                                     defaultParam(b, 1.0, mr, hb));
}

Value unifcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 4u, "unifcdf");
    bool upper = false;
    const keel::ArrayRef<Value> s = stripUpper(opts, upper);
    if (s.size() > 2u) {
        throw Error("unifcdf: requires (x[, a, b][, 'upper'])",
                    0, 0, "unifcdf", "", "numkit:unifcdf:nargin");
    }
    Value ha, hb;
    Value out = numkit::mapSameNumelDouble(stem::stats::unif_cdf, mr, "unifcdf", x,
                                        optParam(s, 0u, 0.0, mr, ha),
                                        optParam(s, 1u, 1.0, mr, hb));
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value unifinv(const Value &p, const Value &a, const Value &b, keel::Allocator *mr)
{
    Value ha, hb;
    return numkit::mapSameNumelDouble(stem::stats::unif_inv, mr, "unifinv", p,
                                     defaultParam(a, 0.0, mr, ha),
                                     defaultParam(b, 1.0, mr, hb));
}

Value unifrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pa, keel::f64 pb) {
            if (!(pb > pa)) return keel::Limits<keel::f64>::quiet_nan();
            return pa + (pb - pa) * r.nextUniform();
        },
        opts, mr, "unifrnd", a, b);
}

void unifstat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::unif_stat, mr, "unifstat", a, b), outs);
}

Value unifstat(const Value &a, const Value &b, keel::Allocator *mr)
{
    Value out;
    unifstat(a, b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Rayleigh ────────────────────────────────────────────────────────────────

Value raylpdf(const Value &x, const Value &b, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::rayl_pdf, mr, "raylpdf", x, b);
}

Value raylcdf(const Value &x, const Value &b, const Value &flag, keel::Allocator *mr)
{
    if (b.isUnset() || isUpperText(b)) {
        throw Error("raylcdf: requires (x, b[, 'upper'])",
                    0, 0, "raylcdf", "", "numkit:raylcdf:nargin");
    }
    Value out = numkit::mapSameNumelDouble(stem::stats::rayl_cdf, mr, "raylcdf", x, b);
    if (isUpperText(flag)) detail::applyUpperComplementInPlace(out);
    return out;
}

Value raylinv(const Value &p, const Value &b, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::rayl_inv, mr, "raylinv", p, b);
}

Value raylrnd(const Value &b, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pb) {
            if (!(pb > 0.0)) return (pb == 0.0) ? 0.0 : keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 z1 = r.nextNormal();
            const keel::f64 z2 = r.nextNormal();
            return keel::sqrt(z1 * z1 + z2 * z2) * pb;
        },
        opts, mr, "raylrnd", b);
}

void raylstat(const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::rayl_stat, mr, "raylstat", b), outs);
}

Value raylstat(const Value &b, keel::Allocator *mr)
{
    Value out;
    raylstat(b, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
