// src/dist_discrete.cpp — Poisson, Binomial, Discrete Uniform, Geometric, Negative Binomial, Hypergeometric distributions.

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

inline void emitStatPair(keel::Tuple<Value, Value> pair, keel::MutArrayRef<Value> outs)
{
    auto [m, v] = keel::move(pair);
    if (!outs.empty()) outs[0] = keel::move(m);
    if (outs.size() >= 2u) outs[1] = keel::move(v);
}

} // namespace

// ── Poisson ─────────────────────────────────────────────────────────────────

Value poisspdf(const Value &x, const Value &lambda, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::poiss_pdf, mr, "poisspdf", x, lambda);
}

Value poisscdf(const Value &x, const Value &lambda, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "poisscdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::poiss_cdf, mr, "poisscdf", x, lambda);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value poissinv(const Value &p, const Value &lambda, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::poiss_inv, mr, "poissinv", p, lambda);
}

Value poissrnd(const Value &lambda, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 lam) {
            return stem::stats::rand_poisson(streams, lam);
        },
        opts, mr, "poissrnd", lambda);
}

void poisstat(const Value &lambda, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::poiss_stat, mr, "poisstat", lambda), outs);
}

Value poisstat(const Value &lambda, keel::Allocator *mr)
{
    Value out;
    poisstat(lambda, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Binomial ────────────────────────────────────────────────────────────────

Value binopdf(const Value &x, const Value &n, const Value &p, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::bino_pdf, mr, "binopdf", x, n, p);
}

Value binocdf(const Value &x, const Value &n, const Value &p, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "binocdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::bino_cdf, mr, "binocdf", x, n, p);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value binoinv(const Value &y, const Value &n, const Value &p, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::bino_inv, mr, "binoinv", y, n, p);
}

Value binornd(const Value &n, const Value &p, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 pn, keel::f64 pp) {
            return stem::stats::rand_binomial(streams, pn, pp);
        },
        opts, mr, "binornd", n, p);
}

void binostat(const Value &n, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::bino_stat, mr, "binostat", n, p), outs);
}

Value binostat(const Value &n, const Value &p, keel::Allocator *mr)
{
    Value out;
    binostat(n, p, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Discrete Uniform ────────────────────────────────────────────────────────

Value unidpdf(const Value &x, const Value &n, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::unid_pdf, mr, "unidpdf", x, n);
}

Value unidcdf(const Value &x, const Value &n, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "unidcdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::unid_cdf, mr, "unidcdf", x, n);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value unidinv(const Value &p, const Value &n, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::unid_inv, mr, "unidinv", p, n);
}

Value unidrnd(const Value &n, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pn) {
            if (!(pn >= 1.0) || !keel::is_finite(pn) || keel::floor(pn) != pn) {
                return keel::Limits<keel::f64>::quiet_nan();
            }
            return keel::as<keel::f64>(keel::random::uniform_i64(r, 1, keel::as<keel::i64>(pn)));
        },
        opts, mr, "unidrnd", n);
}

void unidstat(const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::unid_stat, mr, "unidstat", n), outs);
}

Value unidstat(const Value &n, keel::Allocator *mr)
{
    Value out;
    unidstat(n, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Geometric ───────────────────────────────────────────────────────────────

Value geopdf(const Value &x, const Value &p, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::geo_pdf, mr, "geopdf", x, p);
}

Value geocdf(const Value &x, const Value &p, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "geocdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::geo_cdf, mr, "geocdf", x, p);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value geoinv(const Value &q, const Value &p, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::geo_inv, mr, "geoinv", q, p);
}

Value geornd(const Value &p, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 pp) {
            if (!(pp > 0.0 && pp <= 1.0)) return keel::Limits<keel::f64>::quiet_nan();
            return keel::as<keel::f64>(keel::random::geometric_u64(r, pp));
        },
        opts, mr, "geornd", p);
}

void geostat(const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::geo_stat, mr, "geostat", p), outs);
}

Value geostat(const Value &p, keel::Allocator *mr)
{
    Value out;
    geostat(p, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Negative Binomial ───────────────────────────────────────────────────────

Value nbinpdf(const Value &x, const Value &r, const Value &p, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::nbin_pdf, mr, "nbinpdf", x, r, p);
}

Value nbincdf(const Value &x, const Value &r, const Value &p, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "nbincdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::nbin_cdf, mr, "nbincdf", x, r, p);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value nbininv(const Value &y, const Value &r, const Value &p, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::nbin_inv, mr, "nbininv", y, r, p);
}

Value nbinrnd(const Value &r, const Value &p, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 pr, keel::f64 pp) {
            return stem::stats::rand_negbin(streams, pr, pp);
        },
        opts, mr, "nbinrnd", r, p);
}

void nbinstat(const Value &r, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::nbin_stat, mr, "nbinstat", r, p), outs);
}

Value nbinstat(const Value &r, const Value &p, keel::Allocator *mr)
{
    Value out;
    nbinstat(r, p, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Hypergeometric ──────────────────────────────────────────────────────────

Value hygepdf(const Value &x, const Value &m, const Value &k, const Value &n, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::hyge_pdf, mr, "hygepdf", x, m, k, n);
}

Value hygecdf(const Value &x, const Value &m, const Value &k, const Value &n,
              const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "hygecdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::hyge_cdf, mr, "hygecdf", x, m, k, n);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value hygeinv(const Value &p, const Value &m, const Value &k, const Value &n, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::hyge_inv, mr, "hygeinv", p, m, k, n);
}

Value hygernd(const Value &m, const Value &k, const Value &n, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 pm, keel::f64 pk, keel::f64 pn) {
            return stem::stats::rand_hypergeom(streams, pm, pk, pn);
        },
        opts, mr, "hygernd", m, k, n);
}

void hygestat(const Value &m, const Value &k, const Value &n,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::hyge_stat, mr, "hygestat", m, k, n), outs);
}

Value hygestat(const Value &m, const Value &k, const Value &n, keel::Allocator *mr)
{
    Value out;
    hygestat(m, k, n, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
