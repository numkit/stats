// src/dist_norm_t_f.cpp — Normal, Chi-square, Student's t, Noncentral t, F, Noncentral F distributions.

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

// ── Normal ──────────────────────────────────────────────────────────────────

Value normpdf(const Value &x, const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    Value hmu, hsig;
    return numkit::mapSameNumelDouble(stem::stats::norm_pdf, mr, "normpdf", x,
                                     defaultParam(mu, 0.0, mr, hmu),
                                     defaultParam(sigma, 1.0, mr, hsig));
}

void normcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "normcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = detail::stripStrictUpper(opts, 4u, "normcdf", upper);
    Value hmu, hsig;
    const Value &mu = optParam(a, 0u, 0.0, mr, hmu);
    const Value &sig = optParam(a, 1u, 1.0, mr, hsig);
    if (outs.size() == 1u) {
        Value out = numkit::mapSameNumelDouble(stem::stats::norm_cdf, mr, "normcdf", x, mu, sig);
        if (upper) detail::applyUpperComplementInPlace(out);
        outs[0] = keel::move(out);
        return;
    }
    const Value pcov = (a.size() >= 3u) ? a[2] : Value();
    const Value alpha = (a.size() >= 4u) ? a[3] : Value();
    detail::emitDistCi2Param(
        [upper](keel::f64 xv, keel::f64 m, keel::f64 s, keel::f64 v11, keel::f64 v12, keel::f64 v22, keel::f64 al) noexcept {
            return stem::stats::norm_cdf_ci(xv, m, s, v11, v12, v22, al, upper);
        },
        x, mu, sig, pcov, alpha, outs, "normcdf", mr);
}

Value normcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    normcdf(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void norminv(const Value &p, const Value &mu, const Value &sigma,
             const Value &pcov, const Value &alpha,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    Value hmu, hsig;
    const Value &mVal = defaultParam(mu, 0.0, mr, hmu);
    const Value &sVal = defaultParam(sigma, 1.0, mr, hsig);
    if (outs.size() == 1u) {
        outs[0] = numkit::mapSameNumelDouble(stem::stats::norm_inv, mr, "norminv", p, mVal, sVal);
        return;
    }
    detail::emitDistCi2Param(stem::stats::norm_inv_ci, p, mVal, sVal, pcov, alpha, outs, "norminv", mr);
}

Value norminv(const Value &p, const Value &mu, const Value &sigma,
              const Value &pcov, const Value &alpha, keel::Allocator *mr)
{
    Value out;
    norminv(p, mu, sigma, pcov, alpha, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value normrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 m, keel::f64 s) {
            return (s >= 0.0) ? (m + s * r.nextNormal()) : keel::Limits<keel::f64>::quiet_nan();
        },
        opts, mr, "normrnd", mu, sigma);
}

void normstat(const Value &mu, const Value &sigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::norm_stat, mr, "normstat", mu, sigma), outs);
}

Value normstat(const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    Value out;
    normstat(mu, sigma, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Chi-square ──────────────────────────────────────────────────────────────

Value chi2pdf(const Value &x, const Value &v, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::chi2_pdf, mr, "chi2pdf", x, v);
}

Value chi2cdf(const Value &x, const Value &v, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "chi2cdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::chi2_cdf, mr, "chi2cdf", x, v);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value chi2inv(const Value &p, const Value &v, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::chi2_inv, mr, "chi2inv", p, v);
}

Value chi2rnd(const Value &v, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 k) {
            return (k > 0.0 && keel::is_finite(k))
                ? keel::random::chi_squared_f64(r, k)
                : ((k == 0.0) ? 0.0 : keel::Limits<keel::f64>::quiet_nan());
        },
        opts, mr, "chi2rnd", v);
}

void chi2stat(const Value &v, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::chi2_stat, mr, "chi2stat", v), outs);
}

Value chi2stat(const Value &v, keel::Allocator *mr)
{
    Value out;
    chi2stat(v, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Student's t ─────────────────────────────────────────────────────────────

Value tpdf(const Value &x, const Value &nu, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::t_pdf, mr, "tpdf", x, nu);
}

Value tcdf(const Value &x, const Value &nu, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "tcdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::t_cdf, mr, "tcdf", x, nu);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value tinv(const Value &p, const Value &nu, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::t_inv, mr, "tinv", p, nu);
}

Value trnd(const Value &nu, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 df) {
            if (!(df > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            return keel::is_inf(df) ? r.nextNormal() : keel::random::student_t_f64(r, df);
        },
        opts, mr, "trnd", nu);
}

void tstat(const Value &nu, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::t_stat, mr, "tstat", nu), outs);
}

Value tstat(const Value &nu, keel::Allocator *mr)
{
    Value out;
    tstat(nu, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Noncentral t ────────────────────────────────────────────────────────────

Value nctpdf(const Value &x, const Value &nu, const Value &delta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::nct_pdf, mr, "nctpdf", x, nu, delta);
}

Value nctcdf(const Value &x, const Value &nu, const Value &delta, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "nctcdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::nct_cdf, mr, "nctcdf", x, nu, delta);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value nctinv(const Value &p, const Value &nu, const Value &delta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::nct_inv, mr, "nctinv", p, nu, delta);
}

void nctstat(const Value &nu, const Value &delta, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::nct_stat, mr, "nctstat", nu, delta), outs);
}

Value nctstat(const Value &nu, const Value &delta, keel::Allocator *mr)
{
    Value out;
    nctstat(nu, delta, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value nctrnd(const Value &nu, const Value &delta, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 df, keel::f64 d) {
            return stem::stats::rand_nct(streams, df, d);
        },
        opts, mr, "nctrnd", nu, delta);
}

// ── Fisher F ────────────────────────────────────────────────────────────────

Value fpdf(const Value &x, const Value &v1, const Value &v2, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::f_pdf, mr, "fpdf", x, v1, v2);
}

Value fcdf(const Value &x, const Value &v1, const Value &v2, const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "fcdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::f_cdf, mr, "fcdf", x, v1, v2);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value finv(const Value &p, const Value &v1, const Value &v2, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::f_inv, mr, "finv", p, v1, v2);
}

Value frnd(const Value &v1, const Value &v2, keel::ArrayRef<Value> opts,
           sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [](sys::RngContext &r, keel::f64 d1, keel::f64 d2) {
            if (!(d1 > 0.0 && d2 > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 x1 = keel::random::chi_squared_f64(r, d1);
            const keel::f64 x2 = keel::random::chi_squared_f64(r, d2);
            return (x1 / d1) / (x2 / d2);
        },
        opts, mr, "frnd", v1, v2);
}

void fstat(const Value &v1, const Value &v2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::f_stat, mr, "fstat", v1, v2), outs);
}

Value fstat(const Value &v1, const Value &v2, keel::Allocator *mr)
{
    Value out;
    fstat(v1, v2, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── Noncentral F ────────────────────────────────────────────────────────────

Value ncfpdf(const Value &x, const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::ncf_pdf, mr, "ncfpdf", x, v1, v2, delta);
}

Value ncfcdf(const Value &x, const Value &v1, const Value &v2, const Value &delta,
             const Value &flag, keel::Allocator *mr)
{
    const bool upper = detail::parseStrictUpperFlag(flag, "ncfcdf");
    Value out = numkit::mapSameNumelDouble(stem::stats::ncf_cdf, mr, "ncfcdf", x, v1, v2, delta);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value ncfinv(const Value &p, const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr)
{
    return numkit::mapSameNumelDouble(stem::stats::ncf_inv, mr, "ncfinv", p, v1, v2, delta);
}

void ncfstat(const Value &v1, const Value &v2, const Value &delta,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitStatPair(detail::mapStatPairSameNumel(stem::stats::ncf_stat, mr, "ncfstat", v1, v2, delta), outs);
}

Value ncfstat(const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr)
{
    Value out;
    ncfstat(v1, v2, delta, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value ncfrnd(const Value &v1, const Value &v2, const Value &delta, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    detail::LocalRngBridge rngBridge(rng);
    const stem::stats::RngStreams streams = rngBridge.streams();
    return sys::sampleRngSameNumel(
        *rngBridge.active,
        [&streams](sys::RngContext &, keel::f64 d1, keel::f64 d2, keel::f64 d) {
            return stem::stats::rand_ncf(streams, d1, d2, d);
        },
        opts, mr, "ncfrnd", v1, v2, delta);
}

} // namespace numkit::stats
