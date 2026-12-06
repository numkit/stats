// modules/stats/src/distributions/students_t_detail.hpp
//
// Scalar kernels for noncentral Student's t distribution (nctpdf / nctcdf / nctinv).
// Central Student's t kernels live in stem::stats::{t_pdf, t_cdf, t_inv, t_stat}.

#pragma once

#include <keel/core.h>
#include <keel/math.h>
#include <stem/specfun.h>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

inline keel::f64 nctpdf_one(keel::f64 x, keel::f64 nu, keel::f64 delta) noexcept
{
    if (!(nu > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
    if (delta == 0.0) return stem::stats::t_pdf(x, nu);
    if (x == 0.0) {
        const keel::f64 log_v = keel::lgamma(0.5 * (nu + 1.0))
                              - 0.5 * keel::log(nu * keel::kPi)
                              - keel::lgamma(0.5 * nu)
                              - 0.5 * delta * delta;
        return keel::exp(log_v);
    }
    const keel::f64 npx2 = nu + x * x;
    const keel::f64 log_pref = 0.5 * nu * keel::log(nu)
                             - 0.5 * delta * delta
                             - 0.5 * keel::log(keel::kPi)
                             - keel::lgamma(0.5 * nu)
                             - 0.5 * (nu + 1.0) * keel::log(npx2);
    const keel::f64 xd = x * delta;
    const keel::i32 sign_factor = (xd >= 0.0) ? 1 : -1;
    const keel::f64 log_t = keel::log(keel::abs(xd) * keel::sqrt(2.0));
    const keel::f64 half_log_npx2 = 0.5 * keel::log(npx2);

    keel::f64 sum = 0.0, abs_sum = 0.0;
    keel::i32 sign_k = 1;
    constexpr keel::i32 kMax = 2000;
    for (keel::i32 k = 0; k < kMax; ++k) {
        const keel::f64 log_termk = keel::lgamma(0.5 * (nu + keel::f64(k) + 1.0))
                                  + keel::f64(k) * log_t
                                  - keel::f64(k) * half_log_npx2
                                  - keel::lgamma(keel::f64(k) + 1.0);
        const keel::f64 abs_term = keel::exp(log_termk);
        sum += sign_k * abs_term;
        abs_sum += abs_term;
        if (k > 10 && abs_term < 1e-16 * abs_sum) break;
        sign_k *= sign_factor;
    }
    keel::f64 v = keel::exp(log_pref) * sum;
    if (!keel::is_finite(v) || v < 0.0) v = keel::max(v, 0.0);
    return v;
}

inline keel::f64 nctcdf_one(keel::f64 x, keel::f64 nu, keel::f64 delta) noexcept
{
    if (!(nu > 0.0)) return keel::Limits<keel::f64>::quiet_nan();
    if (delta == 0.0) return stem::stats::t_cdf(x, nu);
    if (x < 0.0) return 1.0 - nctcdf_one(-x, nu, -delta);
    const keel::f64 phi_neg_d = stem::stats::norm_cdf(-delta);
    if (x == 0.0) return phi_neg_d;

    const keel::f64 y = (x * x) / (x * x + nu);
    const keel::f64 z = 0.5 * delta * delta;
    const keel::f64 e_neg_z = keel::exp(-z);
    keel::f64 alpha = e_neg_z;
    keel::f64 beta  = (2.0 / keel::sqrt(keel::kPi)) * e_neg_z;

    keel::f64 sum1 = 0.0, sum2 = 0.0;
    constexpr keel::i32 kMax = 2000;
    for (keel::i32 k = 0; k < kMax; ++k) {
        const keel::f64 I1 = stem::specfun::betainc(y, keel::f64(k) + 0.5, 0.5 * nu);
        const keel::f64 I2 = stem::specfun::betainc(y, keel::f64(k) + 1.0, 0.5 * nu);
        const keel::f64 t1 = alpha * I1;
        const keel::f64 t2 = beta  * I2;
        sum1 += t1;
        sum2 += t2;
        if (k > 10 && t1 < 1e-16 * (sum1 + 1e-300)
                   && t2 < 1e-16 * (sum2 + 1e-300)) break;
        alpha *= z / keel::f64(k + 1);
        beta  *= z / (keel::f64(k) + 1.5);
    }

    const keel::f64 F = phi_neg_d + 0.5 * sum1 + (delta / (2.0 * keel::sqrt(2.0))) * sum2;
    return keel::min(1.0, keel::max(0.0, F));
}

inline keel::f64 nctinv_one(keel::f64 p, keel::f64 nu, keel::f64 delta) noexcept
{
    if (!(nu > 0.0) || keel::is_nan(p) || p < 0.0 || p > 1.0)
        return keel::Limits<keel::f64>::quiet_nan();
    if (p == 0.0) return -keel::Limits<keel::f64>::infinity();
    if (p == 1.0) return  keel::Limits<keel::f64>::infinity();
    if (delta == 0.0) return stem::stats::t_inv(p, nu);

    keel::f64 x = stem::stats::t_inv(p, nu) + delta;
    if (!keel::is_finite(x)) x = delta;

    keel::f64 lo = keel::min(x - 1.0, delta - 50.0);
    keel::f64 hi = keel::max(x + 1.0, delta + 50.0);
    while (nctcdf_one(lo, nu, delta) > p) {
        lo -= keel::max(1.0, keel::abs(lo));
        if (!keel::is_finite(lo)) break;
    }
    while (nctcdf_one(hi, nu, delta) < p) {
        hi += keel::max(1.0, keel::abs(hi));
        if (!keel::is_finite(hi)) break;
    }

    for (keel::i32 it = 0; it < 60; ++it) {
        const keel::f64 F   = nctcdf_one(x, nu, delta);
        const keel::f64 f   = nctpdf_one(x, nu, delta);
        const keel::f64 err = F - p;
        if (keel::abs(err) < 1e-14) return x;
        if (err > 0.0) hi = x; else lo = x;
        keel::f64 x_new = (f > 1e-300) ? (x - err / f) : (0.5 * (lo + hi));
        if (!keel::is_finite(x_new) || x_new <= lo || x_new >= hi)
            x_new = 0.5 * (lo + hi);
        if (keel::abs(x_new - x) < 1e-14 * keel::max(1.0, keel::abs(x_new)))
            return x_new;
        x = x_new;
    }
    return x;
}

} // namespace
} // namespace numkit::stats
