// modules/stats/src/distributions/fisher_f_detail.hpp
//
// Scalar kernels for noncentral F distribution (ncfpdf / ncfcdf / ncfinv).
// Central F kernels live in stem::stats::{f_pdf, f_cdf, f_inv, f_stat}.

#pragma once

#include <keel/core.h>
#include <keel/math.h>
#include <stem/specfun.h>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

inline keel::f64 ncfpdf_one(keel::f64 x, keel::f64 nu1, keel::f64 nu2, keel::f64 delta) noexcept
{
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || delta < 0.0)
        return keel::Limits<keel::f64>::quiet_nan();
    if (x <= 0.0) return 0.0;
    if (delta == 0.0) return stem::stats::f_pdf(x, nu1, nu2);

    const keel::f64 L = 0.5 * delta;
    const keel::f64 log_L = keel::log(L);
    const keel::f64 log_r = keel::log(nu1 / nu2);
    const keel::f64 log_x = keel::log(x);
    const keel::f64 log_one_plus_rx = keel::log1p(nu1 * x / nu2);

    keel::f64 sum = 0.0, abs_sum = 0.0;
    constexpr keel::i32 kMax = 2000;
    for (keel::i32 k = 0; k < kMax; ++k) {
        const keel::f64 a = 0.5 * nu1 + keel::f64(k);
        const keel::f64 b = 0.5 * nu2;
        const keel::f64 log_beta = keel::lgamma(a) + keel::lgamma(b) - keel::lgamma(a + b);
        const keel::f64 log_term = -L + keel::f64(k) * log_L - keel::lgamma(keel::f64(k) + 1.0)
                                 + a * log_r + (a - 1.0) * log_x
                                 - (a + b) * log_one_plus_rx - log_beta;
        const keel::f64 t = keel::exp(log_term);
        sum += t;
        abs_sum += t;
        if (k > 10 && t < 1e-16 * abs_sum) break;
    }
    return keel::max(0.0, sum);
}

inline keel::f64 ncfcdf_one(keel::f64 x, keel::f64 nu1, keel::f64 nu2, keel::f64 delta) noexcept
{
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || delta < 0.0)
        return keel::Limits<keel::f64>::quiet_nan();
    if (x <= 0.0) return 0.0;
    if (delta == 0.0) return stem::stats::f_cdf(x, nu1, nu2);

    const keel::f64 y = (nu1 * x) / (nu1 * x + nu2);
    const keel::f64 L = 0.5 * delta;
    keel::f64 Pj = keel::exp(-L);
    keel::f64 sum = 0.0;
    constexpr keel::i32 kMax = 2000;
    for (keel::i32 k = 0; k < kMax; ++k) {
        const keel::f64 I = stem::specfun::betainc(y, 0.5 * nu1 + keel::f64(k), 0.5 * nu2);
        const keel::f64 t = Pj * I;
        sum += t;
        if (k > 5 && t < 1e-16 * (sum + 1e-300)) break;
        Pj *= L / keel::f64(k + 1);
    }
    return keel::min(1.0, keel::max(0.0, sum));
}

inline keel::f64 ncfinv_one(keel::f64 p, keel::f64 nu1, keel::f64 nu2, keel::f64 delta) noexcept
{
    if (!(nu1 > 0.0) || !(nu2 > 0.0) || delta < 0.0
        || keel::is_nan(p) || p < 0.0 || p > 1.0)
        return keel::Limits<keel::f64>::quiet_nan();
    if (p == 0.0) return 0.0;
    if (p == 1.0) return keel::Limits<keel::f64>::infinity();
    if (delta == 0.0) return stem::stats::f_inv(p, nu1, nu2);

    keel::f64 x = stem::stats::f_inv(p, nu1, nu2);
    if (!(x > 0.0) || !keel::is_finite(x)) x = 1.0;
    x *= (1.0 + delta / nu1);

    keel::f64 lo = 0.0;
    keel::f64 hi = keel::max(x + 1.0, 50.0 * x + 50.0);
    while (ncfcdf_one(hi, nu1, nu2, delta) < p) {
        hi *= 2.0;
        if (!keel::is_finite(hi)) break;
    }

    for (keel::i32 it = 0; it < 80; ++it) {
        const keel::f64 F   = ncfcdf_one(x, nu1, nu2, delta);
        const keel::f64 f   = ncfpdf_one(x, nu1, nu2, delta);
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
