// toolboxes/stats/src/distributions/multivariate_detail.hpp
//
// Private (src-only) helpers for multivariate distributions, delegating
// Cholesky factorization to keel::linalg and numerical CDFs to stem::stats.
#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <stem/stats.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::stats {

namespace {

// Column-major lower-triangular Cholesky factor L (L * L' = S), zeroing strict upper triangle.
[[maybe_unused]] inline keel::Array<keel::f64>
cholLowerColMajor(keel::ArrayRef<keel::f64> sFlat, keel::usize n, keel::Allocator *alloc = nullptr)
{
    keel::Array<keel::f64> L(sFlat, alloc);
    const keel::usize bad = keel::linalg::lapack::cholesky_factor(
        keel::linalg::MatrixUplo::Lower, n, L.data(), n);
    if (bad != 0)
        throw Error(keel::format("mvnrnd: Sigma must be positive definite "
                    "(Cholesky failed at row {})", bad),
                    0, 0, "mvnrnd", "", "numkit:mvnrnd:notPD");
    for (keel::usize c = 0; c < n; ++c)
        for (keel::usize r = 0; r < c; ++r)
            L[r + c * n] = 0.0;
    return L;
}

[[maybe_unused]] inline keel::Array<keel::f64>
spdInvViaCholColMajor(keel::ArrayRef<keel::f64> sFlat, keel::usize n, keel::Allocator *alloc = nullptr)
{
    keel::Array<keel::f64> invA = cholLowerColMajor(sFlat, n, alloc);
    if (!keel::linalg::lapack::cholesky_inv(keel::linalg::MatrixUplo::Lower, n, invA.data(), n))
        throw Error("mvnrnd: Sigma must be positive definite",
                    0, 0, "mvnrnd", "", "numkit:mvnrnd:notPD");
    for (keel::usize c = 0; c < n; ++c)
        for (keel::usize r = 0; r < c; ++r)
            invA[r + c * n] = invA[c + r * n];
    return invA;
}

[[maybe_unused]] inline keel::f64 phiCdf(keel::f64 x) { return stem::stats::norm_cdf(x, 0.0, 1.0); }

[[maybe_unused]] inline keel::f64 bivariateCdf(keel::f64 h, keel::f64 k, keel::f64 rho)
{
    return stem::stats::bivnorm_cdf(h, k, rho);
}

// Genz (1992) Separation-of-Variables QMC integrator on column-major lower Cholesky L.
[[maybe_unused]] inline keel::f64 genzSovCdfColMajor(const keel::f64 *Lcm, keel::usize d,
                                                     const keel::f64 *a, const keel::f64 *b,
                                                     keel::usize maxEvals = 10000,
                                                     keel::f64 tol = 1e-5,
                                                     keel::Allocator *alloc = nullptr)
{
    if (d == 0) return keel::Limits<keel::f64>::quiet_nan();
    return stem::stats::genz_sov_mvncdf(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Lcm, d * d), d, d),
        keel::ArrayRef<keel::f64>(a, d),
        keel::ArrayRef<keel::f64>(b, d), maxEvals, tol, alloc)
        .value_or(keel::Limits<keel::f64>::quiet_nan());
}

[[maybe_unused]] inline keel::Pair<keel::usize, keel::usize>
mvtcdf_shape_check(const Value &X, const Value &C, const char *fn)
{
    if (C.dims().rows() != C.dims().cols())
        throw Error(keel::format("{}: C must be square", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notSquareC", fn));
    const keel::usize d = C.dims().rows();
    if (d == 0) return {0, 0};
    keel::usize n;
    if (X.isScalar()) {
        if (d != 1)
            throw Error(keel::format("{}: X is scalar but d > 1", fn),
                        0, 0, fn, "", keel::format("numkit:{}:shapeX", fn));
        n = 1;
    } else if (X.dims().rows() == 1 && X.dims().cols() == d) {
        n = 1;
    } else if (X.dims().cols() == d) {
        n = X.dims().rows();
    } else {
        throw Error(keel::format("{}: X must be 1×d or n×d", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shapeX", fn));
    }
    return {d, n};
}

[[maybe_unused]] inline keel::i32 mvtcdf_N_from_tol(keel::f64 tol)
{
    if (!(tol > 0.0)) tol = 0.01;
    const keel::f64 n_d = 1.0 / (tol * tol);
    keel::i32 N = (n_d > 1e7) ? 10000000 : keel::as<keel::i32>(keel::ceil(n_d));
    if (N < 10000) N = 10000;
    if (N % 2) ++N;
    return N;
}

} // namespace

} // namespace numkit::stats
