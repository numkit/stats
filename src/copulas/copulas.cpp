// modules/stats/src/copulas/copulas.cpp
//
// Five copula families (Gaussian, t, Clayton, Frank, Gumbel) — pdf + cdf.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/stats/copulas/copulas.hpp>
#include <numkit/stats/distributions/multivariate.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {

namespace {

keel::Pair<keel::usize, keel::usize>
copula_U_argcheck(const Value &U, keel::usize d_expected, const char *fn,
                  keel::ArenaTemp &scratch, keel::ArrayRef<keel::f64> &uv)
{
    keel::usize n = 0, d = 0;
    if (U.isScalar()) {
        if (d_expected != 1)
            throw Error(keel::format("{}: U has wrong shape", fn),
                        0, 0, fn, "", keel::format("numkit:{}:shapeU", fn));
        n = 1; d = 1;
    } else if (U.dims().rows() == 1) {
        n = 1; d = U.dims().cols();
    } else {
        n = U.dims().rows(); d = U.dims().cols();
    }
    if (d != d_expected)
        throw Error(keel::format("{}: U has {} columns, expected {}", fn, d, d_expected),
                    0, 0, fn, "", keel::format("numkit:{}:dimU", fn));
    uv = U.viewDouble(scratch);
    for (keel::f64 v : uv) {
        if (!(v > 0.0 && v < 1.0))
            throw Error(keel::format("{}: U entries must lie in (0, 1)", fn),
                        0, 0, fn, "", keel::format("numkit:{}:rangeU", fn));
    }
    return {n, d};
}

keel::f64 extract_rho_2x2(const Value &R, const char *fn, keel::ArenaTemp &scratch)
{
    if (R.dims().rows() != 2 || R.dims().cols() != 2)
        throw Error(keel::format("{}: expected 2 × 2 R", fn),
                    0, 0, fn, "", keel::format("numkit:{}:dimR", fn));
    const auto rv = R.viewDouble(scratch);
    const keel::f64 r00 = rv[0], r10 = rv[1], r01 = rv[2], r11 = rv[3];
    if (keel::abs(r00 - 1.0) > 1e-9 || keel::abs(r11 - 1.0) > 1e-9)
        throw Error(keel::format("{}: R must have unit diagonal", fn),
                    0, 0, fn, "", keel::format("numkit:{}:Rdiag", fn));
    if (keel::abs(r01 - r10) > 1e-9)
        throw Error(keel::format("{}: R must be symmetric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:Rsym", fn));
    const keel::f64 rho = 0.5 * (r01 + r10);
    if (!(rho > -1.0 && rho < 1.0))
        throw Error(keel::format("{}: ρ must lie strictly in (-1, 1)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:Rrange", fn));
    return rho;
}

keel::MatRef<keel::f64> check_R_dim(const Value &R, const char *fn, keel::ArenaTemp &scratch)
{
    if (R.dims().rows() != R.dims().cols() || R.dims().rows() < 2)
        throw Error(keel::format("{}: R must be a square d × d matrix with d ≥ 2", fn),
                    0, 0, fn, "", keel::format("numkit:{}:dimR", fn));
    const keel::usize d = R.dims().rows();
    const auto rm = R.viewMatDouble(scratch);
    const keel::f64 *rp = rm.data();
    for (keel::usize i = 0; i < d; ++i) {
        if (keel::abs(rp[i * d + i] - 1.0) > 1e-9)
            throw Error(keel::format("{}: R must have unit diagonal", fn),
                        0, 0, fn, "", keel::format("numkit:{}:Rdiag", fn));
        for (keel::usize j = i + 1; j < d; ++j) {
            if (keel::abs(rp[j * d + i] - rp[i * d + j]) > 1e-9)
                throw Error(keel::format("{}: R must be symmetric", fn),
                            0, 0, fn, "", keel::format("numkit:{}:Rsym", fn));
        }
    }
    return rm;
}

keel::f64 bivtcdf(keel::f64 a, keel::f64 b, keel::f64 rho, keel::f64 nu, keel::Allocator *mr)
{
    Value Cval = Value::matrix(2, 2, ValueType::DOUBLE, mr);
    Cval.doubleDataMut()[0] = 1.0;
    Cval.doubleDataMut()[1] = rho;
    Cval.doubleDataMut()[2] = rho;
    Cval.doubleDataMut()[3] = 1.0;
    Value Xval = Value::fromRow<keel::f64>({a, b}, mr);
    return mvtcdf(Xval, Cval, nu, 0.001, mr).toScalar();
}

} // namespace

Value copulapdf_gaussian(const Value &U, const Value &R, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rm = check_R_dim(R, "copulapdf", scratch);
    const keel::usize d = rm.rows();
    keel::ArrayRef<keel::f64> uv;
    auto [n, dU] = copula_U_argcheck(U, d, "copulapdf", scratch, uv);
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;

    const keel::Error err = stem::stats::copula_pdf_gaussian(
        keel::MatRef<keel::f64>(uv, n, d), rm,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n), scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        throw Error("copulapdf: R must be positive definite",
                    0, 0, "copulapdf", "", "numkit:copulapdf:notPD");
    return out;
}

Value copulacdf_gaussian(const Value &U, const Value &R, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rm = check_R_dim(R, "copulacdf", scratch);
    const keel::usize d = rm.rows();
    keel::ArrayRef<keel::f64> uv;
    auto [n, dU] = copula_U_argcheck(U, d, "copulacdf", scratch, uv);
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;

    if (d == 2) {
        const keel::f64 rho = extract_rho_2x2(R, "copulacdf", scratch);
        (void)stem::stats::copula_cdf_gaussian_2d(
            keel::MatRef<keel::f64>(uv, n, 2), rho,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
        return out;
    }

    Value Xz = Value::forDimsUninit(Dims(n, d), ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n * d; ++i)
        Xz.doubleDataMut()[i] = stem::stats::norm_inv(uv[i], 0.0, 1.0);
    Value mu0 = Value::matrix(1, d, ValueType::DOUBLE, mr);
    Value Pv = mvncdf(Xz, mu0, R, mr);
    Pv.copyAsDouble(out.doubleDataMut());
    return out;
}

Value copulapdf_t(const Value &U, const Value &R, keel::f64 nu, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rm = check_R_dim(R, "copulapdf", scratch);
    const keel::usize d = rm.rows();
    keel::ArrayRef<keel::f64> uv;
    auto [n, dU] = copula_U_argcheck(U, d, "copulapdf", scratch, uv);
    if (!(nu > 0.0))
        throw Error("copulapdf: nu must be positive",
                    0, 0, "copulapdf", "", "numkit:copulapdf:badNu");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;

    const keel::Error err = stem::stats::copula_pdf_t(
        keel::MatRef<keel::f64>(uv, n, d), rm, nu,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n), scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        throw Error("copulapdf: R must be positive definite",
                    0, 0, "copulapdf", "", "numkit:copulapdf:notPD");
    return out;
}

Value copulacdf_t(const Value &U, const Value &R, keel::f64 nu, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rm = check_R_dim(R, "copulacdf", scratch);
    const keel::usize d = rm.rows();
    keel::ArrayRef<keel::f64> uv;
    auto [n, dU] = copula_U_argcheck(U, d, "copulacdf", scratch, uv);
    if (!(nu > 0.0))
        throw Error("copulacdf: nu must be positive",
                    0, 0, "copulacdf", "", "numkit:copulacdf:badNu");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;

    if (d == 2) {
        const keel::f64 rho = extract_rho_2x2(R, "copulacdf", scratch);
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 z1 = stem::stats::t_inv(uv[i], nu);
            const keel::f64 z2 = stem::stats::t_inv(uv[n + i], nu);
            out.doubleDataMut()[i] = bivtcdf(z1, z2, rho, nu, mr);
        }
        return out;
    }

    Value Xz = Value::forDimsUninit(Dims(n, d), ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < n * d; ++i)
        Xz.doubleDataMut()[i] = stem::stats::t_inv(uv[i], nu);
    Value Pv = mvtcdf(Xz, R, nu, 0.005, mr);
    Pv.copyAsDouble(out.doubleDataMut());
    return out;
}

Value copulapdf_clayton(const Value &U, keel::f64 alpha, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> uv;
    auto [n, d] = copula_U_argcheck(U, 2, "copulapdf", scratch, uv);
    if (!(alpha > 0.0))
        throw Error("copulapdf: Clayton alpha must be > 0",
                    0, 0, "copulapdf", "", "numkit:copulapdf:badAlpha");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    (void)stem::stats::copula_pdf_clayton(
        keel::MatRef<keel::f64>(uv, n, 2), alpha,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value copulacdf_clayton(const Value &U, keel::f64 alpha, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> uv;
    auto [n, d] = copula_U_argcheck(U, 2, "copulacdf", scratch, uv);
    if (!(alpha > 0.0))
        throw Error("copulacdf: Clayton alpha must be > 0",
                    0, 0, "copulacdf", "", "numkit:copulacdf:badAlpha");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    (void)stem::stats::copula_cdf_clayton(
        keel::MatRef<keel::f64>(uv, n, 2), alpha,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value copulapdf_frank(const Value &U, keel::f64 alpha, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> uv;
    auto [n, d] = copula_U_argcheck(U, 2, "copulapdf", scratch, uv);
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    (void)stem::stats::copula_pdf_frank(
        keel::MatRef<keel::f64>(uv, n, 2), alpha,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value copulacdf_frank(const Value &U, keel::f64 alpha, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> uv;
    auto [n, d] = copula_U_argcheck(U, 2, "copulacdf", scratch, uv);
    if (alpha == 0.0)
        throw Error("copulacdf: Frank alpha must be non-zero "
                    "(use independence for α = 0)",
                    0, 0, "copulacdf", "", "numkit:copulacdf:badAlpha");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    (void)stem::stats::copula_cdf_frank(
        keel::MatRef<keel::f64>(uv, n, 2), alpha,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value copulapdf_gumbel(const Value &U, keel::f64 alpha, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> uv;
    auto [n, d] = copula_U_argcheck(U, 2, "copulapdf", scratch, uv);
    if (!(alpha >= 1.0))
        throw Error("copulapdf: Gumbel alpha must be ≥ 1",
                    0, 0, "copulapdf", "", "numkit:copulapdf:badAlpha");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    (void)stem::stats::copula_pdf_gumbel(
        keel::MatRef<keel::f64>(uv, n, 2), alpha,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value copulacdf_gumbel(const Value &U, keel::f64 alpha, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> uv;
    auto [n, d] = copula_U_argcheck(U, 2, "copulacdf", scratch, uv);
    if (!(alpha >= 1.0))
        throw Error("copulacdf: Gumbel alpha must be ≥ 1",
                    0, 0, "copulacdf", "", "numkit:copulacdf:badAlpha");
    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    (void)stem::stats::copula_cdf_gumbel(
        keel::MatRef<keel::f64>(uv, n, 2), alpha,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

} // namespace numkit::stats
