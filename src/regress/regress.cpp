// modules/stats/src/regress/regress.cpp
//
// OLS (regress), weighted/generalized least squares (lscov), and Ridge
// regression, delegating numerical kernels to stem::stats.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <numkit/stats/regress/regress.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "regress_detail.hpp"

namespace numkit::stats {

namespace {

void regress_full_argcheck(const Value &y, const Value &X)
{
    const keel::usize N = y.numel();
    const keel::usize p = X.dims().cols();
    if (X.dims().rows() != N || N == 0 || p == 0)
        throw Error("regress: X must be N×p with same N as y",
                    0, 0, "regress", "", "numkit:regress:size");
}

void lscov_argcheck(const Value &A, const Value &b, const Value &w)
{
    const keel::usize N = b.numel();
    const keel::usize p = A.dims().cols();
    if (A.dims().rows() != N || N == 0 || p == 0)
        throw Error("lscov: A must be N×p with same N as b",
                    0, 0, "lscov", "", "numkit:lscov:size");
    if (!w.isEmpty()) {
        const bool isVecN = (w.numel() == N);
        const bool isMatNN = (w.dims().rows() == N && w.dims().cols() == N);
        if (!isVecN && !isMatNN)
            throw Error("lscov: w must be a length-N vector or N×N covariance matrix",
                        0, 0, "lscov", "", "numkit:lscov:w");
    }
}

void ridge_argcheck(const Value &y, const Value &X, const Value &kVec)
{
    const keel::usize N = y.numel();
    const keel::usize p = X.dims().cols();
    if (X.dims().rows() != N || N == 0 || p == 0)
        throw Error("ridge: X must be N×p with same N as y",
                    0, 0, "ridge", "", "numkit:ridge:size");
    if (kVec.numel() == 0)
        throw Error("ridge: k must be non-empty",
                    0, 0, "ridge", "", "numkit:ridge:k");
}

} // namespace

keel::Tuple<Value, Value, Value, Value, Value>
regress_full(const Value &y, const Value &X, keel::f64 alpha, keel::Allocator *mr)
{
    regress_full_argcheck(y, X);
    const keel::usize N = y.numel();
    const keel::usize p = X.dims().cols();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = y.viewDouble(scratch);
    const auto xv = X.viewMatDouble(scratch);

    Value bV     = Value::matrix(p, 1, ValueType::DOUBLE, mr);
    Value bintV  = Value::matrix(p, 2, ValueType::DOUBLE, mr);
    Value rV     = Value::matrix(N, 1, ValueType::DOUBLE, mr);
    Value rintV  = Value::matrix(N, 2, ValueType::DOUBLE, mr);
    Value statsV = Value::matrix(1, 4, ValueType::DOUBLE, mr);

    const auto rs_res = stem::stats::regress(
        xv, yv, alpha,
        keel::MutArrayRef<keel::f64>(bV.doubleDataMut(), p),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bintV.doubleDataMut(), 2 * p), p, 2),
        keel::MutArrayRef<keel::f64>(rV.doubleDataMut(), N),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(rintV.doubleDataMut(), 2 * N), N, 2),
        scratch.allocator());
    if (rs_res.is_err() && rs_res.error().code == keel::ErrorCode::Singular)
        throw Error("regress: design matrix is rank-deficient",
                    0, 0, "regress", "", "numkit:regress:rank");

    const stem::stats::RegressStats rs = rs_res.value_or(stem::stats::RegressStats{});
    keel::f64 *sd = statsV.doubleDataMut();
    sd[0] = rs.r2;
    sd[1] = rs.f;
    sd[2] = rs.p_f;
    sd[3] = rs.sigma2;
    return {keel::move(bV), keel::move(bintV), keel::move(rV), keel::move(rintV), keel::move(statsV)};
}

keel::Tuple<Value, Value, Value, Value>
regress(const Value &y, const Value &X, keel::f64 alpha, keel::Allocator *mr)
{
    auto [b, bint, r, rint, stats] = regress_full(y, X, alpha, mr);
    (void)rint;
    return {keel::move(b), keel::move(bint), keel::move(r), keel::move(stats)};
}

keel::Tuple<Value, Value, Value, Value>
lscov(const Value &A, const Value &b, const Value &w, keel::Allocator *mr)
{
    lscov_argcheck(A, b, w);
    const keel::usize N = b.numel();
    const keel::usize p = A.dims().cols();
    const bool weighted = !w.isEmpty();
    const bool fullCov = weighted && (w.dims().rows() == N && w.dims().cols() == N && N > 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto a_view = A.viewMatDouble(scratch);
    const auto bv = b.viewDouble(scratch);
    const auto wv = weighted ? w.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};

    Value xV    = Value::matrix(p, 1, ValueType::DOUBLE, mr);
    Value stdxV = Value::matrix(p, 1, ValueType::DOUBLE, mr);
    Value SV    = Value::matrix(p, p, ValueType::DOUBLE, mr);

    const keel::MutArrayRef<keel::f64> x_out(xV.doubleDataMut(), p);
    const keel::MutArrayRef<keel::f64> stdx_out(stdxV.doubleDataMut(), p);
    const keel::MutMatRef<keel::f64> s_out(
        keel::MutArrayRef<keel::f64>(SV.doubleDataMut(), p * p), p, p);

    keel::Result<keel::f64> mse_res = fullCov
        ? stem::stats::lscov(a_view, bv, keel::MatRef<keel::f64>(wv, N, N),
                             x_out, stdx_out, s_out, scratch.allocator())
        : (weighted
            ? stem::stats::lscov(a_view, bv, wv,
                                 x_out, stdx_out, s_out, scratch.allocator())
            : stem::stats::lscov(a_view, bv,
                                 x_out, stdx_out, s_out, scratch.allocator()));
    if (mse_res.is_err()) {
        if (mse_res.error().code == keel::ErrorCode::InvalidArgument)
            throw Error("lscov: covariance matrix V must be symmetric positive definite",
                        0, 0, "lscov", "", "numkit:lscov:covNotSPD");
        if (mse_res.error().code == keel::ErrorCode::Singular)
            throw Error("lscov: design matrix is rank-deficient",
                        0, 0, "lscov", "", "numkit:lscov:rank");
    }

    const keel::f64 mse = mse_res.value_or(0.0);
    return {keel::move(xV), keel::move(stdxV), Value::scalar(mse, mr), keel::move(SV)};
}

Value ridge(const Value &y, const Value &X, const Value &kVec, bool scaled, keel::Allocator *mr)
{
    ridge_argcheck(y, X, kVec);
    const keel::usize p = X.dims().cols();
    const keel::usize Nk = kVec.numel();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = y.viewDouble(scratch);
    const auto xv = X.viewMatDouble(scratch);
    const auto kv = kVec.viewDouble(scratch);

    const keel::usize outRows = scaled ? p : (p + 1);
    Value B = Value::matrix(outRows, Nk, ValueType::DOUBLE, mr);
    const keel::Error err = stem::stats::ridge(
        xv, yv, kv, scaled,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(B.doubleDataMut(), outRows * Nk), outRows, Nk),
        scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        throw Error("ridge: regularised normal equations not PD",
                    0, 0, "ridge", "", "numkit:ridge:psd");
    return B;
}

} // namespace numkit::stats
