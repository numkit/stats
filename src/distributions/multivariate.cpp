// toolboxes/stats/src/distributions/multivariate.cpp
//
// Multivariate distribution random / cdf Value wrappers, delegating Cholesky
// and multivariate integration to keel::linalg and stem::stats.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/tuple.h>
#include <stem/stats.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/stats/distributions/gamma_dist.hpp>
#include <numkit/stats/distributions/multivariate.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "dist_helpers.hpp"
#include "multivariate_detail.hpp"

namespace numkit::stats {

namespace {
void mvnrnd_argcheck(const Value &Sigma)
{
    if (Sigma.dims().rows() != Sigma.dims().cols())
        throw Error("mvnrnd: Sigma must be square",
                    0, 0, "mvnrnd", "", "numkit:mvnrnd:notSquare");
}
} // namespace

Value mvnrnd(::numkit::ops::RngContext &rng, const Value &mu, const Value &Sigma, keel::usize n,
             keel::Allocator *mr)
{
    mvnrnd_argcheck(Sigma);
    const keel::usize d = Sigma.dims().rows();
    if (d == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    keel::usize muN = 1;
    if (!mu.isScalar()) {
        if (mu.dims().rows() == d && mu.dims().cols() == 1) muN = 1;
        else if (mu.dims().rows() == 1 && mu.dims().cols() == d) muN = 1;
        else if (mu.dims().cols() == d) muN = mu.dims().rows();
        else
            throw Error("mvnrnd: mu must be 1×d, d×1, or n×d",
                        0, 0, "mvnrnd", "", "numkit:mvnrnd:badMu");
    }

    if (n == 0) n = keel::max(muN, keel::usize(1));
    if (muN > 1 && n != muN)
        throw Error("mvnrnd: n must equal rows(mu) when mu is matrix",
                    0, 0, "mvnrnd", "", "numkit:mvnrnd:nMismatch");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> L = cholLowerColMajor(Sigma.viewDouble(scratch), d, scratch.allocator());
    const keel::ArrayRef<keel::f64> muView = mu.viewDouble(scratch);

    auto out = Value::matrix(n, d, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    keel::Array<keel::f64> Z(n * d, scratch.allocator());
    for (keel::usize k = 0; k < d; ++k)
        for (keel::usize r = 0; r < n; ++r)
            Z[r + k * n] = rng.nextNormal();

    // out = Z * L' + mu  (Z is n×d col-major, L is d×d lower col-major)
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                             keel::linalg::MatrixTranspose::Trans,
                             n, d, d, 1.0, Z.data(), n, L.data(), d, 0.0, od, n);
    for (keel::usize j = 0; j < d; ++j) {
        for (keel::usize r = 0; r < n; ++r) {
            const keel::f64 mij = mu.isScalar() ? muView[0]
                                : (muN == 1 ? muView[j] : muView[j * muN + r]);
            od[j * n + r] += mij;
        }
    }
    return out;
}

Value mvncdf(const Value &X, const Value &mu, const Value &Sigma,
             keel::Allocator *mr)
{
    const keel::usize n = X.dims().rows();
    const keel::usize d = X.dims().cols();
    if (d == 0)
        throw Error("mvncdf: X must have at least 1 column",
                    0, 0, "mvncdf", "", "numkit:mvncdf:badX");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> muv(d, 0.0, scratch.allocator());
    if (!mu.isEmpty()) {
        if (mu.numel() != d)
            throw Error("mvncdf: mu must have length d",
                        0, 0, "mvncdf", "", "numkit:mvncdf:shapeMu");
        mu.copyAsDouble(muv.as_mut_ref());
    }

    keel::Array<keel::f64> L(d * d, 0.0, scratch.allocator());
    if (Sigma.isEmpty()) {
        for (keel::usize i = 0; i < d; ++i) L[i + i * d] = 1.0;
    } else {
        if (Sigma.dims().rows() != d || Sigma.dims().cols() != d)
            throw Error("mvncdf: Sigma must be d × d",
                        0, 0, "mvncdf", "", "numkit:mvncdf:shapeSigma");
        L = cholLowerColMajor(Sigma.viewDouble(scratch), d, scratch.allocator());
    }

    const keel::ArrayRef<keel::f64> xv = X.viewDouble(scratch);
    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();

    if (d == 1) {
        const keel::f64 sd = L[0];
        for (keel::usize i = 0; i < n; ++i)
            od[i] = phiCdf((xv[i] - muv[0]) / sd);
        return out;
    }
    if (d == 2) {
        const keel::ArrayRef<keel::f64> sv = Sigma.isEmpty() ? keel::ArrayRef<keel::f64>{} : Sigma.viewDouble(scratch);
        const keel::f64 s1 = Sigma.isEmpty() ? 1.0 : keel::sqrt(sv[0]);
        const keel::f64 s2 = Sigma.isEmpty() ? 1.0 : keel::sqrt(sv[3]);
        const keel::f64 s12 = Sigma.isEmpty() ? 0.0 : sv[2];
        const keel::f64 rho = (s1 > 0 && s2 > 0) ? s12 / (s1 * s2) : 0.0;
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 h = (xv[0 * n + i] - muv[0]) / s1;
            const keel::f64 k = (xv[1 * n + i] - muv[1]) / s2;
            od[i] = bivariateCdf(h, k, rho);
        }
        return out;
    }

    keel::Array<keel::f64> a(d, -keel::Limits<keel::f64>::infinity(), scratch.allocator());
    keel::Array<keel::f64> b(d, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) {
        for (keel::usize j = 0; j < d; ++j)
            b[j] = xv[j * n + i] - muv[j];
        od[i] = genzSovCdfColMajor(L.data(), d, a.data(), b.data(), 10000, 1e-5, scratch.allocator());
    }
    return out;
}

Value mvtrnd(::numkit::ops::RngContext &rng, const Value &C, keel::f64 df, keel::usize n,
             keel::Allocator *mr)
{
    if (!(df > 0.0))
        throw Error("mvtrnd: df must be positive",
                    0, 0, "mvtrnd", "", "numkit:mvtrnd:badDf");
    if (C.dims().rows() != C.dims().cols())
        throw Error("mvtrnd: C must be square",
                    0, 0, "mvtrnd", "", "numkit:mvtrnd:notSquare");
    const keel::usize d = C.dims().rows();
    if (d == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> L = cholLowerColMajor(C.viewDouble(scratch), d, scratch.allocator());

    auto out = Value::matrix(n, d, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto &gen = rng;

    keel::Array<keel::f64> z(d, 0.0, scratch.allocator());
    for (keel::usize r = 0; r < n; ++r) {
        for (keel::usize k = 0; k < d; ++k) z[k] = keel::random::normal_f64(gen);
        const keel::f64 scale = keel::sqrt(df / keel::random::chi_squared_f64(gen, df));
        for (keel::usize j = 0; j < d; ++j) {
            keel::f64 v = 0.0;
            for (keel::usize k = 0; k <= j; ++k) v += L[j + k * d] * z[k];
            od[j * n + r] = v * scale;
        }
    }
    return out;
}

Value mnrnd(::numkit::ops::RngContext &rng, keel::usize N, const Value &P, keel::usize m,
            keel::Allocator *mr)
{
    const keel::usize k = P.numel();
    if (k == 0)
        throw Error("mnrnd: P must be a non-empty probability vector",
                    0, 0, "mnrnd", "", "numkit:mnrnd:emptyP");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> pv = P.viewDouble(scratch);
    keel::Array<keel::f64> cdf(k, 0.0, scratch.allocator());
    keel::f64 sumP = 0.0;
    bool anyNan = false;
    for (keel::usize i = 0; i < k; ++i) {
        const keel::f64 pi = pv[i];
        if (keel::is_nan(pi)) { anyNan = true; continue; }
        if (pi < 0.0)
            throw Error("mnrnd: probabilities must be non-negative",
                        0, 0, "mnrnd", "", "numkit:mnrnd:negProb");
        sumP += pi;
        cdf[i] = sumP;
    }
    if (anyNan) {
        auto out = Value::matrix(m, k, ValueType::DOUBLE, mr);
        keel::fill_n(out.doubleDataMut(), m * k, keel::Limits<keel::f64>::quiet_nan());
        return out;
    }
    if (!(sumP > 0.0))
        throw Error("mnrnd: sum(P) must be positive",
                    0, 0, "mnrnd", "", "numkit:mnrnd:zeroP");
    for (auto &c : cdf) c /= sumP;

    auto out = Value::matrix(m, k, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto &gen = rng;

    keel::Array<keel::usize> counts(k, 0, scratch.allocator());
    for (keel::usize r = 0; r < m; ++r) {
        keel::fill(counts.begin(), counts.end(), 0u);
        for (keel::usize t = 0; t < N; ++t) {
            const keel::f64 u = gen.nextUniform();
            keel::usize cat = k - 1;
            for (keel::usize i = 0; i < k; ++i) {
                if (u <= cdf[i]) { cat = i; break; }
            }
            ++counts[cat];
        }
        for (keel::usize j = 0; j < k; ++j)
            od[j * m + r] = keel::as<keel::f64>(counts[j]);
    }
    return out;
}

keel::Tuple<Value, Value>
wishrnd_factor(::numkit::ops::RngContext &rng, const Value &Sigma, keel::f64 df, const Value &D_in,
               keel::Allocator *mr)
{
    if (Sigma.dims().rows() != Sigma.dims().cols())
        throw Error("wishrnd: Sigma must be square",
                    0, 0, "wishrnd", "", "numkit:wishrnd:notSquare");
    const keel::usize d = Sigma.dims().rows();
    if (d == 0) {
        return {Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::matrix(0, 0, ValueType::DOUBLE, mr)};
    }
    if (!(df > keel::as<keel::f64>(d) - 1.0))
        throw Error("wishrnd: df must exceed p - 1",
                    0, 0, "wishrnd", "", "numkit:wishrnd:badDf");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    // L is d×d lower-triangular column-major: Sigma = L * L'
    keel::Array<keel::f64> L(d * d, 0.0, scratch.allocator());
    if (!D_in.isEmpty()) {
        if (D_in.dims().rows() != d || D_in.dims().cols() != d)
            throw Error("wishrnd: D must be p × p",
                        0, 0, "wishrnd", "", "numkit:wishrnd:shapeD");
        const keel::ArrayRef<keel::f64> dv = D_in.viewDouble(scratch);
        for (keel::usize c = 0; c < d; ++c)
            for (keel::usize r = c; r < d; ++r)
                L[r + c * d] = dv[c + r * d]; // D upper-tri => L = D'
    } else {
        L = cholLowerColMajor(Sigma.viewDouble(scratch), d, scratch.allocator());
    }

    auto D = Value::matrix(d, d, ValueType::DOUBLE, mr);
    keel::f64 *dd = D.doubleDataMut();
    for (keel::usize c = 0; c < d; ++c)
        for (keel::usize r = 0; r < d; ++r)
            dd[r + c * d] = (r <= c) ? L[c + r * d] : 0.0;

    if (df <= 81.0 + keel::as<keel::f64>(d) && df == keel::floor(df)) {
        auto W = Value::matrix(d, d, ValueType::DOUBLE, mr);
        const keel::usize m = keel::as<keel::usize>(df);
        keel::Array<keel::f64> X(m * d, 0.0, scratch.allocator());
        for (keel::usize c = 0; c < d; ++c)
            for (keel::usize r = 0; r < m; ++r)
                X[r + c * m] = rng.nextNormal();
        keel::Array<keel::f64> XD(m * d, 0.0, scratch.allocator());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                                 keel::linalg::MatrixTranspose::Trans,
                                 m, d, d, 1.0, X.data(), m, L.data(), d, 0.0, XD.data(), m);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 d, d, m, 1.0, XD.data(), m, XD.data(), m, 0.0, W.doubleDataMut(), d);
        return {keel::move(W), keel::move(D)};
    }

    auto &gen = rng;
    keel::Array<keel::f64> B(d * d, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < d; ++i) {
        const keel::f64 dfi = df - keel::as<keel::f64>(i);
        B[i + i * d] = keel::sqrt(keel::random::chi_squared_f64(gen, dfi));
        for (keel::usize j = 0; j < i; ++j)
            B[i + j * d] = keel::random::normal_f64(gen);
    }

    keel::Array<keel::f64> M(d * d, 0.0, scratch.allocator());
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                             keel::linalg::MatrixTranspose::NoTrans,
                             d, d, d, 1.0, L.data(), d, B.data(), d, 0.0, M.data(), d);
    auto W = Value::matrix(d, d, ValueType::DOUBLE, mr);
    keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                             keel::linalg::MatrixTranspose::Trans,
                             d, d, d, 1.0, M.data(), d, M.data(), d, 0.0, W.doubleDataMut(), d);
    return {keel::move(W), keel::move(D)};
}

Value wishrnd(::numkit::ops::RngContext &rng, const Value &Sigma, keel::f64 df,
              keel::Allocator *mr)
{
    return keel::get<0>(wishrnd_factor(rng, Sigma, df, Value::Empty, mr));
}

keel::Tuple<Value, Value>
iwishrnd_factor(::numkit::ops::RngContext &rng, const Value &Tau, keel::f64 df, const Value &DI_in,
                keel::Allocator *mr)
{
    if (Tau.dims().rows() != Tau.dims().cols())
        throw Error("iwishrnd: Tau must be square",
                    0, 0, "iwishrnd", "", "numkit:iwishrnd:notSquare");
    const keel::usize d = Tau.dims().rows();
    if (d == 0) {
        return {Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::matrix(0, 0, ValueType::DOUBLE, mr)};
    }
    if (!(df > keel::as<keel::f64>(d) - 1.0))
        throw Error("iwishrnd: df must exceed p - 1",
                    0, 0, "iwishrnd", "", "numkit:iwishrnd:badDf");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    // L is d×d lower-triangular column-major: inv(Tau) = L * L' or DI' * DI
    keel::Array<keel::f64> L(d * d, 0.0, scratch.allocator());
    if (!DI_in.isEmpty()) {
        if (DI_in.dims().rows() != d || DI_in.dims().cols() != d)
            throw Error("iwishrnd: DI must be p × p",
                        0, 0, "iwishrnd", "", "numkit:iwishrnd:shapeDI");
        const keel::ArrayRef<keel::f64> div = DI_in.viewDouble(scratch);
        for (keel::usize c = 0; c < d; ++c)
            for (keel::usize r = c; r < d; ++r)
                L[r + c * d] = div[r + c * d];
    } else {
        keel::Array<keel::f64> invTau = spdInvViaCholColMajor(Tau.viewDouble(scratch), d, scratch.allocator());
        L = cholLowerColMajor(invTau.as_ref(), d, scratch.allocator());
    }

    keel::Array<keel::f64> Y(d * d, 0.0, scratch.allocator());
    if (df <= 81.0 + keel::as<keel::f64>(d) && df == keel::floor(df)) {
        const keel::usize m = keel::as<keel::usize>(df);
        keel::Array<keel::f64> X(m * d, 0.0, scratch.allocator());
        for (keel::usize c = 0; c < d; ++c)
            for (keel::usize r = 0; r < m; ++r)
                X[r + c * m] = rng.nextNormal();
        keel::Array<keel::f64> XL(m * d, 0.0, scratch.allocator());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 m, d, d, 1.0, X.data(), m, L.data(), d, 0.0, XL.data(), m);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 d, d, m, 1.0, XL.data(), m, XL.data(), m, 0.0, Y.data(), d);
    } else {
        keel::Array<keel::f64> B(d * d, 0.0, scratch.allocator());
        for (keel::usize i = 0; i < d; ++i) {
            const keel::f64 dfi = df - keel::as<keel::f64>(i);
            B[i + i * d] = keel::sqrt(2.0 * randg(rng, dfi * 0.5, 1, 1, mr).toScalar());
        }
        for (keel::usize j = 1; j < d; ++j)
            for (keel::usize i = 0; i < j; ++i)
                B[j + i * d] = rng.nextNormal();
        keel::Array<keel::f64> M(d * d, 0.0, scratch.allocator());
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 d, d, d, 1.0, L.data(), d, B.data(), d, 0.0, M.data(), d);
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                                 keel::linalg::MatrixTranspose::Trans,
                                 d, d, d, 1.0, M.data(), d, M.data(), d, 0.0, Y.data(), d);
    }

    keel::Array<keel::f64> wFlat = spdInvViaCholColMajor(Y.as_ref(), d, scratch.allocator());
    Value W = Value::fromBuffer(Dims{d, d}, wFlat.as_ref(), ValueType::DOUBLE, mr);
    Value DI = Value::fromBuffer(Dims{d, d}, L.as_ref(), ValueType::DOUBLE, mr);
    return {keel::move(W), keel::move(DI)};
}

Value iwishrnd(::numkit::ops::RngContext &rng, const Value &Tau, keel::f64 df,
               keel::Allocator *mr)
{
    return keel::get<0>(iwishrnd_factor(rng, Tau, df, Value::Empty, mr));
}

Value mvtcdf(const Value &X, const Value &C, keel::f64 df, keel::f64 tol,
             keel::Allocator *mr)
{
    if (!(df > 0.0))
        throw Error("mvtcdf: df must be positive",
                    0, 0, "mvtcdf", "", "numkit:mvtcdf:badDf");
    auto [d, n] = mvtcdf_shape_check(X, C, "mvtcdf");
    if (d == 0) return Value::matrix(0, 1, ValueType::DOUBLE, mr);

    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    keel::f64 *od = out.doubleDataMut();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = X.viewDouble(scratch);
    if (d == 1) {
        for (keel::usize i = 0; i < n; ++i)
            od[i] = stem::stats::t_cdf(xv[i], df);
        return out;
    }

    keel::Array<keel::f64> L = cholLowerColMajor(C.viewDouble(scratch), d, scratch.allocator());
    const keel::MatRef<keel::f64> lMat(L.as_ref(), d, d);
    const keel::i32 N = mvtcdf_N_from_tol(tol);
    keel::Array<keel::f64> xl(d, -keel::Limits<keel::f64>::infinity(), scratch.allocator());
    keel::Array<keel::f64> xu(d, 0.0, scratch.allocator());

    for (keel::usize row = 0; row < n; ++row) {
        for (keel::usize j = 0; j < d; ++j)
            xu[j] = X.isScalar() ? xv[0] : xv[j * n + row];
        od[row] = stem::stats::mvtcdf_mc(lMat, df, xl.as_ref(), xu.as_ref(),
                                         N, 12345ULL + row, scratch.allocator())
                      .value_or(keel::Limits<keel::f64>::quiet_nan());
    }
    return out;
}

Value mvtcdf_box(const Value &Lb, const Value &Ub, const Value &C, keel::f64 df,
                 keel::f64 tol, keel::Allocator *mr)
{
    if (!(df > 0.0))
        throw Error("mvtcdf: df must be positive",
                    0, 0, "mvtcdf", "", "numkit:mvtcdf:badDf");
    auto [d, n] = mvtcdf_shape_check(Lb, C, "mvtcdf");
    if (d == 0) return Value::matrix(0, 1, ValueType::DOUBLE, mr);
    if (Ub.numel() != Lb.numel())
        throw Error("mvtcdf: L and U must have the same shape",
                    0, 0, "mvtcdf", "", "numkit:mvtcdf:shapeUL");

    auto out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return out;
    keel::f64 *od = out.doubleDataMut();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> lv = Lb.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> uv = Ub.viewDouble(scratch);
    if (d == 1) {
        auto cdf_one = [df](keel::f64 x) -> keel::f64 {
            if (keel::is_inf(x)) return (x > 0) ? 1.0 : 0.0;
            return stem::stats::t_cdf(x, df);
        };
        for (keel::usize i = 0; i < n; ++i)
            od[i] = keel::max(0.0, cdf_one(uv[i]) - cdf_one(lv[i]));
        return out;
    }

    keel::Array<keel::f64> Lc = cholLowerColMajor(C.viewDouble(scratch), d, scratch.allocator());
    const keel::MatRef<keel::f64> lMat(Lc.as_ref(), d, d);
    const keel::i32 N = mvtcdf_N_from_tol(tol);
    keel::Array<keel::f64> xl(d, 0.0, scratch.allocator());
    keel::Array<keel::f64> xu(d, 0.0, scratch.allocator());

    for (keel::usize row = 0; row < n; ++row) {
        for (keel::usize j = 0; j < d; ++j) {
            xl[j] = Lb.isScalar() ? lv[0] : lv[j * n + row];
            xu[j] = Ub.isScalar() ? uv[0] : uv[j * n + row];
        }
        od[row] = stem::stats::mvtcdf_mc(lMat, df, xl.as_ref(), xu.as_ref(),
                                         N, 12345ULL + row, scratch.allocator())
                      .value_or(keel::Limits<keel::f64>::quiet_nan());
    }
    return out;
}

} // namespace numkit::stats
