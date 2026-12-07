// toolboxes/stats/src/regress/nlinfit.cpp
//
// Nonlinear least-squares fit via Levenberg-Marquardt + parameter and
// prediction confidence intervals, using keel::linalg::blas for J'J / J'r.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <stem/stats.h>
#include <numkit/stats/regress/regress.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/fn_handle.hpp>

namespace numkit::stats {

namespace {

keel::Array<keel::f64> toFlatDouble(const Value &v)
{
    keel::Array<keel::f64> out(v.numel());
    v.copyAsDouble(out.as_mut_ref());
    return out;
}

Value flatToMatrix(const keel::f64 *data, keel::usize rows, keel::usize cols,
                   keel::Allocator *mr)
{
    return Value::fromBuffer(Dims{rows, cols}, keel::ArrayRef<keel::f64>(data, rows * cols),
                             ValueType::DOUBLE, mr);
}

keel::Array<keel::f64> evalModel(FnHandle model, keel::ArrayRef<keel::f64> beta,
                                 keel::usize p, const Value &X,
                                 keel::Allocator *mr)
{
    auto betaVal = flatToMatrix(beta.data(), p, 1, mr);
    keel::StaticArray<Value, 2> argv{ betaVal, X };
    Value yhat;
    model(keel::ArrayRef<Value>(argv.data(), 2), keel::MutArrayRef<Value>(&yhat, 1), mr);
    return toFlatDouble(yhat);
}

keel::Array<keel::f64> numericalJacobian(FnHandle model,
                                         keel::ArrayRef<keel::f64> beta,
                                         keel::usize n, keel::usize p,
                                         const Value &X,
                                         keel::Allocator *mr)
{
    keel::Array<keel::f64> J(n * p);
    keel::Array<keel::f64> bplus(beta), bminus(beta);
    for (keel::usize j = 0; j < p; ++j) {
        const keel::f64 scale = keel::max(keel::abs(beta[j]), 1.0);
        const keel::f64 h = 1e-7 * scale;
        bplus[j]  = beta[j] + h;
        bminus[j] = beta[j] - h;
        auto fp = evalModel(model, bplus.as_ref(),  p, X, mr);
        auto fm = evalModel(model, bminus.as_ref(), p, X, mr);
        bplus[j]  = beta[j];
        bminus[j] = beta[j];
        const keel::f64 inv2h = 1.0 / (2.0 * h);
        for (keel::usize i = 0; i < n; ++i)
            J[j * n + i] = (fp[i] - fm[i]) * inv2h;
    }
    return J;
}

// Compute (J' · J + λ · diag(J' · J)) · dβ = J' · r via BLAS + keel::linalg::solve.
keel::Array<keel::f64> lmStep(keel::ArrayRef<keel::f64> J,
                              keel::usize n, keel::usize p,
                              keel::ArrayRef<keel::f64> r,
                              keel::f64 lambda)
{
    keel::Array<keel::f64> M(p * p, 0.0);
    if (n > 0)
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 p, p, n, 1.0, J.data(), n, J.data(), n, 0.0, M.data(), p);
    for (keel::usize i = 0; i < p; ++i)
        M[i + i * p] *= (1.0 + lambda);
    keel::Array<keel::f64> g(p, 0.0);
    if (n > 0)
        keel::linalg::blas::gemv(keel::linalg::MatrixTranspose::Trans,
                                 n, p, 1.0, J.data(), n, r.data(), 1, 0.0, g.data(), 1);
    keel::Array<keel::f64> step(p, 0.0);
    if (!keel::linalg::solve(keel::MatRef<keel::f64>(M.as_ref(), p, p),
                             g.as_ref(), step.as_mut_ref()).is_ok())
        return keel::Array<keel::f64>(p, 0.0);
    return step;
}

keel::Array<keel::f64> invJtJ(keel::ArrayRef<keel::f64> J,
                              keel::usize n, keel::usize p)
{
    keel::Array<keel::f64> M(p * p, 0.0);
    if (n > 0)
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::Trans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 p, p, n, 1.0, J.data(), n, J.data(), n, 0.0, M.data(), p);
    keel::Array<keel::f64> Inv(p * p, 0.0);
    if (!keel::linalg::inv(keel::MatRef<keel::f64>(M.as_ref(), p, p),
                           keel::MutMatRef<keel::f64>(Inv.as_mut_ref(), p, p)).is_ok())
        return keel::Array<keel::f64>(p * p, keel::Limits<keel::f64>::quiet_nan());
    return Inv;
}

void nlinfit_argcheck(keel::usize p)
{
    if (p == 0)
        throw Error("nlinfit: beta0 cannot be empty",
                    0, 0, "nlinfit", "", "numkit:nlinfit:emptyBeta0");
}

} // namespace

NlinfitResult nlinfit(const Value &X, const Value &y,
                      FnHandle model, const Value &beta0,
                      keel::Allocator *mr)
{
    const keel::usize n = y.numel();
    const keel::usize p = beta0.numel();
    nlinfit_argcheck(p);

    keel::Array<keel::f64> beta = toFlatDouble(beta0);
    keel::Array<keel::f64> yv = toFlatDouble(y);

    auto compute_r = [&](keel::ArrayRef<keel::f64> b) {
        auto yhat = evalModel(model, b, p, X, mr);
        keel::Array<keel::f64> r(n);
        keel::vmath::sub(yv.as_ref(), yhat.as_ref(), r.as_mut_ref());
        return r;
    };
    keel::Array<keel::f64> rv = compute_r(beta.as_ref());
    keel::f64 sse = keel::linalg::blas::dot(n, rv.data(), rv.data());

    keel::f64 lambda = 1e-3;
    const keel::i32 maxIter = 200;
    const keel::f64 tolFun = 1e-10;
    const keel::f64 tolX   = 1e-10;

    keel::Array<keel::f64> J;
    for (keel::i32 iter = 0; iter < maxIter; ++iter) {
        J = numericalJacobian(model, beta.as_ref(), n, p, X, mr);
        auto dbeta = lmStep(J.as_ref(), n, p, rv.as_ref(), lambda);

        keel::Array<keel::f64> betaNew(p);
        keel::vmath::add(beta.as_ref(), dbeta.as_ref(), betaNew.as_mut_ref());
        const keel::f64 stepNorm2 = keel::linalg::blas::dot(p, dbeta.data(), dbeta.data());
        const keel::f64 betaNorm2 = keel::linalg::blas::dot(p, betaNew.data(), betaNew.data());

        auto rNew = compute_r(betaNew.as_ref());
        const keel::f64 sseNew = keel::linalg::blas::dot(n, rNew.data(), rNew.data());

        if (sseNew < sse) {
            const keel::f64 rel = keel::sqrt(stepNorm2) / (keel::sqrt(betaNorm2) + 1e-12);
            const keel::f64 relF = (sse - sseNew) / (sse + 1e-12);
            beta = keel::move(betaNew);
            rv   = keel::move(rNew);
            sse  = sseNew;
            lambda *= 0.1;
            if (rel < tolX || relF < tolFun) break;
        } else {
            lambda *= 10.0;
            if (lambda > 1e16) break;
        }
    }

    J = numericalJacobian(model, beta.as_ref(), n, p, X, mr);

    const keel::f64 mse = (n > p) ? sse / keel::as<keel::f64>(n - p) : sse;
    auto CovB = invJtJ(J.as_ref(), n, p);
    keel::linalg::blas::scal(p * p, mse, CovB.data());

    NlinfitResult out;
    out.beta = flatToMatrix(beta.data(), p, 1, mr);
    out.R    = flatToMatrix(rv.data(),   n, 1, mr);
    out.J    = flatToMatrix(J.data(),    n, p, mr);
    out.CovB = flatToMatrix(CovB.data(), p, p, mr);
    out.MSE  = Value::scalar(mse, mr);
    return out;
}

Value nlparci(const Value &beta, const Value &R, const Value &J,
              keel::f64 alpha, keel::Allocator *mr)
{
    const keel::usize p = beta.numel();
    const keel::usize n = R.numel();
    if (J.dims().rows() != n || J.dims().cols() != p)
        throw Error("nlparci: J must be (n × p) consistent with R, beta",
                    0, 0, "nlparci", "", "numkit:nlparci:shapeMismatch");
    if (n <= p)
        throw Error("nlparci: need n > p degrees of freedom",
                    0, 0, "nlparci", "", "numkit:nlparci:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> rv = R.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = beta.viewDouble(scratch);
    const keel::f64 sse = keel::linalg::blas::dot(n, rv.data(), rv.data());
    const keel::f64 mse = sse / keel::as<keel::f64>(n - p);

    auto Inv = invJtJ(J.viewDouble(scratch), n, p);
    const keel::f64 tcrit = stem::stats::t_inv(1.0 - alpha / 2.0, keel::as<keel::f64>(n - p));

    auto out = Value::matrix(p, 2, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < p; ++i) {
        const keel::f64 se = keel::sqrt(mse * Inv[i * p + i]);
        od[0 * p + i] = bv[i] - tcrit * se;
        od[1 * p + i] = bv[i] + tcrit * se;
    }
    return out;
}

keel::Tuple<Value, Value>
nlpredci(FnHandle model, const Value &X, const Value &beta,
         const Value &R, const Value &J,
         keel::f64 alpha,
         keel::Allocator *mr)
{
    const keel::usize p = beta.numel();
    const keel::usize n = R.numel();
    const keel::usize m = X.dims().rows();
    if (J.dims().rows() != n || J.dims().cols() != p)
        throw Error("nlpredci: J must be (n × p) consistent with R, beta",
                    0, 0, "nlpredci", "", "numkit:nlpredci:shapeMismatch");
    if (n <= p)
        throw Error("nlpredci: need n > p degrees of freedom",
                    0, 0, "nlpredci", "", "numkit:nlpredci:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> rv = R.viewDouble(scratch);
    const keel::f64 sse = keel::linalg::blas::dot(n, rv.data(), rv.data());
    const keel::f64 mse = sse / keel::as<keel::f64>(n - p);
    auto Inv = invJtJ(J.viewDouble(scratch), n, p);

    auto betaFlat = toFlatDouble(beta);
    auto ypredFlat = evalModel(model, betaFlat.as_ref(), p, X, mr);
    auto Jq = numericalJacobian(model, betaFlat.as_ref(), m, p, X, mr);

    // tmp = Jq * Inv (m × p)
    keel::Array<keel::f64> jqInv(m * p, 0.0, scratch.allocator());
    if (m > 0)
        keel::linalg::blas::gemm(keel::linalg::MatrixTranspose::NoTrans,
                                 keel::linalg::MatrixTranspose::NoTrans,
                                 m, p, p, 1.0, Jq.data(), m, Inv.data(), p, 0.0, jqInv.data(), m);

    const keel::f64 tcrit = stem::stats::t_inv(1.0 - alpha / 2.0, keel::as<keel::f64>(n - p));
    auto ypred = flatToMatrix(ypredFlat.data(), m, 1, mr);
    auto delta = Value::matrix(m, 1, ValueType::DOUBLE, mr);
    keel::f64 *dd = delta.doubleDataMut();
    for (keel::usize i = 0; i < m; ++i) {
        keel::f64 var = 0.0;
        for (keel::usize a = 0; a < p; ++a)
            var += jqInv[a * m + i] * Jq[a * m + i];
        dd[i] = tcrit * keel::sqrt(mse * var);
    }
    return { keel::move(ypred), keel::move(delta) };
}

} // namespace numkit::stats
