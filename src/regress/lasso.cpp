// modules/stats/src/regress/lasso.cpp
//
// LASSO / elastic-net (lasso) + regularized GLM (lassoglm) delegating
// coordinate descent and IRLS kernels to stem::stats.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <numkit/stats/regress/regress.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {

namespace {

stem::stats::GlmFamily toKeelFamily(GlmDistribution d) noexcept
{
    switch (d) {
        case GlmDistribution::Normal:   return stem::stats::GlmFamily::Normal;
        case GlmDistribution::Binomial: return stem::stats::GlmFamily::Binomial;
        case GlmDistribution::Poisson:  return stem::stats::GlmFamily::Poisson;
        default:                        return stem::stats::GlmFamily::Normal;
    }
}

} // namespace

LassoResult lasso(const Value &X, const Value &y, const Value &lambdas,
                  keel::f64 alpha, keel::Allocator *mr)
{
    if (alpha < 0.0 || alpha > 1.0)
        throw Error("lasso: alpha must be in [0, 1]", 0, 0, "lasso", "", "numkit:lasso:badAlpha");
    const keel::usize n = X.dims().rows();
    const keel::usize p = X.dims().cols();
    if (y.numel() != n)
        throw Error("lasso: length(y) must equal rows(X)", 0, 0, "lasso", "", "numkit:lasso:shapeMismatch");
    const keel::usize nL = lambdas.numel();
    if (nL == 0)
        throw Error("lasso: lambdas must be a non-empty vector", 0, 0, "lasso", "", "numkit:lasso:emptyLambda");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = X.viewMatDouble(scratch);
    const auto yv = y.viewDouble(scratch);
    const auto lv = lambdas.viewDouble(scratch);

    auto Bout = Value::matrix(p, nL, ValueType::DOUBLE, mr);
    auto intOut = Value::matrix(1, nL, ValueType::DOUBLE, mr);
    auto lambdaOut = Value::fromRow<keel::f64>(lv, mr);

    if (n > 0 && p > 0) {
        (void)stem::stats::lasso(
            xv, yv, lv, alpha,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Bout.doubleDataMut(), p * nL), p, nL),
            keel::MutArrayRef<keel::f64>(intOut.doubleDataMut(), nL),
            scratch.allocator());
    }
    return {keel::move(Bout), keel::move(intOut), keel::move(lambdaOut)};
}

LassoResult lassoglm(const Value &X, const Value &y, GlmDistribution distr,
                     const Value &lambdas, keel::f64 alpha, keel::Allocator *mr)
{
    if (alpha < 0.0 || alpha > 1.0)
        throw Error("lassoglm: alpha must be in [0, 1]", 0, 0, "lassoglm", "", "numkit:lassoglm:badAlpha");
    const keel::usize n = X.dims().rows();
    const keel::usize p = X.dims().cols();
    if (y.numel() != n)
        throw Error("lassoglm: length(y) must equal rows(X)", 0, 0, "lassoglm", "", "numkit:lassoglm:shapeMismatch");
    const keel::usize nL = lambdas.numel();
    if (nL == 0)
        throw Error("lassoglm: lambdas must be a non-empty vector", 0, 0, "lassoglm", "", "numkit:lassoglm:emptyLambda");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = X.viewMatDouble(scratch);
    const auto yv = y.viewDouble(scratch);
    const auto lv = lambdas.viewDouble(scratch);

    auto Bout = Value::matrix(p, nL, ValueType::DOUBLE, mr);
    auto intOut = Value::matrix(1, nL, ValueType::DOUBLE, mr);
    auto lambdaOut = Value::fromRow<keel::f64>(lv, mr);

    if (n > 0 && p > 0) {
        (void)stem::stats::lassoglm(
            xv, yv, toKeelFamily(distr), lv, alpha,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Bout.doubleDataMut(), p * nL), p, nL),
            keel::MutArrayRef<keel::f64>(intOut.doubleDataMut(), nL),
            scratch.allocator());
    }
    return {keel::move(Bout), keel::move(intOut), keel::move(lambdaOut)};
}

} // namespace numkit::stats
