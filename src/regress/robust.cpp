// toolboxes/stats/src/regress/robust.cpp
// Thin Value wrappers over stem::stats::robustfit and stem::stats::robustcov.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <stem/stats.h>
#include <numkit/stats/regress/regress.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::stats {

namespace {

stem::stats::RobustWeight toKeelWeight(RobustWeight wt) noexcept
{
    switch (wt) {
        case RobustWeight::Andrews:  return stem::stats::RobustWeight::Andrews;
        case RobustWeight::Bisquare: return stem::stats::RobustWeight::Bisquare;
        case RobustWeight::Cauchy:   return stem::stats::RobustWeight::Cauchy;
        case RobustWeight::Fair:     return stem::stats::RobustWeight::Fair;
        case RobustWeight::Huber:    return stem::stats::RobustWeight::Huber;
        case RobustWeight::Logistic: return stem::stats::RobustWeight::Logistic;
        case RobustWeight::Ols:      return stem::stats::RobustWeight::Ols;
        case RobustWeight::Talwar:   return stem::stats::RobustWeight::Talwar;
        case RobustWeight::Welsch:   return stem::stats::RobustWeight::Welsch;
    }
    return stem::stats::RobustWeight::Bisquare;
}

void robustfit_argcheck(const Value &X, const Value &y, keel::usize n, keel::usize p)
{
    (void)X;
    if (y.numel() != n)
        throw Error("robustfit: length(y) must equal rows(X)",
                    0, 0, "robustfit", "", "numkit:robustfit:shapeMismatch");
    if (p == 0 || n <= p)
        throw Error("robustfit: need rows(X) > cols(X)",
                    0, 0, "robustfit", "", "numkit:robustfit:noDOF");
}

} // namespace

RobustfitResult robustfit(const Value &X, const Value &y,
                           RobustWeight weight, keel::f64 tune,
                           keel::Allocator *mr)
{
    const keel::usize n = X.dims().rows();
    const keel::usize p = X.dims().cols();
    robustfit_argcheck(X, y, n, p);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> Xv(n * p, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < n * p; ++i) Xv[i] = X.elemAsDouble(i);
    keel::Array<keel::f64> yv(n, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) yv[i] = y.elemAsDouble(i);

    auto bv = Value::matrix(p, 1, ValueType::DOUBLE, mr);
    const keel::f64 s = stem::stats::robustfit(
        keel::MatRef<keel::f64>(Xv.as_ref(), n, p), yv.as_ref(),
        toKeelWeight(weight), tune,
        keel::MutArrayRef<keel::f64>(bv.doubleDataMut(), p),
        scratch.allocator()).value_or(1.0);
    return { keel::move(bv), Value::scalar(s, mr) };
}

RobustcovResult robustcov(const Value &X, keel::Allocator *mr)
{
    const keel::usize n = X.dims().rows();
    const keel::usize d = X.dims().cols();
    if (n <= d + 1)
        throw Error("robustcov: need n > d + 1 observations",
                    0, 0, "robustcov", "", "numkit:robustcov:noDOF");

    auto sigma = Value::matrix(d, d, ValueType::DOUBLE, mr);
    auto muV   = Value::matrix(1, d, ValueType::DOUBLE, mr);
    if (d == 0) return { keel::move(sigma), keel::move(muV) };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> Xv(n * d, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < n * d; ++i) Xv[i] = X.elemAsDouble(i);

    (void)stem::stats::robustcov(
        keel::MatRef<keel::f64>(Xv.as_ref(), n, d),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(sigma.doubleDataMut(), d * d), d, d),
        keel::MutArrayRef<keel::f64>(muV.doubleDataMut(), d),
        scratch.allocator());
    return { keel::move(sigma), keel::move(muV) };
}

} // namespace numkit::stats
