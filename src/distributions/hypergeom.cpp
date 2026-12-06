// toolboxes/stats/src/distributions/hypergeom.cpp
//
// Hypergeometric distribution: drawing N items without replacement from a
// population of M with K successes. f(k; M, K, N) = C(K, k)·C(M-K, N-k)/C(M, N).

#include <keel/core.h>
#include <keel/tuple.h>
#include <keel/memory.h>
#include <stem/stats.h>
#include <numkit/stats/distributions/hypergeom.hpp>

#include <numkit/builtin/datafun.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include "dist_helpers.hpp"

#include <keel/random.h>

namespace numkit::stats {

namespace {
inline bool params_valid(keel::f64 M, keel::f64 K, keel::f64 N) noexcept
{
    return M >= 0.0 && K >= 0.0 && N >= 0.0
        && keel::floor(M) == M && keel::floor(K) == K && keel::floor(N) == N
        && K <= M && N <= M;
}
} // namespace

Value hygepdf(const Value &k, keel::f64 M, keel::f64 K, keel::f64 N, keel::Allocator *mr)
{
    return elementwise(k, [=](keel::f64 ki) { return stem::stats::hyge_pdf(ki, M, K, N); }, mr);
}

Value hygecdf(const Value &k, keel::f64 M, keel::f64 K, keel::f64 N, keel::Allocator *mr)
{
    return elementwise(k, [=](keel::f64 ki) { return stem::stats::hyge_cdf(ki, M, K, N); }, mr);
}

Value hygeinv(const Value &q, keel::f64 M, keel::f64 K, keel::f64 N, keel::Allocator *mr)
{
    return elementwise(q, [=](keel::f64 qi) { return stem::stats::hyge_inv(qi, M, K, N); }, mr);
}

Value hygernd(::numkit::ops::RngContext &rng, keel::f64 M, keel::f64 K, keel::f64 N, keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    auto &gen = rng;
    auto out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (!params_valid(M, K, N) || rows * cols == 0) return out;
    keel::f64 *od = out.doubleDataMut();
    const keel::usize cnt = rows * cols;
    for (keel::usize i = 0; i < cnt; ++i)
        od[i] = stem::stats::hyge_inv(keel::random::uniform_f64(gen), M, K, N);
    return out;
}

keel::Tuple<keel::f64, keel::f64> hygestat(keel::f64 M, keel::f64 K, keel::f64 N)
{
    const auto m = stem::stats::hyge_stat(M, K, N);
    return keel::make_tuple(m.mean, m.var);
}

} // namespace numkit::stats
