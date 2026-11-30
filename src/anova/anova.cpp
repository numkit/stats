// toolboxes/stats/src/anova/anova.cpp
//
// anova1, anova2, kruskalwallis, friedman, dummyvar delegating numerical
// kernels to keel::stats.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/tuple.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/stats.h>
#include <numkit/stats/anova/anova.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


#include "anova_detail.hpp"

namespace numkit::stats {

keel::Tuple<keel::f64, keel::f64, keel::f64, keel::f64, keel::f64, keel::f64>
anova1(const Value &y, const Value &group, keel::Allocator *mr)
{
    auto buckets = bucket(y, group);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> vals(scratch.allocator());
    keel::Array<keel::usize> offsets(scratch.allocator());
    offsets.push_back(0u);
    for (keel::usize k = 0; k < buckets.size(); ++k) {
        for (keel::f64 v : buckets[k].values) vals.push_back(v);
        offsets.push_back(vals.size());
    }
    const auto res_r = keel::stats::anova1_grouped(vals.as_ref(), offsets.as_ref());
    const keel::stats::Anova1Result res = res_r.value_or(keel::stats::Anova1Result{});
    return keel::make_tuple(res.p, res.f, res.df_between, res.df_within, res.ss_between, res.ss_within);
}

keel::Tuple<keel::f64, keel::f64, keel::f64, keel::f64,
           keel::f64, keel::f64, keel::f64,
           keel::f64, keel::f64, keel::f64>
anova2(const Value &Y, keel::Allocator *mr)
{
    if (Y.dims().ndim() != 2)
        throw Error("anova2: input must be a 2D matrix", 0, 0, "anova2", "", "numkit:anova2:notMatrix");
    const keel::usize m = keel::as<keel::usize>(Y.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(Y.dims().dim(1));
    if (m < 2 || n < 2)
        throw Error("anova2: input must be at least 2x2", 0, 0, "anova2", "", "numkit:anova2:tooSmall");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yv(m * n, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < m * n; ++i) yv[i] = Y.elemAsDouble(i);

    const auto res_r = keel::stats::anova2(
        keel::MatRef<keel::f64>(yv.as_ref(), m, n), scratch.allocator());
    const keel::stats::Anova2Result res = res_r.value_or(keel::stats::Anova2Result{});
    return keel::make_tuple(res.p_cols, res.p_rows, res.f_cols, res.f_rows,
                           res.df_cols, res.df_rows, res.df_err,
                           res.ss_cols, res.ss_rows, res.ss_err);
}

keel::Tuple<Value, Value, Value, Value>
kruskalwallis(const Value &y, const Value &group, keel::Allocator *mr)
{
    auto buckets = bucket(y, group);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> vals(scratch.allocator());
    keel::Array<keel::usize> offsets(scratch.allocator());
    offsets.push_back(0u);
    for (keel::usize k = 0; k < buckets.size(); ++k) {
        for (keel::f64 v : buckets[k].values) vals.push_back(v);
        offsets.push_back(vals.size());
    }
    const auto res_r = keel::stats::kruskal_wallis(
        vals.as_ref(), offsets.as_ref(), scratch.allocator());
    const keel::stats::KruskalResult res = res_r.value_or(keel::stats::KruskalResult{});
    return keel::make_tuple(Value::scalar(res.p, mr), Value::scalar(res.h, mr),
                           Value::scalar(res.df, mr), Value::scalar(res.sum_r2_n, mr));
}

keel::Tuple<Value, Value, Value>
friedman(const Value &x, keel::i32 reps, keel::Allocator *mr)
{
    if (reps < 1)
        throw Error("friedman: reps must be a positive integer", 0, 0, "friedman", "", "numkit:friedman:reps");

    const keel::usize nrows = x.dims().rows();
    const keel::usize ncols = x.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xv(nrows * ncols, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < nrows * ncols; ++i) xv[i] = x.elemAsDouble(i);

    const auto res_r = keel::stats::friedman(
        keel::MatRef<keel::f64>(xv.as_ref(), nrows, ncols), reps, scratch.allocator());
    const keel::stats::FriedmanResult res = res_r.value_or(keel::stats::FriedmanResult{});
    return keel::make_tuple(Value::scalar(res.p, mr), Value::scalar(res.q, mr),
                           Value::scalar(res.df, mr));
}

Value dummyvar(const Value &group, keel::Allocator *mr)
{
    const keel::usize N = group.numel();
    if (N == 0) return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    keel::Array<keel::f64> uniq;
    uniq.reserve(N);
    for (keel::usize i = 0; i < N; ++i) uniq.push_back(group.elemAsDouble(i));
    keel::sort(uniq.begin(), uniq.end());
    uniq.resize(keel::as<keel::usize>(keel::unique(uniq.begin(), uniq.end()) - uniq.begin()));
    const keel::usize K = uniq.size();

    Value out = Value::matrix(N, K, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N * K; ++i) od[i] = 0.0;
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 li = group.elemAsDouble(i);
        for (keel::usize k = 0; k < K; ++k) {
            if (uniq[k] == li) {
                od[i + k * N] = 1.0;
                break;
            }
        }
    }
    return out;
}

} // namespace numkit::stats
