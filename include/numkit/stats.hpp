/// @file stats.hpp
/// @defgroup group_stats Statistics & Machine Learning Toolbox
/// @brief Descriptive statistics, probability distributions, hypothesis tests, clustering, PCA, regression, resampling, QMC, and splines.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_STATS_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_STATS_API __declspec(dllexport)
#    elif defined(NUMKIT_STATS_STATIC)
#      define NUMKIT_STATS_API
#    else
#      define NUMKIT_STATS_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_STATS_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_STATS_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
namespace sys { class RngContext; }
} // namespace numkit

namespace numkit::stats {

/// @addtogroup group_stats
/// @{

/// @brief Register all `stats` builtins into a host or standalone plugin context.
/// @param ctx  Target plugin context receiving the `stats` namespace entries.
NUMKIT_STATS_API void install(PluginContext &ctx);

// ── Descriptive Statistics, Variance, Covariance & Correlation ──

/// @brief Variance (`[V, M] = var(...)`).
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Dimension or vector of dimensions.
/// @param nanflag    Missing-value handling (`'includenan'` or `'omitnan'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void var(const Value &x, const Value &w, const Value &dim, const Value &nanflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Dimension or vector of dimensions.
/// @param nanflag    Missing-value handling (`'includenan'` or `'omitnan'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value var(const Value &x, const Value &w = Value(), const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Dimension or vector of dimensions.
/// @param nanflag    Missing-value handling (`'includenan'` or `'omitnan'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> var(const Value &x, const Value &w = Value(), const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; var(x, w, dim, nanflag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Standard deviation (`[S, M] = std(...)`).
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Dimension or vector of dimensions.
/// @param nanflag    Missing-value handling (`'includenan'` or `'omitnan'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void stdev(const Value &x, const Value &w, const Value &dim, const Value &nanflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Dimension or vector of dimensions.
/// @param nanflag    Missing-value handling (`'includenan'` or `'omitnan'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value stdev(const Value &x, const Value &w = Value(), const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Dimension or vector of dimensions.
/// @param nanflag    Missing-value handling (`'includenan'` or `'omitnan'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> stdev(const Value &x, const Value &w = Value(), const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; stdev(x, w, dim, nanflag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Median value (`M = median(X, ...)`).
/// @param x          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value median(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Quantiles of a sample (`Q = quantile(X, P, ...)`).
/// @param x          Input numeric array.
/// @param p          Probability or integer bin count.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value quantile(const Value &x, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Percentiles of a sample (`Y = prctile(X, P, ...)`).
/// @param x          Input numeric array.
/// @param p          Percentages in `[0, 100]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value prctile(const Value &x, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Most frequent value (`[M, F, C] = mode(X[, dim])`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension, vector of dimensions, or `'all'`.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void mode(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param dim        Operating dimension, vector of dimensions, or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mode(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension, vector of dimensions, or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> mode(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; mode(x, dim, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Covariance matrix (`C = cov(...)`).
/// @param x          Input data matrix or first vector.
/// @param y          Optional second vector or normalization flag.
/// @param w          Optional normalization flag.
/// @param nanflag    Optional missing-row handling (`'omitrows'`, etc.).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value cov(const Value &x, const Value &y = Value(), const Value &w = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr);

/// @brief Correlation coefficients (`[R, P, RL, RU] = corrcoef(...)`).
/// @param x          Input data matrix or first vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void corrcoef(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input data matrix or first vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value corrcoef(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Input data matrix or first vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> corrcoef(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; corrcoef(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Sample skewness (`S = skewness(X[, flag, dim])`).
/// @param x          Input numeric array.
/// @param flag       Bias-correction flag (`1` biased, `0` corrected).
/// @param dim        Operating dimension or vector of dimensions.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value skewness(const Value &x, const Value &flag = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Sample kurtosis (`K = kurtosis(X[, flag, dim])`).
/// @param x          Input numeric array.
/// @param flag       Bias-correction flag (`1` biased, `0` corrected).
/// @param dim        Operating dimension or vector of dimensions.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kurtosis(const Value &x, const Value &flag = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Minimum and maximum values (`[minval, maxval] = bounds(X, ...)`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension, `'all'`, or missing flag.
/// @param nanflag    Missing-value handling (`'includenan'`/`'omitnan'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void bounds(const Value &x, const Value &dim, const Value &nanflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param dim        Operating dimension, `'all'`, or missing flag.
/// @param nanflag    Missing-value handling (`'includenan'`/`'omitnan'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value bounds(const Value &x, const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension, `'all'`, or missing flag.
/// @param nanflag    Missing-value handling (`'includenan'`/`'omitnan'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> bounds(const Value &x, const Value &dim = Value(), const Value &nanflag = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; bounds(x, dim, nanflag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Interquartile range (`R = iqr(X[, dim])`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value iqr(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Largest @p k elements (`[B, I] = maxk(A, k, ...)`).
/// @param x          Input numeric array.
/// @param k          Number of largest elements to return.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void maxk(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param k          Number of largest elements to return.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value maxk(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric array.
/// @param k          Number of largest elements to return.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> maxk(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; maxk(x, k, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Smallest @p k elements (`[B, I] = mink(A, k, ...)`).
/// @param x          Input numeric array.
/// @param k          Number of smallest elements to return.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void mink(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param k          Number of smallest elements to return.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mink(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric array.
/// @param k          Number of smallest elements to return.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> mink(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; mink(x, k, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Root-mean-square error (`E = rmse(F, A, ...)`).
/// @param f          Predicted values.
/// @param a          Observed target values.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value rmse(const Value &f, const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Mean absolute percentage error (`E = mape(F, A, ...)`).
/// @param f          Predicted values.
/// @param a          Observed target values.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mape(const Value &f, const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Range (maximum minus minimum) (`Y = range(X[, dim])`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value range(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Mean or median absolute deviation (`Y = mad(X[, flag, dim])`).
/// @param x          Input numeric array.
/// @param flag       `0` for mean absolute deviation, `1` for median.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mad(const Value &x, const Value &flag = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Geometric mean (`M = geomean(X, ...)`).
/// @param x          Input non-negative numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value geomean(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Harmonic mean (`M = harmmean(X, ...)`).
/// @param x          Input positive numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value harmmean(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Central sample moment (`M = moment(X, order[, dim])`).
/// @param x          Input numeric array.
/// @param order      Integer moment order `>= 0`.
/// @param dim        Operating dimension or vector of dimensions.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value moment(const Value &x, const Value &order, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Trimmed mean (`M = trimmean(X, percent, ...)`).
/// @param x          Input numeric array.
/// @param percent    Percentage of outliers to trim `(0 <= percent < 100)`.
/// @param flag       Rounding mode (`'round'` or `'floor'`) or dimension.
/// @param dim        Operating dimension when @p flag is specified.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value trimmean(const Value &x, const Value &percent, const Value &flag = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Linear or rank correlation (`[RHO, PVAL] = corr(X, ...)`).
/// @param x          Input data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void corr(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value corr(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> corr(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; corr(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Partial correlation (`[RHO, PVAL] = partialcorr(X, ...)`).
/// @param x          Primary data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void partialcorr(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Primary data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value partialcorr(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Primary data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> partialcorr(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; partialcorr(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Partial correlation controlling for a subset (`[R, P] = partialcorri(Y, X, ...)`).
/// @param y          Target matrix.
/// @param x          Regressor matrix.
/// @param opts       Optional conditioning matrix @p Z and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void partialcorri(const Value &y, const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Target matrix.
/// @param x          Regressor matrix.
/// @param opts       Optional conditioning matrix @p Z and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value partialcorri(const Value &y, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param y          Target matrix.
/// @param x          Regressor matrix.
/// @param opts       Optional conditioning matrix @p Z and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> partialcorri(const Value &y, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; partialcorri(y, x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Canonical correlation analysis (`[A, B, r, U, V, stats] = canoncorr(X, Y)`).
/// @param x          First multivariate sample matrix.
/// @param y          Second multivariate sample matrix.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void canoncorr(const Value &x, const Value &y, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First multivariate sample matrix.
/// @param y          Second multivariate sample matrix.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value canoncorr(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..6`).
/// @param x          First multivariate sample matrix.
/// @param y          Second multivariate sample matrix.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 6u)
[[nodiscard]] inline ValueOut<N> canoncorr(const Value &x, const Value &y, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; canoncorr(x, y, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Empirical cumulative distribution function (`[f, x, flo, fup] = ecdf(y, ...)`).
/// @param y          Sample data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ecdf(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Sample data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ecdf(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param y          Sample data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ecdf(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ecdf(y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Summary statistics structure (`[xdata, ydata] = datastats(x[, y])`).
/// @param x          Input numeric vector or matrix.
/// @param y          Optional second variable vector.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void datastats(const Value &x, const Value &y, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric vector or matrix.
/// @param y          Optional second variable vector.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value datastats(const Value &x, const Value &y = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric vector or matrix.
/// @param y          Optional second variable vector.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> datastats(const Value &x, const Value &y = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; datastats(x, y, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Kernel smoothing function estimate (`[f, xi, u] = ksdensity(x, ...)`).
/// @param x          Sample data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ksdensity(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ksdensity(const Value &x, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Sample data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ksdensity(const Value &x, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ksdensity(x, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Kernel density estimation alias (`[f, xi, u] = kde(x, ...)`).
/// @param x          Sample data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void kde(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kde(const Value &x, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Sample data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> kde(const Value &x, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; kde(x, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Reshape and remove non-finite points for curve fitting (`[xOut, yOut, wOut] = prepareCurveData(x, y[, w])`).
/// @param x          Predictor coordinates.
/// @param y          Response coordinates.
/// @param w          Optional weights.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void prepareCurveData(const Value &x, const Value &y, const Value &w, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Predictor coordinates.
/// @param y          Response coordinates.
/// @param w          Optional weights.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value prepareCurveData(const Value &x, const Value &y, const Value &w = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Predictor coordinates.
/// @param y          Response coordinates.
/// @param w          Optional weights.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> prepareCurveData(const Value &x, const Value &y, const Value &w = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; prepareCurveData(x, y, w, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Reshape and remove non-finite points for surface fitting (`[xOut, yOut, zOut, wOut] = prepareSurfaceData(x, y, z[, w])`).
/// @param x          First predictor coordinate array.
/// @param y          Second predictor coordinate array.
/// @param z          Response surface array.
/// @param w          Optional weights.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void prepareSurfaceData(const Value &x, const Value &y, const Value &z, const Value &w, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First predictor coordinate array.
/// @param y          Second predictor coordinate array.
/// @param z          Response surface array.
/// @param w          Optional weights.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value prepareSurfaceData(const Value &x, const Value &y, const Value &z, const Value &w = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          First predictor coordinate array.
/// @param y          Second predictor coordinate array.
/// @param z          Response surface array.
/// @param w          Optional weights.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> prepareSurfaceData(const Value &x, const Value &y, const Value &z, const Value &w = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; prepareSurfaceData(x, y, z, w, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Histogram from empirical CDF (`[N, C] = ecdfhist(f, x, ...)`).
/// @param f          ECDF values.
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ecdfhist(const Value &f, const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param f          ECDF values.
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ecdfhist(const Value &f, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param f          ECDF values.
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ecdfhist(const Value &f, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ecdfhist(f, x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Normalize data (`[N, C, S] = normalize(A, ...)`).
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void normalize(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normalize(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> normalize(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; normalize(a, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Rescale range of data (`R = rescale(A, ...)`).
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value rescale(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Standardized z-scores (`[Z, mu, sigma] = zscore(X[, flag, dim])`).
/// @param x          Input numeric array.
/// @param flag       `0` sample std or `1` population std.
/// @param dim        Operating dimension or `'all'`.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void zscore(const Value &x, const Value &flag, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric array.
/// @param flag       `0` sample std or `1` population std.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value zscore(const Value &x, const Value &flag = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Input numeric array.
/// @param flag       `0` sample std or `1` population std.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> zscore(const Value &x, const Value &flag = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; zscore(x, flag, dim, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Ranks with ties averaged (`[R, tieadj] = tiedrank(X, ...)`).
/// @param x          Input numeric vector or matrix.
/// @param tieflag    Divide tie adjustment by 2 (`0`/`false` default).
/// @param bidirectional Sort direction flag (`0`/`false` default).
/// @param dim        Unused compatibility slot.
/// @param extra      Unused compatibility slot.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void tiedrank(const Value &x, const Value &tieflag, const Value &bidirectional, const Value &dim, const Value &extra, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input numeric vector or matrix.
/// @param tieflag    Divide tie adjustment by 2 (`0`/`false` default).
/// @param bidirectional Sort direction flag (`0`/`false` default).
/// @param dim        Unused compatibility slot.
/// @param extra      Unused compatibility slot.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value tiedrank(const Value &x, const Value &tieflag = Value(), const Value &bidirectional = Value(), const Value &dim = Value(), const Value &extra = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Input numeric vector or matrix.
/// @param tieflag    Divide tie adjustment by 2 (`0`/`false` default).
/// @param bidirectional Sort direction flag (`0`/`false` default).
/// @param dim        Unused compatibility slot.
/// @param extra      Unused compatibility slot.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> tiedrank(const Value &x, const Value &tieflag = Value(), const Value &bidirectional = Value(), const Value &dim = Value(), const Value &extra = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; tiedrank(x, tieflag, bidirectional, dim, extra, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Sample autocorrelation (`[acf, lags, bounds] = autocorr(y, ...)`).
/// @param y          Univariate time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void autocorr(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Univariate time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value autocorr(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param y          Univariate time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> autocorr(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; autocorr(y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Sample cross-correlation (`[xcf, lags, bounds] = crosscorr(y1, y2, ...)`).
/// @param y1         First time series vector.
/// @param y2         Second time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void crosscorr(const Value &y1, const Value &y2, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y1         First time series vector.
/// @param y2         Second time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value crosscorr(const Value &y1, const Value &y2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param y1         First time series vector.
/// @param y2         Second time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> crosscorr(const Value &y1, const Value &y2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; crosscorr(y1, y2, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Sample partial autocorrelation (`[pacf, lags, bounds] = parcorr(y, ...)`).
/// @param y          Univariate time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void parcorr(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Univariate time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value parcorr(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param y          Univariate time series vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> parcorr(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; parcorr(y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert covariance matrix to correlation and standard deviations (`[R, sigma] = corrcov(C)`).
/// @param c          Symmetric positive semidefinite covariance matrix.
/// @param checkflag  Suppress symmetry tolerance warning when `1`.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void corrcov(const Value &c, const Value &checkflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param c          Symmetric positive semidefinite covariance matrix.
/// @param checkflag  Suppress symmetry tolerance warning when `1`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value corrcov(const Value &c, const Value &checkflag = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param c          Symmetric positive semidefinite covariance matrix.
/// @param checkflag  Suppress symmetry tolerance warning when `1`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> corrcov(const Value &c, const Value &checkflag = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; corrcov(c, checkflag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Frequency table (`T = tabulate(x)`).
/// @param x          Discrete data vector.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value tabulate(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert grouping variable to 1-based integer indices (`[G, GN, GL] = grp2idx(S)`).
/// @param s          Grouping variable (numeric, cell, string, or logical).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void grp2idx(const Value &s, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param s          Grouping variable (numeric, cell, string, or logical).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value grp2idx(const Value &s, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param s          Grouping variable (numeric, cell, string, or logical).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> grp2idx(const Value &s, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; grp2idx(s, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Cholesky-like decomposition of positive semidefinite covariance matrix (`[T, p] = cholcov(Sigma)`).
/// @param sigma      Symmetric positive semidefinite matrix.
/// @param flag       Return empty @p T instead of erroring when indefinite.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void cholcov(const Value &sigma, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param sigma      Symmetric positive semidefinite matrix.
/// @param flag       Return empty @p T instead of erroring when indefinite.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value cholcov(const Value &sigma, const Value &flag = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param sigma      Symmetric positive semidefinite matrix.
/// @param flag       Return empty @p T instead of erroring when indefinite.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> cholcov(const Value &sigma, const Value &flag = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; cholcov(sigma, flag, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Cross-tabulation contingency table and chi-square statistic (`[tbl, chi2, p, labels] = crosstab(x, ...)`).
/// @param x          First grouping variable.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void crosstab(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First grouping variable.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value crosstab(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          First grouping variable.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> crosstab(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; crosstab(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Summary statistics by group (`[m, s, c] = grpstats(X, group, ...)`).
/// @param x          Data matrix or vector.
/// @param group      Grouping variable(s).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data matrix or vector.
/// @param group      Grouping variable(s).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..8`).
/// @param x          Data matrix or vector.
/// @param group      Grouping variable(s).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 8u)
[[nodiscard]] inline ValueOut<N> grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; grpstats(x, group, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Nearest correlation matrix (`X = nearcorr(A, ...)`).
/// @param a          Input square matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nearcorr(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Sum ignoring NaNs (`y = nansum(x[, dim])`).
/// @param x          Input numeric or logical array.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nansum(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Mean ignoring NaNs (`y = nanmean(x[, dim])`).
/// @param x          Input numeric or logical array.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nanmean(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Median ignoring NaNs (`y = nanmedian(x[, dim])`).
/// @param x          Input numeric array.
/// @param dim        Operating dimension or `'all'`.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nanmedian(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Maximum ignoring NaNs (`y = nanmax(x, ...)`).
/// @param x          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nanmax(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Minimum ignoring NaNs (`y = nanmin(x, ...)`).
/// @param x          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nanmin(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Variance ignoring NaNs (`y = nanvar(x[, w, dim])`).
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Operating dimension or vector of dimensions.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nanvar(const Value &x, const Value &w = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Standard deviation ignoring NaNs (`y = nanstd(x[, w, dim])`).
/// @param x          Input numeric array.
/// @param w          Weight vector or normalization flag `0`/`1`.
/// @param dim        Operating dimension or vector of dimensions.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nanstd(const Value &x, const Value &w = Value(), const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Covariance ignoring NaNs (`c = nancov(x, ...)`).
/// @param x          Input matrix or first vector.
/// @param y          Optional second vector or normalization flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nancov(const Value &x, const Value &y = Value(), keel::Allocator *mr = nullptr);

// ── Data Cleaning & Moving Statistics ──

/// @brief Detect outliers (`[TF, L, U, C] = isoutlier(A, ...)`).
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void isoutlier(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value isoutlier(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> isoutlier(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; isoutlier(a, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Remove outliers (`[B, TF, L, U, C, I] = rmoutliers(A, ...)`).
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void rmoutliers(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value rmoutliers(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..6`).
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 6u)
[[nodiscard]] inline ValueOut<N> rmoutliers(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; rmoutliers(a, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Replace outliers (`[B, TF, L, U, C] = filloutliers(A, fillmethod, ...)`).
/// @param a          Input data array.
/// @param fillmethod Replacement method or constant.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void filloutliers(const Value &a, const Value &fillmethod, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input data array.
/// @param fillmethod Replacement method or constant.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value filloutliers(const Value &a, const Value &fillmethod, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..5`).
/// @param a          Input data array.
/// @param fillmethod Replacement method or constant.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> filloutliers(const Value &a, const Value &fillmethod, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; filloutliers(a, fillmethod, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Fill missing entries (`[B, TF] = fillmissing(A, method, ...)`).
/// @param a          Input data array.
/// @param method     Fill method or function handle.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void fillmissing(const Value &a, const Value &method, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input data array.
/// @param method     Fill method or function handle.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fillmissing(const Value &a, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          Input data array.
/// @param method     Fill method or function handle.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> fillmissing(const Value &a, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; fillmissing(a, method, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Remove missing entries (`[R, TF] = rmmissing(A, ...)`).
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void rmmissing(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value rmmissing(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          Input data array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> rmmissing(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; rmmissing(a, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Insert standard missing values (`B = standardizeMissing(A, indicator, ...)`).
/// @param a          Input data array.
/// @param indicator  Indicator values to convert to standard missing values.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value standardizeMissing(const Value &a, const Value &indicator, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Remove polynomial trend (`y = detrend(x, ...)`).
/// @param a          Input vector or matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value detrend(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving mean (`M = movmean(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movmean(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving sum (`M = movsum(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movsum(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving minimum (`M = movmin(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movmin(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving maximum (`M = movmax(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movmax(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving product (`M = movprod(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movprod(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving median (`M = movmedian(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movmedian(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving variance (`M = movvar(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movvar(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving standard deviation (`M = movstd(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movstd(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Moving median absolute deviation (`M = movmad(A, k, ...)`).
/// @param a          Input numeric array.
/// @param k          Window length scalar or `[kb kf]`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value movmad(const Value &a, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Smooth noisy data (`[B, window] = smoothdata(A, ...)`).
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void smoothdata(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value smoothdata(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          Input numeric array.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> smoothdata(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; smoothdata(a, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Hampel outlier filter (`[y, i, xmedian, xsigma] = hampel(x[, k, nsigma])`).
/// @param x          Input signal vector or matrix.
/// @param k          Half-window size (default `3`).
/// @param nsigma     Number of standard deviations threshold (default `3`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void hampel(const Value &x, const Value &k, const Value &nsigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input signal vector or matrix.
/// @param k          Half-window size (default `3`).
/// @param nsigma     Number of standard deviations threshold (default `3`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value hampel(const Value &x, const Value &k = Value(), const Value &nsigma = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Input signal vector or matrix.
/// @param k          Half-window size (default `3`).
/// @param nsigma     Number of standard deviations threshold (default `3`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> hampel(const Value &x, const Value &k = Value(), const Value &nsigma = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; hampel(x, k, nsigma, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Probability Distributions, Dispatch, Copulas & Fitting ──

/// @brief Create probability distribution object (`pd = makedist(distname, ...)`).
/// @param distname   Distribution family name.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value makedist(const Value &distname = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Truncate probability distribution (`t = truncate(pd, lower, upper)`).
/// @param pd         Probability distribution object.
/// @param lower      Lower truncation bound.
/// @param upper      Upper truncation bound.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value truncate(const Value &pd, const Value &lower, const Value &upper, keel::Allocator *mr = nullptr);

/// @brief Cumulative distribution function dispatcher (`p = cdf(pd, x, ...)`).
/// @param pd         Probability distribution object or family name.
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value cdf(const Value &pd, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Probability density function dispatcher (`y = pdf(pd, x, ...)`).
/// @param pd         Probability distribution object or family name.
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value pdf(const Value &pd, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Inverse cumulative distribution function dispatcher (`x = icdf(pd, p, ...)`).
/// @param pd         Probability distribution object or family name.
/// @param p          Cumulative probability values.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value icdf(const Value &pd, const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Random numbers from distribution object or family (`r = random(pd, ...)`).
/// @param pd         Probability distribution object or family name.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value random(const Value &pd, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Normal probability density function (`y = normpdf(x[, mu, sigma])`).
/// @param x          Evaluation points.
/// @param mu         Mean (default `0`).
/// @param sigma      Standard deviation (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normpdf(const Value &x, const Value &mu = Value(), const Value &sigma = Value(), keel::Allocator *mr = nullptr);

/// @brief Normal cumulative distribution function (`[p, plo, pup] = normcdf(x, ...)`).
/// @param x     Evaluation points.
/// @param opts  Optional positional parameters (`mu`, `sigma`, `pcov`, `alpha`) and `'upper'`.
/// @param outs  Output array slice `[p[, plo[, pup]]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void normcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Evaluation points.
/// @param opts  Optional positional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x     Evaluation points.
/// @param opts  Optional positional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> normcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; normcdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Normal inverse CDF (`[x, xlo, xup] = norminv(p[, mu, sigma, pcov, alpha])`).
/// @param p      Cumulative probabilities.
/// @param mu     Mean (default `0`).
/// @param sigma  Standard deviation (default `1`).
/// @param pcov   Optional parameter covariance matrix.
/// @param alpha  Optional confidence significance level.
/// @param outs   Output array slice `[x[, xlo[, xup]]]`.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void norminv(const Value &p, const Value &mu, const Value &sigma, const Value &pcov, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p      Cumulative probabilities.
/// @param mu     Mean (default `0`).
/// @param sigma  Standard deviation (default `1`).
/// @param pcov   Optional parameter covariance matrix.
/// @param alpha  Optional confidence significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value norminv(const Value &p, const Value &mu = Value(), const Value &sigma = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param p      Cumulative probabilities.
/// @param mu     Mean (default `0`).
/// @param sigma  Standard deviation (default `1`).
/// @param pcov   Optional parameter covariance matrix.
/// @param alpha  Optional confidence significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> norminv(const Value &p, const Value &mu = Value(), const Value &sigma = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; norminv(p, mu, sigma, pcov, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Normal random numbers (`r = normrnd(mu, sigma, ...)`).
/// @param mu         Mean.
/// @param sigma      Standard deviation.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of normal distribution (`[m, v] = normstat(mu, sigma)`).
/// @param mu         Mean.
/// @param sigma      Standard deviation.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void normstat(const Value &mu, const Value &sigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param mu         Mean.
/// @param sigma      Standard deviation.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normstat(const Value &mu, const Value &sigma, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param mu         Mean.
/// @param sigma      Standard deviation.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> normstat(const Value &mu, const Value &sigma, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; normstat(mu, sigma, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chi-square PDF (`y = chi2pdf(x, v)`).
/// @param x          Evaluation points.
/// @param v          Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value chi2pdf(const Value &x, const Value &v, keel::Allocator *mr = nullptr);

/// @brief Chi-square CDF (`p = chi2cdf(x, v[, 'upper'])`).
/// @param x          Evaluation points.
/// @param v          Degrees of freedom.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value chi2cdf(const Value &x, const Value &v, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Chi-square inverse CDF (`x = chi2inv(p, v)`).
/// @param p          Cumulative probabilities.
/// @param v          Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value chi2inv(const Value &p, const Value &v, keel::Allocator *mr = nullptr);

/// @brief Chi-square random numbers (`r = chi2rnd(v, ...)`).
/// @param v          Degrees of freedom.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value chi2rnd(const Value &v, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of chi-square distribution (`[m, v] = chi2stat(nu)`).
/// @param v          Degrees of freedom.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void chi2stat(const Value &v, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param v          Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value chi2stat(const Value &v, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param v          Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> chi2stat(const Value &v, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; chi2stat(v, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Student's t PDF (`y = tpdf(x, nu)`).
/// @param x          Evaluation points.
/// @param nu         Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value tpdf(const Value &x, const Value &nu, keel::Allocator *mr = nullptr);

/// @brief Student's t CDF (`p = tcdf(x, nu[, 'upper'])`).
/// @param x          Evaluation points.
/// @param nu         Degrees of freedom.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value tcdf(const Value &x, const Value &nu, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Student's t inverse CDF (`x = tinv(p, nu)`).
/// @param p          Cumulative probabilities.
/// @param nu         Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value tinv(const Value &p, const Value &nu, keel::Allocator *mr = nullptr);

/// @brief Student's t random numbers (`r = trnd(nu, ...)`).
/// @param nu         Degrees of freedom.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value trnd(const Value &nu, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Student's t distribution (`[m, v] = tstat(nu)`).
/// @param nu         Degrees of freedom.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void tstat(const Value &nu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu         Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value tstat(const Value &nu, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param nu         Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> tstat(const Value &nu, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; tstat(nu, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Noncentral t PDF (`y = nctpdf(x, nu, delta)`).
/// @param x          Evaluation points.
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nctpdf(const Value &x, const Value &nu, const Value &delta, keel::Allocator *mr = nullptr);

/// @brief Noncentral t CDF (`p = nctcdf(x, nu, delta[, 'upper'])`).
/// @param x          Evaluation points.
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nctcdf(const Value &x, const Value &nu, const Value &delta, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Noncentral t inverse CDF (`x = nctinv(p, nu, delta)`).
/// @param p          Cumulative probabilities.
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nctinv(const Value &p, const Value &nu, const Value &delta, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of noncentral t distribution (`[m, v] = nctstat(nu, delta)`).
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void nctstat(const Value &nu, const Value &delta, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nctstat(const Value &nu, const Value &delta, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> nctstat(const Value &nu, const Value &delta, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; nctstat(nu, delta, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Noncentral t random numbers (`r = nctrnd(nu, delta, ...)`).
/// @param nu         Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nctrnd(const Value &nu, const Value &delta, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief F distribution PDF (`y = fpdf(x, v1, v2)`).
/// @param x          Evaluation points.
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fpdf(const Value &x, const Value &v1, const Value &v2, keel::Allocator *mr = nullptr);

/// @brief F distribution CDF (`p = fcdf(x, v1, v2[, 'upper'])`).
/// @param x          Evaluation points.
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fcdf(const Value &x, const Value &v1, const Value &v2, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief F distribution inverse CDF (`x = finv(p, v1, v2)`).
/// @param p          Cumulative probabilities.
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value finv(const Value &p, const Value &v1, const Value &v2, keel::Allocator *mr = nullptr);

/// @brief F distribution random numbers (`r = frnd(v1, v2, ...)`).
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value frnd(const Value &v1, const Value &v2, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of F distribution (`[m, v] = fstat(v1, v2)`).
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void fstat(const Value &v1, const Value &v2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fstat(const Value &v1, const Value &v2, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> fstat(const Value &v1, const Value &v2, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; fstat(v1, v2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Noncentral F PDF (`y = ncfpdf(x, v1, v2, delta)`).
/// @param x          Evaluation points.
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncfpdf(const Value &x, const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr = nullptr);

/// @brief Noncentral F CDF (`p = ncfcdf(x, v1, v2, delta[, 'upper'])`).
/// @param x          Evaluation points.
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncfcdf(const Value &x, const Value &v1, const Value &v2, const Value &delta, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Noncentral F inverse CDF (`x = ncfinv(p, v1, v2, delta)`).
/// @param p          Cumulative probabilities.
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncfinv(const Value &p, const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of noncentral F distribution (`[m, v] = ncfstat(v1, v2, delta)`).
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ncfstat(const Value &v1, const Value &v2, const Value &delta, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncfstat(const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ncfstat(const Value &v1, const Value &v2, const Value &delta, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ncfstat(v1, v2, delta, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Noncentral F random numbers (`r = ncfrnd(v1, v2, delta, ...)`).
/// @param v1         Numerator degrees of freedom.
/// @param v2         Denominator degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncfrnd(const Value &v1, const Value &v2, const Value &delta, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Beta PDF (`y = betapdf(x, a, b)`).
/// @param x          Evaluation points.
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betapdf(const Value &x, const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Beta CDF (`p = betacdf(x, a, b[, 'upper'])`).
/// @param x          Evaluation points.
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betacdf(const Value &x, const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Beta inverse CDF (`x = betainv(p, a, b)`).
/// @param p          Cumulative probabilities.
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betainv(const Value &p, const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Beta random numbers (`r = betarnd(a, b, ...)`).
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betarnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Beta distribution (`[m, v] = betastat(a, b)`).
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void betastat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betastat(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          First shape parameter.
/// @param b          Second shape parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> betastat(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; betastat(a, b, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Gamma PDF (`y = gampdf(x, a, b)`).
/// @param x          Evaluation points.
/// @param a          Shape parameter.
/// @param b          Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gampdf(const Value &x, const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Gamma CDF (`[p, plo, pup] = gamcdf(x, a[, b, ...])`).
/// @param x     Evaluation points.
/// @param a     Shape parameter.
/// @param b     Scale parameter (default `1`) or `'upper'`.
/// @param arg4  Optional covariance or `'upper'`.
/// @param arg5  Optional significance level or `'upper'`.
/// @param outs  Output array slice `[p[, plo[, pup]]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gamcdf(const Value &x, const Value &a, const Value &b, const Value &arg4, const Value &arg5, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Evaluation points.
/// @param a     Shape parameter.
/// @param b     Scale parameter (default `1`) or `'upper'`.
/// @param arg4  Optional covariance or `'upper'`.
/// @param arg5  Optional significance level or `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gamcdf(const Value &x, const Value &a, const Value &b = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x     Evaluation points.
/// @param a     Shape parameter.
/// @param b     Scale parameter (default `1`) or `'upper'`.
/// @param arg4  Optional covariance or `'upper'`.
/// @param arg5  Optional significance level or `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> gamcdf(const Value &x, const Value &a, const Value &b = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gamcdf(x, a, b, arg4, arg5, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Gamma inverse CDF (`[x, xlo, xup] = gaminv(p, a, b[, pcov, alpha])`).
/// @param p      Cumulative probabilities.
/// @param a      Shape parameter.
/// @param b      Scale parameter.
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param outs   Output array slice `[x[, xlo[, xup]]]`.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gaminv(const Value &p, const Value &a, const Value &b, const Value &pcov, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p      Cumulative probabilities.
/// @param a      Shape parameter.
/// @param b      Scale parameter.
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gaminv(const Value &p, const Value &a, const Value &b, const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param p      Cumulative probabilities.
/// @param a      Shape parameter.
/// @param b      Scale parameter.
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> gaminv(const Value &p, const Value &a, const Value &b, const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gaminv(p, a, b, pcov, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Gamma random numbers (`r = gamrnd(a, b, ...)`).
/// @param a          Shape parameter.
/// @param b          Scale parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gamrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Unit-scale Gamma random numbers (`r = randg(...)`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value randg(keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Gamma distribution (`[m, v] = gamstat(a[, b])`).
/// @param a          Shape parameter.
/// @param b          Scale parameter (default `1`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gamstat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Shape parameter.
/// @param b          Scale parameter (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gamstat(const Value &a, const Value &b = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          Shape parameter.
/// @param b          Scale parameter (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gamstat(const Value &a, const Value &b = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gamstat(a, b, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Exponential PDF (`y = exppdf(x[, mu])`).
/// @param x          Evaluation points.
/// @param mu         Scale mean (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value exppdf(const Value &x, const Value &mu = Value(), keel::Allocator *mr = nullptr);

/// @brief Exponential CDF (`[p, plo, pup] = expcdf(x, ...)`).
/// @param x     Evaluation points.
/// @param opts  Optional `mu`, `pcov`, `alpha`, and `'upper'`.
/// @param outs  Output array slice `[p[, plo[, pup]]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void expcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value expcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> expcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; expcdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Exponential inverse CDF (`[x, xlo, xup] = expinv(p[, mu, pcov, alpha])`).
/// @param p      Cumulative probabilities.
/// @param mu     Scale mean (default `1`).
/// @param pcov   Optional variance.
/// @param alpha  Optional significance level.
/// @param outs   Output array slice `[x[, xlo[, xup]]]`.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void expinv(const Value &p, const Value &mu, const Value &pcov, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p      Cumulative probabilities.
/// @param mu     Scale mean (default `1`).
/// @param pcov   Optional variance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value expinv(const Value &p, const Value &mu = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param p      Cumulative probabilities.
/// @param mu     Scale mean (default `1`).
/// @param pcov   Optional variance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> expinv(const Value &p, const Value &mu = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; expinv(p, mu, pcov, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Exponential random numbers (`r = exprnd(mu, ...)`).
/// @param mu         Scale mean.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value exprnd(const Value &mu, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of exponential distribution (`[m, v] = expstat(mu)`).
/// @param mu         Scale mean.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void expstat(const Value &mu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param mu         Scale mean.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value expstat(const Value &mu, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param mu         Scale mean.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> expstat(const Value &mu, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; expstat(mu, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extreme value PDF (`y = evpdf(x[, mu, sigma])`).
/// @param x          Evaluation points.
/// @param mu         Location parameter (default `0`).
/// @param sigma      Scale parameter (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evpdf(const Value &x, const Value &mu = Value(), const Value &sigma = Value(), keel::Allocator *mr = nullptr);

/// @brief Extreme value CDF (`[p, plo, pup] = evcdf(x, ...)`).
/// @param x     Evaluation points.
/// @param opts  Optional positional parameters (`mu`, `sigma`, `pcov`, `alpha`) and `'upper'`.
/// @param outs  Output array slice `[p[, plo[, pup]]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void evcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> evcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; evcdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extreme value inverse CDF (`[x, xlo, xup] = evinv(p[, mu, sigma, pcov, alpha])`).
/// @param p      Cumulative probabilities.
/// @param mu     Location parameter (default `0`).
/// @param sigma  Scale parameter (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param outs   Output array slice `[x[, xlo[, xup]]]`.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void evinv(const Value &p, const Value &mu, const Value &sigma, const Value &pcov, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p      Cumulative probabilities.
/// @param mu     Location parameter (default `0`).
/// @param sigma  Scale parameter (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evinv(const Value &p, const Value &mu = Value(), const Value &sigma = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param p      Cumulative probabilities.
/// @param mu     Location parameter (default `0`).
/// @param sigma  Scale parameter (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> evinv(const Value &p, const Value &mu = Value(), const Value &sigma = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; evinv(p, mu, sigma, pcov, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extreme value random numbers (`r = evrnd(mu, sigma, ...)`).
/// @param mu         Location parameter.
/// @param sigma      Scale parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of extreme value distribution (`[m, v] = evstat(mu, sigma)`).
/// @param mu         Location parameter.
/// @param sigma      Scale parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void evstat(const Value &mu, const Value &sigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param mu         Location parameter.
/// @param sigma      Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evstat(const Value &mu, const Value &sigma, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param mu         Location parameter.
/// @param sigma      Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> evstat(const Value &mu, const Value &sigma, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; evstat(mu, sigma, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized extreme value PDF (`y = gevpdf(x, k, sigma, mu)`).
/// @param x          Evaluation points.
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param mu         Location parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevpdf(const Value &x, const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr = nullptr);

/// @brief Generalized extreme value CDF (`p = gevcdf(x, ...)`).
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Generalized extreme value inverse CDF (`x = gevinv(p, k, sigma, mu)`).
/// @param p          Cumulative probabilities.
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param mu         Location parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevinv(const Value &p, const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr = nullptr);

/// @brief Generalized extreme value random numbers (`r = gevrnd(k, sigma, mu, ...)`).
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param mu         Location parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevrnd(const Value &k, const Value &sigma, const Value &mu, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of GEV distribution (`[m, v] = gevstat(k, sigma, mu)`).
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param mu         Location parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gevstat(const Value &k, const Value &sigma, const Value &mu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param mu         Location parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevstat(const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param mu         Location parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gevstat(const Value &k, const Value &sigma, const Value &mu, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gevstat(k, sigma, mu, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized Pareto PDF (`y = gppdf(x, k, sigma, theta)`).
/// @param x          Evaluation points.
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param theta      Threshold location parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gppdf(const Value &x, const Value &k, const Value &sigma, const Value &theta, keel::Allocator *mr = nullptr);

/// @brief Generalized Pareto CDF (`p = gpcdf(x, ...)`).
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gpcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Generalized Pareto inverse CDF (`x = gpinv(p, k, sigma, theta)`).
/// @param p          Cumulative probabilities.
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param theta      Threshold location parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gpinv(const Value &p, const Value &k, const Value &sigma, const Value &theta, keel::Allocator *mr = nullptr);

/// @brief Generalized Pareto random numbers (`r = gprnd(k, sigma, theta, ...)`).
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param theta      Threshold location parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gprnd(const Value &k, const Value &sigma, const Value &theta, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Generalized Pareto distribution (`[m, v] = gpstat(k, sigma[, theta])`).
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param theta      Threshold location parameter (default `0`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gpstat(const Value &k, const Value &sigma, const Value &theta, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param theta      Threshold location parameter (default `0`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gpstat(const Value &k, const Value &sigma, const Value &theta = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param k          Shape parameter.
/// @param sigma      Scale parameter.
/// @param theta      Threshold location parameter (default `0`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gpstat(const Value &k, const Value &sigma, const Value &theta = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gpstat(k, sigma, theta, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Nakagami PDF (`y = nakapdf(x, mu, omega)`).
/// @param x          Evaluation points.
/// @param mu         Shape parameter.
/// @param omega      Spread parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nakapdf(const Value &x, const Value &mu, const Value &omega, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Nakagami CDF (`p = nakacdf(x, ...)`).
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nakacdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Nakagami inverse CDF (`x = nakainv(p, mu, omega)`).
/// @param p          Cumulative probabilities.
/// @param mu         Shape parameter.
/// @param omega      Spread parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nakainv(const Value &p, const Value &mu, const Value &omega, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Nakagami random numbers (`r = nakarnd(mu, omega, ...)`).
/// @param mu         Shape parameter.
/// @param omega      Spread parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nakarnd(const Value &mu, const Value &omega, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Nakagami distribution (`[m, v] = nakastat(mu, omega)`).
/// @param mu         Shape parameter.
/// @param omega      Spread parameter (optional).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void nakastat(const Value &mu, const Value &omega, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param mu         Shape parameter.
/// @param omega      Spread parameter (optional).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nakastat(const Value &mu, const Value &omega = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param mu         Shape parameter.
/// @param omega      Spread parameter (optional).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> nakastat(const Value &mu, const Value &omega = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; nakastat(mu, omega, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Rician PDF (`y = ricepdf(x, s, sigma)`).
/// @param x          Evaluation points.
/// @param s          Noncentrality parameter.
/// @param sigma      Scale parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ricepdf(const Value &x, const Value &s, const Value &sigma, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Rician CDF (`p = ricecdf(x, ...)`).
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ricecdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Rician inverse CDF (`x = riceinv(p, s, sigma)`).
/// @param p          Cumulative probabilities.
/// @param s          Noncentrality parameter.
/// @param sigma      Scale parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value riceinv(const Value &p, const Value &s, const Value &sigma, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Rician random numbers (`r = ricernd(s, sigma, ...)`).
/// @param s          Noncentrality parameter.
/// @param sigma      Scale parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ricernd(const Value &s, const Value &sigma, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Rician distribution (`[m, v] = ricestat(s, sigma)`).
/// @param s          Noncentrality parameter.
/// @param sigma      Scale parameter (optional).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ricestat(const Value &s, const Value &sigma, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param s          Noncentrality parameter.
/// @param sigma      Scale parameter (optional).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ricestat(const Value &s, const Value &sigma = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param s          Noncentrality parameter.
/// @param sigma      Scale parameter (optional).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ricestat(const Value &s, const Value &sigma = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ricestat(s, sigma, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Noncentral chi-square PDF (`y = ncx2pdf(x, v, delta)`).
/// @param x          Evaluation points.
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncx2pdf(const Value &x, const Value &v, const Value &delta, keel::Allocator *mr = nullptr);

/// @brief Noncentral chi-square CDF (`p = ncx2cdf(x, v, delta[, 'upper'])`).
/// @param x          Evaluation points.
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncx2cdf(const Value &x, const Value &v, const Value &delta, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Noncentral chi-square inverse CDF (`x = ncx2inv(p, v, delta)`).
/// @param p          Cumulative probabilities.
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncx2inv(const Value &p, const Value &v, const Value &delta, keel::Allocator *mr = nullptr);

/// @brief Noncentral chi-square random numbers (`r = ncx2rnd(v, delta, ...)`).
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncx2rnd(const Value &v, const Value &delta, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of noncentral chi-square distribution (`[m, v] = ncx2stat(v, delta)`).
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ncx2stat(const Value &v, const Value &delta, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ncx2stat(const Value &v, const Value &delta, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param v          Degrees of freedom.
/// @param delta      Noncentrality parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ncx2stat(const Value &v, const Value &delta, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ncx2stat(v, delta, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Continuous uniform PDF (`y = unifpdf(x[, a, b])`).
/// @param x          Evaluation points.
/// @param a          Lower endpoint (default `0`).
/// @param b          Upper endpoint (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unifpdf(const Value &x, const Value &a = Value(), const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Continuous uniform CDF (`p = unifcdf(x, ...)`).
/// @param x          Evaluation points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unifcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Continuous uniform inverse CDF (`x = unifinv(p[, a, b])`).
/// @param p          Cumulative probabilities.
/// @param a          Lower endpoint (default `0`).
/// @param b          Upper endpoint (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unifinv(const Value &p, const Value &a = Value(), const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Continuous uniform random numbers (`r = unifrnd(a, b, ...)`).
/// @param a          Lower endpoint.
/// @param b          Upper endpoint.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unifrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of continuous uniform distribution (`[m, v] = unifstat(a, b)`).
/// @param a          Lower endpoint.
/// @param b          Upper endpoint.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void unifstat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Lower endpoint.
/// @param b          Upper endpoint.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unifstat(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          Lower endpoint.
/// @param b          Upper endpoint.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> unifstat(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; unifstat(a, b, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lognormal PDF (`y = lognpdf(x[, mu, sigma])`).
/// @param x          Evaluation points.
/// @param mu         Log-mean (default `0`).
/// @param sigma      Log-std (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lognpdf(const Value &x, const Value &mu = Value(), const Value &sigma = Value(), keel::Allocator *mr = nullptr);

/// @brief Lognormal CDF (`[p, plo, pup] = logncdf(x, ...)`).
/// @param x     Evaluation points.
/// @param opts  Optional positional parameters (`mu`, `sigma`, `pcov`, `alpha`) and `'upper'`.
/// @param outs  Output array slice `[p[, plo[, pup]]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void logncdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value logncdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> logncdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; logncdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lognormal inverse CDF (`[x, xlo, xup] = logninv(p[, mu, sigma, pcov, alpha])`).
/// @param p      Cumulative probabilities.
/// @param mu     Log-mean (default `0`).
/// @param sigma  Log-std (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param outs   Output array slice `[x[, xlo[, xup]]]`.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void logninv(const Value &p, const Value &mu, const Value &sigma, const Value &pcov, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p      Cumulative probabilities.
/// @param mu     Log-mean (default `0`).
/// @param sigma  Log-std (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value logninv(const Value &p, const Value &mu = Value(), const Value &sigma = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param p      Cumulative probabilities.
/// @param mu     Log-mean (default `0`).
/// @param sigma  Log-std (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> logninv(const Value &p, const Value &mu = Value(), const Value &sigma = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; logninv(p, mu, sigma, pcov, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lognormal random numbers (`r = lognrnd(mu, sigma, ...)`).
/// @param mu         Log-mean.
/// @param sigma      Log-std.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lognrnd(const Value &mu, const Value &sigma, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of lognormal distribution (`[m, v] = lognstat(mu, sigma)`).
/// @param mu         Log-mean.
/// @param sigma      Log-std.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lognstat(const Value &mu, const Value &sigma, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param mu         Log-mean.
/// @param sigma      Log-std.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lognstat(const Value &mu, const Value &sigma, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param mu         Log-mean.
/// @param sigma      Log-std.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> lognstat(const Value &mu, const Value &sigma, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lognstat(mu, sigma, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Weibull PDF (`y = wblpdf(x[, a, b])`).
/// @param x          Evaluation points.
/// @param a          Scale parameter (default `1`).
/// @param b          Shape parameter (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wblpdf(const Value &x, const Value &a = Value(), const Value &b = Value(), keel::Allocator *mr = nullptr);

/// @brief Weibull CDF (`[p, plo, pup] = wblcdf(x, ...)`).
/// @param x     Evaluation points.
/// @param opts  Optional positional parameters (`a`, `b`, `pcov`, `alpha`) and `'upper'`.
/// @param outs  Output array slice `[p[, plo[, pup]]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void wblcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wblcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x     Evaluation points.
/// @param opts  Optional parameters and `'upper'`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> wblcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; wblcdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Weibull inverse CDF (`[x, xlo, xup] = wblinv(p[, a, b, pcov, alpha])`).
/// @param p      Cumulative probabilities.
/// @param a      Scale parameter (default `1`).
/// @param b      Shape parameter (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param outs   Output array slice `[x[, xlo[, xup]]]`.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void wblinv(const Value &p, const Value &a, const Value &b, const Value &pcov, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p      Cumulative probabilities.
/// @param a      Scale parameter (default `1`).
/// @param b      Shape parameter (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wblinv(const Value &p, const Value &a = Value(), const Value &b = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param p      Cumulative probabilities.
/// @param a      Scale parameter (default `1`).
/// @param b      Shape parameter (default `1`).
/// @param pcov   Optional covariance.
/// @param alpha  Optional significance level.
/// @param mr     Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> wblinv(const Value &p, const Value &a = Value(), const Value &b = Value(), const Value &pcov = Value(), const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; wblinv(p, a, b, pcov, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Weibull random numbers (`r = wblrnd(a, b, ...)`).
/// @param a          Scale parameter.
/// @param b          Shape parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wblrnd(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Weibull distribution (`[m, v] = wblstat(a, b)`).
/// @param a          Scale parameter.
/// @param b          Shape parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void wblstat(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Scale parameter.
/// @param b          Shape parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wblstat(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param a          Scale parameter.
/// @param b          Shape parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> wblstat(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; wblstat(a, b, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Rayleigh PDF (`y = raylpdf(x, b)`).
/// @param x          Evaluation points.
/// @param b          Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value raylpdf(const Value &x, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Rayleigh CDF (`p = raylcdf(x[, b, 'upper'])`).
/// @param x          Evaluation points.
/// @param b          Scale parameter or `'upper'`.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value raylcdf(const Value &x, const Value &b = Value(), const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Rayleigh inverse CDF (`x = raylinv(p, b)`).
/// @param p          Cumulative probabilities.
/// @param b          Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value raylinv(const Value &p, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Rayleigh random numbers (`r = raylrnd(b, ...)`).
/// @param b          Scale parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value raylrnd(const Value &b, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Rayleigh distribution (`[m, v] = raylstat(b)`).
/// @param b          Scale parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void raylstat(const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param b          Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value raylstat(const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param b          Scale parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> raylstat(const Value &b, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; raylstat(b, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Poisson PDF (`y = poisspdf(x, lambda)`).
/// @param x          Evaluation counts.
/// @param lambda     Mean rate parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value poisspdf(const Value &x, const Value &lambda, keel::Allocator *mr = nullptr);

/// @brief Poisson CDF (`p = poisscdf(x, lambda[, 'upper'])`).
/// @param x          Evaluation counts.
/// @param lambda     Mean rate parameter.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value poisscdf(const Value &x, const Value &lambda, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Poisson inverse CDF (`x = poissinv(p, lambda)`).
/// @param p          Cumulative probabilities.
/// @param lambda     Mean rate parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value poissinv(const Value &p, const Value &lambda, keel::Allocator *mr = nullptr);

/// @brief Poisson random numbers (`r = poissrnd(lambda, ...)`).
/// @param lambda     Mean rate parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value poissrnd(const Value &lambda, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Poisson distribution (`[m, v] = poisstat(lambda)`).
/// @param lambda     Mean rate parameter.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void poisstat(const Value &lambda, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param lambda     Mean rate parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value poisstat(const Value &lambda, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param lambda     Mean rate parameter.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> poisstat(const Value &lambda, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; poisstat(lambda, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Binomial PDF (`y = binopdf(x, n, p)`).
/// @param x          Success counts.
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value binopdf(const Value &x, const Value &n, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Binomial CDF (`p = binocdf(x, n, p[, 'upper'])`).
/// @param x          Success counts.
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value binocdf(const Value &x, const Value &n, const Value &p, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Binomial inverse CDF (`x = binoinv(y, n, p)`).
/// @param y          Cumulative probabilities.
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value binoinv(const Value &y, const Value &n, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Binomial random numbers (`r = binornd(n, p, ...)`).
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value binornd(const Value &n, const Value &p, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of Binomial distribution (`[m, v] = binostat(n, p)`).
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void binostat(const Value &n, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value binostat(const Value &n, const Value &p, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param n          Number of trials.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> binostat(const Value &n, const Value &p, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; binostat(n, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Discrete uniform PDF (`y = unidpdf(x, n)`).
/// @param x          Evaluation integers.
/// @param n          Maximum integer support.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unidpdf(const Value &x, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Discrete uniform CDF (`p = unidcdf(x, n[, 'upper'])`).
/// @param x          Evaluation integers.
/// @param n          Maximum integer support.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unidcdf(const Value &x, const Value &n, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Discrete uniform inverse CDF (`x = unidinv(p, n)`).
/// @param p          Cumulative probabilities.
/// @param n          Maximum integer support.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unidinv(const Value &p, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Discrete uniform random numbers (`r = unidrnd(n, ...)`).
/// @param n          Maximum integer support.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unidrnd(const Value &n, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of discrete uniform distribution (`[m, v] = unidstat(n)`).
/// @param n          Maximum integer support.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void unidstat(const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param n          Maximum integer support.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unidstat(const Value &n, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param n          Maximum integer support.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> unidstat(const Value &n, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; unidstat(n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Geometric PDF (`y = geopdf(x, p)`).
/// @param x          Failure counts before success.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value geopdf(const Value &x, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Geometric CDF (`p = geocdf(x, P[, 'upper'])`).
/// @param x          Failure counts before success.
/// @param p          Success probability.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value geocdf(const Value &x, const Value &p, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Geometric inverse CDF (`x = geoinv(q, p)`).
/// @param q          Cumulative probabilities.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value geoinv(const Value &q, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Geometric random numbers (`r = geornd(p, ...)`).
/// @param p          Success probability.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value geornd(const Value &p, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of geometric distribution (`[m, v] = geostat(p)`).
/// @param p          Success probability.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void geostat(const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value geostat(const Value &p, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> geostat(const Value &p, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; geostat(p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Negative binomial PDF (`y = nbinpdf(x, r, p)`).
/// @param x          Failure counts.
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nbinpdf(const Value &x, const Value &r, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Negative binomial CDF (`p = nbincdf(x, r, P[, 'upper'])`).
/// @param x          Failure counts.
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nbincdf(const Value &x, const Value &r, const Value &p, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Negative binomial inverse CDF (`x = nbininv(y, r, p)`).
/// @param y          Cumulative probabilities.
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nbininv(const Value &y, const Value &r, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Negative binomial random numbers (`r = nbinrnd(R, p, ...)`).
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nbinrnd(const Value &r, const Value &p, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of negative binomial distribution (`[m, v] = nbinstat(r, p)`).
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void nbinstat(const Value &r, const Value &p, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nbinstat(const Value &r, const Value &p, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param r          Target number of successes.
/// @param p          Success probability.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> nbinstat(const Value &r, const Value &p, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; nbinstat(r, p, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Hypergeometric PDF (`y = hygepdf(x, M, K, N)`).
/// @param x          Observed marked draws.
/// @param m          Population size.
/// @param k          Number of marked items in population.
/// @param n          Number of draws.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value hygepdf(const Value &x, const Value &m, const Value &k, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Hypergeometric CDF (`p = hygecdf(x, M, K, N[, 'upper'])`).
/// @param x          Observed marked draws.
/// @param m          Population size.
/// @param k          Number of marked items.
/// @param n          Number of draws.
/// @param flag       Optional `'upper'` flag.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value hygecdf(const Value &x, const Value &m, const Value &k, const Value &n, const Value &flag = Value(), keel::Allocator *mr = nullptr);

/// @brief Hypergeometric inverse CDF (`x = hygeinv(p, M, K, N)`).
/// @param p          Cumulative probabilities.
/// @param m          Population size.
/// @param k          Number of marked items.
/// @param n          Number of draws.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value hygeinv(const Value &p, const Value &m, const Value &k, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Hypergeometric random numbers (`r = hygernd(M, K, N, ...)`).
/// @param m          Population size.
/// @param k          Number of marked items.
/// @param n          Number of draws.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value hygernd(const Value &m, const Value &k, const Value &n, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Mean and variance of hypergeometric distribution (`[m, v] = hygestat(M, K, N)`).
/// @param m          Population size.
/// @param k          Number of marked items.
/// @param n          Number of draws.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void hygestat(const Value &m, const Value &k, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param m          Population size.
/// @param k          Number of marked items.
/// @param n          Number of draws.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value hygestat(const Value &m, const Value &k, const Value &n, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param m          Population size.
/// @param k          Number of marked items.
/// @param n          Number of draws.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> hygestat(const Value &m, const Value &k, const Value &n, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; hygestat(m, k, n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multivariate normal PDF (`y = mvnpdf(X[, Mu, Sigma])`).
/// @param x          Evaluation matrix (`n x d`).
/// @param mu         Mean vector (`1 x d` or `n x d`, default `0`).
/// @param sigma      Covariance matrix (`d x d` or 3-D, default `I`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mvnpdf(const Value &x, const Value &mu = Value(), const Value &sigma = Value(), keel::Allocator *mr = nullptr);

/// @brief Multivariate normal random numbers (`[R, T] = mvnrnd(mu, sigma[, cases, T])`).
/// @param mu         Mean vector or matrix.
/// @param sigma      Covariance matrix.
/// @param cases      Number of random vectors.
/// @param t          Optional Cholesky factor.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void mvnrnd(const Value &mu, const Value &sigma, const Value &cases, const Value &t, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param mu         Mean vector or matrix.
/// @param sigma      Covariance matrix.
/// @param cases      Number of random vectors.
/// @param t          Optional Cholesky factor.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mvnrnd(const Value &mu, const Value &sigma, const Value &cases = Value(), const Value &t = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param mu         Mean vector or matrix.
/// @param sigma      Covariance matrix.
/// @param cases      Number of random vectors.
/// @param t          Optional Cholesky factor.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> mvnrnd(const Value &mu, const Value &sigma, const Value &cases = Value(), const Value &t = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; mvnrnd(mu, sigma, cases, t, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multivariate normal CDF (`[p, err] = mvncdf(X, ...)`).
/// @param x     Upper integration bounds (or lower bounds with 4+ args).
/// @param opts  Optional positional parameters and options struct.
/// @param outs  Output array slice `[p[, err]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void mvncdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Upper integration bounds.
/// @param opts  Optional positional parameters and options struct.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mvncdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x     Upper integration bounds.
/// @param opts  Optional positional parameters and options struct.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> mvncdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; mvncdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multivariate t random numbers (`R = mvtrnd(C, df[, cases])`).
/// @param c          Correlation/scale matrix.
/// @param df         Degrees of freedom.
/// @param cases      Number of random rows.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mvtrnd(const Value &c, const Value &df, const Value &cases = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Multivariate t CDF (`[p, err] = mvtcdf(X, ...)`).
/// @param x     Upper bounds (or lower bounds with 4+ args).
/// @param opts  Optional positional parameters and options.
/// @param outs  Output array slice `[p[, err]]`.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void mvtcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Upper bounds (or lower bounds with 4+ args).
/// @param opts  Optional positional parameters and options.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mvtcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x     Upper bounds (or lower bounds with 4+ args).
/// @param opts  Optional positional parameters and options.
/// @param mr    Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> mvtcdf(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; mvtcdf(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multivariate t PDF (`y = mvtpdf(X, C, df)`).
/// @param x          Evaluation matrix (`n x d`).
/// @param c          Correlation/scale matrix.
/// @param df         Degrees of freedom.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mvtpdf(const Value &x, const Value &c, const Value &df, keel::Allocator *mr = nullptr);

/// @brief Multinomial random numbers (`R = mnrnd(n, p[, m])`).
/// @param n          Number of trials.
/// @param p          Category probabilities.
/// @param m          Number of multinomial samples.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mnrnd(const Value &n, const Value &p, const Value &m = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Multinomial PDF (`y = mnpdf(X, P)`).
/// @param x          Category counts.
/// @param p          Category probabilities.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mnpdf(const Value &x, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Wishart random matrix (`[W, D] = wishrnd(Sigma, df[, D])`).
/// @param sigma      Scale matrix.
/// @param df         Degrees of freedom.
/// @param d          Optional Cholesky factor of @p sigma.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void wishrnd(const Value &sigma, const Value &df, const Value &d, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param sigma      Scale matrix.
/// @param df         Degrees of freedom.
/// @param d          Optional Cholesky factor of @p sigma.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wishrnd(const Value &sigma, const Value &df, const Value &d = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param sigma      Scale matrix.
/// @param df         Degrees of freedom.
/// @param d          Optional Cholesky factor of @p sigma.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> wishrnd(const Value &sigma, const Value &df, const Value &d = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; wishrnd(sigma, df, d, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Inverse Wishart random matrix (`[W, DI] = iwishrnd(Tau, df[, DI])`).
/// @param tau        Scale matrix.
/// @param df         Degrees of freedom.
/// @param di         Optional inverse Cholesky factor.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void iwishrnd(const Value &tau, const Value &df, const Value &di, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param tau        Scale matrix.
/// @param df         Degrees of freedom.
/// @param di         Optional inverse Cholesky factor.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value iwishrnd(const Value &tau, const Value &df, const Value &di = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param tau        Scale matrix.
/// @param df         Degrees of freedom.
/// @param di         Optional inverse Cholesky factor.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> iwishrnd(const Value &tau, const Value &df, const Value &di = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; iwishrnd(tau, df, di, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Copula probability density (`y = copulapdf(family, u, param, ...)`).
/// @param family     Copula family name.
/// @param u          Uniform margins in `[0, 1]`.
/// @param param      Copula correlation or scalar parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value copulapdf(const Value &family, const Value &u, const Value &param, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Copula cumulative distribution (`p = copulacdf(family, u, param, ...)`).
/// @param family     Copula family name.
/// @param u          Uniform margins in `[0, 1]`.
/// @param param      Copula correlation or scalar parameter.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value copulacdf(const Value &family, const Value &u, const Value &param, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Normal parameter estimates and CIs (`[muhat, sigmahat, muci, sigmaci] = normfit(x, ...)`).
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void normfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> normfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; normfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Poisson parameter estimate and CI (`[lambdahat, lambdaci] = poissfit(x[, alpha])`).
/// @param x          Sample count vector.
/// @param alpha      Significance level (default `0.05`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void poissfit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample count vector.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value poissfit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Sample count vector.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> poissfit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; poissfit(x, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Exponential parameter estimate and CI (`[muhat, muci] = expfit(x[, alpha, cens, freq])`).
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void expfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value expfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> expfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; expfit(x, alpha, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Uniform parameter estimates (`[ahat, bhat, aci, bci] = unifit(x[, alpha])`).
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void unifit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value unifit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> unifit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; unifit(x, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lognormal parameter estimates and CIs (`[parmhat, parmci] = lognfit(x, ...)`).
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lognfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lognfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> lognfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lognfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Gamma parameter estimates and CIs (`[parmhat, parmci] = gamfit(x, ...)`).
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gamfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gamfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gamfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gamfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Weibull parameter estimates and CIs (`[parmhat, parmci] = wblfit(x, ...)`).
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void wblfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wblfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Positive sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> wblfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; wblfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Beta parameter estimates and CIs (`[parmhat, parmci] = betafit(x[, alpha])`).
/// @param x          Sample data in `(0, 1)`.
/// @param alpha      Significance level (default `0.05`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void betafit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data in `(0, 1)`.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betafit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Sample data in `(0, 1)`.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> betafit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; betafit(x, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Negative binomial parameter estimates and CIs (`[parmhat, parmci] = nbinfit(x, ...)`).
/// @param x          Sample non-negative counts.
/// @param alpha      Significance level (default `0.05`).
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void nbinfit(const Value &x, const Value &alpha, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample non-negative counts.
/// @param alpha      Significance level (default `0.05`).
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nbinfit(const Value &x, const Value &alpha = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Sample non-negative counts.
/// @param alpha      Significance level (default `0.05`).
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> nbinfit(const Value &x, const Value &alpha = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; nbinfit(x, alpha, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extreme value parameter estimates and CIs (`[parmhat, parmci] = evfit(x, ...)`).
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void evfit(const Value &x, const Value &alpha, const Value &censoring, const Value &freq, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> evfit(const Value &x, const Value &alpha = Value(), const Value &censoring = Value(), const Value &freq = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; evfit(x, alpha, censoring, freq, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized Pareto parameter estimates and CIs (`[parmhat, parmci] = gpfit(x, ...)`).
/// @param x          Positive exceedance data.
/// @param alpha      Significance level.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gpfit(const Value &x, const Value &alpha, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Positive exceedance data.
/// @param alpha      Significance level.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gpfit(const Value &x, const Value &alpha = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Positive exceedance data.
/// @param alpha      Significance level.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gpfit(const Value &x, const Value &alpha = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gpfit(x, alpha, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized extreme value parameter estimates and CIs (`[parmhat, parmci] = gevfit(x, ...)`).
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param options    Optimization options (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gevfit(const Value &x, const Value &alpha, const Value &options, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevfit(const Value &x, const Value &alpha = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Sample data.
/// @param alpha      Significance level.
/// @param options    Optimization options (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gevfit(const Value &x, const Value &alpha = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gevfit(x, alpha, options, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Binomial success probability estimate and Clopper-Pearson CI (`[phat, pci] = binofit(x, n[, alpha])`).
/// @param x          Number of successes.
/// @param n          Number of trials.
/// @param alpha      Significance level (default `0.05`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void binofit(const Value &x, const Value &n, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Number of successes.
/// @param n          Number of trials.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value binofit(const Value &x, const Value &n, const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Number of successes.
/// @param n          Number of trials.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> binofit(const Value &x, const Value &n, const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; binofit(x, n, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Rayleigh scale estimate and CI (`[bhat, bci] = raylfit(x[, alpha])`).
/// @param x          Positive sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void raylfit(const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Positive sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value raylfit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Positive sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> raylfit(const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; raylfit(x, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Normal negative log-likelihood (`[nlogL, avar] = normlike(params, data[, cens, freq])`).
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void normlike(const Value &params, const Value &data, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value normlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> normlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; normlike(params, data, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Exponential negative log-likelihood (`[nlogL, avar] = explike(params, data[, cens, freq])`).
/// @param params     Scale parameter `mu`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void explike(const Value &params, const Value &data, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Scale parameter `mu`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value explike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Scale parameter `mu`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> explike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; explike(params, data, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lognormal negative log-likelihood (`[nlogL, avar] = lognlike(params, data[, cens, freq])`).
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lognlike(const Value &params, const Value &data, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lognlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> lognlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lognlike(params, data, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Gamma negative log-likelihood (`[nlogL, avar] = gamlike(params, data[, cens, freq])`).
/// @param params     Parameters `[a b]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gamlike(const Value &params, const Value &data, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[a b]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gamlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[a b]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gamlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gamlike(params, data, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Beta negative log-likelihood (`[nlogL, avar] = betalike(params, data)`).
/// @param params     Parameters `[a b]`.
/// @param data       Sample data.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void betalike(const Value &params, const Value &data, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[a b]`.
/// @param data       Sample data.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value betalike(const Value &params, const Value &data, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[a b]`.
/// @param data       Sample data.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> betalike(const Value &params, const Value &data, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; betalike(params, data, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Weibull negative log-likelihood (`[nlogL, avar] = wbllike(params, data[, cens, freq])`).
/// @param params     Parameters `[A B]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void wbllike(const Value &params, const Value &data, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[A B]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value wbllike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[A B]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> wbllike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; wbllike(params, data, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extreme value negative log-likelihood (`[nlogL, avar] = evlike(params, data[, cens, freq])`).
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void evlike(const Value &params, const Value &data, const Value &censoring, const Value &freq, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[mu sigma]`.
/// @param data       Sample data.
/// @param censoring  Right-censoring indicator.
/// @param freq       Observation frequencies.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> evlike(const Value &params, const Value &data, const Value &censoring = Value(), const Value &freq = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; evlike(params, data, censoring, freq, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized extreme value negative log-likelihood (`[nlogL, avar] = gevlike(params, data)`).
/// @param params     Parameters `[k sigma mu]`.
/// @param data       Sample data.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gevlike(const Value &params, const Value &data, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[k sigma mu]`.
/// @param data       Sample data.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gevlike(const Value &params, const Value &data, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[k sigma mu]`.
/// @param data       Sample data.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gevlike(const Value &params, const Value &data, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gevlike(params, data, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized Pareto negative log-likelihood (`[nlogL, avar] = gplike(params, data)`).
/// @param params     Parameters `[k sigma]`.
/// @param data       Sample data.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void gplike(const Value &params, const Value &data, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param params     Parameters `[k sigma]`.
/// @param data       Sample data.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value gplike(const Value &params, const Value &data, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param params     Parameters `[k sigma]`.
/// @param data       Sample data.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> gplike(const Value &params, const Value &data, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gplike(params, data, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Maximum likelihood estimates (`[phat, pci] = mle(data, ...)`).
/// @param data       Sample data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void mle(const Value &data, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param data       Sample data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mle(const Value &data, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param data       Sample data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> mle(const Value &data, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; mle(data, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Fit parametric probability distribution (`pd = fitdist(x, distname, ...)`).
/// @param x          Sample data vector.
/// @param distname   Distribution name.
/// @param censoring  Optional Name-Value or censoring.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fitdist(const Value &x = Value(), const Value &distname = Value(), const Value &censoring = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Cluster Analysis, Dimensionality Reduction & Classification ──

/// @brief Pairwise distance vector (`Y = pdist(X, ...)`).
/// @param x          Observation matrix (`n x p`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value pdist(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Pairwise distance between two sets (`[D, I] = pdist2(X, Y, ...)`).
/// @param x          First observation matrix.
/// @param y          Second observation matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void pdist2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First observation matrix.
/// @param y          Second observation matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value pdist2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          First observation matrix.
/// @param y          Second observation matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> pdist2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; pdist2(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Format distance matrix/vector (`Z = squareform(Y[, direction])`).
/// @param x          Condensed distance vector or square distance matrix.
/// @param direction  Optional conversion direction (`'tomatrix'` or `'tovector'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value squareform(const Value &x, const Value &direction = Value(), keel::Allocator *mr = nullptr);

/// @brief Mahalanobis distance (`d2 = mahal(Y, X)`).
/// @param y          Query observation matrix.
/// @param x          Reference observation matrix.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value mahal(const Value &y, const Value &x, keel::Allocator *mr = nullptr);

/// @brief k-means clustering (`[idx, C, sumd, D] = kmeans(X, k, ...)`).
/// @param x          Observation matrix (`n x p`).
/// @param k          Number of clusters.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void kmeans(const Value &x, const Value &k, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Observation matrix (`n x p`).
/// @param k          Number of clusters.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kmeans(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Observation matrix (`n x p`).
/// @param k          Number of clusters.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> kmeans(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; kmeans(x, k, opts, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Fuzzy C-Means clustering (`[centers, U, obj_fcn] = fcm(data, cluster_n[, options])`).
/// @param data       Observation matrix (`n x p`).
/// @param clusterN   Number of clusters (`>= 1`).
/// @param options    Optional options vector `[exponent, max_iter, min_impro]` or struct.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void fcm(const Value &data, const Value &clusterN, const Value &options, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param data       Observation matrix (`n x p`).
/// @param clusterN   Number of clusters (`>= 1`).
/// @param options    Optional options vector `[exponent, max_iter, min_impro]` or struct.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fcm(const Value &data, const Value &clusterN, const Value &options = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param data       Observation matrix (`n x p`).
/// @param clusterN   Number of clusters (`>= 1`).
/// @param options    Optional options vector `[exponent, max_iter, min_impro]` or struct.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> fcm(const Value &data, const Value &clusterN, const Value &options = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; fcm(data, clusterN, options, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Evaluate optimal number of clusters (`eva = evalclusters(X, clust, criterion, ...)`).
/// @param x          Observation matrix.
/// @param clust      Clustering algorithm name or matrix.
/// @param criterion  Evaluation criterion name.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value evalclusters(const Value &x, const Value &clust, const Value &criterion, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief k-medoids clustering (`[idx, C, sumd, D, midx, info] = kmedoids(X, k, ...)`).
/// @param x          Observation matrix (`n x p`).
/// @param k          Number of clusters.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void kmedoids(const Value &x, const Value &k, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Observation matrix (`n x p`).
/// @param k          Number of clusters.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kmedoids(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..6`).
/// @param x          Observation matrix (`n x p`).
/// @param k          Number of clusters.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 6u)
[[nodiscard]] inline ValueOut<N> kmedoids(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; kmedoids(x, k, opts, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief DBSCAN density-based clustering (`[idx, corepts] = dbscan(X, epsilon, minpts, ...)`).
/// @param x          Observation matrix (`n x p`).
/// @param epsilon    Neighborhood radius.
/// @param minpts     Minimum neighbors for core points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void dbscan(const Value &x, const Value &epsilon, const Value &minpts, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Observation matrix (`n x p`).
/// @param epsilon    Neighborhood radius.
/// @param minpts     Minimum neighbors for core points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value dbscan(const Value &x, const Value &epsilon, const Value &minpts, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Observation matrix (`n x p`).
/// @param epsilon    Neighborhood radius.
/// @param minpts     Minimum neighbors for core points.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> dbscan(const Value &x, const Value &epsilon, const Value &minpts, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; dbscan(x, epsilon, minpts, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Agglomerative hierarchical cluster tree (`Z = linkage(Y, ...)`).
/// @param y          Condensed distance vector or observation matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value linkage(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct clusters from hierarchical tree (`T = cluster(Z, ...)`).
/// @param z          Hierarchical cluster tree from @ref linkage.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value cluster(const Value &z, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Hierarchical clustering directly from data (`T = clusterdata(X, ...)`).
/// @param x          Observation matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value clusterdata(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Cophenetic correlation coefficient (`[c, d] = cophenet(Z, Y)`).
/// @param z          Hierarchical cluster tree.
/// @param y          Original condensed distance vector.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void cophenet(const Value &z, const Value &y, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param z          Hierarchical cluster tree.
/// @param y          Original condensed distance vector.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value cophenet(const Value &z, const Value &y, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param z          Hierarchical cluster tree.
/// @param y          Original condensed distance vector.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> cophenet(const Value &z, const Value &y, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; cophenet(z, y, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Inconsistency values of a cluster tree (`Y = inconsistent(Z[, d])`).
/// @param z          Hierarchical cluster tree.
/// @param d          Link depth (default `2`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value inconsistent(const Value &z, const Value &d = Value(), keel::Allocator *mr = nullptr);

/// @brief Silhouette values (`s = silhouette(X, clust, ...)`).
/// @param x          Observation matrix.
/// @param clust      Cluster assignments vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value silhouette(const Value &x, const Value &clust, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief k-nearest neighbors search (`[Idx, D] = knnsearch(X, Y, ...)`).
/// @param x          Reference data matrix.
/// @param y          Query data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void knnsearch(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Reference data matrix.
/// @param y          Query data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value knnsearch(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Reference data matrix.
/// @param y          Query data matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> knnsearch(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; knnsearch(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Radius neighbor search (`[Idx, D] = rangesearch(X, Y, r, ...)`).
/// @param x          Reference data matrix.
/// @param y          Query data matrix.
/// @param r          Search radius.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void rangesearch(const Value &x, const Value &y, const Value &r, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Reference data matrix.
/// @param y          Query data matrix.
/// @param r          Search radius.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value rangesearch(const Value &x, const Value &y, const Value &r, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Reference data matrix.
/// @param y          Query data matrix.
/// @param r          Search radius.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> rangesearch(const Value &x, const Value &y, const Value &r, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; rangesearch(x, y, r, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Principal component analysis (`[coeff, score, latent, tsquared, explained, mu] = pca(X, ...)`).
/// @param x          Data matrix (`n x p`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void pca(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data matrix (`n x p`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value pca(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..6`).
/// @param x          Data matrix (`n x p`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 6u)
[[nodiscard]] inline ValueOut<N> pca(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; pca(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief PCA from covariance matrix (`[coeff, latent, explained] = pcacov(V)`).
/// @param v          Covariance or correlation matrix.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void pcacov(const Value &v, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param v          Covariance or correlation matrix.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value pcacov(const Value &v, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param v          Covariance or correlation matrix.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> pcacov(const Value &v, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; pcacov(v, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Residuals from PCA (`[residuals, reconstructed] = pcares(X, ndim)`).
/// @param x          Data matrix (`n x p`).
/// @param ndim       Number of retained principal components.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void pcares(const Value &x, const Value &ndim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data matrix (`n x p`).
/// @param ndim       Number of retained principal components.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value pcares(const Value &x, const Value &ndim, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Data matrix (`n x p`).
/// @param ndim       Number of retained principal components.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> pcares(const Value &x, const Value &ndim, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; pcares(x, ndim, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Discriminant analysis classification (`[class, err, posterior, logp] = classify(sample, training, group, ...)`).
/// @param sample     Test samples.
/// @param training   Training samples.
/// @param group      Training group labels.
/// @param type       Discriminant type (`'linear'`, `'quadratic'`, etc.).
/// @param prior      Prior probabilities (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void classify(const Value &sample, const Value &training, const Value &group, const Value &type, const Value &prior, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param sample     Test samples.
/// @param training   Training samples.
/// @param group      Training group labels.
/// @param type       Discriminant type (`'linear'`, `'quadratic'`, etc.).
/// @param prior      Prior probabilities (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value classify(const Value &sample, const Value &training, const Value &group, const Value &type = Value(), const Value &prior = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..5`).
/// @param sample     Test samples.
/// @param training   Training samples.
/// @param group      Training group labels.
/// @param type       Discriminant type (`'linear'`, `'quadratic'`, `'mahalanobis'`, etc.).
/// @param prior      Prior probabilities (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> classify(const Value &sample, const Value &training, const Value &group, const Value &type = Value(), const Value &prior = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; classify(sample, training, group, type, prior, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Hypothesis Tests & ANOVA ──

/// @brief One-sample or paired-sample t-test (`[h, p, ci, stats] = ttest(x, ...)`).
/// @param x          Sample data vector/matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ttest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data vector/matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ttest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data vector/matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ttest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ttest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Two-sample t-test (`[h, p, ci, stats] = ttest2(x, y, ...)`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ttest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ttest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ttest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ttest2(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief One-sample z-test (`[h, p, ci, zval] = ztest(x, m, sigma, ...)`).
/// @param x          Sample data.
/// @param m          Null hypothesis mean.
/// @param sigma      Known population standard deviation.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ztest(const Value &x, const Value &m, const Value &sigma, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param m          Null hypothesis mean.
/// @param sigma      Known population standard deviation.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ztest(const Value &x, const Value &m, const Value &sigma, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param m          Null hypothesis mean.
/// @param sigma      Known population standard deviation.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> ztest(const Value &x, const Value &m, const Value &sigma, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ztest(x, m, sigma, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief One-sample variance chi-square test (`[h, p, ci, stats] = vartest(x, v, ...)`).
/// @param x          Sample data.
/// @param v          Null hypothesis variance.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void vartest(const Value &x, const Value &v, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param v          Null hypothesis variance.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value vartest(const Value &x, const Value &v, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param v          Null hypothesis variance.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> vartest(const Value &x, const Value &v, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; vartest(x, v, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Two-sample F-test for equal variances (`[h, p, ci, stats] = vartest2(x, y, ...)`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void vartest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value vartest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> vartest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; vartest2(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief One-sample Kolmogorov-Smirnov test (`[h, p, ksstat, cv] = kstest(x, ...)`).
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void kstest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kstest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> kstest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; kstest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Two-sample Kolmogorov-Smirnov test (`[h, p, ks2stat] = kstest2(x1, x2, ...)`).
/// @param x1         First sample.
/// @param x2         Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void kstest2(const Value &x1, const Value &x2, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x1         First sample.
/// @param x2         Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kstest2(const Value &x1, const Value &x2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x1         First sample.
/// @param x2         Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> kstest2(const Value &x1, const Value &x2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; kstest2(x1, x2, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Lilliefors test for normality (`[h, p, kstat, critval] = lillietest(x, ...)`).
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lillietest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lillietest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> lillietest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lillietest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Jarque-Bera test for normality (`[h, p, jbstat, critval] = jbtest(x[, alpha, mctol])`).
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mctol      Monte Carlo tolerance (optional).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void jbtest(const Value &x, const Value &alpha, const Value &mctol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mctol      Monte Carlo tolerance (optional).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value jbtest(const Value &x, const Value &alpha = Value(), const Value &mctol = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param alpha      Significance level (default `0.05`).
/// @param mctol      Monte Carlo tolerance (optional).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> jbtest(const Value &x, const Value &alpha = Value(), const Value &mctol = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; jbtest(x, alpha, mctol, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Anderson-Darling goodness-of-fit test (`[h, p, adstat, cv] = adtest(x, ...)`).
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void adtest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value adtest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> adtest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; adtest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Augmented Dickey-Fuller unit-root test (`[h, pValue, stat, cValue] = adftest(y, ...)`).
/// @param y          Univariate time series.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void adftest(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Univariate time series.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value adftest(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param y          Univariate time series.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> adftest(const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; adftest(y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Durbin-Watson autocorrelation test (`[p, dw] = dwtest(r, X, ...)`).
/// @param r          Regression residuals.
/// @param x          Design matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void dwtest(const Value &r, const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param r          Regression residuals.
/// @param x          Design matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value dwtest(const Value &r, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param r          Regression residuals.
/// @param x          Design matrix.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> dwtest(const Value &r, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; dwtest(r, x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Sign test (`[p, h, stats] = signtest(x, ...)`).
/// @param x          First sample or data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void signtest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First sample or data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value signtest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          First sample or data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> signtest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; signtest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Wilcoxon signed-rank test (`[p, h, stats] = signrank(x, ...)`).
/// @param x          First sample or data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void signrank(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First sample or data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value signrank(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          First sample or data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> signrank(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; signrank(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Wilcoxon rank-sum test (`[p, h, stats] = ranksum(x, y, ...)`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ranksum(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ranksum(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ranksum(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ranksum(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Ansari-Bradley two-sample test for equal dispersions (`[h, p, stats] = ansaribradley(x, y, ...)`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void ansaribradley(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ansaribradley(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          First sample.
/// @param y          Second sample.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ansaribradley(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ansaribradley(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Runs test for randomness (`[h, p, stats] = runstest(x, ...)`).
/// @param x          Input data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void runstest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value runstest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Input data vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> runstest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; runstest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multiple-sample test for equal variances (`[p, stats] = vartestn(x, ...)`).
/// @param x          Data matrix or vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void vartestn(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data matrix or vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value vartestn(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Data matrix or vector.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> vartestn(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; vartestn(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Chi-square goodness-of-fit test (`[h, p, stats] = chi2gof(x, ...)`).
/// @param x          Sample data or bin centers.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void chi2gof(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Sample data or bin centers.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value chi2gof(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Sample data or bin centers.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> chi2gof(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; chi2gof(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Fisher's exact test (`[h, p, stats] = fishertest(x, ...)`).
/// @param x          2x2 contingency table.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void fishertest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          2x2 contingency table.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fishertest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          2x2 contingency table.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> fishertest(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; fishertest(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief One-way analysis of variance (`[p, tbl, stats] = anova1(...)`).
/// @param y          Data vector or matrix.
/// @param group      Grouping variable (required when @p y is a vector).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param extra      Unused compatibility slot.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void anova1(const Value &y, const Value &group, const Value &displayopt, const Value &extra, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Data vector or matrix.
/// @param group      Grouping variable (required when @p y is a vector).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param extra      Unused compatibility slot.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value anova1(const Value &y, const Value &group = Value(), const Value &displayopt = Value(), const Value &extra = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param y          Data vector or matrix.
/// @param group      Grouping variable (required when @p y is a vector).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param extra      Unused compatibility slot.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> anova1(const Value &y, const Value &group = Value(), const Value &displayopt = Value(), const Value &extra = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; anova1(y, group, displayopt, extra, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multiple comparison of means (`[c, m, h, gnames] = multcompare(stats, ...)`).
/// @param stats      ANOVA stats struct.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void multcompare(const Value &stats, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param stats      ANOVA stats struct.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value multcompare(const Value &stats, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param stats      ANOVA stats struct.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> multcompare(const Value &stats, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; multcompare(stats, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Two-way analysis of variance (`[p, tbl, stats] = anova2(y[, reps, displayopt])`).
/// @param y          Balanced two-way data matrix.
/// @param reps       Number of replicates per cell (default `1`).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void anova2(const Value &y, const Value &reps, const Value &displayopt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Balanced two-way data matrix.
/// @param reps       Number of replicates per cell (default `1`).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value anova2(const Value &y, const Value &reps = Value(), const Value &displayopt = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param y          Balanced two-way data matrix.
/// @param reps       Number of replicates per cell (default `1`).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> anova2(const Value &y, const Value &reps = Value(), const Value &displayopt = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; anova2(y, reps, displayopt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Kruskal-Wallis nonparametric ANOVA (`[p, tbl, stats] = kruskalwallis(...)`).
/// @param y          Data vector or matrix.
/// @param group      Grouping variable.
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void kruskalwallis(const Value &y, const Value &group, const Value &displayopt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Data vector or matrix.
/// @param group      Grouping variable.
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value kruskalwallis(const Value &y, const Value &group = Value(), const Value &displayopt = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param y          Data vector or matrix.
/// @param group      Grouping variable.
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> kruskalwallis(const Value &y, const Value &group = Value(), const Value &displayopt = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; kruskalwallis(y, group, displayopt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Friedman's two-way nonparametric ANOVA (`[p, tbl, stats] = friedman(X[, reps, displayopt])`).
/// @param x          Data matrix with blocks as rows and treatments as columns.
/// @param reps       Replicates per cell (default `1`).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void friedman(const Value &x, const Value &reps, const Value &displayopt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data matrix with blocks as rows and treatments as columns.
/// @param reps       Replicates per cell (default `1`).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value friedman(const Value &x, const Value &reps = Value(), const Value &displayopt = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Data matrix with blocks as rows and treatments as columns.
/// @param reps       Replicates per cell (default `1`).
/// @param displayopt Display option (`'on'` or `'off'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> friedman(const Value &x, const Value &reps = Value(), const Value &displayopt = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; friedman(x, reps, displayopt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Indicator dummy-variable matrix (`D = dummyvar(group)`).
/// @param group      Integer or categorical grouping vector/matrix.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value dummyvar(const Value &group, keel::Allocator *mr = nullptr);

// ── Regression, Resampling, QMC, Sampling & Splines ──

/// @brief Multiple linear regression (`[b, bint, r, rint, stats] = regress(y, X[, alpha])`).
/// @param y          Response column vector.
/// @param x          Predictor matrix.
/// @param alpha      Confidence level (default `0.05`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void regress(const Value &y, const Value &x, const Value &alpha, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param y          Response column vector.
/// @param x          Predictor matrix.
/// @param alpha      Confidence level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value regress(const Value &y, const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..5`).
/// @param y          Response column vector.
/// @param x          Predictor matrix.
/// @param alpha      Confidence level (default `0.05`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> regress(const Value &y, const Value &x, const Value &alpha = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; regress(y, x, alpha, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Nonlinear regression (`[beta, R, J, CovB, MSE] = nlinfit(X, y, modelfun, beta0, ...)`).
/// @param x          Predictor array.
/// @param y          Response vector.
/// @param modelfun   Model function handle `fun(beta, X)`.
/// @param beta0      Initial parameter guess.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void nlinfit(const Value &x, const Value &y, const Value &modelfun, const Value &beta0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Predictor array.
/// @param y          Response vector.
/// @param modelfun   Model function handle `fun(beta, X)`.
/// @param beta0      Initial parameter guess.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nlinfit(const Value &x, const Value &y, const Value &modelfun, const Value &beta0, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..5`).
/// @param x          Predictor array.
/// @param y          Response vector.
/// @param modelfun   Model function handle `fun(beta, X)`.
/// @param beta0      Initial parameter guess.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> nlinfit(const Value &x, const Value &y, const Value &modelfun, const Value &beta0, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; nlinfit(x, y, modelfun, beta0, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Confidence intervals for nonlinear parameters (`ci = nlparci(beta, resid, ...)`).
/// @param beta       Estimated parameters.
/// @param resid      Residuals.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nlparci(const Value &beta, const Value &resid, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Confidence intervals for nonlinear predictions (`[ypred, delta] = nlpredci(modelfun, X, beta, resid, 'Jacobian'|'Covar', J_or_Sigma, ...)`).
/// @param modelfun   Model function handle.
/// @param x          Prediction points.
/// @param beta       Fitted parameters.
/// @param resid      Fit residuals.
/// @param opts       Positional `(J[, alpha])` or Name-Value options (`'Jacobian'`, `'Covar'`, `'Alpha'`, `'PredOpt'`, `'SimOpt'`).
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param modelfun   Model function handle.
/// @param x          Prediction points.
/// @param beta       Fitted parameters.
/// @param resid      Fit residuals.
/// @param opts       Positional `(J[, alpha])` or Name-Value options (`'Jacobian'`, `'Covar'`, `'Alpha'`, `'PredOpt'`, `'SimOpt'`).
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param modelfun   Model function handle.
/// @param x          Prediction points.
/// @param beta       Fitted parameters.
/// @param resid      Fit residuals.
/// @param opts       Positional `(J[, alpha])` or Name-Value options (`'Jacobian'`, `'Covar'`, `'Alpha'`, `'PredOpt'`, `'SimOpt'`).
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; nlpredci(modelfun, x, beta, resid, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Robust linear regression (`[b, stats] = robustfit(X, y, ...)`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param wfun       Weight function name (default `'bisquare'`).
/// @param tune       Tuning constant.
/// @param constflag  Include intercept (`'on'` default or `'off'`).
/// @param opt6       Compatibility slot.
/// @param opt7       Compatibility slot.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void robustfit(const Value &x, const Value &y, const Value &wfun, const Value &tune, const Value &constflag, const Value &opt6, const Value &opt7, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param wfun       Weight function name (default `'bisquare'`).
/// @param tune       Tuning constant.
/// @param constflag  Include intercept (`'on'` default or `'off'`).
/// @param opt6       Compatibility slot.
/// @param opt7       Compatibility slot.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value robustfit(const Value &x, const Value &y, const Value &wfun = Value(), const Value &tune = Value(), const Value &constflag = Value(), const Value &opt6 = Value(), const Value &opt7 = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param wfun       Weight function name (default `'bisquare'`).
/// @param tune       Tuning constant.
/// @param constflag  Include intercept (`'on'` default or `'off'`).
/// @param opt6       Compatibility slot.
/// @param opt7       Compatibility slot.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> robustfit(const Value &x, const Value &y, const Value &wfun = Value(), const Value &tune = Value(), const Value &constflag = Value(), const Value &opt6 = Value(), const Value &opt7 = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; robustfit(x, y, wfun, tune, constflag, opt6, opt7, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Robust covariance and location estimate (`[sig, mu, mah, outliers] = robustcov(X, ...)`).
/// @param x          Data matrix (`n x p`).
/// @param opts       Optional Name-Value options (`'Method'`, `'StartMethod'`, `'NumOGKIterations'`, `'OutlierFraction'`).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void robustcov(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data matrix (`n x p`).
/// @param opts       Optional Name-Value options (`'Method'`, `'StartMethod'`, `'NumOGKIterations'`, `'OutlierFraction'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value robustcov(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param x          Data matrix (`n x p`).
/// @param opts       Optional Name-Value options (`'Method'`, `'StartMethod'`, `'NumOGKIterations'`, `'OutlierFraction'`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> robustcov(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; robustcov(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Generalized linear model regression (`[b, dev, stats] = glmfit(X, y, distr, ...)`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param distr      Distribution family (`'normal'`, `'binomial'`, `'poisson'`, `'gamma'`, `'inverse gaussian'`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void glmfit(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param distr      Distribution family (`'normal'`, `'binomial'`, `'poisson'`, `'gamma'`, `'inverse gaussian'`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value glmfit(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param distr      Distribution family (`'normal'`, `'binomial'`, `'poisson'`, `'gamma'`, `'inverse gaussian'`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> glmfit(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; glmfit(x, y, distr, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Predictions for generalized linear model (`[yhat, dylo, dyhi] = glmval(b, X, link, ...)`).
/// @param b          Coefficient vector.
/// @param x          Predictor matrix.
/// @param link       Link function name or cell of functions.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void glmval(const Value &b, const Value &x, const Value &link, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param b          Coefficient vector.
/// @param x          Predictor matrix.
/// @param link       Link function name or cell of functions.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value glmval(const Value &b, const Value &x, const Value &link, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..3`).
/// @param b          Coefficient vector.
/// @param x          Predictor matrix.
/// @param link       Link function name or cell of functions.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> glmval(const Value &b, const Value &x, const Value &link, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; glmval(b, x, link, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief LASSO and elastic-net linear regression (`[B, FitInfo] = lasso(X, y, ...)`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param opts       Optional Name-Value options (`'Lambda'`, `'Alpha'`, `'Standardize'`, `'Weights'`, `'RelTol'`, etc.).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lasso(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param opts       Optional Name-Value options (`'Lambda'`, `'Alpha'`, `'Standardize'`, `'Weights'`, `'RelTol'`, etc.).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lasso(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param opts       Optional Name-Value options (`'Lambda'`, `'Alpha'`, `'Standardize'`, `'Weights'`, `'RelTol'`, etc.).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> lasso(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lasso(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief LASSO and elastic-net GLM regression (`[B, FitInfo] = lassoglm(X, y, distr, ...)`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param distr      Distribution family.
/// @param opts       Optional Name-Value options (`'Lambda'`, `'Alpha'`, `'Standardize'`, `'Weights'`, `'RelTol'`, etc.).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lassoglm(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param distr      Distribution family.
/// @param opts       Optional Name-Value options (`'Lambda'`, `'Alpha'`, `'Standardize'`, `'Weights'`, `'RelTol'`, etc.).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lassoglm(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Predictor matrix.
/// @param y          Response vector.
/// @param distr      Distribution family.
/// @param opts       Optional Name-Value options (`'Lambda'`, `'Alpha'`, `'Standardize'`, `'Weights'`, `'RelTol'`, etc.).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> lassoglm(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lassoglm(x, y, distr, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Weighted/generalized least squares (`[x, stdx, mse, S] = lscov(A, b[, V, alg])`).
/// @param a          Design matrix.
/// @param b          Right-hand side vector/matrix.
/// @param v          Covariance or weight vector.
/// @param alg        Algorithm option (accepted).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void lscov(const Value &a, const Value &b, const Value &v, const Value &alg, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a          Design matrix.
/// @param b          Right-hand side vector/matrix.
/// @param v          Covariance or weight vector.
/// @param alg        Algorithm option (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lscov(const Value &a, const Value &b, const Value &v = Value(), const Value &alg = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..4`).
/// @param a          Design matrix.
/// @param b          Right-hand side vector/matrix.
/// @param v          Covariance or weight vector.
/// @param alg        Algorithm option (accepted).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 4u)
[[nodiscard]] inline ValueOut<N> lscov(const Value &a, const Value &b, const Value &v = Value(), const Value &alg = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; lscov(a, b, v, alg, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Ridge regression (`b = ridge(y, X, k[, scaled])`).
/// @param y          Response vector.
/// @param x          Predictor matrix.
/// @param k          Ridge parameter vector.
/// @param scaled     Scaling flag (`1` scaled coefficients, `0` unscaled).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ridge(const Value &y, const Value &x, const Value &k, const Value &scaled = Value(), keel::Allocator *mr = nullptr);

/// @brief Fit linear regression model (`mdl = fitlm(X, ...)`).
/// @param x          Predictor matrix or table.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fitlm(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Predict responses from linear model (`ypred = predict(mdl, Xnew, ...)`).
/// @param mdl        Linear model struct.
/// @param xnew       New predictor values.
/// @param opt3       Optional Name-Value argument.
/// @param opt4       Optional Name-Value argument.
/// @param opt5       Optional Name-Value argument.
/// @param opt6       Optional Name-Value argument.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value predict(const Value &mdl, const Value &xnew, const Value &opt3 = Value(), const Value &opt4 = Value(), const Value &opt5 = Value(), const Value &opt6 = Value(), keel::Allocator *mr = nullptr);

/// @brief Random sample with or without replacement (`y = randsample(n, k, ...)`).
/// @param n          Population size or population vector.
/// @param k          Sample size.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value randsample(const Value &n, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Randomly sample observations (`[y, idx] = datasample(data, k, ...)`).
/// @param data       Data array.
/// @param k          Number of samples.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void datasample(const Value &data, const Value &k, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param data       Data array.
/// @param k          Number of samples.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value datasample(const Value &data, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param data       Data array.
/// @param k          Number of samples.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> datasample(const Value &data, const Value &k, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; datasample(data, k, opts, rng, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bootstrap statistics (`[bootstat, bootsam] = bootstrp(nboot, bootfun, d1, ...)`).
/// @param nboot      Number of bootstrap replicates.
/// @param bootfun    Statistic function handle.
/// @param d1         First data input.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void bootstrp(const Value &nboot, const Value &bootfun, const Value &d1, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nboot      Number of bootstrap replicates.
/// @param bootfun    Statistic function handle.
/// @param d1         First data input.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value bootstrp(const Value &nboot, const Value &bootfun, const Value &d1, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param nboot      Number of bootstrap replicates.
/// @param bootfun    Statistic function handle.
/// @param d1         First data input.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> bootstrp(const Value &nboot, const Value &bootfun, const Value &d1, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; bootstrp(nboot, bootfun, d1, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bootstrap confidence interval (`ci = bootci(nboot, bootfun, ...)`).
/// @param nboot      Number of bootstrap replicates.
/// @param bootfun    Statistic function handle or cell `{bootfun, d...}`.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value bootci(const Value &nboot, const Value &bootfun, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Cross-validation error estimate (`val = crossval(fun, X, ...)`).
/// @param fun        Loss criterion string (`'mse'`/`'mcr'`) or prediction function handle.
/// @param x          Predictor data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value crossval(const Value &fun, const Value &x, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Jackknife leave-one-out replicates (`jackstat = jackknife(jackfun, X, ...)`).
/// @param jackfun    Statistic function handle.
/// @param x          Sample data.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param ctx        Host plugin context for function-handle and plot callbacks (`nullptr` in standalone C++).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value jackknife(const Value &jackfun, const Value &x, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief All combinations of @p k elements (`C = combnk(v, k)`).
/// @param v          Set of elements or scalar count.
/// @param k          Combination size.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value combnk(const Value &v, const Value &k, keel::Allocator *mr = nullptr);

/// @brief Cross-validation partition object (`c = cvpartition(n, method[, ...])`).
/// @param n_or_group Observation count or grouping vector.
/// @param method     Partition scheme (`'KFold'`, `'HoldOut'`, `'LeaveOut'`, `'Resubstitution'`).
/// @param k_or_p     Number of folds or holdout fraction.
/// @param opt4       Optional Name-Value arg.
/// @param opt5       Optional Name-Value arg.
/// @param opt6       Optional Name-Value arg.
/// @param opt7       Optional Name-Value arg.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value cvpartition(const Value &n_or_group, const Value &method, const Value &k_or_p = Value(), const Value &opt4 = Value(), const Value &opt5 = Value(), const Value &opt6 = Value(), const Value &opt7 = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Logical training indices for a partition fold (`idx = training(c[, i])`).
/// @param c          Cross-validation partition object.
/// @param k          Fold index (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value training(const Value &c, const Value &k = Value(), keel::Allocator *mr = nullptr);

/// @brief Logical test indices for a partition fold (`idx = test(c[, i])`).
/// @param c          Cross-validation partition object.
/// @param k          Fold index (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value test(const Value &c, const Value &k = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate a fresh random partition (`cnew = repartition(c)`).
/// @param c          Cross-validation partition object.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value repartition(const Value &c, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Halton quasi-random point set (`p = haltonset([d, ...])`).
/// @param d          Dimension count (default `1`).
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value haltonset(const Value &d = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Generate points from quasi-random set (`X = net(p, n)`).
/// @param p          Quasi-random point set struct.
/// @param n          Number of points to generate.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value net(const Value &p, const Value &n, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Scramble quasi-random point set (`pnew = scramble(p, type)`).
/// @param p          Quasi-random point set struct.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value scramble(const Value &p, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Latin hypercube sample on `[0, 1]^p` (`X = lhsdesign(n, p, ...)`).
/// @param n          Number of samples.
/// @param p          Number of variables.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lhsdesign(const Value &n, const Value &p, keel::ArrayRef<Value> opts = {}, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Multivariate normal Latin hypercube sample (`X = lhsnorm(mu, Sigma, n[, smooth])`).
/// @param mu         Mean vector.
/// @param sigma      Covariance matrix.
/// @param n          Number of samples.
/// @param smooth     Optional `'on'`/`'off'` smoothing flag.
/// @param rng        Random stream context (`nullptr` to use an ephemeral stream).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value lhsnorm(const Value &mu, const Value &sigma, const Value &n, const Value &smooth = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Knot averages for spline interpolation sites (`tstar = aveknt(knots, k)`).
/// @param knots      Knot vector.
/// @param k          Spline order.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value aveknt(const Value &knots, const Value &k, keel::Allocator *mr = nullptr);

/// @brief Augment knot sequence to boundary multiplicity @p k (`[aug, addl] = augknt(knots, k[, mults])`).
/// @param knots      Basic breakpoint or knot sequence.
/// @param k          Spline order.
/// @param mults      Optional interior multiplicities.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void augknt(const Value &knots, const Value &k, const Value &mults, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param knots      Basic breakpoint or knot sequence.
/// @param k          Spline order.
/// @param mults      Optional interior multiplicities.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value augknt(const Value &knots, const Value &k, const Value &mults = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param knots      Basic breakpoint or knot sequence.
/// @param k          Spline order.
/// @param mults      Optional interior multiplicities.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> augknt(const Value &knots, const Value &k, const Value &mults = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; augknt(knots, k, mults, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert breaks and multiplicities to knot sequence (`t = brk2knt(breaks, mults)`).
/// @param breaks     Strictly increasing break sequence.
/// @param mults      Multiplicity per break.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value brk2knt(const Value &breaks, const Value &mults, keel::Allocator *mr = nullptr);

/// @brief Convert knot sequence to breaks and multiplicities (`[breaks, mults] = knt2brk(knots)`).
/// @param knots      Non-decreasing knot sequence.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void knt2brk(const Value &knots, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param knots      Non-decreasing knot sequence.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value knt2brk(const Value &knots, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param knots      Non-decreasing knot sequence.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> knt2brk(const Value &knots, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; knt2brk(knots, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Construct piecewise polynomial structure (`pp = ppmak(breaks, coefs[, d])`).
/// @param breaks     Strictly increasing breakpoints.
/// @param coefs      Polynomial coefficient array.
/// @param d          Target dimension (optional).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value ppmak(const Value &breaks, const Value &coefs, const Value &d = Value(), keel::Allocator *mr = nullptr);

/// @brief Evaluate piecewise polynomial (`v = fnval(f, x, ...)`).
/// @param f          Piecewise polynomial or B-form structure.
/// @param x          Evaluation sites.
/// @param opts       Optional positional tail parameters and Name-Value options.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fnval(const Value &f, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Differentiate piecewise polynomial (`fprime = fnder(f[, dorder])`).
/// @param f          Piecewise polynomial structure.
/// @param dorder     Derivative order (default `1`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fnder(const Value &f, const Value &dorder = Value(), keel::Allocator *mr = nullptr);

/// @brief Antiderivative of piecewise polynomial (`fint = fnint(f[, val])`).
/// @param f          Piecewise polynomial structure.
/// @param val        Initial value at left break (default `0`).
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fnint(const Value &f, const Value &val = Value(), keel::Allocator *mr = nullptr);

/// @brief Cubic spline interpolation with not-a-knot end conditions (`pp = csapi(x, y[, xx])`).
/// @param x          Data sites.
/// @param y          Data values.
/// @param xx         Optional evaluation sites.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value csapi(const Value &x, const Value &y, const Value &xx = Value(), keel::Allocator *mr = nullptr);

/// @brief Cubic smoothing spline fit or evaluation (`[out, pOut] = csaps(x, y[, p, xx, w])`).
/// @param x          Data sites.
/// @param y          Data values.
/// @param p          Optional smoothing parameter in `[0, 1]` (empty for automatic selection).
/// @param xx         Optional evaluation sites.
/// @param w          Optional positive observation weights.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void csaps(const Value &x, const Value &y, const Value &p, const Value &xx, const Value &w, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Data sites.
/// @param y          Data values.
/// @param p          Optional smoothing parameter in `[0, 1]` (empty for automatic selection).
/// @param xx         Optional evaluation sites.
/// @param w          Optional positive observation weights.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value csaps(const Value &x, const Value &y, const Value &p = Value(), const Value &xx = Value(), const Value &w = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..2`).
/// @param x          Data sites.
/// @param y          Data values.
/// @param p          Optional smoothing parameter in `[0, 1]` (empty for automatic selection).
/// @param xx         Optional evaluation sites.
/// @param w          Optional positive observation weights.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> csaps(const Value &x, const Value &y, const Value &p = Value(), const Value &xx = Value(), const Value &w = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; csaps(x, y, p, xx, w, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Extract parts of piecewise polynomial (`[...] = fnbrk(f[, part, ...])`).
/// @param f          Piecewise polynomial structure.
/// @param part       Part selector (`'breaks'`, `'coefs'`, `'pieces'`, `'order'`, `'dim'`, `'interval'`) or piece/subinterval.
/// @param opts       Optional additional part selectors.
/// @param outs       Output array slice determining the number of computed outputs.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
NUMKIT_STATS_API void fnbrk(const Value &f, const Value &part, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param f          Piecewise polynomial structure.
/// @param part       Part selector (`'breaks'`, `'coefs'`, `'pieces'`, `'order'`, `'dim'`, `'interval'`) or piece/subinterval.
/// @param opts       Optional additional part selectors.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Primary output @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fnbrk(const Value &f, const Value &part = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N Number of requested outputs (`1..6`).
/// @param f          Piecewise polynomial structure.
/// @param part       Part selector (`'breaks'`, `'coefs'`, `'pieces'`, `'order'`, `'dim'`, `'interval'`) or piece/subinterval.
/// @param opts       Optional additional part selectors.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 6u)
[[nodiscard]] inline ValueOut<N> fnbrk(const Value &f, const Value &part = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; fnbrk(f, part, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Linear combination of piecewise polynomials (`fn = fncmb(f1, ...)`).
/// @param f1         First piecewise polynomial.
/// @param c1         Scale or second polynomial.
/// @param f2         Second polynomial.
/// @param c2         Optional second scalar.
/// @param mr         Memory resource for output allocations (`nullptr` for process default).
/// @return Result @ref Value.
[[nodiscard]] NUMKIT_STATS_API Value fncmb(const Value &f1, const Value &c1 = Value(), const Value &f2 = Value(), const Value &c2 = Value(), keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::stats
