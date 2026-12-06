// toolboxes/stats/src/descriptive/descriptive.cpp
//
// Descriptive statistics: var, std, median, quantile, prctile, mode,
// cov, corrcoef. All take an explicit `dim` argument (1-based, or 0
// for "first non-singleton"). Implementations route through
// applyAlongDim from toolboxes/builtin/src/reduction_helpers.hpp.
//
// Moved from toolboxes/builtin/src/data_analysis/descriptive_statistics/stats.cpp
// in Phase 7b â€” these are Statistics Toolbox content per MATLAB
// taxonomy, not core MATLAB. Registration as stats.descriptive.* +
// compat.* lives in toolboxes/stats/src/library.cpp.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/tuple.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <numkit/stats/descriptive/descriptive.hpp>

#include <numkit/stats/distributions/students_t.hpp> // tcdf for corrcoef p-values
#include <numkit/stats/distributions/normal.hpp>     // norminv for corrcoef conf bounds
#include <numkit/stats/nan_aware/nan_aware.hpp>  // var_reg / std_reg / median_reg dispatch into stats:: when 'omitnan' is given

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/builtin/detail/datafun/var_reduction.hpp>


#include <numkit/ops/quantile_select.hpp>

#include "descriptive_detail.hpp"

namespace numkit::stats {

// `using namespace` aliases for helpers physically rooted in toolboxes/builtin
// (Phase 7b moved this file out, but the helpers stay there). Reg/impl
// bodies can call applyAlongDim, resolveDim, compactNonNan,
// firstNonSingletonDim, outShapeForDim, outShapeForDimND, sliceLenForDim,
// varianceTwoPass, â€¦ by short name as before the move.
using namespace ::numkit::ops;
using ::numkit::builtin::varianceTwoPass;

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// var / std
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
//
// Phase P5 + P2-followup: var / std / nanvar / nanstd all route through
// the SIMD two-pass kernels in backends/MStdVarReduction_{simd,portable}.cpp
// and MStdNanReductions_{simd,portable}.cpp. Welford's recurrence
// (numerically pristine but fully serial) is no longer used here.

namespace {

void var_argcheck(keel::i32 normFlag)
{
    validateNormFlag(normFlag, "var");
}

void stdev_argcheck(keel::i32 normFlag)
{
    validateNormFlag(normFlag, "std");
}

[[maybe_unused]] void cov_argcheck(const Value &x, keel::i32 normFlag)
{
    validateNormFlagCov(normFlag, "cov");
    validateCovInputs(x, "cov");
}

[[maybe_unused]] void corrcoef_argcheck(const Value &x)
{
    if (x.dims().ndim() > 2)
        throw Error("corrcoef: input must be 1D or 2D",
                     0, 0, "corrcoef", "", "numkit:corrcoef:ndim");
    if (!x.isComplex() && x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE)
        throw Error("corrcoef: input must be floating-point (double or single)",
                     0, 0, "corrcoef", "", "numkit:corrcoef:notFloat");
}

} // namespace

Value var(const Value &x, keel::i32 normFlag, keel::i32 dim, keel::Allocator *mr)
{
    var_argcheck(normFlag);
    if (x.type() == ValueType::COMPLEX)
        return varianceComplex(x, normFlag, dim, mr, /*sqrtIt=*/false);
    if (x.isEmpty())
        return emptyStatReductionNaN(x, dim, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(varianceTwoPass(x.doubleData(), x.numel(), normFlag), mr);

    const keel::i32 d = resolveDim(x, dim, "var");
    Value r = applyAlongDim(x, d,
        [normFlag](keel::usize, keel::f64 *slice, keel::usize n) {
            return varianceTwoPass(slice, n, normFlag);
        }, mr);
    if (x.type() == ValueType::SINGLE)
        r = narrowToSingle(keel::move(r), mr);
    return r;
}

Value stdev(const Value &x, keel::i32 normFlag, keel::i32 dim, keel::Allocator *mr)
{
    stdev_argcheck(normFlag);
    if (x.type() == ValueType::COMPLEX)
        return varianceComplex(x, normFlag, dim, mr, /*sqrtIt=*/true);
    if (x.isEmpty())
        return emptyStatReductionNaN(x, dim, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(keel::sqrt(varianceTwoPass(x.doubleData(), x.numel(), normFlag)), mr);

    const keel::i32 d = resolveDim(x, dim, "std");
    Value r = applyAlongDim(x, d,
        [normFlag](keel::usize, keel::f64 *slice, keel::usize n) {
            return keel::sqrt(varianceTwoPass(slice, n, normFlag));
        }, mr);
    if (x.type() == ValueType::SINGLE)
        r = narrowToSingle(keel::move(r), mr);
    return r;
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// median
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
//
// nth_element gives O(n) average instead of O(n log n) full sort.
// The slice is mutated in place â€” that's fine because the scratch
// buffer is owned by forEachSlice and reused per output index.


Value median(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX)
        return medianComplex(x, dim, mr);   // sort by abs, ties by angle (MATLAB)
    if (x.isEmpty())
        return emptyStatReductionNaN(x, dim, mr);
    const keel::i32 d = resolveDim(x, dim, "median");
    if (x.type() == ValueType::DOUBLE && d >= 1 && d <= x.dims().ndim() &&
        x.numel() == x.dims().dim(d - 1)) {
        return Value::scalar(::numkit::ops::sliceMedianReadOnly(x.doubleData(), x.numel()), mr);
    }
    Value r = applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            return medianFromSlice(slice, n);
        }, mr);
    if (x.type() == ValueType::SINGLE)
        r = narrowToSingle(keel::move(r), mr);
    else if (isIntegerType(x.type()))
        // MATLAB preserves the integer class: round half-away + saturate.
        r = narrowToInteger(r, x.type(), mr);
    return r;
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// quantile / prctile
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
//
// Three interpolation methods are supported, matching MATLAB R2025b
// (`help quantile` â†’ method âˆˆ {midpoint, inclusive, exclusive,
// approximate}):
//
//   * Midpoint  (default; R2007a algorithm, Type-5 in Hyndman/Fan)
//                positions: (k-0.5)/N for k = 1..N
//                inverse:   q = p*N + 0.5, clamp [1, N], linear interp
//
//   * Inclusive (Type-7; nk's old default)
//                positions: (k-1)/(N-1)
//                inverse:   q = p*(N-1) + 1, clamp [1, N], linear interp
//
//   * Exclusive (Type-6; Weibull)
//                positions: k/(N+1)
//                inverse:   q = p*(N+1), clamp [1, N], linear interp
//
//   * Approximate â€” t-digest, currently falls back to Midpoint
//     (no functional gap, just signature compatibility).

Value quantile(const Value &x, const Value &p, keel::i32 dim, keel::Allocator *mr)
{
    return quantileImpl(x, p, dim, 1.0, QMethod::Midpoint, "quantile", mr);
}

Value prctile(const Value &x, const Value &p, keel::i32 dim, keel::Allocator *mr)
{
    return quantileImpl(x, p, dim, 0.01, QMethod::Midpoint, "prctile", mr);
}

// Internal entry point used by registration adapters which parsed
// 'all' / vecdim / Method themselves. `flatten = true` collapses x to
// a flat row vector before reduction; `method` selects the algorithm.
Value quantileWithOpts(const Value &x, const Value &p, keel::i32 dim, bool flatten, QMethod method, keel::f64 pScale, const char *fn, keel::Allocator *mr)
{
    if (flatten) {
        // Reshape into a 1Ã—N row, then reduce along dim 2 (the only
        // non-singleton dim â€” gives the canonical "all" semantics).
        Value flat = Value::matrix(1, x.numel(), ValueType::DOUBLE, mr);
        if (x.numel() > 0) {
            const keel::f64 *src = x.doubleData();
            keel::copy(src, src + x.numel(), flat.doubleDataMut());
        }
        return quantileImpl(flat, p, 2, pScale, method, fn, mr);
    }
    return quantileImpl(x, p, dim, pScale, method, fn, mr);
}

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// mode
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
//
// MATLAB rule: mode preserves the input element type. The value array
// has the same type as input (DOUBLE/SINGLE/INT*/UINT*/LOGICAL/CHAR);
// the frequency array is always DOUBLE. NaN values are ignored when
// counting (floating types only â€” integers have no NaN). Ties resolve
// to the smallest value: we sort ascending, then use strict-greater
// comparison so the first run achieving the max count wins.


keel::Tuple<Value, Value>
mode(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    // MATLAB: mode of an empty array -> NaN-shaped value, 0-shaped count.
    // [M,F]=mode([]) gives M=NaN, F=0; mode(zeros(0,3))=[NaN NaN NaN] with
    // F=[0 0 0]; mode(zeros(3,0))=1x0 empties.
    if (x.isEmpty())
        return { emptyStatReductionFill(x, dim, keel::kNaN, mr),
                 emptyStatReductionFill(x, dim, 0.0, mr) };
    const keel::i32 d = resolveDim(x, dim, "mode");
    return dispatchMode(x, d, mr, "mode");
}

// skewness / kurtosis moved to toolboxes/stats/src/moments/moments.cpp.

// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
// cov / corrcoef
// â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

Value cov(const Value &x, keel::i32 normFlag, keel::Allocator *mr)
{
    validateNormFlagCov(normFlag, "cov");
    validateCovInputs(x, "cov");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> data(scratch.allocator());
    keel::usize n, p;
    readMatrix(x, data, n, p);
    if (n == 0) {
        // MATLAB: cov of empty â†’ NaN (or empty pÃ—p depending on shape).
        if (p == 1) return Value::scalar(keel::kNaN, mr);
        return Value::matrix(p, p, ValueType::DOUBLE, mr);
    }
    centerColumns(data.data(), n, p);

    const keel::f64 divisor = (normFlag == 0)
        ? keel::max(1.0, keel::as<keel::f64>(n) - 1.0)
        : keel::as<keel::f64>(n);

    if (p == 1) {
        // Vector input â†’ return scalar variance.
        keel::f64 s = 0.0;
        for (keel::usize i = 0; i < n; ++i) s += data[i] * data[i];
        return Value::scalar(s / divisor, mr);
    }
    return covMatrixFromCentered(data.data(), n, p, divisor, mr);
}

Value cov(const Value &x, const Value &y, keel::i32 normFlag, keel::Allocator *mr)
{
    validateNormFlagCov(normFlag, "cov");
    validateCovInputs(x, "cov");
    validateCovInputs(y, "cov");
    if (!x.dims().isVector() || !y.dims().isVector())
        throw Error("cov: two-input form requires vector arguments",
                     0, 0, "cov", "", "numkit:cov:notVector");
    if (x.numel() != y.numel())
        throw Error("cov: x and y must have the same length",
                     0, 0, "cov", "", "numkit:cov:lengthMismatch");
    const keel::usize n = x.numel();
    if (n == 0)
        return Value::matrix(2, 2, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto data = keel::Array<keel::f64>(n * 2, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) {
        data[i] = x.elemAsDouble(i);          // column 0 (= x)
        data[n + i] = y.elemAsDouble(i);      // column 1 (= y)
    }
    centerColumns(data.data(), n, 2);
    const keel::f64 divisor = (normFlag == 0)
        ? keel::max(1.0, keel::as<keel::f64>(n) - 1.0)
        : keel::as<keel::f64>(n);
    return covMatrixFromCentered(data.data(), n, 2, divisor, mr);
}


Value corrcoef(const Value &x, keel::Allocator *mr)
{
    // Special case: vector input â†’ 1Ã—1 matrix [1] (variable correlated
    // with itself). Matches MATLAB's `corrcoef(rand(5,1))` behaviour.
    if (x.dims().ndim() > 2)
        throw Error("corrcoef: input must be 1D or 2D",
                     0, 0, "corrcoef", "", "numkit:corrcoef:ndim");
    if (x.isComplex())
        return corrcoefComplexMatrix(x, mr);
    if (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE)
        throw Error("corrcoef: input must be floating-point (double or single)",
                     0, 0, "corrcoef", "", "numkit:corrcoef:notFloat");


    if (x.dims().isVector() || x.isScalar()) {
        auto R = Value::matrix(1, 1, ValueType::DOUBLE, mr);
        const keel::usize n = x.numel();
        bool hasNan = false;
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(x.elemAsDouble(i))) {
                hasNan = true;
                break;
            }
        }
        R.doubleDataMut()[0] = (n == 0 || hasNan) ? keel::kNaN : 1.0;
        return R;
    }
    auto C = cov(x, 0, mr);
    return corrcoefFromCov(C, mr);
}

Value corrcoef(const Value &x, const Value &y, keel::Allocator *mr)
{
    if (x.isComplex() || y.isComplex())
        return corrcoefComplexXY(x, y, mr);
    auto C = cov(x, y, 0, mr);
    return corrcoefFromCov(C, mr);
}

} // namespace numkit::stats

