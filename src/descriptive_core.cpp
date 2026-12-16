// modules/stats/src/descriptive_core.cpp
//
// Core descriptive statistics: var, stdev ("std"), median, quantile, prctile,
// mode, cov, corrcoef, skewness, kurtosis.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/cell_ops.hpp>

namespace numkit::stats {
namespace {

using detail::collectFixedArgs;
using detail::eachIndex;
using detail::isIntClass;

[[nodiscard]] bool isComplexNaNVal(keel::c64 c) noexcept
{
    return keel::is_nan(c.real()) || keel::is_nan(c.imag());
}

struct DimAllSpec {
    keel::i32 dim = 0;
    bool flattenAll = false;
    vecdim::DimSet vecdimSet;
};

DimAllSpec parseDimAllOrVecdim(const Value &x, const Value &a, keel::StringRef fn, keel::StringRef flagTag)
{
    DimAllSpec s;
    if (a.isUnset() || a.isEmpty()) return s;
    if (a.isText()) {
        keel::String str = a.toString();
        str.to_ascii_lower_in_place();
        if (str.as_ref() == "all") { s.flattenAll = true; return s; }
        throw Error(keel::format("{}: unknown flag '{}'", fn, str.as_ref()), 0, 0, fn, "", flagTag);
    }
    if (a.numel() == 1u) { s.dim = argcheck::dimArg(a, fn); return s; }
    vecdim::DimSet set = vecdim::parseDimSet(a, fn);
    if (vecdim::coversAllDims(set, x)) s.flattenAll = true;
    else s.vecdimSet = keel::move(set);
    return s;
}

[[nodiscard]] Dims reducedDimsND(const Value &x, keel::i32 dim, keel::Allocator *alloc)
{
    const auto shape = numkit::outShapeForDimND(x, dim, alloc);
    return Dims(shape.data(), keel::as<keel::i32>(shape.size()));
}

[[nodiscard]] Value emptyReductionFill(const Value &x, keel::i32 dim, keel::f64 fill,
                                       bool asComplex, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dim < 1 && dd.ndim() == 2u && dd.rows() == 0u && dd.cols() == 0u)
        return asComplex ? Value::complexScalar(keel::c64(fill, fill), mr) : Value::scalar(fill, mr);
    const keel::i32 opDim = (dim < 1) ? numkit::defaultWorkingDim(dd) : dim;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value out = numkit::createForDims(reducedDimsND(x, opDim, scratch.allocator()),
                                   asComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (asComplex) keel::fill_n(out.dataMut<keel::c64>(), out.numel(), keel::c64(fill, fill));
    else keel::fill_n(out.dataMut<keel::f64>(), out.numel(), fill);
    return out;
}

keel::usize stripTrailingNanFlag(keel::Array<Value> &argv, bool &omitNan, keel::StringRef fn, keel::StringRef unknownTag = "unknownFlag")
{
    omitNan = false;
    const keel::usize n = argv.size();
    if (n >= 2u && argv[n - 1u].isText()) {
        keel::String s = argv[n - 1u].toString();
        s.to_ascii_lower_in_place();
        if (s.as_ref() == "omitnan" || s.as_ref() == "omitmissing") { omitNan = true; return n - 1u; }
        if (s.as_ref() == "includenan" || s.as_ref() == "includemissing") return n - 1u;
        if (s.as_ref() == "all") return n;
        throw Error(keel::format("{}: unknown flag '{}'", fn, s.as_ref()),
                    0, 0, fn, "", keel::format("numkit:{}:{}", fn, unknownTag));
    }
    return n;
}

// ── var / stdev ───────────────────────────────────────────────────────────────

template <typename T>
T weightedVarSlice(const T *x, const keel::f64 *w, keel::usize n,
                   bool sqrtIt, bool omitNan, T *outMean, keel::Allocator *alloc)
{
    const T kNan = keel::Limits<T>::quiet_nan();
    if (n == 0u) {
        if (outMean) *outMean = kNan;
        return kNan;
    }
    keel::f64 sw = 0.0, sxw = 0.0;
    eachIndex(n, alloc, [&](keel::usize i) {
        if (omitNan && keel::is_nan(x[i])) return;
        if (w[i] < 0.0) throw Error("var/std: weights must be non-negative", 0, 0, "var/std", "", "numkit:varstd:negWeight");
        sw += w[i];
        sxw += w[i] * keel::as<keel::f64>(x[i]);
    });
    if (sw == 0.0) {
        if (outMean) *outMean = kNan;
        return kNan;
    }
    const keel::f64 mean64 = sxw / sw;
    if (outMean) *outMean = keel::as<T>(mean64);
    keel::f64 ss = 0.0;
    eachIndex(n, alloc, [&](keel::usize i) {
        if (omitNan && keel::is_nan(x[i])) return;
        const keel::f64 d = keel::as<keel::f64>(x[i]) - mean64;
        ss += w[i] * d * d;
    });
    const T v = keel::as<T>(ss / sw);
    return sqrtIt ? keel::sqrt(v) : v;
}

template <typename C, typename R>
R weightedComplexVarSlice(const C *x, const keel::f64 *w, keel::usize n,
                          bool sqrtIt, bool omitNan, C *outMean, keel::Allocator *alloc)
{
    const R kNan = keel::Limits<R>::quiet_nan();
    if (n == 0u) {
        if (outMean) *outMean = C(kNan, kNan);
        return kNan;
    }
    keel::f64 sw = 0.0, sr = 0.0, si = 0.0;
    eachIndex(n, alloc, [&](keel::usize i) {
        if (omitNan && (keel::is_nan(x[i].real()) || keel::is_nan(x[i].imag()))) return;
        if (w[i] < 0.0) throw Error("var/std: weights must be non-negative", 0, 0, "var/std", "", "numkit:varstd:negWeight");
        sw += w[i];
        sr += w[i] * keel::as<keel::f64>(x[i].real());
        si += w[i] * keel::as<keel::f64>(x[i].imag());
    });
    if (sw == 0.0) {
        if (outMean) *outMean = C(kNan, kNan);
        return kNan;
    }
    const keel::f64 mr64 = sr / sw;
    const keel::f64 mi64 = si / sw;
    if (outMean) *outMean = C(keel::as<R>(mr64), keel::as<R>(mi64));
    keel::f64 ss = 0.0;
    eachIndex(n, alloc, [&](keel::usize i) {
        if (omitNan && (keel::is_nan(x[i].real()) || keel::is_nan(x[i].imag()))) return;
        const keel::f64 dr = keel::as<keel::f64>(x[i].real()) - mr64;
        const keel::f64 di = keel::as<keel::f64>(x[i].imag()) - mi64;
        ss += w[i] * (dr * dr + di * di);
    });
    const R v = keel::as<R>(ss / sw);
    return sqrtIt ? keel::sqrt(v) : v;
}

void coreVarOrStdPair(const Value &x, keel::i32 normFlag, keel::i32 dim, bool sqrtIt,
                      bool omitNan, Value *outMean, Value &outVar, keel::Allocator *mr)
{
    if (x.isEmpty()) {
        const bool wantSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
        outVar = numkit::coerce::narrowDoubleToSingleIf(emptyReductionFill(x, dim, keel::kNaN, false, mr), wantSingle, mr);
        if (outMean)
            *outMean = numkit::coerce::narrowDoubleToSingleIf(emptyReductionFill(x, dim, keel::kNaN, x.isComplex(), mr), wantSingle, mr);
        return;
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        const keel::i32 d = numkit::resolveDim(x, dim, sqrtIt ? "std" : "var");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const Dims outDims = reducedDimsND(x, d, scratch.allocator());
        outVar = numkit::createForDims(outDims, ValueType::SINGLE, mr);
        keel::f32 *dst = outVar.dataMut<keel::f32>();
        keel::c32 *mDst = nullptr;
        if (outMean) {
            *outMean = numkit::createForDims(outDims, ValueType::COMPLEX_SINGLE, mr);
            mDst = outMean->dataMut<keel::c32>();
        }
        numkit::forEachSliceAlongDim<keel::c32>(x.dims(), d, coerce::viewComplexSingle(x, scratch), [&](keel::usize idx, keel::ArrayRef<keel::c32> s) {
            keel::c32 mv{};
            const keel::f32 v = stem::stats::complex_variance_mean_1d_c32(s, normFlag, omitNan, mDst ? &mv : nullptr);
            dst[idx] = sqrtIt ? keel::sqrt(v) : v;
            if (mDst) mDst[idx] = mv;
        });
        return;
    }
    if (x.isComplex()) {
        const keel::i32 d = numkit::resolveDim(x, dim, sqrtIt ? "std" : "var");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const Dims outDims = reducedDimsND(x, d, scratch.allocator());
        outVar = numkit::createForDims(outDims, ValueType::DOUBLE, mr);
        keel::f64 *dst = outVar.dataMut<keel::f64>();
        keel::c64 *mDst = nullptr;
        if (outMean) {
            *outMean = numkit::createForDims(outDims, ValueType::COMPLEX, mr);
            mDst = outMean->dataMut<keel::c64>();
        }
        numkit::forEachSliceAlongDim<keel::c64>(x.dims(), d, coerce::viewComplex(x, scratch), [&](keel::usize idx, keel::ArrayRef<keel::c64> s) {
            keel::c64 mv{};
            const keel::f64 v = stem::stats::complex_variance_mean_1d(s, normFlag, omitNan, mDst ? &mv : nullptr);
            dst[idx] = sqrtIt ? keel::sqrt(v) : v;
            if (mDst) mDst[idx] = mv;
        });
        return;
    }
    if (x.type() == ValueType::SINGLE) {
        if ((x.dims().isVector() || x.isScalar()) && dim == 0) {
            keel::f32 mv = 0.0f;
            const keel::f32 v = omitNan
                ? keel::vmath::nan_variance_mean_two_pass_f32(x.data<keel::f32>(), x.numel(), normFlag, outMean ? &mv : nullptr)
                : keel::vmath::variance_mean_two_pass_f32(x.data<keel::f32>(), x.numel(), normFlag, outMean ? &mv : nullptr);
            outVar = Value::matrix(1u, 1u, ValueType::SINGLE, mr);
            outVar.dataMut<keel::f32>()[0] = sqrtIt ? keel::sqrt(v) : v;
            if (outMean) {
                *outMean = Value::matrix(1u, 1u, ValueType::SINGLE, mr);
                outMean->dataMut<keel::f32>()[0] = mv;
            }
            return;
        }
        const keel::i32 d = numkit::resolveDim(x, dim, sqrtIt ? "std" : "var");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const Dims outDims = reducedDimsND(x, d, scratch.allocator());
        outVar = numkit::createForDims(outDims, ValueType::SINGLE, mr);
        keel::f32 *dst = outVar.dataMut<keel::f32>();
        keel::f32 *mDst = nullptr;
        if (outMean) {
            *outMean = numkit::createForDims(outDims, ValueType::SINGLE, mr);
            mDst = outMean->dataMut<keel::f32>();
        }
        numkit::forEachSliceAlongDim<keel::f32>(x.dims(), d, coerce::viewSingle(x, scratch), [&](keel::usize idx, keel::ArrayRef<keel::f32> s) {
            keel::f32 mv = 0.0f;
            const keel::f32 v = omitNan
                ? keel::vmath::nan_variance_mean_two_pass_f32(s.data(), s.size(), normFlag, mDst ? &mv : nullptr)
                : keel::vmath::variance_mean_two_pass_f32(s.data(), s.size(), normFlag, mDst ? &mv : nullptr);
            dst[idx] = sqrtIt ? keel::sqrt(v) : v;
            if (mDst) mDst[idx] = mv;
        });
        return;
    }
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE && dim == 0) {
        keel::f64 mv = 0.0;
        const keel::f64 v = omitNan
            ? keel::vmath::nan_variance_mean_two_pass_f64(x.data<keel::f64>(), x.numel(), normFlag, outMean ? &mv : nullptr)
            : keel::vmath::variance_mean_two_pass_f64(x.data<keel::f64>(), x.numel(), normFlag, outMean ? &mv : nullptr);
        outVar = Value::scalar(sqrtIt ? keel::sqrt(v) : v, mr);
        if (outMean) *outMean = Value::scalar(mv, mr);
        return;
    }
    const keel::i32 d = numkit::resolveDim(x, dim, sqrtIt ? "std" : "var");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const Dims outDims = reducedDimsND(x, d, scratch.allocator());
    outVar = numkit::createForDims(outDims, ValueType::DOUBLE, mr);
    keel::f64 *dst = outVar.dataMut<keel::f64>();
    keel::f64 *mDst = nullptr;
    if (outMean) {
        *outMean = numkit::createForDims(outDims, ValueType::DOUBLE, mr);
        mDst = outMean->dataMut<keel::f64>();
    }
    numkit::forEachSliceAlongDim<keel::f64>(x.dims(), d, coerce::viewDouble(x, scratch), [&](keel::usize idx, keel::ArrayRef<keel::f64> s) {
        keel::f64 mv = 0.0;
        const keel::f64 v = omitNan
            ? keel::vmath::nan_variance_mean_two_pass_f64(s.data(), s.size(), normFlag, mDst ? &mv : nullptr)
            : keel::vmath::variance_mean_two_pass_f64(s.data(), s.size(), normFlag, mDst ? &mv : nullptr);
        dst[idx] = sqrtIt ? keel::sqrt(v) : v;
        if (mDst) mDst[idx] = mv;
    });
}

void varStdImpl(const Value &x, const Value &w, const Value &dimArg, const Value &nanflag,
                bool sqrtIt, keel::StringRef fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (isIntClass(x.type()))
        throw Error(keel::format("{}: invalid data type. First input argument must be single or double (got {}).",
                                 fn, keel::StringRef(mtypeName(x.type()))),
                    0, 0, fn, "", keel::format("numkit:{}:integerClass", fn));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> argv = collectFixedArgs(x, w, dimArg, nanflag, scratch.allocator());
    bool omitNan = false;
    const keel::usize n = stripTrailingNanFlag(argv, omitNan, fn);

    keel::i32 normFlag = 0;
    const Value *wVec = nullptr;
    if (n >= 2u && !argv[1].isEmpty()) {
        if (argv[1].isText())
            throw Error(keel::format("{}: invalid option. Option must be 'omitnan', 'includenan', or a weight vector.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:unknownFlag", fn));
        if (argv[1].numel() == 1u && argv[1].isNumeric()) {
            const keel::f64 wf = argcheck::expectedReal(argv[1], 2u, "w", fn);
            if (wf != 0.0 && wf != 1.0)
                throw Error(keel::format("{}: W must be a double or single vector of nonnegative weights.", fn),
                            0, 0, fn, "", keel::format("numkit:{}:invalidWgts", fn));
            normFlag = keel::as<keel::i32>(wf);
        } else {
            wVec = &argv[1];
        }
    }

    DimAllSpec ds;
    if (n >= 3u)
        ds = parseDimAllOrVecdim(x, argv[2], fn, keel::format_small<64>("numkit:{}:dim", fn).c_str());
    if (wVec && !ds.vecdimSet.empty())
        throw Error(keel::format("{}: weight vector along a dimension set is supported for 2-D inputs only (N-D deferred)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:wND", fn));

    Value *outMeanPtr = (outs.size() >= 2u) ? &outs[1] : nullptr;

    if (wVec) {
        if (wVec->isComplex())
            throw Error(keel::format("{}: weights must be real", fn), 0, 0, fn, "", "numkit:varstd:complexWeight");
        const auto wv = coerce::viewDouble(*wVec, scratch);
        const bool isFlatVec = ds.flattenAll || (ds.dim == 0 && (x.dims().isVector() || x.isScalar()));
        if (!isFlatVec && x.dims().ndim() > 2)
            throw Error(keel::format("{}: weight vector along a dimension is supported for 2-D inputs only (N-D deferred)", fn), 0, 0, fn, "", keel::format("numkit:{}:wND", fn));
        const keel::i32 d = isFlatVec ? 0 : ((ds.dim == 0) ? numkit::firstNonSingletonDim(x) : ds.dim);
        if (!isFlatVec && d != 1 && d != 2)
            throw Error(keel::format("{}: dim out of range", fn), 0, 0, fn, "", keel::format("numkit:{}:dim", fn));
        const keel::usize needLen = isFlatVec ? x.numel() : keel::as<keel::usize>(x.dims().dim(d - 1));
        if (wv.size() != needLen)
            throw Error(keel::format("{}: weight vector length must match input dimensions", fn), 0, 0, fn, "", keel::format("numkit:{}:invalidSizeWgts", fn));

        const Value xRun = isFlatVec ? reshapeDims(x, Dims(1u, x.numel()), mr) : x;
        const keel::i32 dRun = isFlatVec ? 2 : d;
        const Dims outDims = isFlatVec ? Dims(1u, 1u) : reducedDimsND(xRun, dRun, scratch.allocator());
        if (xRun.type() == ValueType::COMPLEX_SINGLE) {
            outs[0] = numkit::createForDims(outDims, ValueType::SINGLE, mr);
            keel::f32 *dst = outs[0].dataMut<keel::f32>();
            keel::c32 *mDst = outMeanPtr ? ((*outMeanPtr = numkit::createForDims(outDims, ValueType::COMPLEX_SINGLE, mr)), outMeanPtr->dataMut<keel::c32>()) : nullptr;
            numkit::forEachSliceAlongDim<keel::c32>(xRun.dims(), dRun, coerce::viewComplexSingle(xRun, scratch), [&](keel::usize idx, keel::ArrayRef<keel::c32> s) {
                keel::c32 mv{};
                dst[idx] = weightedComplexVarSlice<keel::c32, keel::f32>(s.data(), wv.data(), s.size(), sqrtIt, omitNan, mDst ? &mv : nullptr, scratch.allocator());
                if (mDst) mDst[idx] = mv;
            });
        } else if (xRun.isComplex()) {
            outs[0] = numkit::createForDims(outDims, ValueType::DOUBLE, mr);
            keel::f64 *dst = outs[0].dataMut<keel::f64>();
            keel::c64 *mDst = outMeanPtr ? ((*outMeanPtr = numkit::createForDims(outDims, ValueType::COMPLEX, mr)), outMeanPtr->dataMut<keel::c64>()) : nullptr;
            numkit::forEachSliceAlongDim<keel::c64>(xRun.dims(), dRun, coerce::viewComplex(xRun, scratch), [&](keel::usize idx, keel::ArrayRef<keel::c64> s) {
                keel::c64 mv{};
                dst[idx] = weightedComplexVarSlice<keel::c64, keel::f64>(s.data(), wv.data(), s.size(), sqrtIt, omitNan, mDst ? &mv : nullptr, scratch.allocator());
                if (mDst) mDst[idx] = mv;
            });
        } else if (xRun.type() == ValueType::SINGLE) {
            outs[0] = numkit::createForDims(outDims, ValueType::SINGLE, mr);
            keel::f32 *dst = outs[0].dataMut<keel::f32>();
            keel::f32 *mDst = outMeanPtr ? ((*outMeanPtr = numkit::createForDims(outDims, ValueType::SINGLE, mr)), outMeanPtr->dataMut<keel::f32>()) : nullptr;
            numkit::forEachSliceAlongDim<keel::f32>(xRun.dims(), dRun, coerce::viewSingle(xRun, scratch), [&](keel::usize idx, keel::ArrayRef<keel::f32> s) {
                keel::f32 mv = 0.0f;
                dst[idx] = weightedVarSlice<keel::f32>(s.data(), wv.data(), s.size(), sqrtIt, omitNan, mDst ? &mv : nullptr, scratch.allocator());
                if (mDst) mDst[idx] = mv;
            });
        } else {
            outs[0] = numkit::createForDims(outDims, ValueType::DOUBLE, mr);
            keel::f64 *dst = outs[0].dataMut<keel::f64>();
            keel::f64 *mDst = outMeanPtr ? ((*outMeanPtr = numkit::createForDims(outDims, ValueType::DOUBLE, mr)), outMeanPtr->dataMut<keel::f64>()) : nullptr;
            numkit::forEachSliceAlongDim<keel::f64>(xRun.dims(), dRun, coerce::viewDouble(xRun, scratch), [&](keel::usize idx, keel::ArrayRef<keel::f64> s) {
                keel::f64 mv = 0.0;
                dst[idx] = weightedVarSlice<keel::f64>(s.data(), wv.data(), s.size(), sqrtIt, omitNan, mDst ? &mv : nullptr, scratch.allocator());
                if (mDst) mDst[idx] = mv;
            });
        }
        return;
    }

    auto applySparseIf = [&](Value &target) {
        if (x.isSparse() && target.isNumeric() && !target.isSparse())
            target = numkit::SparseValueAccess::fromDense(target, mr);
    };

    if (!ds.vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, ds.vecdimSet, mr);
        Value cVar, cMean;
        coreVarOrStdPair(c, normFlag, keel::as<keel::i32>(c.dims().ndim()), sqrtIt, omitNan,
                         outMeanPtr ? &cMean : nullptr, cVar, mr);
        outs[0] = vecdim::expandReduced(keel::move(cVar), x, ds.vecdimSet, mr);
        applySparseIf(outs[0]);
        if (outMeanPtr) {
            *outMeanPtr = vecdim::expandReduced(keel::move(cMean), x, ds.vecdimSet, mr);
            applySparseIf(*outMeanPtr);
        }
        return;
    }
    if (ds.flattenAll) {
        Value flat = x.isEmpty() ? Value::matrix(1u, 0u, x.type(), mr) : reshapeDims(x, Dims(1u, x.numel()), mr);
        coreVarOrStdPair(flat, normFlag, 2, sqrtIt, omitNan, outMeanPtr, outs[0], mr);
        applySparseIf(outs[0]);
        if (outMeanPtr) applySparseIf(*outMeanPtr);
        return;
    }
    coreVarOrStdPair(x, normFlag, ds.dim, sqrtIt, omitNan, outMeanPtr, outs[0], mr);
    applySparseIf(outs[0]);
    if (outMeanPtr) applySparseIf(*outMeanPtr);
}

// ── median / quantile / prctile ───────────────────────────────────────────────

[[nodiscard]] keel::f64 medianRealSlice(keel::f64 *data, keel::usize n) noexcept
{
    if (n == 0u) return keel::kNaN;
    if (n == 1u) return data[0];
    const keel::usize mid = n / 2u;
    keel::nth_element(data, data + mid, data + n);
    return ((n & 1u) == 1u) ? data[mid] : 0.5 * (*keel::max_element(data, data + mid) + data[mid]);
}

[[nodiscard]] Value medianCore(const Value &x, keel::i32 dim, bool omitNan, keel::Allocator *mr)
{
    if (omitNan) {
        if (x.isComplex())
            throw Error("median: 'omitnan' for complex input is not supported",
                        0, 0, "median", "", "numkit:median:complexOmitNan");
        Value r = nanmedian(x, dim > 0 ? Value::scalar(keel::as<keel::f64>(dim), mr) : Value(), mr);
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
    }
    if (x.isComplex()) {
        const bool isCS = (x.type() == ValueType::COMPLEX_SINGLE);
        if (x.isEmpty()) return numkit::coerce::narrowDoubleToSingleIf(emptyReductionFill(x, dim, keel::kNaN, true, mr), isCS, mr);
        const keel::i32 d = numkit::resolveDim(x, dim, "median");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value out = numkit::createForDims(reducedDimsND(x, d, scratch.allocator()), ValueType::COMPLEX, mr);
        keel::c64 *dst = out.dataMut<keel::c64>();
        numkit::forEachSliceAlongDim<keel::c64>(x.dims(), d, coerce::viewComplex(x, scratch), [&](keel::usize idx, keel::ArrayRef<keel::c64> s) {
            dst[idx] = stem::stats::complex_median_1d(s, scratch.allocator());
        });
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), isCS, mr);
    }
    if (x.isEmpty()) return emptyReductionFill(x, dim, keel::kNaN, false, mr);
    const keel::i32 d = numkit::resolveDim(x, dim, "median");
    if (x.type() == ValueType::DOUBLE && d >= 1 && d <= x.dims().ndim() && x.numel() == x.dims().dim(d - 1))
        return Value::scalar(keel::vmath::median_readonly(x.data<keel::f64>(), x.numel()), mr);
    Value r = numkit::applyAlongDim(x, d, [](keel::usize, keel::f64 *s, keel::usize n) {
        return medianRealSlice(s, n);
    }, mr);
    if (x.type() == ValueType::SINGLE) return numkit::coerce::narrowDoubleToSingle(r, mr);
    if (isIntClass(x.type())) return coerce::convertSaturateRound(r, x.type(), mr);
    return r;
}

Value expandQuantileVecdim(Value collapsedOut, const Value &x, keel::ArrayRef<keel::i32> set,
                           keel::usize k, keel::Allocator *mr)
{
    if (k == 1u) return vecdim::expandReduced(keel::move(collapsedOut), x, set, mr);
    const keel::i32 nd = x.dims().ndim();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<char> listed(keel::as<keel::usize>(nd) + 1u, '\0', scratch.allocator());
    keel::for_each(set, [&](keel::i32 d) { if (d <= nd) listed[keel::as<keel::usize>(d)] = 1; });
    vecdim::DimSet order;
    keel::Array<keel::usize> permShape(keel::as<keel::usize>(nd), 1u, scratch.allocator());
    keel::usize pos = 0u;
    eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
        const keel::i32 d = keel::as<keel::i32>(i) + 1;
        if (!listed[keel::as<keel::usize>(d)]) {
            order.push_back(d);
            permShape[pos++] = x.dims().dim(d - 1);
        }
    });
    const keel::usize kPos = pos;
    eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
        const keel::i32 d = keel::as<keel::i32>(i) + 1;
        if (listed[keel::as<keel::usize>(d)]) {
            order.push_back(d);
            permShape[pos] = (pos == kPos) ? k : 1u;
            ++pos;
        }
    });
    vecdim::DimSet invOrder(keel::as<keel::usize>(nd));
    eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
        invOrder[keel::as<keel::usize>(order[i] - 1)] = keel::as<keel::i32>(i) + 1;
    });
    Value r = reshapeDims(collapsedOut, Dims(permShape.data(), nd), mr);
    return permute(r, keel::ArrayRef<keel::i32>(invOrder.data(), invOrder.size()), mr);
}

Value quantileOrPrctile(const Value &x, const Value &p, keel::ArrayRef<Value> opts,
                        keel::f64 pScale, keel::StringRef fn, keel::Allocator *mr)
{
    if (p.numel() == 0u)
        throw Error(keel::format("{}: p must be non-empty", fn), 0, 0, fn, "", keel::format("numkit:{}:emptyP", fn));

    keel::i32 dim = 0, method = 0;
    bool flatten = false;
    vecdim::DimSet vecdimSet;
    keel::usize nvStart = 0u;
    if (!opts.empty() && (!opts[0].isText() || (opts[0].isText() && ([&]() { keel::String s = opts[0].toString(); s.to_ascii_lower_in_place(); return s.as_ref() == "all"; }())) || opts[0].isEmpty())) {
        if (!opts[0].isEmpty()) {
            DimAllSpec ds = parseDimAllOrVecdim(x, opts[0], fn, keel::format_small<64>("numkit:{}:vecdim", fn).as_ref());
            dim = ds.dim; flatten = ds.flattenAll; vecdimSet = keel::move(ds.vecdimSet);
        }
        nvStart = 1u;
    }

    static constexpr keel::StringRef kNames[] = {"method"}, kMethods[] = {"exact", "midpoint", "inclusive", "exclusive", "approximate"};
    argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNames), fn,
                            keel::format_small<64>("numkit:{}:nv", fn).as_ref(),
                            [&](keel::usize, const Value &val) {
        if (!val.isText()) throw Error(keel::format("{}: Method must be a string", fn), 0, 0, fn, "", keel::format("numkit:{}:method", fn));
        const keel::i32 hit = argcheck::matchStringChoice(val, keel::ArrayRef<const keel::StringRef>(kMethods));
        if (hit < 0) throw Error(keel::format("{}: Method must be 'exact' or 'approximate'", fn), 0, 0, fn, "", keel::format("numkit:{}:method", fn));
        method = (hit <= 1) ? 0 : (hit - 1);
    });

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pView = coerce::viewDouble(p, scratch);
    keel::Array<keel::f64> probs(scratch.allocator());
    if (pScale == 1.0 && p.numel() == 1u && pView[0] > 1.0 && keel::is_finite(pView[0])
        && pView[0] == keel::floor(pView[0])) {
        const keel::usize nQ = keel::as<keel::usize>(pView[0]);
        probs.resize(nQ);
        eachIndex(nQ, scratch.allocator(), [&](keel::usize i) noexcept {
            probs[i] = keel::as<keel::f64>(i + 1u) / keel::as<keel::f64>(nQ + 1u);
        });
    } else {
        probs.resize(pView.size());
        keel::transform(pView, [pScale, fn](keel::f64 pv) {
            const keel::f64 s = pv * pScale;
            if (!(s >= 0.0 && s <= 1.0))
                throw Error(keel::format("{}: probabilities out of range", fn), 0, 0, fn, "", keel::format("numkit:{}:badProb", fn));
            return s;
        }, probs.as_mut_ref());
    }

    const keel::usize k = probs.size();
    const bool isSingle = (x.type() == ValueType::SINGLE);
    auto runCore = [&](const Value &src, keel::i32 d, bool isFlatAll) -> Value {
        if (k == 1u) {
            const keel::f64 pp = probs[0];
            return numkit::applyAlongDim(src, d, [pp, method, &scratch](keel::usize, keel::f64 *s, keel::usize n) {
                keel::f64 outVal = keel::kNaN;
                keel::discard(stem::stats::quantile_1d({s, n}, {&pp, 1u}, method, {&outVal, 1u}, scratch.allocator()));
                return outVal;
            }, mr);
        }
        if (src.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        const auto xView = coerce::viewDouble(src, scratch);
        if (src.dims().isVector() || src.isScalar()) {
            Value out = isFlatAll ? Value::matrix(k, 1u, ValueType::DOUBLE, mr)
                                  : Value::matrix(1u, k, ValueType::DOUBLE, mr);
            keel::discard(stem::stats::quantile_1d(xView, probs.as_ref(), method, {out.dataMut<keel::f64>(), k}, scratch.allocator()));
            return out;
        }
        const Dims &dd = src.dims();
        const keel::i32 nd = keel::max(dd.ndim(), d);
        keel::Array<keel::usize> outShape(keel::as<keel::usize>(nd), scratch.allocator());
        eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
            const keel::i32 di = keel::as<keel::i32>(i);
            outShape[i] = (di == d - 1) ? k : ((di < dd.ndim()) ? dd.dim(di) : 1u);
        });
        Value out = Value::forDims(Dims(outShape.data(), keel::as<keel::i32>(outShape.size())), ValueType::DOUBLE, mr);
        numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
            dd, d, k, xView, {out.dataMut<keel::f64>(), out.numel()},
            [&](keel::usize, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
                keel::discard(stem::stats::quantile_1d(inS, probs.as_ref(), method, outS, scratch.allocator()));
            });
        return out;
    };

    Value res;
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        res = expandQuantileVecdim(runCore(c, keel::as<keel::i32>(c.dims().ndim()), false), x, vecdimSet, k, mr);
    } else if (flatten) {
        Value flatBuf = Value::matrix(1u, x.numel(), ValueType::DOUBLE, mr);
        if (x.numel() > 0u) keel::copy_n(coerce::viewDouble(x, scratch).data(), x.numel(), flatBuf.dataMut<keel::f64>());
        res = runCore(flatBuf, 2, true);
    } else {
        res = runCore(x, numkit::resolveDim(x, dim, fn), false);
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(res), isSingle, mr);
}

// ── mode ──────────────────────────────────────────────────────────────────────

keel::Tuple<Value, Value> modeCore(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isComplex())
        throw Error("mode: not defined for complex inputs", 0, 0, "mode", "", "numkit:mode:complex");
    if (x.isEmpty()) {
        const keel::f64 mfill = (x.type() == ValueType::DOUBLE || x.type() == ValueType::SINGLE) ? keel::kNaN : 0.0;
        Value m = emptyReductionFill(x, dim, mfill, false, mr);
        if (x.type() == ValueType::SINGLE) m = numkit::coerce::narrowDoubleToSingle(m, mr);
        else if (x.type() != ValueType::DOUBLE) m = coerce::convertSaturateRound(m, x.type(), mr);
        return {keel::move(m), emptyReductionFill(x, dim, 0.0, false, mr)};
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::i32 d = numkit::resolveDim(x, dim, "mode");
    const Dims outD = reducedDimsND(x, d, scratch.allocator());
    Value mDbl = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    Value freq = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *md = mDbl.dataMut<keel::f64>(), *fd = freq.dataMut<keel::f64>();
    numkit::forEachSliceAlongDim<keel::f64>(x.dims(), d, coerce::viewDouble(x, scratch),
        [&](keel::usize idx, keel::ArrayRef<keel::f64> s) {
            keel::discard(stem::stats::mode_1d(s, md[idx], fd[idx], scratch.allocator()));
        });
    Value mOut = keel::move(mDbl);
    if (x.type() == ValueType::SINGLE) mOut = numkit::coerce::narrowDoubleToSingle(mOut, mr);
    else if (x.type() != ValueType::DOUBLE) mOut = coerce::convertSaturateRound(mOut, x.type(), mr);
    return {keel::move(mOut), keel::move(freq)};
}

Value modeCell3(const Value &x, keel::i32 dim, bool flatten, keel::Allocator *mr)
{
    if (x.type() != ValueType::DOUBLE || x.dims().is3D() || x.dims().ndim() > 2)
        throw Error("mode: the 3rd output C is currently supported only for a real double vector or 2-D matrix input",
                    0, 0, "mode", "", "numkit:mode:cellNd");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *data = x.numel() ? x.data<keel::f64>() : nullptr;
    auto makeCol = [&](const keel::f64 *ptr, keel::usize stride, keel::usize len) {
        keel::Array<keel::f64> tied(scratch.allocator());
        if (len > 0u && ptr)
            keel::discard(stem::stats::mode_ties_1d({ptr, (len - 1u) * stride + 1u}, stride, len, tied, scratch.allocator()));
        Value col = Value::matrix(tied.size(), 1u, ValueType::DOUBLE, mr);
        if (!tied.empty()) keel::copy_n(tied.data(), tied.size(), col.dataMut<keel::f64>());
        return col;
    };
    if (flatten || x.isScalar() || x.dims().isVector())
        return cells::fromGrid(1u, 1u, mr, [&](keel::usize, keel::usize) { return makeCol(data, 1u, x.numel()); });
    const keel::usize R = x.dims().rows(), Cn = x.dims().cols();
    if ((dim == 0 ? 1 : dim) == 1)
        return cells::fromGrid(1u, Cn, mr, [&](keel::usize, keel::usize c) { return makeCol(data + c * R, 1u, R); });
    return cells::fromGrid(R, 1u, mr, [&](keel::usize r, keel::usize) { return makeCol(data + r, R, Cn); });
}

Value momentReduce(const Value &x, const Value &flagArg, const Value &dimArg,
                   bool isKurt, keel::StringRef fn, keel::Allocator *mr)
{
    keel::i32 normFlag = 1;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(flagArg, 2u, "flag", fn);
        argcheck::expectedFlag01(fv, 2u, "flag", fn);
        normFlag = keel::as<keel::i32>(fv);
    }
    if (x.isComplex())
        throw Error(keel::format("{}: complex inputs are not supported", fn), 0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    const DimAllSpec ds = parseDimAllOrVecdim(x, dimArg, fn, keel::format_small<64>("numkit:{}:dim", fn).as_ref());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto runAlong = [&](const Value &src, keel::i32 d) {
        return numkit::applyAlongDim(src, d, [normFlag, isKurt, &scratch](keel::usize, keel::f64 *s, keel::usize n) {
            return isKurt ? stem::stats::moments_kurtosis_1d({s, n}, normFlag, scratch.allocator())
                          : stem::stats::moments_skewness_1d({s, n}, normFlag, scratch.allocator());
        }, mr);
    };
    Value r;
    if (!ds.vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, ds.vecdimSet, mr);
        r = vecdim::expandReduced(runAlong(c, keel::as<keel::i32>(c.dims().ndim())), x, ds.vecdimSet, mr);
    } else if (ds.flattenAll) {
        Value flat = reshapeDims(x, Dims(1u, x.numel()), mr);
        r = runAlong(flat, 2);
    } else {
        r = runAlong(x, numkit::resolveDim(x, ds.dim, fn));
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

} // namespace

void var(const Value &x, const Value &w, const Value &dim, const Value &nanflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { varStdImpl(x, w, dim, nanflag, false, "var", outs, mr); }
Value var(const Value &x, const Value &w, const Value &dim, const Value &nanflag, keel::Allocator *mr) { Value o; var(x, w, dim, nanflag, {&o, 1u}, mr); return o; }
void stdev(const Value &x, const Value &w, const Value &dim, const Value &nanflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { varStdImpl(x, w, dim, nanflag, true, "std", outs, mr); }
Value stdev(const Value &x, const Value &w, const Value &dim, const Value &nanflag, keel::Allocator *mr) { Value o; stdev(x, w, dim, nanflag, {&o, 1u}, mr); return o; }

Value median(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> argv(scratch.allocator());
    argv.push_back(x);
    keel::for_each(opts, [&](const Value &o) { argv.push_back(o); });
    bool omitNan = false;
    const keel::usize n = stripTrailingNanFlag(argv, omitNan, "median", "unknownOption");
    const DimAllSpec ds = (n >= 2u) ? parseDimAllOrVecdim(x, argv[1], "median", "numkit:median:unknownOption") : DimAllSpec{};

    Value out;
    if (!ds.vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, ds.vecdimSet, mr);
        out = vecdim::expandReduced(medianCore(c, keel::as<keel::i32>(c.dims().ndim()), omitNan, mr), x, ds.vecdimSet, mr);
    } else if (ds.flattenAll) {
        if (x.isComplex()) {
            const auto cx = coerce::viewComplex(x, scratch);
            keel::Array<keel::c64> buf(scratch.allocator());
            buf.reserve(cx.size());
            keel::for_each(cx, [&](keel::c64 c) { if (!omitNan || !isComplexNaNVal(c)) buf.push_back(c); });
            out = numkit::coerce::narrowDoubleToSingleIf(Value::complexScalar(stem::stats::complex_median_1d(buf.as_ref(), scratch.allocator()), mr), x.type() == ValueType::COMPLEX_SINGLE, mr);
        } else if (!omitNan && x.type() == ValueType::DOUBLE) {
            out = Value::scalar(keel::vmath::median_readonly(x.data<keel::f64>(), x.numel()), mr);
        } else {
            const auto xv = coerce::viewDouble(x, scratch);
            keel::Array<keel::f64> buf(xv.size(), scratch.allocator());
            keel::copy_n(xv.data(), xv.size(), buf.data());
            const keel::usize k = omitNan ? numkit::compactNonNan(buf.data(), xv.size()) : xv.size();
            out = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(medianRealSlice(buf.data(), k), mr), x.type() == ValueType::SINGLE, mr);
        }
    } else {
        out = medianCore(x, ds.dim, omitNan, mr);
    }
    if (out.isComplex()) out = coerce::narrowComplex(keel::move(out), mr);
    if (x.type() == ValueType::LOGICAL && out.type() == ValueType::DOUBLE) {
        Value lg = numkit::createForDims(out.dims(), ValueType::LOGICAL, mr);
        keel::transform(keel::ArrayRef<keel::f64>(out.data<keel::f64>(), out.numel()),
                        [](keel::f64 d) noexcept { return d != 0.0 ? keel::u8{1u} : keel::u8{0u}; },
                        keel::MutArrayRef<keel::u8>(lg.logicalSpanMut().data(), out.numel()));
        return lg;
    }
    return out;
}

Value quantile(const Value &x, const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return quantileOrPrctile(x, p, opts, 1.0, "quantile", mr); }
Value prctile(const Value &x, const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return quantileOrPrctile(x, p, opts, 0.01, "prctile", mr); }

void mode(const Value &x, const Value &dimArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const DimAllSpec ds = parseDimAllOrVecdim(x, dimArg, "mode", "numkit:mode:badFlag");
    if (!ds.vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, ds.vecdimSet, mr);
        const keel::i32 lastd = keel::as<keel::i32>(c.dims().ndim());
        auto [v, cnt] = modeCore(c, lastd, mr);
        outs[0] = vecdim::expandReduced(keel::move(v), x, ds.vecdimSet, mr);
        if (outs.size() > 1u) outs[1] = vecdim::expandReduced(keel::move(cnt), x, ds.vecdimSet, mr);
        if (outs.size() > 2u) outs[2] = vecdim::expandReduced(modeCell3(c, lastd, false, mr), x, ds.vecdimSet, mr);
    } else if (ds.flattenAll) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value flat = Value::matrix(1u, x.numel(), ValueType::DOUBLE, mr);
        if (x.numel() > 0u) keel::copy_n(coerce::viewDouble(x, scratch).data(), x.numel(), flat.dataMut<keel::f64>());
        auto [v, cnt] = modeCore(flat, 2, mr);
        if (x.type() == ValueType::SINGLE) v = numkit::coerce::narrowDoubleToSingle(v, mr);
        else if (x.type() != ValueType::DOUBLE) v = coerce::convertSaturateRound(v, x.type(), mr);
        outs[0] = keel::move(v);
        if (outs.size() > 1u) outs[1] = keel::move(cnt);
        if (outs.size() > 2u) outs[2] = modeCell3(x, 0, true, mr);
    } else {
        auto [v, cnt] = modeCore(x, ds.dim, mr);
        outs[0] = keel::move(v);
        if (outs.size() > 1u) outs[1] = keel::move(cnt);
        if (outs.size() > 2u) outs[2] = modeCell3(x, ds.dim, false, mr);
    }
}
Value mode(const Value &x, const Value &dim, keel::Allocator *mr) { Value out; mode(x, dim, {&out, 1u}, mr); return out; }

Value skewness(const Value &x, const Value &flag, const Value &dim, keel::Allocator *mr) { return momentReduce(x, flag, dim, false, "skewness", mr); }
Value kurtosis(const Value &x, const Value &flag, const Value &dim, keel::Allocator *mr) { return momentReduce(x, flag, dim, true, "kurtosis", mr); }

} // namespace numkit::stats
