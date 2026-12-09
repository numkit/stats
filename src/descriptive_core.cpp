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
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/vecdim.hpp>

namespace numkit::stats {
namespace {

template <typename Fn>
void eachIndex(keel::usize n, keel::Allocator *alloc, Fn &&fn)
{
    if (n == 0u) return;
    keel::Array<keel::usize> idx(n, alloc);
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    keel::for_each(idx.as_ref(), fn);
}

[[nodiscard]] bool isIntClass(ValueType t) noexcept
{
    return t == ValueType::INT8 || t == ValueType::INT16 || t == ValueType::INT32
        || t == ValueType::INT64 || t == ValueType::UINT8 || t == ValueType::UINT16
        || t == ValueType::UINT32 || t == ValueType::UINT64;
}

[[nodiscard]] bool isComplexNaNVal(keel::c64 c) noexcept
{
    return keel::is_nan(c.real()) || keel::is_nan(c.imag());
}

struct DimAllSpec {
    keel::i32 dim = 0;
    bool flattenAll = false;
    vecdim::DimSet vecdimSet;
};

DimAllSpec parseDimAllOrVecdim(const Value &x, const Value &a, const char *fn, const char *flagTag)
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
    if (asComplex) keel::fill_n(out.complexDataMut(), out.numel(), keel::c64(fill, fill));
    else keel::fill_n(out.doubleDataMut(), out.numel(), fill);
    return out;
}

keel::usize stripTrailingNanFlag(keel::Array<Value> &argv, bool &omitNan, const char *fn, const char *unknownTag = "unknownFlag")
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

keel::Array<Value> collectFixedArgs(const Value &a0, const Value &a1, const Value &a2,
                                    const Value &a3, keel::Allocator *alloc)
{
    keel::Array<Value> out(alloc);
    out.push_back(a0);
    if (!a1.isUnset()) out.push_back(a1);
    if (!a2.isUnset()) out.push_back(a2);
    if (!a3.isUnset()) out.push_back(a3);
    return out;
}

// ── var / stdev ───────────────────────────────────────────────────────────────

keel::f64 weightedVarSlice(const keel::f64 *x, const keel::f64 *w, keel::usize n,
                           bool sqrtIt, bool omitNan, keel::Allocator *alloc)
{
    if (n == 0u) return keel::kNaN;
    keel::f64 sw = 0.0, sxw = 0.0;
    eachIndex(n, alloc, [&](keel::usize i) {
        if (omitNan && keel::is_nan(x[i])) return;
        if (w[i] < 0.0) throw Error("var/std: weights must be non-negative", 0, 0, "var/std", "", "numkit:varstd:negWeight");
        sw += w[i];
        sxw += w[i] * x[i];
    });
    if (sw == 0.0) return keel::kNaN;
    const keel::f64 mean = sxw / sw;
    keel::f64 ss = 0.0;
    eachIndex(n, alloc, [&](keel::usize i) {
        if (omitNan && keel::is_nan(x[i])) return;
        const keel::f64 d = x[i] - mean;
        ss += w[i] * d * d;
    });
    return sqrtIt ? keel::sqrt(ss / sw) : (ss / sw);
}

Value coreVarOrStd(const Value &x, keel::i32 normFlag, keel::i32 dim, bool sqrtIt,
                   bool omitNan, keel::Allocator *mr)
{
    if (x.isComplex()) {
        const bool isCS = (x.type() == ValueType::COMPLEX_SINGLE);
        if (x.isEmpty()) return numkit::narrowDoubleToSingleIf(emptyReductionFill(x, dim, keel::kNaN, false, mr), isCS, mr);
        const keel::i32 d = numkit::resolveDim(x, dim, sqrtIt ? "std" : "var");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value out = numkit::createForDims(reducedDimsND(x, d, scratch.allocator()), ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        numkit::forEachSliceAlongDim<keel::c64>(x.dims(), d, x.viewComplex(scratch), [&](keel::usize idx, keel::ArrayRef<keel::c64> s) {
            const keel::f64 v = stem::stats::complex_variance_1d(s, normFlag, omitNan);
            dst[idx] = sqrtIt ? keel::sqrt(v) : v;
        });
        return numkit::narrowDoubleToSingleIf(keel::move(out), isCS, mr);
    }
    if (omitNan) {
        const Value wv = Value::scalar(keel::as<keel::f64>(normFlag), mr);
        const Value dv = (dim > 0) ? Value::scalar(keel::as<keel::f64>(dim), mr) : Value();
        Value r = sqrtIt ? nanstd(x, wv, dv, mr) : nanvar(x, wv, dv, mr);
        return numkit::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
    }
    if (x.isEmpty()) return emptyReductionFill(x, dim, keel::kNaN, false, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE) {
        const keel::f64 v = keel::vmath::variance_two_pass(x.doubleData(), x.numel(), normFlag);
        return Value::scalar(sqrtIt ? keel::sqrt(v) : v, mr);
    }
    const keel::i32 d = numkit::resolveDim(x, dim, sqrtIt ? "std" : "var");
    Value r = numkit::applyAlongDim(x, d, [normFlag, sqrtIt](keel::usize, keel::f64 *s, keel::usize n) {
        const keel::f64 v = keel::vmath::variance_two_pass(s, n, normFlag);
        return sqrtIt ? keel::sqrt(v) : v;
    }, mr);
    return numkit::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

void varStdImpl(const Value &x, const Value &w, const Value &dimArg, const Value &nanflag,
                bool sqrtIt, const char *fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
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

    if (outs.size() >= 2u) {
        if (wVec) outs[1] = *wVec;
        else {
            keel::usize wLen = ds.flattenAll ? x.numel() : 1u;
            if (!ds.vecdimSet.empty()) {
                keel::for_each(ds.vecdimSet, [&](keel::i32 d) { if (d >= 1 && d <= x.dims().ndim()) wLen *= x.dims().dim(d - 1); });
            } else if (!ds.flattenAll) {
                const keel::i32 eff = (ds.dim == 0) ? numkit::firstNonSingletonDim(x) : ds.dim;
                if (eff >= 1 && eff <= x.dims().ndim()) wLen = x.dims().dim(eff - 1);
            }
            outs[1] = Value::matrix(1u, wLen, ValueType::DOUBLE, mr);
            keel::fill_n(outs[1].doubleDataMut(), wLen, 1.0);
        }
    }

    if (wVec) {
        const auto wv = wVec->viewDouble(scratch);
        if (ds.flattenAll || (ds.dim == 0 && (x.dims().isVector() || x.isScalar()))) {
            const auto xv = x.viewDouble(scratch);
            if (xv.size() != wv.size()) throw Error(keel::format("{}: weight vector length must match number of elements", fn), 0, 0, fn, "", keel::format("numkit:{}:invalidSizeWgts", fn));
            outs[0] = Value::scalar(weightedVarSlice(xv.data(), wv.data(), xv.size(), sqrtIt, omitNan, scratch.allocator()), mr);
            return;
        }
        if (x.dims().ndim() > 2) throw Error(keel::format("{}: weight vector along a dimension is supported for 2-D inputs only (N-D deferred)", fn), 0, 0, fn, "", keel::format("numkit:{}:wND", fn));
        const keel::i32 d = (ds.dim == 0) ? numkit::firstNonSingletonDim(x) : ds.dim;
        if (d != 1 && d != 2) throw Error(keel::format("{}: dim out of range", fn), 0, 0, fn, "", keel::format("numkit:{}:dim", fn));
        if (wv.size() != keel::as<keel::usize>(x.dims().dim(d - 1))) throw Error(keel::format("{}: weight vector length must match the length of the operating dimension", fn), 0, 0, fn, "", keel::format("numkit:{}:invalidSizeWgts", fn));
        outs[0] = numkit::applyAlongDim(x, d, [&](keel::usize, keel::f64 *s, keel::usize sn) { return weightedVarSlice(s, wv.data(), sn, sqrtIt, omitNan, scratch.allocator()); }, mr);
        return;
    }

    if (!ds.vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, ds.vecdimSet, mr);
        outs[0] = vecdim::expandReduced(coreVarOrStd(c, normFlag, keel::as<keel::i32>(c.dims().ndim()), sqrtIt, omitNan, mr), x, ds.vecdimSet, mr);
        return;
    }
    if (ds.flattenAll) {
        if (x.isComplex()) {
            const keel::f64 v = stem::stats::complex_variance_1d(x.viewComplex(scratch), normFlag, omitNan);
            outs[0] = numkit::narrowDoubleToSingleIf(Value::scalar(sqrtIt ? keel::sqrt(v) : v, mr), x.type() == ValueType::COMPLEX_SINGLE, mr);
            return;
        }
        const auto xv = x.viewDouble(scratch);
        const keel::f64 v = omitNan ? keel::vmath::nan_variance_two_pass(xv.data(), xv.size(), normFlag)
                                    : keel::vmath::variance_two_pass(xv.data(), xv.size(), normFlag);
        outs[0] = numkit::narrowDoubleToSingleIf(Value::scalar(sqrtIt ? keel::sqrt(v) : v, mr), x.type() == ValueType::SINGLE, mr);
        return;
    }
    outs[0] = coreVarOrStd(x, normFlag, ds.dim, sqrtIt, omitNan, mr);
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
        return numkit::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
    }
    if (x.isComplex()) {
        const bool isCS = (x.type() == ValueType::COMPLEX_SINGLE);
        if (x.isEmpty()) return numkit::narrowDoubleToSingleIf(emptyReductionFill(x, dim, keel::kNaN, true, mr), isCS, mr);
        const keel::i32 d = numkit::resolveDim(x, dim, "median");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value out = numkit::createForDims(reducedDimsND(x, d, scratch.allocator()), ValueType::COMPLEX, mr);
        keel::c64 *dst = out.complexDataMut();
        numkit::forEachSliceAlongDim<keel::c64>(x.dims(), d, x.viewComplex(scratch), [&](keel::usize idx, keel::ArrayRef<keel::c64> s) {
            dst[idx] = stem::stats::complex_median_1d(s, scratch.allocator());
        });
        return numkit::narrowDoubleToSingleIf(keel::move(out), isCS, mr);
    }
    if (x.isEmpty()) return emptyReductionFill(x, dim, keel::kNaN, false, mr);
    const keel::i32 d = numkit::resolveDim(x, dim, "median");
    if (x.type() == ValueType::DOUBLE && d >= 1 && d <= x.dims().ndim() && x.numel() == x.dims().dim(d - 1))
        return Value::scalar(keel::vmath::median_readonly(x.doubleData(), x.numel()), mr);
    Value r = numkit::applyAlongDim(x, d, [](keel::usize, keel::f64 *s, keel::usize n) {
        return medianRealSlice(s, n);
    }, mr);
    if (x.type() == ValueType::SINGLE) return numkit::narrowDoubleToSingle(r, mr);
    if (isIntClass(x.type())) return Value::convertSaturateRound(r, x.type(), mr);
    return r;
}

Value quantileOrPrctile(const Value &x, const Value &p, keel::ArrayRef<Value> opts,
                        keel::f64 pScale, const char *fn, keel::Allocator *mr)
{
    if (p.numel() == 0u)
        throw Error(keel::format("{}: p must be non-empty", fn), 0, 0, fn, "", keel::format("numkit:{}:emptyP", fn));

    keel::i32 dim = 0, method = 0;
    bool flatten = false;
    keel::usize nvStart = 0u;
    const keel::f64 wv = (!opts.empty() && !opts[0].isEmpty() && !opts[0].isText()) ? -1.0 : 0.0;
    (void)wv;
    if (!opts.empty() && (!opts[0].isText() || (opts[0].isText() && ([&]() { keel::String s = opts[0].toString(); s.to_ascii_lower_in_place(); return s.as_ref() == "all"; }())) || opts[0].isEmpty())) {
        if (!opts[0].isEmpty()) {
            const DimAllSpec ds = parseDimAllOrVecdim(x, opts[0], fn, keel::format_small<64>("numkit:{}:vecdim", fn).c_str());
            if (!ds.vecdimSet.empty())
                throw Error(keel::format("{}: partial vecdim reduction is not yet supported in nk", fn), 0, 0, fn, "", keel::format("numkit:{}:vecdim", fn));
            dim = ds.dim; flatten = ds.flattenAll;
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
    const auto pView = p.viewDouble(scratch);
    keel::Array<keel::f64> probs(pView.size(), scratch.allocator());
    keel::transform(pView, [pScale, fn](keel::f64 pv) {
        const keel::f64 s = pv * pScale;
        if (!(s >= 0.0 && s <= 1.0))
            throw Error(keel::format("{}: probabilities out of range", fn), 0, 0, fn, "", keel::format("numkit:{}:badProb", fn));
        return s;
    }, probs.as_mut_ref());

    const keel::usize k = probs.size();
    Value flatBuf;
    const Value *xPtr = &x;
    if (flatten) {
        flatBuf = Value::matrix(1u, x.numel(), ValueType::DOUBLE, mr);
        if (x.numel() > 0u) keel::copy_n(x.viewDouble(scratch).data(), x.numel(), flatBuf.doubleDataMut());
        xPtr = &flatBuf;
    }
    const keel::i32 d = flatten ? 2 : numkit::resolveDim(*xPtr, dim, fn);

    if (k == 1u) {
        const keel::f64 pp = probs[0];
        return numkit::applyAlongDim(*xPtr, d, [pp, method, &scratch](keel::usize, keel::f64 *s, keel::usize n) {
            keel::f64 outVal = keel::kNaN;
            (void)stem::stats::quantile_1d({s, n}, {&pp, 1u}, method, {&outVal, 1u}, scratch.allocator());
            return outVal;
        }, mr);
    }
    if (xPtr->isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    const auto xView = xPtr->viewDouble(scratch);
    if (xPtr->dims().isVector() || xPtr->isScalar()) {
        Value out = Value::matrix(1u, k, ValueType::DOUBLE, mr);
        (void)stem::stats::quantile_1d(xView, probs.as_ref(), method, {out.doubleDataMut(), k}, scratch.allocator());
        return out;
    }

    const Dims &dd = xPtr->dims();
    const keel::i32 nd = keel::max(dd.ndim(), d);
    keel::Array<keel::usize> outShape(keel::as<keel::usize>(nd), scratch.allocator());
    eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
        const keel::i32 di = keel::as<keel::i32>(i);
        outShape[i] = (di == d - 1) ? k : ((di < dd.ndim()) ? dd.dim(di) : 1u);
    });
    Value out = Value::forDims(Dims(outShape.data(), keel::as<keel::i32>(outShape.size())), ValueType::DOUBLE, mr);
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        dd, d, k, xView, {out.doubleDataMut(), out.numel()},
        [&](keel::usize, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
            (void)stem::stats::quantile_1d(inS, probs.as_ref(), method, outS, scratch.allocator());
        });
    return out;
}

// ── mode ──────────────────────────────────────────────────────────────────────

keel::Tuple<Value, Value> modeCore(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isComplex())
        throw Error("mode: not defined for complex inputs", 0, 0, "mode", "", "numkit:mode:complex");
    if (x.isEmpty()) {
        const keel::f64 mfill = (x.type() == ValueType::DOUBLE || x.type() == ValueType::SINGLE) ? keel::kNaN : 0.0;
        Value m = emptyReductionFill(x, dim, mfill, false, mr);
        if (x.type() == ValueType::SINGLE) m = numkit::narrowDoubleToSingle(m, mr);
        else if (x.type() != ValueType::DOUBLE) m = Value::convertSaturateRound(m, x.type(), mr);
        return {keel::move(m), emptyReductionFill(x, dim, 0.0, false, mr)};
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::i32 d = numkit::resolveDim(x, dim, "mode");
    const Dims outD = reducedDimsND(x, d, scratch.allocator());
    Value mDbl = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    Value freq = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *md = mDbl.doubleDataMut(), *fd = freq.doubleDataMut();
    numkit::forEachSliceAlongDim<keel::f64>(x.dims(), d, x.viewDouble(scratch),
        [&](keel::usize idx, keel::ArrayRef<keel::f64> s) {
            (void)stem::stats::mode_1d(s, md[idx], fd[idx], scratch.allocator());
        });
    Value mOut = keel::move(mDbl);
    if (x.type() == ValueType::SINGLE) mOut = numkit::narrowDoubleToSingle(mOut, mr);
    else if (x.type() != ValueType::DOUBLE) mOut = Value::convertSaturateRound(mOut, x.type(), mr);
    return {keel::move(mOut), keel::move(freq)};
}

Value modeCell3(const Value &x, keel::i32 dim, bool flatten, keel::Allocator *mr)
{
    if (x.type() != ValueType::DOUBLE || x.dims().is3D() || x.dims().ndim() > 2)
        throw Error("mode: the 3rd output C is currently supported only for a real double vector or 2-D matrix input",
                    0, 0, "mode", "", "numkit:mode:cellNd");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *data = x.numel() ? x.doubleData() : nullptr;
    auto makeCol = [&](const keel::f64 *ptr, keel::usize stride, keel::usize len) {
        keel::Array<keel::f64> tied(scratch.allocator());
        if (len > 0u && ptr)
            (void)stem::stats::mode_ties_1d({ptr, (len - 1u) * stride + 1u}, stride, len, tied, scratch.allocator());
        Value col = Value::matrix(tied.size(), 1u, ValueType::DOUBLE, mr);
        if (!tied.empty()) keel::copy_n(tied.data(), tied.size(), col.doubleDataMut());
        return col;
    };
    if (flatten || x.isScalar() || x.dims().isVector())
        return Value::cellFromGrid(1u, 1u, mr, [&](keel::usize, keel::usize) { return makeCol(data, 1u, x.numel()); });
    const keel::usize R = x.dims().rows(), Cn = x.dims().cols();
    if ((dim == 0 ? 1 : dim) == 1)
        return Value::cellFromGrid(1u, Cn, mr, [&](keel::usize, keel::usize c) { return makeCol(data + c * R, 1u, R); });
    return Value::cellFromGrid(R, 1u, mr, [&](keel::usize r, keel::usize) { return makeCol(data + r, R, Cn); });
}

// ── cov / corrcoef ────────────────────────────────────────────────────────────

enum class CovNan { Include, Omitrows, Partialrows };
enum class CorrcoefRows { All, Complete, Pairwise };

bool parseCovNanFlag(const Value &v, CovNan &mode)
{
    if (!v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s.as_ref() == "includenan") { mode = CovNan::Include; return true; }
    if (s.as_ref() == "omitrows") { mode = CovNan::Omitrows; return true; }
    if (s.as_ref() == "partialrows") { mode = CovNan::Partialrows; return true; }
    return false;
}

void validateCovInput(const Value &x, const char *fn)
{
    if (x.isComplex())
        throw Error(keel::format("{}: complex inputs are not supported", fn), 0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    if (x.dims().is3D() || x.dims().ndim() > 2)
        throw Error(keel::format("{}: only vector and 2D matrix inputs are supported", fn), 0, 0, fn, "", keel::format("numkit:{}:rank", fn));
}

Value pairwiseCovOrCorrMat(keel::MatRef<keel::f64> mat, keel::i32 normFlag, bool isCorr,
                           Value *MCounts, keel::Allocator *mr)
{
    const keel::usize n = mat.rows(), p = mat.cols();
    Value out = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::f64 *o = out.doubleDataMut();
    keel::f64 *mc = nullptr;
    if (MCounts) { *MCounts = Value::matrix(p, p, ValueType::DOUBLE, mr); mc = MCounts->doubleDataMut(); }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p, j = idx / p;
        if (!isCorr && j < i) return;
        keel::f64 si = 0.0, sj = 0.0;
        keel::usize m = 0u;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) {
            const keel::f64 a = mat(r, i), b = mat(r, j);
            if (!keel::is_nan(a) && !keel::is_nan(b)) { si += a; sj += b; ++m; }
        });
        if (mc) mc[idx] = keel::as<keel::f64>(m);
        keel::f64 res = keel::kNaN;
        if (m >= (isCorr ? 2u : 1u)) {
            const keel::f64 mi = si / keel::as<keel::f64>(m), mj = sj / keel::as<keel::f64>(m);
            keel::f64 sxy = 0.0, sxx = 0.0, syy = 0.0;
            eachIndex(n, scratch.allocator(), [&](keel::usize r) {
                const keel::f64 a = mat(r, i), b = mat(r, j);
                if (keel::is_nan(a) || keel::is_nan(b)) return;
                const keel::f64 da = a - mi, db = b - mj;
                sxy += da * db;
                if (isCorr) { sxx += da * da; syy += db * db; }
            });
            if (isCorr) { const keel::f64 den = keel::sqrt(sxx * syy); res = (den > 0.0) ? (sxy / den) : keel::kNaN; }
            else { res = sxy / ((normFlag == 0) ? keel::max(1.0, keel::as<keel::f64>(m) - 1.0) : keel::as<keel::f64>(m)); }
        }
        o[idx] = res;
        if (!isCorr) o[i * p + j] = res;
    });
    return out;
}

Value covCentered(keel::ArrayRef<keel::f64> xv, keel::usize n, keel::usize p, keel::i32 normFlag,
                  CovNan mode, keel::Allocator *mr)
{
    if (n == 0u) return (p == 1u) ? Value::scalar(keel::kNaN, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
    if (normFlag != 0 && normFlag != 1) throw Error("cov: normalization flag must be 0 or 1", 0, 0, "cov", "", "numkit:cov:badFlag");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (mode == CovNan::Omitrows) {
        Value out = (p == 1u) ? Value::scalar(0.0, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
        (void)stem::stats::nan_cov_matrix({xv, n, p}, normFlag, keel::MutMatRef<keel::f64>({out.doubleDataMut(), p * p}, p, p),
                                          scratch.allocator());
        return out;
    }
    if (mode == CovNan::Partialrows) {
        Value m = pairwiseCovOrCorrMat({xv, n, p}, normFlag, false, nullptr, mr);
        return (p == 1u) ? Value::scalar(m.doubleData()[0], mr) : m;
    }
    keel::Array<keel::f64> z(xv.size(), scratch.allocator());
    keel::copy_n(xv.data(), xv.size(), z.data());
    eachIndex(p, scratch.allocator(), [&](keel::usize c) {
        keel::f64 *col = z.data() + c * n;
        const keel::f64 mean = keel::vmath::sum(col, n) / keel::as<keel::f64>(n);
        keel::transform(keel::ArrayRef<keel::f64>(col, n), [mean](keel::f64 v) noexcept { return v - mean; },
                        keel::MutArrayRef<keel::f64>(col, n));
    });
    const keel::f64 divisor = (normFlag == 0) ? keel::max(1.0, keel::as<keel::f64>(n) - 1.0) : keel::as<keel::f64>(n);
    if (p == 1u) return Value::scalar(keel::vmath::sum_sqr(z.data(), n) / divisor, mr);
    Value out = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p, j = idx / p;
        if (j < i) return;
        const keel::f64 *ci = z.data() + i * n, *cj = z.data() + j * n;
        keel::f64 s = 0.0;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) { s += ci[r] * cj[r]; });
        dst[idx] = dst[i * p + j] = s / divisor;
    });
    return out;
}

Value assembleXYMat(const Value &x, const Value &y, const char *fn, keel::Allocator *mr)
{
    if (!x.dims().isVector() || !y.dims().isVector())
        throw Error(keel::format("{}: two-input form requires vector arguments", fn), 0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    if (x.numel() != y.numel())
        throw Error(keel::format("{}: x and y must have the same length", fn), 0, 0, fn, "", keel::format("numkit:{}:lengthMismatch", fn));
    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex() || y.isComplex()) {
        Value out = Value::complexMatrix(n, 2u, mr);
        keel::copy_n(x.viewComplex(scratch).data(), n, out.complexDataMut());
        keel::copy_n(y.viewComplex(scratch).data(), n, out.complexDataMut() + n);
        return out;
    }
    Value out = Value::matrix(n, 2u, ValueType::DOUBLE, mr);
    keel::copy_n(x.viewDouble(scratch).data(), n, out.doubleDataMut());
    keel::copy_n(y.viewDouble(scratch).data(), n, out.doubleDataMut() + n);
    return out;
}

Value corrcoefComplexMat(const Value &X, keel::Allocator *mr)
{
    const bool isVec = X.dims().isVector() || X.isScalar();
    const keel::usize n = isVec ? X.numel() : X.dims().rows(), p = isVec ? 1u : X.dims().cols();
    if (p == 0u) return Value::complexMatrix(0u, 0u, mr);
    if (n <= 1u) { Value R = Value::matrix(p, p, ValueType::DOUBLE, mr); keel::fill_n(R.doubleDataMut(), p * p, keel::kNaN); return R; }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = X.viewComplex(scratch);
    keel::Array<keel::c64> z(xv.size(), scratch.allocator());
    keel::copy_n(xv.data(), xv.size(), z.data());
    keel::Array<keel::f64> stds(p, scratch.allocator());
    eachIndex(p, scratch.allocator(), [&](keel::usize c) {
        keel::c64 *col = z.data() + c * n;
        keel::c64 mean(0.0, 0.0);
        eachIndex(n, scratch.allocator(), [&](keel::usize r) { mean += col[r]; });
        mean /= keel::as<keel::f64>(n);
        keel::f64 ss = 0.0;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) { col[r] -= mean; ss += keel::norm(col[r]); });
        stds[c] = keel::sqrt(ss);
    });
    Value R = Value::complexMatrix(p, p, mr);
    keel::c64 *rd = R.complexDataMut();
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p, j = idx / p;
        if (i == j) { rd[idx] = (stds[i] > 0.0) ? keel::c64(1.0, 0.0) : keel::c64(keel::kNaN, keel::kNaN); return; }
        keel::c64 s(0.0, 0.0);
        eachIndex(n, scratch.allocator(), [&](keel::usize r) { s += keel::conj(z[i * n + r]) * z[j * n + r]; });
        const keel::f64 den = stds[i] * stds[j];
        rd[idx] = (den > 0.0) ? (s / den) : keel::c64(keel::kNaN, keel::kNaN);
    });
    return R;
}

Value corrcoefFromCovMat(const Value &C, keel::Allocator *mr)
{
    const keel::usize p = C.dims().rows();
    Value R = Value::matrix(p, p, ValueType::DOUBLE, mr);
    if (p == 0u) return R;
    const keel::f64 *cd = C.doubleData();
    keel::f64 *rd = R.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> diag(p, scratch.allocator());
    eachIndex(p, scratch.allocator(), [&](keel::usize i) { diag[i] = keel::sqrt(cd[i * p + i]); });
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::f64 denom = diag[idx % p] * diag[idx / p];
        rd[idx] = (denom == 0.0) ? keel::kNaN : (cd[idx] / denom);
    });
    return R;
}

void computeCorrConfAndP(const Value &R, const Value *MCounts, keel::f64 nConst, keel::f64 alpha,
                         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize p = R.dims().rows();
    const keel::f64 *rd = R.doubleData(), *mc = MCounts ? MCounts->doubleData() : nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (outs.size() >= 2u) {
        outs[1] = Value::matrix(p, p, ValueType::DOUBLE, mr);
        keel::f64 *pd = outs[1].doubleDataMut();
        eachIndex(p * p, scratch.allocator(), [&](keel::usize k) {
            const keel::f64 r = rd[k], nij = mc ? mc[k] : nConst;
            if ((k % p) == (k / p)) pd[k] = keel::is_nan(r) ? keel::kNaN : 1.0;
            else if (keel::is_nan(r) || nij <= 2.0) pd[k] = keel::kNaN;
            else if (keel::abs(r) >= 1.0) pd[k] = 0.0;
            else pd[k] = 2.0 * stem::stats::t_cdf(-keel::abs(r * keel::sqrt((nij - 2.0) / (1.0 - r * r))), nij - 2.0);
        });
    }
    if (outs.size() >= 3u) {
        outs[2] = Value::matrix(p, p, ValueType::DOUBLE, mr);
        Value RU = Value::matrix(p, p, ValueType::DOUBLE, mr);
        keel::f64 *rl = outs[2].doubleDataMut(), *ru = RU.doubleDataMut();
        const keel::f64 zc = stem::stats::norm_inv(1.0 - alpha / 2.0, 0.0, 1.0);
        eachIndex(p * p, scratch.allocator(), [&](keel::usize k) {
            const keel::f64 r = rd[k], nij = mc ? mc[k] : nConst;
            if (keel::is_nan(r)) { rl[k] = ru[k] = keel::kNaN; return; }
            if (keel::abs(r) >= 1.0) { rl[k] = ru[k] = r; return; }
            const keel::f64 se = (nij > 3.0) ? (1.0 / keel::sqrt(nij - 3.0)) : keel::Limits<keel::f64>::infinity(), z = keel::atanh(r);
            rl[k] = keel::tanh(z - zc * se); ru[k] = keel::tanh(z + zc * se);
        });
        if (outs.size() >= 4u) outs[3] = keel::move(RU);
    }
}

keel::usize countCompleteRowsMat(keel::MatRef<keel::f64> m, keel::Allocator *alloc)
{
    keel::usize cnt = 0u;
    eachIndex(m.rows(), alloc, [&](keel::usize r) {
        keel::Array<keel::usize> cols(m.cols(), alloc);
        keel::iota(cols.as_mut_ref(), keel::usize{0u});
        if (keel::all_of(cols.as_ref(), [&](keel::usize c) { return !keel::is_nan(m(r, c)); })) ++cnt;
    });
    return cnt;
}

Value momentReduce(const Value &x, const Value &flagArg, const Value &dimArg,
                   bool isKurt, const char *fn, keel::Allocator *mr)
{
    keel::i32 normFlag = 1;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(flagArg, 2u, "flag", fn);
        argcheck::expectedFlag01(fv, 2u, "flag", fn);
        normFlag = keel::as<keel::i32>(fv);
    }
    const keel::i32 dim = (!dimArg.isUnset() && !dimArg.isEmpty()) ? argcheck::dimArg(dimArg, fn) : 0;
    if (x.isComplex())
        throw Error(keel::format("{}: complex inputs are not supported", fn), 0, 0, fn, "", keel::format("numkit:{}:complex", fn));
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    const keel::i32 d = numkit::resolveDim(x, dim, fn);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value r = numkit::applyAlongDim(x, d, [normFlag, isKurt, &scratch](keel::usize, keel::f64 *s, keel::usize n) {
        return isKurt ? stem::stats::moments_kurtosis_1d({s, n}, normFlag, scratch.allocator())
                      : stem::stats::moments_skewness_1d({s, n}, normFlag, scratch.allocator());
    }, mr);
    return numkit::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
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
            const auto cx = x.viewComplex(scratch);
            keel::Array<keel::c64> buf(scratch.allocator());
            buf.reserve(cx.size());
            keel::for_each(cx, [&](keel::c64 c) { if (!omitNan || !isComplexNaNVal(c)) buf.push_back(c); });
            out = numkit::narrowDoubleToSingleIf(Value::complexScalar(stem::stats::complex_median_1d(buf.as_ref(), scratch.allocator()), mr), x.type() == ValueType::COMPLEX_SINGLE, mr);
        } else if (!omitNan && x.type() == ValueType::DOUBLE) {
            out = Value::scalar(keel::vmath::median_readonly(x.doubleData(), x.numel()), mr);
        } else {
            const auto xv = x.viewDouble(scratch);
            keel::Array<keel::f64> buf(xv.size(), scratch.allocator());
            keel::copy_n(xv.data(), xv.size(), buf.data());
            const keel::usize k = omitNan ? numkit::compactNonNan(buf.data(), xv.size()) : xv.size();
            out = numkit::narrowDoubleToSingleIf(Value::scalar(medianRealSlice(buf.data(), k), mr), x.type() == ValueType::SINGLE, mr);
        }
    } else {
        out = medianCore(x, ds.dim, omitNan, mr);
    }
    if (out.isComplex()) out = narrowComplex(keel::move(out), mr);
    if (x.type() == ValueType::LOGICAL && out.type() == ValueType::DOUBLE) {
        Value lg = numkit::createForDims(out.dims(), ValueType::LOGICAL, mr);
        keel::transform(keel::ArrayRef<keel::f64>(out.doubleData(), out.numel()),
                        [](keel::f64 d) noexcept { return d != 0.0 ? keel::u8{1u} : keel::u8{0u}; },
                        keel::MutArrayRef<keel::u8>(lg.logicalDataMut(), out.numel()));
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
        if (x.numel() > 0u) keel::copy_n(x.viewDouble(scratch).data(), x.numel(), flat.doubleDataMut());
        auto [v, cnt] = modeCore(flat, 2, mr);
        if (x.type() == ValueType::SINGLE) v = numkit::narrowDoubleToSingle(v, mr);
        else if (x.type() != ValueType::DOUBLE) v = Value::convertSaturateRound(v, x.type(), mr);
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

Value cov(const Value &x, const Value &y, const Value &w, const Value &nanflag, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> argv = collectFixedArgs(x, y, w, nanflag, scratch.allocator());
    CovNan nanMode = CovNan::Include;
    keel::usize nargs = argv.size();
    if (nargs >= 2u && parseCovNanFlag(argv[nargs - 1u], nanMode)) --nargs;
    keel::i32 normFlag = 0; Value matSrc; bool twoVec = false;
    if (nargs == 1u) { matSrc = argv[0]; }
    else if (nargs == 2u && argv[1].isScalar() && (argv[1].toScalar() == 0.0 || argv[1].toScalar() == 1.0)) {
        normFlag = keel::as<keel::i32>(argv[1].toScalar()); matSrc = argv[0];
    } else {
        if (nargs >= 3u) {
            const keel::f64 wv = argcheck::expectedReal(argv[2], 3u, "w", "cov");
            argcheck::expectedFlag01(wv, 3u, "w", "cov");
            normFlag = keel::as<keel::i32>(wv);
        }
        validateCovInput(argv[0], "cov"); validateCovInput(argv[1], "cov");
        matSrc = assembleXYMat(argv[0], argv[1], "cov", mr); twoVec = true;
    }
    validateCovInput(matSrc, "cov");
    if (twoVec && matSrc.dims().rows() == 0u) return Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    const bool isVec = !twoVec && (matSrc.dims().isVector() || matSrc.isScalar());
    return covCentered(matSrc.viewDouble(scratch), isVec ? matSrc.numel() : matSrc.dims().rows(), isVec ? 1u : matSrc.dims().cols(), normFlag, nanMode, mr);
}

void corrcoef(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool twoArg = (!opts.empty() && !opts[0].isText());
    if (isIntClass(x.type()) || (twoArg && isIntClass(opts[0].type())))
        throw Error("corrcoef: integers can only be combined with integers of the same class, or scalar doubles.", 0, 0, "corrcoef", "", "numkit:corrcoef:mixedClasses");
    const keel::usize nvStart = twoArg ? 1u : 0u;
    CorrcoefRows rows = CorrcoefRows::All;
    keel::f64 alpha = 0.05;
    if (nvStart < opts.size()) {
        if ((opts.size() - nvStart) % 2u != 0u) throw Error("corrcoef: Unmatched parameter name/value pair.", 0, 0, "corrcoef", "", "numkit:corrcoef:unmatchedPVPair");
        static constexpr keel::StringRef kNames[] = {"rows", "alpha"}, kRows[] = {"all", "complete", "pairwise"};
        argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNames),
                                "corrcoef", "numkit:corrcoef:invalidArgName", [&](keel::usize idx, const Value &val) {
            if (idx == 0u) {
                const keel::i32 hit = argcheck::matchStringChoice(val, keel::ArrayRef<const keel::StringRef>(kRows));
                if (hit < 0) throw Error("corrcoef: Valid row choices are 'all', 'complete', and 'pairwise'.", 0, 0, "corrcoef", "", "numkit:corrcoef:invalidRowChoice");
                rows = (hit == 0) ? CorrcoefRows::All : (hit == 1 ? CorrcoefRows::Complete : CorrcoefRows::Pairwise);
            } else {
                alpha = val.toScalar();
                if (!(alpha > 0.0 && alpha < 1.0)) throw Error("corrcoef: Alpha must be in the interval (0,1)", 0, 0, "corrcoef", "", "numkit:corrcoef:BadAlpha");
            }
        });
    }
    const bool hasComplex = x.isComplex() || (twoArg && opts[0].isComplex());
    if (hasComplex && outs.size() >= 2u) throw Error("corrcoef: cannot compute p-values for complex inputs.", 0, 0, "corrcoef", "", "numkit:corrcoef:ComplexInputs");
    if (x.dims().ndim() > 2 || (twoArg && opts[0].dims().ndim() > 2)) throw Error("corrcoef: input must be 1D or 2D", 0, 0, "corrcoef", "", "numkit:corrcoef:ndim");
    if ((!x.isComplex() && x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE)
        || (twoArg && !opts[0].isComplex() && opts[0].type() != ValueType::DOUBLE && opts[0].type() != ValueType::SINGLE))
        throw Error("corrcoef: input must be floating-point (double or single)", 0, 0, "corrcoef", "", "numkit:corrcoef:notFloat");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool wantSingle = !hasComplex && (x.type() == ValueType::SINGLE || (twoArg && opts[0].type() == ValueType::SINGLE));
    if (rows == CorrcoefRows::All) {
        if (hasComplex) { outs[0] = twoArg ? corrcoefComplexMat(assembleXYMat(x, opts[0], "corrcoef", mr), mr) : corrcoefComplexMat(x, mr); return; }
        Value R; keel::f64 nObs = 0.0;
        if (!twoArg && (x.dims().isVector() || x.isScalar())) {
            nObs = keel::as<keel::f64>(x.numel());
            const auto xv = x.viewDouble(scratch);
            R = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
            R.doubleDataMut()[0] = (x.numel() == 0u || keel::any_of(xv, [](keel::f64 v) noexcept { return keel::is_nan(v); })) ? keel::kNaN : 1.0;
        } else {
            const Value C = twoArg ? cov(numkit::widenSingleToDouble(x, mr), numkit::widenSingleToDouble(opts[0], mr), Value::scalar(0.0, mr), Value(), mr)
                                   : cov(numkit::widenSingleToDouble(x, mr), Value::scalar(0.0, mr), Value(), Value(), mr);
            nObs = twoArg ? keel::as<keel::f64>(x.numel()) : keel::as<keel::f64>(x.dims().rows());
            R = corrcoefFromCovMat(C, mr);
        }
        computeCorrConfAndP(R, nullptr, nObs, alpha, outs, mr);
        outs[0] = numkit::narrowDoubleToSingleIf(keel::move(R), wantSingle, mr);
        return;
    }

    const Value M = twoArg ? assembleXYMat(x, opts[0], "corrcoef", mr) : x;
    const bool isVec = M.dims().isVector() || M.isScalar();
    const keel::usize n = isVec ? M.numel() : M.dims().rows(), p = isVec ? 1u : M.dims().cols();
    const keel::MatRef<keel::f64> mat(M.viewDouble(scratch), n, p);
    if (isVec) {
        const keel::usize nValid = countCompleteRowsMat(mat, scratch.allocator());
        Value R = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
        R.doubleDataMut()[0] = (nValid <= 1u) ? keel::kNaN : 1.0;
        computeCorrConfAndP(R, nullptr, keel::as<keel::f64>(nValid), alpha, outs, mr);
        outs[0] = keel::move(R);
        return;
    }
    Value MCounts;
    Value R = (rows == CorrcoefRows::Complete)
        ? corrcoefFromCovMat(covCentered(keel::ArrayRef<keel::f64>(mat.data(), mat.size()), n, p, 0, CovNan::Omitrows, mr), mr)
        : pairwiseCovOrCorrMat(mat, 0, true, outs.size() >= 2u ? &MCounts : nullptr, mr);
    computeCorrConfAndP(R, (rows == CorrcoefRows::Pairwise && outs.size() >= 2u) ? &MCounts : nullptr,
                        (rows == CorrcoefRows::Complete) ? keel::as<keel::f64>(countCompleteRowsMat(mat, scratch.allocator())) : 0.0,
                        alpha, outs, mr);
    outs[0] = keel::move(R);
}
Value corrcoef(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; corrcoef(x, opts, {&out, 1u}, mr); return out;
}

Value skewness(const Value &x, const Value &flag, const Value &dim, keel::Allocator *mr) { return momentReduce(x, flag, dim, false, "skewness", mr); }
Value kurtosis(const Value &x, const Value &flag, const Value &dim, keel::Allocator *mr) { return momentReduce(x, flag, dim, true, "kurtosis", mr); }

} // namespace numkit::stats
