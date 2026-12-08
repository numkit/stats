// cleaning_missing.cpp — Missing-data handling and detrending (fillmissing, rmmissing, standardizeMissing, detrend).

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
#include <numkit/builtin/datatypes.hpp>
#include <numkit/builtin/polyfun.hpp>
#include <numkit/ops/slice_iter.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "stats_internal.hpp"

namespace numkit::stats {
namespace {

inline constexpr argcheck::ClassMask kFloatComplex =
    argcheck::classMaskOf(argcheck::ClsDbl) |
    argcheck::classMaskOf(argcheck::ClsSgl) |
    argcheck::classMaskOf(argcheck::ClsCpx);

bool startsWithAscii(keel::StringRef text, keel::StringRef prefix) noexcept
{
    return prefix.size() <= text.size() && text.substr(0u, prefix.size()) == prefix;
}

void parseWinHalfSpans(const Value &wl, const char *fn, keel::i64 &hb, keel::i64 &hf,
                       keel::f64 &hbSpan, keel::f64 &hfSpan, bool &twoElem)
{
    auto bad = [&]() {
        throw Error(keel::format("{}: window length must be a positive scalar or a 2-element "
                                 "nonnegative [back forward] vector of finite values", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidWindow", fn));
    };
    if (!((wl.isNumeric() && !wl.isComplex()) || wl.isLogical())) bad();

    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> wv = wl.viewDouble(scratch);
    if (wv.size() == 1u) {
        const keel::f64 k = wv[0];
        if (!(k > 0.0) || !keel::is_finite(k)) bad();
        const keel::i64 ki = keel::as<keel::i64>(k);
        hb = (ki % 2 == 1) ? (ki - 1) / 2 : ki / 2;
        hf = (ki % 2 == 1) ? hb : ki / 2 - 1;
        hbSpan = hfSpan = 0.5 * k;
        twoElem = false;
    } else if (wv.size() == 2u) {
        const keel::f64 b = wv[0], f = wv[1];
        if (b < 0.0 || f < 0.0 || !keel::is_finite(b) || !keel::is_finite(f)) bad();
        hb = keel::as<keel::i64>(b);
        hf = keel::as<keel::i64>(f);
        hbSpan = b;
        hfSpan = f;
        twoElem = true;
    } else {
        bad();
    }
}

keel::Array<keel::f64> validateSamplePts(const Value &sp, keel::usize expectedLen,
                                         bool arrayIsEmpty, bool floatOnly,
                                         const char *fn, keel::Allocator *mr)
{
    const bool isFloat = (sp.type() == ValueType::DOUBLE || sp.type() == ValueType::SINGLE);
    if (floatOnly && !isFloat) {
        throw Error(keel::format("{}: 'SamplePoints' must be a floating-point vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:samplePointsInvalidDatatype", fn));
    }
    if (arrayIsEmpty) {
        if (sp.isNumeric() && !sp.isEmpty()) {
            throw Error(keel::format("{}: 'SamplePoints' length must match the operating dimension", fn),
                        0, 0, fn, "", keel::format("numkit:{}:samplePointsLength", fn));
        }
        return {};
    }
    if ((!sp.dims().isVector() && !sp.isEmpty()) || !sp.isNumeric()) {
        throw Error(keel::format("{}: 'SamplePoints' must be a numeric vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:samplePointsInvalidDatatype", fn));
    }
    if (sp.numel() != expectedLen) {
        throw Error(keel::format("{}: 'SamplePoints' length ({}) must match the operating dimension ({})",
                                 fn, sp.numel(), expectedLen),
                    0, 0, fn, "", keel::format("numkit:{}:samplePointsLength", fn));
    }
    if (sp.isComplex()) {
        throw Error(keel::format("{}: 'SamplePoints' must be real", fn),
                    0, 0, fn, "", keel::format("numkit:{}:samplePointsComplex", fn));
    }
    keel::Array<keel::f64> out = sp.toDoubleArray(mr);
    if (!keel::vmath::all_finite(out.data(), out.size())) {
        throw Error(keel::format("{}: 'SamplePoints' must contain finite values", fn),
                    0, 0, fn, "", keel::format("numkit:{}:samplePointsNonFinite", fn));
    }
    if (!stem::stats::is_strictly_increasing(out.as_ref())) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> sorted(out.as_ref(), scratch.allocator());
        keel::sort(sorted.begin(), sorted.end());
        if (!stem::stats::is_strictly_increasing(sorted.as_ref())) {
            throw Error(keel::format("{}: 'SamplePoints' must contain unique values", fn),
                        0, 0, fn, "", keel::format("numkit:{}:samplePointsDuplicate", fn));
        }
        throw Error(keel::format("{}: 'SamplePoints' must be sorted in strictly increasing order", fn),
                    0, 0, fn, "", keel::format("numkit:{}:samplePointsSorted", fn));
    }
    return out;
}

void parseConstants(const Value &c, keel::usize nVects, const char *fn,
                    const char *eidSuffix, keel::Array<keel::f64> &outRe,
                    keel::Array<keel::f64> *outIm, keel::Allocator *alloc)
{
    if (!c.isNumeric()) {
        throw Error(keel::format("{}: fill constant must be numeric (got {})", fn, mtypeName(c.type())),
                    0, 0, fn, "", keel::format("numkit:{}:constantNumeric", fn));
    }
    const bool cplx = c.isComplex();
    if (cplx && !outIm) {
        throw Error(keel::format("{}: complex fill constants are supported only for complex inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:constantNumeric", fn));
    }
    if (c.numel() == 1u) {
        outRe.assign(1u, cplx ? c.toComplexScalar().real() : c.toScalar());
        if (outIm) outIm->assign(1u, cplx ? c.toComplexScalar().imag() : 0.0);
        return;
    }
    if (c.numel() != nVects) {
        throw Error(keel::format("{}: fill constant must be a scalar or a {}-element vector{}",
                                 fn, nVects, nVects <= 1u ? "" : " (one per slice)"),
                    0, 0, fn, "", keel::format("numkit:{}:SizeConstant{}", fn, eidSuffix));
    }
    if (cplx) {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        const auto cv = c.viewComplex(scratch);
        outRe.resize(cv.size());
        outIm->resize(cv.size());
        keel::vmath::unpack_complex(cv.data(), outRe.data(), outIm->data(), cv.size());
    } else {
        outRe = c.toDoubleArray(alloc);
        if (outIm) outIm->assign(outRe.size(), 0.0);
    }
}

void extractMissingMask(const Value &a, const Value *missingLocs,
                        keel::MutArrayRef<keel::u8> mask)
{
    const keel::usize n = a.numel();
    if (missingLocs) {
        keel::mem_copy(mask.data(), missingLocs->logicalData(), n);
    } else if (a.type() == ValueType::COMPLEX) {
        keel::vmath::is_nan_mask(a.complexData(), mask.data(), n);
    } else if (a.type() == ValueType::SINGLE) {
        keel::vmath::is_nan_mask(a.singleData(), mask.data(), n);
    } else {
        keel::vmath::is_nan_mask(a.doubleData(), mask.data(), n);
    }
}

void buildKeptIndices(keel::ArrayRef<keel::usize> cnt, keel::usize threshold,
                      keel::Array<keel::u8> &rm, keel::Array<keel::usize> &keepIds,
                      keel::usize &kept, keel::Allocator *alloc)
{
    const keel::usize len = cnt.size();
    rm.resize(len);
    keel::Array<keel::u8> keepBytes(len, alloc);
    keel::Array<keel::usize> allIds(len, alloc);
    keel::iota(allIds.begin(), allIds.end(), keel::usize{0});
    keel::transform(cnt, [&](keel::usize c) -> keel::u8 {
        return (c >= threshold) ? keel::u8{1} : keel::u8{0};
    }, rm.as_mut_ref());
    keel::transform(rm.as_ref(), [](keel::u8 v) -> keel::u8 {
        return v ? keel::u8{0} : keel::u8{1};
    }, keepBytes.as_mut_ref());
    keepIds.resize(len);
    kept = keel::vmath::compact_mask(allIds.as_ref(), keepBytes.as_ref(), keepIds.as_mut_ref());
}

} // namespace

void fillmissing(const Value &a, const Value &method, keel::ArrayRef<Value> opts,
                 PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const char *fn = "fillmissing";
    const ValueType at = a.type();
    if (!(a.isNumeric() || a.isLogical() || at == ValueType::CHAR)) {
        throw Error(keel::format("{}: unsupported input type {} (string/cell unsupported)",
                                 fn, mtypeName(at)),
                    0, 0, fn, "", "numkit:fillmissing:firstInputInvalid");
    }
    if (a.dims().ndim() > 2) {
        throw Error("fillmissing: N-D arrays are not supported", 0, 0, fn, "", "numkit:fillmissing:ndArrays");
    }

    static constexpr keel::StringRef kFmMethods[] = {
        "constant", "previous", "next", "nearest", "linear",
        "spline", "pchip", "movmean", "movmedian", "makima", "knn"};
    static constexpr keel::i32 kMethodCodes[] = {1, 2, 3, 4, 5, 6, 7, 9, 10, 8, 0};

    bool isFnHandle = false, fhTwoElem = false, winTwoElem = false;
    keel::f64 fhA = 0.0, fhB = 0.0, hbSpan = 0.0, hfSpan = 0.0;
    keel::i64 hb = 0, hf = 0;
    keel::String m;
    keel::i32 methodCode = 0;
    keel::usize knnK = 1u, i = 0u;
    const Value *constRaw = nullptr;

    if (method.isFuncHandle()) {
        isFnHandle = true;
        methodCode = 11;
        if (opts.empty()) {
            throw Error("fillmissing: specify a window length after the function handle",
                        0, 0, fn, "", "numkit:fillmissing:functionHandleInput");
        }
        const Value &wl = opts[0];
        bool okVal = wl.isNumeric() && !wl.isComplex() && (wl.numel() == 1u || wl.numel() == 2u);
        if (okVal) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto wv = wl.viewDouble(scratch);
            fhTwoElem = (wv.size() == 2u);
            fhA = wv[0];
            fhB = fhTwoElem ? wv[1] : wv[0];
            okVal = keel::is_finite(fhA) && keel::is_finite(fhB) &&
                    (fhTwoElem ? (fhA >= 0.0 && fhB >= 0.0 && (fhA > 0.0 || fhB > 0.0)) : (fhA > 0.0));
        }
        if (!okVal) {
            throw Error("fillmissing: function-handle window must be a positive scalar or 2-element nonnegative finite vector",
                        0, 0, fn, "", "numkit:fillmissing:functionHandleInvalidWindow");
        }
        i = 1u;
    } else if (method.isText()) {
        const keel::i32 mhit = argcheck::matchStringChoice(
            method, keel::ArrayRef<keel::StringRef>(kFmMethods));
        if (mhit < 0) {
            keel::String mStr = method.toString();
            throw Error(keel::format("{}: fill method must be one of "
                                     "'constant', 'previous', 'next', 'nearest', 'linear', "
                                     "'spline', 'pchip', 'makima', 'movmean', 'movmedian', "
                                     "'knn', or a function handle (got '{}'; ambiguous or unrecognized)",
                                     fn, mStr.as_ref()),
                        0, 0, fn, "", "numkit:fillmissing:methodInvalid");
        }
        const keel::usize midx = keel::as<keel::usize>(mhit);
        m.assign(kFmMethods[midx]);
        methodCode = kMethodCodes[midx];
        if (m.as_ref() == "constant") {
            if (opts.empty()) {
                throw Error("fillmissing: specify a fill value after the 'constant' method",
                            0, 0, fn, "", "numkit:fillmissing:constantInput");
            }
            constRaw = &opts[0];
            i = 1u;
        } else if (m.as_ref() == "movmean" || m.as_ref() == "movmedian") {
            if (opts.empty()) {
                throw Error(keel::format("{}: specify a window length after the '{}' method", fn, m.as_ref()),
                            0, 0, fn, "", "numkit:fillmissing:windowInput");
            }
            parseWinHalfSpans(opts[0], fn, hb, hf, hbSpan, hfSpan, winTwoElem);
            i = 1u;
        } else if (m.as_ref() == "knn") {
            if (!opts.empty() && opts[0].isNumeric()) {
                const Value &kv = opts[0];
                const keel::f64 kd = (kv.numel() == 1u && !kv.isComplex()) ? kv.toScalar() : -1.0;
                if (!(kd >= 1.0) || keel::floor(kd) != kd || !keel::is_finite(kd)) {
                    throw Error("fillmissing: number of nearest neighbors k must be a positive integer scalar",
                                0, 0, fn, "", "numkit:fillmissing:invalidK");
                }
                knnK = keel::as<keel::usize>(kd);
                i = 1u;
            }
        }
    } else {
        throw Error("fillmissing: fill method must be a string or function handle",
                    0, 0, fn, "", "numkit:fillmissing:methodInvalid");
    }

    keel::i32 dim = 0;
    if (i < opts.size() && !opts[i].isText() && (opts[i].isNumeric() || opts[i].isLogical())) {
        const Value &dv = opts[i];
        const keel::f64 dd = (dv.numel() == 1u && !dv.isComplex()) ? dv.toScalar() : 0.0;
        if (keel::floor(dd) != dd || !(dd >= 1.0) || !keel::is_finite(dd)) {
            throw Error("fillmissing: dimension must be a positive integer scalar",
                        0, 0, fn, "", "numkit:fillmissing:dimensionInvalid");
        }
        dim = keel::as<keel::i32>(dd);
        ++i;
    }

    if ((opts.size() - i) % 2u != 0u) {
        throw Error("fillmissing: each parameter name needs a value "
                    "(unmatched value in the name-value list)",
                    0, 0, fn, "", "numkit:fillmissing:nameValuePairs");
    }

    static constexpr keel::StringRef kFmNv[] = {
        "endvalues", "datavariables", "replacevalues", "samplepoints",
        "missinglocations", "maxgap", "distance"};
    const Value *endRaw = nullptr;
    keel::i32 endMode = 0;
    const Value *missingLocations = nullptr;
    const Value *samplePointsRaw = nullptr;
    keel::f64 maxGap = keel::Limits<keel::f64>::infinity();
    bool hasMaxGap = false;
    keel::i32 knnDistMode = 0;
    const Value *distFnVal = nullptr;

    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kFmNv), fn, "numkit:fillmissing:nameValueNames",
        [&](keel::usize idx, const Value &v) {
            const keel::StringRef name = kFmNv[idx];
            auto rejectKnn = [&](const char *optName) {
                if (m.as_ref() == "knn") {
                    throw Error(keel::format("{}: '{}' is not supported for the 'knn' method", fn, optName),
                                0, 0, fn, "", "numkit:fillmissing:unsupportedNVPair");
                }
            };
            if (name == "endvalues") {
                rejectKnn("EndValues");
                if (v.isText()) {
                    static constexpr keel::StringRef kEndModes[] = {
                        "extrap", "previous", "next", "nearest", "none"};
                    const keel::i32 eh = argcheck::matchStringChoice(
                        v, keel::ArrayRef<keel::StringRef>(kEndModes));
                    if (eh < 0) {
                        throw Error("fillmissing: 'EndValues' must be 'extrap', 'previous', "
                                    "'next', 'nearest', 'none', or a numeric constant",
                                    0, 0, fn, "", "numkit:fillmissing:endValuesInvalid");
                    }
                    endMode = (eh == 0) ? 0 : (eh == 4) ? 1 : (eh == 3) ? 2 : (eh == 1) ? 3 : 4;
                } else {
                    endMode = 5;
                    endRaw = &v;
                }
            } else if (name == "missinglocations") {
                if (!v.isLogical() || v.numel() != a.numel() || v.dims().dim(0) != a.dims().dim(0)) {
                    throw Error("fillmissing: 'MissingLocations' must be a logical array the same size as the input",
                                0, 0, fn, "", "numkit:fillmissing:badMissingLocations");
                }
                missingLocations = &v;
            } else if (name == "samplepoints") {
                rejectKnn("SamplePoints");
                samplePointsRaw = &v;
            } else if (name == "maxgap") {
                rejectKnn("MaxGap");
                const keel::f64 mg = (v.isNumeric() && !v.isComplex() && v.numel() == 1u)
                                         ? v.toScalar() : keel::Limits<keel::f64>::quiet_nan();
                if (keel::is_nan(mg) || !(mg > 0.0)) {
                    throw Error("fillmissing: 'MaxGap' must be a positive real scalar",
                                0, 0, fn, "", "numkit:fillmissing:maxGapInvalid");
                }
                maxGap = mg;
                hasMaxGap = true;
            } else if (name == "distance") {
                if (m.as_ref() != "knn") {
                    throw Error("fillmissing: 'Distance' is supported only for the 'knn' method",
                                0, 0, fn, "", "numkit:fillmissing:distanceNonKNNMethod");
                }
                if (v.isText()) {
                    static constexpr keel::StringRef kDist[] = {"euclidean", "seuclidean"};
                    const keel::i32 dh = argcheck::matchStringChoice(v, keel::ArrayRef<keel::StringRef>(kDist));
                    if (dh < 0) {
                        throw Error("fillmissing: 'Distance' must be 'euclidean', 'seuclidean', or a function handle",
                                    0, 0, fn, "", "numkit:fillmissing:invalidDistance");
                    }
                    knnDistMode = dh;
                    distFnVal = nullptr;
                } else if (v.isFuncHandle()) {
                    knnDistMode = 2;
                    distFnVal = &v;
                } else {
                    throw Error("fillmissing: 'Distance' must be 'euclidean', 'seuclidean', or a function handle",
                                0, 0, fn, "", "numkit:fillmissing:invalidDistance");
                }
            } else {
                throw Error(keel::format("{}: '{}' is supported only for table inputs", fn, name),
                            0, 0, fn, "", "numkit:fillmissing:tableOnly");
            }
        });

    if (missingLocations && hasMaxGap) {
        throw Error("fillmissing: 'MaxGap' and 'MissingLocations' cannot be specified together",
                    0, 0, fn, "", "numkit:fillmissing:maxGapMissingLocations");
    }

    if (dim == 0) {
        dim = (a.dims().ndim() >= 2 && a.dims().dim(0) == 1u && a.dims().dim(1) > 1u) ? 2 : 1;
    }
    const keel::usize r = a.dims().dim(0);
    const keel::usize c = (a.dims().ndim() >= 2) ? a.dims().dim(1) : 1u;
    const bool along2 = (dim == 2 && a.dims().ndim() >= 2);
    const keel::usize runLen = along2 ? c : r;
    const keel::usize nRuns = along2 ? r : c;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> samplePoints(scratch.allocator());
    if (samplePointsRaw) {
        samplePoints = validateSamplePts(
            *samplePointsRaw, runLen, a.numel() == 0u, false, fn, scratch.allocator());
    }

    const bool isComplex = (at == ValueType::COMPLEX);
    const bool outComplex = isComplex ||
                            (constRaw && constRaw->isComplex()) ||
                            (endRaw && endRaw->isComplex());
    keel::Array<keel::f64> constRe(scratch.allocator()), constIm(scratch.allocator());
    if (constRaw) {
        parseConstants(*constRaw, nRuns, fn, "", constRe,
                       outComplex ? &constIm : nullptr, scratch.allocator());
    }
    keel::Array<keel::f64> endRe(scratch.allocator()), endIm(scratch.allocator());
    if (endRaw) {
        parseConstants(*endRaw, nRuns, fn, "Extrap", endRe,
                       outComplex ? &endIm : nullptr, scratch.allocator());
    }

    const bool floaty = (at == ValueType::DOUBLE || at == ValueType::SINGLE || at == ValueType::COMPLEX);
    if (m.as_ref() == "knn" && !floaty && !distFnVal) {
        throw Error("fillmissing: built-in 'knn' distances require floating-point input",
                    0, 0, fn, "", "numkit:fillmissing:distanceNonFloatsNotSupported");
    }
    if (outs.empty()) return;

    const bool wantFilled = (outs.size() > 1u);
    if (!floaty || a.numel() == 0u) {
        outs[0] = a;
        if (wantFilled) {
            Value f = Value::matrix(r, c, ValueType::LOGICAL, mr);
            keel::fill_n(f.logicalDataMut(), f.numel(), keel::u8{0});
            outs[1] = keel::move(f);
        }
        return;
    }

    const keel::usize nA = a.numel();
    keel::Array<keel::u8> missMap(nA, keel::u8{0}, scratch.allocator());
    extractMissingMask(a, missingLocations, missMap.as_mut_ref());

    keel::Array<keel::f64> inRe(nA, scratch.allocator());
    keel::Array<keel::f64> inIm(outComplex ? nA : keel::usize{0}, 0.0, scratch.allocator());
    if (isComplex) {
        keel::vmath::unpack_complex(a.complexData(), inRe.data(), inIm.data(), nA);
    } else {
        inRe = a.toDoubleArray(scratch.allocator());
    }

    keel::Array<keel::f64> outRe(nA, scratch.allocator());
    keel::Array<keel::f64> outIm(outComplex ? nA : keel::usize{0}, 0.0, scratch.allocator());
    Value filledMap = wantFilled ? Value::matrix(r, c, ValueType::LOGICAL, mr) : Value();
    keel::MutArrayRef<keel::u8> filledRef =
        wantFilled ? keel::MutArrayRef<keel::u8>(filledMap.logicalDataMut(), filledMap.numel()) : keel::MutArrayRef<keel::u8>{};

    if (m.as_ref() == "knn") {
        if (dim > 2) {
            keel::mem_copy(outRe.data(), inRe.data(), nA * sizeof(keel::f64));
            if (isComplex) keel::mem_copy(outIm.data(), inIm.data(), nA * sizeof(keel::f64));
            if (wantFilled) keel::fill_n(filledRef.data(), nA, keel::u8{0});
        } else {
            const keel::usize featN = along2 ? r : c;
            auto customDist = [&](keel::ArrayRef<keel::f64> pairRe,
                                  keel::ArrayRef<keel::f64> pairIm,
                                  keel::ArrayRef<keel::u8> pairMiss) -> keel::f64 {
                Value x2 = outComplex ? Value::complexMatrixUninit(2u, featN, mr)
                                      : Value::matrixUninit(2u, featN, ValueType::DOUBLE, mr);
                if (outComplex) {
                    if (isComplex) {
                        keel::vmath::pack_complex(pairRe.data(), pairIm.data(), x2.complexDataMut(), 2u * featN);
                    } else {
                        keel::vmath::pack_complex_real(pairRe.data(), x2.complexDataMut(), 2u * featN);
                    }
                } else {
                    keel::mem_copy(x2.doubleDataMut(), pairRe.data(), 2u * featN * sizeof(keel::f64));
                }
                Value m2 = Value::matrixUninit(2u, featN, ValueType::LOGICAL, mr);
                keel::mem_copy(m2.logicalDataMut(), pairMiss.data(), 2u * featN);
                Value fargs[2] = {keel::move(x2), keel::move(m2)};
                Value dv = detail::invokeCallbackScalar(
                    ctx, *distFnVal, keel::ArrayRef<Value>(fargs, 2u), fn, mr);
                if (!dv.isNumeric() || dv.isComplex() || dv.numel() != 1u) {
                    throw Error("fillmissing: custom distance function must return a real scalar",
                                0, 0, fn, "", "numkit:fillmissing:invalidCustomDistance");
                }
                return dv.toScalar();
            };
            keel::FunctionRef<keel::f64(keel::ArrayRef<keel::f64>,
                                        keel::ArrayRef<keel::f64>,
                                        keel::ArrayRef<keel::u8>)> distCb;
            if (distFnVal) distCb = customDist;
            (void)stem::stats::fillmissing_knn_run(
                inRe.as_ref(), inIm.as_ref(), isComplex, r, c, along2, knnK, knnDistMode,
                distCb, outRe.as_mut_ref(), outIm.as_mut_ref(),
                missMap.as_ref(), filledRef, scratch.allocator());
        }
    } else {
        auto customFill = [&](keel::ArrayRef<keel::f64> xsRe, keel::ArrayRef<keel::f64> xsIm,
                              keel::ArrayRef<keel::f64> ts, keel::ArrayRef<keel::f64> tq,
                              keel::Array<keel::f64> &yRe, keel::Array<keel::f64> &yIm) -> bool {
            Value xsV = outComplex ? Value::complexMatrixUninit(xsRe.size(), 1u, mr)
                                   : Value::fromCol<keel::f64>(xsRe, mr);
            if (outComplex && !xsRe.empty()) {
                if (isComplex) keel::vmath::pack_complex(xsRe.data(), xsIm.data(), xsV.complexDataMut(), xsRe.size());
                else keel::vmath::pack_complex_real(xsRe.data(), xsV.complexDataMut(), xsRe.size());
            }
            Value fargs[3] = {keel::move(xsV), Value::fromCol<keel::f64>(ts, mr), Value::fromCol<keel::f64>(tq, mr)};
            Value ytmp = detail::invokeCallbackScalar(
                ctx, method, keel::ArrayRef<Value>(fargs, 3u), fn, mr);
            if (!(ytmp.numel() == 1u || (ytmp.dims().isVector() && ytmp.numel() == tq.size()))) {
                throw Error("fillmissing: function handle output must be a scalar or a vector matching the gap length",
                            0, 0, fn, "", "numkit:fillmissing:functionHandleInvalidOutputSize");
            }
            if (ytmp.isComplex()) {
                keel::ArenaTemp cbScratch = keel::get_scratch(mr);
                const auto cv = ytmp.viewComplex(cbScratch);
                yRe.resize(cv.size());
                yIm.resize(cv.size());
                keel::vmath::unpack_complex(cv.data(), yRe.data(), yIm.data(), cv.size());
            } else {
                yRe = ytmp.toDoubleArray(scratch.allocator());
                yIm.clear();
            }
            return true;
        };
        auto shapeInterp = [&](keel::i32 code, keel::ArrayRef<keel::f64> xg,
                               keel::ArrayRef<keel::f64> yg, keel::ArrayRef<keel::f64> xq,
                               keel::Array<keel::f64> &yq) -> bool {
            Value xgV = Value::fromCol<keel::f64>(xg, mr), ygV = Value::fromCol<keel::f64>(yg, mr);
            Value xqV = Value::fromCol<keel::f64>(xq, mr);
            Value yqV = (code == 6) ? numkit::builtin::spline(xgV, ygV, xqV, mr)
                      : (code == 7) ? numkit::builtin::pchip(xgV, ygV, xqV, mr)
                                    : numkit::builtin::makima(xgV, ygV, xqV, mr);
            yq = yqV.toDoubleArray(scratch.allocator());
            return true;
        };
        keel::FunctionRef<bool(keel::ArrayRef<keel::f64>, keel::ArrayRef<keel::f64>,
                               keel::ArrayRef<keel::f64>, keel::ArrayRef<keel::f64>,
                               keel::Array<keel::f64> &, keel::Array<keel::f64> &)> customCb;
        if (isFnHandle) customCb = customFill;
        (void)stem::stats::fillmissing_series_run(
            inRe.as_ref(), inIm.as_ref(), outComplex, r, c, along2, missMap.as_ref(),
            methodCode, constRe.as_ref(), constIm.as_ref(),
            endMode, endRe.as_ref(), endIm.as_ref(),
            samplePoints.as_ref(), maxGap, hb, hf, hbSpan, hfSpan, winTwoElem,
            fhTwoElem, fhA, fhB, customCb, shapeInterp,
            outRe.as_mut_ref(), outIm.as_mut_ref(), filledRef, scratch.allocator());
    }

    const bool single = (at == ValueType::SINGLE) && !outComplex;
    Value B = outComplex ? Value::complexMatrixUninit(r, c, mr)
            : single     ? Value::matrixUninit(r, c, ValueType::SINGLE, mr)
                         : Value::matrixUninit(r, c, ValueType::DOUBLE, mr);
    if (outComplex) {
        keel::vmath::pack_complex(outRe.data(), outIm.data(), B.complexDataMut(), nA);
    } else if (single) {
        keel::vmath::convert<keel::f64, keel::f32>(outRe.data(), B.singleDataMut(), nA);
    } else {
        keel::mem_copy(B.doubleDataMut(), outRe.data(), nA * sizeof(keel::f64));
    }

    outs[0] = keel::move(B);
    if (wantFilled) outs[1] = keel::move(filledMap);
}

Value fillmissing(const Value &a, const Value &method, keel::ArrayRef<Value> opts,
                  PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    fillmissing(a, method, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void rmmissing(const Value &a, keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const ValueType t = a.type();
    if (!(a.isNumeric() || a.isLogical() || t == ValueType::CHAR)) {
        throw Error(keel::format("rmmissing: unsupported input type {} "
                                 "(string and cell inputs are not supported in this revision)",
                                 mtypeName(t)),
                    0, 0, "rmmissing", "", "numkit:rmmissing:typeUnsupported");
    }
    if (a.dims().ndim() > 2) {
        throw Error("rmmissing: N-D arrays are not supported",
                    0, 0, "rmmissing", "", "numkit:rmmissing:ndArrays");
    }

    keel::i32 dim = 0;
    keel::i64 minNum = 1;
    keel::usize i = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        const Value &dv = opts[0];
        const keel::f64 dd = (dv.isNumeric() && !dv.isComplex() && dv.numel() == 1u)
                                 ? dv.toScalar()
                                 : 0.0;
        if (keel::floor(dd) != dd || dd < 1.0 || dd > 2.0) {
            throw Error("rmmissing: dimension must be 1 or 2",
                        0, 0, "rmmissing", "", "numkit:rmmissing:badDim");
        }
        dim = keel::as<keel::i32>(dd);
        i = 1u;
    }

    static constexpr keel::StringRef kRmNv[] = {"minnummissing", "datavariables"};
    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kRmNv), "rmmissing", "numkit:rmmissing:badParam",
        [&](keel::usize idx, const Value &v) {
            if (idx == 0u) {
                const keel::f64 mo = (v.isNumeric() && !v.isComplex() && v.numel() == 1u)
                                         ? v.toScalar()
                                         : -1.0;
                if (!(mo >= 0.0) || keel::floor(mo) != mo) {
                    throw Error("rmmissing: MinNumMissing must be a nonnegative integer scalar",
                                0, 0, "rmmissing", "", "numkit:rmmissing:badMinNum");
                }
                minNum = keel::as<keel::i64>(mo);
            } else {
                throw Error("rmmissing: 'DataVariables' is supported only for table inputs",
                            0, 0, "rmmissing", "", "numkit:rmmissing:dataVariables");
            }
        });

    if (outs.empty()) return;

    const bool floaty = (t == ValueType::DOUBLE || t == ValueType::SINGLE || t == ValueType::COMPLEX);
    const keel::usize r = a.dims().dim(0);
    const keel::usize c = (a.dims().ndim() >= 2) ? a.dims().dim(1) : 1u;
    const bool isVec = (a.dims().isVector() || a.isScalar());

    if (!floaty) {
        outs[0] = a;
        if (outs.size() > 1u) {
            Value ind = isVec
                ? ((r == 1u || a.isScalar())
                       ? Value::matrix(1u, a.numel(), ValueType::LOGICAL, mr)
                       : Value::matrix(a.numel(), 1u, ValueType::LOGICAL, mr))
                : ((dim == 2) ? Value::matrix(1u, c, ValueType::LOGICAL, mr)
                              : Value::matrix(r, 1u, ValueType::LOGICAL, mr));
            keel::fill_n(ind.logicalDataMut(), ind.numel(), keel::u8{0});
            outs[1] = keel::move(ind);
        }
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> miss(a.numel(), keel::u8{0}, scratch.allocator());
    extractMissingMask(a, nullptr, miss.as_mut_ref());

    const keel::usize thresh = keel::as<keel::usize>(keel::max<keel::i64>(minNum, 1));
    Value B, ind;
    if (isVec) {
        const keel::usize n = a.numel();
        keel::Array<keel::u8> keepMask(n, scratch.allocator());
        keel::transform(miss.as_ref(), [](keel::u8 v) -> keel::u8 {
            return v ? keel::u8{0} : keel::u8{1};
        }, keepMask.as_mut_ref());
        B = a.logicalIndex(keepMask.data(), n, mr);
        if (r == 1u && B.isEmpty()) {
            B = Value::matrix(1u, 0u, t, mr);
        }
        const bool colOrient = (r != 1u);
        ind = colOrient ? Value::matrix(n, 1u, ValueType::LOGICAL, mr)
                        : Value::matrix(1u, n, ValueType::LOGICAL, mr);
        if (n > 0u) keel::mem_copy(ind.logicalDataMut(), miss.data(), n);
    } else {
        const bool byRow = (dim != 2);
        const keel::usize nOut = byRow ? r : c;
        keel::Array<keel::usize> cnt(nOut, 0u, scratch.allocator());
        ops::forEachSliceAlongDim<keel::u8>(
            Dims(r, c), byRow ? 2 : 1, miss.as_ref(),
            [&](keel::usize sliceIdx, keel::ArrayRef<keel::u8> slice) {
                cnt[sliceIdx] = keel::count_if(slice, [](keel::u8 v) { return v != 0u; });
            });
        keel::Array<keel::u8> rm(scratch.allocator());
        keel::Array<keel::usize> keepIds(scratch.allocator());
        keel::usize kept = 0u;
        buildKeptIndices(cnt.as_ref(), thresh, rm, keepIds, kept, scratch.allocator());
        B = byRow ? a.indexRows(keepIds.data(), kept, mr) : a.indexCols(keepIds.data(), kept, mr);
        ind = Value::matrix(byRow ? r : 1u, byRow ? 1u : c, ValueType::LOGICAL, mr);
        if (nOut > 0u) keel::mem_copy(ind.logicalDataMut(), rm.data(), nOut);
    }

    outs[0] = keel::move(B);
    if (outs.size() > 1u) outs[1] = keel::move(ind);
}

Value rmmissing(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    rmmissing(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value standardizeMissing(const Value &a, const Value &indicator,
                         keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) {
        argcheck::ArgParser(opts, "standardizeMissing", 3u)
            .unknownTag("badParam")
            .parse(argcheck::optCustom("DataVariables", [&](const Value &) {
                throw Error("standardizeMissing: 'DataVariables' is supported only for table inputs",
                            0, 0, "standardizeMissing", "", "numkit:standardizeMissing:tableOnly");
            }));
    }
    return numkit::builtin::standardizeMissing(a, indicator, mr);
}

Value detrend(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::requireClassSet(a, kFloatComplex, "detrend", "A");

    keel::i32 polyDeg = 1;
    bool bpLogical = false;
    keel::Array<keel::usize> bpLogIdx;
    keel::Array<keel::f64> bp;
    bool omitNan = false;
    bool continuity = true;
    const Value *samplePointsRaw = nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    keel::usize i = 0u;
    if (!opts.empty()) {
        const Value &a0 = opts[0];
        if (a0.isText()) {
            keel::String low = a0.toString();
            low.to_ascii_lower_in_place();
            const keel::StringRef lr = low.as_ref();
            if (lr.size() >= 4u && startsWithAscii("constant", lr)) {
                polyDeg = 0;
                i = 1u;
            } else if (!lr.empty() && startsWithAscii("linear", lr)) {
                polyDeg = 1;
                i = 1u;
            }
        } else if (a0.isNumeric() || a0.isLogical()) {
            const keel::f64 dv = a0.numel() == 1u ? a0.toScalar() : -1.0;
            if (a0.isComplex() || a0.numel() != 1u ||
                (!a0.isLogical() && (dv < 0.0 || keel::floor(dv) != dv))) {
                throw Error("detrend: polynomial degree must be a non-negative "
                            "integer scalar, 'constant', or 'linear'",
                            0, 0, "detrend", "", "numkit:detrend:invalidTrendInput");
            }
            polyDeg = keel::as<keel::i32>(dv);
            i = 1u;
        } else {
            throw Error("detrend: polynomial degree must be a non-negative "
                        "integer scalar, 'constant', or 'linear'",
                        0, 0, "detrend", "", "numkit:detrend:invalidTrendInput");
        }
    }

    if (i < opts.size() && !opts[i].isText()) {
        const Value &b = opts[i];
        if (b.isLogical()) {
            bpLogical = true;
            keel::Array<keel::usize> allIdx(b.numel(), scratch.allocator());
            keel::iota(allIdx.begin(), allIdx.end(), keel::usize{0});
            bpLogIdx.resize(b.numel());
            const keel::usize nBp = keel::vmath::compact_mask(
                allIdx.as_ref(), keel::ArrayRef<keel::u8>(b.logicalData(), b.numel()), bpLogIdx.as_mut_ref());
            bpLogIdx.resize(nBp);
        } else if (b.isNumeric() && !b.isComplex()) {
            bp = b.toDoubleArray(scratch.allocator());
        } else {
            throw Error("detrend: breakpoints must be a real numeric or logical vector of sample positions",
                        0, 0, "detrend", "", "numkit:detrend:breakpointsInvalid");
        }
        ++i;
    }

    if (i < opts.size() && opts[i].isText()) {
        keel::String f = opts[i].toString();
        f.to_ascii_lower_in_place();
        const keel::StringRef fr = f.as_ref();
        if (startsWithAscii("omitnan", fr) || startsWithAscii("omitmissing", fr)) {
            omitNan = true;
            ++i;
        } else if (startsWithAscii("includenan", fr) || startsWithAscii("includemissing", fr)) {
            ++i;
        }
    }

    if ((opts.size() - i) % 2u != 0u) {
        throw Error("detrend: each parameter name needs a value (unmatched name in the name-value list)",
                    0, 0, "detrend", "", "numkit:detrend:keyWithoutValue");
    }

    static constexpr keel::StringRef kDtNv[] = {
        "continuous", "samplepoints", "datavariables", "replacevalues"};
    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kDtNv), "detrend", "numkit:detrend:parseFlags",
        [&](keel::usize idx, const Value &v) {
            if (idx == 0u) {
                continuity = !((v.isLogical() || v.isNumeric()) && v.numel() == 1u && v.toScalar() == 0.0);
            } else if (idx == 1u) {
                samplePointsRaw = &v;
            } else {
                throw Error(keel::format("detrend: '{}' is supported only for table inputs", kDtNv[idx]),
                            0, 0, "detrend", "", "numkit:detrend:tableOnly");
            }
        });

    const Dims &d = a.dims();
    const bool isRow = (d.ndim() == 2 && d.dim(0) == 1u);
    const keel::usize nLen = isRow ? a.numel() : d.dim(0);
    const keel::usize nCols = isRow ? 1u : (a.numel() / keel::max<keel::usize>(nLen, 1u));
    const bool single = (a.type() == ValueType::SINGLE), complex = (a.type() == ValueType::COMPLEX);

    keel::Array<keel::f64> sVec(nLen, scratch.allocator());
    keel::f64 minS = 1.0;
    if (samplePointsRaw) {
        keel::Array<keel::f64> sp = validateSamplePts(
            *samplePointsRaw, nLen, a.isEmpty(), true, "detrend", scratch.allocator());
        minS = sp.empty() ? 0.0 : sp[0];
        keel::transform(sp.as_ref(), [minS](keel::f64 v) { return v - minS; }, sVec.as_mut_ref());
    } else {
        keel::iota(sVec.begin(), sVec.end(), 0.0);
    }

    keel::Array<keel::f64> rawKnots(scratch.allocator());
    if (bpLogical) {
        const keel::usize keepCount = keel::lower_bound(bpLogIdx.as_ref(), nLen);
        rawKnots.resize(keepCount);
        keel::vmath::gather(sVec.as_ref(), bpLogIdx.as_ref().slice(0u, keepCount), rawKnots.as_mut_ref());
    } else if (!bp.empty()) {
        rawKnots.resize(bp.size());
        keel::transform(bp.as_ref(), [minS](keel::f64 v) { return v - minS; }, rawKnots.as_mut_ref());
    }
    const bool hasExplicitBp = bpLogical || !bp.empty();

    Value out = Value::forDims(d, complex ? ValueType::COMPLEX : single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (a.numel() == 0u) return out;

    const Dims runDims(isRow ? 1u : nLen, isRow ? nLen : nCols);
    auto runDetrend = [&](keel::ArrayRef<keel::f64> srcRe, keel::MutArrayRef<keel::f64> dstRe) {
        ops::transformSlicesAlongDim<keel::f64, keel::f64>(
            runDims, isRow ? 2 : 1, nLen, srcRe, dstRe,
            [&](keel::usize, keel::ArrayRef<keel::f64> inSlice, keel::MutArrayRef<keel::f64> outSlice) {
                (void)stem::stats::detrend_1d(inSlice, sVec.as_ref(), polyDeg, rawKnots.as_ref(),
                                              hasExplicitBp, omitNan, continuity, outSlice, scratch.allocator());
            });
    };

    if (complex) {
        const keel::usize total = a.numel();
        keel::Array<keel::f64> inRe(total, scratch.allocator()), inIm(total, scratch.allocator());
        keel::Array<keel::f64> outRe(total, scratch.allocator()), outIm(total, scratch.allocator());
        keel::vmath::unpack_complex(a.complexData(), inRe.data(), inIm.data(), total);
        runDetrend(inRe.as_ref(), outRe.as_mut_ref());
        runDetrend(inIm.as_ref(), outIm.as_mut_ref());
        keel::vmath::pack_complex(outRe.data(), outIm.data(), out.complexDataMut(), total);
    } else if (single) {
        const keel::usize total = a.numel();
        keel::Array<keel::f64> outRe(total, scratch.allocator());
        runDetrend(a.viewDouble(scratch), outRe.as_mut_ref());
        keel::vmath::convert<keel::f64, keel::f32>(outRe.data(), out.singleDataMut(), total);
    } else {
        runDetrend(a.viewDouble(scratch), out.asMutArrayRef<keel::f64>());
    }
    return out;
}

} // namespace numkit::stats
