// cleaning_outliers.cpp — Outlier detection, removal, and replacement (isoutlier, rmoutliers, filloutliers).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/value/coercions.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

inline constexpr argcheck::ClassMask kFloatReal =
    argcheck::classMaskOf(argcheck::ClsDbl) | argcheck::classMaskOf(argcheck::ClsSgl);

struct OutlierPlan {
    keel::String method = keel::String::from("median");
    keel::i64 hb = 0;
    keel::i64 hf = 0;
    bool winTwoElem = false;
    keel::f64 hbSpan = 0.0;
    keel::f64 hfSpan = 0.0;
    bool haveTf = false;
    keel::f64 tf = 0.0;
    keel::f64 loP = 0.0;
    keel::f64 hiP = 100.0;
    keel::i64 maxOut = -1;
    keel::i64 minNum = 1;
    keel::i32 dim = 0;
    const Value *samplePointsRaw = nullptr;
    const Value *outlierLocations = nullptr;
    keel::Array<keel::f64> samplePoints;
};

struct OutlierResult {
    Value tf;
    Value lo;
    Value hi;
    Value center;
};

struct SliceStats {
    keel::Array<keel::u8> mask;
    keel::f64 center = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 lo = -keel::Limits<keel::f64>::infinity();
    keel::f64 hi = keel::Limits<keel::f64>::infinity();
};

void parseWindowHalfSpans(const Value &wl, const char *fn, keel::i64 &hb, keel::i64 &hf,
                          keel::f64 &hbSpan, keel::f64 &hfSpan, bool &twoElem)
{
    auto bad = [&]() {
        throw Error(keel::format("{}: window length must be a positive "
                                 "scalar or a 2-element nonnegative [back forward] "
                                 "vector of finite values", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidWindow", fn));
    };
    const bool numeric = wl.isNumeric() && !wl.isComplex();
    if (!(numeric || wl.isLogical())) bad();

    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> wv = wl.viewDouble(scratch);
    if (wv.size() == 1u) {
        const keel::f64 k = wv[0];
        if (!(k > 0.0) || !keel::is_finite(k)) bad();
        const keel::i64 ki = keel::as<keel::i64>(k);
        if (ki % 2 == 1) {
            hb = hf = (ki - 1) / 2;
        } else {
            hb = ki / 2;
            hf = ki / 2 - 1;
        }
        hbSpan = 0.5 * k;
        hfSpan = 0.5 * k;
        twoElem = false;
    } else if (wv.size() == 2u) {
        const keel::f64 b = wv[0];
        const keel::f64 f = wv[1];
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

keel::Array<keel::f64> validateSamplePoints(const Value &sp, keel::usize expectedLen,
                                            bool arrayIsEmpty, const char *fn,
                                            keel::Allocator *mr)
{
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

OutlierPlan parseOutlierPlan(const Value &a, keel::ArrayRef<Value> opts, bool forRm)
{
    static constexpr keel::StringRef kMethods[] = {
        "median", "mean", "quartiles", "grubbs", "gesd",
        "movmedian", "movmean", "percentiles"};
    static constexpr keel::StringRef kNvRm[] = {
        "samplepoints", "datavariables", "thresholdfactor",
        "outlierlocations", "maxnumoutliers", "minnumoutliers"};
    static constexpr keel::StringRef kNvIso[] = {
        "samplepoints", "datavariables", "thresholdfactor",
        "maxnumoutliers", "outputformat"};
    static constexpr keel::StringRef kAllRm[] = {
        "median", "mean", "quartiles", "grubbs", "gesd",
        "movmedian", "movmean", "percentiles",
        "samplepoints", "datavariables", "thresholdfactor",
        "outlierlocations", "maxnumoutliers", "minnumoutliers"};
    static constexpr keel::StringRef kAllIso[] = {
        "median", "mean", "quartiles", "grubbs", "gesd",
        "movmedian", "movmean", "percentiles",
        "samplepoints", "datavariables", "thresholdfactor",
        "maxnumoutliers", "outputformat"};

    const keel::ArrayRef<keel::StringRef> nvNames =
        forRm ? keel::ArrayRef<keel::StringRef>(kNvRm)
              : keel::ArrayRef<keel::StringRef>(kNvIso);
    const keel::ArrayRef<keel::StringRef> allNames =
        forRm ? keel::ArrayRef<keel::StringRef>(kAllRm)
              : keel::ArrayRef<keel::StringRef>(kAllIso);

    OutlierPlan p;
    keel::usize i = 0u;
    if (!opts.empty() && opts[0].isText()) {
        const keel::i32 hit = argcheck::matchStringChoice(opts[0], allNames);
        if (hit < 0) {
            keel::String s0 = opts[0].toString();
            throw Error(keel::format("isoutlier: unrecognized method or parameter name '{}' "
                                     "(expected median, mean, quartiles, grubbs, gesd, "
                                     "movmedian, movmean, or percentiles)", s0.as_ref()),
                        0, 0, "isoutlier", "", "numkit:isoutlier:badMethod");
        }
        const keel::StringRef m = allNames[keel::as<keel::usize>(hit)];
        if (m == "movmedian" || m == "movmean") {
            p.method.assign(m);
            if (opts.size() < 2u) {
                throw Error(keel::format("isoutlier: specify a window length after '{}'", m),
                            0, 0, "isoutlier", "", "numkit:isoutlier:missingWindow");
            }
            parseWindowHalfSpans(opts[1], "isoutlier", p.hb, p.hf,
                                 p.hbSpan, p.hfSpan, p.winTwoElem);
            i = 2u;
        } else if (m == "percentiles") {
            p.method.assign("percentiles");
            if (opts.size() < 2u) {
                throw Error("isoutlier: 'Percentiles' requires a 2-element numeric row vector",
                            0, 0, "isoutlier", "", "numkit:isoutlier:badPercentiles");
            }
            const Value &lu = opts[1];
            const bool row2 = lu.isNumeric() && !lu.isComplex() &&
                              lu.dims().ndim() <= 2 && lu.dims().dim(0) == 1u &&
                              lu.dims().dim(1) == 2u;
            keel::ArenaTemp scratch = keel::get_scratch();
            keel::f64 lo = 0.0;
            keel::f64 hi = 0.0;
            if (row2) {
                const auto luv = lu.viewDouble(scratch);
                lo = luv[0];
                hi = luv[1];
            }
            if (!row2 || keel::is_nan(lo) || keel::is_nan(hi) ||
                lo < 0.0 || lo > 100.0 || hi < 0.0 || hi > 100.0 || lo > hi) {
                throw Error("isoutlier: 'Percentiles' value must be a sorted "
                            "2-element numeric row vector with entries in [0, 100]",
                            0, 0, "isoutlier", "", "numkit:isoutlier:badPercentiles");
            }
            p.loP = lo;
            p.hiP = hi;
            i = 2u;
        } else if (keel::as<keel::usize>(hit) < keel::ArrayRef<keel::StringRef>(kMethods).size()) {
            p.method.assign(m);
            i = 1u;
        }
    }

    if (i < opts.size() && !opts[i].isText()) {
        const Value &dv = opts[i];
        const keel::f64 dd = (dv.isNumeric() && !dv.isComplex() && dv.numel() == 1u)
                                 ? dv.toScalar()
                                 : -1.0;
        if (!(dd >= 1.0) || keel::floor(dd) != dd) {
            throw Error("isoutlier: dim must be a positive integer scalar",
                        0, 0, "isoutlier", "", "numkit:isoutlier:badDim");
        }
        p.dim = keel::as<keel::i32>(dd);
        if (p.dim > 2 && a.dims().ndim() > 2) {
            throw Error("isoutlier: reducing beyond dimension 2 is not "
                        "supported for N-D arrays in this revision",
                        0, 0, "isoutlier", "", "numkit:isoutlier:dimND");
        }
        ++i;
    }

    argcheck::forEachNvPair(
        opts, i, nvNames, "isoutlier", "numkit:isoutlier:badParam",
        [&](keel::usize idx, const Value &v) {
            const keel::StringRef name = nvNames[idx];
            if (name == "thresholdfactor") {
                if (p.method.as_ref() == "percentiles") {
                    throw Error("isoutlier: 'ThresholdFactor' is not supported "
                                "with the 'percentiles' method",
                                0, 0, "isoutlier", "", "numkit:isoutlier:unsupportedThreshold");
                }
                if (!v.isNumeric() || v.isComplex() || v.numel() != 1u) {
                    throw Error("isoutlier: ThresholdFactor must be a real numeric scalar",
                                0, 0, "isoutlier", "", "numkit:isoutlier:tfScalar");
                }
                const keel::f64 tfv = v.toScalar();
                if (keel::is_nan(tfv)) {
                    throw Error("isoutlier: ThresholdFactor must not be NaN",
                                0, 0, "isoutlier", "", "numkit:isoutlier:tfNaN");
                }
                if (tfv < 0.0) {
                    throw Error(keel::format("isoutlier: ThresholdFactor must be nonnegative (got {})", tfv),
                                0, 0, "isoutlier", "", "numkit:isoutlier:tfNonneg");
                }
                p.tf = tfv;
                p.haveTf = true;
            } else if (name == "maxnumoutliers") {
                const keel::f64 mo = (v.isNumeric() && !v.isComplex() && v.numel() == 1u)
                                         ? v.toScalar()
                                         : -1.0;
                if (!(mo >= 1.0) || keel::floor(mo) != mo) {
                    throw Error("isoutlier: MaxNumOutliers must be a positive integer scalar",
                                0, 0, "isoutlier", "", "numkit:isoutlier:badMaxNum");
                }
                p.maxOut = keel::as<keel::i64>(mo);
            } else if (name == "minnumoutliers") {
                const keel::f64 mo = (v.isNumeric() && !v.isComplex() && v.numel() == 1u)
                                         ? v.toScalar()
                                         : -1.0;
                if (!(mo >= 0.0) || keel::floor(mo) != mo) {
                    throw Error("rmoutliers: MinNumOutliers must be a nonnegative integer scalar",
                                0, 0, "rmoutliers", "", "numkit:rmoutliers:badMinNum");
                }
                p.minNum = keel::as<keel::i64>(mo);
            } else if (name == "outlierlocations") {
                p.outlierLocations = &v;
            } else if (name == "samplepoints") {
                p.samplePointsRaw = &v;
            } else if (name == "datavariables") {
                throw Error("isoutlier: 'DataVariables' is supported only for table inputs",
                            0, 0, "isoutlier", "", "numkit:isoutlier:dataVariables");
            } else if (name == "outputformat") {
                throw Error("isoutlier: 'OutputFormat' is supported only for table inputs",
                            0, 0, "isoutlier", "", "numkit:isoutlier:outputFormat");
            }
        });

    const keel::StringRef mref = p.method.as_ref();
    if (!p.haveTf) {
        if (mref == "quartiles") p.tf = 1.5;
        else if (mref == "grubbs" || mref == "gesd") p.tf = 0.05;
        else p.tf = 3.0;
    } else if (mref == "grubbs" || mref == "gesd") {
        if (p.tf > 1.0) {
            throw Error(keel::format("isoutlier: 'ThresholdFactor' value must be between "
                                     "0 and 1 when the method is '{}'", mref),
                        0, 0, "isoutlier", "", "numkit:isoutlier:alphaRange");
        }
    }
    if (p.maxOut >= 0) {
        if (mref != "gesd") {
            throw Error("isoutlier: 'MaxNumOutliers' is supported only for the 'gesd' method",
                        0, 0, "isoutlier", "", "numkit:isoutlier:maxNumGesdOnly");
        }
        const keel::i32 effDim = (p.dim > 0) ? p.dim : numkit::defaultWorkingDim(a.dims());
        const keel::usize dlen = a.dims().dim(effDim - 1);
        if (keel::as<keel::usize>(p.maxOut) > dlen) {
            throw Error("isoutlier: MaxNumOutliers must not exceed the length of the operating dimension",
                        0, 0, "isoutlier", "", "numkit:isoutlier:maxNumTooLarge");
        }
    }
    return p;
}

SliceStats detectSlice(keel::ArrayRef<keel::f64> x, keel::StringRef method,
                       keel::f64 tf, keel::i64 hb, keel::i64 hf, keel::f64 loP, keel::f64 hiP,
                       keel::i64 maxOut, keel::Array<keel::f64> *movCenter,
                       keel::Array<keel::f64> *movLo, keel::Array<keel::f64> *movHi,
                       keel::Allocator *mr, keel::ArrayRef<keel::f64> sp,
                       keel::f64 hbSpan, keel::f64 hfSpan, bool winTwoElem)
{
    const keel::usize n = x.size();
    SliceStats r;
    r.mask.assign(n, keel::u8{0});

    if (method == "grubbs") {
        const auto b = stem::stats::grubbs_outliers(
            x, tf, keel::MutArrayRef<keel::u8>(r.mask.data(), n), mr);
        if (b.is_ok()) {
            r.center = b->center;
            r.lo = b->lo;
            r.hi = b->hi;
        }
        return r;
    }
    if (method == "gesd") {
        const auto b = stem::stats::gesd_outliers(
            x, tf, maxOut, keel::MutArrayRef<keel::u8>(r.mask.data(), n), mr);
        if (b.is_ok()) {
            r.center = b->center;
            r.lo = b->lo;
            r.hi = b->hi;
        }
        return r;
    }
    if (method == "movmedian" || method == "movmean") {
        const bool isMed = (method == "movmedian");
        const keel::f64 nanv = keel::Limits<keel::f64>::quiet_nan();
        if (movCenter) {
            movCenter->assign(n, nanv);
            movLo->assign(n, nanv);
            movHi->assign(n, nanv);
        }
        (void)stem::stats::detect_moving_outliers_1d(
            x, isMed, tf, hb, hf, sp, hbSpan, hfSpan, winTwoElem,
            keel::MutArrayRef<keel::u8>(r.mask.data(), n),
            movCenter ? keel::MutArrayRef<keel::f64>(movCenter->data(), n) : keel::MutArrayRef<keel::f64>{},
            movLo ? keel::MutArrayRef<keel::f64>(movLo->data(), n) : keel::MutArrayRef<keel::f64>{},
            movHi ? keel::MutArrayRef<keel::f64>(movHi->data(), n) : keel::MutArrayRef<keel::f64>{},
            mr);
        return r;
    }

    stem::stats::OutlierMethod om = stem::stats::OutlierMethod::Median;
    keel::f64 factor = tf;
    if (method == "mean") {
        om = stem::stats::OutlierMethod::Mean;
    } else if (method == "quartiles") {
        om = stem::stats::OutlierMethod::Quartiles;
        factor = 0.5 * tf;
    } else if (method == "percentiles") {
        om = stem::stats::OutlierMethod::Percentiles;
    }
    const auto b = stem::stats::detect_outliers_1d(
        x, om, factor, loP, hiP, keel::MutArrayRef<keel::u8>(r.mask.data(), n), mr);
    if (b.is_ok()) {
        r.center = b->center;
        r.lo = b->lo;
        r.hi = b->hi;
    }
    return r;
}

OutlierResult executeIsOutlier(const Value &a, OutlierPlan &p, bool wantThresholds,
                               keel::Allocator *mr)
{
    keel::i32 dim = p.dim;
    if (dim == 0) {
        dim = numkit::defaultWorkingDim(a.dims());
        if (dim > 2) dim = 2;
    }
    const keel::usize r = a.dims().dim(0);
    const keel::usize cols = (a.dims().ndim() >= 2)
                                 ? a.numel() / keel::max<keel::usize>(r, 1u)
                                 : 1u;
    const bool along2 = (dim == 2 && a.dims().ndim() >= 2);
    const keel::usize runLen = along2 ? cols : r;

    if (p.samplePointsRaw) {
        p.samplePoints = validateSamplePoints(
            *p.samplePointsRaw, runLen, a.numel() == 0u, "isoutlier", mr);
    }

    OutlierResult out;
    if (a.numel() == 0u) {
        out.tf = Value::matrix(0u, 0u, ValueType::LOGICAL, mr);
        if (wantThresholds) {
            out.lo = out.hi = out.center = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        }
        return out;
    }

    Value mask = Value::matrix(r, cols, ValueType::LOGICAL, mr);
    const bool isMoving = (p.method.as_ref() == "movmedian" || p.method.as_ref() == "movmean");
    Value loM, hiM, ceM;
    keel::f64 *lod = nullptr;
    keel::f64 *hid = nullptr;
    keel::f64 *ced = nullptr;
    if (wantThresholds) {
        if (isMoving) {
            loM = Value::matrix(r, cols, ValueType::DOUBLE, mr);
            hiM = Value::matrix(r, cols, ValueType::DOUBLE, mr);
            ceM = Value::matrix(r, cols, ValueType::DOUBLE, mr);
        } else {
            const keel::usize tq = along2 ? r : cols;
            loM = Value::matrix(1u, tq, ValueType::DOUBLE, mr);
            hiM = Value::matrix(1u, tq, ValueType::DOUBLE, mr);
            ceM = Value::matrix(1u, tq, ValueType::DOUBLE, mr);
        }
        lod = loM.doubleDataMut();
        hid = hiM.doubleDataMut();
        ced = ceM.doubleDataMut();
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> aView = a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> spRef = p.samplePoints.as_ref();
    keel::Array<keel::f64> movC(scratch.allocator()), movL(scratch.allocator()), movH(scratch.allocator());
    keel::Array<keel::usize> colSeq(runLen, scratch.allocator());
    keel::iota(colSeq.begin(), colSeq.end(), keel::usize{0});

    numkit::transformSlicesAlongDim<keel::f64, keel::u8>(
        Dims(r, cols), along2 ? 2 : 1, runLen, aView, keel::MutArrayRef<keel::u8>(mask.logicalDataMut(), mask.numel()),
        [&](keel::usize k, keel::ArrayRef<keel::f64> run, keel::MutArrayRef<keel::u8> outMask) {
            SliceStats st = detectSlice(
                run, p.method.as_ref(), p.tf, p.hb, p.hf, p.loP, p.hiP, p.maxOut,
                (wantThresholds && isMoving) ? &movC : nullptr,
                (wantThresholds && isMoving) ? &movL : nullptr,
                (wantThresholds && isMoving) ? &movH : nullptr,
                mr, spRef, p.hbSpan, p.hfSpan, p.winTwoElem);
            keel::mem_copy(outMask.data(), st.mask.data(), runLen);
            if (wantThresholds && isMoving) {
                if (!along2) {
                    keel::mem_copy(lod + k * runLen, movL.data(), runLen * sizeof(keel::f64));
                    keel::mem_copy(hid + k * runLen, movH.data(), runLen * sizeof(keel::f64));
                    keel::mem_copy(ced + k * runLen, movC.data(), runLen * sizeof(keel::f64));
                } else {
                    keel::for_each(colSeq.as_ref(), [&](keel::usize j) {
                        const keel::usize lin = k + j * r;
                        lod[lin] = movL[j];
                        hid[lin] = movH[j];
                        ced[lin] = movC[j];
                    });
                }
            } else if (wantThresholds) {
                lod[k] = st.lo;
                hid[k] = st.hi;
                ced[k] = st.center;
            }
        });

    out.tf = keel::move(mask);
    out.lo = keel::move(loM);
    out.hi = keel::move(hiM);
    out.center = keel::move(ceM);
    if (wantThresholds && a.type() == ValueType::SINGLE) {
        out.lo = numkit::narrowDoubleToSingle(out.lo, mr);
        out.hi = numkit::narrowDoubleToSingle(out.hi, mr);
        out.center = numkit::narrowDoubleToSingle(out.center, mr);
    }
    return out;
}

Value buildKeptMask(keel::ArrayRef<keel::usize> cnt, keel::usize threshold,
                    keel::Array<keel::u8> &rmOut, keel::Array<keel::usize> &keepIds,
                    keel::usize &keptCount, keel::Allocator *alloc)
{
    const keel::usize len = cnt.size();
    rmOut.resize(len);
    keel::Array<keel::u8> keepBytes(len, alloc);
    keel::Array<keel::usize> allIds(len, alloc);
    keel::iota(allIds.begin(), allIds.end(), keel::usize{0});
    keel::transform(cnt, [&](keel::usize c) -> keel::u8 {
        return (c >= threshold) ? keel::u8{1} : keel::u8{0};
    }, rmOut.as_mut_ref());
    keel::transform(rmOut.as_ref(), [](keel::u8 v) -> keel::u8 {
        return v ? keel::u8{0} : keel::u8{1};
    }, keepBytes.as_mut_ref());
    keepIds.resize(len);
    keptCount = keel::vmath::compact_mask(allIds.as_ref(), keepBytes.as_ref(), keepIds.as_mut_ref());
    return Value();
}

} // namespace

void isoutlier(const Value &a, keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireClassSet(a, kFloatReal, "isoutlier", "A");
    OutlierPlan p = parseOutlierPlan(a, opts, false);
    if (p.outlierLocations) {
        throw Error("isoutlier: 'OutlierLocations' is supported only in rmoutliers",
                    0, 0, "isoutlier", "", "numkit:isoutlier:outlierLocations");
    }
    if (outs.empty()) return;
    OutlierResult r = executeIsOutlier(a, p, outs.size() > 1u, mr);
    outs[0] = keel::move(r.tf);
    if (outs.size() > 1u) outs[1] = keel::move(r.lo);
    if (outs.size() > 2u) outs[2] = keel::move(r.hi);
    if (outs.size() > 3u) outs[3] = keel::move(r.center);
}

Value isoutlier(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    isoutlier(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void rmoutliers(const Value &a, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireClassSet(a, kFloatReal, "rmoutliers", "A");
    if (a.dims().ndim() > 2) {
        throw Error("rmoutliers: N-D arrays are not supported",
                    0, 0, "rmoutliers", "", "numkit:rmoutliers:ndArrays");
    }

    OutlierPlan p = parseOutlierPlan(a, opts, true);
    const keel::usize r = a.dims().dim(0);
    const keel::usize c = (a.dims().ndim() >= 2) ? a.dims().dim(1) : 1u;
    const bool single = (a.type() == ValueType::SINGLE);
    const keel::i32 dim = (p.dim == 0) ? 1 : p.dim;

    Value map;
    OutlierResult iso;
    if (p.outlierLocations) {
        const Value *locs = p.outlierLocations;
        if (!locs->isLogical() || locs->numel() != a.numel() ||
            locs->dims().dim(0) != a.dims().dim(0)) {
            throw Error("rmoutliers: 'OutlierLocations' must be a logical "
                        "array the same size as the input",
                        0, 0, "rmoutliers", "", "numkit:rmoutliers:badOutlierLocations");
        }
        map = *locs;
        if (outs.size() > 3u) {
            const keel::usize tq = (a.dims().ndim() >= 2)
                                       ? a.numel() / keel::max<keel::usize>(r, 1u)
                                       : 1u;
            Value nanRow = Value::matrix(1u, tq, ValueType::DOUBLE, mr);
            keel::fill_n(nanRow.doubleDataMut(), nanRow.numel(),
                         keel::Limits<keel::f64>::quiet_nan());
            iso.lo = iso.hi = iso.center = nanRow;
        }
    } else {
        iso = executeIsOutlier(a, p, outs.size() > 3u, mr);
        map = keel::move(iso.tf);
    }
    if (outs.empty()) return;

    if (a.numel() == 0u) {
        outs[0] = Value::matrix(0u, 0u, single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, ValueType::LOGICAL, mr);
        if (outs.size() > 2u) outs[2] = Value::matrix(0u, 0u, ValueType::LOGICAL, mr);
        if (outs.size() > 3u) outs[3] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 4u) outs[4] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 5u) outs[5] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    const keel::ArrayRef<keel::u8> m(map.logicalData(), map.numel());
    const bool isVec = (a.dims().isVector() || a.isScalar());
    const keel::usize minNum = keel::as<keel::usize>(keel::max<keel::i64>(p.minNum, 1));
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    Value B, ind;
    if (isVec) {
        const keel::usize n = a.numel();
        keel::Array<keel::u8> keepMask(n, scratch.allocator());
        keel::transform(m, [](keel::u8 v) -> keel::u8 { return v ? keel::u8{0} : keel::u8{1}; },
                        keepMask.as_mut_ref());
        B = a.logicalIndex(keepMask.data(), n, mr);
        if (r == 1u && B.isEmpty()) {
            B = Value::matrix(1u, 0u, a.type(), mr);
        }
        const bool colOrient = (r != 1u);
        ind = colOrient ? Value::matrix(n, 1u, ValueType::LOGICAL, mr)
                        : Value::matrix(1u, n, ValueType::LOGICAL, mr);
        keel::mem_copy(ind.logicalDataMut(), m.data(), n);
    } else if (dim == 1) {
        keel::Array<keel::usize> cnt(r, 0u, scratch.allocator());
        numkit::forEachSliceAlongDim<keel::u8>(
            Dims(r, c), 2, m, [&](keel::usize rowIdx, keel::ArrayRef<keel::u8> rowSlice) {
                cnt[rowIdx] = keel::count_if(rowSlice, [](keel::u8 v) { return v != 0u; });
            });
        keel::Array<keel::u8> rm(scratch.allocator());
        keel::Array<keel::usize> keepIds(scratch.allocator());
        keel::usize kept = 0u;
        (void)buildKeptMask(cnt.as_ref(), minNum, rm, keepIds, kept, scratch.allocator());
        B = a.indexRows(keepIds.data(), kept, mr);
        ind = Value::matrix(r, 1u, ValueType::LOGICAL, mr);
        keel::mem_copy(ind.logicalDataMut(), rm.data(), r);
    } else {
        keel::Array<keel::usize> cnt(c, 0u, scratch.allocator());
        numkit::forEachSliceAlongDim<keel::u8>(
            Dims(r, c), 1, m, [&](keel::usize colIdx, keel::ArrayRef<keel::u8> colSlice) {
                cnt[colIdx] = keel::count_if(colSlice, [](keel::u8 v) { return v != 0u; });
            });
        keel::Array<keel::u8> rm(scratch.allocator());
        keel::Array<keel::usize> keepIds(scratch.allocator());
        keel::usize kept = 0u;
        (void)buildKeptMask(cnt.as_ref(), minNum, rm, keepIds, kept, scratch.allocator());
        B = a.indexCols(keepIds.data(), kept, mr);
        ind = Value::matrix(1u, c, ValueType::LOGICAL, mr);
        keel::mem_copy(ind.logicalDataMut(), rm.data(), c);
    }

    outs[0] = keel::move(B);
    if (outs.size() > 1u) outs[1] = keel::move(ind);
    if (outs.size() > 2u) outs[2] = keel::move(map);
    if (outs.size() > 3u) outs[3] = keel::move(iso.lo);
    if (outs.size() > 4u) outs[4] = keel::move(iso.hi);
    if (outs.size() > 5u) outs[5] = keel::move(iso.center);
}

Value rmoutliers(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    rmoutliers(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value filloutliers(const Value &a, const Value &fillmethod,
                   keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    bool fillIsConst = false;
    keel::f64 constVal = 0.0;
    keel::String fillName;
    if (fillmethod.isText()) {
        fillName = fillmethod.toString();
        fillName.to_ascii_lower_in_place();
        const keel::StringRef fm = fillName.as_ref();
        if (fm != "center" && fm != "clip" &&
            fm != "previous" && fm != "next" &&
            fm != "nearest" && fm != "linear") {
            throw Error("filloutliers: fillmethod must be a scalar, "
                        "'center', 'clip', 'previous', 'next', "
                        "'nearest', or 'linear'",
                        0, 0, "filloutliers", "", "numkit:filloutliers:fillmethod");
        }
    } else {
        fillIsConst = true;
        constVal = fillmethod.toScalar();
    }

    keel::String detect = keel::String::from("median");
    keel::f64 tf = 0.0;
    bool tfSet = false;
    keel::f64 loP = 0.0;
    keel::f64 hiP = 100.0;
    keel::usize i = 0u;
    if (!opts.empty() && opts[0].isText()) {
        keel::String s = opts[0].toString();
        s.to_ascii_lower_in_place();
        const keel::StringRef sr = s.as_ref();
        if (sr != "thresholdfactor" && sr != "maxnumoutliers" &&
            sr != "samplepoints" && sr != "outlierlocations") {
            if (sr == "median" || sr == "mean" || sr == "quartiles") {
                detect = keel::move(s);
                ++i;
            } else if (sr == "percentiles") {
                detect = keel::move(s);
                ++i;
                if (i >= opts.size() || !opts[i].isNumeric() || opts[i].isComplex() ||
                    opts[i].numel() != 2u) {
                    throw Error("filloutliers: 'percentiles' requires a "
                                "2-element numeric [lower upper] vector",
                                0, 0, "filloutliers", "", "numkit:filloutliers:percentiles");
                }
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const auto pv = opts[i].viewDouble(scratch);
                loP = pv[0];
                hiP = pv[1];
                ++i;
            } else {
                throw Error("filloutliers: findmethod must be 'median', "
                            "'mean', 'quartiles', or 'percentiles' in this "
                            "revision (the reference engine also "
                            "supports 'grubbs', 'gesd', "
                            "'movmedian', 'movmean' — deferred)",
                            0, 0, "filloutliers", "", "numkit:filloutliers:findmethod");
            }
        }
    }

    static constexpr keel::StringRef kFoNv[] = {"thresholdfactor"};
    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kFoNv),
        "filloutliers", "numkit:filloutliers:nv",
        [&](keel::usize /*idx*/, const Value &v) {
            tf = v.toScalar();
            tfSet = true;
        });

    if (!tfSet) {
        tf = (detect.as_ref() == "quartiles") ? 1.5 : 3.0;
    }

    if (a.numel() == 0u) {
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }

    const keel::usize r = a.dims().dim(0);
    const keel::usize c = (a.dims().ndim() >= 2) ? a.dims().dim(1) : 1u;
    Value out = Value::matrixUninit(r, c, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcView = a.viewDouble(scratch);

    stem::stats::OutlierMethod om = stem::stats::OutlierMethod::Median;
    if (detect.as_ref() == "mean") om = stem::stats::OutlierMethod::Mean;
    else if (detect.as_ref() == "quartiles") om = stem::stats::OutlierMethod::Quartiles;
    else if (detect.as_ref() == "percentiles") om = stem::stats::OutlierMethod::Percentiles;

    stem::stats::FillMissingMethod fm = stem::stats::FillMissingMethod::Linear;
    if (fillName.as_ref() == "previous") fm = stem::stats::FillMissingMethod::Previous;
    else if (fillName.as_ref() == "next") fm = stem::stats::FillMissingMethod::Next;
    else if (fillName.as_ref() == "nearest") fm = stem::stats::FillMissingMethod::Nearest;

    const keel::usize sliceLen = (r == 1u) ? c : r;
    keel::Array<keel::u8> mask(sliceLen, scratch.allocator());
    keel::Array<keel::f64> work(sliceLen, scratch.allocator());
    keel::Array<keel::usize> idxSeq(sliceLen, scratch.allocator());
    keel::iota(idxSeq.begin(), idxSeq.end(), keel::usize{0});

    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        Dims(r, c), (r == 1u) ? 2 : 1, sliceLen, srcView, out.asMutArrayRef<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> inSlice, keel::MutArrayRef<keel::f64> outSlice) {
            keel::fill_n(mask.data(), sliceLen, keel::u8{0});
            const auto b = stem::stats::detect_outliers_1d(
                inSlice, om, tf, loP, hiP, mask.as_mut_ref(), scratch.allocator());
            const keel::f64 center = b.is_ok() ? b->center : keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 lo = b.is_ok() ? b->lo : -keel::Limits<keel::f64>::infinity();
            const keel::f64 hi = b.is_ok() ? b->hi : keel::Limits<keel::f64>::infinity();

            if (fillIsConst || fillName.as_ref() == "center" || fillName.as_ref() == "clip") {
                const keel::f64 rep = fillIsConst ? constVal : center;
                const bool doClip = (!fillIsConst && fillName.as_ref() == "clip");
                keel::for_each(idxSeq.as_ref(), [&](keel::usize j) {
                    const keel::f64 v = inSlice[j];
                    if (!mask[j]) outSlice[j] = v;
                    else if (doClip) outSlice[j] = (v > hi ? hi : (v < lo ? lo : v));
                    else outSlice[j] = rep;
                });
                return;
            }

            const keel::f64 nanv = keel::Limits<keel::f64>::quiet_nan();
            keel::for_each(idxSeq.as_ref(), [&](keel::usize j) {
                work[j] = mask[j] ? nanv : inSlice[j];
            });
            (void)stem::stats::fill_missing_1d(work.as_mut_ref(), fm, 0.0, {}, scratch.allocator());
            keel::for_each(idxSeq.as_ref(), [&](keel::usize j) {
                outSlice[j] = mask[j] ? work[j] : inSlice[j];
            });
        });

    return out;
}

} // namespace numkit::stats
