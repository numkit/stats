// modules/stats/src/descriptive/outliers.cpp
//
// MATLAB `isoutlier` and `rmoutliers` Value adapters delegating pure numerical
// outlier detection rules to stem::stats.

#include "cleaning_shared.hpp"

#include <keel/algo.h>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

using namespace cleaning_detail;

struct ColStats {
    keel::Array<keel::u8> mask;
    keel::f64 center = keel::Limits<keel::f64>::quiet_nan();
    keel::f64 lo = -keel::Limits<keel::f64>::infinity();
    keel::f64 hi = keel::Limits<keel::f64>::infinity();
};

ColStats detectRun(keel::ArrayRef<keel::f64> x, keel::StringRef method,
                   keel::f64 tf, keel::i64 hb, keel::i64 hf, keel::f64 loP, keel::f64 hiP,
                   keel::i64 maxOut, keel::Array<keel::f64> *movCenter,
                   keel::Array<keel::f64> *movLo, keel::Array<keel::f64> *movHi,
                   keel::Allocator *mr,
                   const keel::f64 *sp = nullptr, keel::f64 hbSpan = 0.0,
                   keel::f64 hfSpan = 0.0, bool winTwoElem = false)
{
    const keel::usize n = x.size();
    ColStats r;
    r.mask.assign(n, 0);

    if (method == "grubbs") {
        const auto b_res = stem::stats::grubbs_outliers(
            x, tf, keel::MutArrayRef<keel::u8>(r.mask.data(), n), mr);
        if (b_res.is_ok()) {
            r.center = b_res->center;
            r.lo = b_res->lo;
            r.hi = b_res->hi;
        }
        return r;
    }
    if (method == "gesd") {
        const auto b_res = stem::stats::gesd_outliers(
            x, tf, maxOut, keel::MutArrayRef<keel::u8>(r.mask.data(), n), mr);
        if (b_res.is_ok()) {
            r.center = b_res->center;
            r.lo = b_res->lo;
            r.hi = b_res->hi;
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
        const keel::ArrayRef<keel::f64> spRef =
            sp ? keel::ArrayRef<keel::f64>(sp, n) : keel::ArrayRef<keel::f64>{};
        (void)stem::stats::detect_moving_outliers_1d(
            x, isMed, tf, hb, hf, spRef, hbSpan, hfSpan, winTwoElem,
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
    const auto b_res = stem::stats::detect_outliers_1d(
        x, om, factor, loP, hiP, keel::MutArrayRef<keel::u8>(r.mask.data(), n), mr);
    if (b_res.is_ok()) {
        r.center = b_res->center;
        r.lo = b_res->lo;
        r.hi = b_res->hi;
    }
    return r;
}

void isoutlierParse(const Value &A, keel::ArrayRef<Value> in, bool forRmoutliers,
                    IsOutlierPlan &p, const Value *&outlierLocations)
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
    const keel::ArrayRef<keel::StringRef> nvNames =
        forRmoutliers ? keel::ArrayRef<keel::StringRef>(kNvRm)
                      : keel::ArrayRef<keel::StringRef>(kNvIso);
    keel::usize i = 0;
    if (!in.empty() && isStringValue(in[0])) {
        keel::Array<keel::StringRef> all;
        all.reserve(keel::ArrayRef<keel::StringRef>(kMethods).size() + nvNames.size());
        for (keel::StringRef s : kMethods) all.push_back(s);
        for (keel::StringRef s : nvNames) all.push_back(s);
        const keel::i32 hit = argcheck::matchStringChoice(in[0], all.as_ref());
        if (hit < 0) {
            keel::String in0Str = in[0].toString();
            throw Error(keel::format("isoutlier: unrecognized method or parameter name '{}' "
                                     "(expected median, mean, quartiles, grubbs, gesd, "
                                     "movmedian, movmean, or percentiles)", in0Str.as_ref()),
                        0, 0, "isoutlier", "", "numkit:isoutlier:badMethod");
        }
        const keel::StringRef m = all[keel::as<keel::usize>(hit)];
        if (m == "movmedian" || m == "movmean") {
            p.method.assign(m);
            if (in.size() < 2)
                throw Error(keel::format("isoutlier: specify a window length after '{}'", m),
                            0, 0, "isoutlier", "", "numkit:isoutlier:missingWindow");
            parseWindowHalfSpans(in[1], "isoutlier", p.hb, p.hf,
                                 &p.hbSpan, &p.hfSpan, &p.winTwoElem);
            i = 2;
        } else if (m == "percentiles") {
            p.method.assign("percentiles");
            const Value &lu = in[1];
            const bool row2 = lu.isNumeric() && !lu.isComplex() &&
                              lu.dims().ndim() <= 2 && lu.dims().dim(0) == 1 &&
                              lu.dims().dim(1) == 2;
            if (!row2 || keel::is_nan(lu.elemAsDouble(0)) ||
                keel::is_nan(lu.elemAsDouble(1)) ||
                lu.elemAsDouble(0) < 0.0 || lu.elemAsDouble(0) > 100.0 ||
                lu.elemAsDouble(1) < 0.0 || lu.elemAsDouble(1) > 100.0 ||
                lu.elemAsDouble(0) > lu.elemAsDouble(1))
                throw Error("isoutlier: 'Percentiles' value must be a sorted "
                            "2-element numeric row vector with entries in [0, 100]",
                            0, 0, "isoutlier", "", "numkit:isoutlier:badPercentiles");
            p.loP = lu.elemAsDouble(0);
            p.hiP = lu.elemAsDouble(1);
            i = 2;
        } else if (m != "samplepoints" && m != "datavariables" &&
                   m != "thresholdfactor" && m != "maxnumoutliers" &&
                   m != "minnumoutliers" && m != "outlierlocations" &&
                   m != "outputformat") {
            p.method.assign(m);
            i = 1;
        }
    }

    if (i < in.size() && !isStringValue(in[i])) {
        const Value &dv = in[i];
        const keel::f64 dd = (dv.isNumeric() && !dv.isComplex() && dv.numel() == 1)
                              ? dv.elemAsDouble(0) : -1.0;
        if (!(dd >= 1.0) || keel::floor(dd) != dd)
            throw Error("isoutlier: dim must be a positive integer scalar",
                        0, 0, "isoutlier", "", "numkit:isoutlier:badDim");
        p.dim = keel::as<keel::i32>(dd);
        if (p.dim > 2 && A.dims().ndim() > 2)
            throw Error("isoutlier: reducing beyond dimension 2 is not "
                        "supported for N-D arrays in this revision",
                        0, 0, "isoutlier", "", "numkit:isoutlier:dimND");
        p.dropIdx.push_back(i);
        ++i;
    }

    if ((in.size() - i) % 2 != 0)
        throw Error("isoutlier: each parameter name needs a value "
                    "(unmatched name in the name-value list)",
                    0, 0, "isoutlier", "", "numkit:isoutlier:nvMismatch");
    for (; i + 1 < in.size(); i += 2) {
        if (!isStringValue(in[i])) continue;
        const keel::i32 hit = argcheck::matchStringChoice(in[i], nvNames);
        if (hit < 0) {
            keel::String iniStr = in[i].toString();
            throw Error(keel::format("isoutlier: unrecognized parameter name '{}'",
                                     iniStr.as_ref()),
                        0, 0, "isoutlier", "", "numkit:isoutlier:badParam");
        }
        const keel::StringRef name = nvNames[keel::as<keel::usize>(hit)];
        const Value &v = in[i + 1];
        if (name == "thresholdfactor") {
            if (p.method.as_ref() == "percentiles")
                throw Error("isoutlier: 'ThresholdFactor' is not supported "
                            "with the 'percentiles' method",
                            0, 0, "isoutlier", "", "numkit:isoutlier:unsupportedThreshold");
            const bool scalar = v.isNumeric() && !v.isComplex() && v.numel() == 1;
            if (!scalar)
                throw Error("isoutlier: ThresholdFactor must be a real numeric scalar",
                            0, 0, "isoutlier", "", "numkit:isoutlier:tfScalar");
            if (keel::is_nan(v.elemAsDouble(0)))
                throw Error("isoutlier: ThresholdFactor must not be NaN",
                            0, 0, "isoutlier", "", "numkit:isoutlier:tfNaN");
            if (v.elemAsDouble(0) < 0.0)
                throw Error(keel::format("isoutlier: ThresholdFactor must be nonnegative (got {})",
                                         v.elemAsDouble(0)),
                            0, 0, "isoutlier", "", "numkit:isoutlier:tfNonneg");
            p.tf = v.elemAsDouble(0);
            p.haveTf = true;
        } else if (name == "maxnumoutliers") {
            const keel::f64 mo = (v.isNumeric() && !v.isComplex() && v.numel() == 1)
                                  ? v.elemAsDouble(0) : -1.0;
            if (!(mo >= 1.0) || keel::floor(mo) != mo)
                throw Error("isoutlier: MaxNumOutliers must be a positive integer scalar",
                            0, 0, "isoutlier", "", "numkit:isoutlier:badMaxNum");
            p.maxOut = keel::as<keel::i64>(mo);
        } else if (name == "minnumoutliers") {
            const keel::f64 mo = (v.isNumeric() && !v.isComplex() && v.numel() == 1)
                                  ? v.elemAsDouble(0) : -1.0;
            if (!(mo >= 0.0) || keel::floor(mo) != mo)
                throw Error("rmoutliers: MinNumOutliers must be a nonnegative integer scalar",
                            0, 0, "rmoutliers", "", "numkit:rmoutliers:badMinNum");
            p.minNum = keel::as<keel::i64>(mo);
            p.dropIdx.push_back(i);
            p.dropIdx.push_back(i + 1);
        } else if (name == "outlierlocations") {
            outlierLocations = &v;
            p.dropIdx.push_back(i);
            p.dropIdx.push_back(i + 1);
        } else if (name == "samplepoints") {
            p.samplePointsRaw = &v;
        } else if (name == "datavariables") {
            throw Error("isoutlier: 'DataVariables' is supported only for table inputs",
                        0, 0, "isoutlier", "", "numkit:isoutlier:dataVariables");
        } else if (name == "outputformat") {
            throw Error("isoutlier: 'OutputFormat' is supported only for table inputs",
                        0, 0, "isoutlier", "", "numkit:isoutlier:outputFormat");
        }
    }
}

void isoutlierApplyTfDefaults(IsOutlierPlan &p, const Value &A)
{
    const keel::StringRef mref = p.method.as_ref();
    if (!p.haveTf) {
        if (mref == "quartiles") p.tf = 1.5;
        else if (mref == "grubbs" || mref == "gesd") p.tf = 0.05;
        else p.tf = 3.0;
    } else if (mref == "grubbs" || mref == "gesd") {
        if (p.tf > 1.0)
            throw Error(keel::format("isoutlier: 'ThresholdFactor' value must be between "
                                     "0 and 1 when the method is '{}'", mref),
                        0, 0, "isoutlier", "", "numkit:isoutlier:alphaRange");
    }
    if (p.maxOut >= 0) {
        if (mref != "gesd")
            throw Error("isoutlier: 'MaxNumOutliers' is supported only for the 'gesd' method",
                        0, 0, "isoutlier", "", "numkit:isoutlier:maxNumGesdOnly");
        keel::usize dlen = 1;
        if (p.dim > 0) {
            dlen = keel::as<keel::usize>(A.dims().dim(p.dim - 1));
        } else {
            for (keel::i32 k = 0; k < A.dims().ndim(); ++k) {
                if (A.dims().dim(k) > 1) {
                    dlen = keel::as<keel::usize>(A.dims().dim(k));
                    break;
                }
            }
        }
        if (keel::as<keel::usize>(p.maxOut) > dlen)
            throw Error("isoutlier: MaxNumOutliers must not exceed the length of the operating dimension",
                        0, 0, "isoutlier", "", "numkit:isoutlier:maxNumTooLarge");
    }
}

} // namespace

IsOutlierOut isoutlier_full(const Value &A, keel::ArrayRef<Value> in,
                            bool wantThresholds, keel::Allocator *mr)
{
    using namespace cleaning_detail;
    argcheck::requireClassSet(A, kFloatReal, "isoutlier");

    IsOutlierPlan p;
    const Value *locs = nullptr;
    isoutlierParse(A, in, false, p, locs);
    if (locs)
        throw Error("isoutlier: 'OutlierLocations' is supported only in rmoutliers",
                    0, 0, "isoutlier", "", "numkit:isoutlier:outlierLocations");
    isoutlierApplyTfDefaults(p, A);

    keel::i32 dim = p.dim;
    if (dim == 0) {
        dim = 1;
        for (keel::i32 k = 0; k < A.dims().ndim(); ++k) {
            if (A.dims().dim(k) > 1) { dim = k + 1; break; }
        }
        if (dim > 2) dim = 2;
    }
    const keel::usize r = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize cols = (A.dims().ndim() >= 2)
                                 ? A.numel() / keel::max<keel::usize>(r, 1) : 1;
    const bool along2 = (dim == 2 && A.dims().ndim() >= 2);
    const keel::usize runLen = along2 ? cols : r;
    const keel::usize nRuns = along2 ? r : cols;

    if (p.samplePointsRaw) {
        p.samplePoints = validateSamplePoints(
            *p.samplePointsRaw, runLen, A.numel() == 0, false, "isoutlier");
    }

    IsOutlierOut out;
    if (A.numel() == 0) {
        out.tf = Value::matrix(0, 0, ValueType::LOGICAL, mr);
        if (wantThresholds)
            out.lo = out.hi = out.center = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return out;
    }

    Value mask = Value::matrix(r, cols, ValueType::LOGICAL, mr);
    keel::u8 *md = mask.logicalDataMut();

    const bool isMoving = (p.method.as_ref() == "movmedian" || p.method.as_ref() == "movmean");
    Value loM, hiM, ceM;
    keel::f64 *lod = nullptr, *hid = nullptr, *ced = nullptr;
    if (wantThresholds) {
        if (isMoving) {
            loM = Value::matrix(r, cols, ValueType::DOUBLE, mr);
            hiM = Value::matrix(r, cols, ValueType::DOUBLE, mr);
            ceM = Value::matrix(r, cols, ValueType::DOUBLE, mr);
        } else {
            const keel::usize tq = along2 ? r : cols;
            loM = Value::matrix(1, tq, ValueType::DOUBLE, mr);
            hiM = Value::matrix(1, tq, ValueType::DOUBLE, mr);
            ceM = Value::matrix(1, tq, ValueType::DOUBLE, mr);
        }
        lod = loM.doubleDataMut();
        hid = hiM.doubleDataMut();
        ced = ceM.doubleDataMut();
    }

    const keel::f64 *spPtr = p.samplePoints.empty() ? nullptr : p.samplePoints.data();
    keel::Array<keel::f64> run(runLen);
    keel::Array<keel::f64> movC, movL, movH;
    for (keel::usize k = 0; k < nRuns; ++k) {
        for (keel::usize j = 0; j < runLen; ++j)
            run[j] = A.elemAsDouble(along2 ? k + j * r : k * runLen + j);
        ColStats st = detectRun(run.as_ref(), p.method.as_ref(), p.tf, p.hb, p.hf, p.loP, p.hiP,
                                p.maxOut,
                                isMoving ? &movC : nullptr,
                                isMoving ? &movL : nullptr,
                                isMoving ? &movH : nullptr, mr,
                                spPtr, p.hbSpan, p.hfSpan, p.winTwoElem);
        for (keel::usize j = 0; j < runLen; ++j) {
            const keel::usize lin = along2 ? k + j * r : k * runLen + j;
            md[lin] = st.mask[j];
            if (wantThresholds && isMoving) {
                lod[lin] = movL[j]; hid[lin] = movH[j]; ced[lin] = movC[j];
            }
        }
        if (wantThresholds && !isMoving) {
            lod[k] = st.lo; hid[k] = st.hi; ced[k] = st.center;
        }
    }
    out.tf = keel::move(mask);
    out.lo = keel::move(loM);
    out.hi = keel::move(hiM);
    out.center = keel::move(ceM);
    if (wantThresholds && A.type() == ValueType::SINGLE) {
        out.lo = narrowToSingle(keel::move(out.lo), mr);
        out.hi = narrowToSingle(keel::move(out.hi), mr);
        out.center = narrowToSingle(keel::move(out.center), mr);
    }
    return out;
}

RmOutliersOut rmoutliers_full(const Value &A, keel::ArrayRef<Value> in,
                              keel::Allocator *mr)
{
    using namespace cleaning_detail;
    argcheck::requireClassSet(A, kFloatReal, "rmoutliers");
    if (A.dims().ndim() > 2)
        throw Error("rmoutliers: N-D arrays are not supported",
                    0, 0, "rmoutliers", "", "numkit:rmoutliers:ndArrays");

    IsOutlierPlan p;
    const Value *locs = nullptr;
    isoutlierParse(A, in, true, p, locs);
    isoutlierApplyTfDefaults(p, A);

    const keel::usize r = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize c = (A.dims().ndim() >= 2) ? keel::as<keel::usize>(A.dims().dim(1)) : 1;
    const bool single = (A.type() == ValueType::SINGLE);
    RmOutliersOut out;

    Value map;
    keel::i32 dim = (p.dim == 0) ? 1 : p.dim;
    IsOutlierOut iso;
    if (locs) {
        if (!locs->isLogical() || locs->numel() != A.numel() ||
            locs->dims().dim(0) != A.dims().dim(0))
            throw Error("rmoutliers: 'OutlierLocations' must be a logical "
                        "array the same size as the input",
                        0, 0, "rmoutliers", "", "numkit:rmoutliers:badOutlierLocations");
        map = *locs;
        Value nanRow = Value::matrix(
            1, (A.dims().ndim() >= 2)
                ? A.numel() / keel::max<keel::usize>(A.dims().dim(0), 1) : 1,
            ValueType::DOUBLE, mr);
        keel::fill_n(nanRow.doubleDataMut(), nanRow.numel(),
                     keel::Limits<keel::f64>::quiet_nan());
        iso.lo = iso.hi = iso.center = nanRow;
    } else {
        keel::Array<Value> filtered;
        keel::ArrayRef<Value> detect = in;
        if (!p.dropIdx.empty()) {
            filtered.reserve(in.size() - p.dropIdx.size());
            for (keel::usize q = 0; q < in.size(); ++q)
                if (!keel::count(p.dropIdx.begin(), p.dropIdx.end(), q))
                    filtered.push_back(in[q]);
            detect = filtered.as_ref();
        }
        iso = isoutlier_full(A, detect, true, mr);
        map = keel::move(iso.tf);
    }
    const keel::u8 *m = map.logicalData();

    if (A.numel() == 0) {
        out.B = Value::matrix(0, 0, single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        out.ind = Value::matrix(0, 0, ValueType::LOGICAL, mr);
        return out;
    }

    const bool isVec = (A.dims().isVector() || A.isScalar());
    const keel::i64 minNum = keel::max<keel::i64>(p.minNum, 1);
    auto putB = [&](Value &B, keel::usize lin, keel::f64 v) {
        if (single) B.singleDataMut()[lin] = keel::as<keel::f32>(v);
        else        B.doubleDataMut()[lin] = v;
    };
    if (isVec) {
        const keel::usize n = A.numel();
        keel::usize kept = 0;
        for (keel::usize i = 0; i < n; ++i) kept += m[i] ? 0u : 1u;
        const bool colOrient = (r != 1);
        Value B = colOrient
            ? Value::matrix(kept, 1, single ? ValueType::SINGLE : ValueType::DOUBLE, mr)
            : Value::matrix(1, kept, single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        keel::usize w = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (!m[i]) putB(B, w++, A.elemAsDouble(i));
        Value ind = colOrient ? Value::matrix(n, 1, ValueType::LOGICAL, mr)
                              : Value::matrix(1, n, ValueType::LOGICAL, mr);
        keel::copy(m, m + n, ind.logicalDataMut());
        out.B = keel::move(B);
        out.ind = keel::move(ind);
        out.tf = keel::move(map);
        out.lo = keel::move(iso.lo);
        out.hi = keel::move(iso.hi);
        out.center = keel::move(iso.center);
        return out;
    }

    if (dim == 1) {
        keel::Array<keel::usize> cnt(r, 0);
        for (keel::usize col = 0; col < c; ++col)
            for (keel::usize i = 0; i < r; ++i)
                if (m[col * r + i]) ++cnt[i];
        keel::Array<keel::u8> rm(r, 0);
        keel::usize kept = 0;
        for (keel::usize i = 0; i < r; ++i) {
            rm[i] = (cnt[i] >= keel::as<keel::usize>(minNum)) ? 1 : 0;
            kept += rm[i] ? 0u : 1u;
        }
        Value B = Value::matrix(kept, c, single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        keel::usize orow = 0;
        for (keel::usize i = 0; i < r; ++i) {
            if (rm[i]) continue;
            for (keel::usize col = 0; col < c; ++col)
                putB(B, col * kept + orow, A.elemAsDouble(col * r + i));
            ++orow;
        }
        Value ind = Value::matrix(r, 1, ValueType::LOGICAL, mr);
        keel::copy(rm.begin(), rm.end(), ind.logicalDataMut());
        out.B = keel::move(B);
        out.ind = keel::move(ind);
        out.tf = keel::move(map);
        out.lo = keel::move(iso.lo);
        out.hi = keel::move(iso.hi);
        out.center = keel::move(iso.center);
        return out;
    }

    keel::Array<keel::usize> cnt(c, 0);
    for (keel::usize col = 0; col < c; ++col)
        for (keel::usize i = 0; i < r; ++i)
            if (m[col * r + i]) ++cnt[col];
    keel::Array<keel::u8> rm(c, 0);
    keel::usize kept = 0;
    for (keel::usize col = 0; col < c; ++col) {
        rm[col] = (cnt[col] >= keel::as<keel::usize>(minNum)) ? 1 : 0;
        kept += rm[col] ? 0u : 1u;
    }
    Value B = Value::matrix(r, kept, single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    keel::usize ocol = 0;
    for (keel::usize col = 0; col < c; ++col) {
        if (rm[col]) continue;
        for (keel::usize i = 0; i < r; ++i)
            putB(B, ocol * r + i, A.elemAsDouble(col * r + i));
        ++ocol;
    }
    Value ind = Value::matrix(1, c, ValueType::LOGICAL, mr);
    keel::copy(rm.begin(), rm.end(), ind.logicalDataMut());
    out.B = keel::move(B);
    out.ind = keel::move(ind);
    out.tf = keel::move(map);
    out.lo = keel::move(iso.lo);
    out.hi = keel::move(iso.hi);
    out.center = keel::move(iso.center);
    return out;
}

} // namespace numkit::stats
