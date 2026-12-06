// modules/stats/src/descriptive/missing_rm_detrend.cpp
//
// MATLAB `rmmissing`, `standardizeMissing`, and `detrend` Value adapters
// (delegating 1-D polynomial & piecewise detrend math to stem::stats::detrend_1d).

#include "cleaning_shared.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <numkit/builtin/datatypes.hpp>
#include <stem/stats.h>

namespace numkit::stats {

RmMissingOut rmmissing_full(const Value &A, keel::ArrayRef<Value> in,
                            keel::Allocator *mr)
{
    using namespace cleaning_detail;
    const ValueType t = A.type();
    if (!(A.isNumeric() || A.isLogical() || t == ValueType::CHAR))
        throw Error(keel::format("rmmissing: unsupported input type {} "
                                 "(string and cell inputs are not supported in this revision)",
                                 mtypeName(t)),
                    0, 0, "rmmissing", "", "numkit:rmmissing:typeUnsupported");
    if (A.dims().ndim() > 2)
        throw Error("rmmissing: N-D arrays are not supported",
                    0, 0, "rmmissing", "", "numkit:rmmissing:ndArrays");

    keel::i32 dim = 0;
    keel::i64 minNum = 1;
    if (!in.empty() && !isStringValue(in[0])) {
        const Value &dv = in[0];
        const keel::f64 dd = (dv.isNumeric() && !dv.isComplex() && dv.numel() == 1)
                              ? dv.elemAsDouble(0) : 0.0;
        if (keel::floor(dd) != dd || dd < 1.0 || dd > 2.0)
            throw Error("rmmissing: dimension must be 1 or 2",
                        0, 0, "rmmissing", "", "numkit:rmmissing:badDim");
        dim = keel::as<keel::i32>(dd);
    }
    for (keel::usize i = (in.empty() || isStringValue(in[0])) ? 0 : 1;
         i + 1 < in.size(); i += 2) {
        if (!isStringValue(in[i])) continue;
        static constexpr keel::StringRef kRmNv[] = {"minnummissing", "datavariables"};
        const keel::i32 hit = argcheck::matchStringChoice(
            in[i], keel::ArrayRef<keel::StringRef>(kRmNv));
        if (hit == 0) {
            const Value &v = in[i + 1];
            const keel::f64 mo = (v.isNumeric() && !v.isComplex() && v.numel() == 1)
                                  ? v.elemAsDouble(0) : -1.0;
            if (!(mo >= 0.0) || keel::floor(mo) != mo)
                throw Error("rmmissing: MinNumMissing must be a nonnegative integer scalar",
                            0, 0, "rmmissing", "", "numkit:rmmissing:badMinNum");
            minNum = keel::as<keel::i64>(mo);
        } else if (hit == 1) {
            throw Error("rmmissing: 'DataVariables' is supported only for table inputs",
                        0, 0, "rmmissing", "", "numkit:rmmissing:dataVariables");
        } else {
            keel::String iniStr = in[i].toString();
            throw Error(keel::format("rmmissing: unrecognized parameter name '{}'",
                                     iniStr.as_ref()),
                        0, 0, "rmmissing", "", "numkit:rmmissing:badParam");
        }
    }

    const bool floaty = (t == ValueType::DOUBLE || t == ValueType::SINGLE ||
                         t == ValueType::COMPLEX);
    const bool single = (t == ValueType::SINGLE);
    const keel::usize r = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize c = (A.dims().ndim() >= 2) ? keel::as<keel::usize>(A.dims().dim(1)) : 1;
    RmMissingOut out;

    if (!floaty) {
        out.B = A;
        const bool isVec = (A.dims().isVector() || A.isScalar());
        Value ind = isVec
            ? ((r == 1 || A.isScalar())
                   ? Value::matrix(1, A.numel(), ValueType::LOGICAL, mr)
                   : Value::matrix(A.numel(), 1, ValueType::LOGICAL, mr))
            : ((dim == 2) ? Value::matrix(1, c, ValueType::LOGICAL, mr)
                          : Value::matrix(r, 1, ValueType::LOGICAL, mr));
        keel::fill_n(ind.logicalDataMut(), ind.numel(), keel::u8{0});
        out.ind = keel::move(ind);
        return out;
    }

    keel::Array<keel::u8> miss(A.numel(), 0);
    if (t == ValueType::COMPLEX) {
        const keel::c64 *z = A.complexData();
        for (keel::usize i = 0; i < A.numel(); ++i)
            miss[i] = (keel::is_nan(z[i].real()) || keel::is_nan(z[i].imag())) ? 1 : 0;
    } else if (single) {
        const keel::f32 *xd = A.singleData();
        for (keel::usize i = 0; i < A.numel(); ++i)
            miss[i] = keel::is_nan(xd[i]) ? 1 : 0;
    } else {
        const keel::f64 *xd = A.doubleData();
        for (keel::usize i = 0; i < A.numel(); ++i)
            miss[i] = keel::is_nan(xd[i]) ? 1 : 0;
    }

    auto copyIn = [&](keel::usize lin, Value &B, keel::usize lout) {
        if (t == ValueType::COMPLEX)      B.complexDataMut()[lout] = A.complexData()[lin];
        else if (single)                  B.singleDataMut()[lout] = A.singleData()[lin];
        else                              B.doubleDataMut()[lout] = A.doubleData()[lin];
    };

    const bool isVec = (A.dims().isVector() || A.isScalar());
    const bool byRows = isVec ? true : (dim != 2);
    const auto outT = t;
    if (isVec) {
        const keel::usize n = A.numel();
        keel::Array<keel::usize> keep;
        keep.reserve(n);
        for (keel::usize i = 0; i < n; ++i)
            if (!miss[i]) keep.push_back(i);
        const bool colOrient = (r != 1);
        Value B = colOrient ? Value::matrix(keep.size(), 1, outT, mr)
                            : Value::matrix(1, keep.size(), outT, mr);
        for (keel::usize w = 0; w < keep.size(); ++w) copyIn(keep[w], B, w);
        Value ind = colOrient ? Value::matrix(n, 1, ValueType::LOGICAL, mr)
                              : Value::matrix(1, n, ValueType::LOGICAL, mr);
        keel::copy(miss.begin(), miss.end(), ind.logicalDataMut());
        out.B = keel::move(B);
        out.ind = keel::move(ind);
        return out;
    }

    if (byRows) {
        keel::Array<keel::usize> cnt(r, 0);
        for (keel::usize col = 0; col < c; ++col)
            for (keel::usize i = 0; i < r; ++i)
                if (miss[col * r + i]) ++cnt[i];
        keel::Array<keel::u8> rm(r, 0);
        keel::Array<keel::usize> keep;
        for (keel::usize i = 0; i < r; ++i) {
            rm[i] = (cnt[i] >= keel::as<keel::usize>(minNum)) ? 1 : 0;
            if (!rm[i]) keep.push_back(i);
        }
        Value B = Value::matrix(keep.size(), c, outT, mr);
        for (keel::usize col = 0; col < c; ++col)
            for (keel::usize w = 0; w < keep.size(); ++w)
                copyIn(col * r + keep[w], B, col * keep.size() + w);
        Value ind = Value::matrix(r, 1, ValueType::LOGICAL, mr);
        keel::copy(rm.begin(), rm.end(), ind.logicalDataMut());
        out.B = keel::move(B);
        out.ind = keel::move(ind);
        return out;
    }

    keel::Array<keel::usize> cnt(c, 0);
    for (keel::usize col = 0; col < c; ++col)
        for (keel::usize i = 0; i < r; ++i)
            if (miss[col * r + i]) ++cnt[col];
    keel::Array<keel::u8> rm(c, 0);
    keel::Array<keel::usize> keep;
    for (keel::usize col = 0; col < c; ++col) {
        rm[col] = (cnt[col] >= keel::as<keel::usize>(minNum)) ? 1 : 0;
        if (!rm[col]) keep.push_back(col);
    }
    Value B = Value::matrix(r, keep.size(), outT, mr);
    for (keel::usize w = 0; w < keep.size(); ++w)
        for (keel::usize i = 0; i < r; ++i)
            copyIn(keep[w] * r + i, B, w * r + i);
    Value ind = Value::matrix(1, c, ValueType::LOGICAL, mr);
    keel::copy(rm.begin(), rm.end(), ind.logicalDataMut());
    out.B = keel::move(B);
    out.ind = keel::move(ind);
    return out;
}

Value standardizeMissing_full(const Value &A, const Value &indicators,
                              keel::Allocator *mr)
{
    return ::numkit::builtin::standardizeMissing(A, indicators, mr);
}

Value detrend_full(const Value &x, keel::ArrayRef<Value> in,
                   keel::Allocator *mr)
{
    using namespace cleaning_detail;
    argcheck::requireClassSet(x, kFloatComplex, "detrend");

    keel::i32 polyDeg = 1;
    keel::Array<keel::f64> bp;
    bool bpLogical = false;
    keel::Array<keel::usize> bpLogIdx;
    bool omitNan = false;
    bool continuity = true;
    const Value *samplePointsRaw = nullptr;

    keel::usize i = 0;
    if (!in.empty()) {
        const Value &a0 = in[0];
        if (isStringValue(a0)) {
            const keel::String lowStr = lowerCopy(a0.toString().as_ref());
            const keel::StringRef low = lowStr.as_ref();
            if (low.size() >= 4 && startsWith("constant", low)) {
                polyDeg = 0;
                i = 1;
            } else if (!low.empty() && startsWith("linear", low)) {
                polyDeg = 1;
                i = 1;
            }
        } else if (a0.isNumeric() || a0.isLogical()) {
            if (a0.isComplex() || a0.numel() != 1 ||
                (!a0.isLogical() &&
                 (a0.elemAsDouble(0) < 0.0 ||
                  keel::floor(a0.elemAsDouble(0)) != a0.elemAsDouble(0))))
                throw Error("detrend: polynomial degree must be a non-negative "
                            "integer scalar, 'constant', or 'linear'",
                            0, 0, "detrend", "", "numkit:detrend:invalidTrendInput");
            polyDeg = keel::as<keel::i32>(a0.elemAsDouble(0));
            i = 1;
        } else {
            throw Error("detrend: polynomial degree must be a non-negative "
                        "integer scalar, 'constant', or 'linear'",
                        0, 0, "detrend", "", "numkit:detrend:invalidTrendInput");
        }
    }

    if (i < in.size() && !isStringValue(in[i])) {
        const Value &b = in[i];
        if (b.isLogical()) {
            bpLogical = true;
            for (keel::usize j = 0; j < b.numel(); ++j)
                if (b.logicalData()[j]) bpLogIdx.push_back(j);
        } else if (b.isNumeric() && !b.isComplex()) {
            bp.reserve(b.numel());
            for (keel::usize j = 0; j < b.numel(); ++j)
                bp.push_back(b.elemAsDouble(j));
        } else {
            throw Error("detrend: breakpoints must be a real numeric or "
                        "logical vector of sample positions",
                        0, 0, "detrend", "", "numkit:detrend:breakpointsInvalid");
        }
        ++i;
    }
    if (i < in.size() && isStringValue(in[i])) {
        const keel::String fStr = lowerCopy(in[i].toString().as_ref());
        const keel::StringRef f = fStr.as_ref();
        if (startsWith("omitnan", f) || startsWith("omitmissing", f)) {
            omitNan = true;
            ++i;
        } else if (startsWith("includenan", f) || startsWith("includemissing", f)) {
            ++i;
        }
    }

    if ((in.size() - i) % 2 != 0)
        throw Error("detrend: each parameter name needs a value "
                    "(unmatched name in the name-value list)",
                    0, 0, "detrend", "", "numkit:detrend:keyWithoutValue");
    for (; i + 1 < in.size(); i += 2) {
        if (!isStringValue(in[i]))
            throw Error("detrend: each parameter name needs a value",
                        0, 0, "detrend", "", "numkit:detrend:keyWithoutValue");
        const keel::String rawNm = in[i].toString();
        const keel::String nmStr = lowerCopy(rawNm.as_ref());
        const keel::StringRef nm = nmStr.as_ref();
        const Value &v = in[i + 1];
        if (nm.size() >= 4 && startsWith("continuous", nm)) {
            continuity = !((v.isLogical() || v.isNumeric()) && v.numel() == 1 &&
                           v.elemAsDouble(0) == 0.0);
        } else if (!nm.empty() && startsWith("samplepoints", nm)) {
            samplePointsRaw = &v;
        } else if ((!nm.empty() && startsWith("datavariables", nm)) ||
                   (!nm.empty() && startsWith("replacevalues", nm))) {
            throw Error(keel::format("detrend: '{}' is supported only for table inputs",
                                     rawNm.as_ref()),
                        0, 0, "detrend", "", "numkit:detrend:tableOnly");
        } else {
            throw Error(keel::format("detrend: unrecognized parameter name '{}'",
                                     rawNm.as_ref()),
                        0, 0, "detrend", "", "numkit:detrend:parseFlags");
        }
    }

    const auto &d = x.dims();
    const bool isRow = (d.ndim() == 2 && d.dim(0) == 1);
    const keel::usize N = isRow ? keel::as<keel::usize>(x.numel())
                                : keel::as<keel::usize>(d.dim(0));
    const keel::usize ncols = isRow ? 1
        : keel::as<keel::usize>(d.numel() / keel::max<keel::usize>(N, 1));
    const bool single = (x.type() == ValueType::SINGLE);
    const bool complex = (x.type() == ValueType::COMPLEX);

    keel::Array<keel::f64> sVec(N);
    keel::f64 minS = 1.0;
    if (samplePointsRaw) {
        keel::Array<keel::f64> sp = validateSamplePoints(
            *samplePointsRaw, N, x.isEmpty(), true, "detrend");
        minS = sp.empty() ? 0.0 : sp[0];
        for (keel::usize j = 0; j < N; ++j) sVec[j] = sp[j] - minS;
    } else {
        for (keel::usize j = 0; j < N; ++j) sVec[j] = keel::as<keel::f64>(j);
    }

    keel::Array<keel::f64> rawKnots;
    if (bpLogical) {
        for (keel::usize j : bpLogIdx)
            if (j < N) rawKnots.push_back(sVec[j]);
    } else {
        for (keel::f64 v : bp) rawKnots.push_back(v - minS);
    }
    const bool hasExplicitBp = bpLogical || !bp.empty();

    Value out = createForDims(d, complex ? ValueType::COMPLEX
                                : single ? ValueType::SINGLE
                                         : ValueType::DOUBLE, mr);

    keel::Array<keel::f64> re(N), im, dst(N);
    if (complex) im.resize(N);
    const keel::usize nRuns = isRow ? 1 : ncols;
    for (keel::usize k = 0; k < nRuns; ++k) {
        if (complex) {
            const keel::c64 *z = x.complexData() + (isRow ? 0 : k * N);
            for (keel::usize j = 0; j < N; ++j) {
                re[j] = z[j].real();
                im[j] = z[j].imag();
            }
        } else {
            for (keel::usize j = 0; j < N; ++j)
                re[j] = x.elemAsDouble(isRow ? j : k * N + j);
        }
        (void)stem::stats::detrend_1d(re.as_ref(), sVec.as_ref(), polyDeg, rawKnots.as_ref(),
                                      hasExplicitBp, omitNan, continuity,
                                      keel::MutArrayRef<keel::f64>(dst.data(), N), mr);
        if (complex) {
            keel::Array<keel::f64> dst2(N);
            (void)stem::stats::detrend_1d(im.as_ref(), sVec.as_ref(), polyDeg, rawKnots.as_ref(),
                                          hasExplicitBp, omitNan, continuity,
                                          keel::MutArrayRef<keel::f64>(dst2.data(), N), mr);
            keel::c64 *od = out.complexDataMut() + (isRow ? 0 : k * N);
            for (keel::usize j = 0; j < N; ++j) od[j] = keel::c64(dst[j], dst2[j]);
        } else if (single) {
            keel::f32 *od = out.singleDataMut() + (isRow ? 0 : k * N);
            for (keel::usize j = 0; j < N; ++j) od[j] = keel::as<keel::f32>(dst[j]);
        } else {
            keel::f64 *od = out.doubleDataMut() + (isRow ? 0 : k * N);
            for (keel::usize j = 0; j < N; ++j) od[j] = dst[j];
        }
    }
    return out;
}

} // namespace numkit::stats
