// modules/stats/src/descriptive/fillmissing.cpp
//
// MATLAB `fillmissing` Value adapter (constant, previous, next, nearest, linear,
// spline, pchip, makima, movmean, movmedian, knn, function handle, EndValues, MaxGap).

#include "cleaning_shared.hpp"

#include <keel/algo.h>
#include <keel/complex.h>
#include <keel/function_ref.h>

namespace numkit::stats {
namespace {

using namespace cleaning_detail;

keel::Array<keel::f64> parseConstants(const Value &C, keel::usize nVects,
                                      const char *fn, const char *eidSuffix,
                                      keel::Array<keel::f64> *imagParts = nullptr)
{
    if (!C.isNumeric())
        throw Error(keel::format("{}: fill constant must be numeric (got {})",
                                 fn, mtypeName(C.type())),
                    0, 0, fn, "", keel::format("numkit:{}:constantNumeric", fn));
    const bool cplx = C.isComplex();
    if (cplx && !imagParts)
        throw Error(keel::format("{}: complex fill constants are "
                                 "supported only for complex inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:constantNumeric", fn));
    auto partOf = [&](keel::usize i) {
        if (!cplx) return C.elemAsDouble(i);
        const keel::c64 z = C.complexData()[i];
        if (imagParts) (*imagParts)[i] = z.imag();
        return z.real();
    };
    if (C.numel() == 1) {
        if (imagParts && imagParts->size() < 1) imagParts->resize(1, 0.0);
        keel::Array<keel::f64> one(1);
        one[0] = partOf(0);
        return one;
    }
    if (C.numel() != nVects)
        throw Error(keel::format("{}: fill constant must be a scalar or "
                                 "a {}-element vector{}",
                                 fn, nVects,
                                 nVects <= 1 ? "" : " (one per slice)"),
                    0, 0, fn, "", keel::format("numkit:{}:SizeConstant{}", fn, eidSuffix));
    if (imagParts) imagParts->resize(C.numel(), 0.0);
    keel::Array<keel::f64> v(C.numel());
    for (keel::usize i = 0; i < C.numel(); ++i) v[i] = partOf(i);
    return v;
}

} // namespace

FillMissingOut fillmissing_full(
    const Value &A, keel::ArrayRef<Value> in, bool wantFilled,
    keel::Allocator *mr,
    keel::FunctionRef<Value(const Value &, keel::ArrayRef<Value>)> callFn)
{
    using namespace cleaning_detail;
    const char *fn = "fillmissing";
    const ValueType at = A.type();
    if (!(A.isNumeric() || A.isLogical() || at == ValueType::CHAR))
        throw Error(keel::format("{}: unsupported input type {} "
                                 "(string and cell inputs are not supported in this revision)",
                                 fn, mtypeName(at)),
                    0, 0, fn, keel::format("numkit:{}:firstInputInvalid", fn));
    if (A.dims().ndim() > 2)
        throw Error(keel::format("{}: N-D arrays are not supported", fn),
                    0, 0, fn, "", keel::format("numkit:{}:ndArrays", fn));

    static constexpr keel::StringRef kFmMethods[] = {
        "constant", "previous", "next", "nearest", "linear",
        "spline", "pchip", "movmean", "movmedian", "makima", "knn"};
    const keel::ArrayRef<keel::StringRef> methods = keel::ArrayRef<keel::StringRef>(kFmMethods);
    if (in.empty())
        throw Error(keel::format("{}: specify a fill method", fn),
                    0, 0, fn, "", keel::format("numkit:{}:methodInvalid", fn));

    bool isFnHandle = false;
    const Value *fhVal = nullptr;
    keel::f64 fhA = 0.0, fhB = 0.0;
    bool fhTwoElem = false;
    keel::String m;
    keel::i64 hb = 0, hf = 0;
    keel::f64 hbSpan = 0.0, hfSpan = 0.0;
    bool winTwoElem = false;
    keel::usize knnK = 1;
    keel::usize i = 1;

    if (in[0].isFuncHandle()) {
        isFnHandle = true;
        fhVal = &in[0];
        if (in.size() < 2)
            throw Error(keel::format("{}: specify a window length after the function handle", fn),
                        0, 0, fn, "", keel::format("numkit:{}:functionHandleInput", fn));
        const Value &wl = in[1];
        const bool okNum = wl.isNumeric() && !wl.isComplex() &&
                           (wl.numel() == 1 || wl.numel() == 2);
        bool okVal = okNum;
        if (okNum) {
            bool anyPos = false;
            for (keel::usize q = 0; q < wl.numel(); ++q) {
                const keel::f64 wv = wl.elemAsDouble(q);
                if (!keel::is_finite(wv) || wv < 0.0) okVal = false;
                if (wv > 0.0) anyPos = true;
            }
            if (!anyPos) okVal = false;
        }
        if (!okVal)
            throw Error(keel::format("{}: function-handle window must be "
                                     "a positive scalar or 2-element nonnegative finite vector", fn),
                        0, 0, fn, "", keel::format("numkit:{}:functionHandleInvalidWindow", fn));
        if (wl.numel() == 2) {
            fhA = wl.elemAsDouble(0);
            fhB = wl.elemAsDouble(1);
            fhTwoElem = true;
        } else {
            fhA = fhB = wl.elemAsDouble(0);
            fhTwoElem = false;
        }
        i = 2;
    } else if (isStringValue(in[0])) {
        const keel::i32 mhit = argcheck::matchStringChoice(in[0], methods);
        if (mhit < 0) {
            keel::String in0Str = in[0].toString();
            throw Error(keel::format("{}: fill method must be one of "
                                     "'constant', 'previous', 'next', 'nearest', 'linear', "
                                     "'spline', 'pchip', 'makima', 'movmean', 'movmedian', "
                                     "'knn', or a function handle (got '{}'; ambiguous or unrecognized)",
                                     fn, in0Str.as_ref()),
                        0, 0, fn, "", keel::format("numkit:{}:methodInvalid", fn));
        }
        m.assign(methods[keel::as<keel::usize>(mhit)]);
        if (m.as_ref() == "constant") {
            if (in.size() < 2)
                throw Error(keel::format("{}: specify a fill value after the 'constant' method", fn),
                            0, 0, fn, "", keel::format("numkit:{}:constantInput", fn));
            ++i;
        } else if (m.as_ref() == "movmean" || m.as_ref() == "movmedian") {
            if (in.size() < 2)
                throw Error(keel::format("{}: specify a window length after the '{}' method",
                                         fn, m.as_ref()),
                            0, 0, fn, "", keel::format("numkit:{}:windowInput", fn));
            parseWindowHalfSpans(in[1], fn, hb, hf, &hbSpan, &hfSpan, &winTwoElem);
            ++i;
        } else if (m.as_ref() == "knn") {
            if (in.size() >= 2 && in[1].isNumeric()) {
                const Value &kv = in[1];
                const keel::f64 kd = (kv.numel() == 1 && !kv.isComplex())
                                      ? kv.elemAsDouble(0) : -1.0;
                if (!(kd >= 1.0) || keel::floor(kd) != kd || !keel::is_finite(kd))
                    throw Error(keel::format("{}: number of nearest neighbors k "
                                             "must be a positive integer scalar", fn),
                                0, 0, fn, "", keel::format("numkit:{}:invalidK", fn));
                knnK = keel::as<keel::usize>(kd);
                ++i;
            }
        }
    } else {
        throw Error(keel::format("{}: fill method must be a string or function handle", fn),
                    0, 0, fn, "", keel::format("numkit:{}:methodInvalid", fn));
    }

    keel::i32 dim = 0;
    if (i < in.size() && !isStringValue(in[i]) &&
        (in[i].isNumeric() || in[i].isLogical())) {
        const Value &dv = in[i];
        const keel::f64 dd = (dv.numel() == 1 && !dv.isComplex())
                              ? dv.elemAsDouble(0) : 0.0;
        if (keel::floor(dd) != dd || !(dd >= 1.0) || !keel::is_finite(dd))
            throw Error(keel::format("{}: dimension must be a positive integer scalar", fn),
                        0, 0, fn, "", keel::format("numkit:{}:dimensionInvalid", fn));
        dim = keel::as<keel::i32>(dd);
        ++i;
    }

    static constexpr keel::StringRef kFmNv[] = {
        "endvalues", "datavariables", "replacevalues", "samplepoints",
        "missinglocations", "maxgap", "distance"};
    const keel::ArrayRef<keel::StringRef> nvNames = keel::ArrayRef<keel::StringRef>(kFmNv);
    const Value *constRaw = (m.as_ref() == "constant") ? &in[1] : nullptr;
    const Value *endRaw = nullptr;
    keel::i32 endMode = 0;
    bool haveEnd = false;
    keel::f64 endConst = 0.0;
    const Value *missingLocations = nullptr;
    const Value *samplePointsRaw = nullptr;
    keel::f64 maxGap = keel::Limits<keel::f64>::infinity();
    bool hasMaxGap = false;
    keel::String knnDist = keel::String::from("euclidean");
    const Value *distFnVal = nullptr;

    if ((in.size() - i) % 2 != 0)
        throw Error(keel::format("{}: each parameter name needs a value "
                                 "(unmatched value in the name-value list)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:nameValuePairs", fn));
    for (; i + 1 < in.size(); i += 2) {
        if (!isStringValue(in[i]))
            throw Error(keel::format("{}: expected a parameter name", fn),
                        0, 0, fn, "", keel::format("numkit:{}:nameValuePairs", fn));
        const keel::i32 hit = argcheck::matchStringChoice(in[i], nvNames);
        if (hit < 0) {
            keel::String iniStr = in[i].toString();
            throw Error(keel::format("{}: unrecognized parameter name '{}'",
                                     fn, iniStr.as_ref()),
                        0, 0, fn, "", keel::format("numkit:{}:nameValueNames", fn));
        }
        const keel::StringRef name = nvNames[keel::as<keel::usize>(hit)];
        const Value &v = in[i + 1];
        if (name == "endvalues") {
            if (m.as_ref() == "knn")
                throw Error(keel::format("{}: 'EndValues' is not supported for the 'knn' method", fn),
                            0, 0, fn, "", keel::format("numkit:{}:unsupportedNVPair", fn));
            haveEnd = true;
            if (isStringValue(v)) {
                static constexpr keel::StringRef kEndModes[] = {
                    "extrap", "previous", "next", "nearest", "none"};
                const keel::i32 eh = argcheck::matchStringChoice(
                    v, keel::ArrayRef<keel::StringRef>(kEndModes));
                if (eh < 0)
                    throw Error(keel::format("{}: 'EndValues' must be "
                                             "'extrap', 'previous', 'next', 'nearest', "
                                             "'none', or a numeric constant", fn),
                                0, 0, fn, "", keel::format("numkit:{}:endValuesInvalid", fn));
                endMode = (eh == 0) ? 0 : (eh == 4) ? 1 : (eh == 3) ? 2 : (eh == 1) ? 3 : 4;
            } else {
                endMode = 5;
                endRaw = &v;
            }
        } else if (name == "missinglocations") {
            if (!v.isLogical() || v.numel() != A.numel() ||
                v.dims().dim(0) != A.dims().dim(0))
                throw Error(keel::format("{}: 'MissingLocations' must be "
                                         "a logical array the same size as the input", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badMissingLocations", fn));
            missingLocations = &v;
        } else if (name == "samplepoints") {
            if (m.as_ref() == "knn")
                throw Error(keel::format("{}: 'SamplePoints' is not supported for the 'knn' method", fn),
                            0, 0, fn, "", keel::format("numkit:{}:unsupportedNVPair", fn));
            samplePointsRaw = &v;
        } else if (name == "maxgap") {
            if (m.as_ref() == "knn")
                throw Error(keel::format("{}: 'MaxGap' is not supported for the 'knn' method", fn),
                            0, 0, fn, "", keel::format("numkit:{}:unsupportedNVPair", fn));
            if (!v.isNumeric() || v.isComplex() || v.numel() != 1 ||
                keel::is_nan(v.elemAsDouble(0)) || !(v.elemAsDouble(0) > 0.0))
                throw Error(keel::format("{}: 'MaxGap' must be a positive real scalar", fn),
                            0, 0, fn, "", keel::format("numkit:{}:maxGapInvalid", fn));
            maxGap = v.elemAsDouble(0);
            hasMaxGap = true;
        } else if (name == "distance") {
            if (m.as_ref() != "knn")
                throw Error(keel::format("{}: 'Distance' is supported only for the 'knn' method", fn),
                            0, 0, fn, "", keel::format("numkit:{}:distanceNonKNNMethod", fn));
            if (isStringValue(v)) {
                static constexpr keel::StringRef kDist[] = {"euclidean", "seuclidean"};
                const keel::i32 dh = argcheck::matchStringChoice(
                    v, keel::ArrayRef<keel::StringRef>(kDist));
                if (dh < 0)
                    throw Error(keel::format("{}: 'Distance' must be "
                                             "'euclidean', 'seuclidean', or a function handle", fn),
                                0, 0, fn, "", keel::format("numkit:{}:invalidDistance", fn));
                knnDist.assign(kDist[keel::as<keel::usize>(dh)]);
                distFnVal = nullptr;
            } else if (v.isFuncHandle()) {
                distFnVal = &v;
            } else {
                throw Error(keel::format("{}: 'Distance' must be "
                                         "'euclidean', 'seuclidean', or a function handle", fn),
                            0, 0, fn, "", keel::format("numkit:{}:invalidDistance", fn));
            }
        } else {
            throw Error(keel::format("{}: '{}' is supported only for table inputs", fn, name),
                        0, 0, fn, "", keel::format("numkit:{}:tableOnly", fn));
        }
    }

    if (missingLocations && hasMaxGap)
        throw Error(keel::format("{}: 'MaxGap' and 'MissingLocations' cannot be specified together", fn),
                    0, 0, fn, "", keel::format("numkit:{}:maxGapMissingLocations", fn));

    if (dim == 0) {
        dim = 1;
        if (A.dims().ndim() >= 2 && A.dims().dim(0) == 1 && A.dims().dim(1) > 1)
            dim = 2;
    }
    const keel::usize r = keel::as<keel::usize>(A.dims().dim(0));
    const keel::usize c = (A.dims().ndim() >= 2) ? keel::as<keel::usize>(A.dims().dim(1)) : 1;
    const bool along2 = (dim == 2 && A.dims().ndim() >= 2);
    const keel::usize runLen = along2 ? c : r;
    const keel::usize nRuns = along2 ? r : c;

    keel::Array<keel::f64> samplePoints;
    if (samplePointsRaw) {
        samplePoints = validateSamplePoints(
            *samplePointsRaw, runLen, A.numel() == 0, false, fn);
    }

    const bool complex = (at == ValueType::COMPLEX);
    const bool outComplex = complex ||
                            (constRaw && constRaw->isComplex()) ||
                            (endRaw && endRaw->isComplex());
    keel::Array<keel::f64> constVals, constImag;
    if (constRaw) {
        if (outComplex) constImag.resize(1, 0.0);
        constVals = parseConstants(*constRaw, nRuns, fn, "",
                                   outComplex ? &constImag : nullptr);
    }
    keel::Array<keel::f64> endVals, endImag;
    if (endRaw) {
        if (outComplex) endImag.resize(1, 0.0);
        endVals = parseConstants(*endRaw, nRuns, fn, "Extrap",
                                 outComplex ? &endImag : nullptr);
        endConst = endVals[0];
    }

    const bool floaty = (at == ValueType::DOUBLE || at == ValueType::SINGLE ||
                         at == ValueType::COMPLEX);
    if (m.as_ref() == "knn" && !floaty && !distFnVal)
        throw Error(keel::format("{}: built-in 'knn' distances require floating-point input", fn),
                    0, 0, fn, "", keel::format("numkit:{}:distanceNonFloatsNotSupported", fn));
    FillMissingOut out;
    if (!floaty || A.numel() == 0) {
        out.B = A;
        if (wantFilled) {
            Value f = Value::matrix(r, c, ValueType::LOGICAL, mr);
            keel::fill_n(f.logicalDataMut(), f.numel(), keel::u8{0});
            out.filled = keel::move(f);
        }
        return out;
    }

    const bool single = (at == ValueType::SINGLE) && !outComplex;
    Value B = outComplex ? Value::matrix(r, c, ValueType::COMPLEX, mr)
             : single    ? Value::matrix(r, c, ValueType::SINGLE, mr)
                         : Value::matrix(r, c, ValueType::DOUBLE, mr);
    Value filledMap = wantFilled ? Value::matrix(r, c, ValueType::LOGICAL, mr) : Value();
    keel::u8 *fmd = wantFilled ? filledMap.logicalDataMut() : nullptr;
    if (fmd) keel::fill_n(fmd, A.numel(), keel::u8{0});

    keel::Array<keel::u8> missMap(A.numel(), 0);
    if (missingLocations) {
        const keel::u8 *lm = missingLocations->logicalData();
        keel::copy(lm, lm + A.numel(), missMap.begin());
    } else if (complex) {
        const keel::c64 *z = A.complexData();
        for (keel::usize j = 0; j < A.numel(); ++j)
            missMap[j] = (keel::is_nan(z[j].real()) || keel::is_nan(z[j].imag())) ? 1 : 0;
    } else {
        for (keel::usize j = 0; j < A.numel(); ++j)
            missMap[j] = keel::is_nan(A.elemAsDouble(j)) ? 1 : 0;
    }

    if (m.as_ref() == "knn") {
        for (keel::usize j = 0; j < A.numel(); ++j) {
            if (outComplex)
                B.complexDataMut()[j] = complex ? A.complexData()[j]
                                                : keel::c64(A.elemAsDouble(j), 0.0);
            else if (single)
                B.singleDataMut()[j] = keel::as<keel::f32>(A.elemAsDouble(j));
            else
                B.doubleDataMut()[j] = A.elemAsDouble(j);
        }
        if (dim > 2) {
            out.B = keel::move(B);
            out.filled = keel::move(filledMap);
            return out;
        }
        const bool transpose = (dim == 2);
        const keel::usize M = transpose ? c : r;
        const keel::usize N = transpose ? r : c;
        auto linAt = [&](keel::usize row, keel::usize col) -> keel::usize {
            return transpose ? (col + row * r) : (row + col * r);
        };
        auto reAt = [&](keel::usize row, keel::usize col) -> keel::f64 {
            const keel::usize idx = linAt(row, col);
            return complex ? A.complexData()[idx].real() : A.elemAsDouble(idx);
        };
        auto imAt = [&](keel::usize row, keel::usize col) -> keel::f64 {
            if (!complex) return 0.0;
            return A.complexData()[linAt(row, col)].imag();
        };

        keel::Array<keel::f64> scale(N, 1.0);
        if (!distFnVal && knnDist.as_ref() == "seuclidean") {
            for (keel::usize col = 0; col < N; ++col) {
                keel::f64 mRe = 0.0, mIm = 0.0;
                keel::usize cnt = 0;
                for (keel::usize row = 0; row < M; ++row) {
                    if (!missMap[linAt(row, col)]) {
                        mRe += reAt(row, col);
                        mIm += imAt(row, col);
                        ++cnt;
                    }
                }
                if (cnt < 2) {
                    scale[col] = 0.0;
                } else {
                    mRe /= keel::f64(cnt);
                    mIm /= keel::f64(cnt);
                    keel::f64 ss = 0.0;
                    for (keel::usize row = 0; row < M; ++row) {
                        if (!missMap[linAt(row, col)]) {
                            const keel::f64 dr = reAt(row, col) - mRe;
                            const keel::f64 di = imAt(row, col) - mIm;
                            ss += dr * dr + di * di;
                        }
                    }
                    scale[col] = keel::sqrt(ss / keel::f64(cnt - 1));
                }
            }
        }

        const keel::f64 nanv = keel::Limits<keel::f64>::quiet_nan();
        keel::Array<keel::f64> dists(M, nanv);
        keel::Array<keel::usize> ord(M);
        for (keel::usize ii = 0; ii < M; ++ii) {
            bool anyMiss = false, allMiss = true;
            for (keel::usize col = 0; col < N; ++col) {
                if (missMap[linAt(ii, col)]) anyMiss = true;
                else                         allMiss = false;
            }
            if (!anyMiss || allMiss) continue;

            for (keel::usize jj = 0; jj < M; ++jj) {
                if (jj == ii) {
                    dists[jj] = nanv;
                    continue;
                }
                if (distFnVal) {
                    if (!callFn)
                        throw Error(keel::format("{}: custom distance function handle requires an execution context", fn),
                                    0, 0, fn, "", keel::format("numkit:{}:invalidCustomDistance", fn));
                    Value X2 = outComplex ? Value::matrix(2, N, ValueType::COMPLEX, mr)
                                          : Value::matrix(2, N, ValueType::DOUBLE, mr);
                    Value M2 = Value::matrix(2, N, ValueType::LOGICAL, mr);
                    for (keel::usize col = 0; col < N; ++col) {
                        if (outComplex) {
                            X2.complexDataMut()[0 + col * 2] = keel::c64(reAt(ii, col), imAt(ii, col));
                            X2.complexDataMut()[1 + col * 2] = keel::c64(reAt(jj, col), imAt(jj, col));
                        } else {
                            X2.doubleDataMut()[0 + col * 2] = reAt(ii, col);
                            X2.doubleDataMut()[1 + col * 2] = reAt(jj, col);
                        }
                        M2.logicalDataMut()[0 + col * 2] = missMap[linAt(ii, col)];
                        M2.logicalDataMut()[1 + col * 2] = missMap[linAt(jj, col)];
                    }
                    Value fargs[2] = {keel::move(X2), keel::move(M2)};
                    Value dv = callFn(*distFnVal, keel::ArrayRef<Value>(fargs, 2));
                    if (!dv.isNumeric() || dv.isComplex() || dv.numel() != 1)
                        throw Error(keel::format("{}: custom distance function must return a real scalar", fn),
                                    0, 0, fn, "", keel::format("numkit:{}:invalidCustomDistance", fn));
                    dists[jj] = dv.elemAsDouble(0);
                } else {
                    keel::f64 sumSq = 0.0;
                    for (keel::usize col = 0; col < N; ++col) {
                        if (missMap[linAt(ii, col)]) continue;
                        if (missMap[linAt(jj, col)]) {
                            sumSq = nanv;
                            break;
                        }
                        const keel::f64 dr = reAt(ii, col) - reAt(jj, col);
                        const keel::f64 di = imAt(ii, col) - imAt(jj, col);
                        const keel::f64 d2 = dr * dr + di * di;
                        if (knnDist.as_ref() == "seuclidean") {
                            const keel::f64 sc = scale[col];
                            sumSq += d2 / (sc * sc);
                        } else {
                            sumSq += d2;
                        }
                    }
                    dists[jj] = keel::sqrt(sumSq);
                }
            }

            ord.clear();
            for (keel::usize jj = 0; jj < M; ++jj)
                if (!keel::is_nan(dists[jj])) ord.push_back(jj);
            keel::stable_sort(ord.begin(), ord.end(),
                              [&](keel::usize a, keel::usize b) { return dists[a] < dists[b]; });
            if (ord.empty()) continue;

            for (keel::usize col = 0; col < N; ++col) {
                const keel::usize dstLin = linAt(ii, col);
                if (!missMap[dstLin]) continue;
                keel::f64 sumRe = 0.0, sumIm = 0.0;
                keel::usize used = 0;
                for (keel::usize cand : ord) {
                    if (!missMap[linAt(cand, col)]) {
                        sumRe += reAt(cand, col);
                        sumIm += imAt(cand, col);
                        if (++used == knnK) break;
                    }
                }
                if (used > 0) {
                    const keel::f64 fRe = sumRe / keel::f64(used);
                    const keel::f64 fIm = sumIm / keel::f64(used);
                    if (outComplex)      B.complexDataMut()[dstLin] = keel::c64(fRe, fIm);
                    else if (single)     B.singleDataMut()[dstLin] = keel::as<keel::f32>(fRe);
                    else                 B.doubleDataMut()[dstLin] = fRe;
                    if (fmd) fmd[dstLin] = 1;
                }
            }
        }
        out.B = keel::move(B);
        out.filled = keel::move(filledMap);
        return out;
    }

    const keel::f64 nanv = keel::Limits<keel::f64>::quiet_nan();
    const bool useSp = !samplePoints.empty();
    keel::Array<keel::f64> sVec(runLen);
    for (keel::usize j = 0; j < runLen; ++j)
        sVec[j] = useSp ? samplePoints[j] : keel::as<keel::f64>(j + 1);
    const keel::f64 *spPtr = useSp ? sVec.data() : nullptr;

    keel::Array<keel::f64> re(runLen), im(runLen, 0.0), origRe(runLen), origIm(runLen, 0.0);
    keel::Array<keel::u8> ma(runLen), maBeforeInterp(runLen), origMiss(runLen);

    auto removeLargeGapsSlice = [&](keel::Array<keel::u8> &mask) {
        if (!keel::is_finite(maxGap) || runLen == 0) return;
        keel::usize j = 0;
        while (j < runLen) {
            if (!mask[j]) { ++j; continue; }
            keel::usize k = j;
            while (k + 1 < runLen && mask[k + 1]) ++k;
            const keel::f64 leftX = (j == 0) ? sVec[0] : sVec[j - 1];
            const keel::f64 rightX = (k + 1 == runLen) ? sVec[runLen - 1] : sVec[k + 1];
            if (!(leftX + maxGap >= rightX)) {
                for (keel::usize q = j; q <= k; ++q) mask[q] = 0;
            }
            j = k + 1;
        }
    };

    for (keel::usize k = 0; k < nRuns; ++k) {
        const keel::f64 cv = (constVals.size() > 1) ? constVals[k]
                           : (constVals.empty() ? 0.0 : constVals[0]);
        const keel::f64 cim = (outComplex && constImag.size() > 1)
                                ? constImag[k]
                                : (outComplex && !constImag.empty() ? constImag[0] : 0.0);
        const keel::f64 evRe = (endVals.size() > 1) ? endVals[k]
                             : (endVals.empty() ? endConst : endVals[0]);
        const keel::f64 evIm = (outComplex && endImag.size() > 1)
                                 ? endImag[k]
                                 : (outComplex && !endImag.empty() ? endImag[0] : 0.0);

        keel::usize numNonMissing = 0;
        for (keel::usize j = 0; j < runLen; ++j) {
            const keel::usize lin = along2 ? k + j * r : k * runLen + j;
            if (complex) {
                const keel::c64 z = A.complexData()[lin];
                re[j] = z.real();
                im[j] = z.imag();
            } else {
                re[j] = A.elemAsDouble(lin);
                im[j] = 0.0;
            }
            origRe[j] = re[j];
            origIm[j] = im[j];
            origMiss[j] = missMap[lin];
            ma[j] = missMap[lin];
            if (!ma[j]) ++numNonMissing;
        }

        if (numNonMissing == 0) {
            if (!keel::is_finite(maxGap)) {
                if (isFnHandle && endMode == 0 && callFn) {
                    Value xs = Value::matrix(0, 1, ValueType::DOUBLE, mr);
                    Value ts = Value::matrix(0, 1, ValueType::DOUBLE, mr);
                    Value tq = Value::matrix(runLen, 1, ValueType::DOUBLE, mr);
                    for (keel::usize j = 0; j < runLen; ++j)
                        tq.doubleDataMut()[j] = sVec[j];
                    Value fargs[3] = {keel::move(xs), keel::move(ts), keel::move(tq)};
                    Value ytmp = callFn(*fhVal, keel::ArrayRef<Value>(fargs, 3));
                    if (ytmp.numel() == 1 || (ytmp.dims().isVector() && ytmp.numel() == runLen)) {
                        for (keel::usize j = 0; j < runLen; ++j) {
                            const keel::usize yi = (ytmp.numel() == 1) ? 0 : j;
                            re[j] = ytmp.elemAsDouble(yi);
                            if (ytmp.isComplex()) im[j] = ytmp.complexData()[yi].imag();
                        }
                    } else {
                        throw Error(keel::format("{}: function handle output must be a scalar or a vector matching the gap length", fn),
                                    0, 0, fn, "", keel::format("numkit:{}:functionHandleInvalidOutputSize", fn));
                    }
                } else if (endMode == 5) {
                    for (keel::usize j = 0; j < runLen; ++j) { re[j] = evRe; im[j] = evIm; }
                } else if (m.as_ref() == "constant" && endMode == 0) {
                    for (keel::usize j = 0; j < runLen; ++j) { re[j] = cv; im[j] = cim; }
                } else {
                    keel::fill(ma.begin(), ma.end(), keel::u8{0});
                }
            } else {
                keel::fill(ma.begin(), ma.end(), keel::u8{0});
            }
            for (keel::usize j = 0; j < runLen; ++j) {
                const keel::usize lin = along2 ? k + j * r : k * runLen + j;
                if (outComplex)      B.complexDataMut()[lin] = keel::c64(re[j], im[j]);
                else if (single)     B.singleDataMut()[lin] = keel::as<keel::f32>(re[j]);
                else                 B.doubleDataMut()[lin] = re[j];
                if (fmd) {
                    const bool stillNaN = keel::is_nan(re[j]) || (outComplex && keel::is_nan(im[j]));
                    fmd[lin] = (ma[j] && !stillNaN) ? 1 : 0;
                }
            }
            continue;
        }

        removeLargeGapsSlice(ma);
        maBeforeInterp.assign(ma.as_ref());

        keel::usize indBeg = 0;
        if (maBeforeInterp[0]) {
            while (indBeg < runLen && maBeforeInterp[indBeg]) ++indBeg;
        }
        keel::usize indEnd = runLen - 1;
        if (maBeforeInterp[runLen - 1]) {
            while (indEnd > 0 && maBeforeInterp[indEnd]) --indEnd;
        }

        if (isFnHandle) {
            if (!callFn)
                throw Error(keel::format("{}: function handle fill requires an execution context", fn),
                            0, 0, fn, "", keel::format("numkit:{}:functionHandleInput", fn));
            if (endMode != 0) {
                for (keel::usize j = 0; j < indBeg; ++j) ma[j] = 0;
                for (keel::usize j = indEnd + 1; j < runLen; ++j) ma[j] = 0;
            }
            const keel::f64 aSpan = fhTwoElem ? fhA : (useSp ? 0.5 * fhA : keel::floor(0.5 * fhA));
            const keel::f64 bSpan = fhTwoElem ? fhB : (useSp ? 0.5 * fhB : keel::floor(0.5 * fhB));
            keel::usize j0 = 0;
            while (j0 < runLen) {
                if (!ma[j0]) { ++j0; continue; }
                keel::usize j1 = j0;
                while (j1 + 1 < runLen && ma[j1 + 1]) ++j1;
                keel::Array<keel::usize> ind;
                for (keel::usize q = 0; q < runLen; ++q) {
                    if (origMiss[q]) continue;
                    bool inW = false;
                    if (useSp) {
                        inW = ((sVec[q] >= sVec[j0] - aSpan) && (sVec[q] < sVec[j0])) ||
                              ((sVec[q] > sVec[j1]) && (sVec[q] <= sVec[j1] + bSpan));
                    } else {
                        const keel::f64 q1 = keel::as<keel::f64>(q + 1);
                        const keel::f64 g0 = keel::as<keel::f64>(j0 + 1);
                        const keel::f64 g1 = keel::as<keel::f64>(j1 + 1);
                        inW = (q1 >= keel::ceil(g0 - aSpan) && q1 <= g0 - 1.0) ||
                              (q1 >= g1 + 1.0 && q1 <= keel::floor(g1 + bSpan));
                    }
                    if (inW) ind.push_back(q);
                }
                const keel::usize gapLen = j1 - j0 + 1;
                Value xs = outComplex ? Value::matrix(ind.size(), 1, ValueType::COMPLEX, mr)
                                      : Value::matrix(ind.size(), 1, ValueType::DOUBLE, mr);
                Value ts = Value::matrix(ind.size(), 1, ValueType::DOUBLE, mr);
                Value tq = Value::matrix(gapLen, 1, ValueType::DOUBLE, mr);
                for (keel::usize q = 0; q < ind.size(); ++q) {
                    if (outComplex)
                        xs.complexDataMut()[q] = keel::c64(origRe[ind[q]], origIm[ind[q]]);
                    else
                        xs.doubleDataMut()[q] = origRe[ind[q]];
                    ts.doubleDataMut()[q] = sVec[ind[q]];
                }
                for (keel::usize q = 0; q < gapLen; ++q)
                    tq.doubleDataMut()[q] = sVec[j0 + q];
                Value fargs[3] = {keel::move(xs), keel::move(ts), keel::move(tq)};
                Value ytmp = callFn(*fhVal, keel::ArrayRef<Value>(fargs, 3));
                if (!(ytmp.numel() == 1 || (ytmp.dims().isVector() && ytmp.numel() == gapLen)))
                    throw Error(keel::format("{}: function handle output must be a scalar or a vector matching the gap length", fn),
                                0, 0, fn, "", keel::format("numkit:{}:functionHandleInvalidOutputSize", fn));
                for (keel::usize q = 0; q < gapLen; ++q) {
                    const keel::usize yi = (ytmp.numel() == 1) ? 0 : q;
                    re[j0 + q] = ytmp.elemAsDouble(yi);
                    if (ytmp.isComplex())
                        im[j0 + q] = ytmp.complexData()[yi].imag();
                }
                j0 = j1 + 1;
            }
        } else if (m.as_ref() == "constant") {
            for (keel::usize j = 0; j < runLen; ++j) {
                if (ma[j]) { re[j] = cv; im[j] = cim; }
            }
        } else if (m.as_ref() == "movmean" || m.as_ref() == "movmedian") {
            const bool isMean = (m.as_ref() == "movmean");
            keel::Array<keel::f64> winRe, winIm;
            for (keel::usize j = 0; j < runLen; ++j) {
                if (!ma[j]) continue;
                winRe.clear();
                winIm.clear();
                if (useSp) {
                    const keel::f64 loS = sVec[j] - hbSpan;
                    const keel::f64 hiS = sVec[j] + hfSpan;
                    for (keel::usize q = 0; q < runLen; ++q) {
                        const bool inW = winTwoElem
                                             ? (sVec[q] >= loS && sVec[q] <= hiS)
                                             : (sVec[q] >= loS && sVec[q] < hiS);
                        if (inW && !origMiss[q]) {
                            winRe.push_back(origRe[q]);
                            if (outComplex) winIm.push_back(origIm[q]);
                        }
                    }
                } else {
                    keel::i64 lo = keel::as<keel::i64>(j) - hb; if (lo < 0) lo = 0;
                    keel::i64 hi = keel::as<keel::i64>(j) + hf;
                    if (hi > keel::as<keel::i64>(runLen) - 1)
                        hi = keel::as<keel::i64>(runLen) - 1;
                    for (keel::i64 q = lo; q <= hi; ++q) {
                        const keel::usize qi = keel::as<keel::usize>(q);
                        if (!origMiss[qi]) {
                            winRe.push_back(origRe[qi]);
                            if (outComplex) winIm.push_back(origIm[qi]);
                        }
                    }
                }
                if (winRe.empty()) continue;
                if (isMean) {
                    keel::f64 s = 0.0;
                    for (keel::f64 vv : winRe) s += vv;
                    re[j] = s / keel::f64(winRe.size());
                    if (outComplex) {
                        keel::f64 si = 0.0;
                        for (keel::f64 vv : winIm) si += vv;
                        im[j] = si / keel::f64(winIm.size());
                    }
                } else {
                    keel::sort(winRe.begin(), winRe.end());
                    const keel::usize k2 = winRe.size();
                    re[j] = (k2 % 2 == 1) ? winRe[k2 / 2]
                                          : 0.5 * (winRe[k2 / 2 - 1] + winRe[k2 / 2]);
                    if (outComplex) {
                        keel::sort(winIm.begin(), winIm.end());
                        im[j] = (k2 % 2 == 1) ? winIm[k2 / 2]
                                              : 0.5 * (winIm[k2 / 2 - 1] + winIm[k2 / 2]);
                    }
                }
            }
        } else {
            keel::Array<keel::f64> workRe(runLen), workIm(runLen, 0.0);
            for (keel::usize j = 0; j < runLen; ++j) {
                workRe[j] = origMiss[j] ? nanv : origRe[j];
                if (outComplex) workIm[j] = origMiss[j] ? nanv : origIm[j];
            }
            fill_one_column(workRe.data(), runLen, m.as_ref(), 0.0, spPtr, mr);
            if (outComplex)
                fill_one_column(workIm.data(), runLen, m.as_ref(), 0.0, spPtr, mr);
            for (keel::usize j = 0; j < runLen; ++j) {
                if (ma[j]) {
                    re[j] = workRe[j];
                    if (outComplex) im[j] = workIm[j];
                }
            }
        }

        if (haveEnd && (indBeg > 0 || indEnd + 1 < runLen)) {
            auto applyEndAt = [&](keel::usize j, bool leading) {
                if (endMode == 1) {
                    re[j] = origRe[j]; im[j] = origIm[j]; ma[j] = 0;
                } else if (endMode == 2) {
                    const keel::usize src = leading ? indBeg : indEnd;
                    re[j] = origRe[src]; im[j] = origIm[src]; ma[j] = 1;
                } else if (endMode == 3) {
                    if (leading) { re[j] = origRe[j]; im[j] = origIm[j]; ma[j] = 0; }
                    else         { re[j] = origRe[indEnd]; im[j] = origIm[indEnd]; ma[j] = 1; }
                } else if (endMode == 4) {
                    if (leading) { re[j] = origRe[indBeg]; im[j] = origIm[indBeg]; ma[j] = 1; }
                    else         { re[j] = origRe[j]; im[j] = origIm[j]; ma[j] = 0; }
                } else if (endMode == 5) {
                    re[j] = evRe; im[j] = evIm; ma[j] = 1;
                }
            };
            for (keel::usize j = 0; j < indBeg; ++j) applyEndAt(j, true);
            for (keel::usize j = indEnd + 1; j < runLen; ++j) applyEndAt(j, false);
        }

        for (keel::usize j = 0; j < runLen; ++j) {
            const keel::usize lin = along2 ? k + j * r : k * runLen + j;
            if (outComplex)      B.complexDataMut()[lin] = keel::c64(re[j], im[j]);
            else if (single)     B.singleDataMut()[lin] = keel::as<keel::f32>(re[j]);
            else                 B.doubleDataMut()[lin] = re[j];
            if (fmd) {
                const bool stillNaN = keel::is_nan(re[j]) || (outComplex && keel::is_nan(im[j]));
                fmd[lin] = (ma[j] && !stillNaN) ? 1 : 0;
            }
        }
    }
    out.B = keel::move(B);
    out.filled = keel::move(filledMap);
    return out;
}

} // namespace numkit::stats
