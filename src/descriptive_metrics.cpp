// modules/stats/src/descriptive_metrics.cpp
//
// Summary metrics and order-based statistics: bounds, iqr, maxk, mink, rmse,
// mape, range, mad, geomean, harmmean, moment, trimmean.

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
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/tensor_ops.hpp>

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

[[nodiscard]] Value flattenToRow(const Value &x, keel::Allocator *mr)
{
    if (x.numel() == 0u)
        return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    return orientVector(numkit::coerce::toDoubleValue(x, mr), /*asColumn=*/false, mr);
}

template <typename Fn>
[[nodiscard]] Value runDimAllOrVecdim(const Value &x, const Value &dimArg, keel::StringRef fn,
                                      keel::StringRef badFlagTag, Fn &&reduceDim, keel::Allocator *mr)
{
    keel::i32 dim = 0;
    bool flatten = false;
    vecdim::DimSet vecdimSet;
    if (!dimArg.isUnset() && !dimArg.isEmpty()) {
        if (dimArg.isText()) {
            keel::String s = dimArg.toString();
            s.to_ascii_lower_in_place();
            if (s.as_ref() == "all") flatten = true;
            else throw Error(keel::format("{}: unknown flag '{}'", fn, s.as_ref()),
                             0, 0, fn, "", badFlagTag);
        } else if (dimArg.numel() == 1u) {
            dim = argcheck::dimArg(dimArg, fn);
        } else {
            vecdim::DimSet set = vecdim::parseDimSet(dimArg, fn);
            if (vecdim::coversAllDims(set, x)) flatten = true;
            else vecdimSet = keel::move(set);
        }
    }
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        const keel::i32 lastd = keel::as<keel::i32>(c.dims().ndim());
        return vecdim::expandReduced(reduceDim(c, lastd), x, vecdimSet, mr);
    }
    if (flatten) return reduceDim(flattenToRow(x, mr), 2);
    return reduceDim(x, dim);
}

// ── bounds ────────────────────────────────────────────────────────────────────

[[nodiscard]] keel::f64 sliceExtreme(const keel::f64 *s, keel::usize n, bool wantMax, bool omitNan) noexcept
{
    if (n == 0u) return keel::kNaN;
    if (!omitNan) {
        const bool anyNaN = keel::any_of(keel::ArrayRef<keel::f64>(s, n),
                                         [](keel::f64 v) noexcept { return keel::is_nan(v); });
        if (anyNaN) return keel::kNaN;
        const auto *it = wantMax ? keel::max_element(s, s + n) : keel::min_element(s, s + n);
        return *it;
    }
    return wantMax ? keel::vmath::nan_max<keel::f64>(s, n) : keel::vmath::nan_min<keel::f64>(s, n);
}

ValueType boundsOutputType(const Value &x) noexcept
{
    const ValueType vt = x.type();
    if (x.isNumeric() || vt == ValueType::COMPLEX || vt == ValueType::COMPLEX_SINGLE)
        return vt;
    return ValueType::DOUBLE;
}

void boundsOne(const Value &x, keel::i32 dim, bool omitNan, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const ValueType outVt = boundsOutputType(x);
    if (x.isEmpty()) {
        const keel::i32 opDim = (dim < 1) ? numkit::firstNonSingletonDim(x) : dim;
        const auto &dd = x.dims();
        const keel::i32 nd = keel::max<keel::i32>(2, dd.ndim());
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> shape(nd, scratch.allocator());
        eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
            const keel::usize ext = (keel::as<keel::i32>(i) < dd.ndim()) ? dd.dim(keel::as<keel::i32>(i)) : 1u;
            shape[i] = (keel::as<keel::i32>(i) + 1 == opDim) ? ((ext == 0u) ? 0u : 1u) : ext;
        });
        outs[0] = Value::matrixND(shape.data(), nd, outVt, mr);
        if (outs.size() > 1u) outs[1] = Value::matrixND(shape.data(), nd, outVt, mr);
        return;
    }

    const keel::i32 d = numkit::resolveDim(x, dim, "bounds");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto shape = numkit::outShapeForDimND(x, d, scratch.allocator());
    const Dims outDims(shape.data(), keel::as<keel::i32>(shape.size()));
    const numkit::BnoExtent bno = numkit::bnoExtentForDim(x.dims(), d);
    const auto mode = keel::vmath::MinMaxCompareMode::Auto;
    outs[0] = numkit::createForDimsUninit(outDims, outVt, mr);
    if (outs.size() > 1u) outs[1] = numkit::createForDimsUninit(outDims, outVt, mr);

    if (outVt == ValueType::COMPLEX_SINGLE) {
        const auto xv = coerce::viewComplexSingle(x, scratch);
        keel::vmath::reduce_minmax_complex_bno(xv.data(), bno.B, bno.N, bno.O, false, omitNan, outs[0].dataMut<keel::c32>(), nullptr, mode);
        if (outs.size() > 1u)
            keel::vmath::reduce_minmax_complex_bno(xv.data(), bno.B, bno.N, bno.O, true, omitNan, outs[1].dataMut<keel::c32>(), nullptr, mode);
    } else if (outVt == ValueType::COMPLEX) {
        const auto xv = coerce::viewComplex(x, scratch);
        keel::vmath::reduce_minmax_complex_bno(xv.data(), bno.B, bno.N, bno.O, false, omitNan, outs[0].dataMut<keel::c64>(), nullptr, mode);
        if (outs.size() > 1u)
            keel::vmath::reduce_minmax_complex_bno(xv.data(), bno.B, bno.N, bno.O, true, omitNan, outs[1].dataMut<keel::c64>(), nullptr, mode);
    } else if (x.isNumeric() && !x.isComplex()) {
        numkit::dispatchRealNumericType(outVt, [&](auto tag) {
            using T = decltype(tag);
            const T *src = x.data<T>();
            keel::vmath::reduce_minmax_bno<T>(src, bno.B, bno.N, bno.O, false, omitNan, outs[0].dataMut<T>(), nullptr, 6u, mode);
            if (outs.size() > 1u)
                keel::vmath::reduce_minmax_bno<T>(src, bno.B, bno.N, bno.O, true, omitNan, outs[1].dataMut<T>(), nullptr, 6u, mode);
        });
    } else {
        const auto xv = coerce::viewDouble(x, scratch);
        keel::vmath::reduce_minmax_bno<keel::f64>(xv.data(), bno.B, bno.N, bno.O, false, omitNan, outs[0].dataMut<keel::f64>(), nullptr, 6u, mode);
        if (outs.size() > 1u)
            keel::vmath::reduce_minmax_bno<keel::f64>(xv.data(), bno.B, bno.N, bno.O, true, omitNan, outs[1].dataMut<keel::f64>(), nullptr, 6u, mode);
    }
}

[[nodiscard]] bool parseBoundsNanFlag(const Value &v, bool &omitNan)
{
    if (!v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s.as_ref() == "omitnan" || s.as_ref() == "omitmissing") { omitNan = true; return true; }
    if (s.as_ref() == "includenan" || s.as_ref() == "includemissing") { omitNan = false; return true; }
    return false;
}

// ── maxk / mink ───────────────────────────────────────────────────────────────

[[nodiscard]] bool topKIsNaN(keel::f64 v) noexcept { return keel::is_nan(v); }
[[nodiscard]] bool topKIsNaN(keel::c64 z) noexcept { return keel::is_nan(z.real()) || keel::is_nan(z.imag()); }

[[nodiscard]] bool topKLess(keel::f64 a, keel::f64 b, bool ascending, bool byAbs) noexcept
{
    if (topKIsNaN(a)) return false;
    if (topKIsNaN(b)) return true;
    const keel::f64 ka = byAbs ? keel::abs(a) : a;
    const keel::f64 kb = byAbs ? keel::abs(b) : b;
    return ascending ? (ka < kb) : (ka > kb);
}

[[nodiscard]] bool topKLess(keel::c64 a, keel::c64 b, bool ascending, bool byAbs) noexcept
{
    if (topKIsNaN(a)) return false;
    if (topKIsNaN(b)) return true;
    const keel::f64 p1 = byAbs ? keel::abs(a) : a.real();
    const keel::f64 p2 = byAbs ? keel::abs(b) : b.real();
    if (p1 != p2) return ascending ? (p1 < p2) : (p1 > p2);
    const keel::f64 s1 = byAbs ? keel::atan2(a.imag(), a.real()) : a.imag();
    const keel::f64 s2 = byAbs ? keel::atan2(b.imag(), b.real()) : b.imag();
    return ascending ? (s1 < s2) : (s1 > s2);
}

template <typename T>
void topKOrderSlice(keel::ArrayRef<T> inS, bool ascending, bool byAbs, keel::Array<keel::usize> &ord)
{
    ord.resize(inS.size());
    keel::iota(ord.begin(), ord.end(), keel::usize{0u});
    keel::stable_sort(ord.begin(), ord.end(), [&](keel::usize ia, keel::usize ib) {
        return topKLess(inS[ia], inS[ib], ascending, byAbs);
    });
}

template <typename T>
void runTopKSlices(const Dims &dd, keel::i32 d, keel::usize k, keel::ArrayRef<T> src,
                   bool ascending, bool byAbs, keel::MutArrayRef<T> outDst,
                   keel::f64 *idxDst, keel::usize idxNumel, keel::Allocator *alloc)
{
    keel::Array<keel::usize> ord(alloc);
    numkit::transformSlicesAlongDim<T, T>(dd, d, k, src, outDst,
        [&](keel::usize, keel::ArrayRef<T> inS, keel::MutArrayRef<T> outS) {
            topKOrderSlice(inS, ascending, byAbs, ord);
            keel::transform(ord.as_ref().slice(0u, k), [&](keel::usize p) noexcept { return inS[p]; }, outS);
        });
    if (idxDst != nullptr) {
        numkit::transformSlicesAlongDim<T, keel::f64>(dd, d, k, src, keel::MutArrayRef<keel::f64>(idxDst, idxNumel),
            [&](keel::usize, keel::ArrayRef<T> inS, keel::MutArrayRef<keel::f64> outS) {
                topKOrderSlice(inS, ascending, byAbs, ord);
                keel::transform(ord.as_ref().slice(0u, k),
                                [](keel::usize p) noexcept { return keel::as<keel::f64>(p + 1u); }, outS);
            });
    }
}

void topKImpl(const Value &x, const Value &kArg, keel::ArrayRef<Value> opts,
              bool ascending, keel::StringRef fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i64 k64 = argcheck::expectedInteger(
        argcheck::expectedReal(kArg, 2u, "k", fn), 2u, "k", fn);
    argcheck::expectedNonNegative(keel::as<keel::f64>(k64), 2u, "k", fn);
    const keel::usize kReq = keel::as<keel::usize>(k64);

    keel::i32 dim = 0;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText() && !opts[0].isEmpty()) {
        dim = argcheck::dimArg(opts[0], fn);
        nvStart = 1u;
    } else if (!opts.empty() && opts[0].isEmpty()) {
        nvStart = 1u;
    }

    bool byAbs = x.isComplex();
    static constexpr keel::StringRef kNames[] = {"comparisonmethod"};
    argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNames),
                            fn, keel::format_small<64>("numkit:{}:nv", fn),
                            [&](keel::usize, const Value &val) {
        if (!val.isText())
            throw Error(keel::format("{}: ComparisonMethod must be 'real', 'abs' or 'auto'", fn),
                        0, 0, fn, "", keel::format("numkit:{}:cm", fn));
        keel::String m = val.toString();
        m.to_ascii_lower_in_place();
        if (m.as_ref() == "abs") byAbs = true;
        else if (m.as_ref() == "real") byAbs = false;
        else if (m.as_ref() == "auto") byAbs = x.isComplex();
        else
            throw Error(keel::format("{}: ComparisonMethod must be 'real', 'abs' or 'auto'", fn),
                        0, 0, fn, "", keel::format("numkit:{}:cm", fn));
    });

    const keel::i32 d = numkit::resolveDim(x, dim, fn);
    const Dims &dd = x.dims();
    const keel::i32 nd = keel::max(dd.ndim(), d);
    const keel::usize axisLen = (d - 1 < dd.ndim()) ? dd.dim(d - 1) : 1u;
    const keel::usize k = keel::min(kReq, axisLen);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> outShape(keel::as<keel::usize>(nd), scratch.allocator());
    eachIndex(keel::as<keel::usize>(nd), scratch.allocator(), [&](keel::usize i) {
        const keel::i32 di = keel::as<keel::i32>(i);
        outShape[i] = (di == d - 1) ? k : ((di < dd.ndim()) ? dd.dim(di) : 1u);
    });
    const Dims outD(outShape.data(), keel::as<keel::i32>(outShape.size()));
    const bool wantIdx = outs.size() >= 2u;
    Value idxOut = wantIdx ? Value::forDims(outD, ValueType::DOUBLE, mr) : Value();
    keel::f64 *idst = wantIdx ? idxOut.dataMut<keel::f64>() : nullptr;

    if (x.isComplex()) {
        Value out = Value::forDims(outD, ValueType::COMPLEX, mr);
        if (k > 0u && out.numel() > 0u) {
            runTopKSlices<keel::c64>(dd, d, k, coerce::viewComplex(x, scratch), ascending, byAbs,
                                     keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), out.numel()),
                                     idst, idxOut.numel(), scratch.allocator());
        }
        if (x.type() == ValueType::COMPLEX_SINGLE) {
            Value sOut = Value::forDims(outD, ValueType::COMPLEX_SINGLE, mr);
            keel::transform(keel::ArrayRef<keel::c64>(out.data<keel::c64>(), out.numel()),
                            [](keel::c64 z) noexcept { return keel::c32(keel::as<keel::f32>(z.real()), keel::as<keel::f32>(z.imag())); },
                            keel::MutArrayRef<keel::c32>(sOut.dataMut<keel::c32>(), sOut.numel()));
            outs[0] = keel::move(sOut);
        } else {
            outs[0] = keel::move(out);
        }
    } else {
        Value out = Value::forDims(outD, ValueType::DOUBLE, mr);
        if (k > 0u && out.numel() > 0u) {
            runTopKSlices<keel::f64>(dd, d, k, coerce::viewDouble(x, scratch), ascending, byAbs,
                                     keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
                                     idst, idxOut.numel(), scratch.allocator());
        }
        if (x.type() == ValueType::SINGLE) outs[0] = numkit::coerce::narrowDoubleToSingle(out, mr);
        else if (detail::isIntClass(x.type()) || x.type() == ValueType::LOGICAL)
            outs[0] = coerce::convertSaturateRound(out, x.type(), mr);
        else outs[0] = keel::move(out);
    }
    if (wantIdx) outs[1] = keel::move(idxOut);
}

// ── rmse / mape ───────────────────────────────────────────────────────────────

struct ErrorMetricOpts {
    bool omitnan = false;
    bool omitzero = false;
    const Value *weights = nullptr;
};

[[nodiscard]] keel::Pair<keel::i32, keel::i32> matchPrefixList(const Value &v,
                                                               keel::ArrayRef<keel::StringRef> list)
{
    keel::String low;
    if (v.isText()) {
        low = v.toString();
        low.to_ascii_lower_in_place();
    }
    const keel::StringRef lr = low.as_ref();
    keel::i32 hit = -1, cnt = 0;
    eachIndex(list.size(), keel::get_scratch().allocator(), [&](keel::usize i) {
        if (lr.size() <= list[i].size() && list[i].substr(0u, lr.size()) == lr) {
            ++cnt;
            hit = keel::as<keel::i32>(i);
        }
    });
    return {hit, cnt};
}

ErrorMetricOpts parseErrorMetricTail(keel::ArrayRef<Value> opts, keel::usize start, bool forMape,
                                     const Value &F, const Value &A, keel::usize dimLen, keel::StringRef fn)
{
    ErrorMetricOpts o;
    static constexpr keel::StringRef kNanFlags[] = {"omitnan", "includenan", "omitmissing", "includemissing"};
    static constexpr keel::StringRef kZeroFlags[] = {"omitzero", "includezero"};

    keel::usize pos = start;
    auto parseOneFlag = [&]() -> bool {
        if (pos >= opts.size() || !opts[pos].isText()) return false;
        const auto nanM = matchPrefixList(opts[pos], kNanFlags);
        const auto zeroM = matchPrefixList(opts[pos], kZeroFlags);
        const keel::i32 total = nanM.second + zeroM.second;
        if (total == 0) {
            if (pos + 1u >= opts.size()) {
                keel::String raw = opts[pos].toString();
                throw Error(keel::format("{}: unrecognized flag '{}' (expected omitnan, includenan{}; prefixes allowed)",
                                         fn, raw.as_ref(), forMape ? ", omitzero, includezero" : ""),
                            0, 0, fn, "", keel::format("numkit:{}{}", fn, forMape ? ":unknownFlagMape" : ":unknownFlag"));
            }
            return false;
        }
        if (forMape && total > 1) {
            keel::String raw = opts[pos].toString();
            throw Error(keel::format("{}: ambiguous flag '{}'", fn, raw.as_ref()),
                        0, 0, fn, "", keel::format("numkit:{}:unknownFlagMape", fn));
        }
        if (nanM.second == 1) o.omitnan = o.omitnan || (nanM.first == 0 || nanM.first == 2);
        else if (zeroM.second == 1) o.omitzero = o.omitzero || (zeroM.first == 0);
        ++pos;
        return true;
    };
    if (parseOneFlag() && forMape) keel::discard(parseOneFlag());

    static constexpr keel::StringRef kWNames[] = {"weights"};
    const auto badWId = keel::format_small<64>("numkit:{}:badWeights", fn);
    argcheck::forEachNvPair(opts, pos, keel::ArrayRef<const keel::StringRef>(kWNames), fn, badWId.as_ref(), [&](keel::usize, const Value &w) {
        if (!w.isNumeric() || w.isComplex() || (w.type() != ValueType::DOUBLE && w.type() != ValueType::SINGLE))
            throw Error(keel::format("{}: Weights must be a double or single array of real nonnegative values (got {})",
                                     fn, keel::StringRef(mtypeName(w.type()))),
                        0, 0, fn, "", keel::format("numkit:{}:invalidWeight", fn));
        keel::ArenaTemp sc = keel::get_scratch();
        const auto wv = coerce::viewDouble(w, sc);
        keel::for_each(wv, [&](keel::f64 val) {
            if (o.omitnan ? (val < 0.0) : !(val >= 0.0))
                throw Error(keel::format("{}: Weights must be nonnegative (got {})", fn, val),
                            0, 0, fn, "", keel::format("numkit:{}:invalidWeight", fn));
        });
        const keel::usize dn = keel::max(F.numel(), A.numel());
        const bool okSize = (w.numel() == dn) || (w.dims().isVector() && w.numel() == dimLen)
                         || (w.numel() == A.numel()) || (w.numel() == F.numel());
        if (!okSize)
            throw Error(keel::format("{}: Weights must have the same size as the inputs or be a vector of length {} along the operating dimension",
                                     fn, dimLen),
                        0, 0, fn, "", keel::format("numkit:{}:invalidWeight", fn));
        o.weights = &w;
    });
    return o;
}

Value buildErrorTermArray(const Value &f, const Value &a, bool isMape, bool omitZero,
                          const Dims &targetDims, keel::Array<keel::u8> &madeNaN, keel::Allocator *mr)
{
    const keel::usize n = targetDims.numel();
    Value term = Value::forDims(targetDims, ValueType::DOUBLE, mr);
    keel::f64 *dst = term.dataMut<keel::f64>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!isMape && (f.isComplex() || a.isComplex())) {
        const auto fc = coerce::viewComplex(f, scratch), ac = coerce::viewComplex(a, scratch);
        eachIndex(n, scratch.allocator(), [&](keel::usize i) {
            const keel::c64 fz = fc[fc.size() == 1u ? 0u : i];
            const keel::c64 az = ac[ac.size() == 1u ? 0u : i];
            const keel::f64 dr = az.real() - fz.real(), di = az.imag() - fz.imag();
            dst[i] = dr * dr + di * di;
        });
        return term;
    }
    const auto fv = coerce::viewDouble(f, scratch), av = coerce::viewDouble(a, scratch);
    eachIndex(n, scratch.allocator(), [&](keel::usize i) {
        const keel::f64 fi = fv[fv.size() == 1u ? 0u : i];
        const keel::f64 ai = av[av.size() == 1u ? 0u : i];
        if (!isMape) {
            const keel::f64 d = ai - fi;
            dst[i] = d * d;
        } else {
            keel::f64 v = keel::abs(ai - fi) / keel::abs(ai);
            if (omitZero && !keel::is_finite(v) && keel::is_finite(ai - fi)) {
                v = keel::kNaN;
                madeNaN[i] = 1u;
            }
            dst[i] = v;
        }
    });
    return term;
}

keel::f64 weightedMeanSlice(const keel::f64 *x, const keel::f64 *w, keel::usize n, bool omit,
                            const keel::u8 *madeNaN, keel::Allocator *alloc) noexcept
{
    if (!omit && keel::any_of(keel::ArrayRef<keel::f64>(x, n),
                              [](keel::f64 v) noexcept { return keel::is_nan(v); }))
        return keel::kNaN;
    keel::f64 sw = 0.0, sx = 0.0;
    keel::usize cnt = 0u;
    bool anyMade = false;
    eachIndex(n, alloc, [&](keel::usize j) {
        if (madeNaN && madeNaN[j] != 0u) anyMade = true;
        if (omit && keel::is_nan(x[j])) return;
        const keel::f64 wj = w ? w[j] : 1.0;
        if (omit && keel::is_nan(wj)) return;
        sw += wj;
        sx += wj * x[j];
        ++cnt;
    });
    if (cnt == 0u || sw == 0.0) return keel::kNaN;
    const keel::f64 r = sx / sw;
    return (omit && anyMade && keel::is_nan(r)) ? keel::kNaN : r;
}

Value errorMetricCore(const Value &f, const Value &a, keel::i32 dim, const ErrorMetricOpts &o,
                      bool isMape, keel::StringRef fn, keel::Allocator *mr)
{
    const auto mask = argcheck::classMaskOf(argcheck::ClsDbl) | argcheck::classMaskOf(argcheck::ClsSgl)
                    | argcheck::classMaskOf(argcheck::ClsCpx);
    argcheck::requireClassSet(f, mask, fn, "F");
    argcheck::requireClassSet(a, mask, fn, "A");
    if (f.dims() != a.dims() && !(f.isScalar() || a.isScalar()))
        throw Error(keel::format("{}: F and A must have compatible sizes", fn),
                    0, 0, fn, "", keel::format("numkit:{}:sizeMismatch", fn));

    const bool wantSingle = (f.type() == ValueType::SINGLE || a.type() == ValueType::SINGLE);
    const Dims &targetDims = (f.numel() >= a.numel()) ? f.dims() : a.dims();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> madeNaN(targetDims.numel(), keel::u8{0u}, scratch.allocator());
    const Value terms = buildErrorTermArray(f, a, isMape, o.omitzero, targetDims, madeNaN, mr);
    const keel::i32 d = numkit::resolveDim(terms, dim, fn);
    const bool omit = o.omitnan || (isMape && o.omitzero);

    const auto wv = o.weights ? coerce::viewDouble(*o.weights, scratch) : keel::ArrayRef<keel::f64>{};
    const bool fullWeights = o.weights && (o.weights->numel() == targetDims.numel());
    const bool vecWeights = o.weights && !fullWeights;

    const auto outShape = numkit::outShapeForDimND(terms, d, scratch.allocator());
    const Dims outD(outShape.data(), keel::as<keel::i32>(outShape.size()));
    Value out = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    const keel::ArrayRef<keel::f64> tv = coerce::viewDouble(terms, scratch);

    if (fullWeights) {
        keel::Array<keel::f64> wSliceBuf(scratch.allocator());
        const keel::usize axisLen = (d - 1 < targetDims.ndim()) ? targetDims.dim(d - 1) : 1u;
        wSliceBuf.resize(axisLen);
        numkit::forEachSliceAlongDim<keel::f64>(targetDims, d, wv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ws) {
            keel::unused(idx);
            keel::unused(ws);
        });
        // Extract matched slices of terms and fullWeights in lockstep using index mapping.
        keel::Array<const keel::f64 *> termPtrs(out.numel(), scratch.allocator());
        keel::Array<keel::f64> termBuf(out.numel() * axisLen, scratch.allocator());
        keel::Array<keel::f64> wBuf(out.numel() * axisLen, scratch.allocator());
        numkit::forEachSliceAlongDim<keel::f64>(targetDims, d, tv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ts) {
            keel::copy_n(ts.data(), ts.size(), termBuf.data() + idx * axisLen);
            keel::unused(termPtrs);
        });
        numkit::forEachSliceAlongDim<keel::f64>(targetDims, d, wv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ws) {
            keel::copy_n(ws.data(), ws.size(), wBuf.data() + idx * axisLen);
        });
        eachIndex(out.numel(), scratch.allocator(), [&](keel::usize idx) {
            const keel::f64 val = weightedMeanSlice(termBuf.data() + idx * axisLen,
                                                    wBuf.data() + idx * axisLen,
                                                    axisLen, omit, nullptr, scratch.allocator());
            dst[idx] = isMape ? (val * 100.0) : keel::sqrt(val);
        });
    } else {
        numkit::forEachSliceAlongDim<keel::f64>(targetDims, d, tv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ts) {
            const keel::f64 *wp = vecWeights ? wv.data() : nullptr;
            const keel::f64 val = weightedMeanSlice(ts.data(), wp, ts.size(), omit, nullptr, scratch.allocator());
            dst[idx] = isMape ? (val * 100.0) : keel::sqrt(val);
        });
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

Value runErrorMetric(const Value &f, const Value &a, keel::ArrayRef<Value> opts, bool isMape,
                     keel::StringRef fn, keel::Allocator *mr)
{
    keel::i32 dim = 0;
    bool flatten = false;
    vecdim::DimSet vecdimSet;
    keel::usize flagStart = 0u;
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (opts[0].isText()) {
            keel::String s = opts[0].toString();
            s.to_ascii_lower_in_place();
            if (s.as_ref() == "all") { flatten = true; flagStart = 1u; }
        } else if (opts[0].numel() == 1u) {
            dim = argcheck::dimArg(opts[0], fn);
            flagStart = 1u;
        } else {
            vecdim::DimSet set = vecdim::parseDimSet(opts[0], fn);
            if (vecdim::coversAllDims(set, f)) flatten = true;
            else vecdimSet = keel::move(set);
            flagStart = 1u;
        }
    } else if (!opts.empty() && opts[0].isEmpty()) {
        flagStart = 1u;
    }

    const keel::usize dimLen = flatten ? keel::max(f.numel(), a.numel())
                                       : f.dims().dim(dim > 0 ? dim - 1 : 0);
    const ErrorMetricOpts mopts = parseErrorMetricTail(opts, flagStart, isMape, f, a, dimLen, fn);

    if (!vecdimSet.empty()) {
        Value fc = vecdim::collapseDims(f, vecdimSet, mr);
        Value ac = vecdim::collapseDims(a, vecdimSet, mr);
        const keel::i32 lastd = keel::as<keel::i32>(fc.dims().ndim());
        return vecdim::expandReduced(errorMetricCore(fc, ac, lastd, mopts, isMape, fn, mr), f, vecdimSet, mr);
    }
    if (flatten) {
        return errorMetricCore(flattenToRow(f, mr), flattenToRow(a, mr), 2, mopts, isMape, fn, mr);
    }
    return errorMetricCore(f, a, dim, mopts, isMape, fn, mr);
}

// ── summary reductions (geomean / harmmean / mad / iqr / range / moment / trimmean) ──

template <typename Fn>
Value runVecdimScalarOnly(const Value &x, const Value &dimArg, keel::StringRef fn, Fn &&reduceDim, keel::Allocator *mr)
{
    keel::i32 dim = 0;
    vecdim::DimSet vecdimSet;
    if (!dimArg.isUnset()) vecdim::parseDimSlot(x, dimArg, fn, dim, vecdimSet);
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        return vecdim::expandReduced(reduceDim(c, keel::as<keel::i32>(c.dims().ndim())), x, vecdimSet, mr);
    }
    return reduceDim(x, dim);
}

bool parseMeanOpts(keel::ArrayRef<Value> opts, keel::StringRef fn, const Value *&dimPtr, bool &omitNan)
{
    omitNan = false;
    dimPtr = nullptr;
    if (opts.empty()) return true;
    keel::usize rem = opts.size();
    if (opts.back().isText()) {
        keel::String s = opts.back().toString();
        s.to_ascii_lower_in_place();
        if (s.as_ref() == "omitnan") { omitNan = true; --rem; }
        else if (s.as_ref() == "includenan") { omitNan = false; --rem; }
        else if (s.as_ref() == "all" && opts.size() == 1u) { omitNan = false; }
        else throw Error(keel::format("{}: unknown option '{}'", fn, s.as_ref()),
                         0, 0, fn, "", keel::format("numkit:{}:badopt", fn));
    }
    if (rem >= 1u) dimPtr = &opts[0];
    return true;
}

} // namespace

void bounds(const Value &x, const Value &dimArg, const Value &nanflag,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool omitNan = true;
    const Value *dimPtr = nullptr;
    if (!nanflag.isUnset() && !nanflag.isEmpty()) {
        if (!parseBoundsNanFlag(nanflag, omitNan))
            throw Error("bounds: unknown flag", 0, 0, "bounds", "", "numkit:bounds:badFlag");
    }
    if (!dimArg.isUnset() && !dimArg.isEmpty()) {
        if (dimArg.isText() && parseBoundsNanFlag(dimArg, omitNan)) {
            dimPtr = nullptr;
        } else {
            dimPtr = &dimArg;
        }
    }

    keel::i32 dim = 0;
    bool flatten = false;
    vecdim::DimSet vecdimSet;
    if (dimPtr) {
        if (dimPtr->isText()) {
            keel::String s = dimPtr->toString();
            s.to_ascii_lower_in_place();
            if (s.as_ref() == "all") flatten = true;
            else throw Error(keel::format("bounds: unknown flag '{}'", s.as_ref()),
                             0, 0, "bounds", "", "numkit:bounds:badFlag");
        } else if (dimPtr->numel() == 1u) {
            dim = argcheck::dimArg(*dimPtr, "bounds");
        } else {
            vecdim::DimSet set = vecdim::parseDimSet(*dimPtr, "bounds");
            if (vecdim::coversAllDims(set, x)) flatten = true;
            else vecdimSet = keel::move(set);
        }
    }
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        Value pair[2];
        boundsOne(c, keel::as<keel::i32>(c.dims().ndim()), omitNan,
                  keel::MutArrayRef<Value>(pair, outs.size() > 1u ? 2u : 1u), mr);
        outs[0] = vecdim::expandReduced(keel::move(pair[0]), x, vecdimSet, mr);
        if (outs.size() > 1u) outs[1] = vecdim::expandReduced(keel::move(pair[1]), x, vecdimSet, mr);
        return;
    }
    if (flatten) {
        if (x.isEmpty()) {
            const ValueType outVt = boundsOutputType(x);
            outs[0] = Value::matrix(0u, 0u, outVt, mr);
            if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, outVt, mr);
            return;
        }
        boundsOne(reshapeDims(x, Dims(1u, x.numel()), mr), 2, omitNan, outs, mr);
        return;
    }
    boundsOne(x, dim, omitNan, outs, mr);
}

Value bounds(const Value &x, const Value &dim, const Value &nanflag, keel::Allocator *mr)
{
    Value out;
    bounds(x, dim, nanflag, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value iqr(const Value &x, const Value &dim, keel::Allocator *mr)
{
    Value r = runDimAllOrVecdim(x, dim, "iqr", "numkit:iqr:badFlag", [mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = numkit::resolveDim(v, d, "iqr");
        return numkit::applyAlongDim(v, rd, [mr](keel::usize, const keel::f64 *s, keel::usize n) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Array<keel::f64> buf(scratch.allocator());
            buf.reserve(n);
            keel::for_each(keel::ArrayRef<keel::f64>(s, n), [&](keel::f64 val) { if (!keel::is_nan(val)) buf.push_back(val); });
            if (buf.empty()) return keel::kNaN;
            keel::Array<keel::f64> buf2(buf.as_ref(), scratch.allocator());
            return keel::vmath::slice_quantile(buf.data(), buf.size(), 0.75)
                 - keel::vmath::slice_quantile(buf2.data(), buf2.size(), 0.25);
        }, mr);
    }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

void maxk(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    topKImpl(x, k, opts, false, "maxk", outs, mr);
}

Value maxk(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    maxk(x, k, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void mink(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    topKImpl(x, k, opts, true, "mink", outs, mr);
}

Value mink(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    mink(x, k, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value rmse(const Value &f, const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runErrorMetric(f, a, opts, false, "rmse", mr);
}

Value mape(const Value &f, const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runErrorMetric(f, a, opts, true, "mape", mr);
}

Value range(const Value &x, const Value &dim, keel::Allocator *mr)
{
    Value r = runVecdimScalarOnly(x, dim, "range", [mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = numkit::resolveDim(v, d, "range");
        return numkit::applyAlongDim(v, rd, [](keel::usize, const keel::f64 *s, keel::usize n) {
            return sliceExtreme(s, n, true, true) - sliceExtreme(s, n, false, true);
        }, mr);
    }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

Value mad(const Value &x, const Value &flagArg, const Value &dim, keel::Allocator *mr)
{
    keel::i32 flag = 0;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(flagArg, 2u, "flag", "mad");
        argcheck::expectedFlag01(fv, 2u, "flag", "mad");
        flag = keel::as<keel::i32>(fv);
    }
    Value r = runVecdimScalarOnly(x, dim, "mad", [flag, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = numkit::resolveDim(v, d, "mad");
        return numkit::applyAlongDim(v, rd, [flag, mr](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::mad_1d(keel::ArrayRef<keel::f64>(s, n), flag == 1, mr);
        }, mr);
    }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

Value geomean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (keel::any_of(coerce::viewDouble(x, scratch), [](keel::f64 v) noexcept { return v < 0.0; }))
            throw Error("geomean: input values must be non-negative.", 0, 0, "geomean", "", "numkit:geomean:badData");
    }
    const Value *dimPtr = nullptr;
    bool omitNan = false;
    keel::discard(parseMeanOpts(opts, "geomean", dimPtr, omitNan));
    const Value emptyArg;
    Value r = runVecdimScalarOnly(x, dimPtr ? *dimPtr : emptyArg, "geomean", [omitNan, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = numkit::resolveDim(v, d, "geomean");
        return numkit::applyAlongDim(v, rd, [omitNan](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::geomean_1d(keel::ArrayRef<keel::f64>(s, n), omitNan);
        }, mr);
    }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

Value harmmean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *dimPtr = nullptr;
    bool omitNan = false;
    keel::discard(parseMeanOpts(opts, "harmmean", dimPtr, omitNan));
    const Value emptyArg;
    Value r = runVecdimScalarOnly(x, dimPtr ? *dimPtr : emptyArg, "harmmean", [omitNan, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = numkit::resolveDim(v, d, "harmmean");
        return numkit::applyAlongDim(v, rd, [omitNan](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::harmmean_1d(keel::ArrayRef<keel::f64>(s, n), omitNan);
        }, mr);
    }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

Value moment(const Value &x, const Value &orderArg, const Value &dimArg, keel::Allocator *mr)
{
    const keel::i32 order = argcheck::expectedInteger(
        argcheck::expectedReal(orderArg, 2u, "order", "moment"), 2u, "order", "moment");
    Value r = runDimAllOrVecdim(x, dimArg, "moment", "numkit:moment:badFlag", [order, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = numkit::resolveDim(v, d, "moment");
        return numkit::applyAlongDim(v, rd, [order](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::central_moment_1d(keel::ArrayRef<keel::f64>(s, n), order);
        }, mr);
    }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

Value trimmean(const Value &x, const Value &percentArg, const Value &flagArg, const Value &dimArg, keel::Allocator *mr)
{
    const keel::f64 pct = percentArg.toScalar();
    if (pct < 0.0 || pct >= 100.0)
        throw Error("trimmean: percent must be in [0, 100)", 0, 0, "trimmean", "", "numkit:trimmean:badPct");

    stem::stats::TrimMeanMode mode = stem::stats::TrimMeanMode::Round;
    const Value *dimVal = nullptr;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        if (flagArg.isText()) {
            keel::String f = flagArg.toString();
            f.to_ascii_lower_in_place();
            if (f.as_ref() == "floor") mode = stem::stats::TrimMeanMode::Floor;
            else if (f.as_ref() == "round") mode = stem::stats::TrimMeanMode::Round;
            else if (f.as_ref() == "weighted") mode = stem::stats::TrimMeanMode::Weighted;
            else throw Error("trimmean: flag must be 'round', 'floor', or 'weighted'", 0, 0, "trimmean", "", "numkit:trimmean:flag");
            if (!dimArg.isUnset() && !dimArg.isEmpty()) dimVal = &dimArg;
        } else {
            dimVal = &flagArg;
        }
    } else if (!dimArg.isUnset() && !dimArg.isEmpty()) {
        dimVal = &dimArg;
    }

    const Value emptyArg;
    Value r = runDimAllOrVecdim(x, dimVal ? *dimVal : emptyArg, "trimmean", "numkit:trimmean:badFlag",
        [pct, mode, mr](const Value &v, keel::i32 d) {
            const keel::i32 rd = numkit::resolveDim(v, d, "trimmean");
            return numkit::applyAlongDim(v, rd, [pct, mode, mr](keel::usize, const keel::f64 *s, keel::usize n) {
                return stem::stats::trimmean_1d_mode(keel::ArrayRef<keel::f64>(s, n), pct, mode, mr);
            }, mr);
        }, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), x.type() == ValueType::SINGLE, mr);
}

} // namespace numkit::stats
