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

#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/nan_reductions.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/ops/slice_iter.hpp>
#include <numkit/ops/vecdim.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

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
    Value flat = Value::matrix(1u, x.numel(), ValueType::DOUBLE, mr);
    if (x.numel() > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto xv = x.viewDouble(scratch);
        keel::copy_n(xv.data(), x.numel(), flat.doubleDataMut());
    }
    return flat;
}

template <typename Fn>
[[nodiscard]] Value runDimAllOrVecdim(const Value &x, const Value &dimArg, const char *fn,
                                      const char *badFlagTag, Fn &&reduceDim, keel::Allocator *mr)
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
    return wantMax ? ops::nanMaxScan(s, n) : ops::nanMinScan(s, n);
}

void boundsOne(const Value &x, keel::i32 dim, bool omitNan, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 d = ops::resolveDim(x, dim, "bounds");
    outs[0] = ops::applyAlongDim(x, d, [omitNan](keel::usize, const keel::f64 *s, keel::usize n) {
        return sliceExtreme(s, n, false, omitNan);
    }, mr);
    if (outs.size() > 1u) {
        outs[1] = ops::applyAlongDim(x, d, [omitNan](keel::usize, const keel::f64 *s, keel::usize n) {
            return sliceExtreme(s, n, true, omitNan);
        }, mr);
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

void topKImpl(const Value &x, const Value &kArg, keel::ArrayRef<Value> opts,
              bool ascending, const char *fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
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

    bool byAbs = false;
    static constexpr keel::StringRef kNames[] = {"comparisonmethod"};
    argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNames),
                            fn, keel::format_small<64>("numkit:{}:nv", fn),
                            [&](keel::usize, const Value &val) {
        if (!val.isText())
            throw Error(keel::format("{}: ComparisonMethod must be 'real', 'abs' or 'auto'", fn),
                        0, 0, fn, "", keel::format("numkit:{}:cm", fn));
        keel::String m = val.toString();
        m.to_ascii_lower_in_place();
        if (m.as_ref() != "real" && m.as_ref() != "abs" && m.as_ref() != "auto")
            throw Error(keel::format("{}: ComparisonMethod must be 'real', 'abs' or 'auto'", fn),
                        0, 0, fn, "", keel::format("numkit:{}:cm", fn));
        byAbs = (m.as_ref() == "abs");
    });

    if (x.isEmpty()) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    const keel::i32 d = ops::resolveDim(x, dim, fn);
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
    Value out = Value::forDims(outD, ValueType::DOUBLE, mr);
    Value idxOut;
    const bool wantIdx = outs.size() >= 2u;
    if (wantIdx) idxOut = Value::forDims(outD, ValueType::DOUBLE, mr);

    if (k > 0u) {
        const auto xv = x.viewDouble(scratch);
        keel::f64 *dst = out.doubleDataMut();
        keel::f64 *idst = wantIdx ? idxOut.doubleDataMut() : nullptr;

        if (wantIdx) {
            const keel::usize outerSlices = out.numel() / k;
            keel::usize sliceCur = 0u;
            ops::transformSlicesAlongDim<keel::f64, keel::f64>(
                dd, d, k, xv, keel::MutArrayRef<keel::f64>(dst, out.numel()),
                [&](keel::usize sIdx, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
                    const keel::usize n = inS.size();
                    keel::Array<keel::usize> ord(n, scratch.allocator());
                    keel::iota(ord.begin(), ord.end(), keel::usize{0u});
                    keel::stable_sort(ord.begin(), ord.end(), [&](keel::usize ia, keel::usize ib) {
                        const keel::f64 a = byAbs ? keel::abs(inS[ia]) : inS[ia];
                        const keel::f64 b = byAbs ? keel::abs(inS[ib]) : inS[ib];
                        if (keel::is_nan(a)) return false;
                        if (keel::is_nan(b)) return true;
                        return ascending ? (a < b) : (a > b);
                    });
                    keel::vmath::gather(inS, keel::ArrayRef<keel::usize>(ord.data(), k), outS);
                    (void)sIdx;
                    (void)outerSlices;
                    ++sliceCur;
                });
            // Compute 1-based index tensor using transformSlicesAlongDim on idxOut.
            ops::transformSlicesAlongDim<keel::f64, keel::f64>(
                dd, d, k, xv, keel::MutArrayRef<keel::f64>(idst, idxOut.numel()),
                [&](keel::usize, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
                    const keel::usize n = inS.size();
                    keel::Array<keel::usize> ord(n, scratch.allocator());
                    keel::iota(ord.begin(), ord.end(), keel::usize{0u});
                    keel::stable_sort(ord.begin(), ord.end(), [&](keel::usize ia, keel::usize ib) {
                        const keel::f64 a = byAbs ? keel::abs(inS[ia]) : inS[ia];
                        const keel::f64 b = byAbs ? keel::abs(inS[ib]) : inS[ib];
                        if (keel::is_nan(a)) return false;
                        if (keel::is_nan(b)) return true;
                        return ascending ? (a < b) : (a > b);
                    });
                    keel::transform(ord.as_ref().slice(0u, k),
                                    [](keel::usize pos) noexcept { return keel::as<keel::f64>(pos + 1u); },
                                    outS);
                });
        } else {
            ops::transformSlicesAlongDim<keel::f64, keel::f64>(
                dd, d, k, xv, keel::MutArrayRef<keel::f64>(dst, out.numel()),
                [&](keel::usize, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
                    const keel::usize n = inS.size();
                    keel::Array<keel::usize> ord(n, scratch.allocator());
                    keel::iota(ord.begin(), ord.end(), keel::usize{0u});
                    keel::stable_sort(ord.begin(), ord.end(), [&](keel::usize ia, keel::usize ib) {
                        const keel::f64 a = byAbs ? keel::abs(inS[ia]) : inS[ia];
                        const keel::f64 b = byAbs ? keel::abs(inS[ib]) : inS[ib];
                        if (keel::is_nan(a)) return false;
                        if (keel::is_nan(b)) return true;
                        return ascending ? (a < b) : (a > b);
                    });
                    keel::vmath::gather(inS, keel::ArrayRef<keel::usize>(ord.data(), k), outS);
                });
        }
    }
    outs[0] = ops::narrowDoubleToSingleIf(keel::move(out), x.type() == ValueType::SINGLE, mr);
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
                                     const Value &F, const Value &A, keel::usize dimLen, const char *fn)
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
    if (parseOneFlag() && forMape) (void)parseOneFlag();

    static constexpr keel::StringRef kWNames[] = {"weights"};
    const auto badWId = keel::format_small<64>("numkit:{}:badWeights", fn);
    argcheck::forEachNvPair(opts, pos, keel::ArrayRef<const keel::StringRef>(kWNames), fn, badWId.as_ref(), [&](keel::usize, const Value &w) {
        if (!w.isNumeric() || w.isComplex() || (w.type() != ValueType::DOUBLE && w.type() != ValueType::SINGLE))
            throw Error(keel::format("{}: Weights must be a double or single array of real nonnegative values (got {})",
                                     fn, keel::StringRef(mtypeName(w.type()))),
                        0, 0, fn, "", keel::format("numkit:{}:invalidWeight", fn));
        keel::ArenaTemp sc = keel::get_scratch();
        const auto wv = w.viewDouble(sc);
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
    keel::f64 *dst = term.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!isMape && (f.isComplex() || a.isComplex())) {
        const auto fc = f.viewComplex(scratch), ac = a.viewComplex(scratch);
        eachIndex(n, scratch.allocator(), [&](keel::usize i) {
            const keel::c64 fz = fc[fc.size() == 1u ? 0u : i];
            const keel::c64 az = ac[ac.size() == 1u ? 0u : i];
            const keel::f64 dr = az.real() - fz.real(), di = az.imag() - fz.imag();
            dst[i] = dr * dr + di * di;
        });
        return term;
    }
    const auto fv = f.viewDouble(scratch), av = a.viewDouble(scratch);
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
                      bool isMape, const char *fn, keel::Allocator *mr)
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
    const keel::i32 d = ops::resolveDim(terms, dim, fn);
    const bool omit = o.omitnan || (isMape && o.omitzero);

    const auto wv = o.weights ? o.weights->viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const bool fullWeights = o.weights && (o.weights->numel() == targetDims.numel());
    const bool vecWeights = o.weights && !fullWeights;

    const auto outShape = ops::outShapeForDimND(terms, d, scratch.allocator());
    const Dims outD(outShape.data(), keel::as<keel::i32>(outShape.size()));
    Value out = ops::createForDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    const keel::ArrayRef<keel::f64> tv = terms.viewDouble(scratch);

    if (fullWeights) {
        keel::Array<keel::f64> wSliceBuf(scratch.allocator());
        const keel::usize axisLen = (d - 1 < targetDims.ndim()) ? targetDims.dim(d - 1) : 1u;
        wSliceBuf.resize(axisLen);
        ops::forEachSliceAlongDim<keel::f64>(targetDims, d, wv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ws) {
            (void)idx;
            (void)ws;
        });
        // Extract matched slices of terms and fullWeights in lockstep using index mapping.
        keel::Array<const keel::f64 *> termPtrs(out.numel(), scratch.allocator());
        keel::Array<keel::f64> termBuf(out.numel() * axisLen, scratch.allocator());
        keel::Array<keel::f64> wBuf(out.numel() * axisLen, scratch.allocator());
        ops::forEachSliceAlongDim<keel::f64>(targetDims, d, tv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ts) {
            keel::copy_n(ts.data(), ts.size(), termBuf.data() + idx * axisLen);
            (void)termPtrs;
        });
        ops::forEachSliceAlongDim<keel::f64>(targetDims, d, wv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ws) {
            keel::copy_n(ws.data(), ws.size(), wBuf.data() + idx * axisLen);
        });
        eachIndex(out.numel(), scratch.allocator(), [&](keel::usize idx) {
            const keel::f64 val = weightedMeanSlice(termBuf.data() + idx * axisLen,
                                                    wBuf.data() + idx * axisLen,
                                                    axisLen, omit, nullptr, scratch.allocator());
            dst[idx] = isMape ? (val * 100.0) : keel::sqrt(val);
        });
    } else {
        ops::forEachSliceAlongDim<keel::f64>(targetDims, d, tv, [&](keel::usize idx, keel::ArrayRef<keel::f64> ts) {
            const keel::f64 *wp = vecWeights ? wv.data() : nullptr;
            const keel::f64 val = weightedMeanSlice(ts.data(), wp, ts.size(), omit, nullptr, scratch.allocator());
            dst[idx] = isMape ? (val * 100.0) : keel::sqrt(val);
        });
    }
    return ops::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

Value runErrorMetric(const Value &f, const Value &a, keel::ArrayRef<Value> opts, bool isMape,
                     const char *fn, keel::Allocator *mr)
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
Value runVecdimScalarOnly(const Value &x, const Value &dimArg, const char *fn, Fn &&reduceDim, keel::Allocator *mr)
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

bool parseMeanOpts(keel::ArrayRef<Value> opts, const char *fn, const Value *&dimPtr, bool &omitNan)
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
        boundsOne(flattenToRow(x, mr), 2, omitNan, outs, mr);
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
    return runDimAllOrVecdim(x, dim, "iqr", "numkit:iqr:badFlag", [mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "iqr");
        return ops::applyAlongDim(v, rd, [mr](keel::usize, const keel::f64 *s, keel::usize n) {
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
    return runVecdimScalarOnly(x, dim, "range", [mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "range");
        return ops::applyAlongDim(v, rd, [](keel::usize, const keel::f64 *s, keel::usize n) {
            return sliceExtreme(s, n, true, true) - sliceExtreme(s, n, false, true);
        }, mr);
    }, mr);
}

Value mad(const Value &x, const Value &flagArg, const Value &dim, keel::Allocator *mr)
{
    keel::i32 flag = 0;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(flagArg, 2u, "flag", "mad");
        argcheck::expectedFlag01(fv, 2u, "flag", "mad");
        flag = keel::as<keel::i32>(fv);
    }
    return runVecdimScalarOnly(x, dim, "mad", [flag, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "mad");
        return ops::applyAlongDim(v, rd, [flag, mr](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::mad_1d(keel::ArrayRef<keel::f64>(s, n), flag == 1, mr);
        }, mr);
    }, mr);
}

Value geomean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *dimPtr = nullptr;
    bool omitNan = false;
    (void)parseMeanOpts(opts, "geomean", dimPtr, omitNan);
    const Value emptyArg;
    return runVecdimScalarOnly(x, dimPtr ? *dimPtr : emptyArg, "geomean", [omitNan, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "geomean");
        return ops::applyAlongDim(v, rd, [omitNan](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::geomean_1d(keel::ArrayRef<keel::f64>(s, n), omitNan);
        }, mr);
    }, mr);
}

Value harmmean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *dimPtr = nullptr;
    bool omitNan = false;
    (void)parseMeanOpts(opts, "harmmean", dimPtr, omitNan);
    const Value emptyArg;
    return runVecdimScalarOnly(x, dimPtr ? *dimPtr : emptyArg, "harmmean", [omitNan, mr](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "harmmean");
        return ops::applyAlongDim(v, rd, [omitNan](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::harmmean_1d(keel::ArrayRef<keel::f64>(s, n), omitNan);
        }, mr);
    }, mr);
}

Value moment(const Value &x, const Value &orderArg, const Value &dimArg, keel::Allocator *mr)
{
    const keel::i32 order = argcheck::expectedInteger(
        argcheck::expectedReal(orderArg, 2u, "order", "moment"), 2u, "order", "moment");
    keel::i32 dim = 0;
    vecdim::DimSet vecdimSet;
    if (!dimArg.isUnset() && !dimArg.isEmpty()) {
        if (dimArg.numel() > 1u) vecdimSet = vecdim::parseDimSet(dimArg, "moment");
        else dim = argcheck::dimArg(dimArg, "moment");
    }
    auto runDim = [&](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "moment");
        return ops::applyAlongDim(v, rd, [order](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::central_moment_1d(keel::ArrayRef<keel::f64>(s, n), order);
        }, mr);
    };
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        return vecdim::expandReduced(runDim(c, keel::as<keel::i32>(c.dims().ndim())), x, vecdimSet, mr);
    }
    return runDim(x, dim);
}

Value trimmean(const Value &x, const Value &percentArg, const Value &flagArg, const Value &dimArg, keel::Allocator *mr)
{
    const keel::f64 pct = percentArg.toScalar();
    if (pct < 0.0 || pct >= 100.0)
        throw Error("trimmean: percent must be in [0, 100)", 0, 0, "trimmean", "", "numkit:trimmean:badPct");

    bool useFloor = false;
    const Value *dimVal = nullptr;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        if (flagArg.isText()) {
            keel::String f = flagArg.toString();
            f.to_ascii_lower_in_place();
            if (f.as_ref() == "floor") useFloor = true;
            else if (f.as_ref() == "round") useFloor = false;
            else throw Error("trimmean: flag must be 'round' or 'floor'", 0, 0, "trimmean", "", "numkit:trimmean:flag");
            if (!dimArg.isUnset() && !dimArg.isEmpty()) dimVal = &dimArg;
        } else {
            dimVal = &flagArg;
        }
    } else if (!dimArg.isUnset() && !dimArg.isEmpty()) {
        dimVal = &dimArg;
    }

    keel::i32 dim = 0;
    vecdim::DimSet vecdimSet;
    if (dimVal) {
        if (dimVal->numel() > 1u) vecdimSet = vecdim::parseDimSet(*dimVal, "trimmean");
        else dim = argcheck::dimArg(*dimVal, "trimmean");
    }
    auto runDim = [&](const Value &v, keel::i32 d) {
        const keel::i32 rd = ops::resolveDim(v, d, "trimmean");
        return ops::applyAlongDim(v, rd, [pct, useFloor, mr](keel::usize, const keel::f64 *s, keel::usize n) {
            return stem::stats::trimmean_1d(keel::ArrayRef<keel::f64>(s, n), pct, useFloor, mr);
        }, mr);
    };
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        return vecdim::expandReduced(runDim(c, keel::as<keel::i32>(c.dims().ndim())), x, vecdimSet, mr);
    }
    return runDim(x, dim);
}

} // namespace numkit::stats
