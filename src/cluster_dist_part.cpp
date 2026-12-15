// src/cluster_dist_part.cpp
//
// Flat C++20 numkit::stats implementations for distance matrices & k-means:
//   pdist, pdist2, squareform, mahal, kmeans.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg/blas3.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <stem/stats.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "stats_internal.hpp"

namespace numkit::stats {

namespace {

constexpr keel::StringRef kDistanceMetrics[] = {
    "euclidean", "squaredeuclidean", "seuclidean", "cityblock",
    "chebychev", "minkowski", "cosine", "correlation", "hamming",
    "jaccard", "mahalanobis", "spearman",
};

stem::stats::DistanceMetric metricFromIndex(keel::usize idx) noexcept
{
    switch (idx) {
    case 0u:  return stem::stats::DistanceMetric::Euclidean;
    case 1u:  return stem::stats::DistanceMetric::SqEuclidean;
    case 2u:  return stem::stats::DistanceMetric::Seuclidean;
    case 3u:  return stem::stats::DistanceMetric::Cityblock;
    case 4u:  return stem::stats::DistanceMetric::Chebychev;
    case 5u:  return stem::stats::DistanceMetric::Minkowski;
    case 6u:  return stem::stats::DistanceMetric::Cosine;
    case 7u:  return stem::stats::DistanceMetric::Correlation;
    case 8u:  return stem::stats::DistanceMetric::Hamming;
    case 9u:  return stem::stats::DistanceMetric::Jaccard;
    case 10u: return stem::stats::DistanceMetric::Mahalanobis;
    case 11u: return stem::stats::DistanceMetric::Spearman;
    default:  return stem::stats::DistanceMetric::Euclidean;
    }
}

stem::stats::DistanceMetric matchDistanceMetric(const Value &v, keel::StringRef fn,
                                                keel::StringRef badMetricTag)
{
    const keel::StringRef raw = v.asStringRef();
    if (raw.equals_ignore_ascii_case("sqeuclidean"))
        return stem::stats::DistanceMetric::SqEuclidean;
    const keel::i32 hit = argcheck::matchStringChoice(
        v, keel::ArrayRef<keel::StringRef>(kDistanceMetrics));
    if (hit < 0) {
        throw Error(keel::format("{}: the distance function '{}' was not found.", fn, raw),
                    0, 0, fn, "", badMetricTag);
    }
    return metricFromIndex(keel::as<keel::usize>(hit));
}

struct DistanceTail {
    stem::stats::DistanceMetric metric = stem::stats::DistanceMetric::Euclidean;
    keel::f64 p = 2.0;
    const Value *extra = nullptr;
};

void applyDistanceTailItem(const Value &v, DistanceTail &dst,
                           keel::StringRef fn, keel::StringRef badMetricTag)
{
    if (v.isText()) {
        dst.metric = matchDistanceMetric(v, fn, badMetricTag);
    } else if (v.numel() == 1u) {
        dst.p = v.toScalar();
    } else {
        dst.extra = &v;
    }
}

keel::ArrayRef<keel::f64> validateDistanceExtra(stem::stats::DistanceMetric m, keel::usize d,
                                              const Value *cOpt, keel::StringRef fn,
                                              keel::ArenaTemp &scratch)
{
    if (!cOpt) return {};
    if (m == stem::stats::DistanceMetric::Mahalanobis) {
        if (cOpt->dims().rows() != d || cOpt->dims().cols() != d) {
            throw Error(keel::format("{}: mahalanobis covariance C must be DxD", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mahal", fn));
        }
        return coerce::viewDouble(*cOpt, scratch);
    }
    if (m == stem::stats::DistanceMetric::Seuclidean) {
        if (cOpt->numel() != d) {
            throw Error(keel::format("{}: seuclidean scale must have one element per column", fn),
                        0, 0, fn, "", keel::format("numkit:{}:seuclidean", fn));
        }
        return coerce::viewDouble(*cOpt, scratch);
    }
    return {};
}

keel::usize solveNFromCondensed(keel::usize nPairs) noexcept
{
    return keel::as<keel::usize>(
        keel::round(0.5 * (1.0 + keel::sqrt(1.0 + 8.0 * keel::as<keel::f64>(nPairs)))));
}

void computeTopKFromPdist2(const Value &full, keel::usize k, bool largest,
                           Value &dOut, Value &iOut, keel::Allocator *mr)
{
    const keel::usize mx = full.dims().rows();
    const keel::usize my = full.dims().cols();
    const keel::usize kk = keel::min(k, mx);
    dOut = Value::matrix(kk, my, ValueType::DOUBLE, mr);
    iOut = Value::matrix(kk, my, ValueType::DOUBLE, mr);
    if (kk == 0u || my == 0u) return;

    keel::f64 *dd = dOut.dataMut<keel::f64>();
    keel::f64 *ii = iOut.dataMut<keel::f64>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::ArrayRef<keel::f64> fullView = coerce::viewDouble(full, scratch);
    keel::Array<keel::usize> order(mx, 0u, sa);

    numkit::forEachSliceAlongDim<keel::f64>(
        full.dims(), 1, fullView,
        [&](keel::usize colIdx, keel::ArrayRef<keel::f64> colSlice) {
            keel::iota(order, keel::usize{0});
            keel::partial_sort(
                order.begin(), order.begin() + kk, order.end(),
                [&](keel::usize a, keel::usize b) {
                    const keel::f64 da = colSlice[a];
                    const keel::f64 db = colSlice[b];
                    if (da != db) return largest ? (da > db) : (da < db);
                    return a < b;
                });
            keel::transform(
                keel::ArrayRef<keel::usize>(order.data(), kk),
                [&](keel::usize idx) { return colSlice[idx]; },
                keel::MutArrayRef<keel::f64>(dd + colIdx * kk, kk));
            keel::vmath::indices_0_to_1_f64(order.data(), ii + colIdx * kk, kk);
        });
}

} // namespace

// ── pdist ────────────────────────────────────────────────────────────────────

Value pdist(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    DistanceTail tail{};
    keel::for_each(opts, [&](const Value &v) {
        applyDistanceTailItem(v, tail, "pdist", "numkit:pdist:distanceFunctionNotFound");
    });

    const keel::usize m = x.dims().rows();
    const keel::usize d = x.dims().cols();
    if (m < 2u) {
        return Value::matrix(1u, 0u,
            (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }

    const keel::usize nPairs = m * (m - 1u) / 2u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> extra = validateDistanceExtra(
        tail.metric, d, tail.extra, "pdist", scratch);
    const keel::MatRef<keel::f64> xv = coerce::viewMatDouble(x, scratch);

    Value out = Value::matrix(1u, nPairs, ValueType::DOUBLE, mr);
    if (d > 0u) {
        const keel::Error err = stem::stats::pdist(
            xv, tail.metric, tail.p, extra,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nPairs),
            scratch.allocator());
        if (err.code == keel::ErrorCode::Singular) {
            throw Error("pdist: covariance matrix is singular for Mahalanobis distance",
                        0, 0, "pdist", "", "numkit:pdist:singular");
        }
    }
    return (x.type() == ValueType::SINGLE) ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
}

// ── pdist2 ───────────────────────────────────────────────────────────────────

void pdist2(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (x.dims().cols() != y.dims().cols()) {
        throw Error("pdist2: column counts must match", 0, 0, "pdist2", "", "numkit:pdist2:size");
    }

    DistanceTail tail{};
    bool topk = false;
    bool largest = false;
    keel::usize k = 0u;

    if (!opts.empty()) {
        applyDistanceTailItem(opts[0], tail, "pdist2", "numkit:pdist2:unrecognizedDistance");
        if (opts.size() > 1u) {
            argcheck::ArgParser ap(opts.slice(1u), "pdist2", 4u);
            ap.unknownTag("unrecognizedDistance");
            if (const Value *posVal = ap.consumePositionalNonText()) {
                applyDistanceTailItem(*posVal, tail, "pdist2", "numkit:pdist2:unrecognizedDistance");
            }
            auto handleTopK = [&](bool isLargest) {
                return [&, isLargest](const Value &v, keel::i32 argPos, keel::StringRef fn) {
                    const keel::f64 kv = argcheck::expectedReal(v, argPos, "k", fn);
                    if (!(kv >= 1.0 && kv == keel::floor(kv))) {
                        throw Error(keel::format("pdist2: the 'Smallest'/'Largest' count must be a positive integer scalar (got {}).", kv),
                                    0, 0, "pdist2", "", "numkit:pdist2:badK");
                    }
                    topk = true;
                    largest = isLargest;
                    k = keel::as<keel::usize>(kv);
                };
            };
            ap.parse(
                argcheck::optCustom("Smallest", handleTopK(false)),
                argcheck::optCustom("Largest", handleTopK(true))
            );
        }
    }

    const keel::usize mx = x.dims().rows();
    const keel::usize dx = x.dims().cols();
    const keel::usize my = y.dims().rows();

    Value full = Value::matrix(mx, my, ValueType::DOUBLE, mr);
    if (mx > 0u && my > 0u && dx > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> extra = validateDistanceExtra(
            tail.metric, dx, tail.extra, "pdist2", scratch);
        const keel::Error err = stem::stats::pdist2(
            coerce::viewMatDouble(x, scratch), coerce::viewMatDouble(y, scratch),
            tail.metric, tail.p, extra,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(full.dataMut<keel::f64>(), mx * my), mx, my),
            scratch.allocator());
        if (err.code == keel::ErrorCode::Singular) {
            throw Error("pdist: covariance matrix is singular for Mahalanobis distance",
                        0, 0, "pdist", "", "numkit:pdist:singular");
        }
    }

    if (topk) {
        Value dOut, iOut;
        computeTopKFromPdist2(full, k, largest, dOut, iOut, mr);
        outs[0] = keel::move(dOut);
        if (outs.size() > 1u) outs[1] = keel::move(iOut);
        return;
    }

    outs[0] = keel::move(full);
}

Value pdist2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    pdist2(x, y, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── squareform ───────────────────────────────────────────────────────────────

Value squareform(const Value &x, const Value &direction, keel::Allocator *mr)
{
    const keel::usize r = x.dims().rows();
    const keel::usize c = x.dims().cols();
    const keel::usize n = x.numel();
    const bool wantLogical = x.isLogical();

    bool wantMatrix = (r == 1u || c == 1u);
    if (!direction.isUnset() && !direction.isEmpty()) {
        const keel::usize dirIdx = argcheck::expectedChoice(
            direction, {"tomatrix", "tovector"}, 2, "direction", "squareform");
        wantMatrix = (dirIdx == 0u);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value out;
    if (wantMatrix) {
        const keel::usize bigN = solveNFromCondensed(n);
        if (bigN * (bigN - 1u) / 2u != n) {
            throw Error("squareform: vector length must be triangular number",
                        0, 0, "squareform", "", "numkit:squareform:size");
        }
        out = Value::matrix(bigN, bigN, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::squareform_to_matrix(
            coerce::viewDouble(x, scratch),
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), bigN * bigN), bigN, bigN)));
    } else {
        if (r != c) {
            throw Error("squareform: matrix must be square", 0, 0, "squareform", "", "numkit:squareform:size");
        }
        const auto xv = coerce::viewMatDouble(x, scratch);
        keel::Array<keel::usize> diagIdx(r, 0u, scratch.allocator());
        keel::iota(diagIdx.as_mut_ref(), keel::usize{0});
        const bool badDiag = keel::any_of(diagIdx.as_ref(), [&](keel::usize i) {
            return xv(i, i) != 0.0;
        });
        if (badDiag) {
            throw Error("squareform: diagonal elements must be zero",
                        0, 0, "squareform", "", "numkit:squareform:badDiag");
        }
        const keel::usize nPairs = r * (r - 1u) / 2u;
        out = Value::matrix(1u, nPairs, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::squareform_to_condensed(
            xv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nPairs)));
    }
    if (wantLogical) {
        Value lout = Value::matrix(out.dims().rows(), out.dims().cols(), ValueType::LOGICAL, mr);
        keel::transform(keel::ArrayRef<keel::f64>(out.data<keel::f64>(), out.numel()),
                        [](keel::f64 v) { return (v != 0.0) ? keel::u8{1} : keel::u8{0}; },
                        keel::MutArrayRef<keel::u8>(lout.logicalSpanMut().data(), out.numel()));
        return lout;
    }
    return out;
}

// ── mahal ────────────────────────────────────────────────────────────────────

Value mahal(const Value &y, const Value &x, keel::Allocator *mr)
{
    const keel::usize mx = x.dims().rows();
    const keel::usize d = x.dims().cols();
    const keel::usize my = y.dims().rows();
    if (y.dims().cols() != d) {
        throw Error("mahal: Y and X must have same column count",
                    0, 0, "mahal", "", "numkit:mahal:size");
    }
    if (mx < 2u) {
        throw Error("mahal: X must have at least 2 rows for covariance",
                    0, 0, "mahal", "", "numkit:mahal:size");
    }

    const bool wantSingle = (y.type() == ValueType::SINGLE || x.type() == ValueType::SINGLE);
    Value out = Value::matrix(my, 1u, ValueType::DOUBLE, mr);
    if (my > 0u && d > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::stats::mahal_qr(
            coerce::viewMatDouble(x, scratch), coerce::viewMatDouble(y, scratch),
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), my),
            scratch.allocator()));
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

// ── kmeans ───────────────────────────────────────────────────────────────────

void kmeans(const Value &x, const Value &kVal, keel::ArrayRef<Value> opts,
            sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const keel::i32 k = keel::as<keel::i32>(argcheck::expectedReal(kVal, 2, "k", "kmeans"));
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();
    if (k < 1 || keel::as<keel::usize>(k) > n) {
        throw Error("kmeans: K must be in 1..N", 0, 0, "kmeans", "", "numkit:kmeans:badK");
    }

    keel::i32 maxIter = 100;
    keel::i32 replicates = 1;
    stem::stats::DistanceMetric metric = stem::stats::DistanceMetric::SqEuclidean;
    Value startVal;
    Value ignoredOpt;
    static constexpr argcheck::EnumChoice<stem::stats::DistanceMetric> kKmDist[] = {
        {"sqeuclidean",      stem::stats::DistanceMetric::SqEuclidean},
        {"squaredeuclidean", stem::stats::DistanceMetric::SqEuclidean},
        {"cityblock",        stem::stats::DistanceMetric::Cityblock},
        {"cosine",           stem::stats::DistanceMetric::Cosine},
        {"correlation",      stem::stats::DistanceMetric::Correlation},
    };
    argcheck::ArgParser ap(opts, "kmeans", 3u);
    ap.parse(
        argcheck::optInt(maxIter, "MaxIter"),
        argcheck::optInt(replicates, "Replicates"),
        argcheck::optEnum(metric, "Distance", kKmDist).tag("distance"),
        argcheck::optValue(startVal, "Start"),
        argcheck::optValue(ignoredOpt, "Display"),
        argcheck::optValue(ignoredOpt, "EmptyAction"),
        argcheck::optValue(ignoredOpt, "OnlinePhase"),
        argcheck::optValue(ignoredOpt, "Options")
    );
    if (maxIter <= 0) maxIter = 100;
    if (replicates <= 0) replicates = 1;

    const keel::usize ku = keel::as<keel::usize>(k);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::MatRef<keel::f64> xCmMat = coerce::viewMatDouble(x, scratch);

    bool explicitStart = false;
    bool sampleStart = false;
    if (!startVal.isUnset() && !startVal.isEmpty()) {
        if (startVal.isText()) {
            const keel::StringRef sr = startVal.asStringRef();
            if (sr.equals_ignore_ascii_case("sample") || sr.equals_ignore_ascii_case("cluster")
                || sr.equals_ignore_ascii_case("uniform")) {
                sampleStart = true;
            } else if (!sr.equals_ignore_ascii_case("plus")) {
                throw Error(keel::format("kmeans: unsupported Start option '{}'", sr),
                            0, 0, "kmeans", "", "numkit:kmeans:start");
            }
        } else if (startVal.isNumeric() && !startVal.isComplex()) {
            if (startVal.dims().rows() != ku || startVal.dims().cols() != d) {
                throw Error("kmeans: numeric Start matrix must be K-by-D",
                            0, 0, "kmeans", "", "numkit:kmeans:start");
            }
            explicitStart = true;
            replicates = 1;
        } else {
            throw Error("kmeans: Start must be a string or K-by-D numeric matrix",
                        0, 0, "kmeans", "", "numkit:kmeans:start");
        }
    }

    keel::Array<keel::f64> xRm(n * d, 0.0, sa);
    if (!explicitStart && !sampleStart && n > 0u && d > 0u) {
        keel::linalg::blas::transpose_bytes_2d(xCmMat.data(), xRm.data(), n, d, sizeof(keel::f64));
    }
    const keel::MatRef<keel::f64> xRmMat(xRm.as_ref(), n, d);

    keel::Array<keel::i32> bestIdx(n, 0, sa);
    keel::Array<keel::f64> bestC(ku * d, 0.0, sa);
    keel::Array<keel::f64> bestSumd(ku, 0.0, sa);
    keel::f64 bestTotal = keel::Limits<keel::f64>::infinity();

    keel::Array<keel::f64> cRm(ku * d, 0.0, sa);
    keel::Array<keel::f64> cCm(ku * d, 0.0, sa);
    keel::Array<keel::i32> idxBuf(n, 0, sa);
    keel::Array<keel::f64> sumdBuf(ku, 0.0, sa);
    keel::Array<keel::i32> sampleIdx(ku, 0, sa);

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> repList(keel::as<keel::usize>(replicates), 0, sa);
    keel::for_each(repList, [&](keel::i32) {
        if (explicitStart) {
            keel::copy_n(coerce::viewMatDouble(startVal, scratch).data(), ku * d, cCm.data());
        } else if (sampleStart) {
            keel::discard(stem::stats::sample_discrete_indices(
                n, ku, false, {}, rngBridge.streams(), sampleIdx.as_mut_ref(), sa));
            numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
                x.dims(), 1, ku, coerce::viewDouble(x, scratch), cCm.as_mut_ref(),
                [&](keel::usize, keel::ArrayRef<keel::f64> xCol, keel::MutArrayRef<keel::f64> cCol) {
                    keel::transform(sampleIdx.as_ref(), [&](keel::i32 r) { return xCol[keel::as<keel::usize>(r)]; }, cCol);
                });
        } else {
            keel::discard(stem::stats::kmeans_pp_init(xRmMat, k, rngBridge.streams(), cRm.as_mut_ref(), sa));
            if (d > 0u) keel::linalg::blas::transpose_bytes_2d(cRm.data(), cCm.data(), d, ku, sizeof(keel::f64));
        }
        const auto totRes = stem::stats::kmeans_lloyd_ex(
            xCmMat, maxIter, metric,
            keel::MutMatRef<keel::f64>(cCm.as_mut_ref(), ku, d),
            idxBuf.as_mut_ref(), sumdBuf.as_mut_ref(), sa);
        const keel::f64 total = totRes.value_or(keel::Limits<keel::f64>::infinity());
        if (total < bestTotal) {
            bestTotal = total;
            keel::copy_n(idxBuf.data(), n, bestIdx.data());
            keel::copy_n(cCm.data(), ku * d, bestC.data());
            keel::copy_n(sumdBuf.data(), ku, bestSumd.data());
        }
    });

    outs[0] = numkit::fromIndices0Based(Dims(n, 1u), bestIdx.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = numkit::fromBufferDouble(Dims(ku, d), bestC.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = numkit::fromBufferDouble(Dims(ku, 1u), bestSumd.as_ref(), mr);
    if (outs.size() > 3u) {
        Value dMat = Value::matrix(n, ku, ValueType::DOUBLE, mr);
        if (n > 0u && d > 0u) {
            keel::discard(stem::stats::pdist2(
                xCmMat, keel::MatRef<keel::f64>(bestC.as_ref(), ku, d),
                metric, 2.0, {},
                keel::MutMatRef<keel::f64>(
                    keel::MutArrayRef<keel::f64>(dMat.dataMut<keel::f64>(), n * ku), n, ku),
                sa));
        }
        outs[3] = keel::move(dMat);
    }
}

Value kmeans(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
             sys::RngContext *rng, keel::Allocator *mr)
{
    Value out;
    kmeans(x, k, opts, rng, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
