// src/cluster_dist_part.cpp
//
// Flat C++20 numkit::stats implementations for distance & partitional clustering:
//   pdist, pdist2, squareform, mahal, kmeans, evalclusters, kmedoids, dbscan.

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
        return cOpt->viewDouble(scratch);
    }
    if (m == stem::stats::DistanceMetric::Seuclidean) {
        if (cOpt->numel() != d) {
            throw Error(keel::format("{}: seuclidean scale must have one element per column", fn),
                        0, 0, fn, "", keel::format("numkit:{}:seuclidean", fn));
        }
        return cOpt->viewDouble(scratch);
    }
    return {};
}

stem::stats::DistanceMetric parseDbscanOrKmedoidsMetric(keel::StringRef s, bool &outPrecomputed)
{
    outPrecomputed = false;
    if (s.equals_ignore_ascii_case("precomputed")) {
        outPrecomputed = true;
        return stem::stats::DistanceMetric::Euclidean;
    }
    if (s.equals_ignore_ascii_case("squaredeuclidean") || s.equals_ignore_ascii_case("sqeuclidean"))
        return stem::stats::DistanceMetric::SqEuclidean;
    if (s.equals_ignore_ascii_case("cityblock"))  return stem::stats::DistanceMetric::Cityblock;
    if (s.equals_ignore_ascii_case("chebychev"))  return stem::stats::DistanceMetric::Chebychev;
    if (s.equals_ignore_ascii_case("minkowski"))  return stem::stats::DistanceMetric::Minkowski;
    if (s.equals_ignore_ascii_case("cosine"))     return stem::stats::DistanceMetric::Cosine;
    if (s.equals_ignore_ascii_case("hamming"))    return stem::stats::DistanceMetric::Hamming;
    if (s.equals_ignore_ascii_case("jaccard"))    return stem::stats::DistanceMetric::Jaccard;
    return stem::stats::DistanceMetric::Euclidean;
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

    keel::f64 *dd = dOut.doubleDataMut();
    keel::f64 *ii = iOut.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::ArrayRef<keel::f64> fullView = full.viewDouble(scratch);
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
    const keel::MatRef<keel::f64> xv = x.viewMatDouble(scratch);

    Value out = Value::matrix(1u, nPairs, ValueType::DOUBLE, mr);
    if (d > 0u) {
        const keel::Error err = stem::stats::pdist(
            xv, tail.metric, tail.p, extra,
            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nPairs),
            scratch.allocator());
        if (err.code == keel::ErrorCode::Singular) {
            throw Error("pdist: covariance matrix is singular for Mahalanobis distance",
                        0, 0, "pdist", "", "numkit:pdist:singular");
        }
    }
    return (x.type() == ValueType::SINGLE) ? numkit::narrowDoubleToSingle(out, mr) : out;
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
            x.viewMatDouble(scratch), y.viewMatDouble(scratch),
            tail.metric, tail.p, extra,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(full.doubleDataMut(), mx * my), mx, my),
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

    bool wantMatrix = (r == 1u || c == 1u);
    if (!direction.isUnset() && !direction.isEmpty()) {
        const keel::usize dirIdx = argcheck::expectedChoice(
            direction, {"tomatrix", "tovector"}, 2, "direction", "squareform");
        wantMatrix = (dirIdx == 0u);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (wantMatrix) {
        const keel::usize bigN = solveNFromCondensed(n);
        if (bigN * (bigN - 1u) / 2u != n) {
            throw Error("squareform: vector length must be triangular number",
                        0, 0, "squareform", "", "numkit:squareform:size");
        }
        Value out = Value::matrix(bigN, bigN, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::squareform_to_matrix(
            x.viewDouble(scratch),
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(out.doubleDataMut(), bigN * bigN), bigN, bigN)));
        return out;
    }

    if (r != c) {
        throw Error("squareform: matrix must be square", 0, 0, "squareform", "", "numkit:squareform:size");
    }
    const keel::usize nPairs = r * (r - 1u) / 2u;
    Value out = Value::matrix(1u, nPairs, ValueType::DOUBLE, mr);
    keel::discard(stem::stats::squareform_to_condensed(
        x.viewMatDouble(scratch),
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nPairs)));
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

    Value out = Value::matrix(my, 1u, ValueType::DOUBLE, mr);
    if (my == 0u || d == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::stats::mahal_qr(
        x.viewMatDouble(scratch), y.viewMatDouble(scratch),
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), my),
        scratch.allocator()));
    return out;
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
    Value ignoredOpt;
    argcheck::ArgParser ap(opts, "kmeans", 3u);
    ap.parse(
        argcheck::optInt(maxIter, "MaxIter"),
        argcheck::optInt(replicates, "Replicates"),
        argcheck::optCustom("Distance", [](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            const keel::StringRef sr = argcheck::expectedTextScalar(v, argPos, "Distance", fn, "distance");
            if (!sr.equals_ignore_ascii_case("sqeuclidean")
                && !sr.equals_ignore_ascii_case("squaredeuclidean")) {
                throw Error(keel::format("kmeans: only Distance = 'sqeuclidean' is implemented (got '{}')", sr),
                            0, 0, "kmeans", "", "numkit:kmeans:distance");
            }
        }),
        argcheck::optCustom("Start", [](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            const keel::StringRef sr = argcheck::expectedTextScalar(v, argPos, "Start", fn, "start");
            if (!sr.equals_ignore_ascii_case("plus")) {
                throw Error(keel::format("kmeans: only Start = 'plus' is implemented (got '{}')", sr),
                            0, 0, "kmeans", "", "numkit:kmeans:start");
            }
        }),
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
    const keel::MatRef<keel::f64> xCmMat = x.viewMatDouble(scratch);

    keel::Array<keel::f64> xRm(n * d, 0.0, sa);
    if (n > 0u && d > 0u) {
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

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> repList(keel::as<keel::usize>(replicates), 0, sa);
    keel::for_each(repList, [&](keel::i32) {
        keel::discard(stem::stats::kmeans_pp_init(xRmMat, k, rngBridge.streams(), cRm.as_mut_ref(), sa));
        if (d > 0u) {
            keel::linalg::blas::transpose_bytes_2d(cRm.data(), cCm.data(), d, ku, sizeof(keel::f64));
        }
        const auto totRes = stem::stats::kmeans_lloyd(
            xCmMat, maxIter,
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
                stem::stats::DistanceMetric::SqEuclidean, 2.0, {},
                keel::MutMatRef<keel::f64>(
                    keel::MutArrayRef<keel::f64>(dMat.doubleDataMut(), n * ku), n, ku),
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

// ── evalclusters ─────────────────────────────────────────────────────────────

Value evalclusters(const Value &x, const Value &clust, const Value &criterion,
                   keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    if (!x.isNumeric() || x.isEmpty()) {
        throw Error("evalclusters: X must be a nonempty numeric matrix",
                    0, 0, "evalclusters", "", "numkit:evalclusters:badX");
    }
    if (!criterion.isText()) {
        throw Error("evalclusters: criterion must be a string",
                    0, 0, "evalclusters", "", "numkit:evalclusters:badCriterion");
    }
    const keel::StringRef critRef = criterion.asStringRef();
    const bool isCH = critRef.equals_ignore_ascii_case("calinskiharabasz");
    const bool isDB = critRef.equals_ignore_ascii_case("daviesbouldin");
    const bool isSil = critRef.equals_ignore_ascii_case("silhouette");
    if (!isCH && !isDB && !isSil) {
        throw Error(keel::format("evalclusters: unsupported criterion '{}'", critRef),
                    0, 0, "evalclusters", "", "numkit:evalclusters:badCriterion");
    }

    const keel::usize n = x.dims().rows();
    const bool precomputed = clust.isNumeric();
    bool useKmeans = false;
    bool useLinkage = false;
    keel::String clustName;

    if (precomputed) {
        if (clust.dims().rows() != n || clust.dims().cols() == 0u) {
            throw Error("evalclusters: precomputed cluster matrix must have the same number of rows as X",
                        0, 0, "evalclusters", "", "numkit:evalclusters:badClustShape");
        }
        clustName = keel::String::from("custom");
    } else if (clust.isText()) {
        const keel::StringRef cname = clust.asStringRef();
        if (cname.equals_ignore_ascii_case("kmeans")) {
            useKmeans = true;
            clustName = keel::String::from("kmeans");
        } else if (cname.equals_ignore_ascii_case("linkage")) {
            useLinkage = true;
            clustName = keel::String::from("linkage");
        } else {
            throw Error(keel::format("evalclusters: unsupported clustering algorithm '{}' (expected 'kmeans', 'linkage', or cluster matrix)", cname),
                        0, 0, "evalclusters", "", "numkit:evalclusters:badClust");
        }
    } else {
        throw Error("evalclusters: 2nd argument must be 'kmeans', 'linkage', or a numeric cluster matrix",
                    0, 0, "evalclusters", "", "numkit:evalclusters:badClust");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    Value klistVal;
    argcheck::ArgParser ap(opts, "evalclusters", 4u);
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        if (key.equals_ignore_ascii_case("klist")) klistVal = val;
    });

    keel::Array<keel::i32> klist(sa);
    if (!klistVal.isUnset()) {
        const keel::ArrayRef<keel::f64> kv = klistVal.viewDouble(scratch);
        klist.resize(kv.size());
        keel::transform(kv, [&](keel::f64 v) {
            const keel::i32 ki = keel::as<keel::i32>(v);
            if (ki < 1 || keel::as<keel::usize>(ki) > n) {
                throw Error("evalclusters: KList values must be integers in [1, N]",
                            0, 0, "evalclusters", "", "numkit:evalclusters:badKList");
            }
            return ki;
        }, klist);
    } else if (precomputed) {
        const keel::ArrayRef<keel::f64> cv = clust.viewDouble(scratch);
        klist.reserve(clust.dims().cols());
        numkit::forEachSliceAlongDim<keel::f64>(
            clust.dims(), 1, cv,
            [&](keel::usize, keel::ArrayRef<keel::f64> col) {
                const keel::i32 maxLbl = keel::accumulate(
                    col.data(), col.data() + col.size(), keel::i32{0},
                    [](keel::i32 acc, keel::f64 v) {
                        if (keel::is_finite(v)) {
                            const keel::i32 iv = keel::as<keel::i32>(v);
                            if (iv > acc) return iv;
                        }
                        return acc;
                    });
                klist.push_back(maxLbl);
            });
    } else {
        throw Error("evalclusters: 'KList' must be specified when clust is a clustering algorithm name",
                    0, 0, "evalclusters", "", "numkit:evalclusters:missingKList");
    }

    Value linkageTree;
    if (useLinkage) {
        Value lOpts[2] = { Value::fromString("ward", mr), Value::fromString("euclidean", mr) };
        linkageTree = linkage(x, keel::ArrayRef<Value>(lOpts, 2u), mr);
    }

    const keel::MatRef<keel::f64> xMat = x.viewMatDouble(scratch);
    const keel::ArrayRef<keel::f64> clustView = precomputed ? clust.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const keel::usize m = klist.size();

    Value inspectedK = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    Value critVals = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    keel::f64 *kd = inspectedK.doubleDataMut();
    keel::f64 *cv = critVals.doubleDataMut();

    keel::Array<Value> solutions(sa);
    solutions.reserve(m);
    keel::Array<keel::i32> labels0(n, 0, sa);
    keel::Array<keel::usize> jIdx(m, 0u, sa);
    keel::iota(jIdx, keel::usize{0});

    keel::for_each(jIdx, [&](keel::usize j) {
        const keel::i32 k = klist[j];
        kd[j] = keel::as<keel::f64>(k);
        Value idx;
        if (precomputed) {
            idx = numkit::fromBufferDouble(Dims(n, 1u), clustView.slice(j * n, n), mr);
        } else if (useKmeans) {
            idx = kmeans(x, Value::scalar(keel::as<keel::f64>(k), mr), {}, rng, mr);
        } else {
            Value cOpts[2] = { Value::fromString("MaxClust", mr), Value::scalar(keel::as<keel::f64>(k), mr) };
            idx = cluster(linkageTree, keel::ArrayRef<Value>(cOpts, 2u), mr);
        }
        const keel::ArrayRef<keel::f64> idxView = idx.viewDouble(scratch);
        keel::transform(idxView, [](keel::f64 v) {
            return keel::is_finite(v) ? (keel::as<keel::i32>(v) - 1) : -1;
        }, labels0);
        if (isCH)
            cv[j] = stem::stats::eval_calinski_harabasz(xMat, labels0.as_ref(), k, sa);
        else if (isDB)
            cv[j] = stem::stats::eval_davies_bouldin(xMat, labels0.as_ref(), k, sa);
        else
            cv[j] = stem::stats::eval_mean_silhouette(xMat, labels0.as_ref(), k, sa);
        solutions.push_back(keel::move(idx));
    });

    keel::usize bestIdx = 0u;
    bool found = false;
    keel::for_each(jIdx, [&](keel::usize j) {
        if (!keel::is_finite(cv[j])) return;
        if (!found || (isDB ? (cv[j] < cv[bestIdx]) : (cv[j] > cv[bestIdx]))) {
            bestIdx = j;
            found = true;
        }
    });

    Value eva = Value::structure(mr);
    eva.field("NumObservations") = Value::scalar(keel::as<keel::f64>(n), mr);
    eva.field("InspectedK") = keel::move(inspectedK);
    eva.field("CriterionValues") = keel::move(critVals);
    eva.field("OptimalK") = Value::scalar(
        found ? keel::as<keel::f64>(klist[bestIdx]) : keel::Limits<keel::f64>::quiet_nan(), mr);
    eva.field("OptimalIndex") = Value::scalar(
        found ? keel::as<keel::f64>(bestIdx + 1u) : keel::Limits<keel::f64>::quiet_nan(), mr);
    eva.field("OptimalY") = found ? solutions[bestIdx] : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    eva.field("CriterionName") = Value::fromString(
        isCH ? "CalinskiHarabasz" : (isDB ? "DaviesBouldin" : "Silhouette"), mr);
    eva.field("ClusteringFunction") = Value::fromString(clustName, mr);
    return eva;
}

// ── kmedoids ─────────────────────────────────────────────────────────────────

void kmedoids(const Value &x, const Value &kVal, keel::ArrayRef<Value> opts,
              sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const keel::i32 k = keel::as<keel::i32>(argcheck::expectedReal(kVal, 2, "k", "kmedoids"));
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();
    if (k < 1 || keel::as<keel::usize>(k) > n) {
        throw Error("kmedoids: K must be in 1..N", 0, 0, "kmedoids", "", "numkit:kmedoids:badK");
    }

    keel::i32 maxIter = 100;
    keel::i32 replicates = 1;
    keel::String metricName = keel::String::from("sqeuclidean");
    keel::String algorithm = keel::String::from("pam");
    keel::String start = keel::String::from("plus");
    Value ignoredOpt;

    auto setLower = [](keel::String &dst) {
        return [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            const keel::StringRef sr = argcheck::expectedTextScalar(v, argPos, fn, fn);
            dst = keel::String::from(sr);
            dst.to_ascii_lower_in_place();
        };
    };

    argcheck::ArgParser ap(opts, "kmedoids", 3u);
    ap.parse(
        argcheck::optInt(maxIter, "MaxIter"),
        argcheck::optInt(replicates, "Replicates"),
        argcheck::optCustom("Distance", setLower(metricName)),
        argcheck::optCustom("Algorithm", setLower(algorithm)),
        argcheck::optCustom("Start", setLower(start)),
        argcheck::optValue(ignoredOpt, "OnlinePhase"),
        argcheck::optValue(ignoredOpt, "Options"),
        argcheck::optValue(ignoredOpt, "PercentNeighbors")
    );
    if (maxIter <= 0) maxIter = 100;
    if (replicates <= 0) replicates = 1;

    bool unusedPre = false;
    const stem::stats::DistanceMetric metric = parseDbscanOrKmedoidsMetric(metricName.as_ref(), unusedPre);
    const keel::usize ku = keel::as<keel::usize>(k);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::MatRef<keel::f64> xv = x.viewMatDouble(scratch);

    keel::Array<keel::i32> bestMed(ku, 0, sa);
    keel::Array<keel::i32> bestIdx(n, 0, sa);
    keel::Array<keel::f64> bestSumd(ku, 0.0, sa);
    keel::f64 bestTotal = keel::Limits<keel::f64>::infinity();
    keel::i32 bestIters = 0;
    keel::i32 bestRep = 0;

    keel::Array<keel::i32> initMed(ku, 0, sa);
    keel::Array<keel::i32> med(ku, 0, sa);
    keel::Array<keel::i32> idx(n, 0, sa);
    keel::Array<keel::f64> sumd(ku, 0.0, sa);

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> repList(keel::as<keel::usize>(replicates), 0, sa);
    keel::iota(repList, 1);
    keel::for_each(repList, [&](keel::i32 rep) {
        keel::discard(stem::stats::sample_discrete_indices(
            n, ku, false, {}, rngBridge.streams(), initMed.as_mut_ref(), sa));
        const auto pamRes = stem::stats::kmedoids_pam_step(
            xv, initMed.as_ref(), maxIter, metric, 2.0,
            idx.as_mut_ref(), med.as_mut_ref(), sumd.as_mut_ref(), sa);
        const keel::f64 total = pamRes.is_ok() ? pamRes->total_dist : keel::Limits<keel::f64>::infinity();
        const keel::i32 repIters = pamRes.is_ok() ? pamRes->iters : 0;
        if (total < bestTotal) {
            bestTotal = total;
            keel::copy_n(med.data(), ku, bestMed.data());
            keel::copy_n(idx.data(), n, bestIdx.data());
            keel::copy_n(sumd.data(), ku, bestSumd.data());
            bestIters = repIters;
            bestRep = rep;
        }
    });

    outs[0] = numkit::fromIndices0Based(Dims(n, 1u), bestIdx.as_ref(), mr);
    Value cOut;
    if (outs.size() > 1u || outs.size() > 3u) {
        cOut = Value::matrix(ku, d, ValueType::DOUBLE, mr);
        numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
            x.dims(), 1, ku, x.viewDouble(scratch),
            keel::MutArrayRef<keel::f64>(cOut.doubleDataMut(), ku * d),
            [&](keel::usize, keel::ArrayRef<keel::f64> xCol, keel::MutArrayRef<keel::f64> cCol) {
                keel::transform(bestMed.as_ref(), [&](keel::i32 r) {
                    return xCol[keel::as<keel::usize>(r)];
                }, cCol);
            });
    }
    if (outs.size() > 1u) outs[1] = (outs.size() > 3u) ? cOut : keel::move(cOut);
    if (outs.size() > 2u) outs[2] = numkit::fromBufferDouble(Dims(ku, 1u), bestSumd.as_ref(), mr);
    if (outs.size() > 3u) {
        Value dOut = Value::matrix(n, ku, ValueType::DOUBLE, mr);
        if (d > 0u) {
            keel::discard(stem::stats::pdist2(
                xv, keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(cOut.doubleData(), ku * d), ku, d),
                metric, 2.0, {},
                keel::MutMatRef<keel::f64>(
                    keel::MutArrayRef<keel::f64>(dOut.doubleDataMut(), n * ku), n, ku),
                sa));
        }
        outs[3] = keel::move(dOut);
    }
    if (outs.size() > 4u) outs[4] = numkit::fromIndices0Based(Dims(ku, 1u), bestMed.as_ref(), mr);
    if (outs.size() > 5u) {
        Value info = Value::structure(mr);
        info.field("algorithm") = Value::fromString(algorithm, mr);
        info.field("start") = Value::fromString(start, mr);
        info.field("distance") = Value::fromString(metricName, mr);
        info.field("iterations") = Value::scalar(keel::as<keel::f64>(bestIters), mr);
        info.field("bestReplicate") = Value::scalar(keel::as<keel::f64>(bestRep), mr);
        outs[5] = keel::move(info);
    }
}

Value kmedoids(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
               sys::RngContext *rng, keel::Allocator *mr)
{
    Value out;
    kmedoids(x, k, opts, rng, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── dbscan ───────────────────────────────────────────────────────────────────

void dbscan(const Value &x, const Value &epsilon, const Value &minptsVal,
            keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const keel::f64 eps = epsilon.toScalar();
    if (!(eps > 0.0)) {
        throw Error("dbscan: eps must be positive", 0, 0, "dbscan", "", "numkit:dbscan:badeps");
    }
    keel::i32 minpts = keel::as<keel::i32>(minptsVal.toScalar());
    if (minpts <= 0) minpts = 1;

    keel::String metricName = keel::String::from("euclidean");
    keel::f64 p = 2.0;
    keel::ArrayRef<Value> nvOpts = opts;
    if (!opts.empty() && opts[0].isText()) {
        const keel::StringRef sr = opts[0].asStringRef();
        if (!sr.equals_ignore_ascii_case("distance") && !sr.equals_ignore_ascii_case("p")
            && !sr.equals_ignore_ascii_case("cov") && !sr.equals_ignore_ascii_case("scale")) {
            metricName = keel::String::from(sr);
            nvOpts = opts.slice(1u);
        }
    }

    Value ignoredOpt;
    argcheck::ArgParser ap(nvOpts, "dbscan", 4u);
    ap.parse(
        argcheck::optCustom("Distance", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            metricName = keel::String::from(argcheck::expectedTextScalar(v, argPos, "Distance", fn));
        }),
        argcheck::optReal(p, "P").allowNonFinite(),
        argcheck::optValue(ignoredOpt, "Cov"),
        argcheck::optValue(ignoredOpt, "Scale")
    );

    bool precomputed = false;
    const stem::stats::DistanceMetric metric = parseDbscanOrKmedoidsMetric(metricName.as_ref(), precomputed);
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();
    if (precomputed && d != n) {
        throw Error("dbscan: precomputed distance matrix must be NxN",
                    0, 0, "dbscan", "", "numkit:dbscan:badprecomp");
    }

    Value idx = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value core = Value::matrix(n, 1u, ValueType::LOGICAL, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::i32> labels(n, -1, scratch.allocator());
        if (d > 0u) {
            keel::discard(stem::stats::dbscan(
                x.viewMatDouble(scratch), eps, minpts, metric, p, precomputed,
                labels.as_mut_ref(),
                keel::MutArrayRef<keel::u8>(core.logicalDataMut(), n),
                scratch.allocator()));
        }
        keel::transform(labels.as_ref(),
                        [](keel::i32 lbl) { return keel::as<keel::f64>(lbl < 0 ? lbl : (lbl + 1)); },
                        keel::MutArrayRef<keel::f64>(idx.doubleDataMut(), n));
    }

    outs[0] = keel::move(idx);
    if (outs.size() > 1u) outs[1] = keel::move(core);
}

Value dbscan(const Value &x, const Value &epsilon, const Value &minpts,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    dbscan(x, epsilon, minpts, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
