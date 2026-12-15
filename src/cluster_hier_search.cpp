// src/cluster_hier_search.cpp
//
// Flat C++20 numkit::stats implementations for hierarchical clustering,
// cluster quality, and nearest-neighbor search:
//   linkage, cluster, clusterdata, cophenet, inconsistent, silhouette,
//   knnsearch, rangesearch.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/stats.h>

#include <numkit/value/slice_iter.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "stats_internal.hpp"

namespace numkit::stats {

namespace {

constexpr keel::StringRef kLinkMethods[] = {
    "single", "complete", "average", "weighted", "centroid", "median", "ward",
};

constexpr keel::StringRef kDistanceMetrics[] = {
    "euclidean", "squaredeuclidean", "seuclidean", "cityblock",
    "chebychev", "minkowski", "cosine", "correlation", "hamming",
    "jaccard", "mahalanobis", "spearman",
};

stem::stats::LinkageMethod linkageFromIndex(keel::usize idx) noexcept
{
    switch (idx) {
    case 0u: return stem::stats::LinkageMethod::Single;
    case 1u: return stem::stats::LinkageMethod::Complete;
    case 2u: return stem::stats::LinkageMethod::Average;
    case 3u: return stem::stats::LinkageMethod::Weighted;
    case 4u: return stem::stats::LinkageMethod::Centroid;
    case 5u: return stem::stats::LinkageMethod::Median;
    case 6u: return stem::stats::LinkageMethod::Ward;
    default: return stem::stats::LinkageMethod::Single;
    }
}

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

keel::usize solveNFromCondensed(keel::usize nPairs) noexcept
{
    return keel::as<keel::usize>(
        keel::round(0.5 * (1.0 + keel::sqrt(1.0 + 8.0 * keel::as<keel::f64>(nPairs)))));
}

keel::Array<keel::f64> readLinkageZeroBased(const Value &z, keel::usize rows, keel::Allocator *alloc)
{
    keel::Array<keel::f64> out = coerce::toDoubleArray(z, alloc);
    keel::transform(keel::ArrayRef<keel::f64>(out.data(), rows * 2u),
                    [](keel::f64 v) { return v - 1.0; },
                    keel::MutArrayRef<keel::f64>(out.data(), rows * 2u));
    return out;
}

Value clusterFromLinkage(const Value &z, keel::i32 maxclust, keel::f64 cutoff,
                         bool byDistance, keel::i32 depth, keel::Allocator *mr)
{
    if (z.dims().cols() != 3u) {
        throw Error("cluster: Z must be (N-1)x3", 0, 0, "cluster", "", "numkit:cluster:size");
    }
    const keel::usize m = z.dims().rows();
    const keel::usize n = m + 1u;
    if (m == 0u) {
        return Value::scalar(1.0, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::Array<keel::f64> zv = readLinkageZeroBased(z, m, sa);
    const keel::MatRef<keel::f64> zMat(zv.as_ref(), m, 3u);
    keel::Array<keel::i32> labels(n, 0, sa);

    if (maxclust > 0 && keel::as<keel::usize>(maxclust) <= n) {
        keel::discard(stem::stats::cluster_maxclust(zMat, maxclust, labels.as_mut_ref(), sa));
    } else if (cutoff > 0.0) {
        keel::discard(stem::stats::cluster_cutoff(zMat, cutoff, byDistance, depth, labels.as_mut_ref(), sa));
    } else {
        keel::iota(labels, keel::i32{0});
    }
    return numkit::fromIndices0Based(Dims(n, 1u), labels.as_ref(), mr);
}

} // namespace

// ── linkage ──────────────────────────────────────────────────────────────────

Value linkage(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    stem::stats::LinkageMethod linkMethod = stem::stats::LinkageMethod::Single;
    Value metricVal = Value::fromString("euclidean", mr);
    keel::f64 pVal = 2.0;

    if (!opts.empty()) {
        if (opts[0].isText()) {
            const keel::i32 hit = argcheck::matchStringChoice(
                opts[0], keel::ArrayRef<keel::StringRef>(kLinkMethods));
            if (hit < 0) {
                throw Error(keel::format("linkage: '{}' is not a valid value for the METHOD argument.", opts[0].toString()),
                            0, 0, "linkage", "", "numkit:linkage:badMethod");
            }
            linkMethod = linkageFromIndex(keel::as<keel::usize>(hit));
        } else {
            throw Error(keel::format("linkage: METHOD must be one of: single, complete, average, weighted, centroid, median, ward (got a {}).",
                                     mtypeName(opts[0].type())),
                        0, 0, "linkage", "", "numkit:linkage:badMethod");
        }
    }

    bool haveMetric = false;
    if (opts.size() > 1u) {
        keel::for_each(opts.slice(1u), [&](const Value &v) {
            if (v.isText()) {
                if (haveMetric) {
                    throw Error("linkage: unexpected extra argument.",
                                0, 0, "linkage", "", "numkit:linkage:nargin");
                }
                const keel::i32 hit = argcheck::matchStringChoice(
                    v, keel::ArrayRef<keel::StringRef>(kDistanceMetrics));
                if (hit < 0) {
                    throw Error(keel::format("linkage: the distance function '{}' was not found.", v.toString()),
                                0, 0, "linkage", "", "numkit:linkage:distanceFunctionNotFound");
                }
                metricVal = Value::fromString(kDistanceMetrics[keel::as<keel::usize>(hit)], mr);
                haveMetric = true;
            } else if (v.numel() == 1u) {
                pVal = v.toScalar();
            } else {
                throw Error("linkage: unexpected extra argument.",
                            0, 0, "linkage", "", "numkit:linkage:nargin");
            }
        });
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::usize yRows = y.dims().rows();
    const keel::usize yCols = y.dims().cols();
    keel::usize n = 0u;
    keel::Array<keel::f64> dArr(sa);

    if (yRows == 1u || yCols == 1u) {
        const keel::usize len = y.numel();
        n = solveNFromCondensed(len);
        if (n * (n - 1u) / 2u != len) {
            throw Error("linkage: pdist input has invalid length",
                        0, 0, "linkage", "", "numkit:linkage:size");
        }
        dArr = coerce::toDoubleArray(y, sa);
    } else {
        Value pOpts[2] = { metricVal, Value::scalar(pVal, mr) };
        Value yp = pdist(y, keel::ArrayRef<Value>(pOpts, 2u), mr);
        n = yRows;
        if (n * (n - 1u) / 2u != yp.numel()) {
            throw Error("linkage: bad pdist intermediate", 0, 0, "linkage", "", "numkit:linkage:internal");
        }
        dArr = coerce::toDoubleArray(yp, sa);
    }

    if (n < 2u) return Value::matrix(0u, 3u, ValueType::DOUBLE, mr);
    const keel::usize rows = n - 1u;
    Value z = Value::matrix(rows, 3u, ValueType::DOUBLE, mr);
    keel::f64 *zd = z.dataMut<keel::f64>();
    keel::discard(stem::stats::linkage(
        dArr.as_ref(), n, linkMethod,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(zd, rows * 3u), rows, 3u),
        sa));
    keel::transform(keel::ArrayRef<keel::f64>(zd, rows * 2u),
                    [](keel::f64 v) { return v + 1.0; },
                    keel::MutArrayRef<keel::f64>(zd, rows * 2u));
    return z;
}

// ── cluster ──────────────────────────────────────────────────────────────────

Value cluster(const Value &z, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value maxClustVal, cutoffVal;
    keel::i32 maxclust = -1;
    keel::f64 cutoff = -1.0;
    keel::i32 depth = 2;
    bool byDistance = false;

    if (!opts.empty() && !opts[0].isText()) {
        if (opts.size() > 1u) {
            throw Error("cluster: expected a parameter name.",
                        0, 0, "cluster", "", "numkit:cluster:nvMismatch");
        }
        cutoffVal = opts[0];
    } else {
        static constexpr argcheck::EnumChoice<bool> kCritChoices[] = {
            {"inconsistent", false},
            {"distance",     true},
            {"threshold",    false},
        };
        argcheck::ArgParser ap(opts, "cluster", 2u);
        ap.unknownTag("badParamName");
        ap.parse(
            argcheck::optValue(maxClustVal, "MaxClust"),
            argcheck::optValue(cutoffVal, "Cutoff"),
            argcheck::optInt(depth, "Depth"),
            argcheck::optEnum(byDistance, "Criterion", kCritChoices).tag("badCriterion")
        );
    }

    const bool hasMaxClust = !maxClustVal.isUnset() && !maxClustVal.isEmpty();
    const bool hasCutoff = !cutoffVal.isUnset() && !cutoffVal.isEmpty();
    if (!hasMaxClust && !hasCutoff) {
        throw Error("cluster: one of 'MaxClust' or 'Cutoff' is required.",
                    0, 0, "cluster", "", "numkit:cluster:needOption");
    }

    if (hasMaxClust && maxClustVal.numel() > 1u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto mcv = coerce::viewDouble(maxClustVal, scratch);
        const keel::usize n = z.dims().rows() + 1u;
        const keel::usize cols = mcv.size();
        Value out = Value::matrix(n, cols, ValueType::DOUBLE, mr);
        keel::Array<keel::usize> cIdx(cols, 0u, scratch.allocator());
        keel::iota(cIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(cIdx.as_ref(), [&](keel::usize j) {
            const keel::i32 mc = argcheck::expectedInteger(mcv[j], 3, "MaxClust", "cluster");
            Value col = clusterFromLinkage(z, mc, -1.0, byDistance, depth, mr);
            keel::copy_n(col.data<keel::f64>(), n, out.dataMut<keel::f64>() + j * n);
        });
        return out;
    }
    if (!hasMaxClust && hasCutoff && cutoffVal.numel() > 1u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto cv = coerce::viewDouble(cutoffVal, scratch);
        const keel::usize n = z.dims().rows() + 1u;
        const keel::usize cols = cv.size();
        Value out = Value::matrix(n, cols, ValueType::DOUBLE, mr);
        keel::Array<keel::usize> cIdx(cols, 0u, scratch.allocator());
        keel::iota(cIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(cIdx.as_ref(), [&](keel::usize j) {
            Value col = clusterFromLinkage(z, -1, cv[j], byDistance, depth, mr);
            keel::copy_n(col.data<keel::f64>(), n, out.dataMut<keel::f64>() + j * n);
        });
        return out;
    }
    if (hasMaxClust) maxclust = argcheck::expectedInteger(argcheck::expectedReal(maxClustVal, 3, "MaxClust", "cluster"), 3, "MaxClust", "cluster");
    if (hasCutoff) cutoff = cutoffVal.toScalar();
    return clusterFromLinkage(z, maxclust, cutoff, byDistance, depth, mr);
}

// ── clusterdata ──────────────────────────────────────────────────────────────

Value clusterdata(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 maxclust = -1;
    keel::f64 cutoff = -1.0;
    keel::i32 depth = 2;
    keel::f64 p = 2.0;
    Value method = Value::fromString("single", mr);
    bool byDistance = false;
    Value distMetric = Value::fromString("euclidean", mr);
    Value ignoredOpt;

    keel::ArrayRef<Value> nvOpts = opts;
    if (!opts.empty() && opts[0].numel() == 1u && !opts[0].isText()) {
        const keel::f64 c = opts[0].toScalar();
        if (c >= 2.0)      maxclust = keel::as<keel::i32>(c);
        else if (c > 0.0)  cutoff = c;
        nvOpts = opts.slice(1u);
    }

    static constexpr argcheck::EnumChoice<bool> kCritChoices[] = {
        {"inconsistent", false},
        {"distance",     true},
        {"threshold",    false},
    };
    argcheck::ArgParser ap(nvOpts, "clusterdata", (nvOpts.size() == opts.size()) ? 2u : 3u);
    ap.parse(
        argcheck::optInt(maxclust, "MaxClust"),
        argcheck::optReal(cutoff, "Cutoff").allowNonFinite(),
        argcheck::optValue(method, "Linkage"),
        argcheck::optEnum(byDistance, "Criterion", kCritChoices),
        argcheck::optInt(depth, "Depth"),
        argcheck::optValue(distMetric, "Distance"),
        argcheck::optReal(p, "P").allowNonFinite(),
        argcheck::optValue(ignoredOpt, "SaveMemory")
    );

    Value pOpts[2] = { distMetric, Value::scalar(p, mr) };
    Value y = pdist(x, keel::ArrayRef<Value>(pOpts, 2u), mr);
    Value lOpts[1] = { method };
    Value z = linkage(y, keel::ArrayRef<Value>(lOpts, 1u), mr);
    return clusterFromLinkage(z, maxclust, cutoff, byDistance, depth, mr);
}

// ── cophenet ─────────────────────────────────────────────────────────────────

void cophenet(const Value &z, const Value &y,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const keel::usize m = z.dims().rows();
    const keel::usize n = m + 1u;
    if (z.dims().cols() != 3u) {
        throw Error("cophenet: Z must be (N-1)x3", 0, 0, "cophenet", "", "numkit:cophenet:size");
    }
    if (n * (n - 1u) / 2u != y.numel()) {
        throw Error("cophenet: Y / Z size mismatch", 0, 0, "cophenet", "", "numkit:cophenet:size");
    }

    const keel::usize yn = y.numel();
    Value dv = Value::matrix(1u, yn, ValueType::DOUBLE, mr);
    if (m == 0u) {
        outs[0] = Value::scalar(keel::Limits<keel::f64>::quiet_nan(), mr);
        if (outs.size() > 1u) outs[1] = keel::move(dv);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::Array<keel::f64> zv = readLinkageZeroBased(z, m, sa);
    const auto corrRes = stem::stats::cophenet(
        keel::MatRef<keel::f64>(zv.as_ref(), m, 3u),
        coerce::viewDouble(y, scratch),
        keel::MutArrayRef<keel::f64>(dv.dataMut<keel::f64>(), yn),
        sa);
    const keel::f64 corr = corrRes.value_or(keel::Limits<keel::f64>::quiet_nan());

    outs[0] = Value::scalar(corr, mr);
    if (outs.size() > 1u) outs[1] = keel::move(dv);
}

Value cophenet(const Value &z, const Value &y, keel::Allocator *mr)
{
    Value out;
    cophenet(z, y, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── inconsistent ─────────────────────────────────────────────────────────────

Value inconsistent(const Value &z, const Value &dVal, keel::Allocator *mr)
{
    if (z.dims().cols() != 3u) {
        throw Error("inconsistent: Z must be (N-1)x3", 0, 0, "inconsistent", "", "numkit:inconsistent:size");
    }
    keel::i32 depth = 2;
    if (!dVal.isUnset() && !dVal.isEmpty()) {
        const keel::f64 dv = dVal.toScalar();
        if (!(dv >= 1.0 && dv == keel::floor(dv))) {
            throw Error(keel::format("inconsistent: depth must be a positive integer scalar (got {}).", dv),
                        0, 0, "inconsistent", "", "numkit:inconsistent:badDepth");
        }
        depth = keel::as<keel::i32>(dv);
    }

    const keel::usize m = z.dims().rows();
    Value out = Value::matrix(m, 4u, ValueType::DOUBLE, mr);
    if (m == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::Array<keel::f64> zv = readLinkageZeroBased(z, m, sa);
    keel::discard(stem::stats::inconsistent(
        keel::MatRef<keel::f64>(zv.as_ref(), m, 3u), depth,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), m * 4u), m, 4u),
        sa));
    return out;
}

// ── silhouette ───────────────────────────────────────────────────────────────

Value silhouette(const Value &x, const Value &clust,
                 keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.dims().rows() > 0u && clust.numel() != x.dims().rows()) {
        throw Error("silhouette: clust length must equal size(X, 1)",
                    0, 0, "silhouette", "", "numkit:silhouette:size");
    }

    stem::stats::DistanceMetric metric = stem::stats::DistanceMetric::SqEuclidean;
    keel::f64 p = 2.0;
    keel::for_each(opts, [&](const Value &v) {
        if (v.isText()) {
            const keel::StringRef sr = v.asStringRef();
            if (sr.equals_ignore_ascii_case("sqeuclidean")) {
                metric = stem::stats::DistanceMetric::SqEuclidean;
                return;
            }
            const keel::i32 hit = argcheck::matchStringChoice(
                v, keel::ArrayRef<keel::StringRef>(kDistanceMetrics));
            if (hit < 0) {
                throw Error(keel::format("silhouette: the distance function '{}' was not found.", sr),
                            0, 0, "silhouette", "", "numkit:silhouette:distanceFunctionNotFound");
            }
            metric = metricFromIndex(keel::as<keel::usize>(hit));
        } else if (v.numel() == 1u) {
            p = v.toScalar();
        }
    });

    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();
    if (n == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);

    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    if (d == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::i32> lbl(n, 0, sa);
    keel::transform(coerce::viewDouble(clust, scratch), [](keel::f64 v) {
        return keel::as<keel::i32>(keel::round_i64(v));
    }, lbl);

    keel::discard(stem::stats::silhouette(
        coerce::viewMatDouble(x, scratch), lbl.as_ref(), metric, p,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n), sa));
    return out;
}

// ── knnsearch ────────────────────────────────────────────────────────────────

void knnsearch(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (x.dims().cols() != y.dims().cols()) {
        throw Error("knnsearch: X and Y must have the same column count",
                    0, 0, "knnsearch", "", "numkit:knnsearch:cols");
    }

    keel::i32 k = 1;
    Value metricVal = Value::fromString("euclidean", mr);
    keel::f64 p = 2.0;
    bool includeTies = false;
    Value ignoredOpt;

    if (opts.size() == 1u && opts[0].isNumeric() && opts[0].isScalar()) {
        k = keel::as<keel::i32>(opts[0].toScalar());
    } else {
        argcheck::ArgParser ap(opts, "knnsearch", 3u);
        ap.parse(
            argcheck::optInt(k, "K"),
            argcheck::optValue(metricVal, "Distance"),
            argcheck::optReal(p, "P").alias("MinkowskiExponent").allowNonFinite(),
            argcheck::optValue(ignoredOpt, "NSMethod"),
            argcheck::optValue(ignoredOpt, "BucketSize"),
            argcheck::optBool(includeTies, "IncludeTies")
        );
    }
    if (k < 1) {
        throw Error("knnsearch: K must be a positive integer", 0, 0, "knnsearch", "", "numkit:knnsearch:K");
    }

    const keel::usize nx = x.dims().rows();
    const keel::usize ny = y.dims().rows();
    const keel::usize ku = keel::as<keel::usize>(k);
    const keel::usize kEff = keel::min(nx, ku);

    if (includeTies) {
        Value idxCells = cells::create(ny, 1u, mr);
        Value dCells = cells::create(ny, 1u, mr);
        if (nx > 0u && ny > 0u && kEff > 0u) {
            Value dOpts[2] = { metricVal, Value::scalar(p, mr) };
            Value full = pdist2(x, y, keel::ArrayRef<Value>(dOpts, 2u), mr);
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Allocator *sa = scratch.allocator();
            const keel::ArrayRef<keel::f64> fullView = coerce::viewDouble(full, scratch);
            keel::Array<keel::usize> order(nx, 0u, sa);
            numkit::forEachSliceAlongDim<keel::f64>(
                full.dims(), 1, fullView,
                [&](keel::usize q, keel::ArrayRef<keel::f64> colD) {
                    keel::iota(order, keel::usize{0});
                    keel::sort(order.begin(), order.end(), [&](keel::usize a, keel::usize b) {
                        const keel::f64 da = colD[a], db = colD[b];
                        if (da != db) return da < db;
                        return a < b;
                    });
                    const keel::f64 dThresh = colD[order[kEff - 1u]];
                    const keel::usize m = keel::as<keel::usize>(
                        keel::find_if(order.begin() + kEff, order.end(),
                                      [&](keel::usize ix) { return colD[ix] > dThresh; }) - order.begin());
                    cells::atMut(idxCells, q) = numkit::fromIndices0Based(Dims(1u, m), keel::ArrayRef<const keel::usize>(order.data(), m), mr);
                    Value dRow = Value::matrix(1u, m, ValueType::DOUBLE, mr);
                    keel::transform(keel::ArrayRef<keel::usize>(order.data(), m),
                                    [&](keel::usize ix) { return colD[ix]; },
                                    keel::MutArrayRef<keel::f64>(dRow.dataMut<keel::f64>(), m));
                    cells::atMut(dCells, q) = keel::move(dRow);
                });
        }
        outs[0] = keel::move(idxCells);
        if (outs.size() > 1u) outs[1] = keel::move(dCells);
        return;
    }

    Value idxOut = Value::matrix(ny, ku, ValueType::DOUBLE, mr);
    Value dOut = Value::matrix(ny, ku, ValueType::DOUBLE, mr);
    keel::f64 *id = idxOut.dataMut<keel::f64>();
    keel::f64 *ddOut = dOut.dataMut<keel::f64>();
    keel::fill_n(id, ny * ku, keel::Limits<keel::f64>::quiet_nan());
    keel::fill_n(ddOut, ny * ku, keel::Limits<keel::f64>::quiet_nan());

    if (nx > 0u && ny > 0u) {
        Value dOpts[2] = { metricVal, Value::scalar(p, mr) };
        Value full = pdist2(x, y, keel::ArrayRef<Value>(dOpts, 2u), mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Allocator *sa = scratch.allocator();
        const keel::ArrayRef<keel::f64> fullView = coerce::viewDouble(full, scratch);
        keel::Array<keel::usize> order(nx, 0u, sa);
        keel::Array<keel::usize> kPos(kEff, 0u, sa);
        keel::iota(kPos, keel::usize{0});

        numkit::forEachSliceAlongDim<keel::f64>(
            full.dims(), 1, fullView,
            [&](keel::usize q, keel::ArrayRef<keel::f64> colD) {
                keel::iota(order, keel::usize{0});
                keel::partial_sort(
                    order.begin(), order.begin() + kEff, order.end(),
                    [&](keel::usize a, keel::usize b) {
                        const keel::f64 da = colD[a];
                        const keel::f64 db = colD[b];
                        if (da != db) return da < db;
                        return a < b;
                    });
                keel::for_each(kPos, [&](keel::usize kk) {
                    id[q + kk * ny] = keel::as<keel::f64>(order[kk] + 1u);
                    ddOut[q + kk * ny] = colD[order[kk]];
                });
            });
    }

    outs[0] = keel::move(idxOut);
    if (outs.size() > 1u) outs[1] = keel::move(dOut);
}

Value knnsearch(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    knnsearch(x, y, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── rangesearch ──────────────────────────────────────────────────────────────

void rangesearch(const Value &x, const Value &y, const Value &rVal,
                 keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (x.dims().cols() != y.dims().cols()) {
        throw Error("rangesearch: X and Y must have the same column count",
                    0, 0, "rangesearch", "", "numkit:rangesearch:cols");
    }
    const keel::f64 r = rVal.toScalar();
    if (!(r >= 0.0)) {
        throw Error("rangesearch: r must be non-negative", 0, 0, "rangesearch", "", "numkit:rangesearch:r");
    }

    Value metricVal = Value::fromString("euclidean", mr);
    keel::f64 p = 2.0;
    Value ignoredOpt;
    argcheck::ArgParser ap(opts, "rangesearch", 4u);
    ap.parse(
        argcheck::optValue(metricVal, "Distance"),
        argcheck::optReal(p, "P").alias("MinkowskiExponent").allowNonFinite(),
        argcheck::optValue(ignoredOpt, "NSMethod"),
        argcheck::optValue(ignoredOpt, "BucketSize")
    );

    const keel::usize nx = x.dims().rows();
    const keel::usize ny = y.dims().rows();
    Value idxCells = cells::create(ny, 1u, mr);
    Value dCells = cells::create(ny, 1u, mr);

    if (nx > 0u && ny > 0u) {
        Value dOpts[2] = { metricVal, Value::scalar(p, mr) };
        Value full = pdist2(x, y, keel::ArrayRef<Value>(dOpts, 2u), mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Allocator *sa = scratch.allocator();
        const keel::ArrayRef<keel::f64> fullView = coerce::viewDouble(full, scratch);
        keel::Array<keel::usize> allIdx(nx, 0u, sa);
        keel::iota(allIdx, keel::usize{0});
        keel::Array<keel::usize> hits(sa);
        hits.reserve(nx);

        numkit::forEachSliceAlongDim<keel::f64>(
            full.dims(), 1, fullView,
            [&](keel::usize q, keel::ArrayRef<keel::f64> colD) {
                hits.clear();
                keel::for_each(allIdx, [&](keel::usize i) {
                    if (colD[i] <= r) hits.push_back(i);
                });
                keel::sort(hits.begin(), hits.end(), [&](keel::usize a, keel::usize b) {
                    const keel::f64 da = colD[a];
                    const keel::f64 db = colD[b];
                    if (da != db) return da < db;
                    return a < b;
                });
                const keel::usize m = hits.size();
                cells::atMut(idxCells, q) = numkit::fromIndices0Based(Dims(1u, m), hits.as_ref(), mr);
                Value rowD = Value::matrix(1u, m, ValueType::DOUBLE, mr);
                if (m > 0u) {
                    keel::transform(hits.as_ref(),
                                    [&](keel::usize i) { return colD[i]; },
                                    keel::MutArrayRef<keel::f64>(rowD.dataMut<keel::f64>(), m));
                }
                cells::atMut(dCells, q) = keel::move(rowD);
            });
    }

    outs[0] = keel::move(idxCells);
    if (outs.size() > 1u) outs[1] = keel::move(dCells);
}

Value rangesearch(const Value &x, const Value &y, const Value &r,
                  keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    rangesearch(x, y, r, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
