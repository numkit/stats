// src/cluster_part.cpp — Cluster evaluation & density/medoid partitioning:
//   evalclusters, kmedoids, dbscan.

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

#include <numkit/value/coercions.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/struct_ops.hpp>

#include "stats_internal.hpp"

namespace numkit::stats {

namespace {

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

} // namespace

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
        const keel::ArrayRef<keel::f64> kv = coerce::viewDouble(klistVal, scratch);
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
        const keel::ArrayRef<keel::f64> cv = coerce::viewDouble(clust, scratch);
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

    const keel::MatRef<keel::f64> xMat = coerce::viewMatDouble(x, scratch);
    const keel::ArrayRef<keel::f64> clustView = precomputed ? coerce::viewDouble(clust, scratch) : keel::ArrayRef<keel::f64>{};
    const keel::usize m = klist.size();

    Value inspectedK = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    Value critVals = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    keel::f64 *kd = inspectedK.dataMut<keel::f64>();
    keel::f64 *cv = critVals.dataMut<keel::f64>();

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
        const keel::ArrayRef<keel::f64> idxView = coerce::viewDouble(idx, scratch);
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

    Value eva = structs::create(mr);
    structs::fieldMut(eva, "NumObservations") = Value::scalar(keel::as<keel::f64>(n), mr);
    structs::fieldMut(eva, "InspectedK") = keel::move(inspectedK);
    structs::fieldMut(eva, "CriterionValues") = keel::move(critVals);
    structs::fieldMut(eva, "OptimalK") = Value::scalar(
        found ? keel::as<keel::f64>(klist[bestIdx]) : keel::Limits<keel::f64>::quiet_nan(), mr);
    structs::fieldMut(eva, "OptimalIndex") = Value::scalar(
        found ? keel::as<keel::f64>(bestIdx + 1u) : keel::Limits<keel::f64>::quiet_nan(), mr);
    structs::fieldMut(eva, "OptimalY") = found ? solutions[bestIdx] : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    structs::fieldMut(eva, "CriterionName") = Value::fromString(
        isCH ? "CalinskiHarabasz" : (isDB ? "DaviesBouldin" : "Silhouette"), mr);
    structs::fieldMut(eva, "ClusteringFunction") = Value::fromString(clustName, mr);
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
    Value startVal;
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
        argcheck::optValue(startVal, "Start"),
        argcheck::optValue(ignoredOpt, "OnlinePhase"),
        argcheck::optValue(ignoredOpt, "Options"),
        argcheck::optValue(ignoredOpt, "PercentNeighbors")
    );
    if (maxIter <= 0) maxIter = 100;
    if (replicates <= 0) replicates = 1;

    bool unusedPre = false;
    const stem::stats::DistanceMetric metric = parseDbscanOrKmedoidsMetric(metricName.as_ref(), unusedPre);
    const keel::usize ku = keel::as<keel::usize>(k);

    bool explicitStart = false;
    if (!startVal.isUnset() && !startVal.isEmpty()) {
        if (startVal.isNumeric() && !startVal.isComplex()) {
            if (startVal.dims().rows() != ku || startVal.dims().cols() != d)
                throw Error("kmedoids: numeric Start matrix must be K-by-D", 0, 0, "kmedoids", "", "numkit:kmedoids:start");
            explicitStart = true;
            replicates = 1;
        } else if (!startVal.isText()) {
            throw Error("kmedoids: Start must be a string or K-by-D numeric matrix", 0, 0, "kmedoids", "", "numkit:kmedoids:start");
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::MatRef<keel::f64> xv = coerce::viewMatDouble(x, scratch);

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
        if (explicitStart) {
            keel::Array<keel::f64> dStart(n * ku, 0.0, sa);
            keel::discard(stem::stats::pdist2(
                xv, coerce::viewMatDouble(startVal, scratch), metric, 2.0, {},
                keel::MutMatRef<keel::f64>(dStart.as_mut_ref(), n, ku), sa));
            keel::Array<keel::usize> kPos(ku, 0u, sa);
            keel::iota(kPos.as_mut_ref(), keel::usize{0});
            keel::for_each(kPos.as_ref(), [&](keel::usize j) {
                const keel::f64 *col = dStart.data() + j * n;
                initMed[j] = keel::as<keel::i32>(keel::min_element(col, col + n) - col);
            });
        } else {
            keel::discard(stem::stats::sample_discrete_indices(
                n, ku, false, {}, rngBridge.streams(), initMed.as_mut_ref(), sa));
        }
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
            x.dims(), 1, ku, coerce::viewDouble(x, scratch),
            keel::MutArrayRef<keel::f64>(cOut.dataMut<keel::f64>(), ku * d),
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
                xv, keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(cOut.data<keel::f64>(), ku * d), ku, d),
                metric, 2.0, {},
                keel::MutMatRef<keel::f64>(
                    keel::MutArrayRef<keel::f64>(dOut.dataMut<keel::f64>(), n * ku), n, ku),
                sa));
        }
        outs[3] = keel::move(dOut);
    }
    if (outs.size() > 4u) outs[4] = numkit::fromIndices0Based(Dims(ku, 1u), bestMed.as_ref(), mr);
    if (outs.size() > 5u) {
        Value info = structs::create(mr);
        structs::fieldMut(info, "algorithm") = Value::fromString(algorithm, mr);
        structs::fieldMut(info, "start") = Value::fromString(
            explicitStart ? "explicit" : (startVal.isText() ? startVal.asStringRef() : "plus"), mr);
        structs::fieldMut(info, "distance") = Value::fromString(metricName, mr);
        structs::fieldMut(info, "iterations") = Value::scalar(keel::as<keel::f64>(bestIters), mr);
        structs::fieldMut(info, "bestReplicate") = Value::scalar(keel::as<keel::f64>(bestRep), mr);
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
                coerce::viewMatDouble(x, scratch), eps, minpts, metric, p, precomputed,
                labels.as_mut_ref(),
                keel::MutArrayRef<keel::u8>(core.logicalSpanMut().data(), n),
                scratch.allocator()));
        }
        keel::transform(labels.as_ref(),
                        [](keel::i32 lbl) { return keel::as<keel::f64>(lbl < 0 ? lbl : (lbl + 1)); },
                        keel::MutArrayRef<keel::f64>(idx.dataMut<keel::f64>(), n));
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
