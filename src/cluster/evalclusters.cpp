// toolboxes/stats/src/cluster/evalclusters.cpp
//
// Engine-free Value wrapper for evalclusters (CalinskiHarabasz,
// DaviesBouldin, Silhouette), delegating cluster validity math to stem::stats.

#include "cluster/kmeans_detail.hpp"
#include <numkit/stats/cluster/linkage.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/string.h>
#include <stem/stats.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::stats {

namespace {

static keel::i32 inferClusterCount(keel::ArrayRef<keel::f64> colIdx)
{
    keel::i32 maxLabel = 0;
    for (keel::f64 v : colIdx) {
        if (keel::is_finite(v)) {
            const keel::i32 iv = keel::as<keel::i32>(v);
            if (iv > maxLabel) maxLabel = iv;
        }
    }
    return maxLabel;
}

} // namespace

Value evalclusters_compute(::numkit::ops::RngContext &rng,
                           const Value &X,
                           const Value &clustArg,
                           keel::StringRef criterionRaw,
                           keel::ArrayRef<keel::i32> klistIn,
                           keel::Allocator *mr)
{
    if (!X.isNumeric() || X.isEmpty())
        throw Error("evalclusters: X must be a nonempty numeric matrix",
                    0, 0, "evalclusters", "", "numkit:evalclusters:badX");

    auto lower = [](keel::StringRef sv) {
        keel::String s = keel::String::from(sv);
        s.to_ascii_lower_in_place();
        return s;
    };

    const keel::String crit = lower(criterionRaw);
    const bool isCH  = (crit == "calinskiharabasz");
    const bool isDB  = (crit == "daviesbouldin");
    const bool isSil = (crit == "silhouette");
    if (!isCH && !isDB && !isSil)
        throw Error(keel::format("evalclusters: unsupported criterion '{}'", criterionRaw),
                    0, 0, "evalclusters", "", "numkit:evalclusters:badCriterion");

    const keel::usize n = X.dims().rows();
    const keel::usize d = X.dims().cols();
    const bool precomputed = clustArg.isNumeric();
    bool useKmeans = false;
    bool useLinkage = false;
    keel::String clustName;

    if (precomputed) {
        if (clustArg.dims().rows() != n || clustArg.dims().cols() == 0)
            throw Error("evalclusters: precomputed cluster matrix must have the same number of rows as X",
                        0, 0, "evalclusters", "", "numkit:evalclusters:badClustShape");
        clustName = keel::String::from("custom");
    } else if (clustArg.isChar() || clustArg.isString()) {
        const keel::String cname = lower(clustArg.toString().as_ref());
        if (cname == "kmeans") {
            useKmeans = true;
            clustName = keel::String::from("kmeans");
        } else if (cname == "linkage") {
            useLinkage = true;
            clustName = keel::String::from("linkage");
        } else {
            throw Error(keel::format("evalclusters: unsupported clustering algorithm '{}' (expected 'kmeans', 'linkage', or cluster matrix)", clustArg.toString()),
                        0, 0, "evalclusters", "", "numkit:evalclusters:badClust");
        }
    } else {
        throw Error("evalclusters: 2nd argument must be 'kmeans', 'linkage', or a numeric cluster matrix",
                    0, 0, "evalclusters", "", "numkit:evalclusters:badClust");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xView = X.viewDouble(scratch);
    const keel::MatRef<keel::f64> xMat(xView, n, d);
    const keel::ArrayRef<keel::f64> clustView = precomputed ? clustArg.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};

    keel::Array<keel::i32> klist;
    if (!klistIn.empty()) {
        for (keel::usize j = 0; j < klistIn.size(); ++j) {
            if (klistIn[j] < 1 || keel::as<keel::usize>(klistIn[j]) > n)
                throw Error("evalclusters: KList values must be integers in [1, N]",
                            0, 0, "evalclusters", "", "numkit:evalclusters:badKList");
            klist.push_back(klistIn[j]);
        }
    } else if (precomputed) {
        const keel::usize mCols = clustArg.dims().cols();
        for (keel::usize j = 0; j < mCols; ++j)
            klist.push_back(inferClusterCount(clustView.slice(j * n, n)));
    } else {
        throw Error("evalclusters: 'KList' must be specified when clust is a clustering algorithm name",
                    0, 0, "evalclusters", "", "numkit:evalclusters:missingKList");
    }

    Value linkageTree;
    if (useLinkage)
        linkageTree = linkage(X, "ward", "euclidean", 2.0, mr);

    const keel::usize m = klist.size();
    Value inspectedK = Value::matrix(1, m, ValueType::DOUBLE, mr);
    Value critVals   = Value::matrix(1, m, ValueType::DOUBLE, mr);
    keel::f64 *kd = inspectedK.doubleDataMut();
    keel::f64 *cv = critVals.doubleDataMut();

    keel::Array<Value> solutions;
    solutions.reserve(m);
    keel::Array<keel::i32> labels0(n, 0, scratch.allocator());
    for (keel::usize j = 0; j < m; ++j) {
        const keel::i32 k = klist[j];
        kd[j] = keel::as<keel::f64>(k);
        Value idx;
        if (precomputed) {
            idx = Value::fromBuffer(Dims{n, 1}, clustView.slice(j * n, n), ValueType::DOUBLE, mr);
        } else if (useKmeans) {
            auto R = kmeans_full(rng, X, k, 100, 1, mr);
            idx = keel::move(R.idx);
        } else {
            idx = cluster_from_linkage(linkageTree, k, 0.0, "inconsistent", mr);
        }
        const keel::ArrayRef<keel::f64> idxView = idx.viewDouble(scratch);
        for (keel::usize r = 0; r < n; ++r) {
            const keel::f64 v = idxView[r];
            labels0[r] = keel::is_finite(v) ? (keel::as<keel::i32>(v) - 1) : -1;
        }
        if (isCH)
            cv[j] = stem::stats::eval_calinski_harabasz(xMat, labels0.as_ref(), k, scratch.allocator());
        else if (isDB)
            cv[j] = stem::stats::eval_davies_bouldin(xMat, labels0.as_ref(), k, scratch.allocator());
        else
            cv[j] = stem::stats::eval_mean_silhouette(xMat, labels0.as_ref(), k, scratch.allocator());
        solutions.push_back(keel::move(idx));
    }

    keel::usize bestIdx = 0;
    bool found = false;
    for (keel::usize j = 0; j < m; ++j) {
        if (!keel::is_finite(cv[j])) continue;
        if (!found || (isDB ? (cv[j] < cv[bestIdx]) : (cv[j] > cv[bestIdx]))) {
            bestIdx = j;
            found = true;
        }
    }

    Value eva = Value::structure(mr);
    eva.field("NumObservations") = Value::scalar(keel::as<keel::f64>(n), mr);
    eva.field("InspectedK") = keel::move(inspectedK);
    eva.field("CriterionValues") = keel::move(critVals);
    eva.field("OptimalK") = Value::scalar(found ? keel::as<keel::f64>(klist[bestIdx])
                                                : keel::Limits<keel::f64>::quiet_nan(), mr);
    eva.field("OptimalIndex") = Value::scalar(found ? keel::as<keel::f64>(bestIdx + 1)
                                                    : keel::Limits<keel::f64>::quiet_nan(), mr);
    eva.field("OptimalY") = found ? solutions[bestIdx] : Value::matrix(0, 0, ValueType::DOUBLE, mr);
    eva.field("CriterionName") = Value::fromString(
        isCH ? "CalinskiHarabasz" : (isDB ? "DaviesBouldin" : "Silhouette"), mr);
    eva.field("ClusteringFunction") = Value::fromString(clustName, mr);
    return eva;
}

} // namespace numkit::stats
