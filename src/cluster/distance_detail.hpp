// modules/stats/src/cluster/distance_detail.hpp
#pragma once

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {

inline stem::stats::DistanceMetric parse_distance_metric(keel::StringRef raw)
{
    keel::String s;
    s.reserve(raw.size());
    for (char c : raw) s.push_back(keel::to_ascii_lower(c));
    if (s == "euclidean")                               return stem::stats::DistanceMetric::Euclidean;
    if (s == "squaredeuclidean" || s == "sqeuclidean")  return stem::stats::DistanceMetric::SqEuclidean;
    if (s == "cityblock")                               return stem::stats::DistanceMetric::Cityblock;
    if (s == "chebychev")                               return stem::stats::DistanceMetric::Chebychev;
    if (s == "minkowski")                               return stem::stats::DistanceMetric::Minkowski;
    if (s == "cosine")                                  return stem::stats::DistanceMetric::Cosine;
    if (s == "correlation")                             return stem::stats::DistanceMetric::Correlation;
    if (s == "hamming")                                 return stem::stats::DistanceMetric::Hamming;
    if (s == "jaccard")                                 return stem::stats::DistanceMetric::Jaccard;
    if (s == "mahalanobis")                             return stem::stats::DistanceMetric::Mahalanobis;
    if (s == "seuclidean")                              return stem::stats::DistanceMetric::Seuclidean;
    if (s == "spearman")                                return stem::stats::DistanceMetric::Spearman;
    throw Error(keel::format("pdist: unknown metric '{}'", raw), 0, 0, "pdist", "",
                "numkit:pdist:badmetric");
}

Value pdist(const Value &X, keel::StringRef metric, keel::f64 p,
            const Value *C_opt, keel::Allocator *mr);
Value pdist2(const Value &X, const Value &Y, keel::StringRef metric, keel::f64 p,
             const Value *C_opt, keel::Allocator *mr);
void pdist2_topk(const Value &X, const Value &Y, keel::StringRef metric,
                 keel::f64 p, const Value *C_opt, keel::usize k, bool largest,
                 Value &Dout, Value &Iout, keel::Allocator *mr);

} // namespace numkit::stats
