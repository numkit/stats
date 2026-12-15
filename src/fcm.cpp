// src/fcm.cpp — Fuzzy C-Means clustering (`fcm`).

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/stats.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::stats {
namespace {

void readOptionalScalar(const Value &st, keel::StringRef fieldA, keel::StringRef fieldB,
                        keel::f64 &dst)
{
    const Value *v = structs::tryFieldIgnoreCase(st, fieldA);
    if (!v && !fieldB.empty()) v = structs::tryFieldIgnoreCase(st, fieldB);
    if (v && !v->isEmpty() && v->isNumeric()) {
        const keel::f64 d = v->toScalar();
        if (!keel::is_nan(d)) dst = d;
    }
}

void readOptionalInt(const Value &st, keel::StringRef fieldA, keel::StringRef fieldB,
                     keel::i32 &dst)
{
    const Value *v = structs::tryFieldIgnoreCase(st, fieldA);
    if (!v && !fieldB.empty()) v = structs::tryFieldIgnoreCase(st, fieldB);
    if (v && !v->isEmpty() && v->isNumeric()) {
        const keel::f64 d = v->toScalar();
        if (!keel::is_nan(d)) dst = keel::as<keel::i32>(d);
    }
}

} // namespace

void fcm(const Value &data, const Value &clusterN, const Value &options,
         sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (!data.isNumeric() || data.isComplex() || data.dims().ndim() > 2
        || data.dims().rows() == 0u || data.dims().cols() == 0u) {
        throw Error("fcm: data must be a nonempty real 2-D numeric matrix.",
                    0, 0, "fcm", "", "numkit:fcm:badData");
    }
    const keel::i32 k = argcheck::expectedInteger(
        argcheck::expectedReal(clusterN, 2, "cluster_n", "fcm"), 2, "cluster_n", "fcm");
    if (k < 1) {
        throw Error("fcm: cluster_n must be a positive integer.",
                    0, 0, "fcm", "", "numkit:fcm:badClusterN");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::stats::FcmOptions fopts{};
    if (!options.isUnset() && !options.isEmpty()) {
        if (options.isNumeric()) {
            const keel::ArrayRef<keel::f64> ov = coerce::viewDouble(options, scratch);
            if (ov.size() >= 1u && !keel::is_nan(ov[0])) fopts.expo = ov[0];
            if (ov.size() >= 2u && !keel::is_nan(ov[1])) fopts.max_iter = keel::as<keel::i32>(ov[1]);
            if (ov.size() >= 3u && !keel::is_nan(ov[2])) fopts.min_impro = ov[2];
        } else if (options.isStruct()) {
            readOptionalScalar(options, "Exponent", "expo", fopts.expo);
            readOptionalInt(options, "MaxNumIteration", "max_iter", fopts.max_iter);
            readOptionalScalar(options, "MinImprovement", "min_impro", fopts.min_impro);
        } else {
            throw Error("fcm: options must be a numeric vector or struct.",
                        0, 0, "fcm", "", "numkit:fcm:badOptions");
        }
    }

    if (!(fopts.expo > 1.0) || !keel::is_finite(fopts.expo)) {
        throw Error("fcm: exponent must be finite and greater than 1.",
                    0, 0, "fcm", "", "numkit:fcm:badExponent");
    }
    if (fopts.max_iter <= 0) {
        throw Error("fcm: maximum iterations must be positive.",
                    0, 0, "fcm", "", "numkit:fcm:badMaxIter");
    }
    if (!(fopts.min_impro >= 0.0) || !keel::is_finite(fopts.min_impro)) {
        throw Error("fcm: minimum improvement must be finite and non-negative.",
                    0, 0, "fcm", "", "numkit:fcm:badMinImpro");
    }

    detail::LocalRngBridge rngBridge(rng);
    const auto res = stem::stats::fcm(
        coerce::viewMatDouble(data, scratch), keel::as<keel::usize>(k), fopts,
        rngBridge.streams(), scratch.allocator());
    if (!res) {
        throw Error(keel::format("fcm: {}", keel::error_message(res.error())),
                    0, 0, "fcm", "", "numkit:fcm:failed");
    }
    const stem::stats::FcmResult &r = res.value();
    outs[0] = numkit::fromBufferDouble(Dims(r.cluster_n, r.dim), r.centers.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = numkit::fromBufferDouble(Dims(r.cluster_n, r.data_n), r.u.as_ref(), mr);
    if (outs.size() > 2u) outs[2] = numkit::fromBufferDouble(Dims(r.obj_fcn.size(), 1u), r.obj_fcn.as_ref(), mr);
}

Value fcm(const Value &data, const Value &clusterN, const Value &options,
          sys::RngContext *rng, keel::Allocator *mr)
{
    Value out;
    fcm(data, clusterN, options, rng, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
