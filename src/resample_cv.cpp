// src/resample_cv.cpp — Combinatorics (combnk) & cross-validation partitioning.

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
#include <numkit/value/value_factory.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>

#include "stats_internal.hpp"

namespace numkit::stats {

namespace {

stem::stats::CvPartitionKind parseCvKind(keel::StringRef typeStr, keel::StringRef fn, keel::StringRef tag)
{
    if (typeStr.equals_ignore_ascii_case("holdout"))        return stem::stats::CvPartitionKind::Holdout;
    if (typeStr.equals_ignore_ascii_case("kfold"))          return stem::stats::CvPartitionKind::KFold;
    if (typeStr.equals_ignore_ascii_case("leaveout"))       return stem::stats::CvPartitionKind::LeaveOut;
    if (typeStr.equals_ignore_ascii_case("resubstitution")) return stem::stats::CvPartitionKind::Resubstitution;
    throw Error(keel::format("{}: unknown partition type '{}'", fn, typeStr),
                0, 0, fn, "", tag);
}

Value buildCvPartitionStruct(keel::StringRef typeLower, keel::usize nObs,
                             keel::usize numTestSets, keel::ArrayRef<keel::i32> foldIds,
                             keel::ArrayRef<keel::usize> trainSizes,
                             keel::ArrayRef<keel::usize> testSizes,
                             bool stratified, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<keel::f64> foldDbl(nObs, 0.0, sa);
    keel::transform(foldIds, [](keel::i32 id) { return keel::as<keel::f64>(id); }, foldDbl);

    keel::Array<keel::f64> trDbl(numTestSets, 0.0, sa);
    keel::transform(trainSizes, [](keel::usize s) { return keel::as<keel::f64>(s); }, trDbl);

    keel::Array<keel::f64> tsDbl(numTestSets, 0.0, sa);
    keel::transform(testSizes, [](keel::usize s) { return keel::as<keel::f64>(s); }, tsDbl);

    Value c = structs::create(mr);
    structs::fieldMut(c, "Type") = Value::fromString(typeLower, mr);
    structs::fieldMut(c, "NumObservations") = Value::scalar(keel::as<keel::f64>(nObs), mr);
    structs::fieldMut(c, "NumTestSets") = Value::scalar(keel::as<keel::f64>(numTestSets), mr);
    structs::fieldMut(c, "TrainSize") = numkit::fromBufferDouble(Dims(1u, numTestSets), trDbl.as_ref(), mr);
    structs::fieldMut(c, "TestSize") = numkit::fromBufferDouble(Dims(1u, numTestSets), tsDbl.as_ref(), mr);
    structs::fieldMut(c, "ImplFoldId_") = numkit::fromBufferDouble(Dims(nObs, 1u), foldDbl.as_ref(), mr);
    structs::fieldMut(c, "IsStratified_") = Value::logicalScalar(stratified, mr);
    return c;
}

Value cvPartitionMaskImpl(const Value &c, bool isTest, const Value &kVal,
                          keel::StringRef fnName, keel::Allocator *mr)
{
    if (!c.isStruct() || !structs::hasField(c, "ImplFoldId_") || !structs::hasField(c, "Type")) {
        throw Error(keel::format("{}: first argument must be a cvpartition object", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:invalidPartition", fnName));
    }
    const keel::i32 foldIdx = (kVal.isUnset() || kVal.isEmpty())
        ? 1
        : argcheck::expectedInteger(
              argcheck::expectedReal(kVal, 2, "i", fnName), 2, "i", fnName);

    const Value &foldVal = structs::field(c, "ImplFoldId_");
    const keel::usize nObs = foldVal.numel();
    const keel::usize numTestSets = keel::as<keel::usize>(structs::field(c, "NumTestSets").toScalar());
    if (foldIdx < 1 || keel::as<keel::usize>(foldIdx) > numTestSets) {
        throw Error(keel::format("{}: fold index {} out of range [1, {}]", fnName, foldIdx, numTestSets),
                    0, 0, fnName, "", keel::format("numkit:{}:badFoldIndex", fnName));
    }

    const keel::String type = structs::field(c, "Type").toString();
    const stem::stats::CvPartitionKind kind = parseCvKind(
        type.as_ref(), fnName, keel::format("numkit:{}:invalidPartition", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> foldIds(nObs, 0, scratch.allocator());
    stem::stats::doubles_to_i32s(coerce::viewDouble(foldVal, scratch), foldIds.as_mut_ref());

    Value out = Value::matrix(nObs, 1u, ValueType::LOGICAL, mr);
    stem::stats::cvpartition_mask_1based(
        foldIds.as_ref(), kind, isTest, foldIdx,
        keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), nObs));
    return out;
}

} // namespace

// ── combnk ───────────────────────────────────────────────────────────────────

Value combnk(const Value &v, const Value &kVal, keel::Allocator *mr)
{
    if (!v.isEmpty() && !v.dims().isVector()) {
        throw Error("combnk: first input V must be a vector", 0, 0, "combnk", "", "numkit:combnk:notVector");
    }
    const keel::i32 k = argcheck::expectedInteger(
        argcheck::expectedReal(kVal, 2, "k", "combnk"), 2, "k", "combnk");
    if (k < 0) {
        throw Error("combnk: K must be non-negative", 0, 0, "combnk", "", "numkit:combnk:badK");
    }
    const keel::usize ku = keel::as<keel::usize>(k);
    const keel::usize nu = v.numel();
    if (ku > nu) {
        if (v.isCell()) return cells::create(0u, ku, mr);
        if (v.isChar()) return Value::forDims(Dims(0u, ku), ValueType::CHAR, mr);
        return Value::matrix(0u, ku, ValueType::DOUBLE, mr);
    }

    const keel::i64 cSigned = stem::stats::combnk_count(nu, ku);
    if (cSigned < 0) {
        throw Error("combnk: combination count overflows", 0, 0, "combnk", "", "numkit:combnk:overflow");
    }
    const keel::usize cu = keel::as<keel::usize>(cSigned);
    if (cu == 0u || ku == 0u) {
        if (v.isCell()) return cells::create(cu, ku, mr);
        if (v.isChar()) return Value::forDims(Dims(cu, ku), ValueType::CHAR, mr);
        return Value::matrix(cu, ku, ValueType::DOUBLE, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> seqIdx(nu, 0.0, sa);
    keel::iota(seqIdx.as_mut_ref(), 0.0);
    keel::Array<keel::f64> idxMat(cu * ku, 0.0, sa);
    keel::discard(stem::stats::combnk_matrix(
        seqIdx.as_ref(), ku,
        keel::MutMatRef<keel::f64>(idxMat.as_mut_ref(), cu, ku), sa));

    keel::Array<keel::usize> rIdx(cu, 0u, sa);
    keel::iota(rIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> cIdx(ku, 0u, sa);
    keel::iota(cIdx.as_mut_ref(), keel::usize{0});

    if (v.isChar()) {
        Value out = Value::forDims(Dims(cu, ku), ValueType::CHAR, mr);
        char *od = out.dataMut<char>();
        const keel::ArrayRef<char> vd = v.span<char>();
        keel::for_each(cIdx.as_ref(), [&](keel::usize c) {
            keel::for_each(rIdx.as_ref(), [&](keel::usize r) {
                const keel::usize srcIdx = keel::as<keel::usize>(idxMat[r + c * cu]);
                od[r + c * cu] = vd[srcIdx];
            });
        });
        return out;
    }
    if (v.isCell()) {
        Value out = cells::create(cu, ku, mr);
        keel::MutArrayRef<Value> dst = cells::itemsMut(out).as_mut_ref();
        keel::for_each(cIdx.as_ref(), [&](keel::usize c) {
            keel::for_each(rIdx.as_ref(), [&](keel::usize r) {
                const keel::usize srcIdx = keel::as<keel::usize>(idxMat[r + c * cu]);
                dst[r + c * cu] = cells::at(v, srcIdx);
            });
        });
        return out;
    }

    const keel::ArrayRef<keel::f64> vals = coerce::viewDouble(v, scratch);
    Value out = Value::matrix(cu, ku, ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
    keel::for_each(cIdx.as_ref(), [&](keel::usize c) {
        keel::for_each(rIdx.as_ref(), [&](keel::usize r) {
            const keel::usize srcRow = cu - 1u - r;
            const keel::usize srcIdx = keel::as<keel::usize>(idxMat[srcRow + c * cu]);
            od[r + c * cu] = vals[srcIdx];
        });
    });
    return out;
}

// ── cvpartition / training / test / repartition ──────────────────────────────

Value cvpartition(const Value &nOrGroup, const Value &method, const Value &kOrP,
                  const Value &opt4, const Value &opt5, const Value &opt6,
                  const Value &opt7, sys::RngContext *rng, keel::Allocator *mr)
{
    keel::unused(opt4);
    keel::unused(opt5);
    keel::unused(opt6);
    keel::unused(opt7);

    if (!method.isText()) {
        throw Error("cvpartition: partition type must be a string",
                    0, 0, "cvpartition", "", "numkit:cvpartition:badType");
    }
    const keel::String typeLower = [&]() {
        keel::String s = method.toString();
        s.to_ascii_lower_in_place();
        return s;
    }();
    const stem::stats::CvPartitionKind kind = parseCvKind(
        typeLower.as_ref(), "cvpartition", "numkit:cvpartition:badType");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::usize nObs = 0u;
    bool stratified = false;
    keel::Array<keel::i32> groupIds(sa);
    keel::usize nGroups = 0u;

    if (nOrGroup.isNumeric() && nOrGroup.isScalar()) {
        const keel::f64 nv = nOrGroup.toScalar();
        if (!keel::is_finite(nv) || nv < 1.0 || nv != keel::floor(nv)) {
            throw Error("cvpartition: N must be a positive integer",
                        0, 0, "cvpartition", "", "numkit:cvpartition:badN");
        }
        nObs = keel::as<keel::usize>(nv);
    } else {
        nObs = nOrGroup.numel();
        if (nObs < 1u) {
            throw Error("cvpartition: grouping vector must be nonempty",
                        0, 0, "cvpartition", "", "numkit:cvpartition:emptyGroup");
        }
        stratified = true;
        keel::Array<keel::String> keys(nObs, sa);
        keel::Array<keel::usize> pos(nObs, 0u, sa);
        keel::iota(pos, keel::usize{0});
        if (nOrGroup.isNumeric() || nOrGroup.isLogical()) {
            const keel::ArrayRef<keel::f64> vals = coerce::viewDouble(nOrGroup, scratch);
            keel::transform(vals, [](keel::f64 v) {
                return keel::format("{:.17g}", v);
            }, keys);
        } else if (nOrGroup.isString()) {
            keel::for_each(pos, [&](keel::usize i) {
                keys[i] = keel::String::from(strings::elemRef(nOrGroup, i));
            });
        } else if (nOrGroup.isCell()) {
            keel::for_each(pos, [&](keel::usize i) {
                keys[i] = cells::at(nOrGroup, i).toString();
            });
        } else {
            keel::for_each(pos, [&](keel::usize i) {
                keys[i] = nOrGroup.toString();
            });
        }
        keel::Array<keel::StringRef> uniq(nObs, sa);
        keel::transform(keys.as_ref(), [](const keel::String &k) { return k.as_ref(); }, uniq);
        keel::sort(uniq);
        uniq.resize(keel::as<keel::usize>(keel::unique(uniq.begin(), uniq.end()) - uniq.begin()));
        nGroups = uniq.size();
        groupIds.resize(nObs);
        keel::transform(keys.as_ref(), [&](const keel::String &k) {
            return keel::as<keel::i32>(keel::lower_bound(uniq.as_ref(), k.as_ref()));
        }, groupIds);
    }

    keel::f64 param = keel::Limits<keel::f64>::quiet_nan();
    const bool hasParam = !kOrP.isUnset() && !kOrP.isEmpty();
    if (kind == stem::stats::CvPartitionKind::Holdout && hasParam) {
        if (!kOrP.isNumeric() || !kOrP.isScalar()) {
            throw Error("cvpartition: Holdout parameter must be a real scalar",
                        0, 0, "cvpartition", "", "numkit:cvpartition:badHoldout");
        }
        param = kOrP.toScalar();
        if (!keel::is_finite(param) || param <= 0.0 || param >= keel::as<keel::f64>(nObs)
            || (param >= 1.0 && param != keel::floor(param))) {
            throw Error("cvpartition: Holdout value must be in (0, 1) or integer in [1, N-1]",
                        0, 0, "cvpartition", "", "numkit:cvpartition:badHoldout");
        }
    } else if (kind == stem::stats::CvPartitionKind::KFold && hasParam) {
        if (!kOrP.isNumeric() || !kOrP.isScalar()) {
            throw Error("cvpartition: KFold K must be a positive integer scalar",
                        0, 0, "cvpartition", "", "numkit:cvpartition:badKFold");
        }
        param = kOrP.toScalar();
        if (!keel::is_finite(param) || param < 2.0 || param > keel::as<keel::f64>(nObs)
            || param != keel::floor(param)) {
            throw Error("cvpartition: KFold K must be an integer in [2, N]",
                        0, 0, "cvpartition", "", "numkit:cvpartition:badKFold");
        }
    }

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> foldIds(nObs, 0, sa);
    keel::usize numTestSets = 1u;
    keel::Array<keel::usize> trainSizes(sa);
    keel::Array<keel::usize> testSizes(sa);
    const keel::Error err = stem::stats::cvpartition_assign(
        groupIds.as_ref(), nGroups, kind, param, rngBridge.streams(),
        foldIds.as_mut_ref(), numTestSets, trainSizes, testSizes, sa);
    if (err.is_err()) {
        throw Error("cvpartition: invalid partition parameters",
                    0, 0, "cvpartition", "", "numkit:cvpartition:badType");
    }

    return buildCvPartitionStruct(typeLower.as_ref(), nObs, numTestSets,
                                  foldIds.as_ref(), trainSizes.as_ref(),
                                  testSizes.as_ref(), stratified, mr);
}

Value training(const Value &c, const Value &k, keel::Allocator *mr)
{
    return cvPartitionMaskImpl(c, false, k, "training", mr);
}

Value test(const Value &c, const Value &k, keel::Allocator *mr)
{
    return cvPartitionMaskImpl(c, true, k, "test", mr);
}

Value repartition(const Value &c, sys::RngContext *rng, keel::Allocator *mr)
{
    if (!c.isStruct() || !structs::hasField(c, "ImplFoldId_") || !structs::hasField(c, "Type")) {
        throw Error("repartition: argument must be a cvpartition object",
                    0, 0, "repartition", "", "numkit:repartition:invalidPartition");
    }
    const keel::String type = structs::field(c, "Type").toString();
    const stem::stats::CvPartitionKind kind = parseCvKind(
        type.as_ref(), "repartition", "numkit:repartition:invalidPartition");
    const Value &oldFold = structs::field(c, "ImplFoldId_");
    const keel::usize nObs = oldFold.numel();
    const keel::usize numTestSets = keel::as<keel::usize>(structs::field(c, "NumTestSets").toScalar());
    const bool stratified = structs::hasField(c, "IsStratified_") && structs::field(c, "IsStratified_").toBool();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<keel::i32> oldIds(nObs, 0, sa);
    stem::stats::doubles_to_i32s(coerce::viewDouble(oldFold, scratch), oldIds.as_mut_ref());

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> newIds(nObs, 0, sa);
    keel::discard(stem::stats::cvpartition_repartition(
        oldIds.as_ref(), kind, numTestSets, rngBridge.streams(), newIds.as_mut_ref(), sa));

    Value out = c;
    keel::Array<keel::f64> foldDbl(nObs, 0.0, sa);
    keel::transform(newIds.as_ref(), [](keel::i32 id) {
        return keel::as<keel::f64>(id);
    }, foldDbl);
    structs::fieldMut(out, "ImplFoldId_") = numkit::fromBufferDouble(Dims(nObs, 1u), foldDbl.as_ref(), mr);
    structs::fieldMut(out, "IsStratified_") = Value::logicalScalar(stratified, mr);
    return out;
}

} // namespace numkit::stats
