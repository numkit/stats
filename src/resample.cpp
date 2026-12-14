// src/resample.cpp
//
// Flat C++20 numkit::stats implementations for sampling & resampling:
//   randsample, datasample, bootstrp, bootci, crossval, jackknife, combnk,
//   cvpartition, training, test, repartition.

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

#include "stats_internal.hpp"

namespace numkit::stats {

namespace {

bool parseReplaceFlag(const Value &v, keel::StringRef fn, keel::StringRef tag)
{
    if (v.isLogical() || (v.isScalar() && v.isNumeric())) {
        const keel::f64 b = v.toScalar();
        if (b == 0.0 || b == 1.0) return b != 0.0;
    } else if (v.isText()) {
        const keel::StringRef sr = v.asStringRef();
        if (sr.equals_ignore_ascii_case("true"))  return true;
        if (sr.equals_ignore_ascii_case("false")) return false;
    }
    throw Error(keel::format("{}: REPLACE must be either true or false.", fn),
                0, 0, fn, "", tag);
}

keel::Array<keel::f64> parseWeightVector(const Value &w, keel::usize n,
                                         keel::StringRef fn, keel::StringRef sizeTag,
                                         keel::StringRef badTag, keel::Allocator *alloc)
{
    keel::Array<keel::f64> out(alloc);
    if (w.isUnset() || w.isEmpty()) return out;
    if (!w.dims().isVector() || w.numel() != n) {
        throw Error(keel::format("{}: W must have length {}.", fn, n),
                    0, 0, fn, "", sizeTag);
    }
    out = w.toDoubleArray(alloc);
    if (!keel::all_of(out, [](keel::f64 v) { return v >= 0.0; })) {
        throw Error(keel::format("{}: W must contain non-negative values with at least one positive value.", fn),
                    0, 0, fn, "", badTag);
    }
    const keel::f64 sumw = keel::accumulate(out.data(), out.data() + out.size(), 0.0);
    if (!(sumw > 0.0)) {
        throw Error(keel::format("{}: W must contain non-negative values with at least one positive value.", fn),
                    0, 0, fn, "", badTag);
    }
    return out;
}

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

    Value c = Value::structure(mr);
    c.field("Type") = Value::fromString(typeLower, mr);
    c.field("NumObservations") = Value::scalar(keel::as<keel::f64>(nObs), mr);
    c.field("NumTestSets") = Value::scalar(keel::as<keel::f64>(numTestSets), mr);
    c.field("TrainSize") = numkit::fromBufferDouble(Dims(1u, numTestSets), trDbl.as_ref(), mr);
    c.field("TestSize") = numkit::fromBufferDouble(Dims(1u, numTestSets), tsDbl.as_ref(), mr);
    c.field("ImplFoldId_") = numkit::fromBufferDouble(Dims(nObs, 1u), foldDbl.as_ref(), mr);
    c.field("IsStratified_") = Value::logicalScalar(stratified, mr);
    return c;
}

Value cvPartitionMaskImpl(const Value &c, bool isTest, const Value &kVal,
                          keel::StringRef fnName, keel::Allocator *mr)
{
    if (!c.isStruct() || !c.hasField("ImplFoldId_") || !c.hasField("Type")) {
        throw Error(keel::format("{}: first argument must be a cvpartition object", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:invalidPartition", fnName));
    }
    const keel::i32 foldIdx = (kVal.isUnset() || kVal.isEmpty())
        ? 1
        : argcheck::expectedInteger(
              argcheck::expectedReal(kVal, 2, "i", fnName), 2, "i", fnName);

    const Value &foldVal = c.field("ImplFoldId_");
    const keel::usize nObs = foldVal.numel();
    const keel::usize numTestSets = keel::as<keel::usize>(c.field("NumTestSets").toScalar());
    if (foldIdx < 1 || keel::as<keel::usize>(foldIdx) > numTestSets) {
        throw Error(keel::format("{}: fold index {} out of range [1, {}]", fnName, foldIdx, numTestSets),
                    0, 0, fnName, "", keel::format("numkit:{}:badFoldIndex", fnName));
    }

    const keel::String type = c.field("Type").toString();
    const stem::stats::CvPartitionKind kind = parseCvKind(
        type.as_ref(), fnName, keel::format("numkit:{}:invalidPartition", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> foldIds(nObs, 0, scratch.allocator());
    stem::stats::doubles_to_i32s(foldVal.viewDouble(scratch), foldIds.as_mut_ref());

    Value out = Value::matrix(nObs, 1u, ValueType::LOGICAL, mr);
    stem::stats::cvpartition_mask_1based(
        foldIds.as_ref(), kind, isTest, foldIdx,
        keel::MutArrayRef<keel::u8>(out.logicalDataMut(), nObs));
    return out;
}

} // namespace

// ── randsample ───────────────────────────────────────────────────────────────

Value randsample(const Value &nVal, const Value &kVal, keel::ArrayRef<Value> opts,
                 sys::RngContext *rng, keel::Allocator *mr)
{
    bool havePopulation = false;
    keel::usize nPop = 0u;
    if (nVal.isScalar() && nVal.isNumeric()) {
        const keel::f64 nd = nVal.toScalar();
        if (nd == keel::floor(nd) && nd >= 0.0) {
            nPop = keel::as<keel::usize>(nd);
        } else {
            havePopulation = true;
            nPop = 1u;
        }
    } else {
        havePopulation = true;
        if (!nVal.dims().isVector() || nVal.numel() == 0u) {
            throw Error("randsample: POPULATION must be a vector.",
                        0, 0, "randsample", "", "numkit:randsample:badPopulation");
        }
        nPop = nVal.numel();
    }

    const keel::f64 kD = argcheck::expectedReal(kVal, 2, "k", "randsample");
    const keel::usize k = keel::as<keel::usize>(keel::max(kD, 0.0));

    const bool replace = (opts.size() >= 1u && !opts[0].isEmpty())
        ? parseReplaceFlag(opts[0], "randsample", "numkit:randsample:badReplaceValue")
        : false;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> w(sa);
    if (opts.size() >= 2u && !opts[1].isEmpty()) {
        w = parseWeightVector(opts[1], nPop, "randsample",
                              "numkit:randsample:inputSizeMismatch",
                              "numkit:randsample:invalidWeights", sa);
    }

    if (!replace) {
        if (k > nPop) {
            throw Error(keel::format("randsample: K must be less than or equal {} for sampling without replacement.", nPop),
                        0, 0, "randsample", "", "numkit:randsample:sampleTooLarge");
        }
        if (!w.empty()) {
            throw Error("randsample: weighted sampling without replacement is not supported.",
                        0, 0, "randsample", "", "numkit:randsample:noWeighting");
        }
    }
    if (replace && nPop == 0u) {
        if (k == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        throw Error("randsample: K must be 0 when N=0 or the input population is empty.",
                    0, 0, "randsample", "", "numkit:randsample:emptyPopulation");
    }

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> idx(k, 0, sa);
    if (k > 0u) {
        keel::discard(stem::stats::sample_discrete_indices(
            nPop, k, replace, w.as_ref(), rngBridge.streams(), idx.as_mut_ref(), sa));
    }

    if (!havePopulation)
        return numkit::fromIndices0Based(Dims(k, 1u), idx.as_ref(), mr);

    const bool row = (nVal.dims().dim(0) == 1u && nVal.dims().dim(1) > 1u);
    const Dims outD = row ? Dims(1u, k) : Dims(k, 1u);
    keel::Array<keel::usize> pos(k, 0u, sa);
    keel::iota(pos, keel::usize{0});

    if (nVal.isCell()) {
        Value out = Value::cell(outD.rows(), outD.cols(), mr);
        keel::for_each(pos, [&](keel::usize i) {
            out.cellAt(i) = nVal.cellAt(keel::as<keel::usize>(idx[i]));
        });
        return out;
    }
    if (nVal.isString()) {
        Value out = Value::stringArray(outD.rows(), outD.cols(), mr);
        keel::for_each(pos, [&](keel::usize i) {
            out.stringElemSet(i, nVal.stringElemRef(keel::as<keel::usize>(idx[i])));
        });
        return out;
    }

    const keel::ArrayRef<keel::f64> popView = nVal.viewDouble(scratch);
    keel::Array<keel::f64> gathered(k, 0.0, sa);
    keel::transform(idx.as_ref(), [&](keel::i32 ix) {
        return popView[keel::as<keel::usize>(ix)];
    }, gathered);
    Value out = numkit::fromBufferDouble(outD, gathered.as_ref(), mr);
    return (nVal.type() == ValueType::SINGLE) ? numkit::narrowDoubleToSingle(out, mr) : out;
}

// ── datasample ───────────────────────────────────────────────────────────────

Value datasample(const Value &data, const Value &kVal, keel::ArrayRef<Value> opts,
                 sys::RngContext *rng, keel::Allocator *mr)
{
    if (!kVal.isScalar() || !kVal.isNumeric()) {
        throw Error("datasample: sample size K must be a non-negative integer.",
                    0, 0, "datasample", "", "numkit:datasample:invalidK");
    }
    const keel::f64 kD = kVal.toScalar();
    if (!(kD >= 0.0 && kD == keel::floor(kD))) {
        throw Error("datasample: sample size K must be a non-negative integer.",
                    0, 0, "datasample", "", "numkit:datasample:invalidK");
    }
    const keel::usize k = keel::as<keel::usize>(kD);

    keel::usize dim = 0u;
    keel::ArrayRef<Value> nvOpts = opts;
    if (!opts.empty() && !opts[0].isText() && !opts[0].isObject()) {
        dim = keel::as<keel::usize>(keel::max(opts[0].toScalar(), 1.0));
        nvOpts = opts.slice(1u);
    } else {
        dim = keel::as<keel::usize>(numkit::defaultWorkingDim(data.dims()));
    }

    const keel::usize nd = keel::as<keel::usize>(data.dims().ndim());
    const keel::usize n = (dim <= nd)
        ? data.dims().dim(keel::as<keel::i32>(dim - 1u)) : 1u;

    bool replace = true;
    Value wRaw;
    argcheck::ArgParser ap(nvOpts, "datasample", nvOpts.size() == opts.size() ? 3u : 4u);
    ap.parse(
        argcheck::optCustom("Replace", [&](const Value &v, keel::i32, keel::StringRef) {
            if (!v.isLogical() || !v.isScalar()) {
                throw Error("datasample: REPLACE must be either true or false.",
                            0, 0, "datasample", "", "numkit:datasample:invalidReplace");
            }
            replace = v.toBool();
        }),
        argcheck::optValue(wRaw, "Weights")
    );

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> w = parseWeightVector(
        wRaw, n, "datasample", "numkit:datasample:inputSizeMismatch",
        "numkit:datasample:invalidWeights", sa);

    if (replace) {
        if (n == 0u) {
            if (k == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
            throw Error("datasample: sample size K must be 0 when sampling from empty data.",
                        0, 0, "datasample", "", "numkit:datasample:emptyData");
        }
    } else {
        if (k > n) {
            throw Error(keel::format("datasample: K must be less than or equal to the number of sampled elements ({}).", n),
                        0, 0, "datasample", "", "numkit:datasample:sampleTooLarge");
        }
        if (!w.empty() && keel::count_if(w.as_ref(), [](keel::f64 v) { return v > 0.0; }) < k) {
            throw Error("datasample: there must be at least K positive weights when sampling without replacement.",
                        0, 0, "datasample", "", "numkit:datasample:tooFewPosWeights");
        }
    }

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> idx(k, 0, sa);
    if (k > 0u) {
        keel::discard(stem::stats::sample_discrete_indices(
            n, k, replace, w.as_ref(), rngBridge.streams(), idx.as_mut_ref(), sa));
    }

    const Dims inDims = (dim > nd) ? data.dims().withDim(keel::as<keel::i32>(dim - 1u), 1u) : data.dims();
    const Dims outDims = inDims.withDim(keel::as<keel::i32>(dim - 1u), k);
    const keel::i32 dimI = keel::as<keel::i32>(dim);

    if (data.isCell() || data.isString()) {
        Value out = Value::forDims(outDims, data.isCell() ? ValueType::CELL : ValueType::STRING, mr);
        const keel::usize nIn = data.numel();
        const keel::usize nOut = out.numel();
        keel::Array<keel::usize> srcLin(nIn, 0u, sa);
        keel::iota(srcLin, keel::usize{0});
        keel::Array<keel::usize> outLin(nOut, 0u, sa);
        numkit::transformSlicesAlongDim<keel::usize, keel::usize>(
            inDims, dimI, k, srcLin.as_ref(), outLin.as_mut_ref(),
            [&](keel::usize, keel::ArrayRef<keel::usize> src, keel::MutArrayRef<keel::usize> dst) {
                keel::transform(idx.as_ref(), [&](keel::i32 ix) {
                    return src[keel::as<keel::usize>(ix)];
                }, dst);
            });
        keel::Array<keel::usize> pos(nOut, 0u, sa);
        keel::iota(pos, keel::usize{0});
        if (data.isCell()) {
            const keel::MutArrayRef<Value> dstCells = out.cellDataVec().as_mut_ref();
            keel::for_each(pos, [&](keel::usize i) {
                dstCells[i] = data.cellAt(outLin[i]);
            });
        } else {
            keel::for_each(pos, [&](keel::usize i) {
                out.stringElemSet(i, data.stringElemRef(outLin[i]));
            });
        }
        return out;
    }

    Value out = Value::forDims(outDims, ValueType::DOUBLE, mr);
    const keel::ArrayRef<keel::f64> xv = data.viewDouble(scratch);
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        inDims, dimI, k, xv, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()),
        [&](keel::usize, keel::ArrayRef<keel::f64> src, keel::MutArrayRef<keel::f64> dst) {
            keel::transform(idx.as_ref(), [&](keel::i32 ix) {
                return src[keel::as<keel::usize>(ix)];
            }, dst);
        });
    return out;
}

// ── bootstrp / bootci / crossval / jackknife ─────────────────────────────────

void bootstrp(const Value &nbootVal, const Value &bootfun, const Value &d1,
              keel::ArrayRef<Value> opts, PluginContext *ctx,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!bootfun.isFuncHandle()) {
        throw Error("bootstrp: 2nd argument must be a function handle",
                    0, 0, "bootstrp", "", "numkit:bootstrp:notFuncHandle");
    }
    const keel::i32 nboot = argcheck::expectedInteger(
        argcheck::expectedReal(nbootVal, 1, "nboot", "bootstrp"), 1, "nboot", "bootstrp");
    if (nboot < 1) {
        throw Error("bootstrp: nboot must be >= 1", 0, 0, "bootstrp", "", "numkit:bootstrp:badN");
    }
    const keel::usize rows = d1.dims().dim(0);
    const keel::usize cols = d1.dims().dim(1);
    if (rows == 0u) {
        throw Error("bootstrp: empty data", 0, 0, "bootstrp", "", "numkit:bootstrp:empty");
    }
    if (outs.empty()) return;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    detail::LocalRngBridge rngBridge(ctx ? &ctx->rng() : nullptr);

    keel::usize firstK = 0u;
    auto evalFn = [&](keel::ArrayRef<keel::f64> sampleCm, keel::usize srows,
                      keel::usize scols, keel::Array<keel::f64> &outStat) -> bool {
        Value sampleVal = numkit::fromBufferDouble(Dims(srows, scols), sampleCm, mr);
        Value stat = detail::invokeCallbackScalar(
            ctx, bootfun, keel::ArrayRef<Value>(&sampleVal, 1u), "bootstrp", mr);
        const keel::usize k = stat.numel();
        if (k == 0u) {
            throw Error("bootstrp: bootfun returned empty", 0, 0, "bootstrp", "",
                        "numkit:bootstrp:emptyStat");
        }
        if (firstK == 0u) firstK = k;
        else if (k != firstK) throw Error("bootstrp: bootfun returned varying-size output", 0, 0, "bootstrp", "", "numkit:bootstrp:varyingStat");
        outStat = stat.toDoubleArray(sa);
        return true;
    };
    keel::Array<keel::f64> outCm(sa), samCm(sa);
    keel::usize outK = 0u;
    keel::discard(stem::stats::bootstrp_run(
        rngBridge.streams(), d1.viewDouble(scratch), rows, cols,
        keel::as<keel::usize>(nboot), evalFn, outCm, outK, sa,
        (outs.size() > 1u) ? &samCm : nullptr));
    outs[0] = numkit::fromBufferDouble(Dims(keel::as<keel::usize>(nboot), outK), outCm.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = numkit::fromBufferDouble(Dims(rows, keel::as<keel::usize>(nboot)), samCm.as_ref(), mr);
}

Value bootstrp(const Value &nbootVal, const Value &bootfun, const Value &d1,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    bootstrp(nbootVal, bootfun, d1, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value bootci(const Value &nbootVal, const Value &bootfun,
             keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    const Value *fnPtr = &bootfun;
    const Value *d1Ptr = nullptr;
    keel::ArrayRef<Value> nvOpts = opts;
    if (bootfun.isCell()) {
        if (bootfun.numel() < 2u) {
            throw Error("bootci: cell argument must contain {bootfun, data, ...}",
                        0, 0, "bootci", "", "numkit:bootci:tooFewArgs");
        }
        fnPtr = &bootfun.cellAt(0u);
        d1Ptr = &bootfun.cellAt(1u);
    } else {
        if (opts.empty()) {
            throw Error("bootci: requires data input", 0, 0, "bootci", "", "numkit:bootci:tooFewArgs");
        }
        d1Ptr = &opts[0];
        nvOpts = opts.slice(1u);
    }
    if (!fnPtr->isFuncHandle()) {
        throw Error("bootci: 2nd argument must be a function handle",
                    0, 0, "bootci", "", "numkit:bootci:notFuncHandle");
    }
    const keel::i32 nboot = argcheck::expectedInteger(
        argcheck::expectedReal(nbootVal, 1, "nboot", "bootci"), 1, "nboot", "bootci");
    if (nboot < 10) {
        throw Error("bootci: nboot must be >= 10 for meaningful CI",
                    0, 0, "bootci", "", "numkit:bootci:badN");
    }

    keel::f64 alpha = 0.05;
    keel::i32 kind = 1; // percentile
    if (!nvOpts.empty() && !nvOpts[0].isEmpty()) {
        if (argcheck::isTextScalar(nvOpts[0])) {
            static constexpr argcheck::EnumChoice<keel::i32> kBootTypes[] = {
                {"bca",        0},
                {"per",        1},
                {"perc",       1},
                {"percentile", 1},
                {"norm",       2},
                {"normal",     2},
                {"cper",       3},
                {"basic",      3},
            };
            argcheck::ArgParser ap(nvOpts, "bootci", 3u);
            ap.parse(
                argcheck::optReal(alpha, "Alpha"),
                argcheck::optEnum(kind, "Type", kBootTypes)
            );
        } else {
            alpha = nvOpts[0].toScalar();
        }
        if (!(alpha > 0.0 && alpha < 1.0)) {
            throw Error("bootci: alpha must be in (0, 1)", 0, 0, "bootci", "", "numkit:bootci:alpha");
        }
    }

    Value bootStats = bootstrp(nbootVal, *fnPtr, *d1Ptr, {}, ctx, mr);
    const keel::usize kOut = bootStats.dims().cols();
    Value ci = Value::matrix(2u, kOut, ValueType::DOUBLE, mr);
    if (kOut == 0u) return ci;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<keel::f64> thetaVec(sa);
    Value jackStats;
    keel::ArrayRef<keel::f64> jackView{};
    if (kind == 0 || kind == 2 || kind == 3) {
        Value thetaVal = detail::invokeCallbackScalar(
            ctx, *fnPtr, keel::ArrayRef<Value>(d1Ptr, 1u), "bootci", mr);
        thetaVec = thetaVal.toDoubleArray(sa);
    }
    if (kind == 0) {
        jackStats = jackknife(*fnPtr, *d1Ptr, {}, ctx, mr);
        jackView = jackStats.viewDouble(scratch);
    }
    const keel::usize nJack = jackStats.isUnset() ? 0u : jackStats.dims().rows();

    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        bootStats.dims(), 1, 2u, bootStats.viewDouble(scratch),
        keel::MutArrayRef<keel::f64>(ci.doubleDataMut(), 2u * kOut),
        [&](keel::usize j, keel::ArrayRef<keel::f64> col, keel::MutArrayRef<keel::f64> outCol) {
            const keel::f64 th = (j < thetaVec.size()) ? thetaVec[j] : 0.0;
            const keel::ArrayRef<keel::f64> jCol = (nJack > 0u)
                ? jackView.slice(j * nJack, nJack) : keel::ArrayRef<keel::f64>{};
            keel::discard(stem::stats::bootci_interval(kind, col, th, jCol, alpha, outCol[0], outCol[1], sa));
        });
    return ci;
}

namespace {

keel::Array<keel::usize> iotaSeq(keel::usize n, keel::Allocator *alloc)
{
    keel::Array<keel::usize> s(n, alloc);
    keel::iota(s.begin(), s.end(), keel::usize{0});
    return s;
}

Value sliceRowRange(const Value &src, keel::usize n, keel::usize lo, keel::usize hi,
                    bool keepInside, keel::Allocator *alloc)
{
    keel::ArenaTemp sc = keel::get_scratch(alloc);
    const auto sv = src.viewDouble(sc);
    const bool isRow = (src.dims().dim(0) == 1u && src.dims().dim(1) > 1u);
    const bool isVec = (src.dims().ndim() <= 1 || isRow || src.dims().dim(1) == 1u);
    const keel::usize cols = isVec ? 1u : src.dims().dim(1);
    const keel::usize nOut = keepInside ? (hi - lo) : (n - (hi - lo));
    Value res = (isRow && !keepInside) ? Value::matrix(1u, nOut, ValueType::DOUBLE, alloc)
                                       : Value::matrix(nOut, cols, ValueType::DOUBLE, alloc);
    keel::f64 *dst = res.doubleDataMut();
    const auto colSeq = iotaSeq(cols, sc.allocator()), rowSeq = iotaSeq(n, sc.allocator());
    keel::for_each(colSeq.as_ref(), [&](keel::usize c) {
        keel::usize outR = 0u;
        keel::for_each(rowSeq.as_ref(), [&](keel::usize r) {
            if (((r >= lo) && (r < hi)) == keepInside) dst[outR++ + c * nOut] = sv[r + c * n];
        });
    });
    return res;
}

} // namespace

Value crossval(const Value &fun, const Value &x, keel::ArrayRef<Value> opts,
               PluginContext *ctx, keel::Allocator *mr)
{
    const bool isCrit = fun.isText();
    keel::String critStr;
    if (isCrit) {
        critStr = fun.toString();
        critStr.to_ascii_lower_in_place();
        if (critStr.as_ref() != "mse" && critStr.as_ref() != "mcr")
            throw Error("crossval: criterion must be 'mse' or 'mcr'", 0, 0, "crossval", "", "numkit:crossval:badCriterion");
    } else if (!fun.isFuncHandle()) {
        throw Error("crossval: 1st argument must be a criterion string or function handle",
                    0, 0, "crossval", "", "numkit:crossval:notFuncHandle");
    }
    const keel::usize m = x.dims().dim(0);
    if (m < 2u) throw Error("crossval: need at least 2 observations", 0, 0, "crossval", "", "numkit:crossval:tooSmall");

    const Value *yPtr = nullptr;
    keel::ArrayRef<Value> nvOpts = opts;
    if (isCrit || (!opts.empty() && !opts[0].isText())) {
        if (opts.empty()) throw Error("crossval: missing Y input", 0, 0, "crossval", "", "numkit:crossval:dimMismatch");
        yPtr = &opts[0];
        if (yPtr->dims().dim(0) != m)
            throw Error("crossval: X and Y must have the same number of rows", 0, 0, "crossval", "", "numkit:crossval:dimMismatch");
        nvOpts = opts.slice(1u);
    }

    keel::i32 kFolds = 10;
    bool leaveout = false;
    Value predfun;
    argcheck::ArgParser ap(nvOpts, "crossval", 3u);
    ap.unknownTag("badOption");
    ap.parse(
        argcheck::optInt(kFolds, "KFold"),
        argcheck::optCustom("Leaveout", [&](const Value &val) {
            if (val.isText()) leaveout = val.asStringRef().equals_ignore_ascii_case("on");
            else if (val.isLogical() || (val.isNumeric() && val.isScalar())) leaveout = (val.toScalar() != 0.0);
            else throw Error("crossval: invalid Leaveout value", 0, 0, "crossval", "", "numkit:crossval:badOption");
        }),
        argcheck::optCustom("Predfun", [&](const Value &val) { predfun = val; })
    );

    const keel::usize nFolds = leaveout ? m : keel::as<keel::usize>((kFolds < 2 || kFolds > keel::as<keel::i32>(m))
                                                                    ? keel::as<keel::i32>(keel::min(m, keel::usize{10u}))
                                                                    : kFolds);
    if (isCrit && !predfun.isFuncHandle())
        throw Error("crossval: 'Predfun' function handle required for built-in criterion", 0, 0, "crossval", "", "numkit:crossval:badPredfun");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const auto yv = yPtr ? yPtr->viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto foldSeq = iotaSeq(nFolds, sa);

    if (isCrit) {
        keel::f64 errSum = 0.0;
        const bool isMse = (critStr.as_ref() == "mse");
        keel::for_each(foldSeq.as_ref(), [&](keel::usize f) {
            const keel::usize lo = (f * m) / nFolds, hi = ((f + 1u) * m) / nFolds;
            Value callArgs[3] = {sliceRowRange(x, m, lo, hi, false, sa), sliceRowRange(*yPtr, m, lo, hi, false, sa), sliceRowRange(x, m, lo, hi, true, sa)};
            Value yhat = detail::invokeCallbackScalar(ctx, predfun, keel::ArrayRef<Value>(callArgs, 3u), "crossval", mr);
            const auto yhv = yhat.viewDouble(scratch);
            const auto teSeq = iotaSeq(hi - lo, sa);
            keel::for_each(teSeq.as_ref(), [&](keel::usize i) {
                const keel::f64 yt = yv[lo + i], yp = (i < yhv.size()) ? yhv[i] : yhv[0];
                if (isMse) errSum += (yt - yp) * (yt - yp);
                else if (yt != yp) errSum += 1.0;
            });
        });
        return Value::scalar(errSum / keel::as<keel::f64>(m), mr);
    }
    keel::Array<keel::f64> foldLosses(sa);
    foldLosses.reserve(nFolds);
    keel::for_each(foldSeq.as_ref(), [&](keel::usize f) {
        const keel::usize lo = (f * m) / nFolds, hi = ((f + 1u) * m) / nFolds;
        Value res;
        if (yPtr) {
            Value callArgs[4] = {sliceRowRange(x, m, lo, hi, false, sa), sliceRowRange(*yPtr, m, lo, hi, false, sa),
                                 sliceRowRange(x, m, lo, hi, true, sa),  sliceRowRange(*yPtr, m, lo, hi, true, sa)};
            res = detail::invokeCallbackScalar(ctx, fun, keel::ArrayRef<Value>(callArgs, 4u), "crossval", mr);
        } else {
            Value callArgs[2] = {sliceRowRange(x, m, lo, hi, false, sa), sliceRowRange(x, m, lo, hi, true, sa)};
            res = detail::invokeCallbackScalar(ctx, fun, keel::ArrayRef<Value>(callArgs, 2u), "crossval", mr);
        }
        if (res.numel() != 1u) throw Error("crossval: predfun must return a scalar", 0, 0, "crossval", "", "numkit:crossval:badPredfun");
        foldLosses.push_back(res.toScalar());
    });
    return numkit::fromVectorDouble(foldLosses.as_ref(), false, mr);
}

Value jackknife(const Value &jackfun, const Value &x, keel::ArrayRef<Value> opts,
                PluginContext *ctx, keel::Allocator *mr)
{
    if (!jackfun.isFuncHandle())
        throw Error("jackknife: 1st argument must be a function handle", 0, 0, "jackknife", "", "numkit:jackknife:notFuncHandle");
    auto obsCount = [](const Value &v) -> keel::usize {
        const auto &d = v.dims();
        return (d.ndim() <= 1 || d.dim(0) == 1u || d.dim(1) == 1u) ? v.numel() : d.dim(0);
    };
    const keel::usize n = obsCount(x);
    if (n < 1u) throw Error("jackknife: empty data", 0, 0, "jackknife", "", "numkit:jackknife:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<const Value *> inputs(sa);
    inputs.push_back(&x);
    keel::for_each(opts, [&](const Value &v) {
        if (obsCount(v) != n) throw Error("jackknife: length mismatch across inputs", 0, 0, "jackknife", "", "numkit:jackknife:lenMismatch");
        inputs.push_back(&v);
    });

    const keel::usize nIn = inputs.size();
    const auto inSeq = iotaSeq(nIn, sa), obsSeq = iotaSeq(n, sa);
    keel::usize outK = 0u;
    keel::Array<keel::f64> outCm(sa);
    keel::for_each(obsSeq.as_ref(), [&](keel::usize skip) {
        keel::Array<Value> callArgs(nIn, sa);
        keel::for_each(inSeq.as_ref(), [&](keel::usize mIdx) {
            callArgs[mIdx] = sliceRowRange(*inputs[mIdx], n, skip, skip + 1u, false, sa);
        });
        Value stat = detail::invokeCallbackScalar(ctx, jackfun, callArgs.as_ref(), "jackknife", mr);
        const keel::usize k = stat.numel();
        if (k == 0u) throw Error("jackknife: jackfun returned empty", 0, 0, "jackknife", "", "numkit:jackknife:emptyStat");
        if (outK == 0u) { outK = k; outCm.assign(n * outK, 0.0); }
        else if (k != outK) throw Error("jackknife: jackfun returned varying-size output", 0, 0, "jackknife", "", "numkit:jackknife:varyingStat");
        const auto sv = stat.viewDouble(scratch);
        const auto kSeq = iotaSeq(outK, sa);
        keel::for_each(kSeq.as_ref(), [&](keel::usize j) { outCm[skip + j * n] = sv[j]; });
    });
    return numkit::fromBufferDouble(Dims(n, outK), outCm.as_ref(), mr);
}

// ── combnk ───────────────────────────────────────────────────────────────────

Value combnk(const Value &v, const Value &kVal, keel::Allocator *mr)
{
    const keel::i32 k = argcheck::expectedInteger(
        argcheck::expectedReal(kVal, 2, "k", "combnk"), 2, "k", "combnk");
    if (k < 0) {
        throw Error("combnk: K must be non-negative", 0, 0, "combnk", "", "numkit:combnk:badK");
    }
    const keel::usize ku = keel::as<keel::usize>(k);
    const keel::usize nu = v.numel();
    if (ku > nu) {
        return Value::matrix(0u, ku, ValueType::DOUBLE, mr);
    }

    const keel::i64 cSigned = stem::stats::combnk_count(nu, ku);
    if (cSigned < 0) {
        throw Error("combnk: combination count overflows", 0, 0, "combnk", "", "numkit:combnk:overflow");
    }
    const keel::usize cu = keel::as<keel::usize>(cSigned);
    Value out = Value::matrix(cu, ku, ValueType::DOUBLE, mr);
    if (cu == 0u || ku == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::stats::combnk_matrix(
        v.viewDouble(scratch), ku,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), cu * ku), cu, ku),
        scratch.allocator()));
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
            const keel::ArrayRef<keel::f64> vals = nOrGroup.viewDouble(scratch);
            keel::transform(vals, [](keel::f64 v) {
                return keel::format("{:.17g}", v);
            }, keys);
        } else if (nOrGroup.isString()) {
            keel::for_each(pos, [&](keel::usize i) {
                keys[i] = keel::String::from(nOrGroup.stringElemRef(i));
            });
        } else if (nOrGroup.isCell()) {
            keel::for_each(pos, [&](keel::usize i) {
                keys[i] = nOrGroup.cellAt(i).toString();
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
    if (!c.isStruct() || !c.hasField("ImplFoldId_") || !c.hasField("Type")) {
        throw Error("repartition: argument must be a cvpartition object",
                    0, 0, "repartition", "", "numkit:repartition:invalidPartition");
    }
    const keel::String type = c.field("Type").toString();
    const stem::stats::CvPartitionKind kind = parseCvKind(
        type.as_ref(), "repartition", "numkit:repartition:invalidPartition");
    const Value &oldFold = c.field("ImplFoldId_");
    const keel::usize nObs = oldFold.numel();
    const keel::usize numTestSets = keel::as<keel::usize>(c.field("NumTestSets").toScalar());
    const bool stratified = c.hasField("IsStratified_") && c.field("IsStratified_").toBool();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<keel::i32> oldIds(nObs, 0, sa);
    stem::stats::doubles_to_i32s(oldFold.viewDouble(scratch), oldIds.as_mut_ref());

    detail::LocalRngBridge rngBridge(rng);
    keel::Array<keel::i32> newIds(nObs, 0, sa);
    keel::discard(stem::stats::cvpartition_repartition(
        oldIds.as_ref(), kind, numTestSets, rngBridge.streams(), newIds.as_mut_ref(), sa));

    Value out = c;
    keel::Array<keel::f64> foldDbl(nObs, 0.0, sa);
    keel::transform(newIds.as_ref(), [](keel::i32 id) {
        return keel::as<keel::f64>(id);
    }, foldDbl);
    out.field("ImplFoldId_") = numkit::fromBufferDouble(Dims(nObs, 1u), foldDbl.as_ref(), mr);
    out.field("IsStratified_") = Value::logicalScalar(stratified, mr);
    return out;
}

} // namespace numkit::stats
