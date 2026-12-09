// moving.cpp — Moving-window statistics, smoothing, and Hampel filter.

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
#include <numkit/value/coercions.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

struct MovPlan {
    keel::i32 dim = 0;
    bool omit_nan = false;
    stem::stats::MovingEndpoint ep = stem::stats::MovingEndpoint::Shrink;
    keel::f64 ep_fill = keel::Limits<keel::f64>::quiet_nan();
    bool has_sample_points = false;
    keel::Array<keel::f64> sample_points;
    keel::f64 sp_kb = 0.0;
    keel::f64 sp_kf = 0.0;
    const char *fn_name = "movmean";
};

keel::String toLowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

[[noreturn]] void throwBadMovingWindow(const char *fn)
{
    throw Error(keel::format("{}: Window length must be a finite, positive, real scalar or "
                             "2-element vector of finite, nonnegative, real scalars.", fn),
                0, 0, fn, "", keel::format("numkit:{}:badK", fn));
}

bool isRealNumericOrLogical(const Value &v) noexcept
{
    return (v.isNumeric() && !v.isComplex()) || v.isLogical();
}

Value realViewDouble(const Value &x, const char *fn, keel::Allocator *mr)
{
    if (!isRealNumericOrLogical(x)) {
        throw Error(keel::format("{}: input must be a real numeric or logical array", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badType", fn));
    }
    if (x.type() == ValueType::DOUBLE) return x;
    return numkit::toDoubleArray(x, mr);
}

MovPlan parseMovExtras(keel::ArrayRef<Value> opts, keel::usize start, const char *fn,
                       keel::Allocator *alloc)
{
    MovPlan plan;
    plan.sample_points = keel::Array<keel::f64>(alloc);
    plan.fn_name = fn;
    keel::usize i = start;

    if (i < opts.size() && !opts[i].isText() && !opts[i].isEmpty() && opts[i].isScalar()) {
        plan.dim = keel::as<keel::i32>(opts[i].toScalar());
        ++i;
    }

    if (i < opts.size() && opts[i].isText()) {
        const keel::String raw = opts[i].toString();
        const keel::String s = toLowerAscii(raw.as_ref());
        if (s == "omitnan" || s == "omitmissing") {
            plan.omit_nan = true;
            ++i;
        } else if (s == "includenan" || s == "includemissing") {
            plan.omit_nan = false;
            ++i;
        }
    }

    static constexpr keel::StringRef kMovNv[] = {
        "endpoints", "samplepoints", "datavariables", "replacevalues"
    };
    const keel::String unknownTag = keel::format("numkit:{}:nv", fn);
    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kMovNv), fn, unknownTag.c_str(),
        [&](keel::usize idx, const Value &val) {
            if (idx == 0u) {
                if (val.isText()) {
                    const keel::String rawVal = val.toString();
                    const keel::String s = toLowerAscii(rawVal.as_ref());
                    if (s == "shrink") {
                        plan.ep = stem::stats::MovingEndpoint::Shrink;
                    } else if (s == "discard") {
                        plan.ep = stem::stats::MovingEndpoint::Discard;
                    } else if (s == "fill") {
                        plan.ep = stem::stats::MovingEndpoint::Fill;
                        plan.ep_fill = keel::Limits<keel::f64>::quiet_nan();
                    } else {
                        throw Error(keel::format("{}: Endpoints must be 'shrink', 'discard', 'fill' or a scalar", fn),
                                    0, 0, fn, "", keel::format("numkit:{}:ep", fn));
                    }
                } else if (val.isScalar()) {
                    plan.ep = stem::stats::MovingEndpoint::Scalar;
                    plan.ep_fill = val.toScalar();
                } else {
                    throw Error(keel::format("{}: Endpoints must be a string or numeric scalar", fn),
                                0, 0, fn, "", keel::format("numkit:{}:ep", fn));
                }
            } else if (idx == 1u) {
                if (val.isEmpty() || (!val.dims().isVector() && !val.isScalar()) ||
                    val.isText() || val.isCell() || val.isStruct() ||
                    val.isComplex() || val.isLogical()) {
                    throw Error(keel::format("{}: 'SamplePoints' must be a non-empty real numeric vector "
                                             "of strictly increasing finite values", fn),
                                0, 0, fn, "", keel::format("numkit:{}:samplePts", fn));
                }
                keel::ArenaTemp scratch = keel::get_scratch(alloc);
                const keel::ArrayRef<keel::f64> spv = val.viewDouble(scratch);
                const bool allFinite = keel::all_of(spv, [](keel::f64 v) { return keel::is_finite(v); });
                if (!allFinite || !stem::stats::is_strictly_increasing(spv)) {
                    throw Error(keel::format("{}: 'SamplePoints' must be strictly increasing and finite", fn),
                                0, 0, fn, "", keel::format("numkit:{}:samplePts", fn));
                }
                plan.sample_points.resize(spv.size());
                keel::mem_copy(plan.sample_points.data(), spv.data(),
                               spv.size() * sizeof(keel::f64));
                plan.has_sample_points = true;
            } else {
                const keel::String name = toLowerAscii(kMovNv[idx]);
                throw Error(keel::format("{}: '{}' is for table/timetable inputs (not supported)",
                                         fn, name),
                            0, 0, fn, "", keel::format("numkit:{}:tableOnly", fn));
            }
        });
    return plan;
}

void decodeMovingWindow(const Value &k, const char *fn, MovPlan &plan,
                        keel::i64 &kb, keel::i64 &kf)
{
    if (k.isEmpty() || !k.isNumeric() || k.isComplex()) throwBadMovingWindow(fn);
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> kv = k.viewDouble(scratch);
    if (plan.has_sample_points) {
        if (kv.size() == 1u) {
            const keel::f64 v = kv[0];
            if (!keel::is_finite(v) || v <= 0.0) throwBadMovingWindow(fn);
            plan.sp_kb = 0.5 * v;
            plan.sp_kf = 0.5 * v;
            kb = 0;
            kf = 0;
            return;
        }
        if (kv.size() == 2u) {
            const keel::f64 a = kv[0];
            const keel::f64 b = kv[1];
            if (!keel::is_finite(a) || !keel::is_finite(b) || a < 0.0 || b < 0.0) {
                throwBadMovingWindow(fn);
            }
            plan.sp_kb = a;
            plan.sp_kf = b;
            kb = 0;
            kf = 0;
            return;
        }
        throwBadMovingWindow(fn);
    }

    if (kv.size() == 1u) {
        const keel::f64 v = kv[0];
        if (!keel::is_finite(v) || v <= 0.0 || keel::floor(v) != v) throwBadMovingWindow(fn);
        const keel::usize n = keel::as<keel::usize>(v);
        kb = keel::as<keel::i64>(n / 2u);
        kf = keel::as<keel::i64>((n - 1u) / 2u);
        return;
    }
    if (kv.size() == 2u) {
        const keel::f64 a = kv[0];
        const keel::f64 b = kv[1];
        if (!keel::is_finite(a) || !keel::is_finite(b) ||
            a < 0.0 || b < 0.0 || keel::floor(a) != a || keel::floor(b) != b) {
            throwBadMovingWindow(fn);
        }
        kb = keel::as<keel::i64>(a);
        kf = keel::as<keel::i64>(b);
        return;
    }
    throwBadMovingWindow(fn);
}

Value movingRunDouble(const Value &xd, stem::stats::MovingOp op, keel::i64 kb, keel::i64 kf,
                      keel::i32 normFlag, const MovPlan &plan, keel::Allocator *mr)
{
    const keel::i32 dim = numkit::resolveDim(xd, plan.dim, plan.fn_name);
    if (xd.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);

    const keel::ArrayRef<keel::f64> spRef =
        plan.has_sample_points ? plan.sample_points.as_ref() : keel::ArrayRef<keel::f64>{};
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (xd.isScalar()) {
        if (plan.has_sample_points && spRef.size() != 1u) {
            throw Error(keel::format("{}: 'SamplePoints' length must match the operating dimension length",
                                     plan.fn_name),
                        0, 0, plan.fn_name, "", keel::format("numkit:{}:samplePts", plan.fn_name));
        }
        Value out = Value::scalar(0.0, mr);
        const keel::f64 v = xd.toScalar();
        const stem::stats::MovingEndpoint epEff =
            (plan.ep == stem::stats::MovingEndpoint::Discard)
                ? stem::stats::MovingEndpoint::Shrink
                : plan.ep;
        (void)stem::stats::moving_1d(
            keel::ArrayRef<keel::f64>(&v, 1u), op, kb, kf, epEff, plan.ep_fill,
            plan.omit_nan, normFlag, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), 1u),
            spRef, plan.sp_kb, plan.sp_kf, scratch.allocator());
        return out;
    }

    const keel::ArrayRef<keel::f64> srcRef = xd.viewDouble(scratch);
    if (dim > xd.dims().ndim()) {
        if (plan.has_sample_points && spRef.size() != 1u) {
            throw Error(keel::format("{}: 'SamplePoints' length must match the operating dimension length",
                                     plan.fn_name),
                        0, 0, plan.fn_name, "", keel::format("numkit:{}:samplePts", plan.fn_name));
        }
        const keel::usize outLen = stem::stats::moving_output_len(
            1u, kb, kf, plan.ep, spRef, plan.sp_kb, plan.sp_kf);
        if (outLen == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        Value out = Value::forDims(xd.dims(), ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        const keel::usize n = xd.numel();
        keel::Array<keel::usize> ids(n, scratch.allocator());
        keel::iota(ids.begin(), ids.end(), keel::usize{0});
        keel::for_each(ids.as_ref(), [&](keel::usize idx) {
            (void)stem::stats::moving_1d(
                keel::ArrayRef<keel::f64>(&srcRef[idx], 1u), op, kb, kf, plan.ep, plan.ep_fill,
                plan.omit_nan, normFlag, keel::MutArrayRef<keel::f64>(&dst[idx], 1u),
                spRef, plan.sp_kb, plan.sp_kf, scratch.allocator());
        });
        return out;
    }

    const keel::usize inAxisLen = xd.dims().dim(dim - 1);
    if (plan.has_sample_points && spRef.size() != inAxisLen) {
        throw Error(keel::format("{}: 'SamplePoints' length must match the operating dimension length",
                                 plan.fn_name),
                    0, 0, plan.fn_name, "", keel::format("numkit:{}:samplePts", plan.fn_name));
    }

    const keel::usize outAxisLen = stem::stats::moving_output_len(
        inAxisLen, kb, kf, plan.ep, spRef, plan.sp_kb, plan.sp_kf);
    const Dims outDims = xd.dims().withDim(dim - 1, outAxisLen);
    Value out = Value::forDims(outDims, ValueType::DOUBLE, mr);
    if (outAxisLen == 0u) return out;

    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        xd.dims(), dim, outAxisLen, srcRef, out.asMutArrayRef<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> inSlice, keel::MutArrayRef<keel::f64> outSlice) {
            (void)stem::stats::moving_1d(
                inSlice, op, kb, kf, plan.ep, plan.ep_fill, plan.omit_nan, normFlag,
                outSlice, spRef, plan.sp_kb, plan.sp_kf, scratch.allocator());
        });
    return out;
}

Value finalizeMovingType(const Value &outDouble, ValueType origType, bool preserveInt,
                         bool preserveLogical, bool roundInts, keel::Allocator *mr)
{
    if (origType == ValueType::SINGLE) return numkit::narrowDoubleToSingle(outDouble, mr);
    if (preserveInt && isIntegerType(origType)) {
        if (roundInts) {
            Value rounded = Value::forDims(outDouble.dims(), ValueType::DOUBLE, mr);
            keel::mem_copy(rounded.doubleDataMut(), outDouble.doubleData(),
                           outDouble.numel() * sizeof(keel::f64));
            stem::stats::round_f64_inplace(rounded.asMutArrayRef<keel::f64>());
            return Value::fromBuffer(rounded.dims(), rounded.asArrayRef<keel::f64>(), origType, mr);
        }
        return Value::fromBuffer(outDouble.dims(), outDouble.asArrayRef<keel::f64>(), origType, mr);
    }
    if (preserveLogical && origType == ValueType::LOGICAL) {
        Value lout = Value::forDims(outDouble.dims(), ValueType::LOGICAL, mr);
        keel::transform(outDouble.asArrayRef<keel::f64>(),
                        [](keel::f64 v) -> keel::u8 { return (v != 0.0) ? keel::u8{1} : keel::u8{0}; },
                        keel::MutArrayRef<keel::u8>(lout.logicalDataMut(), lout.numel()));
        return lout;
    }
    return outDouble;
}

Value runSimpleMovOp(const Value &a, const Value &k, keel::ArrayRef<Value> opts,
                     const char *fn, stem::stats::MovingOp op, bool preserveInt,
                     bool preserveLogical, bool roundInts, keel::Allocator *mr)
{
    const ValueType ot = a.type();
    if (!isRealNumericOrLogical(a)) {
        throw Error(keel::format("{}: input must be a real numeric or logical array", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badType", fn));
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    MovPlan plan = parseMovExtras(opts, 0u, fn, scratch.allocator());
    keel::i64 kb = 0;
    keel::i64 kf = 0;
    decodeMovingWindow(k, fn, plan, kb, kf);
    const Value xd = realViewDouble(a, fn, mr);
    Value out = movingRunDouble(xd, op, kb, kf, 0, plan, mr);
    return finalizeMovingType(out, ot, preserveInt, preserveLogical, roundInts, mr);
}

void parseVarStdOpts(keel::ArrayRef<Value> opts, const char *fn,
                     keel::i32 &normFlag, keel::usize &extrasStart)
{
    normFlag = 0;
    extrasStart = 0u;
    if (!opts.empty() && !opts[0].isText() && opts[0].isScalar()) {
        const keel::f64 v = opts[0].toScalar();
        if (v == 0.0 || v == 1.0) {
            normFlag = keel::as<keel::i32>(v);
            extrasStart = 1u;
        }
    }
    if (normFlag != 0 && normFlag != 1) {
        throw Error(keel::format("{}: normFlag must be 0 or 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badNormFlag", fn));
    }
}

Value movmeanReal(const Value &a, const Value & /*k*/, const MovPlan &plan,
                  keel::i64 kb, keel::i64 kf, keel::Allocator *mr)
{
    const ValueType ot = a.type();
    const Value xd = realViewDouble(a, "movmean", mr);
    Value out = movingRunDouble(xd, stem::stats::MovingOp::Mean, kb, kf, 0, plan, mr);
    return (ot == ValueType::SINGLE) ? numkit::narrowDoubleToSingle(out, mr) : out;
}

Value smoothGaussianRun(const Value &x, keel::i64 kb, keel::i64 kf, keel::f64 sigma,
                        keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);

    const keel::i32 nd = x.dims().ndim();
    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcRef = x.viewDouble(scratch);
    if (dim > nd) {
        keel::mem_copy(out.doubleDataMut(), srcRef.data(), x.numel() * sizeof(keel::f64));
        return out;
    }
    const keel::usize axisLen = x.dims().dim(dim - 1);
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        x.dims(), dim, axisLen, srcRef, out.asMutArrayRef<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> s, keel::MutArrayRef<keel::f64> o) {
            (void)stem::stats::smooth_gaussian(s, kb, kf, sigma, false, o);
        });
    return out;
}

Value smoothSgolayRun(const Value &x, keel::i32 frameLen, keel::i32 deg,
                      keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);

    const keel::i32 nd = x.dims().ndim();
    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcRef = x.viewDouble(scratch);
    if (dim > nd) {
        keel::mem_copy(out.doubleDataMut(), srcRef.data(), x.numel() * sizeof(keel::f64));
        return out;
    }

    const keel::usize axisLen = x.dims().dim(dim - 1);
    keel::i32 fe = keel::min(frameLen, keel::as<keel::i32>(axisLen));
    if (fe % 2 == 0) --fe;
    if (fe < deg + 1) fe = (deg + 1) | 1;
    if (fe < 1) fe = 1;

    keel::Array<keel::f64> bMat(scratch.allocator());
    if (fe >= deg + 1) {
        auto res = stem::stats::smooth_sgolay_matrix(fe, deg, scratch.allocator());
        if (res.is_ok()) bMat = keel::move(*res);
    }
    const keel::usize fu = keel::as<keel::usize>(fe);
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        x.dims(), dim, axisLen, srcRef, out.asMutArrayRef<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> s, keel::MutArrayRef<keel::f64> o) {
            if (fe < deg + 1 || s.size() < fu || bMat.empty()) {
                keel::mem_copy(o.data(), s.data(), s.size() * sizeof(keel::f64));
                return;
            }
            (void)stem::stats::smooth_sgolay(s, keel::MatRef<keel::f64>(bMat.as_ref(), fu, fu), o);
        });
    return out;
}

Value smoothLocalRegRun(const Value &x, keel::i32 frameLen, keel::i32 deg,
                        keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);

    const keel::i32 nd = x.dims().ndim();
    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcRef = x.viewDouble(scratch);
    if (dim > nd) {
        keel::mem_copy(out.doubleDataMut(), srcRef.data(), x.numel() * sizeof(keel::f64));
        return out;
    }

    const keel::usize axisLen = x.dims().dim(dim - 1);
    const keel::i32 fe = keel::clamp<keel::i32>(frameLen, 1, keel::as<keel::i32>(axisLen));
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        x.dims(), dim, axisLen, srcRef, out.asMutArrayRef<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> s, keel::MutArrayRef<keel::f64> o) {
            if (s.size() < keel::as<keel::usize>(fe) || fe < 2) {
                keel::mem_copy(o.data(), s.data(), s.size() * sizeof(keel::f64));
                return;
            }
            (void)stem::stats::smooth_local_regress(s, fe, deg, o);
        });
    return out;
}

} // namespace

Value movmean(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    MovPlan plan = parseMovExtras(opts, 0u, "movmean", scratch.allocator());
    keel::i64 kb = 0;
    keel::i64 kf = 0;
    decodeMovingWindow(k, "movmean", plan, kb, kf);

    if (a.isComplex()) {
        const keel::usize n = a.numel();
        Value re = Value::forDims(a.dims(), ValueType::DOUBLE, mr);
        Value im = Value::forDims(a.dims(), ValueType::DOUBLE, mr);
        if (n > 0u) {
            keel::vmath::unpack_complex(a.viewComplex(scratch).data(), re.doubleDataMut(), im.doubleDataMut(), n);
        }
        Value outRe = movmeanReal(re, k, plan, kb, kf, mr);
        Value outIm = movmeanReal(im, k, plan, kb, kf, mr);
        Value out = Value::forDims(outRe.dims(), ValueType::COMPLEX, mr);
        if (out.numel() > 0u) {
            keel::vmath::pack_complex(outRe.doubleData(), outIm.doubleData(),
                                      out.complexDataMut(), out.numel());
        }
        return numkit::narrowDoubleToSingleIf(keel::move(out), a.type() == ValueType::COMPLEX_SINGLE, mr);
    }

    return movmeanReal(a, k, plan, kb, kf, mr);
}

Value movsum(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movsum", stem::stats::MovingOp::Sum,
                          false, false, false, mr);
}

Value movmin(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movmin", stem::stats::MovingOp::Min,
                          true, true, false, mr);
}

Value movmax(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movmax", stem::stats::MovingOp::Max,
                          true, true, false, mr);
}

Value movprod(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movprod", stem::stats::MovingOp::Prod,
                          false, false, false, mr);
}

Value movmedian(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movmedian", stem::stats::MovingOp::Median,
                          true, false, true, mr);
}

Value movvar(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const ValueType ot = a.type();
    if (!isRealNumericOrLogical(a)) {
        throw Error("movvar: input must be a real numeric or logical array",
                    0, 0, "movvar", "", "numkit:movvar:badType");
    }
    keel::i32 normFlag = 0;
    keel::usize start = 0u;
    parseVarStdOpts(opts, "movvar", normFlag, start);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    MovPlan plan = parseMovExtras(opts, start, "movvar", scratch.allocator());
    keel::i64 kb = 0;
    keel::i64 kf = 0;
    decodeMovingWindow(k, "movvar", plan, kb, kf);
    const Value xd = realViewDouble(a, "movvar", mr);
    Value out = movingRunDouble(xd, stem::stats::MovingOp::Var, kb, kf, normFlag, plan, mr);
    return (ot == ValueType::SINGLE) ? numkit::narrowDoubleToSingle(out, mr) : out;
}

Value movstd(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const ValueType ot = a.type();
    if (!isRealNumericOrLogical(a)) {
        throw Error("movstd: input must be a real numeric or logical array",
                    0, 0, "movstd", "", "numkit:movstd:badType");
    }
    keel::i32 normFlag = 0;
    keel::usize start = 0u;
    parseVarStdOpts(opts, "movstd", normFlag, start);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    MovPlan plan = parseMovExtras(opts, start, "movstd", scratch.allocator());
    keel::i64 kb = 0;
    keel::i64 kf = 0;
    decodeMovingWindow(k, "movstd", plan, kb, kf);
    const Value xd = realViewDouble(a, "movstd", mr);
    Value out = movingRunDouble(xd, stem::stats::MovingOp::Var, kb, kf, normFlag, plan, mr);
    if (out.numel() > 0u) {
        keel::vmath::sqrt(out.doubleData(), out.doubleDataMut(), out.numel());
    }
    return (ot == ValueType::SINGLE) ? numkit::narrowDoubleToSingle(out, mr) : out;
}

Value movmad(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movmad", stem::stats::MovingOp::Mad,
                          false, false, false, mr);
}

Value smoothdata(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String method = keel::String::from("movmean");
    keel::i32 k = 0;
    if (!opts.empty()) {
        if (opts[0].isText()) {
            method = opts[0].toString();
        } else {
            k = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(opts[0], 2, "window", "smoothdata"),
                2, "window", "smoothdata");
        }
    }
    if (opts.size() >= 2u && k == 0 && (opts[1].isScalar() || opts[1].numel() == 1u)) {
        k = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opts[1], 3, "window", "smoothdata"),
            3, "window", "smoothdata");
    }

    const keel::String m = toLowerAscii(method.as_ref());
    if (!m.empty() && m != "movmean" && m != "movmedian" && m != "gaussian" &&
        m != "sgolay" && m != "lowess" && m != "loess") {
        throw Error(keel::format("smoothdata: method '{}' not supported "
                                 "(supported: 'movmean', 'movmedian', 'gaussian', 'sgolay', 'lowess', 'loess')",
                                 method),
                    0, 0, "smoothdata", "", "numkit:smoothdata:unsupportedMethod");
    }

    if (k <= 0) {
        const keel::usize n = (a.dims().isVector() || a.isScalar()) ? a.numel() : a.dims().rows();
        keel::i64 autoK = keel::as<keel::i64>(keel::round(0.1 * keel::as<keel::f64>(n)));
        if (autoK < 3) autoK = 3;
        if (autoK > keel::as<keel::i64>(n)) autoK = keel::as<keel::i64>(n);
        k = keel::max<keel::i32>(keel::as<keel::i32>(autoK), 1);
    }

    if (m == "movmean" || m.empty()) {
        return movmean(a, Value::scalar(keel::as<keel::f64>(k), mr), {}, mr);
    }
    if (m == "movmedian") {
        return movmedian(a, Value::scalar(keel::as<keel::f64>(k), mr), {}, mr);
    }

    const ValueType ot = a.type();
    const Value xd = realViewDouble(a, "smoothdata", mr);
    const keel::i32 d = numkit::resolveDim(xd, 0, "smoothdata");
    Value out;
    if (m == "gaussian") {
        const keel::usize kw = keel::as<keel::usize>(k);
        const keel::i64 kb = keel::as<keel::i64>(kw / 2u);
        const keel::i64 kf = keel::as<keel::i64>((kw - 1u) / 2u);
        const keel::f64 sigma = (k > 0) ? keel::as<keel::f64>(k) / 5.0 : 0.2;
        out = smoothGaussianRun(xd, kb, kf, sigma, d, mr);
    } else if (m == "sgolay") {
        out = smoothSgolayRun(xd, k, 2, d, mr);
    } else {
        out = smoothLocalRegRun(xd, k, (m == "loess") ? 2 : 1, d, mr);
    }
    return (ot == ValueType::SINGLE) ? numkit::narrowDoubleToSingle(out, mr) : out;
}

void hampel(const Value &x, const Value &k, const Value &nsigma,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 ki = 3;
    if (!k.isUnset()) {
        ki = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(k, 2, "k", "hampel"), 2, "k", "hampel");
    }
    const keel::f64 nsigmas = nsigma.isUnset() ? 3.0 : nsigma.toScalar();
    if (ki < 0) {
        throw Error("hampel: k must be >= 0", 0, 0, "hampel", "", "numkit:hampel:badK");
    }
    if (!(nsigmas > 0.0)) {
        throw Error("hampel: nsigmas must be positive", 0, 0, "hampel", "", "numkit:hampel:badSigmas");
    }
    if (!x.dims().isVector() && !x.isScalar() && !x.isEmpty()) {
        throw Error("hampel: vector input only", 0, 0, "hampel", "", "numkit:hampel:notVector");
    }

    const ValueType ot = x.type();
    const Value xd = realViewDouble(x, "hampel", mr);
    const keel::usize n = xd.numel();

    Value y = Value::forDims(xd.dims(), ValueType::DOUBLE, mr);
    Value imask = Value::forDims(xd.dims(), ValueType::LOGICAL, mr);
    Value xmed = (outs.size() >= 3u) ? Value::forDims(xd.dims(), ValueType::DOUBLE, mr) : Value();
    Value xsig = (outs.size() >= 4u) ? Value::forDims(xd.dims(), ValueType::DOUBLE, mr) : Value();

    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> srcRef = xd.viewDouble(scratch);
        (void)stem::stats::hampel_1d(
            srcRef, ki, nsigmas, y.asMutArrayRef<keel::f64>(),
            (outs.size() >= 2u) ? keel::MutArrayRef<keel::u8>(imask.logicalDataMut(), imask.numel()) : keel::MutArrayRef<keel::u8>{},
            (outs.size() >= 3u) ? xmed.asMutArrayRef<keel::f64>() : keel::MutArrayRef<keel::f64>{},
            (outs.size() >= 4u) ? xsig.asMutArrayRef<keel::f64>() : keel::MutArrayRef<keel::f64>{},
            scratch.allocator());
    }

    const bool single = (ot == ValueType::SINGLE);
    if (!outs.empty()) {
        outs[0] = single ? numkit::narrowDoubleToSingle(y, mr) : keel::move(y);
    }
    if (outs.size() >= 2u) outs[1] = keel::move(imask);
    if (outs.size() >= 3u) outs[2] = single ? numkit::narrowDoubleToSingle(xmed, mr) : keel::move(xmed);
    if (outs.size() >= 4u) outs[3] = single ? numkit::narrowDoubleToSingle(xsig, mr) : keel::move(xsig);
}

Value hampel(const Value &x, const Value &k, const Value &nsigma, keel::Allocator *mr)
{
    Value out;
    hampel(x, k, nsigma, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
