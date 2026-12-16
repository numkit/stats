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
#include <numkit/value/value_factory.hpp>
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
    keel::StringRef fn_name = "movmean";
};

keel::String toLowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

[[noreturn]] void throwBadMovingWindow(keel::StringRef fn)
{
    throw Error(keel::format("{}: Window length must be a finite, positive, real scalar or "
                             "2-element vector of finite, nonnegative, real scalars.", fn),
                0, 0, fn, "", keel::format("numkit:{}:badK", fn));
}

bool isRealNumericOrLogical(const Value &v) noexcept
{
    return (v.isNumeric() && !v.isComplex()) || v.isLogical();
}

Value realViewDouble(const Value &x, keel::StringRef fn, keel::Allocator *mr)
{
    if (!isRealNumericOrLogical(x)) {
        throw Error(keel::format("{}: input must be a real numeric or logical array", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badType", fn));
    }
    if (x.type() == ValueType::DOUBLE) return x;
    return numkit::coerce::toDoubleValue(x, mr);
}

MovPlan parseMovExtras(keel::ArrayRef<Value> opts, keel::usize start, keel::StringRef fn,
                       keel::Allocator *alloc)
{
    MovPlan plan;
    plan.sample_points = keel::Array<keel::f64>(alloc);
    plan.fn_name = fn;
    keel::usize i = start;

    if (i < opts.size() && !opts[i].isText() && !opts[i].isEmpty() && opts[i].isScalar()) {
        plan.dim = argcheck::dimArg(opts[i], fn);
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
        opts, i, keel::ArrayRef<keel::StringRef>(kMovNv), fn, unknownTag.as_ref(),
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
                const keel::ArrayRef<keel::f64> spv = coerce::viewDouble(val, scratch);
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

void decodeMovingWindow(const Value &k, keel::StringRef fn, MovPlan &plan,
                        keel::i64 &kb, keel::i64 &kf)
{
    if (k.isEmpty() || !k.isNumeric() || k.isComplex()) throwBadMovingWindow(fn);
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> kv = coerce::viewDouble(k, scratch);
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
        keel::discard(stem::stats::moving_1d(
            keel::ArrayRef<keel::f64>(&v, 1u), op, kb, kf, epEff, plan.ep_fill,
            plan.omit_nan, normFlag, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), 1u),
            spRef, plan.sp_kb, plan.sp_kf, scratch.allocator()));
        return out;
    }

    const keel::ArrayRef<keel::f64> srcRef = coerce::viewDouble(xd, scratch);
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
        keel::f64 *dst = out.dataMut<keel::f64>();
        const keel::usize n = xd.numel();
        keel::Array<keel::usize> ids(n, scratch.allocator());
        keel::iota(ids.begin(), ids.end(), keel::usize{0});
        keel::for_each(ids.as_ref(), [&](keel::usize idx) {
            keel::discard(stem::stats::moving_1d(
                keel::ArrayRef<keel::f64>(&srcRef[idx], 1u), op, kb, kf, plan.ep, plan.ep_fill,
                plan.omit_nan, normFlag, keel::MutArrayRef<keel::f64>(&dst[idx], 1u),
                spRef, plan.sp_kb, plan.sp_kf, scratch.allocator()));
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
        xd.dims(), dim, outAxisLen, srcRef, out.spanMut<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> inSlice, keel::MutArrayRef<keel::f64> outSlice) {
            keel::discard(stem::stats::moving_1d(
                inSlice, op, kb, kf, plan.ep, plan.ep_fill, plan.omit_nan, normFlag,
                outSlice, spRef, plan.sp_kb, plan.sp_kf, scratch.allocator()));
        });
    return out;
}

Value finalizeMovingType(const Value &outDouble, ValueType origType, bool preserveInt,
                         bool preserveLogical, bool roundInts, keel::Allocator *mr)
{
    if (origType == ValueType::SINGLE) return numkit::coerce::narrowDoubleToSingle(outDouble, mr);
    if (preserveInt && isIntegerType(origType)) {
        if (roundInts) {
            Value rounded = Value::forDims(outDouble.dims(), ValueType::DOUBLE, mr);
            keel::mem_copy(rounded.dataMut<keel::f64>(), outDouble.data<keel::f64>(),
                           outDouble.numel() * sizeof(keel::f64));
            stem::stats::round_f64_inplace(rounded.spanMut<keel::f64>());
            return fromBuffer(rounded.dims(), rounded.span<keel::f64>(), origType, mr);
        }
        return fromBuffer(outDouble.dims(), outDouble.span<keel::f64>(), origType, mr);
    }
    if (preserveLogical && origType == ValueType::LOGICAL) {
        Value lout = Value::forDims(outDouble.dims(), ValueType::LOGICAL, mr);
        keel::transform(outDouble.span<keel::f64>(),
                        [](keel::f64 v) -> keel::u8 { return (v != 0.0) ? keel::u8{1} : keel::u8{0}; },
                        keel::MutArrayRef<keel::u8>(lout.logicalSpanMut().data(), lout.numel()));
        return lout;
    }
    return outDouble;
}

Value runSimpleMovOp(const Value &a, const Value &k, keel::ArrayRef<Value> opts,
                     keel::StringRef fn, stem::stats::MovingOp op, bool preserveInt,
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

void parseVarStdOpts(keel::ArrayRef<Value> opts, keel::StringRef fn,
                     keel::i32 &normFlag, keel::usize &extrasStart)
{
    normFlag = 0;
    extrasStart = 0u;
    if (opts.empty()) return;
    if (opts[0].isEmpty()) {
        extrasStart = 1u;
        return;
    }
    if (!opts[0].isText()) {
        if (opts[0].isComplex() || !opts[0].isScalar()) {
            throw Error(keel::format("{}: normFlag must be 0 or 1", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badNormFlag", fn));
        }
        const keel::f64 v = opts[0].toScalar();
        if (v != 0.0 && v != 1.0) {
            throw Error(keel::format("{}: normFlag must be 0 or 1", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badNormFlag", fn));
        }
        normFlag = keel::as<keel::i32>(v);
        extrasStart = 1u;
    }
}

Value movmeanReal(const Value &a, const Value & /*k*/, const MovPlan &plan,
                  keel::i64 kb, keel::i64 kf, keel::Allocator *mr)
{
    const ValueType ot = a.type();
    const Value xd = realViewDouble(a, "movmean", mr);
    Value out = movingRunDouble(xd, stem::stats::MovingOp::Mean, kb, kf, 0, plan, mr);
    return (ot == ValueType::SINGLE) ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
}

Value smoothGaussianRun(const Value &x, keel::i64 kb, keel::i64 kf, keel::f64 sigma,
                        keel::i32 dim, bool omitNan, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);

    const keel::i32 nd = x.dims().ndim();
    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcRef = coerce::viewDouble(x, scratch);
    if (dim > nd) {
        keel::mem_copy(out.dataMut<keel::f64>(), srcRef.data(), x.numel() * sizeof(keel::f64));
        return out;
    }
    const keel::usize axisLen = x.dims().dim(dim - 1);
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        x.dims(), dim, axisLen, srcRef, out.spanMut<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> s, keel::MutArrayRef<keel::f64> o) {
            keel::discard(stem::stats::smooth_gaussian(s, kb, kf, sigma, omitNan, o));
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
    const keel::ArrayRef<keel::f64> srcRef = coerce::viewDouble(x, scratch);
    if (dim > nd) {
        keel::mem_copy(out.dataMut<keel::f64>(), srcRef.data(), x.numel() * sizeof(keel::f64));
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
        x.dims(), dim, axisLen, srcRef, out.spanMut<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> s, keel::MutArrayRef<keel::f64> o) {
            if (fe < deg + 1 || s.size() < fu || bMat.empty()) {
                keel::mem_copy(o.data(), s.data(), s.size() * sizeof(keel::f64));
                return;
            }
            keel::discard(stem::stats::smooth_sgolay(s, keel::MatRef<keel::f64>(bMat.as_ref(), fu, fu), o));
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
    const keel::ArrayRef<keel::f64> srcRef = coerce::viewDouble(x, scratch);
    if (dim > nd) {
        keel::mem_copy(out.dataMut<keel::f64>(), srcRef.data(), x.numel() * sizeof(keel::f64));
        return out;
    }

    const keel::usize axisLen = x.dims().dim(dim - 1);
    const keel::i32 fe = keel::clamp<keel::i32>(frameLen, 1, keel::as<keel::i32>(axisLen));
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        x.dims(), dim, axisLen, srcRef, out.spanMut<keel::f64>(),
        [&](keel::usize, keel::ArrayRef<keel::f64> s, keel::MutArrayRef<keel::f64> o) {
            if (s.size() < keel::as<keel::usize>(fe) || fe < 2) {
                keel::mem_copy(o.data(), s.data(), s.size() * sizeof(keel::f64));
                return;
            }
            keel::discard(stem::stats::smooth_local_regress(s, fe, deg, o));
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
            keel::vmath::unpack_complex(coerce::viewComplex(a, scratch).data(), re.dataMut<keel::f64>(), im.dataMut<keel::f64>(), n);
        }
        Value outRe = movmeanReal(re, k, plan, kb, kf, mr);
        Value outIm = movmeanReal(im, k, plan, kb, kf, mr);
        Value out = Value::forDims(outRe.dims(), ValueType::COMPLEX, mr);
        if (out.numel() > 0u) {
            keel::vmath::pack_complex(outRe.data<keel::f64>(), outIm.data<keel::f64>(),
                                      out.dataMut<keel::c64>(), out.numel());
        }
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), a.type() == ValueType::COMPLEX_SINGLE, mr);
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
    return (ot == ValueType::SINGLE) ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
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
        keel::vmath::sqrt(out.data<keel::f64>(), out.dataMut<keel::f64>(), out.numel());
    }
    return (ot == ValueType::SINGLE) ? numkit::coerce::narrowDoubleToSingle(out, mr) : out;
}

Value movmad(const Value &a, const Value &k, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runSimpleMovOp(a, k, opts, "movmad", stem::stats::MovingOp::Mad,
                          false, false, false, mr);
}

keel::i32 autoSmoothWindow(const Value &xd, keel::i32 dim, keel::f64 sf, keel::Allocator *alloc)
{
    if (xd.isEmpty() || xd.isScalar() || dim > xd.dims().ndim()) return 1;
    const keel::usize n = xd.dims().dim(dim - 1);
    if (n <= 1u || sf == 0.0) return 1;

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::f64> src = coerce::viewDouble(xd, scratch);
    keel::usize turnTotal = 0u;
    keel::usize validSlices = 0u;
    keel::Array<keel::usize> ids(n, scratch.allocator());
    keel::iota(ids.begin(), ids.end(), keel::usize{0});
    keel::Array<keel::f64> finiteBuf(n, scratch.allocator());

    numkit::forEachSliceAlongDim<keel::f64>(
        xd.dims(), dim, src, [&](keel::usize, keel::ArrayRef<keel::f64> s) {
            keel::usize m = 0u;
            keel::for_each(ids.as_ref(), [&](keel::usize j) {
                if (!keel::is_nan(s[j])) finiteBuf[m++] = s[j];
            });
            if (m < 3u) return;
            keel::usize turns = 0u;
            keel::ArrayRef<keel::usize> innerIds(ids.data() + 1u, m - 2u);
            keel::for_each(innerIds, [&](keel::usize j) {
                const keel::f64 d0 = finiteBuf[j] - finiteBuf[j - 1u];
                const keel::f64 d1 = finiteBuf[j + 1u] - finiteBuf[j];
                if ((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0)) ++turns;
            });
            turnTotal += turns;
            ++validSlices;
        });

    const keel::f64 raw = (validSlices == 0u || turnTotal == 0u)
        ? (1.0 + sf * keel::as<keel::f64>(n - 1u))
        : (1.0 + sf * 2.0 * (keel::as<keel::f64>(n - 1u) /
                              (keel::as<keel::f64>(turnTotal) / keel::as<keel::f64>(validSlices))));
    return keel::clamp<keel::i32>(keel::as<keel::i32>(keel::round(raw)), 1, keel::as<keel::i32>(n));
}

void smoothdata(const Value &a, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    static constexpr keel::StringRef kNanFlags[] = {
        "omitnan", "omitmissing", "includenan", "includemissing"
    };
    static constexpr keel::StringRef kSmoothNv[] = {
        "smoothingfactor", "samplepoints", "degree", "datavariables", "replacevalues"
    };

    keel::usize i = 0u;
    keel::i32 dim = 0;
    bool hasDim = false;
    if (i < opts.size() && !opts[i].isText()) {
        if (!opts[i].isEmpty()) {
            dim = argcheck::dimArg(opts[i], "smoothdata");
            hasDim = true;
        }
        ++i;
    }

    keel::String m = keel::String::from("movmean");
    keel::i32 k = 0;
    bool hasWin = false;
    if (i < opts.size() && opts[i].isText()) {
        const keel::String cand = toLowerAscii(opts[i].toString().as_ref());
        const bool isFlagOrNv =
            argcheck::matchStringChoice(opts[i], keel::ArrayRef<keel::StringRef>(kNanFlags)) >= 0 ||
            argcheck::matchStringChoice(opts[i], keel::ArrayRef<keel::StringRef>(kSmoothNv)) >= 0;
        if (!isFlagOrNv) {
            if (!cand.empty() && cand != "movmean" && cand != "movmedian" && cand != "gaussian" &&
                cand != "sgolay" && cand != "lowess" && cand != "loess") {
                throw Error(keel::format("smoothdata: method '{}' not supported "
                                         "(supported: 'movmean', 'movmedian', 'gaussian', 'sgolay', 'lowess', 'loess')",
                                         opts[i].toString()),
                            0, 0, "smoothdata", "", "numkit:smoothdata:unsupportedMethod");
            }
            if (!cand.empty()) m = keel::String::from(cand.as_ref());
            ++i;
            if (i < opts.size() && !opts[i].isText()) {
                if (!opts[i].isEmpty()) {
                    k = argcheck::expectedPositiveInteger(
                        argcheck::expectedReal(opts[i], keel::as<keel::i32>(i + 2u), "window", "smoothdata"),
                        keel::as<keel::i32>(i + 2u), "window", "smoothdata");
                    hasWin = true;
                }
                ++i;
            }
        }
    }

    bool omitNan = true;
    if (i < opts.size() && opts[i].isText()) {
        const keel::i32 nfIdx = argcheck::matchStringChoice(opts[i], keel::ArrayRef<keel::StringRef>(kNanFlags));
        if (nfIdx >= 0) {
            omitNan = (nfIdx <= 1);
            ++i;
        }
    }

    keel::f64 sf = 0.25;
    keel::i32 deg = (m == "lowess") ? 1 : 2;
    const Value *samplePts = nullptr;
    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kSmoothNv), "smoothdata", "numkit:smoothdata:nv",
        [&](keel::usize idx, const Value &val) {
            if (idx == 0u) {
                const keel::f64 v = argcheck::expectedReal(val, 0, "SmoothingFactor", "smoothdata");
                if (!keel::is_finite(v) || v < 0.0 || v > 1.0) {
                    throw Error("smoothdata: 'SmoothingFactor' must be a scalar between 0 and 1",
                                0, 0, "smoothdata", "", "numkit:smoothdata:badSmoothingFactor");
                }
                sf = v;
            } else if (idx == 1u) {
                samplePts = &val;
            } else if (idx == 2u) {
                const keel::f64 dv = argcheck::expectedReal(val, 0, "Degree", "smoothdata");
                if (!keel::is_finite(dv) || dv < 0.0 || keel::floor(dv) != dv) {
                    throw Error("smoothdata: 'Degree' must be a nonnegative integer scalar",
                                0, 0, "smoothdata", "", "numkit:smoothdata:badDegree");
                }
                deg = keel::as<keel::i32>(dv);
            }
        });

    if (outs.empty()) return;

    const keel::i32 d = hasDim ? dim : numkit::resolveDim(a, 0, "smoothdata");
    const ValueType ot = a.type();
    if (!hasWin) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (a.isComplex()) {
            const keel::usize n = a.numel();
            Value re = Value::forDims(a.dims(), ValueType::DOUBLE, scratch.allocator());
            Value im = Value::forDims(a.dims(), ValueType::DOUBLE, scratch.allocator());
            if (n > 0u) {
                keel::vmath::unpack_complex(coerce::viewComplex(a, scratch).data(),
                                            re.dataMut<keel::f64>(), im.dataMut<keel::f64>(), n);
            }
            keel::discard(im);
            k = autoSmoothWindow(re, d, sf, scratch.allocator());
        } else {
            const Value xdTmp = realViewDouble(a, "smoothdata", scratch.allocator());
            k = autoSmoothWindow(xdTmp, d, sf, scratch.allocator());
        }
    }

    Value out;
    if (m == "movmean" || m == "movmedian") {
        keel::Array<Value> movOpts(mr);
        movOpts.push_back(Value::scalar(keel::as<keel::f64>(d), mr));
        movOpts.push_back(Value::fromString(omitNan ? "omitnan" : "includenan", mr));
        if (samplePts) {
            movOpts.push_back(Value::fromString("SamplePoints", mr));
            movOpts.push_back(*samplePts);
        }
        const Value kv = Value::scalar(keel::as<keel::f64>(k), mr);
        out = (m == "movmean") ? movmean(a, kv, movOpts.as_ref(), mr)
                               : movmedian(a, kv, movOpts.as_ref(), mr);
    } else {
        const Value xd = realViewDouble(a, "smoothdata", mr);
        if (m == "gaussian") {
            const keel::usize kw = keel::as<keel::usize>(k);
            const keel::i64 kb = keel::as<keel::i64>(kw / 2u);
            const keel::i64 kf = keel::as<keel::i64>((kw - 1u) / 2u);
            const keel::f64 sigma = (k > 0) ? keel::as<keel::f64>(k) / 5.0 : 0.2;
            out = smoothGaussianRun(xd, kb, kf, sigma, d, omitNan, mr);
        } else if (m == "sgolay") {
            out = smoothSgolayRun(xd, k, deg, d, mr);
        } else {
            out = smoothLocalRegRun(xd, k, deg, d, mr);
        }
        out = numkit::coerce::narrowDoubleToSingleIf(keel::move(out), ot == ValueType::SINGLE, mr);
    }

    outs[0] = keel::move(out);
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(k), mr);
    }
}

Value smoothdata(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    smoothdata(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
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
    if (x.dims().ndim() > 2) {
        throw Error("hampel: N-D arrays are not supported", 0, 0, "hampel", "", "numkit:hampel:not2D");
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
        const keel::ArrayRef<keel::f64> srcRef = coerce::viewDouble(xd, scratch);
        auto runSlice = [&](keel::usize offset, keel::usize len) {
            keel::discard(stem::stats::hampel_1d(
                keel::ArrayRef<keel::f64>(srcRef.data() + offset, len), ki, nsigmas,
                keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>() + offset, len),
                (outs.size() >= 2u) ? keel::MutArrayRef<keel::u8>(imask.logicalSpanMut().data() + offset, len) : keel::MutArrayRef<keel::u8>{},
                (outs.size() >= 3u) ? keel::MutArrayRef<keel::f64>(xmed.dataMut<keel::f64>() + offset, len) : keel::MutArrayRef<keel::f64>{},
                (outs.size() >= 4u) ? keel::MutArrayRef<keel::f64>(xsig.dataMut<keel::f64>() + offset, len) : keel::MutArrayRef<keel::f64>{},
                scratch.allocator()));
        };
        if (xd.dims().isVector() || xd.isScalar()) {
            runSlice(0u, n);
        } else {
            const keel::usize r = xd.dims().dim(0);
            const keel::usize c = xd.dims().dim(1);
            keel::Array<keel::usize> colIds(c, scratch.allocator());
            keel::iota(colIds.begin(), colIds.end(), keel::usize{0});
            keel::for_each(colIds.as_ref(), [&](keel::usize col) { runSlice(col * r, r); });
        }
    }

    const bool single = (ot == ValueType::SINGLE);
    if (!outs.empty()) {
        outs[0] = single ? numkit::coerce::narrowDoubleToSingle(y, mr) : keel::move(y);
    }
    if (outs.size() >= 2u) outs[1] = keel::move(imask);
    if (outs.size() >= 3u) outs[2] = single ? numkit::coerce::narrowDoubleToSingle(xmed, mr) : keel::move(xmed);
    if (outs.size() >= 4u) outs[3] = single ? numkit::coerce::narrowDoubleToSingle(xsig, mr) : keel::move(xsig);
}

Value hampel(const Value &x, const Value &k, const Value &nsigma, keel::Allocator *mr)
{
    Value out;
    hampel(x, k, nsigma, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
