// src/stats_internal.hpp
//
// Shared internal helpers for the flat `numkit::stats` library TUs.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/function_ref.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <keel/vmath.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/interp.h>
#include <stem/stats.h>

namespace numkit::stats::detail {

/// @brief Invoke a user callback stored inside a @ref Value via @p ctx.
inline Value invokeCallbackScalar(PluginContext *ctx,
                                  const Value &fnVal,
                                  keel::ArrayRef<Value> args,
                                  keel::StringRef caller,
                                  keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fnVal, ctx, caller, mr);
    return ctx->callFunctionHandle(fnVal, args);
}

/// @brief Wire a stem::stats::RngStreams bridge onto a sys::RngContext (or local ephemeral stream).
struct LocalRngBridge {
    sys::RngContext localRng;
    sys::RngContext *active = nullptr;
    struct U32Op {
        sys::RngContext *r;
        keel::u32 operator()() const { return (*r)(); }
    } u32Op;
    struct UnifOp {
        sys::RngContext *r;
        keel::f64 operator()() const noexcept { return r->nextUniform(); }
    } unifOp;
    struct NormOp {
        sys::RngContext *r;
        keel::f64 operator()() const noexcept { return r->nextNormal(); }
    } normOp;

    explicit LocalRngBridge(sys::RngContext *rng) noexcept
        : active(rng ? rng : &localRng), u32Op{active}, unifOp{active}, normOp{active} {}

    [[nodiscard]] stem::stats::RngStreams streams() const noexcept
    {
        stem::stats::RngStreams s{};
        s.next_u32 = u32Op;
        s.next_uniform = unifOp;
        s.next_normal = normOp;
        return s;
    }
};

namespace detail_stat_tuple {

template <keel::usize... Is> struct IdxSeq {};
template <keel::usize N, keel::usize... Is> struct MakeIdxSeqImpl : MakeIdxSeqImpl<N - 1u, N - 1u, Is...> {};
template <keel::usize... Is> struct MakeIdxSeqImpl<0u, Is...> { using Type = IdxSeq<Is...>; };
template <keel::usize N> using MakeIdxSeq = typename MakeIdxSeqImpl<N>::Type;

template <keel::usize K, typename Fn, keel::usize... Is>
[[nodiscard]] inline keel::Tuple<Value, Value> evalStatSameNumelTuple(const keel::f64 *const (&ptrs)[K],
                                                                      const keel::usize (&numels)[K],
                                                                      keel::usize nMax,
                                                                      const Dims &refDims,
                                                                      Fn fn,
                                                                      keel::Allocator *mr,
                                                                      IdxSeq<Is...>)
{
    Value outM = Value::forDimsUninit(refDims, ValueType::DOUBLE, mr);
    Value outV = Value::forDimsUninit(refDims, ValueType::DOUBLE, mr);
    keel::f64 *pm = outM.dataMut<keel::f64>();
    keel::f64 *pv = outV.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < nMax; ++i) {
        auto [m, v] = fn(ptrs[Is][numels[Is] == 1u ? 0u : i]...);
        pm[i] = m;
        pv[i] = v;
    }
    return {keel::move(outM), keel::move(outV)};
}

} // namespace detail_stat_tuple

/// Apply `fn(f64...) -> Tuple<f64, f64>` (mean, var) across scalars and equal-numel parameter arrays.
template <typename Fn, typename... Args>
    requires (sizeof...(Args) >= 1u)
[[nodiscard]] inline keel::Tuple<Value, Value> mapStatPairSameNumel(Fn fn, keel::Allocator *mr,
                                                                    keel::StringRef fnName, const Args &... args)
{
    const Value *inputs[sizeof...(Args)] = {&args...};
    const keel::usize numels[sizeof...(Args)] = {args.numel()...};
    keel::usize nMax = 0u;
    const Value *ref = inputs[0];
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] == 0u)
            return {Value::forDims(inputs[k]->dims(), ValueType::DOUBLE, mr),
                    Value::forDims(inputs[k]->dims(), ValueType::DOUBLE, mr)};
        if (numels[k] > nMax) {
            nMax = numels[k];
            ref = inputs[k];
        }
    }
    if (nMax == 1u) {
        auto [m, v] = fn(args.toScalar()...);
        return {Value::scalar(m, mr), Value::scalar(v, mr)};
    }
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] != 1u && numels[k] != nMax) {
            throw Error(keel::format("{}: args must be same size or scalar", fnName),
                        0, 0, fnName, "", "numkit:dim");
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ptrs[sizeof...(Args)] = {numkit::coerce::viewDouble(args, scratch).data()...};
    return detail_stat_tuple::evalStatSameNumelTuple<sizeof...(Args)>(
        ptrs, numels, nMax, ref->dims(), fn, mr, detail_stat_tuple::MakeIdxSeq<sizeof...(Args)>{});
}

/// Replace non-NaN elements of a DOUBLE or SINGLE Value with their upper-tail complement `1.0 - p`.
inline void applyUpperComplementInPlace(Value &y) noexcept
{
    if (y.type() == ValueType::DOUBLE) {
        keel::f64 *d = y.dataMut<keel::f64>();
        keel::vmath::scalar_sub<keel::f64>(1.0, d, d, y.numel());
    } else if (y.type() == ValueType::SINGLE) {
        keel::f32 *d = y.dataMut<keel::f32>();
        keel::vmath::scalar_sub<keel::f32>(1.0f, d, d, y.numel());
    }
}

[[nodiscard]] inline bool isUpperKeyword(const Value &v) noexcept
{
    return argcheck::isTextScalar(v) && v.asStringRef().equals_ignore_ascii_case("upper");
}

inline bool parseStrictUpperFlag(const Value &flag, keel::StringRef fn)
{
    if (flag.isUnset()) return false;
    if (isUpperKeyword(flag)) return true;
    throw Error(keel::format("{}: invalid tail flag (expected 'upper')", fn),
                0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
}

inline keel::ArrayRef<Value> stripStrictUpper(keel::ArrayRef<Value> opts, keel::usize maxRem,
                                              keel::StringRef fn, bool &upper)
{
    upper = false;
    if (opts.empty()) return opts;
    keel::ArrayRef<Value> rem = opts;
    if (opts[opts.size() - 1u].isText()) {
        if (!isUpperKeyword(opts[opts.size() - 1u]))
            throw Error(keel::format("{}: unrecognized flag (expected 'upper')", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        upper = true;
        rem = opts.slice(0u, opts.size() - 1u);
    }
    if (keel::any_of(rem, [](const Value &v) noexcept { return v.isText(); }))
        throw Error(keel::format("{}: unrecognized text argument (expected 'upper')", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
    if (rem.size() > maxRem)
        throw Error(keel::format("{}: too many input arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:nargin", fn));
    return rem;
}

inline void parsePcov2x2(const Value &pcov, keel::StringRef fn,
                         keel::f64 &v11, keel::f64 &v12, keel::f64 &v22)
{
    if (pcov.isUnset() || pcov.isEmpty())
        throw Error(keel::format("{}: PCOV matrix is required for confidence bounds", fn),
                    0, 0, fn, "", keel::format("numkit:{}:pcov", fn));
    if (!pcov.isNumeric() || pcov.isComplex() || pcov.dims().rows() != 2u || pcov.dims().cols() != 2u)
        throw Error(keel::format("{}: PCOV must be a real 2x2 matrix", fn),
                    0, 0, fn, "", keel::format("numkit:{}:pcov", fn));
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const auto pv = numkit::coerce::viewDouble(pcov, scratch);
    v11 = pv[0];
    v12 = pv[1];
    v22 = pv[3];
}

inline keel::f64 parsePcov1x1(const Value &pcov, keel::StringRef fn)
{
    if (pcov.isUnset() || pcov.isEmpty())
        throw Error(keel::format("{}: PCOV scalar is required for confidence bounds", fn),
                    0, 0, fn, "", keel::format("numkit:{}:pcov", fn));
    if (!pcov.isNumeric() || pcov.isComplex() || pcov.numel() != 1u)
        throw Error(keel::format("{}: PCOV must be a real scalar", fn),
                    0, 0, fn, "", keel::format("numkit:{}:pcov", fn));
    return pcov.toScalar();
}

inline keel::f64 parseConfAlpha(const Value &alphaVal, keel::StringRef fn)
{
    if (alphaVal.isUnset() || alphaVal.isEmpty()) return 0.05;
    if (!alphaVal.isNumeric() || alphaVal.isComplex() || alphaVal.numel() != 1u)
        throw Error(keel::format("{}: ALPHA must be a real scalar in (0, 1)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badAlpha", fn));
    const keel::f64 a = alphaVal.toScalar();
    if (!(a > 0.0 && a < 1.0))
        throw Error(keel::format("{}: ALPHA must be in (0, 1)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badAlpha", fn));
    return a;
}

template <typename Fn>
inline void emitDistCi2Param(Fn fnKernel, const Value &x, const Value &p1, const Value &p2,
                             const Value &pcov, const Value &alphaVal,
                             keel::MutArrayRef<Value> outs, keel::StringRef fnName,
                             keel::Allocator *mr)
{
    if (outs.empty()) return;
    keel::f64 v11 = 0.0, v12 = 0.0, v22 = 0.0;
    parsePcov2x2(pcov, fnName, v11, v12, v22);
    const keel::f64 alpha = parseConfAlpha(alphaVal, fnName);
    const Value *inputs[3] = {&x, &p1, &p2};
    const keel::usize numels[3] = {x.numel(), p1.numel(), p2.numel()};
    const bool anySingle = (x.type() == ValueType::SINGLE) ||
                           (p1.type() == ValueType::SINGLE) ||
                           (p2.type() == ValueType::SINGLE);
    if (numels[0] == 0u || numels[1] == 0u || numels[2] == 0u) {
        const Dims &ed = (numels[0] == 0u) ? x.dims() : ((numels[1] == 0u) ? p1.dims() : p2.dims());
        const ValueType vt = anySingle ? ValueType::SINGLE : ValueType::DOUBLE;
        if (outs.size() >= 1u) outs[0] = Value::forDims(ed, vt, mr);
        if (outs.size() >= 2u) outs[1] = Value::forDims(ed, vt, mr);
        if (outs.size() >= 3u) outs[2] = Value::forDims(ed, vt, mr);
        return;
    }
    const keel::usize nMax = keel::max(numels[0], keel::max(numels[1], numels[2]));
    const Value *ref = (numels[0] == nMax) ? inputs[0] : ((numels[1] == nMax) ? inputs[1] : inputs[2]);
    if ((numels[0] != 1u && numels[0] != nMax) ||
        (numels[1] != 1u && numels[1] != nMax) ||
        (numels[2] != 1u && numels[2] != nMax))
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:size", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = numkit::coerce::viewDouble(x, scratch);
    const auto v1 = numkit::coerce::viewDouble(p1, scratch);
    const auto v2 = numkit::coerce::viewDouble(p2, scratch);
    Value o0 = Value::forDimsUninit(ref->dims(), ValueType::DOUBLE, mr);
    Value o1 = Value::forDimsUninit(ref->dims(), ValueType::DOUBLE, mr);
    Value o2 = Value::forDimsUninit(ref->dims(), ValueType::DOUBLE, mr);
    keel::f64 *d0 = o0.dataMut<keel::f64>();
    keel::f64 *d1 = o1.dataMut<keel::f64>();
    keel::f64 *d2 = o2.dataMut<keel::f64>();
    keel::Array<keel::usize> idx(nMax, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    keel::for_each(idx.as_ref(), [&](keel::usize i) noexcept {
        const auto r = fnKernel(xv[numels[0] == 1u ? 0u : i],
                                v1[numels[1] == 1u ? 0u : i],
                                v2[numels[2] == 1u ? 0u : i],
                                v11, v12, v22, alpha);
        d0[i] = r.val;
        d1[i] = r.lo;
        d2[i] = r.up;
    });
    if (outs.size() >= 1u) outs[0] = numkit::coerce::narrowDoubleToSingleIf(o0, anySingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(o1, anySingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(o2, anySingle, mr);
}

template <typename Fn>
inline void emitDistCi1Param(Fn fnKernel, const Value &x, const Value &p1,
                             const Value &pcov, const Value &alphaVal,
                             keel::MutArrayRef<Value> outs, keel::StringRef fnName,
                             keel::Allocator *mr)
{
    if (outs.empty()) return;
    const keel::f64 v11 = parsePcov1x1(pcov, fnName);
    const keel::f64 alpha = parseConfAlpha(alphaVal, fnName);
    const keel::usize n0 = x.numel();
    const keel::usize n1 = p1.numel();
    const bool anySingle = (x.type() == ValueType::SINGLE) || (p1.type() == ValueType::SINGLE);
    if (n0 == 0u || n1 == 0u) {
        const Dims &ed = (n0 == 0u) ? x.dims() : p1.dims();
        const ValueType vt = anySingle ? ValueType::SINGLE : ValueType::DOUBLE;
        if (outs.size() >= 1u) outs[0] = Value::forDims(ed, vt, mr);
        if (outs.size() >= 2u) outs[1] = Value::forDims(ed, vt, mr);
        if (outs.size() >= 3u) outs[2] = Value::forDims(ed, vt, mr);
        return;
    }
    const keel::usize nMax = keel::max(n0, n1);
    const Value *ref = (n0 == nMax) ? &x : &p1;
    if ((n0 != 1u && n0 != nMax) || (n1 != 1u && n1 != nMax))
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:size", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = numkit::coerce::viewDouble(x, scratch);
    const auto v1 = numkit::coerce::viewDouble(p1, scratch);
    Value o0 = Value::forDimsUninit(ref->dims(), ValueType::DOUBLE, mr);
    Value o1 = Value::forDimsUninit(ref->dims(), ValueType::DOUBLE, mr);
    Value o2 = Value::forDimsUninit(ref->dims(), ValueType::DOUBLE, mr);
    keel::f64 *d0 = o0.dataMut<keel::f64>();
    keel::f64 *d1 = o1.dataMut<keel::f64>();
    keel::f64 *d2 = o2.dataMut<keel::f64>();
    keel::Array<keel::usize> idx(nMax, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    keel::for_each(idx.as_ref(), [&](keel::usize i) noexcept {
        const auto r = fnKernel(xv[n0 == 1u ? 0u : i], v1[n1 == 1u ? 0u : i], v11, alpha);
        d0[i] = r.val;
        d1[i] = r.lo;
        d2[i] = r.up;
    });
    if (outs.size() >= 1u) outs[0] = numkit::coerce::narrowDoubleToSingleIf(o0, anySingle, mr);
    if (outs.size() >= 2u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(o1, anySingle, mr);
    if (outs.size() >= 3u) outs[2] = numkit::coerce::narrowDoubleToSingleIf(o2, anySingle, mr);
}

/// @brief Evaluate 1-D spline / pchip / makima interpolation for `fillmissing`.
inline void interp1ShapeFill(keel::i32 code,
                             keel::ArrayRef<keel::f64> xg,
                             keel::ArrayRef<keel::f64> yg,
                             keel::ArrayRef<keel::f64> xq,
                             keel::Array<keel::f64> &yq,
                             keel::Allocator *alloc)
{
    keel::StringRef fn = (code == 6) ? keel::StringRef("spline")
                       : (code == 7) ? keel::StringRef("pchip")
                                     : keel::StringRef("makima");
    if (xg.size() != yg.size()) {
        throw Error(keel::format("{}: x and y must have same length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:lengthMismatch", fn));
    }
    if (xg.size() < 2u) {
        throw Error(keel::format("{}: need at least 2 data points", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooFewPoints", fn));
    }
    const stem::interp::Interp1Method method = (code == 6)
        ? stem::interp::Interp1Method::Spline
        : (code == 7) ? stem::interp::Interp1Method::Pchip
                      : stem::interp::Interp1Method::Makima;
    const stem::interp::Interp1Options opts{method, stem::interp::ExtrapMode::Default, 0.0};
    yq.resize(xq.size());
    keel::discard(stem::interp::interp1(xg, yg, xq, opts, yq.as_mut_ref(), alloc));
}

template <typename Fn>
inline void eachIndex(keel::usize n, keel::Allocator *alloc, Fn &&fn)
{
    if (n == 0u) return;
    keel::Array<keel::usize> idx(n, alloc);
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    keel::for_each(idx.as_ref(), fn);
}

[[nodiscard]] inline bool isIntClass(ValueType t) noexcept
{
    return t == ValueType::INT8 || t == ValueType::INT16 || t == ValueType::INT32
        || t == ValueType::INT64 || t == ValueType::UINT8 || t == ValueType::UINT16
        || t == ValueType::UINT32 || t == ValueType::UINT64;
}

inline keel::Array<Value> collectFixedArgs(const Value &a0, const Value &a1, const Value &a2,
                                           const Value &a3, keel::Allocator *alloc)
{
    keel::Array<Value> out(alloc);
    out.push_back(a0);
    if (!a1.isUnset()) out.push_back(a1);
    if (!a2.isUnset()) out.push_back(a2);
    if (!a3.isUnset()) out.push_back(a3);
    return out;
}

keel::Array<keel::f64> validateSamplePts(const Value &sp, keel::usize expectedLen,
                                         bool arrayIsEmpty, bool floatOnly,
                                         keel::StringRef fn, keel::Allocator *mr);

void registerProbDistClasses(PluginContext &ctx);
void registerHaltonsetClass(PluginContext &ctx);

[[nodiscard]] Value makeProbDistObject(keel::StringRef className,
                                       keel::StringRef distName,
                                       keel::ArrayRef<keel::StringRef> paramNames,
                                       const Value &paramValues,
                                       keel::usize nObs,
                                       keel::Allocator *mr);

[[nodiscard]] Value buildPp1D(keel::ArrayRef<keel::f64> breaks,
                              keel::ArrayRef<keel::f64> coefsCM,
                              keel::usize L, keel::usize K, keel::usize d,
                              keel::Allocator *mr);

[[nodiscard]] Value buildPp2D(const Value &b1, const Value &b2,
                              keel::ArrayRef<keel::f64> coefs4D,
                              keel::usize L1, keel::usize k1,
                              keel::usize L2, keel::usize k2,
                              keel::Allocator *mr);

} // namespace numkit::stats::detail
