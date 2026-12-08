// src/stats_internal.hpp
//
// Shared internal helpers for the flat `numkit::stats` library TUs.
#pragma once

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
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/interp.h>
#include <stem/stats.h>

namespace numkit::stats::detail {

/// @brief Register the embedded `.m` wrapper for `nlinfit` when running inside the engine.
void installNlinfitScript(PluginContext &ctx);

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
    keel::f64 *pm = outM.doubleDataMut();
    keel::f64 *pv = outV.doubleDataMut();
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
    const keel::f64 *ptrs[sizeof...(Args)] = {args.viewDouble(scratch).data()...};
    return detail_stat_tuple::evalStatSameNumelTuple<sizeof...(Args)>(
        ptrs, numels, nMax, ref->dims(), fn, mr, detail_stat_tuple::MakeIdxSeq<sizeof...(Args)>{});
}

/// Replace non-NaN elements of a DOUBLE Value with their upper-tail complement `1.0 - p`.
inline void applyUpperComplementInPlace(Value &y) noexcept
{
    if (y.type() != ValueType::DOUBLE) return;
    keel::f64 *d = y.doubleDataMut();
    keel::vmath::scalar_sub<keel::f64>(1.0, d, d, y.numel());
}

/// @brief Evaluate 1-D spline / pchip / makima interpolation for `fillmissing`.
inline void interp1ShapeFill(keel::i32 code,
                             keel::ArrayRef<keel::f64> xg,
                             keel::ArrayRef<keel::f64> yg,
                             keel::ArrayRef<keel::f64> xq,
                             keel::Array<keel::f64> &yq,
                             keel::Allocator *alloc)
{
    const char *fn = (code == 6) ? "spline" : (code == 7) ? "pchip" : "makima";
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
    (void)stem::interp::interp1(xg, yg, xq, opts, yq.as_mut_ref(), alloc);
}

} // namespace numkit::stats::detail
