// src/stats_internal.hpp
//
// Shared internal helpers for the flat `numkit::stats` library TUs.
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/function_ref.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/ops/rng_context.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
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

/// @brief Wire a stem::stats::RngStreams bridge onto an ops::RngContext (or local ephemeral stream).
struct LocalRngBridge {
    ops::RngContext localRng;
    ops::RngContext *active = nullptr;
    struct U32Op {
        ops::RngContext *r;
        keel::u32 operator()() const { return (*r)(); }
    } u32Op;
    struct UnifOp {
        ops::RngContext *r;
        keel::f64 operator()() const noexcept { return r->nextUniform(); }
    } unifOp;
    struct NormOp {
        ops::RngContext *r;
        keel::f64 operator()() const noexcept { return r->nextNormal(); }
    } normOp;

    explicit LocalRngBridge(ops::RngContext *rng) noexcept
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

} // namespace numkit::stats::detail
