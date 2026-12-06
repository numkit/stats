#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/hypergeom.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void hygepdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "hygepdf");
    outs[0] = broadcast_dist4(args[0], args[1], args[2], args[3], ctx.engine->allocator(), "hygepdf", stem::stats::hyge_pdf);
}

void hygecdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 5, "hygecdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 4)
        throw Error("hygecdf: requires (k, M, K, N[, 'upper'])", 0, 0, "hygecdf", "", "numkit:hygecdf:nargin");
    Value v = broadcast_dist4(a[0], a[1], a[2], a[3], ctx.engine->allocator(), "hygecdf", stem::stats::hyge_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void hygeinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "hygeinv");
    outs[0] = broadcast_dist4(args[0], args[1], args[2], args[3], ctx.engine->allocator(), "hygeinv", stem::stats::hyge_inv);
}

void hygernd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, "hygernd");
    const keel::f64 M = args[0].toScalar();
    const keel::f64 K = args[1].toScalar();
    const keel::f64 N = args[2].toScalar();
    keel::usize rows = 1, cols = 1;
    parse_rng_size(args, 3, rows, cols, "hygernd");
    outs[0] = reshape_rng_nd(hygernd(ctx.engine->rng(), M, K, N, rows, cols, ctx.engine->allocator()), args, 3, ctx.engine->allocator(), "hygernd");
}

void hygestat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "hygestat");
    emit_vec_stat_3arg(args, nargout, outs, ctx.engine->allocator(), "hygestat",
                       [](keel::f64 M, keel::f64 K, keel::f64 N) {
                           return hygestat(M, K, N);
                       });
}

} // namespace numkit::stats::detail
