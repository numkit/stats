#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/beta.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void betapdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "betapdf");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "betapdf", stem::stats::beta_pdf);
}

void betacdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, "betacdf");
    bool upper = false;
    const keel::ArrayRef<Value> a0 = args.slice(0, stripUpperFlag(args, upper));
    if (a0.size() < 3)
        throw Error("betacdf: requires (x, a, b[, 'upper'])", 0, 0, "betacdf", "", "numkit:betacdf:nargin");
    Value v = broadcast_dist3(a0[0], a0[1], a0[2], ctx.engine->allocator(), "betacdf", stem::stats::beta_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void betainv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "betainv");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "betainv", stem::stats::beta_inv);
}

void betarnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "betarnd");
    emit_rng_2param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "betarnd",
                    [](ops::RngContext &rng, keel::f64 a, keel::f64 b, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return betarnd(rng, a, b, r, c, mr);
                    });
}

void betastat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "betastat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "betastat",
                       [](keel::f64 a, keel::f64 b) { return betastat(a, b); });
}

} // namespace numkit::stats::detail
