#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/binomial.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void binopdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "binopdf");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "binopdf", stem::stats::bino_pdf);
}

void binocdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "binocdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 3)
        throw Error("binocdf: requires (k, n, p[, 'upper'])", 0, 0, "binocdf", "", "numkit:binocdf:nargin");
    Value v = broadcast_dist3(a[0], a[1], a[2], ctx.engine->allocator(), "binocdf", stem::stats::bino_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void binoinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "binoinv");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "binoinv", stem::stats::bino_inv);
}

void binornd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "binornd");
    emit_rng_2param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "binornd",
                    [](ops::RngContext &rng, keel::f64 n, keel::f64 p, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return binornd(rng, n, p, r, c, mr);
                    });
}

void binostat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "binostat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "binostat",
                       [](keel::f64 n, keel::f64 p) { return binostat(n, p); });
}

} // namespace numkit::stats::detail
