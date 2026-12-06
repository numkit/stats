#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/geometric.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void geopdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "geopdf");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "geopdf", stem::stats::geo_pdf);
}

void geocdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "geocdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 2)
        throw Error("geocdf: requires (k, p[, 'upper'])", 0, 0, "geocdf", "", "numkit:geocdf:nargin");
    Value v = broadcast_dist2(a[0], a[1], ctx.engine->allocator(), "geocdf", stem::stats::geo_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void geoinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "geoinv");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "geoinv", stem::stats::geo_inv);
}

void geornd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "geornd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "geornd",
                    [](ops::RngContext &rng, keel::f64 p, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return geornd(rng, p, r, c, mr);
                    });
}

void geostat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "geostat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "geostat",
                       [](keel::f64 p) { return geostat(p); });
}

} // namespace numkit::stats::detail
