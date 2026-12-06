#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/rayleigh.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void raylpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "raylpdf");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "raylpdf",
                              [](keel::f64 x, keel::f64 b) { return stem::stats::rayl_pdf(x, b); });
}

void raylcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "raylcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() != 2)
        throw Error("raylcdf: requires (x, b[, 'upper'])", 0, 0, "raylcdf", "", "numkit:raylcdf:nargin");
    Value v = broadcast_dist2(a[0], a[1], ctx.engine->allocator(), "raylcdf",
                              [](keel::f64 x, keel::f64 b) { return stem::stats::rayl_cdf(x, b); });
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void raylinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "raylinv");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "raylinv",
                              [](keel::f64 p, keel::f64 b) { return stem::stats::rayl_inv(p, b); });
}

void raylrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "raylrnd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "raylrnd",
                    [](ops::RngContext &rng, keel::f64 b, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return raylrnd(rng, b, r, c, mr);
                    });
}

void raylstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "raylstat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "raylstat",
                       [](keel::f64 b) { return raylstat(b); });
}

} // namespace numkit::stats::detail
