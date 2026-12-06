#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/gamma_dist.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void gampdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "gampdf");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "gampdf",
                              [](keel::f64 x, keel::f64 a, keel::f64 b) { return stem::stats::gam_pdf(x, a, b); });
}

void gamcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 5, "gamcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a0 = args.slice(0, stripUpperFlag(args, upper));
    if (a0.size() < 3)
        throw Error("gamcdf: requires (x, a, b[, 'upper'])", 0, 0, "gamcdf", "", "numkit:gamcdf:nargin");
    Value v = broadcast_dist3(a0[0], a0[1], a0[2], ctx.engine->allocator(), "gamcdf",
                              [](keel::f64 x, keel::f64 a, keel::f64 b) { return stem::stats::gam_cdf(x, a, b); });
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void gaminv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 5, "gaminv");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "gaminv",
                              [](keel::f64 p, keel::f64 a, keel::f64 b) { return stem::stats::gam_inv(p, a, b); });
}

void gamrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "gamrnd");
    emit_rng_2param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "gamrnd",
                    [](ops::RngContext &rng, keel::f64 a, keel::f64 b, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return gamrnd(rng, a, b, r, c, mr);
                    });
}

void gamstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "gamstat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "gamstat",
                       [](keel::f64 a, keel::f64 b) { return gamstat(a, b); });
}

void randg_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, "randg");
    auto *mr = ctx.engine->allocator();
    if (args.empty()) {
        outs[0] = randg(ctx.engine->rng(), 1.0, 1, 1, mr);
        return;
    }
    const Value &shape = args[0];
    if (!shape.isScalar() && args.size() == 1) {
        outs[0] = randg(ctx.engine->rng(), shape, mr);
        return;
    }
    keel::usize rows = 1, cols = 1;
    parse_rng_size(args, 1, rows, cols, "randg");
    outs[0] = reshape_rng_nd(randg(ctx.engine->rng(), shape.toScalar(), rows, cols, mr), args, 1, mr, "randg");
}

} // namespace numkit::stats::detail
