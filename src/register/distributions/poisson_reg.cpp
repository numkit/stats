#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/poisson.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void poisspdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "poisspdf");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "poisspdf", stem::stats::poiss_pdf);
}

void poisscdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "poisscdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 2)
        throw Error("poisscdf: requires (k, lambda[, 'upper'])", 0, 0, "poisscdf", "", "numkit:poisscdf:nargin");
    Value v = broadcast_dist2(a[0], a[1], ctx.engine->allocator(), "poisscdf", stem::stats::poiss_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void poissinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "poissinv");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "poissinv", stem::stats::poiss_inv);
}

void poissrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "poissrnd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "poissrnd",
                    [](ops::RngContext &rng, keel::f64 lambda, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return poissrnd(rng, lambda, r, c, mr);
                    });
}

void poisstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "poisstat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "poisstat",
                       [](keel::f64 lambda) { return poisstat(lambda); });
}

} // namespace numkit::stats::detail
