#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/negbin.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void nbinpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "nbinpdf");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "nbinpdf", stem::stats::nbin_pdf);
}

void nbincdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "nbincdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 3)
        throw Error("nbincdf: requires (k, r, p[, 'upper'])", 0, 0, "nbincdf", "", "numkit:nbincdf:nargin");
    Value v = broadcast_dist3(a[0], a[1], a[2], ctx.engine->allocator(), "nbincdf", stem::stats::nbin_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void nbininv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "nbininv");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "nbininv", stem::stats::nbin_inv);
}

void nbinrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "nbinrnd");
    emit_rng_2param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "nbinrnd",
                    [](ops::RngContext &rng, keel::f64 rParam, keel::f64 p, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return nbinrnd(rng, rParam, p, r, c, mr);
                    });
}

void nbinstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "nbinstat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "nbinstat",
                       [](keel::f64 r, keel::f64 p) { return nbinstat(r, p); });
}

} // namespace numkit::stats::detail
