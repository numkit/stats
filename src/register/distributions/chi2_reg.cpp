#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/chi2.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void chi2pdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "chi2pdf");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "chi2pdf", stem::stats::chi2_pdf);
}

void chi2cdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "chi2cdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 2)
        throw Error("chi2cdf: requires (x, k[, 'upper'])", 0, 0, "chi2cdf", "", "numkit:chi2cdf:nargin");
    Value v = broadcast_dist2(a[0], a[1], ctx.engine->allocator(), "chi2cdf", stem::stats::chi2_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void chi2inv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "chi2inv");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "chi2inv", stem::stats::chi2_inv);
}

void chi2rnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "chi2rnd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "chi2rnd",
                    [](ops::RngContext &rng, keel::f64 k, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return chi2rnd(rng, k, r, c, mr);
                    });
}

void chi2stat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "chi2stat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "chi2stat",
                       [](keel::f64 k) { return chi2stat(k); });
}

} // namespace numkit::stats::detail
