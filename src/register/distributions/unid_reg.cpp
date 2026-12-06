#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/unid.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void unidpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "unidpdf");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "unidpdf", stem::stats::unid_pdf);
}

void unidcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "unidcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 2)
        throw Error("unidcdf: requires (k, N[, 'upper'])", 0, 0, "unidcdf", "", "numkit:unidcdf:nargin");
    Value v = broadcast_dist2(a[0], a[1], ctx.engine->allocator(), "unidcdf", stem::stats::unid_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void unidinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "unidinv");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "unidinv", stem::stats::unid_inv);
}

void unidrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "unidrnd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "unidrnd",
                    [](ops::RngContext &rng, keel::f64 N, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return unidrnd(rng, N, r, c, mr);
                    });
}

void unidstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "unidstat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "unidstat",
                       [](keel::f64 N) { return unidstat(N); });
}

} // namespace numkit::stats::detail
