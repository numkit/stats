#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/students_t.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void tpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "tpdf");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "tpdf", stem::stats::t_pdf);
}

void tcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "tcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.size() < 2)
        throw Error("tcdf: requires (x, nu[, 'upper'])", 0, 0, "tcdf", "", "numkit:tcdf:nargin");
    Value v = broadcast_dist2(a[0], a[1], ctx.engine->allocator(), "tcdf", stem::stats::t_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void tinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "tinv");
    outs[0] = broadcast_dist2(args[0], args[1], ctx.engine->allocator(), "tinv", stem::stats::t_inv);
}

void trnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "trnd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "trnd",
                    [](ops::RngContext &rng, keel::f64 nu, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return trnd(rng, nu, r, c, mr);
                    });
}

void tstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "tstat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "tstat",
                       [](keel::f64 nu) { return tstat(nu); });
}

void nctpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "nctpdf");
    outs[0] = nctpdf(args[0], args[1].toScalar(), args[2].toScalar(),
                     ctx.engine->allocator());
}

void nctcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "nctcdf");
    bool upper = false;
    const keel::usize n = stripUpperFlag(args, upper);
    if (n < 3)
        throw Error("nctcdf: requires (x, nu, delta[, 'upper'])",
                    0, 0, "nctcdf", "", "numkit:nctcdf:nargin");
    outs[0] = nctcdf(args[0], args[1].toScalar(), args[2].toScalar(), upper,
                     ctx.engine->allocator());
}

void nctinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "nctinv");
    outs[0] = nctinv(args[0], args[1].toScalar(), args[2].toScalar(),
                     ctx.engine->allocator());
}

void nctstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "nctstat");
    auto [m, v] = nctstat(args[0].toScalar(), args[1].toScalar());
    outs[0] = Value::scalar(m, ctx.engine->allocator());
    if (nargout >= 2)
        outs[1] = Value::scalar(v, ctx.engine->allocator());
}

void nctrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "nctrnd");
    const keel::f64 nu = args[0].toScalar();
    const keel::f64 delta = args[1].toScalar();
    keel::usize rows, cols;
    parse_rng_size(args, 2, rows, cols, "nctrnd");
    outs[0] = reshape_rng_nd(nctrnd(ctx.engine->rng(), nu, delta, rows, cols, ctx.engine->allocator()), args, 2, ctx.engine->allocator(), "nctrnd");
}

} // namespace numkit::stats::detail
