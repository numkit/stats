#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/fisher_f.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void fpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "fpdf");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "fpdf", stem::stats::f_pdf);
}

void fcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "fcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a0 = args.slice(0, stripUpperFlag(args, upper));
    if (a0.size() < 3)
        throw Error("fcdf: requires (x, v1, v2[, 'upper'])", 0, 0, "fcdf", "", "numkit:fcdf:nargin");
    Value v = broadcast_dist3(a0[0], a0[1], a0[2], ctx.engine->allocator(), "fcdf", stem::stats::f_cdf);
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void finv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "finv");
    outs[0] = broadcast_dist3(args[0], args[1], args[2], ctx.engine->allocator(), "finv", stem::stats::f_inv);
}

void frnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "frnd");
    emit_rng_2param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "frnd",
                    [](ops::RngContext &rng, keel::f64 v1, keel::f64 v2, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return frnd(rng, v1, v2, r, c, mr);
                    });
}

void fstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "fstat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "fstat",
                       [](keel::f64 v1, keel::f64 v2) { return fstat(v1, v2); });
}

void ncfpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "ncfpdf");
    outs[0] = ncfpdf(args[0], args[1].toScalar(), args[2].toScalar(),
                     args[3].toScalar(), ctx.engine->allocator());
}

void ncfcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 5, "ncfcdf");
    bool upper = false;
    const keel::usize n = stripUpperFlag(args, upper);
    if (n < 4)
        throw Error("ncfcdf: requires (x, nu1, nu2, delta[, 'upper'])",
                    0, 0, "ncfcdf", "", "numkit:ncfcdf:nargin");
    outs[0] = ncfcdf(args[0], args[1].toScalar(), args[2].toScalar(),
                     args[3].toScalar(), upper, ctx.engine->allocator());
}

void ncfinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "ncfinv");
    outs[0] = ncfinv(args[0], args[1].toScalar(), args[2].toScalar(),
                     args[3].toScalar(), ctx.engine->allocator());
}

void ncfstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "ncfstat");
    auto [m, v] = ncfstat(args[0].toScalar(), args[1].toScalar(), args[2].toScalar());
    outs[0] = Value::scalar(m, ctx.engine->allocator());
    if (nargout >= 2)
        outs[1] = Value::scalar(v, ctx.engine->allocator());
}

void ncfrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, "ncfrnd");
    const keel::f64 nu1 = args[0].toScalar();
    const keel::f64 nu2 = args[1].toScalar();
    const keel::f64 delta = args[2].toScalar();
    keel::usize rows, cols;
    parse_rng_size(args, 3, rows, cols, "ncfrnd");
    outs[0] = reshape_rng_nd(ncfrnd(ctx.engine->rng(), nu1, nu2, delta, rows, cols, ctx.engine->allocator()), args, 3, ctx.engine->allocator(), "ncfrnd");
}

} // namespace numkit::stats::detail
