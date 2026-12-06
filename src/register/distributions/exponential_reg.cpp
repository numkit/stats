#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/exponential.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void exppdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "exppdf");
    auto *mr = ctx.engine->allocator();
    Value hmu;
    const Value &mu = dist_param(args, 1, 1.0, mr, hmu);
    outs[0] = broadcast_dist2(args[0], mu, mr, "exppdf",
                              [](keel::f64 x, keel::f64 m) { return stem::stats::exp_pdf(x, m); });
}

void expcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "expcdf");
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    if (a.empty())
        throw Error("expcdf: requires (x[, mu][, 'upper'])", 0, 0, "expcdf", "", "numkit:expcdf:nargin");
    auto *mr = ctx.engine->allocator();
    Value hmu;
    const Value &mu = dist_param(a, 1, 1.0, mr, hmu);
    Value v = broadcast_dist2(a[0], mu, mr, "expcdf",
                              [](keel::f64 x, keel::f64 m) { return stem::stats::exp_cdf(x, m); });
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void expinv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "expinv");
    auto *mr = ctx.engine->allocator();
    Value hmu;
    const Value &mu = dist_param(args, 1, 1.0, mr, hmu);
    outs[0] = broadcast_dist2(args[0], mu, mr, "expinv",
                              [](keel::f64 p, keel::f64 m) { return stem::stats::exp_inv(p, m); });
}

void exprnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "exprnd");
    emit_rng_1param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "exprnd",
                    [](ops::RngContext &rng, keel::f64 mu, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return exprnd(rng, mu, r, c, mr);
                    });
}

void expstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "expstat");
    emit_vec_stat_1arg(args, nargout, outs, ctx.engine->allocator(), "expstat",
                       [](keel::f64 mu) { return expstat(mu); });
}

} // namespace numkit::stats::detail
