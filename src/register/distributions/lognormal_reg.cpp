#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/lognormal.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

namespace {
inline keel::f64 argMu(keel::ArrayRef<Value> args, keel::usize i) {
    return (args.size() > i && !args[i].isEmpty()) ? args[i].toScalar() : 0.0;
}
inline keel::f64 argSigma(keel::ArrayRef<Value> args, keel::usize i) {
    return (args.size() > i && !args[i].isEmpty()) ? args[i].toScalar() : 1.0;
}
} // namespace

void lognpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "lognpdf");
    auto *mr = ctx.engine->allocator();
    Value hmu, hsig;
    const Value &mu  = dist_param(args, 1, 0.0, mr, hmu);
    const Value &sig = dist_param(args, 2, 1.0, mr, hsig);
    outs[0] = broadcast_dist3(args[0], mu, sig, mr, "lognpdf",
                              [](keel::f64 x, keel::f64 m, keel::f64 s) { return stem::stats::logn_pdf(x, m, s); });
}

void logncdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "logncdf");
    bool upper = false;
    const keel::ArrayRef<Value> s = args.slice(0, stripUpperFlag(args, upper));
    if (s.empty())
        throw Error("logncdf: requires (x[, mu, sigma][, 'upper'])", 0, 0, "logncdf", "", "numkit:logncdf:nargin");
    auto *mr = ctx.engine->allocator();
    Value hmu, hsig;
    const Value &mu  = dist_param(s, 1, 0.0, mr, hmu);
    const Value &sig = dist_param(s, 2, 1.0, mr, hsig);
    Value v = broadcast_dist3(s[0], mu, sig, mr, "logncdf",
                              [](keel::f64 x, keel::f64 m, keel::f64 sg) { return stem::stats::logn_cdf(x, m, sg); });
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void logninv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "logninv");
    auto *mr = ctx.engine->allocator();
    Value hmu, hsig;
    const Value &mu  = dist_param(args, 1, 0.0, mr, hmu);
    const Value &sig = dist_param(args, 2, 1.0, mr, hsig);
    outs[0] = broadcast_dist3(args[0], mu, sig, mr, "logninv",
                              [](keel::f64 p, keel::f64 m, keel::f64 s) { return stem::stats::logn_inv(p, m, s); });
}

void lognrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "lognrnd");
    if (args[0].numel() <= 1u && args[1].numel() <= 1u && (args[0].isEmpty() || args[1].isEmpty())) {
        const keel::f64 mu    = argMu(args, 0);
        const keel::f64 sigma = argSigma(args, 1);
        keel::usize rows = 1u, cols = 1u;
        parse_rng_size(args, 2, rows, cols, "lognrnd");
        outs[0] = reshape_rng_nd(lognrnd(ctx.engine->rng(), mu, sigma, rows, cols, ctx.engine->allocator()), args, 2, ctx.engine->allocator(), "lognrnd");
        return;
    }
    emit_rng_2param(args, outs, ctx.engine->rng(), ctx.engine->allocator(), "lognrnd",
                    [](ops::RngContext &rng, keel::f64 mu, keel::f64 sigma, keel::usize r, keel::usize c, keel::Allocator *mr) {
                        return lognrnd(rng, mu, sigma, r, c, mr);
                    });
}

void lognstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "lognstat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "lognstat",
                       [](keel::f64 mu, keel::f64 sigma) { return lognstat(mu, sigma); });
}

} // namespace numkit::stats::detail
