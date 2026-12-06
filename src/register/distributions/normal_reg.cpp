#include <keel/arena.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/stats/distributions/normal.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include "distributions/dist_helpers.hpp"

namespace numkit::stats::detail {

void normpdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "normpdf");
    auto *mr = ctx.engine->allocator();
    Value hmu, hsig;
    const Value &mu  = dist_param(args, 1, 0.0, mr, hmu);
    const Value &sig = dist_param(args, 2, 1.0, mr, hsig);
    outs[0] = broadcast_dist3(args[0], mu, sig, mr, "normpdf",
                              [](keel::f64 x, keel::f64 m, keel::f64 s) { return stem::stats::norm_pdf(x, m, s); });
}

void normcdf_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "normcdf");
    auto *mr = ctx.engine->allocator();
    bool upper = false;
    const keel::ArrayRef<Value> a = args.slice(0, stripUpperFlag(args, upper));
    Value hmu, hsig;
    const Value &mu  = dist_param(a, 1, 0.0, mr, hmu);
    const Value &sig = dist_param(a, 2, 1.0, mr, hsig);
    Value v = broadcast_dist3(a[0], mu, sig, mr, "normcdf",
                              [](keel::f64 x, keel::f64 m, keel::f64 s) { return stem::stats::norm_cdf(x, m, s); });
    if (upper) applyUpperInPlace(v);
    outs[0] = keel::move(v);
}

void norminv_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "norminv");
    auto *mr = ctx.engine->allocator();
    Value hmu, hsig;
    const Value &mu  = dist_param(args, 1, 0.0, mr, hmu);
    const Value &sig = dist_param(args, 2, 1.0, mr, hsig);
    outs[0] = broadcast_dist3(args[0], mu, sig, mr, "norminv",
                              [](keel::f64 p, keel::f64 m, keel::f64 s) { return stem::stats::norm_inv(p, m, s); });
}

void normrnd_reg(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "normrnd");
    auto *mr = ctx.engine->allocator();
    const Value &muVal = args[0];
    const Value &sigVal = args[1];
    if (muVal.isScalar() && sigVal.isScalar()) {
        keel::usize rows, cols;
        parse_rng_size(args, 2, rows, cols, "normrnd");
        outs[0] = reshape_rng_nd(normrnd(ctx.engine->rng(), muVal.toScalar(), sigVal.toScalar(), rows, cols, mr), args, 2, mr, "normrnd");
        return;
    }
    const keel::usize nmu = muVal.numel();
    const keel::usize nsig = sigVal.numel();
    const Value &ref = (nmu >= nsig) ? muVal : sigVal;
    keel::usize rows = 0, cols = 0;
    if (args.size() > 2)
        parse_rng_size(args, 2, rows, cols, "normrnd");
    const keel::usize n = (args.size() > 2) ? (rows * cols) : ref.numel();
    if ((nmu != 1 && nmu != n) || (nsig != 1 && nsig != n))
        throw Error("normrnd: Non-scalar arguments must match in size.",
                    0, 0, "normrnd", "", "numkit:normrnd:size");
    Value out = (args.size() > 2) ? Value::matrix(rows, cols, ValueType::DOUBLE, mr)
                                  : Value::forDims(ref.dims(), ValueType::DOUBLE, mr);
    if (n > 0) {
        keel::f64 *od = out.doubleDataMut();
        auto &rng = ctx.engine->rng();
        auto scratch = keel::get_scratch();
        const auto mv = muVal.viewDouble(scratch);
        const auto sv = sigVal.viewDouble(scratch);
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 m = mv[nmu == 1 ? 0 : i];
            const keel::f64 s = sv[nsig == 1 ? 0 : i];
            od[i] = (s < 0.0) ? keel::Limits<keel::f64>::quiet_nan()
                              : (m + s * rng.nextNormal());
        }
    }
    outs[0] = (args.size() > 2) ? reshape_rng_nd(keel::move(out), args, 2, mr, "normrnd")
                                : keel::move(out);
}

void normstat_reg(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "normstat");
    emit_vec_stat_2arg(args, nargout, outs, ctx.engine->allocator(), "normstat",
                       [](keel::f64 mu, keel::f64 sigma) { return normstat(mu, sigma); });
}

} // namespace numkit::stats::detail
