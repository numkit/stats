// src/regress_nl_lm.cpp — Nonlinear regression (Levenberg-Marquardt) & inference.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/stats.h>

namespace numkit::stats {

namespace {

[[nodiscard]] keel::String lowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

void requireRealData(const Value &v, const char *fnName, const char *argName, keel::usize pos)
{
    if (v.isComplex() || v.isText() || (!v.isNumeric() && !v.isLogical()))
        argcheck::requireRealFloat(v, fnName, argName, keel::as<keel::i32>(pos));
}

void evalNonlinearModel(PluginContext *ctx, const Value &modelfun, const Value &x,
                        keel::ArrayRef<keel::f64> beta, keel::usize expectedN,
                        const char *caller, keel::MutArrayRef<keel::f64> outY,
                        keel::Allocator *mr)
{
    Value bVal = Value::matrix(beta.size(), 1u, ValueType::DOUBLE, mr);
    if (!beta.empty()) keel::copy_n(beta.data(), beta.size(), bVal.doubleDataMut());
    const Value callArgs[2] = {bVal, x};
    const Value res = detail::invokeCallbackScalar(
        ctx, modelfun, keel::ArrayRef<Value>(callArgs, 2u), caller, mr);
    keel::ArenaTemp cbScratch = keel::get_scratch(mr);
    const auto rv = res.viewDouble(cbScratch);
    if (rv.size() != expectedN)
        throw Error(keel::format("{}: model returned {} values, expected {}", caller, rv.size(), expectedN),
                    0, 0, caller, "", keel::format("numkit:{}:modelSizeMismatch", caller));
    if (expectedN > 0u) keel::copy_n(rv.data(), expectedN, outY.data());
}

void parseNlparciNvRec(keel::ArrayRef<Value> opts, keel::usize idx,
                       Value &jVal, Value &sigmaVal, keel::f64 &alpha)
{
    if (idx >= opts.size()) return;
    if (idx + 1u >= opts.size())
        throw Error("nlparci: missing parameter value.", 0, 0, "nlparci", "", "numkit:nlparci:badParamName");
    if (!opts[idx].isText())
        throw Error("nlparci: expected parameter name.", 0, 0, "nlparci", "", "numkit:nlparci:badParamName");
    const keel::String raw = opts[idx].toString();
    const keel::String name = lowerAscii(raw.as_ref());
    const Value &v = opts[idx + 1u];
    if (name == "covar" || name == "covariance") {
        sigmaVal = v;
    } else if (name == "jacobian") {
        jVal = v;
    } else if (name == "alpha") {
        if (!v.isEmpty()) alpha = v.toScalar();
    } else {
        throw Error(keel::format("nlparci: unrecognized parameter name '{}'.", raw),
                    0, 0, "nlparci", "", "numkit:nlparci:badParamName");
    }
    parseNlparciNvRec(opts, idx + 2u, jVal, sigmaVal, alpha);
}

const char *kNlinfitMSource = R"NKM(
function [beta, R, J, CovB, MSE] = nlinfit(X, y, fun, beta0)
  if ~(strcmp(class(fun), 'function_handle') || iscell(fun))
    error('numkit:nlinfit:notFuncHandle', 'nlinfit: `fun` must be a function handle');
  end
  n = numel(y);
  p = numel(beta0);
  if p == 0
    error('numkit:nlinfit:emptyBeta0', 'nlinfit: beta0 cannot be empty');
  end
  beta = beta0(:);
  yv = y(:);
  r = yv - NUMKIT_nlinfit_model(fun, beta, X);
  sse = sum(r.^2);
  lambda = 1e-3; max_iter = 200; tol_fun = 1e-10; tol_x = 1e-10;
  for iter = 1:max_iter
    J = NUMKIT_nlinfit_jac(fun, beta, n, p, X);
    M = J' * J;
    for i = 1:p
      M(i,i) = M(i,i) * (1 + lambda);
    end
    g = J' * r;
    dbeta = M \ g;
    beta_new = beta + dbeta;
    step_norm = sqrt(sum(dbeta.^2));
    beta_norm = sqrt(sum(beta_new.^2));
    r_new = yv - NUMKIT_nlinfit_model(fun, beta_new, X);
    sse_new = sum(r_new.^2);
    if sse_new < sse
      rel = step_norm / (beta_norm + 1e-12);
      relf = (sse - sse_new) / (sse + 1e-12);
      beta = beta_new;
      r = r_new;
      sse = sse_new;
      lambda = lambda * 0.1;
      if rel < tol_x || relf < tol_fun, break; end
    else
      lambda = lambda * 10;
      if lambda > 1e16, break; end
    end
  end
  J = NUMKIT_nlinfit_jac(fun, beta, n, p, X);
  if n > p, mse = sse / (n - p); else, mse = sse; end
  CovB = mse * inv(J' * J);
  R = r;
  MSE = mse;
end

function yhat = NUMKIT_nlinfit_model(fun, beta, X)
  yhat = fun(beta, X);
  yhat = yhat(:);
end

function J = NUMKIT_nlinfit_jac(fun, beta, n, p, X)
  J = zeros(n, p);
  for j = 1:p
    scale = max(abs(beta(j)), 1);
    h = 1e-7 * scale;
    bp = beta; bp(j) = beta(j) + h;
    bm = beta; bm(j) = beta(j) - h;
    fp = NUMKIT_nlinfit_model(fun, bp, X);
    fm = NUMKIT_nlinfit_model(fun, bm, X);
    inv2h = 1 / (2 * h);
    J(:, j) = (fp - fm) * inv2h;
  end
end
)NKM";

} // namespace

namespace detail {

void installNlinfitScript(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(kNlinfitMSource);
}

} // namespace detail

// --- 1. nlinfit ---

void nlinfit(const Value &x, const Value &y, const Value &modelfun, const Value &beta0,
             keel::ArrayRef<Value> /*opts*/, PluginContext *ctx,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5, "nlinfit");
    requireRealData(x, "nlinfit", "X", 1);
    requireRealData(y, "nlinfit", "y", 2);
    if (!modelfun.isFuncHandle())
        throw Error("nlinfit: `fun` must be a function handle", 0, 0, "nlinfit", "", "numkit:nlinfit:notFuncHandle");
    requireRealData(beta0, "nlinfit", "beta0", 4);

    const keel::usize n = y.numel();
    const keel::usize p = beta0.numel();
    if (p == 0u)
        throw Error("nlinfit: beta0 cannot be empty", 0, 0, "nlinfit", "", "numkit:nlinfit:emptyBeta0");

    Value betaOut = Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    Value rOut = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value jOut = Value::matrix(n, p, ValueType::DOUBLE, mr);
    Value covOut = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::f64 mse = 0.0;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = y.viewDouble(scratch);
    const auto b0v = beta0.viewDouble(scratch);
    const auto evalFn = [&](keel::ArrayRef<keel::f64> bCur, keel::MutArrayRef<keel::f64> yCur) {
        evalNonlinearModel(ctx, modelfun, x, bCur, n, "nlinfit", yCur, mr);
    };

    const keel::Error err = stem::stats::nlinfit_lm(
        yv, b0v, evalFn,
        keel::MutArrayRef<keel::f64>(betaOut.doubleDataMut(), p),
        keel::MutArrayRef<keel::f64>(rOut.doubleDataMut(), n),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(jOut.doubleDataMut(), n * p), n, p),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(covOut.doubleDataMut(), p * p), p, p),
        mse, scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("nlinfit: {}", keel::error_message(err)), 0, 0, "nlinfit", "", "numkit:nlinfit:failed");

    outs[0] = keel::move(betaOut);
    if (outs.size() > 1u) outs[1] = keel::move(rOut);
    if (outs.size() > 2u) outs[2] = keel::move(jOut);
    if (outs.size() > 3u) outs[3] = keel::move(covOut);
    if (outs.size() > 4u) outs[4] = Value::scalar(mse, mr);
}

Value nlinfit(const Value &x, const Value &y, const Value &modelfun, const Value &beta0,
              keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    nlinfit(x, y, modelfun, beta0, opts, ctx, {&out, 1}, mr);
    return out;
}

// --- 2. nlparci ---

Value nlparci(const Value &beta, const Value &resid, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.empty())
        throw Error("nlparci: requires (BETA, RESID, J) or the 'covar' form.",
                    0, 0, "nlparci", "", "numkit:nlparci:tooFewInputs");

    Value jVal;
    Value sigmaVal;
    keel::f64 alpha = 0.05;
    if (opts[0].isText()) {
        parseNlparciNvRec(opts, 0u, jVal, sigmaVal, alpha);
    } else {
        jVal = opts[0];
        if (opts.size() >= 2u && !opts[1].isEmpty()) {
            if (opts[1].isText()) parseNlparciNvRec(opts, 1u, jVal, sigmaVal, alpha);
            else alpha = opts[1].toScalar();
        }
    }

    if (resid.isEmpty() || (jVal.isEmpty() && sigmaVal.isEmpty()))
        throw Error("nlparci: requires (BETA, RESID, J) or the 'covar' form.",
                    0, 0, "nlparci", "", "numkit:nlparci:tooFewInputs");
    if (beta.isComplex() || jVal.isComplex() || sigmaVal.isComplex())
        throw Error("nlparci: cannot compute confidence intervals for complex parameters.",
                    0, 0, "nlparci", "", "numkit:nlparci:complexParams");
    if (keel::is_nan(alpha) || alpha <= 0.0 || alpha >= 1.0)
        throw Error(keel::format("nlparci: ALPHA must be a scalar between 0 and 1 (got {}).", alpha),
                    0, 0, "nlparci", "", "numkit:nlparci:badAlpha");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = beta.viewDouble(scratch);
    const auto rv = resid.viewDouble(scratch);
    const keel::usize p = bv.size();
    const keel::usize nAll = rv.size();
    const keel::usize nValid = keel::count_if(rv.begin(), rv.end(),
                                              [](keel::f64 v) { return !keel::is_nan(v); });
    if (nValid <= p)
        throw Error(keel::format("nlparci: degrees of freedom n - p must be positive (n={}, p={}).", nValid, p),
                    0, 0, "nlparci", "", "numkit:nlparci:noDOF");

    const bool isCov = !sigmaVal.isEmpty();
    if (isCov) {
        if (sigmaVal.dims().rows() != p || sigmaVal.dims().cols() != p)
            throw Error("nlparci: Covar matrix dimensions must match length(BETA).",
                        0, 0, "nlparci", "", "numkit:nlparci:inputSizeMismatch");
    } else if (jVal.dims().rows() != nAll || jVal.dims().cols() != p) {
        throw Error(keel::format("nlparci: size of J ({}x{}) does not match RESID ({}) and BETA ({}).",
                                 jVal.dims().rows(), jVal.dims().cols(), nAll, p),
                    0, 0, "nlparci", "", "numkit:nlparci:inputSizeMismatch");
    }

    Value out = Value::matrix(p, 2u, ValueType::DOUBLE, mr);
    const keel::MatRef<keel::f64> jOrCov = isCov ? sigmaVal.viewMatDouble(scratch) : jVal.viewMatDouble(scratch);
    const keel::Error err = stem::stats::nlparci_compute(
        bv, rv, jOrCov, isCov, alpha,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), p * 2u), p, 2u),
        scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("nlparci: {}", keel::error_message(err)), 0, 0, "nlparci", "", "numkit:nlparci:failed");
    return out;
}

// --- 3. nlpredci ---

void nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid,
              const Value &j, keel::ArrayRef<Value> opts, PluginContext *ctx,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2, "nlpredci");
    if (!modelfun.isFuncHandle())
        throw Error("nlpredci: first argument must be a function handle",
                    0, 0, "nlpredci", "", "numkit:nlpredci:notFuncHandle");
    requireRealData(x, "nlpredci", "X", 2);
    requireRealData(beta, "nlpredci", "beta", 3);
    requireRealData(resid, "nlpredci", "resid", 4);
    requireRealData(j, "nlpredci", "J", 5);

    keel::f64 alpha = 0.05;
    const keel::usize nvStart = (!opts.empty() && !opts[0].isText()) ? 1u : 0u;
    if (nvStart > 0u && !opts[0].isEmpty())
        alpha = opts[0].toScalar();
    argcheck::ArgParser(opts.slice(nvStart), "nlpredci", 6u + nvStart).forEachRawNvPair(
        [&](keel::StringRef key, const Value &val) {
            if (lowerAscii(key) == "alpha" && !val.isEmpty()) alpha = val.toScalar();
        });
    if (!keel::is_finite(alpha) || alpha <= 0.0 || alpha >= 1.0)
        throw Error("nlpredci: alpha must be in (0, 1)", 0, 0, "nlpredci", "", "numkit:nlpredci:badAlpha");

    const keel::usize p = beta.numel();
    const keel::usize n = resid.numel();
    const keel::usize m = x.dims().rows();
    if (j.dims().rows() != n || j.dims().cols() != p)
        throw Error("nlpredci: J must be n-by-p consistent with resid and beta",
                    0, 0, "nlpredci", "", "numkit:nlpredci:shapeMismatch");
    if (n <= p)
        throw Error("nlpredci: need n > p degrees of freedom", 0, 0, "nlpredci", "", "numkit:nlpredci:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = beta.viewDouble(scratch);
    const auto rv = resid.viewDouble(scratch);
    const auto jm = j.viewMatDouble(scratch);

    Value ypred = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
    evalNonlinearModel(ctx, modelfun, x, bv, m, "nlpredci",
                       keel::MutArrayRef<keel::f64>(ypred.doubleDataMut(), m), mr);
    outs[0] = keel::move(ypred);
    if (outs.size() <= 1u) return;

    keel::Array<keel::f64> jqBuf(m * p, 0.0, scratch.allocator());
    keel::Array<keel::f64> bp(p, 0.0, scratch.allocator());
    keel::Array<keel::f64> bm(p, 0.0, scratch.allocator());
    keel::Array<keel::f64> fp(m, 0.0, scratch.allocator());
    keel::Array<keel::f64> fm(m, 0.0, scratch.allocator());
    keel::Array<keel::usize> pIdx(p, scratch.allocator());
    keel::iota(pIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> mIdx(m, scratch.allocator());
    keel::iota(mIdx.as_mut_ref(), keel::usize{0});
    keel::copy_n(bv.data(), p, bp.data());
    keel::copy_n(bv.data(), p, bm.data());
    keel::for_each(pIdx.as_ref(), [&](keel::usize col) {
        const keel::f64 bOrig = bv[col];
        const keel::f64 h = 1e-7 * keel::max(keel::abs(bOrig), 1.0);
        bp[col] = bOrig + h;
        bm[col] = bOrig - h;
        evalNonlinearModel(ctx, modelfun, x, bp.as_ref(), m, "nlpredci", fp.as_mut_ref(), mr);
        evalNonlinearModel(ctx, modelfun, x, bm.as_ref(), m, "nlpredci", fm.as_mut_ref(), mr);
        bp[col] = bOrig;
        bm[col] = bOrig;
        const keel::f64 inv2h = 0.5 / h;
        keel::for_each(mIdx.as_ref(), [&](keel::usize row) {
            jqBuf[row + col * m] = (fp[row] - fm[row]) * inv2h;
        });
    });

    Value delta = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::stats::nlpredci_delta(
        jm, keel::MatRef<keel::f64>(jqBuf.as_ref(), m, p), rv, alpha,
        keel::MutArrayRef<keel::f64>(delta.doubleDataMut(), m), scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("nlpredci: {}", keel::error_message(err)), 0, 0, "nlpredci", "", "numkit:nlpredci:failed");
    outs[1] = keel::move(delta);
}

Value nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid,
               const Value &j, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    nlpredci(modelfun, x, beta, resid, j, opts, ctx, {&out, 1}, mr);
    return out;
}

} // namespace numkit::stats
