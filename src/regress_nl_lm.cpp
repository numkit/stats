// src/regress_nl_lm.cpp — Nonlinear regression (Levenberg-Marquardt) & inference.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/struct_ops.hpp>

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
#include <keel/vmath.h>
#include <stem/stats.h>

namespace numkit::stats {

namespace {

[[nodiscard]] keel::String lowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

void requireRealData(const Value &v, keel::StringRef fnName, keel::StringRef argName, keel::usize pos)
{
    if (v.isComplex() || v.isText() || (!v.isNumeric() && !v.isLogical()))
        argcheck::requireRealFloat(v, fnName, argName, keel::as<keel::i32>(pos));
}

void evalNonlinearModel(PluginContext *ctx, const Value &modelfun, const Value &x,
                        keel::ArrayRef<keel::f64> beta, const Dims &betaDims,
                        keel::usize expectedN, keel::StringRef caller,
                        keel::MutArrayRef<keel::f64> outY, keel::Allocator *mr)
{
    Value bVal = Value::forDimsUninit(betaDims, ValueType::DOUBLE, mr);
    if (!beta.empty()) keel::copy_n(beta.data(), beta.size(), bVal.dataMut<keel::f64>());
    const Value callArgs[2] = {bVal, x};
    const Value res = detail::invokeCallbackScalar(
        ctx, modelfun, keel::ArrayRef<Value>(callArgs, 2u), caller, mr);
    keel::ArenaTemp cbScratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(res, cbScratch);
    if (rv.size() != expectedN)
        throw Error(keel::format("{}: model returned {} values, expected {}", caller, rv.size(), expectedN),
                    0, 0, caller, "", keel::format("numkit:{}:modelSizeMismatch", caller));
    if (expectedN > 0u) keel::copy_n(rv.data(), expectedN, outY.data());
}

void evalNonlinearModel(PluginContext *ctx, const Value &modelfun, const Value &x,
                        keel::ArrayRef<keel::f64> beta, keel::usize expectedN,
                        keel::StringRef caller, keel::MutArrayRef<keel::f64> outY,
                        keel::Allocator *mr)
{
    evalNonlinearModel(ctx, modelfun, x, beta, Dims(beta.size(), 1u), expectedN, caller, outY, mr);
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

} // namespace

// --- 1. nlinfit ---

void nlinfit(const Value &x, const Value &y, const Value &modelfun, const Value &beta0,
             keel::ArrayRef<Value> opts, PluginContext *ctx,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5, "nlinfit");
    requireRealData(x, "nlinfit", "X", 1);
    requireRealData(y, "nlinfit", "y", 2);
    Value fnVal = modelfun;
    if (argcheck::isTextScalar(modelfun) && !modelfun.asStringRef().empty())
        fnVal = fn_handle::create(modelfun.asStringRef(), mr);
    if (!fnVal.isFuncHandle())
        throw Error("nlinfit: `fun` must be a function handle", 0, 0, "nlinfit", "", "numkit:nlinfit:notFuncHandle");
    requireRealData(beta0, "nlinfit", "beta0", 4);

    const keel::usize n = y.numel();
    const keel::usize p = beta0.numel();
    if (p == 0u)
        throw Error("nlinfit: beta0 cannot be empty", 0, 0, "nlinfit", "", "numkit:nlinfit:emptyBeta0");
    if (n == 0u)
        throw Error("nlinfit: y cannot be empty", 0, 0, "nlinfit", "", "numkit:nlinfit:emptyY");

    keel::usize nvStart = 0u;
    keel::i32 maxIter = 200;
    keel::f64 tolFun = 1e-10;
    keel::f64 tolX = 1e-10;
    Value weightsVal;
    Value optsStruct;
    auto readStatset = [&](const Value &st) {
        if (!st.isStruct()) return;
        if (const Value *v = structs::tryFieldIgnoreCase(st, "MaxIter"); v && !v->isEmpty())
            maxIter = argcheck::expectedInteger(argcheck::expectedReal(*v, 5, "MaxIter", "nlinfit"), 5, "MaxIter", "nlinfit");
        if (const Value *v = structs::tryFieldIgnoreCase(st, "TolFun"); v && !v->isEmpty())
            tolFun = argcheck::expectedReal(*v, 5, "TolFun", "nlinfit");
        if (const Value *v = structs::tryFieldIgnoreCase(st, "TolX"); v && !v->isEmpty())
            tolX = argcheck::expectedReal(*v, 5, "TolX", "nlinfit");
    };
    if (!opts.empty() && (opts[0].isEmpty() || opts[0].isStruct())) {
        readStatset(opts[0]);
        nvStart = 1u;
    }
    if (nvStart < opts.size()) {
        Value ignoredOpt;
        argcheck::ArgParser ap(opts.slice(nvStart), "nlinfit", keel::as<keel::i32>(5u + nvStart));
        ap.parse(
            argcheck::optValue(weightsVal, "Weights"),
            argcheck::optInt(maxIter, "MaxIter"),
            argcheck::optReal(tolFun, "TolFun"),
            argcheck::optReal(tolX, "TolX"),
            argcheck::optValue(optsStruct, "Options"),
            argcheck::optValue(ignoredOpt, "ErrorModel")
        );
        if (!optsStruct.isUnset() && !optsStruct.isEmpty()) readStatset(optsStruct);
    }
    if (maxIter <= 0 || !(tolFun > 0.0) || !(tolX > 0.0))
        throw Error("nlinfit: MaxIter, TolFun, and TolX must be positive", 0, 0, "nlinfit", "", "numkit:nlinfit:badOptions");

    const Dims betaDims = beta0.dims();
    Value betaOut = Value::forDimsUninit(betaDims, ValueType::DOUBLE, mr);
    Value rOut = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value jOut = Value::matrix(n, p, ValueType::DOUBLE, mr);
    Value covOut = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::f64 mse = 0.0;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = coerce::viewDouble(y, scratch);
    const auto b0v = coerce::viewDouble(beta0, scratch);

    bool hasWeights = false;
    keel::Array<keel::f64> sqrtW(scratch.allocator());
    keel::Array<keel::f64> yWeighted(scratch.allocator());
    if (!weightsVal.isUnset() && !weightsVal.isEmpty()) {
        requireRealData(weightsVal, "nlinfit", "Weights", 5);
        if (weightsVal.numel() != n)
            throw Error("nlinfit: Weights length must match y", 0, 0, "nlinfit", "", "numkit:nlinfit:badWeights");
        const auto wv = coerce::viewDouble(weightsVal, scratch);
        if (!keel::all_of(wv, [](keel::f64 w) noexcept { return keel::is_finite(w) && w >= 0.0; }))
            throw Error("nlinfit: Weights must be finite and non-negative", 0, 0, "nlinfit", "", "numkit:nlinfit:badWeights");
        hasWeights = true;
        sqrtW.resize(n);
        keel::transform(wv, [](keel::f64 w) noexcept { return keel::sqrt(w); }, sqrtW.as_mut_ref());
        yWeighted.resize(n);
        keel::vmath::mul<keel::f64>(yv.data(), sqrtW.data(), yWeighted.data(), n);
    }

    const auto evalFn = [&](keel::ArrayRef<keel::f64> bCur, keel::MutArrayRef<keel::f64> yCur) {
        evalNonlinearModel(ctx, fnVal, x, bCur, betaDims, n, "nlinfit", yCur, mr);
        if (hasWeights) keel::vmath::mul<keel::f64>(yCur.data(), sqrtW.data(), yCur.data(), n);
    };

    const keel::Error err = stem::stats::nlinfit_lm(
        hasWeights ? yWeighted.as_ref() : yv, b0v, evalFn,
        keel::MutArrayRef<keel::f64>(betaOut.dataMut<keel::f64>(), p),
        keel::MutArrayRef<keel::f64>(rOut.dataMut<keel::f64>(), n),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(jOut.dataMut<keel::f64>(), n * p), n, p),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(covOut.dataMut<keel::f64>(), p * p), p, p),
        mse, scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("nlinfit: {}", keel::error_message(err)), 0, 0, "nlinfit", "", "numkit:nlinfit:failed");

    if (hasWeights && outs.size() > 1u) {
        keel::Array<keel::f64> yhatUnw(n, 0.0, scratch.allocator());
        evalNonlinearModel(ctx, fnVal, x, keel::ArrayRef<keel::f64>(betaOut.data<keel::f64>(), p),
                           betaDims, n, "nlinfit", yhatUnw.as_mut_ref(), mr);
        keel::vmath::sub<keel::f64>(yv.data(), yhatUnw.data(), rOut.dataMut<keel::f64>(), n);
        if (outs.size() > 2u) {
            keel::Array<keel::f64> bp(p, 0.0, scratch.allocator());
            keel::Array<keel::f64> bm(p, 0.0, scratch.allocator());
            keel::Array<keel::f64> fp(n, 0.0, scratch.allocator());
            keel::Array<keel::f64> fm(n, 0.0, scratch.allocator());
            keel::Array<keel::usize> pIdx(p, scratch.allocator());
            keel::Array<keel::usize> nIdx(n, scratch.allocator());
            keel::iota(pIdx.as_mut_ref(), keel::usize{0});
            keel::iota(nIdx.as_mut_ref(), keel::usize{0});
            keel::copy_n(betaOut.data<keel::f64>(), p, bp.data());
            keel::copy_n(betaOut.data<keel::f64>(), p, bm.data());
            keel::f64 *jd = jOut.dataMut<keel::f64>();
            keel::for_each(pIdx.as_ref(), [&](keel::usize col) {
                const keel::f64 bOrig = betaOut.data<keel::f64>()[col];
                const keel::f64 h = 1e-7 * keel::max(keel::abs(bOrig), 1.0);
                bp[col] = bOrig + h;
                bm[col] = bOrig - h;
                evalNonlinearModel(ctx, fnVal, x, bp.as_ref(), betaDims, n, "nlinfit", fp.as_mut_ref(), mr);
                evalNonlinearModel(ctx, fnVal, x, bm.as_ref(), betaDims, n, "nlinfit", fm.as_mut_ref(), mr);
                bp[col] = bOrig;
                bm[col] = bOrig;
                const keel::f64 inv2h = 0.5 / h;
                keel::for_each(nIdx.as_ref(), [&](keel::usize row) {
                    jd[row + col * n] = (fp[row] - fm[row]) * inv2h;
                });
            });
        }
    }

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
    const auto bv = coerce::viewDouble(beta, scratch);
    const auto rv = coerce::viewDouble(resid, scratch);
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
    const keel::MatRef<keel::f64> jOrCov = isCov ? coerce::viewMatDouble(sigmaVal, scratch) : coerce::viewMatDouble(jVal, scratch);
    const keel::Error err = stem::stats::nlparci_compute(
        bv, rv, jOrCov, isCov, alpha,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), p * 2u), p, 2u),
        scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("nlparci: {}", keel::error_message(err)), 0, 0, "nlparci", "", "numkit:nlparci:failed");
    return out;
}

// --- 3. nlpredci ---

void nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid,
              keel::ArrayRef<Value> opts, PluginContext *ctx,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2, "nlpredci");
    if (!modelfun.isFuncHandle())
        throw Error("nlpredci: first argument must be a function handle",
                    0, 0, "nlpredci", "", "numkit:nlpredci:notFuncHandle");
    requireRealData(x, "nlpredci", "X", 2);
    requireRealData(beta, "nlpredci", "beta", 3);
    requireRealData(resid, "nlpredci", "resid", 4);
    if (opts.empty())
        throw Error("nlpredci: requires Jacobian or Covariance input",
                    0, 0, "nlpredci", "", "numkit:nlpredci:tooFewInputs");

    Value jVal, covVal;
    keel::f64 alpha = 0.05;
    bool obsPred = false;
    bool simultaneous = false;

    static constexpr argcheck::EnumChoice<bool> kPredOpts[] = {
        {"curve", false},
        {"observation", true},
    };
    static constexpr argcheck::EnumChoice<bool> kSimOpts[] = {
        {"off", false},
        {"on", true},
        {"false", false},
        {"true", true},
    };

    keel::usize nvStart = 0u;
    if (!opts[0].isText()) {
        jVal = opts[0];
        nvStart = 1u;
        if (opts.size() >= 2u && !opts[1].isText()) {
            if (!opts[1].isEmpty()) alpha = opts[1].toScalar();
            nvStart = 2u;
        }
    }
    if (nvStart < opts.size()) {
        argcheck::ArgParser ap(opts.slice(nvStart), "nlpredci", keel::as<keel::i32>(5u + nvStart));
        ap.parse(
            argcheck::optValue(jVal, "Jacobian"),
            argcheck::optValue(covVal, "Covar"),
            argcheck::optValue(covVal, "Covariance"),
            argcheck::optReal(alpha, "Alpha"),
            argcheck::optEnum(obsPred, "PredOpt", kPredOpts),
            argcheck::optCustom("SimOpt", [&](const Value &v) {
                if (v.isLogical()) simultaneous = v.toBool();
                else if (v.isText()) argcheck::detail::applyEnumChoice(simultaneous, kSimOpts, v, 5, "SimOpt", "nlpredci", "badSimOpt", true);
                else simultaneous = (v.toScalar() != 0.0);
            })
        );
    }

    if (!keel::is_finite(alpha) || alpha <= 0.0 || alpha >= 1.0)
        throw Error("nlpredci: alpha must be in (0, 1)", 0, 0, "nlpredci", "", "numkit:nlpredci:badAlpha");

    const bool isCov = !covVal.isUnset() && !covVal.isEmpty();
    const bool hasJac = !jVal.isUnset() && !jVal.isEmpty();
    if (!isCov && !hasJac)
        throw Error("nlpredci: requires 'Jacobian' or 'Covar'", 0, 0, "nlpredci", "", "numkit:nlpredci:tooFewInputs");

    const keel::usize p = beta.numel();
    const keel::usize n = resid.numel();
    const keel::usize m = x.dims().rows();
    if (isCov) {
        requireRealData(covVal, "nlpredci", "Covariance", 5);
        if (covVal.dims().rows() != p || covVal.dims().cols() != p)
            throw Error("nlpredci: Covariance must be p-by-p matching beta",
                        0, 0, "nlpredci", "", "numkit:nlpredci:shapeMismatch");
    } else {
        requireRealData(jVal, "nlpredci", "Jacobian", 5);
        if (jVal.dims().rows() != n || jVal.dims().cols() != p)
            throw Error("nlpredci: J must be n-by-p consistent with resid and beta",
                        0, 0, "nlpredci", "", "numkit:nlpredci:shapeMismatch");
    }
    if (n <= p)
        throw Error("nlpredci: need n > p degrees of freedom", 0, 0, "nlpredci", "", "numkit:nlpredci:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = coerce::viewDouble(beta, scratch);
    const auto rv = coerce::viewDouble(resid, scratch);
    const auto jOrCov = isCov ? coerce::viewMatDouble(covVal, scratch) : coerce::viewMatDouble(jVal, scratch);

    Value ypred = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
    evalNonlinearModel(ctx, modelfun, x, bv, m, "nlpredci",
                       keel::MutArrayRef<keel::f64>(ypred.dataMut<keel::f64>(), m), mr);
    if (outs.size() <= 1u) {
        outs[0] = keel::move(ypred);
        return;
    }

    const keel::f64 *y0 = ypred.data<keel::f64>();
    keel::Array<keel::f64> jqBuf(m * p, 0.0, scratch.allocator());
    keel::Array<keel::f64> bp(p, 0.0, scratch.allocator());
    keel::Array<keel::f64> fp(m, 0.0, scratch.allocator());
    keel::Array<keel::usize> pIdx(p, scratch.allocator());
    keel::iota(pIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> mIdx(m, scratch.allocator());
    keel::iota(mIdx.as_mut_ref(), keel::usize{0});
    keel::copy_n(bv.data(), p, bp.data());
    const keel::f64 fdEps = keel::cbrt(keel::Limits<keel::f64>::kEpsilon);
    keel::for_each(pIdx.as_ref(), [&](keel::usize col) {
        const keel::f64 bOrig = bv[col];
        const keel::f64 h = fdEps * (bOrig != 0.0 ? bOrig : 1.0);
        bp[col] = bOrig + h;
        evalNonlinearModel(ctx, modelfun, x, bp.as_ref(), m, "nlpredci", fp.as_mut_ref(), mr);
        bp[col] = bOrig;
        const keel::f64 invH = 1.0 / h;
        keel::for_each(mIdx.as_ref(), [&](keel::usize row) {
            jqBuf[row + col * m] = (fp[row] - y0[row]) * invH;
        });
    });

    outs[0] = keel::move(ypred);
    Value delta = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::stats::nlpredci_delta_ex(
        jOrCov, isCov, keel::MatRef<keel::f64>(jqBuf.as_ref(), m, p), rv, alpha,
        obsPred, simultaneous, keel::MutArrayRef<keel::f64>(delta.dataMut<keel::f64>(), m), scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("nlpredci: {}", keel::error_message(err)), 0, 0, "nlpredci", "", "numkit:nlpredci:failed");
    outs[1] = keel::move(delta);
}

Value nlpredci(const Value &modelfun, const Value &x, const Value &beta, const Value &resid,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    nlpredci(modelfun, x, beta, resid, opts, ctx, {&out, 1}, mr);
    return out;
}

} // namespace numkit::stats
