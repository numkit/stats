// src/regress_glm_lasso.cpp — Generalized linear & regularized (LASSO/elastic-net) regression.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/cell_ops.hpp>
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

[[nodiscard]] bool parseBoolOrOnOff(const Value &v, keel::StringRef fnName, keel::StringRef paramName)
{
    if (v.isLogical()) return v.toBool();
    if (v.isText()) {
        const keel::String s = lowerAscii(v.toString().as_ref());
        if (s == "on" || s == "true") return true;
        if (s == "off" || s == "false") return false;
        throw Error(keel::format("{}: '{}' must be 'on'/'off' or logical", fnName, paramName),
                    0, 0, fnName, "", keel::format("numkit:{}:badParam", fnName));
    }
    if (v.isNumeric() && v.isScalar()) return v.toScalar() != 0.0;
    throw Error(keel::format("{}: '{}' must be logical or 'on'/'off'", fnName, paramName),
                0, 0, fnName, "", keel::format("numkit:{}:badParam", fnName));
}

[[nodiscard]] Value bufToCol(keel::ArrayRef<keel::f64> src, keel::Allocator *mr)
{
    Value v = Value::matrix(src.size(), 1u, ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), v.dataMut<keel::f64>());
    return v;
}

[[nodiscard]] Value bufToMat(keel::ArrayRef<keel::f64> src, keel::usize r, keel::usize c, keel::Allocator *mr)
{
    Value v = Value::matrix(r, c, ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), v.dataMut<keel::f64>());
    return v;
}

[[nodiscard]] stem::stats::GlmDist parseGlmDist(const Value &v, keel::StringRef fnName)
{
    if (!v.isText())
        throw Error(keel::format("{}: distr must be a string", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badDistr", fnName));
    const keel::String s = lowerAscii(v.toString().as_ref());
    if (s == "normal") return stem::stats::GlmDist::Normal;
    if (s == "binomial") return stem::stats::GlmDist::Binomial;
    if (s == "poisson") return stem::stats::GlmDist::Poisson;
    if (s == "gamma") return stem::stats::GlmDist::Gamma;
    if (s == "inverse gaussian" || s == "inversegaussian") return stem::stats::GlmDist::InverseGaussian;
    throw Error(keel::format("{}: unknown distribution '{}'", fnName, v.toString()),
                0, 0, fnName, "", keel::format("numkit:{}:badDistr", fnName));
}

[[nodiscard]] stem::stats::GlmLink parseGlmLinkName(const Value &v, keel::StringRef fnName, keel::StringRef tag)
{
    const keel::String raw = v.toString();
    const keel::String s = lowerAscii(raw.as_ref());
    if (s.empty() || s == "canonical" || s == "identity") return stem::stats::GlmLink::Identity;
    if (s == "logit") return stem::stats::GlmLink::Logit;
    if (s == "log" || s == "exp") return stem::stats::GlmLink::Log;
    if (s == "reciprocal") return stem::stats::GlmLink::Reciprocal;
    if (s == "probit") return stem::stats::GlmLink::Probit;
    if (s == "comploglog") return stem::stats::GlmLink::ComplLogLog;
    if (s == "loglog") return stem::stats::GlmLink::LogLog;
    throw Error(keel::format("{}: unrecognized link '{}'", fnName, raw),
                0, 0, fnName, "", keel::format("numkit:{}:{}", fnName, tag));
}

void parseGlmvalNvRec(keel::ArrayRef<Value> tail, keel::usize idx, keel::f64 &clev, Value &nv,
                      Value &offset, bool &isconst, bool &simultaneous,
                      bool &haveConf, bool &haveAlpha, bool &haveSize, bool &haveBinom)
{
    if (idx >= tail.size()) return;
    if (idx + 1u >= tail.size() || !tail[idx].isText())
        throw Error("glmval: invalid NV parameter", 0, 0, "glmval", "", "numkit:glmval:badParamName");
    const keel::String raw = tail[idx].toString();
    const keel::String name = lowerAscii(raw.as_ref());
    const Value &v = tail[idx + 1u];
    if (name == "confidence") { clev = v.toScalar(); haveConf = true; }
    else if (name == "alpha") { clev = 1.0 - v.toScalar(); haveAlpha = true; }
    else if (name == "size") { nv = v; haveSize = true; }
    else if (name == "binomialsize") { nv = v; haveBinom = true; }
    else if (name == "offset") offset = v;
    else if (name == "constant") isconst = parseBoolOrOnOff(v, "glmval", "Constant");
    else if (name == "simultaneous") simultaneous = parseBoolOrOnOff(v, "glmval", "Simultaneous");
    else throw Error(keel::format("glmval: unrecognized parameter '{}'", raw), 0, 0, "glmval", "", "numkit:glmval:badParamName");
    parseGlmvalNvRec(tail, idx + 2u, clev, nv, offset, isconst, simultaneous,
                     haveConf, haveAlpha, haveSize, haveBinom);
}

[[nodiscard]] keel::Array<keel::f64> buildDefaultLambdas(
    keel::MatRef<keel::f64> xm, keel::ArrayRef<keel::f64> yv, keel::f64 alpha,
    keel::usize numLambda, keel::f64 lambdaRatio, keel::Allocator *sa)
{
    const keel::usize n = xm.rows(), p = xm.cols();
    const keel::f64 fn = keel::as<keel::f64>(keel::max<keel::usize>(1u, n));
    keel::f64 yMean = 0.0;
    keel::for_each(yv, [&](keel::f64 v) { yMean += v; });
    yMean /= fn;
    keel::Array<keel::usize> rIdx(n, sa);
    keel::iota(rIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> cIdx(p, sa);
    keel::iota(cIdx.as_mut_ref(), keel::usize{0});
    keel::f64 maxDot = 0.0;
    keel::for_each(cIdx.as_ref(), [&](keel::usize j) {
        keel::f64 xmJ = 0.0;
        keel::for_each(rIdx.as_ref(), [&](keel::usize i) { xmJ += xm(i, j); });
        xmJ /= fn;
        keel::f64 s2 = 0.0, dot = 0.0;
        keel::for_each(rIdx.as_ref(), [&](keel::usize i) {
            const keel::f64 d = xm(i, j) - xmJ;
            s2 += d * d;
            dot += d * (yv[i] - yMean);
        });
        const keel::f64 sdJ = keel::sqrt(s2 / fn);
        if (sdJ > 1e-12) maxDot = keel::max(maxDot, keel::abs(dot / (fn * sdJ)));
    });
    const keel::f64 lamMax = (maxDot > 0.0) ? (maxDot / alpha) : 1.0;
    const keel::usize L = keel::max<keel::usize>(1u, numLambda);
    const keel::f64 r = (lambdaRatio > 0.0 && lambdaRatio < 1.0) ? lambdaRatio : 1e-4;
    keel::Array<keel::f64> lams(L, 0.0, sa);
    if (L == 1u) {
        lams[0] = lamMax;
    } else {
        keel::Array<keel::usize> lIdx(L, sa);
        keel::iota(lIdx.as_mut_ref(), keel::usize{0});
        const keel::f64 step = keel::log(r) / keel::as<keel::f64>(L - 1u);
        keel::transform(lIdx.as_ref(), [&](keel::usize k) {
            return lamMax * keel::exp(step * keel::as<keel::f64>(L - 1u - k));
        }, lams.as_mut_ref());
    }
    return lams;
}

template <typename SolveFn>
void runLassoCommon(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                    keel::StringRef fnName, keel::usize firstOptPos, bool useCovDefault,
                    keel::StringRef lossFieldName, keel::MutArrayRef<Value> outs, keel::Allocator *mr,
                    SolveFn &&solve)
{
    argcheck::checkNargout(outs.size(), 2, fnName);
    requireRealData(x, fnName, "X", 1);
    requireRealData(y, fnName, "y", 2);

    const keel::usize n = x.dims().rows(), p = x.dims().cols();
    if (n == 0u || p == 0u || y.numel() != n)
        throw Error(keel::format("{}: invalid X or y dimensions", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:shapeMismatch", fnName));

    Value lambdaVal, weightsVal;
    bool lamProvided = false, stdize = true;
    keel::f64 alpha = 1.0, relTol = 1e-4, lambdaRatio = 1e-4;
    keel::usize numLambda = 100u;
    bool useCov = useCovDefault;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        lambdaVal = opts[0];
        lamProvided = true;
        nvStart = 1u;
        if (opts.size() > 1u && !opts[1].isText()) {
            if (!opts[1].isEmpty()) alpha = opts[1].toScalar();
            nvStart = 2u;
        }
    }
    if (nvStart < opts.size()) {
        Value predNamesIgnored;
        argcheck::ArgParser ap(opts.slice(nvStart), fnName, keel::as<keel::i32>(firstOptPos + nvStart));
        ap.parse(
            argcheck::optCustom("Lambda", [&](const Value &v) { lambdaVal = v; lamProvided = true; }),
            argcheck::optReal(alpha, "Alpha"),
            argcheck::optCustom("Standardize", [&](const Value &v) { stdize = parseBoolOrOnOff(v, fnName, "Standardize"); }),
            argcheck::optValue(weightsVal, "Weights"),
            argcheck::optReal(relTol, "RelTol"),
            argcheck::optSize(numLambda, "NumLambda"),
            argcheck::optReal(lambdaRatio, "LambdaRatio"),
            argcheck::optCustom("UseCovariance", [&](const Value &v) { useCov = parseBoolOrOnOff(v, fnName, "UseCovariance"); }),
            argcheck::optValue(predNamesIgnored, "PredictorNames")
        );
    }
    if (!keel::is_finite(alpha) || alpha <= 0.0 || alpha > 1.0)
        throw Error(keel::format("{}: Alpha must be in (0, 1]", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badAlpha", fnName));
    if (!keel::is_finite(relTol) || relTol <= 0.0)
        throw Error(keel::format("{}: RelTol must be positive", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badRelTol", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xm = coerce::viewMatDouble(x, scratch);
    const auto yv = coerce::viewDouble(y, scratch);
    keel::Array<keel::f64> wBuf(scratch.allocator());
    if (!weightsVal.isUnset() && !weightsVal.isEmpty()) {
        requireRealData(weightsVal, fnName, "Weights", firstOptPos);
        if (weightsVal.numel() != n)
            throw Error(keel::format("{}: Weights length must match rows(X)", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:badWeights", fnName));
        wBuf.assign(coerce::viewDouble(weightsVal, scratch));
    }

    keel::Array<keel::f64> lamGrid(scratch.allocator());
    keel::ArrayRef<keel::f64> lv;
    if (lamProvided) {
        if (lambdaVal.isEmpty())
            throw Error(keel::format("{}: Lambda cannot be empty", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:emptyLambda", fnName));
        requireRealData(lambdaVal, fnName, "Lambda", firstOptPos);
        lv = coerce::viewDouble(lambdaVal, scratch);
    } else {
        lamGrid = buildDefaultLambdas(xm, yv, alpha, numLambda, lambdaRatio, scratch.allocator());
        lv = lamGrid.as_ref();
    }

    const keel::usize L = lv.size();
    Value bOut = Value::matrix(p, L, ValueType::DOUBLE, mr);
    keel::Array<keel::f64> intercBuf(L, 0.0, scratch.allocator());
    keel::Array<keel::f64> lossBuf(L, 0.0, scratch.allocator());
    keel::Array<keel::usize> dfBuf(L, 0u, scratch.allocator());

    stem::stats::LassoOptions lOpts;
    lOpts.alpha = alpha;
    lOpts.standardize = stdize;
    lOpts.rel_tol = relTol;
    lOpts.weights = wBuf.as_ref();

    const keel::Error err = solve(
        xm, yv, lv, lOpts,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bOut.dataMut<keel::f64>(), p * L), p, L),
        intercBuf.as_mut_ref(), lossBuf.as_mut_ref(), dfBuf.as_mut_ref(), scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("{}: {}", fnName, keel::error_message(err)),
                    0, 0, fnName, "", keel::format("numkit:{}:failed", fnName));

    outs[0] = keel::move(bOut);
    if (outs.size() > 1u) {
        Value dfVal = Value::matrix(1u, L, ValueType::DOUBLE, mr);
        keel::transform(dfBuf.as_ref(), [](keel::usize d) { return keel::as<keel::f64>(d); },
                        keel::MutArrayRef<keel::f64>(dfVal.dataMut<keel::f64>(), L));
        Value info = structs::create(mr);
        structs::fieldMut(info, "Intercept") = bufToMat(intercBuf.as_ref(), 1u, L, mr);
        structs::fieldMut(info, "Lambda") = bufToMat(lv, 1u, L, mr);
        structs::fieldMut(info, "Alpha") = Value::scalar(alpha, mr);
        structs::fieldMut(info, "DF") = keel::move(dfVal);
        structs::fieldMut(info, lossFieldName) = bufToMat(lossBuf.as_ref(), 1u, L, mr);
        structs::fieldMut(info, "PredictorNames") = cells::create(0u, 0u, mr);
        structs::fieldMut(info, "UseCovariance") = Value::logicalScalar(useCov, mr);
        outs[1] = keel::move(info);
    }
}

} // namespace

// --- 1 & 2. glmfit & glmval ---

void glmfit(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "glmfit");
    requireRealData(x, "glmfit", "X", 1);
    requireRealData(y, "glmfit", "y", 2);
    const auto d = parseGlmDist(distr, "glmfit");

    stem::stats::GlmLink lk = stem::stats::GlmLink::Identity;
    Value linkVal, wtsVal, offVal;
    bool addConst = true, hasEstDisp = false, estDispVal = false;
    keel::usize nvStart = 0u;
    if (!opts.empty() && opts[0].isText()) {
        const keel::String k0 = lowerAscii(opts[0].toString().as_ref());
        if (k0 != "link" && k0 != "constant" && k0 != "estdisp" && k0 != "offset" && k0 != "weights") {
            lk = parseGlmLinkName(opts[0], "glmfit", "badLink");
            nvStart = 1u;
        }
    }
    if (nvStart < opts.size()) {
        argcheck::ArgParser ap(opts.slice(nvStart), "glmfit", keel::as<keel::i32>(4u + nvStart));
        ap.parse(
            argcheck::optValue(linkVal, "Link"),
            argcheck::optCustom("Constant", [&](const Value &v) { addConst = parseBoolOrOnOff(v, "glmfit", "Constant"); }),
            argcheck::optCustom("EstDisp", [&](const Value &v) {
                estDispVal = parseBoolOrOnOff(v, "glmfit", "EstDisp");
                hasEstDisp = true;
            }),
            argcheck::optValue(wtsVal, "Weights"),
            argcheck::optValue(offVal, "Offset")
        );
        if (!linkVal.isUnset() && !linkVal.isEmpty() && linkVal.isText())
            lk = parseGlmLinkName(linkVal, "glmfit", "badLink");
    }

    const keel::usize n = x.dims().rows(), pIn = x.dims().cols(), p = addConst ? (pIn + 1u) : pIn;
    const bool binomTwoCol = (d == stem::stats::GlmDist::Binomial && y.dims().ndim() == 2 && y.dims().cols() == 2u);
    if (binomTwoCol) {
        if (y.dims().rows() != n) throw Error("glmfit: shape mismatch", 0, 0, "glmfit", "", "numkit:glmfit:shapeMismatch");
    } else if (y.numel() != n) {
        throw Error("glmfit: shape mismatch", 0, 0, "glmfit", "", "numkit:glmfit:shapeMismatch");
    }
    if (p == 0u || n <= p) throw Error("glmfit: need rows(X) > predictors", 0, 0, "glmfit", "", "numkit:glmfit:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yBuf(n, 0.0, scratch.allocator());
    keel::Array<keel::f64> nBuf(scratch.allocator());
    if (binomTwoCol) {
        const auto ym = coerce::viewMatDouble(y, scratch);
        nBuf.resize(n);
        keel::Array<keel::usize> rIdx(n, scratch.allocator());
        keel::iota(rIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(rIdx.as_ref(), [&](keel::usize i) {
            yBuf[i] = ym(i, 0u);
            nBuf[i] = ym(i, 1u);
        });
    } else {
        keel::copy_n(coerce::viewDouble(y, scratch).data(), n, yBuf.data());
    }

    keel::Array<keel::f64> pwBuf(scratch.allocator());
    if (!wtsVal.isUnset() && !wtsVal.isEmpty()) {
        requireRealData(wtsVal, "glmfit", "Weights", 4);
        if (wtsVal.numel() != n) throw Error("glmfit: Weights length mismatch", 0, 0, "glmfit", "", "numkit:glmfit:shapeMismatch");
        pwBuf.assign(coerce::viewDouble(wtsVal, scratch));
    }
    keel::Array<keel::f64> offBuf(scratch.allocator());
    if (!offVal.isUnset() && !offVal.isEmpty()) {
        requireRealData(offVal, "glmfit", "Offset", 4);
        if (offVal.numel() != n) throw Error("glmfit: Offset length mismatch", 0, 0, "glmfit", "", "numkit:glmfit:shapeMismatch");
        offBuf.assign(coerce::viewDouble(offVal, scratch));
    }

    stem::stats::GlmFitOptions gOpts;
    gOpts.add_constant = addConst;
    gOpts.has_estdisp = hasEstDisp;
    gOpts.estdisp_val = estDispVal;
    gOpts.binom_n = nBuf.as_ref();
    gOpts.weights = pwBuf.as_ref();
    gOpts.offset = offBuf.as_ref();

    auto fitRes = stem::stats::glmfit_ex(coerce::viewMatDouble(x, scratch), yBuf.as_ref(), d, lk, gOpts, scratch.allocator());
    if (fitRes.is_err() && fitRes.error().code == keel::ErrorCode::InvalidArgument)
        throw Error("glmfit: invalid binomial counts/trials or weights", 0, 0, "glmfit", "", "numkit:glmfit:invalidData");
    stem::stats::GlmFitOut fit = fitRes.is_ok() ? keel::move(*fitRes) : stem::stats::GlmFitOut(scratch.allocator());

    Value bv = fitRes.is_ok() ? bufToCol(fit.beta.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    outs[0] = bv;
    if (outs.size() > 1u) outs[1] = Value::scalar(fit.deviance, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "beta") = bv;
        structs::fieldMut(st, "dfe") = Value::scalar(fit.dfe, mr);
        structs::fieldMut(st, "sfit") = Value::scalar(fit.sfit, mr);
        structs::fieldMut(st, "s") = Value::scalar(fit.s, mr);
        structs::fieldMut(st, "estdisp") = Value::logicalScalar(fit.estdisp, mr);
        structs::fieldMut(st, "covb") = fitRes.is_ok() ? bufToMat(fit.covb.as_ref(), p, p, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "se") = fitRes.is_ok() ? bufToCol(fit.se.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "coeffcorr") = fitRes.is_ok() ? bufToMat(fit.coeffcorr.as_ref(), p, p, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "t") = fitRes.is_ok() ? bufToCol(fit.t_stat.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "p") = fitRes.is_ok() ? bufToCol(fit.p_val.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "resid") = fitRes.is_ok() ? bufToCol(fit.resid.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "residp") = fitRes.is_ok() ? bufToCol(fit.residp.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "residd") = fitRes.is_ok() ? bufToCol(fit.residd.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "resida") = fitRes.is_ok() ? bufToCol(fit.resida.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        structs::fieldMut(st, "wts") = fitRes.is_ok() ? bufToCol(fit.wts.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        outs[2] = keel::move(st);
    }
}

Value glmfit(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; glmfit(x, y, distr, opts, {&out, 1u}, mr); return out;
}

void glmval(const Value &b, const Value &x, const Value &link, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "glmval");
    requireRealData(b, "glmval", "b", 1);
    requireRealData(x, "glmval", "X", 2);
    const bool wantBounds = (outs.size() >= 2u);

    stem::stats::GlmLink lk = stem::stats::GlmLink::Identity;
    Value invHandle;
    bool useCustom = false;
    if (link.isText()) {
        lk = parseGlmLinkName(link, "glmval", "unrecognizedLink");
    } else if (link.isStruct() || (link.isCell() && link.numel() >= 3u)) {
        if (link.isStruct()) {
            if (structs::hasField(link, "Inverse")) invHandle = structs::field(link, "Inverse");
            else if (structs::hasField(link, "inverse")) invHandle = structs::field(link, "inverse");
            else throw Error("glmval: custom link struct needs 'Inverse'", 0, 0, "glmval", "", "numkit:glmval:badLink");
        } else invHandle = cells::at(link, 2u);
        if (invHandle.isFuncHandle() && ctx != nullptr) useCustom = true;
        else if (invHandle.isText()) lk = parseGlmLinkName(invHandle, "glmval", "unrecognizedLink");
        else throw Error("glmval: bad custom link 'Inverse'", 0, 0, "glmval", "", "numkit:glmval:badLink");
    } else throw Error("glmval: link must be name, struct, or cell", 0, 0, "glmval", "", "numkit:glmval:badLink");

    bool haveStats = false;
    Value statsVal;
    keel::usize optIdx = 0u;
    if (!opts.empty() && !opts[0].isText()) { haveStats = !opts[0].isEmpty(); statsVal = opts[0]; optIdx = 1u; }

    keel::f64 clev = 0.95;
    Value nv = Value::scalar(1.0, mr), offset = Value::scalar(0.0, mr);
    bool isconst = true, simultaneous = false;
    if (optIdx < opts.size() && opts[optIdx].isText()) {
        bool haveConf = false, haveAlpha = false, haveSize = false, haveBinom = false;
        parseGlmvalNvRec(opts, optIdx, clev, nv, offset, isconst, simultaneous, haveConf, haveAlpha, haveSize, haveBinom);
        if (haveConf && haveAlpha) throw Error("glmval: cannot pass both Confidence and Alpha", 0, 0, "glmval", "", "numkit:glmval:argCombination");
        if (haveSize && haveBinom) throw Error("glmval: cannot pass both Size and BinomialSize", 0, 0, "glmval", "", "numkit:glmval:argCombination");
    } else {
        if (optIdx < opts.size() && !opts[optIdx].isEmpty()) clev = opts[optIdx].toScalar();
        if (optIdx + 1u < opts.size() && !opts[optIdx + 1u].isEmpty()) nv = opts[optIdx + 1u];
        if (optIdx + 2u < opts.size() && !opts[optIdx + 2u].isEmpty()) offset = opts[optIdx + 2u];
        if (optIdx + 3u < opts.size() && !opts[optIdx + 3u].isEmpty()) isconst = parseBoolOrOnOff(opts[optIdx + 3u], "glmval", "Constant");
        if (optIdx + 4u < opts.size() && !opts[optIdx + 4u].isEmpty()) simultaneous = (opts[optIdx + 4u].toScalar() != 0.0);
    }

    if (wantBounds && (!haveStats || !statsVal.isStruct()))
        throw Error("glmval: STATS required for bounds", 0, 0, "glmval", "", "numkit:glmval:needSTATS");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value xWork = x;
    if (x.dims().rows() == 1u && x.dims().cols() > 1u && ((b.numel() == 2u && isconst) || (b.numel() == 1u && !isconst)))
        xWork = bufToCol(coerce::viewDouble(x, scratch), mr);
    const keel::usize rows = xWork.dims().rows(), cols = xWork.dims().cols();
    if (!nv.isScalar() && (nv.dims().cols() != 1u || nv.numel() != rows))
        throw Error("glmval: bad BinomialSize", 0, 0, "glmval", "", "numkit:glmval:wrongArgSizeBinomialSize");
    if (!offset.isScalar() && (offset.dims().cols() != 1u || offset.numel() != rows))
        throw Error("glmval: bad Offset", 0, 0, "glmval", "", "numkit:glmval:wrongArgSizeOffset");

    const bool scalarBeta = (b.numel() == 1u);
    const keel::usize wantCoef = isconst ? (cols + 1u) : cols;
    if (!scalarBeta && b.numel() != wantCoef)
        throw Error("glmval: length(beta) mismatch", 0, 0, "glmval", "", "numkit:glmval:shapeMismatch");

    const auto bv = coerce::viewDouble(b, scratch), nvv = coerce::viewDouble(nv, scratch), offv = coerce::viewDouble(offset, scratch);
    const auto xm = coerce::viewMatDouble(xWork, scratch);
    stem::stats::GlmValOptions gOpts;
    gOpts.has_constant = isconst;
    gOpts.simultaneous = simultaneous;
    gOpts.confidence = clev;
    gOpts.offset = offv;
    gOpts.binomial_size = nvv;

    keel::Array<keel::f64> covBuf(scratch.allocator());
    keel::MatRef<keel::f64> covMat;
    if (wantBounds) {
        covBuf.resize(wantCoef * wantCoef, 0.0);
        if (structs::hasField(statsVal, "covb") && structs::field(statsVal, "covb").numel() == wantCoef * wantCoef) {
            keel::copy_n(coerce::viewDouble(structs::field(statsVal, "covb"), scratch).data(), wantCoef * wantCoef, covBuf.data());
        } else if (structs::hasField(statsVal, "se") && structs::field(statsVal, "se").numel() == wantCoef) {
            const auto se = coerce::viewDouble(structs::field(statsVal, "se"), scratch);
            const bool hasCorr = structs::hasField(statsVal, "coeffcorr") && structs::field(statsVal, "coeffcorr").numel() == wantCoef * wantCoef;
            const keel::MatRef<keel::f64> corrMat = hasCorr
                ? keel::MatRef<keel::f64>(coerce::viewDouble(structs::field(statsVal, "coeffcorr"), scratch), wantCoef, wantCoef)
                : keel::MatRef<keel::f64>{};
            keel::MutMatRef<keel::f64> covMut(covBuf.as_mut_ref(), wantCoef, wantCoef);
            if (!stem::stats::glm_covb_from_se(se, corrMat, covMut).is_ok())
                throw Error("glmval: STATS needs 'covb' or ('se' and 'coeffcorr')", 0, 0, "glmval", "", "numkit:glmval:needSTATS");
        } else throw Error("glmval: STATS needs 'covb' or ('se' and 'coeffcorr')", 0, 0, "glmval", "", "numkit:glmval:needSTATS");
        covMat = keel::MatRef<keel::f64>(covBuf.as_ref(), wantCoef, wantCoef);
        gOpts.dfe = structs::hasField(statsVal, "dfe") ? structs::field(statsVal, "dfe").toScalar() : keel::Limits<keel::f64>::infinity();
        gOpts.estdisp = structs::hasField(statsVal, "estdisp") ? (structs::field(statsVal, "estdisp").toScalar() != 0.0) : keel::is_finite(gOpts.dfe);
    }

    const keel::usize yCols = (scalarBeta && !wantBounds) ? wantCoef : 1u;
    Value yhat = Value::matrix(rows, yCols, ValueType::DOUBLE, mr);
    Value dylo = (outs.size() > 1u) ? Value::matrix(rows, 1u, ValueType::DOUBLE, mr) : Value();
    Value dyhi = (outs.size() > 2u) ? Value::matrix(rows, 1u, ValueType::DOUBLE, mr) : Value();
    keel::MutArrayRef<keel::f64> yRef(yhat.dataMut<keel::f64>(), rows * yCols);
    keel::MutArrayRef<keel::f64> dloRef = (outs.size() > 1u)
        ? keel::MutArrayRef<keel::f64>(dylo.dataMut<keel::f64>(), rows) : keel::MutArrayRef<keel::f64>{};
    keel::MutArrayRef<keel::f64> dhiRef = (outs.size() > 2u)
        ? keel::MutArrayRef<keel::f64>(dyhi.dataMut<keel::f64>(), rows) : keel::MutArrayRef<keel::f64>{};

    keel::Error err = keel::Error::ok();
    if (useCustom) {
        auto customInv = [&](keel::f64 eta) -> keel::f64 {
            Value etaVal = Value::scalar(eta, mr);
            return detail::invokeCallbackScalar(ctx, invHandle, {&etaVal, 1u}, "glmval", mr).toScalar();
        };
        err = stem::stats::glmval_custom(bv, xm, customInv, gOpts, covMat, yRef, dloRef, dhiRef);
    } else {
        err = stem::stats::glmval(bv, xm, lk, gOpts, covMat, yRef, dloRef, dhiRef);
    }
    if (!err.is_ok())
        throw Error(keel::format("glmval: {}", keel::error_message(err)), 0, 0, "glmval", "", "numkit:glmval:failed");

    outs[0] = keel::move(yhat);
    if (outs.size() > 1u) outs[1] = keel::move(dylo);
    if (outs.size() > 2u) outs[2] = keel::move(dyhi);
}

Value glmval(const Value &b, const Value &x, const Value &link, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::Allocator *mr)
{
    Value out; glmval(b, x, link, opts, ctx, {&out, 1u}, mr); return out;
}

// --- 3 & 4. lasso & lassoglm ---

void lasso(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runLassoCommon(x, y, opts, "lasso", 3u, true, "MSE", outs, mr,
                   [](keel::MatRef<keel::f64> xm, keel::ArrayRef<keel::f64> yv, keel::ArrayRef<keel::f64> lv,
                      const stem::stats::LassoOptions &lOpts, keel::MutMatRef<keel::f64> ob,
                      keel::MutArrayRef<keel::f64> oi, keel::MutArrayRef<keel::f64> omse,
                      keel::MutArrayRef<keel::usize> odf, keel::Allocator *a) {
        return stem::stats::lasso_ex(xm, yv, lv, lOpts, ob, oi, omse, odf, a);
    });
}

Value lasso(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; lasso(x, y, opts, {&out, 1u}, mr); return out;
}

void lassoglm(const Value &x, const Value &y, const Value &distr,
              keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!distr.isText()) throw Error("lassoglm: distr must be a string", 0, 0, "lassoglm", "", "numkit:lassoglm:badDistr");
    const keel::String ds = lowerAscii(distr.toString().as_ref());
    stem::stats::GlmFamily fam = stem::stats::GlmFamily::Normal;
    if (ds == "normal") fam = stem::stats::GlmFamily::Normal;
    else if (ds == "binomial") fam = stem::stats::GlmFamily::Binomial;
    else if (ds == "poisson") fam = stem::stats::GlmFamily::Poisson;
    else throw Error(keel::format("lassoglm: unsupported distribution '{}'", ds), 0, 0, "lassoglm", "", "numkit:lassoglm:badDistr");

    runLassoCommon(x, y, opts, "lassoglm", 4u, fam == stem::stats::GlmFamily::Normal, "Deviance", outs, mr,
                   [&](keel::MatRef<keel::f64> xm, keel::ArrayRef<keel::f64> yv, keel::ArrayRef<keel::f64> lv,
                       const stem::stats::LassoOptions &lOpts, keel::MutMatRef<keel::f64> ob,
                       keel::MutArrayRef<keel::f64> oi, keel::MutArrayRef<keel::f64> odev,
                       keel::MutArrayRef<keel::usize> odf, keel::Allocator *a) {
        return stem::stats::lassoglm_ex(xm, yv, fam, lv, lOpts, ob, oi, odev, odf, a);
    });
}

Value lassoglm(const Value &x, const Value &y, const Value &distr,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; lassoglm(x, y, distr, opts, {&out, 1u}, mr); return out;
}

} // namespace numkit::stats
