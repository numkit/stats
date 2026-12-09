// src/regress.cpp — Linear, robust, generalized, regularized & table regression.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/table_payload.hpp>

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
#include <keel/utf8.h>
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

[[nodiscard]] keel::StringRef trimAscii(keel::StringRef s)
{
    const keel::usize a = keel::find_if(s.begin(), s.end(), [](char ch) { return !keel::is_ascii_space(ch); }) - s.begin();
    if (a >= s.size()) return {};
    const keel::StringRef tail = s.substr(a);
    keel::Array<keel::usize> revIdx(tail.size(), keel::default_allocator());
    keel::iota(revIdx.as_mut_ref(), keel::usize{0});
    const keel::usize lastRev = keel::find_if(revIdx.begin(), revIdx.end(), [&](keel::usize k) {
        return !keel::is_ascii_space(tail[tail.size() - 1u - k]);
    }) - revIdx.begin();
    return tail.substr(0u, tail.size() - lastRev);
}

[[nodiscard]] stem::stats::GlmDist parseGlmDist(const Value &v, const char *fnName)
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

[[nodiscard]] stem::stats::GlmLink parseGlmLinkName(const Value &v, const char *fnName, const char *tag)
{
    const keel::String raw = v.toString();
    const keel::String s = lowerAscii(raw.as_ref());
    if (s.empty() || s == "canonical" || s == "identity") return stem::stats::GlmLink::Identity;
    if (s == "logit") return stem::stats::GlmLink::Logit;
    if (s == "log" || s == "exp") return stem::stats::GlmLink::Log;
    if (s == "reciprocal") return stem::stats::GlmLink::Reciprocal;
    if (s == "probit") return stem::stats::GlmLink::Probit;
    throw Error(keel::format("{}: unrecognized link '{}'", fnName, raw),
                0, 0, fnName, "", keel::format("numkit:{}:{}", fnName, tag));
}

[[nodiscard]] Value bufToCol(keel::ArrayRef<keel::f64> src, keel::Allocator *mr)
{
    Value v = Value::matrix(src.size(), 1u, ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), v.doubleDataMut());
    return v;
}

[[nodiscard]] Value bufToMat(keel::ArrayRef<keel::f64> src, keel::usize r, keel::usize c, keel::Allocator *mr)
{
    Value v = Value::matrix(r, c, ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), v.doubleDataMut());
    return v;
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
    else if (name == "constant") isconst = (lowerAscii(v.toString().as_ref()) == "on");
    else if (name == "simultaneous") {
        if (v.isLogical()) simultaneous = v.toBool();
        else if (v.isText()) {
            const keel::String sv = lowerAscii(v.toString().as_ref());
            simultaneous = (sv == "true" || sv == "on");
        } else simultaneous = (v.toScalar() != 0.0);
    } else throw Error(keel::format("glmval: unrecognized parameter '{}'", raw), 0, 0, "glmval", "", "numkit:glmval:badParamName");
    parseGlmvalNvRec(tail, idx + 2u, clev, nv, offset, isconst, simultaneous,
                     haveConf, haveAlpha, haveSize, haveBinom);
}

void parseFormulaRhsRec(keel::StringRef rhs, keel::usize pos, const TablePayload *tp, keel::Array<keel::i32> &pIdx)
{
    if (pos > rhs.size()) return;
    const keel::usize plus = rhs.find('+', pos);
    const keel::StringRef tok = trimAscii(rhs.substr(pos, (plus == keel::kInvalidIndex) ? keel::kInvalidIndex : (plus - pos)));
    if (!tok.empty() && tok != "1") {
        const keel::i32 pi = tp->findVar(tok);
        if (pi >= 0) pIdx.push_back(pi);
    }
    if (plus != keel::kInvalidIndex) parseFormulaRhsRec(rhs, plus + 1u, tp, pIdx);
}

template <typename SolveFn>
void runLassoCommon(const Value &x, const Value &y, const Value &lambda, keel::ArrayRef<Value> opts,
                    const char *fnName, keel::MutArrayRef<Value> outs, keel::Allocator *mr, SolveFn &&solve)
{
    argcheck::checkNargout(outs.size(), 3, fnName);
    requireRealData(x, fnName, "X", 1);
    requireRealData(y, fnName, "y", 2);
    requireRealData(lambda, fnName, "Lambda", 3);

    const keel::usize n = x.dims().rows(), p = x.dims().cols(), L = lambda.numel();
    if (y.numel() != n || L == 0u || p == 0u)
        throw Error(keel::format("{}: invalid X, y, or Lambda dimensions", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:shapeMismatch", fnName));

    keel::f64 alpha = 1.0;
    const keel::usize nvStart = (!opts.empty() && !opts[0].isText()) ? 1u : 0u;
    if (nvStart > 0u && !opts[0].isEmpty()) alpha = opts[0].toScalar();
    argcheck::ArgParser(opts.slice(nvStart), fnName, 4u + nvStart).forEachRawNvPair(
        [&](keel::StringRef key, const Value &val) {
            if (lowerAscii(key) == "alpha") alpha = val.toScalar();
        });
    if (!keel::is_finite(alpha) || alpha <= 0.0 || alpha > 1.0)
        throw Error(keel::format("{}: Alpha must be in (0, 1]", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badAlpha", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lv = lambda.viewDouble(scratch);
    Value bOut = Value::matrix(p, L, ValueType::DOUBLE, mr);
    Value iOut = Value::matrix(1u, L, ValueType::DOUBLE, mr);
    Value lOut = bufToMat(lv, 1u, L, mr);
    const keel::Error err = solve(
        x.viewMatDouble(scratch), y.viewDouble(scratch), lv, alpha,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bOut.doubleDataMut(), p * L), p, L),
        keel::MutArrayRef<keel::f64>(iOut.doubleDataMut(), L), scratch.allocator());
    if (!err.is_ok())
        throw Error(keel::format("{}: {}", fnName, keel::error_message(err)), 0, 0, fnName, "", keel::format("numkit:{}:failed", fnName));
    outs[0] = keel::move(bOut);
    if (outs.size() > 1u) outs[1] = keel::move(iOut);
    if (outs.size() > 2u) outs[2] = keel::move(lOut);
}

} // namespace

// --- 1. regress ---

void regress(const Value &y, const Value &x, const Value &alphaVal,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5, "regress");
    requireRealData(y, "regress", "y", 1);
    requireRealData(x, "regress", "X", 2);

    const keel::usize n = x.dims().rows(), p = x.dims().cols();
    if (y.numel() != n) throw Error("regress: y and rows(X) mismatch", 0, 0, "regress", "", "numkit:regress:shapeMismatch");
    keel::f64 alpha = 0.05;
    if (!alphaVal.isUnset() && !alphaVal.isEmpty()) {
        requireRealData(alphaVal, "regress", "alpha", 3);
        alpha = alphaVal.toScalar();
        if (!keel::is_finite(alpha) || alpha <= 0.0 || alpha >= 1.0)
            throw Error("regress: alpha must be in (0, 1)", 0, 0, "regress", "", "numkit:regress:badAlpha");
    }

    Value bOut = Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    Value bintOut = Value::matrix(p, 2u, ValueType::DOUBLE, mr);
    Value rOut = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value rintOut = Value::matrix(n, 2u, ValueType::DOUBLE, mr);
    Value stOut = Value::matrix(1u, 4u, ValueType::DOUBLE, mr);
    if (n > 0u && p > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto res = stem::stats::regress(
            x.viewMatDouble(scratch), y.viewDouble(scratch), alpha,
            keel::MutArrayRef<keel::f64>(bOut.doubleDataMut(), p),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bintOut.doubleDataMut(), p * 2u), p, 2u),
            keel::MutArrayRef<keel::f64>(rOut.doubleDataMut(), n),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(rintOut.doubleDataMut(), n * 2u), n, 2u),
            scratch.allocator());
        if (!res) throw Error(keel::format("regress: {}", keel::error_message(res.error())), 0, 0, "regress", "", "numkit:regress:failed");
        const auto &rs = res.value();
        stOut.doubleDataMut()[0] = rs.r2; stOut.doubleDataMut()[1] = rs.f;
        stOut.doubleDataMut()[2] = rs.p_f; stOut.doubleDataMut()[3] = rs.sigma2;
    }
    outs[0] = keel::move(bOut);
    if (outs.size() > 1u) outs[1] = keel::move(bintOut);
    if (outs.size() > 2u) outs[2] = keel::move(rOut);
    if (outs.size() > 3u) outs[3] = keel::move(rintOut);
    if (outs.size() > 4u) outs[4] = keel::move(stOut);
}

Value regress(const Value &y, const Value &x, const Value &alpha, keel::Allocator *mr)
{
    Value out; regress(y, x, alpha, {&out, 1u}, mr); return out;
}

// --- 2 & 3. robustfit & robustcov ---

void robustfit(const Value &x, const Value &y, const Value &wfunVal, const Value &tuneVal,
               const Value &addConstVal, const Value & /*opt6*/, const Value & /*opt7*/,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2, "robustfit");
    requireRealData(x, "robustfit", "X", 1);
    requireRealData(y, "robustfit", "y", 2);

    using stem::stats::RobustWeight;
    static constexpr argcheck::EnumChoice<RobustWeight> kWeights[] = {
        {"andrews", RobustWeight::Andrews}, {"bisquare", RobustWeight::Bisquare}, {"cauchy", RobustWeight::Cauchy},
        {"fair", RobustWeight::Fair}, {"huber", RobustWeight::Huber}, {"logistic", RobustWeight::Logistic},
        {"ols", RobustWeight::Ols}, {"talwar", RobustWeight::Talwar}, {"welsch", RobustWeight::Welsch},
    };
    RobustWeight wt = RobustWeight::Bisquare;
    if (!wfunVal.isUnset() && !wfunVal.isEmpty() && wfunVal.isText())
        argcheck::detail::applyEnumChoice(wt, kWeights, wfunVal, 3, "wfun", "robustfit", "badWeight", true);

    keel::f64 tune = keel::Limits<keel::f64>::quiet_nan();
    if (!tuneVal.isUnset() && !tuneVal.isEmpty()) { requireRealData(tuneVal, "robustfit", "tune", 4); tune = tuneVal.toScalar(); }

    bool addConst = true;
    if (!addConstVal.isUnset() && !addConstVal.isEmpty()) {
        if (addConstVal.isText()) {
            const keel::String cs = lowerAscii(addConstVal.toString().as_ref());
            if (cs == "off") addConst = false;
            else if (cs == "on") addConst = true;
            else throw Error("robustfit: const must be 'on' or 'off'", 0, 0, "robustfit", "", "numkit:robustfit:badConst");
        } else addConst = (addConstVal.toScalar() != 0.0);
    }

    const keel::usize n = x.dims().rows(), pIn = x.dims().cols(), p = addConst ? (pIn + 1u) : pIn;
    if (y.numel() != n) throw Error("robustfit: shape mismatch", 0, 0, "robustfit", "", "numkit:robustfit:shapeMismatch");
    if (p == 0u || n <= p) throw Error("robustfit: need rows(X) > cols(X)", 0, 0, "robustfit", "", "numkit:robustfit:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xm = x.viewMatDouble(scratch);
    const auto yv = y.viewDouble(scratch);
    keel::Array<keel::f64> xAugBuf(scratch.allocator());
    keel::MatRef<keel::f64> xMat = xm;
    if (addConst) {
        xAugBuf.resize(n * p);
        stem::stats::prepend_ones_col(xm, xAugBuf.as_mut_ref());
        xMat = keel::MatRef<keel::f64>(xAugBuf.as_ref(), n, p);
    }
    Value bv = Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    const keel::f64 s = stem::stats::robustfit(
        xMat, yv, wt, tune, keel::MutArrayRef<keel::f64>(bv.doubleDataMut(), p), scratch.allocator()).value_or(1.0);
    outs[0] = keel::move(bv);
    if (outs.size() > 1u) outs[1] = Value::scalar(s, mr);
}

Value robustfit(const Value &x, const Value &y, const Value &wfun, const Value &tune,
                const Value &addConstVal, const Value &opt6, const Value &opt7, keel::Allocator *mr)
{
    Value out; robustfit(x, y, wfun, tune, addConstVal, opt6, opt7, {&out, 1u}, mr); return out;
}

void robustcov(const Value &x, keel::ArrayRef<Value> /*opts*/, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2, "robustcov");
    requireRealData(x, "robustcov", "X", 1);
    const keel::usize n = x.dims().rows(), d = x.dims().cols();
    if (n <= d + 1u) throw Error("robustcov: need n > d + 1", 0, 0, "robustcov", "", "numkit:robustcov:noDOF");

    Value sigma = Value::matrix(d, d, ValueType::DOUBLE, mr), muV = Value::matrix(1u, d, ValueType::DOUBLE, mr);
    if (d > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)stem::stats::robustcov(
            x.viewMatDouble(scratch),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(sigma.doubleDataMut(), d * d), d, d),
            keel::MutArrayRef<keel::f64>(muV.doubleDataMut(), d), scratch.allocator());
    }
    outs[0] = keel::move(sigma);
    if (outs.size() > 1u) outs[1] = keel::move(muV);
}

Value robustcov(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; robustcov(x, opts, {&out, 1u}, mr); return out;
}

// --- 4 & 5. glmfit & glmval ---

void glmfit(const Value &x, const Value &y, const Value &distr, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "glmfit");
    requireRealData(x, "glmfit", "X", 1);
    requireRealData(y, "glmfit", "y", 2);
    const auto d = parseGlmDist(distr, "glmfit");

    stem::stats::GlmLink lk = stem::stats::GlmLink::Identity;
    if (!opts.empty() && opts[0].isText()) lk = parseGlmLinkName(opts[0], "glmfit", "badLink");
    const keel::usize nvStart = (!opts.empty() && opts[0].isText() && lowerAscii(opts[0].toString().as_ref()) != "link") ? 1u : 0u;
    argcheck::ArgParser(opts.slice(nvStart), "glmfit", 4u + nvStart).forEachRawNvPair(
        [&](keel::StringRef key, const Value &val) {
            if (lowerAscii(key) == "link" && val.isText()) lk = parseGlmLinkName(val, "glmfit", "badLink");
        });

    const keel::usize n = y.numel(), pIn = x.dims().cols(), p = pIn + 1u;
    if (x.dims().rows() != n) throw Error("glmfit: shape mismatch", 0, 0, "glmfit", "", "numkit:glmfit:shapeMismatch");
    if (n <= p) throw Error("glmfit: need rows(X) > cols(X) + 1", 0, 0, "glmfit", "", "numkit:glmfit:noDOF");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto fitRes = stem::stats::glmfit(x.viewMatDouble(scratch), y.viewDouble(scratch), d, lk, scratch.allocator());
    stem::stats::GlmFitOut fit = fitRes.is_ok() ? keel::move(*fitRes) : stem::stats::GlmFitOut(scratch.allocator());

    Value bv = fitRes.is_ok() ? bufToCol(fit.beta.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    outs[0] = bv;
    if (outs.size() > 1u) outs[1] = Value::scalar(fit.deviance, mr);
    if (outs.size() > 2u) {
        Value st = Value::structure(mr);
        st.field("beta") = bv;
        st.field("dfe") = Value::scalar(fit.dfe, mr);
        st.field("sfit") = Value::scalar(fit.sfit, mr);
        st.field("s") = Value::scalar(fit.s, mr);
        st.field("estdisp") = Value::scalar(fit.estdisp ? 1.0 : 0.0, mr);
        st.field("covb") = fitRes.is_ok() ? bufToMat(fit.covb.as_ref(), p, p, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
        st.field("se") = fitRes.is_ok() ? bufToCol(fit.se.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
        st.field("coeffcorr") = fitRes.is_ok() ? bufToMat(fit.coeffcorr.as_ref(), p, p, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
        st.field("t") = fitRes.is_ok() ? bufToCol(fit.t_stat.as_ref(), mr) : Value::matrix(p, 1u, ValueType::DOUBLE, mr);
        st.field("resid") = fitRes.is_ok() ? bufToCol(fit.resid.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        st.field("wts") = fitRes.is_ok() ? bufToCol(fit.wts.as_ref(), mr) : Value::matrix(n, 1u, ValueType::DOUBLE, mr);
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
            if (link.hasField("Inverse")) invHandle = link.field("Inverse");
            else if (link.hasField("inverse")) invHandle = link.field("inverse");
            else throw Error("glmval: custom link struct needs 'Inverse'", 0, 0, "glmval", "", "numkit:glmval:badLink");
        } else invHandle = link.cellAt(2u);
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
        if (optIdx + 3u < opts.size() && !opts[optIdx + 3u].isEmpty()) isconst = (lowerAscii(opts[optIdx + 3u].toString().as_ref()) == "on");
        if (optIdx + 4u < opts.size() && !opts[optIdx + 4u].isEmpty()) simultaneous = (opts[optIdx + 4u].toScalar() != 0.0);
    }

    if (wantBounds && (!haveStats || !statsVal.isStruct()))
        throw Error("glmval: STATS required for bounds", 0, 0, "glmval", "", "numkit:glmval:needSTATS");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value xWork = x;
    if (x.dims().rows() == 1u && x.dims().cols() > 1u && ((b.numel() == 2u && isconst) || (b.numel() == 1u && !isconst)))
        xWork = bufToCol(x.viewDouble(scratch), mr);
    const keel::usize rows = xWork.dims().rows(), cols = xWork.dims().cols();
    if (!nv.isScalar() && (nv.dims().cols() != 1u || nv.numel() != rows))
        throw Error("glmval: bad BinomialSize", 0, 0, "glmval", "", "numkit:glmval:wrongArgSizeBinomialSize");
    if (!offset.isScalar() && (offset.dims().cols() != 1u || offset.numel() != rows))
        throw Error("glmval: bad Offset", 0, 0, "glmval", "", "numkit:glmval:wrongArgSizeOffset");

    const bool scalarBeta = (b.numel() == 1u);
    const keel::usize wantCoef = isconst ? (cols + 1u) : cols;
    if (!scalarBeta && b.numel() != wantCoef)
        throw Error("glmval: length(beta) mismatch", 0, 0, "glmval", "", "numkit:glmval:shapeMismatch");

    const auto invLink = [&](keel::f64 eta) -> keel::f64 {
        if (useCustom) {
            Value etaVal = Value::scalar(eta, mr);
            return detail::invokeCallbackScalar(ctx, invHandle, {&etaVal, 1u}, "glmval", mr).toScalar();
        }
        switch (lk) {
        case stem::stats::GlmLink::Identity: return eta;
        case stem::stats::GlmLink::Logit: return 1.0 / (1.0 + keel::exp(-eta));
        case stem::stats::GlmLink::Log: return keel::exp(eta);
        case stem::stats::GlmLink::Reciprocal: return 1.0 / eta;
        case stem::stats::GlmLink::Probit: return 0.5 * keel::erfc(-eta / keel::sqrt(2.0));
        }
        return eta;
    };

    const auto bv = b.viewDouble(scratch), nvv = nv.viewDouble(scratch), offv = offset.viewDouble(scratch);
    const auto xm = xWork.viewMatDouble(scratch);
    auto nvAt = [&](keel::usize r) { return nv.isScalar() ? nvv[0] : nvv[r]; };
    auto offAt = [&](keel::usize r) { return offset.isScalar() ? offv[0] : offv[r]; };

    if (scalarBeta && !wantBounds) {
        Value out = Value::matrix(rows, wantCoef, ValueType::DOUBLE, mr);
        keel::Array<keel::usize> cellIdx(rows * wantCoef, scratch.allocator());
        keel::iota(cellIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(cellIdx.as_ref(), [&](keel::usize idx) {
            const keel::usize r = idx % rows, j = idx / rows;
            const keel::f64 xj = (isconst && j == 0u) ? 1.0 : xm.data()[r + (isconst ? j - 1u : j) * rows];
            out.doubleDataMut()[idx] = nvAt(r) * invLink(bv[0] * xj + offAt(r));
        });
        outs[0] = keel::move(out);
        return;
    }

    Value yhat = Value::matrix(rows, 1u, ValueType::DOUBLE, mr);
    keel::Array<keel::f64> etaVec(rows, 0.0, scratch.allocator());
    keel::Array<keel::usize> rowIdx(rows, scratch.allocator()), colIdx(cols, scratch.allocator());
    keel::iota(rowIdx.as_mut_ref(), keel::usize{0});
    keel::iota(colIdx.as_mut_ref(), keel::usize{0});
    const keel::usize coefOffset = isconst ? 1u : 0u;
    keel::for_each(rowIdx.as_ref(), [&](keel::usize r) {
        const keel::f64 base = (isconst ? bv[0] : 0.0) + offAt(r);
        const keel::f64 eta = keel::accumulate(colIdx.begin(), colIdx.end(), base, [&](keel::f64 a, keel::usize j) {
            return a + xm.data()[r + j * rows] * bv[j + coefOffset];
        });
        etaVec[r] = eta;
        yhat.doubleDataMut()[r] = nvAt(r) * invLink(eta);
    });
    outs[0] = yhat;
    if (!wantBounds) return;

    keel::Array<keel::f64> covMat(wantCoef * wantCoef, 0.0, scratch.allocator());
    if (statsVal.hasField("covb") && statsVal.field("covb").numel() == wantCoef * wantCoef) {
        keel::copy_n(statsVal.field("covb").viewDouble(scratch).data(), wantCoef * wantCoef, covMat.data());
    } else if (statsVal.hasField("se") && statsVal.field("se").numel() == wantCoef) {
        const auto se = statsVal.field("se").viewDouble(scratch);
        const bool hasCorr = statsVal.hasField("coeffcorr") && statsVal.field("coeffcorr").numel() == wantCoef * wantCoef;
        const auto corr = hasCorr ? statsVal.field("coeffcorr").viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
        keel::Array<keel::usize> mIdx(wantCoef * wantCoef, scratch.allocator());
        keel::iota(mIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(mIdx.as_ref(), [&](keel::usize idx) {
            const keel::usize j = idx % wantCoef, k = idx / wantCoef;
            covMat[idx] = se[j] * se[k] * (hasCorr ? corr[idx] : (j == k ? 1.0 : 0.0));
        });
    } else throw Error("glmval: STATS needs 'covb' or ('se' and 'coeffcorr')", 0, 0, "glmval", "", "numkit:glmval:needSTATS");

    const keel::f64 dfe = statsVal.hasField("dfe") ? statsVal.field("dfe").toScalar() : keel::Limits<keel::f64>::infinity();
    const bool estdisp = statsVal.hasField("estdisp") ? (statsVal.field("estdisp").toScalar() != 0.0) : keel::is_finite(dfe);
    const keel::f64 alpha = 1.0 - clev, pDf = keel::as<keel::f64>(wantCoef);
    const keel::f64 crit = !simultaneous
        ? ((estdisp && keel::is_finite(dfe)) ? stem::stats::t_inv(1.0 - alpha / 2.0, dfe) : stem::stats::norm_inv(1.0 - alpha / 2.0, 0.0, 1.0))
        : ((estdisp && keel::is_finite(dfe)) ? keel::sqrt(pDf * stem::stats::f_inv(1.0 - alpha, pDf, dfe)) : keel::sqrt(stem::stats::chi2_inv(1.0 - alpha, pDf)));

    Value dylo = Value::matrix(rows, 1u, ValueType::DOUBLE, mr), dyhi = Value::matrix(rows, 1u, ValueType::DOUBLE, mr);
    keel::Array<keel::f64> xr(wantCoef, 0.0, scratch.allocator());
    keel::Array<keel::usize> wIdx(wantCoef, scratch.allocator());
    keel::iota(wIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(rowIdx.as_ref(), [&](keel::usize r) {
        if (isconst) xr[0] = 1.0;
        keel::for_each(colIdx.as_ref(), [&](keel::usize j) { xr[j + coefOffset] = xm.data()[r + j * rows]; });
        const keel::f64 varEta = keel::accumulate(wIdx.begin(), wIdx.end(), 0.0, [&](keel::f64 acc, keel::usize j) {
            return acc + xr[j] * keel::accumulate(wIdx.begin(), wIdx.end(), 0.0, [&](keel::f64 s2, keel::usize k) {
                return s2 + covMat[j + k * wantCoef] * xr[k];
            });
        });
        const keel::f64 seEta = keel::sqrt(keel::max(0.0, varEta));
        const keel::f64 y1 = nvAt(r) * invLink(etaVec[r] - crit * seEta);
        const keel::f64 y2 = nvAt(r) * invLink(etaVec[r] + crit * seEta);
        const keel::f64 yh = yhat.doubleData()[r];
        dylo.doubleDataMut()[r] = yh - keel::min(y1, y2);
        dyhi.doubleDataMut()[r] = keel::max(y1, y2) - yh;
    });
    if (outs.size() > 1u) outs[1] = keel::move(dylo);
    if (outs.size() > 2u) outs[2] = keel::move(dyhi);
}

Value glmval(const Value &b, const Value &x, const Value &link, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::Allocator *mr)
{
    Value out; glmval(b, x, link, opts, ctx, {&out, 1u}, mr); return out;
}

// --- 6 & 7. lasso & lassoglm ---

void lasso(const Value &x, const Value &y, const Value &lambda, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runLassoCommon(x, y, lambda, opts, "lasso", outs, mr,
                   [](keel::MatRef<keel::f64> xm, keel::ArrayRef<keel::f64> yv, keel::ArrayRef<keel::f64> lv,
                      keel::f64 alpha, keel::MutMatRef<keel::f64> ob, keel::MutArrayRef<keel::f64> oi, keel::Allocator *a) {
        return stem::stats::lasso(xm, yv, lv, alpha, ob, oi, a);
    });
}

Value lasso(const Value &x, const Value &y, const Value &lambda, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; lasso(x, y, lambda, opts, {&out, 1u}, mr); return out;
}

void lassoglm(const Value &x, const Value &y, const Value &distr, const Value &lambda,
              keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!distr.isText()) throw Error("lassoglm: distr must be a string", 0, 0, "lassoglm", "", "numkit:lassoglm:badDistr");
    const keel::String ds = lowerAscii(distr.toString().as_ref());
    stem::stats::GlmFamily fam = stem::stats::GlmFamily::Normal;
    if (ds == "normal") fam = stem::stats::GlmFamily::Normal;
    else if (ds == "binomial") fam = stem::stats::GlmFamily::Binomial;
    else if (ds == "poisson") fam = stem::stats::GlmFamily::Poisson;
    else throw Error(keel::format("lassoglm: unsupported distribution '{}'", ds), 0, 0, "lassoglm", "", "numkit:lassoglm:badDistr");

    runLassoCommon(x, y, lambda, opts, "lassoglm", outs, mr,
                   [&](keel::MatRef<keel::f64> xm, keel::ArrayRef<keel::f64> yv, keel::ArrayRef<keel::f64> lv,
                       keel::f64 alpha, keel::MutMatRef<keel::f64> ob, keel::MutArrayRef<keel::f64> oi, keel::Allocator *a) {
        return stem::stats::lassoglm(xm, yv, fam, lv, alpha, ob, oi, a);
    });
}

Value lassoglm(const Value &x, const Value &y, const Value &distr, const Value &lambda,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; lassoglm(x, y, distr, lambda, opts, {&out, 1u}, mr); return out;
}

// --- 8 & 9. lscov & ridge ---

void lscov(const Value &a, const Value &b, const Value &v, const Value & /*alg*/,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "lscov");
    requireRealData(a, "lscov", "A", 1);
    requireRealData(b, "lscov", "b", 2);
    const keel::usize n = a.dims().rows(), p = a.dims().cols();
    if (b.numel() != n) throw Error("lscov: length(b) mismatch", 0, 0, "lscov", "", "numkit:lscov:shapeMismatch");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto am = a.viewMatDouble(scratch);
    const auto bv = b.viewDouble(scratch);
    Value xOut = Value::matrix(p, 1u, ValueType::DOUBLE, mr), stdxOut = Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    Value sOut = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::MutArrayRef<keel::f64> xr(xOut.doubleDataMut(), p), sr(stdxOut.doubleDataMut(), p);
    keel::MutMatRef<keel::f64> sMat(keel::MutArrayRef<keel::f64>(sOut.doubleDataMut(), p * p), p, p);

    keel::Result<keel::f64> res(0.0);
    if (v.isUnset() || v.isEmpty()) res = stem::stats::lscov(am, bv, xr, sr, sMat, scratch.allocator());
    else {
        requireRealData(v, "lscov", "V", 3);
        if (v.dims().rows() == n && v.dims().cols() == n) res = stem::stats::lscov(am, bv, v.viewMatDouble(scratch), xr, sr, sMat, scratch.allocator());
        else if (v.numel() == n) res = stem::stats::lscov(am, bv, v.viewDouble(scratch), xr, sr, sMat, scratch.allocator());
        else throw Error("lscov: V shape mismatch", 0, 0, "lscov", "", "numkit:lscov:shapeMismatch");
    }
    if (!res) throw Error(keel::format("lscov: {}", keel::error_message(res.error())), 0, 0, "lscov", "", "numkit:lscov:failed");
    outs[0] = keel::move(xOut);
    if (outs.size() > 1u) outs[1] = keel::move(stdxOut);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.value(), mr);
    if (outs.size() > 3u) outs[3] = keel::move(sOut);
}

Value lscov(const Value &a, const Value &b, const Value &v, const Value &alg, keel::Allocator *mr)
{
    Value out; lscov(a, b, v, alg, {&out, 1u}, mr); return out;
}

Value ridge(const Value &y, const Value &x, const Value &kVec, const Value &scaledVal, keel::Allocator *mr)
{
    bool scaled = true;
    if (!scaledVal.isUnset() && !scaledVal.isEmpty()) {
        requireRealData(scaledVal, "ridge", "scaled", 4);
        const keel::f64 f = scaledVal.toScalar();
        if (f == 0.0) scaled = false;
        else if (f != 1.0) throw Error("ridge: scaling flag must be 0 or 1", 0, 0, "ridge", "", "numkit:ridge:badScalingFlag");
    }
    requireRealData(y, "ridge", "y", 1); requireRealData(x, "ridge", "X", 2); requireRealData(kVec, "ridge", "k", 3);
    if (x.dims().ndim() != 2u) throw Error("ridge: X must be matrix", 0, 0, "ridge", "", "numkit:ridge:invalidData");
    const keel::usize n = x.dims().rows(), p = x.dims().cols();
    if (y.dims().ndim() != 2u || y.dims().rows() != n) throw Error("ridge: rows mismatch", 0, 0, "ridge", "", "numkit:ridge:inputSizeMismatch");
    if (y.dims().cols() != 1u) throw Error("ridge: y must be column", 0, 0, "ridge", "", "numkit:ridge:invalidData");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yClean(scratch.allocator()), xClean(scratch.allocator());
    const keel::Error fErr = stem::stats::filter_nan_rows(y.viewDouble(scratch), x.viewMatDouble(scratch), yClean, xClean, scratch.allocator());
    if (!fErr.is_ok() || yClean.empty()) throw Error("ridge: no valid observations", 0, 0, "ridge", "", "numkit:ridge:notEnoughObs");

    const keel::usize m = yClean.size(), kLen = kVec.numel(), outRows = scaled ? p : (p + 1u);
    Value bOut = Value::matrix(outRows, kLen, ValueType::DOUBLE, mr);
    const keel::Error rErr = stem::stats::ridge(
        keel::MatRef<keel::f64>(xClean.as_ref(), m, p), yClean.as_ref(), kVec.viewDouble(scratch), scaled,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bOut.doubleDataMut(), outRows * kLen), outRows, kLen),
        scratch.allocator());
    if (!rErr.is_ok()) throw Error(keel::format("ridge: {}", keel::error_message(rErr)), 0, 0, "ridge", "", "numkit:ridge:failed");
    return bOut;
}

// --- 10 & 11. fitlm & predict ---

Value fitlm(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::Allocator *alloc = mr ? mr : keel::default_allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yVec(alloc), xBuf(alloc);
    keel::Array<keel::String> predNames(alloc);
    keel::usize n = 0u, p = 0u;

    if (const TablePayload *tp = tablePayloadConst(x)) {
        n = tp->nrows;
        keel::i32 respIdx = keel::as<keel::i32>(tp->width()) - 1;
        keel::Array<keel::i32> pIdx(alloc);
        if (!opts.empty() && opts[0].isText()) {
            const keel::String f = opts[0].toString();
            const keel::usize tilde = f.find('~');
            if (tilde != keel::kInvalidIndex) {
                const keel::i32 ri = tp->findVar(trimAscii(f.substr(0u, tilde)));
                if (ri >= 0) respIdx = ri;
                parseFormulaRhsRec(f.substr(tilde + 1u), 0u, tp, pIdx);
            }
        }
        if (pIdx.empty()) {
            keel::Array<keel::usize> colIdx(tp->width(), scratch.allocator());
            keel::iota(colIdx.as_mut_ref(), keel::usize{0});
            keel::for_each(colIdx.as_ref(), [&](keel::usize j) {
                if (keel::as<keel::i32>(j) != respIdx && tp->cols[j].isNumeric()) pIdx.push_back(keel::as<keel::i32>(j));
            });
        }
        yVec.assign(n, 0.0);
        if (respIdx >= 0 && keel::as<keel::usize>(respIdx) < tp->width()) {
            const auto yCol = tp->cols[keel::as<keel::usize>(respIdx)].viewDouble(scratch);
            keel::copy_n(yCol.data(), keel::min(n, yCol.size()), yVec.data());
        }
        p = pIdx.size();
        xBuf.assign(n * p, 0.0);
        keel::Array<keel::usize> pjIdx(p, scratch.allocator());
        keel::iota(pjIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(pjIdx.as_ref(), [&](keel::usize j) {
            const keel::usize ci = keel::as<keel::usize>(pIdx[j]);
            predNames.push_back(tp->varNames[ci].clone(alloc));
            const auto xc = tp->cols[ci].viewDouble(scratch);
            keel::copy_n(xc.data(), keel::min(n, xc.size()), xBuf.data() + j * n);
        });
    } else {
        if (opts.empty()) throw Error("fitlm: matrix X requires y", 0, 0, "fitlm", "", "numkit:fitlm:nargin");
        requireRealData(x, "fitlm", "X", 1); requireRealData(opts[0], "fitlm", "y", 2);
        n = x.dims().rows(); p = x.dims().cols();
        if (opts[0].numel() != n) throw Error("fitlm: rows(X) must match length(y)", 0, 0, "fitlm", "", "numkit:fitlm:sizeMismatch");
        yVec.assign(opts[0].viewDouble(scratch));
        const auto xm = x.viewMatDouble(scratch);
        xBuf.assign(keel::ArrayRef<keel::f64>(xm.data(), xm.size()));
        keel::Array<keel::usize> pjIdx(p, scratch.allocator());
        keel::iota(pjIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(pjIdx.as_ref(), [&](keel::usize j) { predNames.push_back(keel::format("x{}", j + 1u)); });
    }

    if (n == 0u || n <= p + 1u) throw Error("fitlm: insufficient observations", 0, 0, "fitlm", "", "numkit:fitlm:noDOF");
    const auto res = stem::stats::fitlm_ols(keel::MatRef<keel::f64>(xBuf.as_ref(), n, p), yVec.as_ref(), scratch.allocator());
    if (!res) throw Error(keel::format("fitlm: {}", keel::error_message(res.error())), 0, 0, "fitlm", "", "numkit:fitlm:singular");
    const auto &f = res.value();

    Value coefs = Value::structure(mr);
    coefs.field("Estimate") = bufToCol(f.beta.as_ref(), mr);
    coefs.field("SE") = bufToCol(f.se.as_ref(), mr);
    coefs.field("tStat") = bufToCol(f.tstat.as_ref(), mr);
    coefs.field("pValue") = bufToCol(f.pval.as_ref(), mr);
    Value rsq = Value::structure(mr);
    rsq.field("Ordinary") = Value::scalar(f.r2_ord, mr);
    rsq.field("Adjusted") = Value::scalar(f.r2_adj, mr);
    Value resStruct = Value::structure(mr);
    resStruct.field("Raw") = bufToCol(f.resid.as_ref(), mr);
    Value pNamesCell = Value::cell(1u, p, mr);
    keel::Array<keel::usize> pIdx(p, scratch.allocator());
    keel::iota(pIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(pIdx.as_ref(), [&](keel::usize j) { pNamesCell.cellAt(j) = Value::fromString(predNames[j], mr); });

    Value mdl = Value::structure(mr);
    mdl.field("Coefficients") = keel::move(coefs);
    mdl.field("Rsquared") = keel::move(rsq);
    mdl.field("Fitted") = bufToCol(f.fitted.as_ref(), mr);
    mdl.field("Residuals") = keel::move(resStruct);
    mdl.field("MSE") = Value::scalar(f.mse, mr);
    mdl.field("RMSE") = Value::scalar(keel::sqrt(keel::max(0.0, f.mse)), mr);
    mdl.field("DFE") = Value::scalar(f.dfe, mr);
    mdl.field("NumObservations") = Value::scalar(keel::as<keel::f64>(n), mr);
    mdl.field("PredictorNames") = keel::move(pNamesCell);
    return mdl;
}

Value predict(const Value &mdl, const Value &xnew, const Value & /*opt3*/, const Value & /*opt4*/,
              const Value & /*opt5*/, const Value & /*opt6*/, keel::Allocator *mr)
{
    if (!mdl.isStruct() || !mdl.hasField("Coefficients"))
        throw Error("predict: first argument must be a fitted model", 0, 0, "predict", "", "numkit:predict:invalidModel");
    const Value &coefs = mdl.field("Coefficients");
    if (!coefs.isStruct() || !coefs.hasField("Estimate") || !coefs.field("Estimate").isNumeric())
        throw Error("predict: invalid model Coefficients", 0, 0, "predict", "", "numkit:predict:invalidModel");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = coefs.field("Estimate").viewDouble(scratch);
    const keel::usize k = bv.size(), p = (k > 0u) ? (k - 1u) : 0u;
    const keel::f64 b0 = (k > 0u) ? bv[0] : 0.0;

    if (const TablePayload *tp = tablePayloadConst(xnew)) {
        const keel::usize m = tp->nrows;
        Value ypred = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
        keel::fill_n(ypred.doubleDataMut(), m, b0);
        const Value *pNames = mdl.hasField("PredictorNames") ? &mdl.field("PredictorNames") : nullptr;
        keel::Array<keel::usize> jIdx(p, scratch.allocator()), rIdx(m, scratch.allocator());
        keel::iota(jIdx.as_mut_ref(), keel::usize{0});
        keel::iota(rIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(jIdx.as_ref(), [&](keel::usize j) {
            keel::i32 colIdx = -1;
            if (pNames != nullptr && pNames->isCell() && j < pNames->numel()) colIdx = tp->findVar(pNames->cellAt(j).toString());
            if (colIdx < 0 && j < tp->width()) colIdx = keel::as<keel::i32>(j);
            if (colIdx >= 0 && keel::as<keel::usize>(colIdx) < tp->width()) {
                const auto col = tp->cols[keel::as<keel::usize>(colIdx)].viewDouble(scratch);
                const keel::f64 bj = bv[j + 1u];
                keel::for_each(rIdx.as_ref(), [&](keel::usize i) {
                    if (i < col.size()) ypred.doubleDataMut()[i] += bj * col[i];
                });
            }
        });
        return ypred;
    }

    if (!xnew.isNumeric()) throw Error("predict: Xnew must be numeric or table", 0, 0, "predict", "", "numkit:predict:invalidX");
    if (p <= 1u && (xnew.dims().rows() == 1u || xnew.dims().cols() == 1u)) {
        const auto xv = xnew.viewDouble(scratch);
        Value ypred = Value::matrix(xnew.dims().rows(), xnew.dims().cols(), ValueType::DOUBLE, mr);
        const keel::f64 b1 = (p == 1u) ? bv[1] : 0.0;
        keel::transform(xv, [&](keel::f64 v) { return b0 + b1 * v; },
                        keel::MutArrayRef<keel::f64>(ypred.doubleDataMut(), xv.size()));
        return ypred;
    }
    const keel::usize m = xnew.dims().rows();
    if (xnew.dims().cols() != p) throw Error("predict: column count mismatch", 0, 0, "predict", "", "numkit:predict:sizeMismatch");
    Value ypred = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
    stem::stats::predict_linear_batch(xnew.viewMatDouble(scratch), bv, keel::MutArrayRef<keel::f64>(ypred.doubleDataMut(), m));
    return ypred;
}

} // namespace numkit::stats
