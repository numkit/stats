// src/regress.cpp — Linear, robust, generalized, regularized & table regression.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/table_payload.hpp>
#include <numkit/value/cell_ops.hpp>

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

void requireRealData(const Value &v, keel::StringRef fnName, keel::StringRef argName, keel::usize pos)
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
            coerce::viewMatDouble(x, scratch), coerce::viewDouble(y, scratch), alpha,
            keel::MutArrayRef<keel::f64>(bOut.dataMut<keel::f64>(), p),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bintOut.dataMut<keel::f64>(), p * 2u), p, 2u),
            keel::MutArrayRef<keel::f64>(rOut.dataMut<keel::f64>(), n),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(rintOut.dataMut<keel::f64>(), n * 2u), n, 2u),
            scratch.allocator());
        if (!res) throw Error(keel::format("regress: {}", keel::error_message(res.error())), 0, 0, "regress", "", "numkit:regress:failed");
        const auto &rs = res.value();
        stOut.dataMut<keel::f64>()[0] = rs.r2; stOut.dataMut<keel::f64>()[1] = rs.f;
        stOut.dataMut<keel::f64>()[2] = rs.p_f; stOut.dataMut<keel::f64>()[3] = rs.sigma2;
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
    const auto xm = coerce::viewMatDouble(x, scratch);
    const auto yv = coerce::viewDouble(y, scratch);
    keel::Array<keel::f64> xAugBuf(scratch.allocator());
    keel::MatRef<keel::f64> xMat = xm;
    if (addConst) {
        xAugBuf.resize(n * p);
        stem::stats::prepend_ones_col(xm, xAugBuf.as_mut_ref());
        xMat = keel::MatRef<keel::f64>(xAugBuf.as_ref(), n, p);
    }
    const auto fitRes = stem::stats::robustfit_ex(xMat, yv, wt, tune, scratch.allocator());
    if (!fitRes)
        throw Error(keel::format("robustfit: {}", keel::error_message(fitRes.error())),
                    0, 0, "robustfit", "", "numkit:robustfit:failed");
    const auto &rf = fitRes.value();
    outs[0] = bufToCol(rf.beta.as_ref(), mr);
    if (outs.size() > 1u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "ols_s") = Value::scalar(rf.ols_s, mr);
        structs::fieldMut(st, "robust_s") = Value::scalar(rf.robust_s, mr);
        structs::fieldMut(st, "mad_s") = Value::scalar(rf.mad_s, mr);
        structs::fieldMut(st, "s") = Value::scalar(rf.s, mr);
        structs::fieldMut(st, "resid") = bufToCol(rf.resid.as_ref(), mr);
        structs::fieldMut(st, "rstud") = bufToCol(rf.rstud.as_ref(), mr);
        structs::fieldMut(st, "se") = bufToCol(rf.se.as_ref(), mr);
        structs::fieldMut(st, "covb") = bufToMat(rf.covb.as_ref(), p, p, mr);
        structs::fieldMut(st, "coeffcorr") = bufToMat(rf.coeffcorr.as_ref(), p, p, mr);
        structs::fieldMut(st, "t") = bufToCol(rf.t.as_ref(), mr);
        structs::fieldMut(st, "p") = bufToCol(rf.p.as_ref(), mr);
        structs::fieldMut(st, "w") = bufToCol(rf.w.as_ref(), mr);
        structs::fieldMut(st, "Qy") = bufToCol(rf.qy.as_ref(), mr);
        structs::fieldMut(st, "R") = bufToMat(rf.r_mat.as_ref(), p, p, mr);
        structs::fieldMut(st, "dfe") = Value::scalar(rf.dfe, mr);
        structs::fieldMut(st, "h") = bufToCol(rf.h.as_ref(), mr);
        structs::fieldMut(st, "Rtol") = Value::scalar(rf.rtol, mr);
        outs[1] = keel::move(st);
    }
}

Value robustfit(const Value &x, const Value &y, const Value &wfun, const Value &tune,
                const Value &addConstVal, const Value &opt6, const Value &opt7, keel::Allocator *mr)
{
    Value out; robustfit(x, y, wfun, tune, addConstVal, opt6, opt7, {&out, 1u}, mr); return out;
}

void robustcov(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "robustcov");
    requireRealData(x, "robustcov", "X", 1);
    const keel::usize n = x.dims().rows(), d = x.dims().cols();
    if (n <= d + 1u) throw Error("robustcov: need n > d + 1", 0, 0, "robustcov", "", "numkit:robustcov:noDOF");

    stem::stats::RobustCovOptions rOpts;
    using stem::stats::RobustCovMethod;
    using stem::stats::RobustCovStart;
    static constexpr argcheck::EnumChoice<RobustCovMethod> kMethods[] = {
        {"fmcd", RobustCovMethod::Fmcd},
        {"ogk", RobustCovMethod::Ogk},
        {"olivehawkins", RobustCovMethod::OliveHawkins},
    };
    static constexpr argcheck::EnumChoice<RobustCovStart> kStarts[] = {
        {"classical", RobustCovStart::Classical},
        {"medianball", RobustCovStart::MedianBall},
        {"elemental", RobustCovStart::Elemental},
    };
    if (!opts.empty()) {
        Value ignoredOpt1, ignoredOpt2, ignoredOpt3;
        argcheck::ArgParser ap(opts, "robustcov", 2);
        ap.parse(
            argcheck::optEnum(rOpts.method, "Method", kMethods),
            argcheck::optEnum(rOpts.start, "StartMethod", kStarts),
            argcheck::optSize(rOpts.num_ogk_iter, "NumOGKIterations"),
            argcheck::optReal(rOpts.outlier_fraction, "OutlierFraction"),
            argcheck::optValue(ignoredOpt1, "ReweightingMethod"),
            argcheck::optValue(ignoredOpt2, "NumTrials"),
            argcheck::optValue(ignoredOpt3, "BiasCorrection")
        );
    }

    Value sigma = Value::matrix(d, d, ValueType::DOUBLE, mr);
    Value muV = Value::matrix(1u, d, ValueType::DOUBLE, mr);
    Value mahV = (outs.size() > 2u) ? Value::matrix(n, 1u, ValueType::DOUBLE, mr) : Value();
    Value outV = (outs.size() > 3u) ? Value::matrix(n, 1u, ValueType::LOGICAL, mr) : Value();
    if (d > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::MutArrayRef<keel::f64> mahRef = (outs.size() > 2u)
            ? keel::MutArrayRef<keel::f64>(mahV.dataMut<keel::f64>(), n) : keel::MutArrayRef<keel::f64>{};
        keel::MutArrayRef<keel::u8> outRef = (outs.size() > 3u)
            ? keel::MutArrayRef<keel::u8>(outV.logicalSpanMut().data(), n) : keel::MutArrayRef<keel::u8>{};
        const keel::Error err = stem::stats::robustcov_ex(
            coerce::viewMatDouble(x, scratch), rOpts,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(sigma.dataMut<keel::f64>(), d * d), d, d),
            keel::MutArrayRef<keel::f64>(muV.dataMut<keel::f64>(), d), mahRef, outRef, scratch.allocator());
        if (!err.is_ok())
            throw Error(keel::format("robustcov: {}", keel::error_message(err)),
                        0, 0, "robustcov", "", "numkit:robustcov:failed");
    }
    outs[0] = keel::move(sigma);
    if (outs.size() > 1u) outs[1] = keel::move(muV);
    if (outs.size() > 2u) outs[2] = keel::move(mahV);
    if (outs.size() > 3u) outs[3] = keel::move(outV);
}

Value robustcov(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out; robustcov(x, opts, {&out, 1u}, mr); return out;
}

// --- 4 & 5. lscov & ridge ---

void lscov(const Value &a, const Value &b, const Value &v, const Value & /*alg*/,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "lscov");
    requireRealData(a, "lscov", "A", 1);
    requireRealData(b, "lscov", "b", 2);
    const keel::usize n = a.dims().rows(), p = a.dims().cols();
    if (b.numel() != n) throw Error("lscov: length(b) mismatch", 0, 0, "lscov", "", "numkit:lscov:shapeMismatch");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto am = coerce::viewMatDouble(a, scratch);
    const auto bv = coerce::viewDouble(b, scratch);
    Value xOut = Value::matrix(p, 1u, ValueType::DOUBLE, mr), stdxOut = Value::matrix(p, 1u, ValueType::DOUBLE, mr);
    Value sOut = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::MutArrayRef<keel::f64> xr(xOut.dataMut<keel::f64>(), p), sr(stdxOut.dataMut<keel::f64>(), p);
    keel::MutMatRef<keel::f64> sMat(keel::MutArrayRef<keel::f64>(sOut.dataMut<keel::f64>(), p * p), p, p);

    keel::Result<keel::f64> res(0.0);
    if (v.isUnset() || v.isEmpty()) res = stem::stats::lscov(am, bv, xr, sr, sMat, scratch.allocator());
    else {
        requireRealData(v, "lscov", "V", 3);
        if (v.dims().rows() == n && v.dims().cols() == n) res = stem::stats::lscov(am, bv, coerce::viewMatDouble(v, scratch), xr, sr, sMat, scratch.allocator());
        else if (v.numel() == n) res = stem::stats::lscov(am, bv, coerce::viewDouble(v, scratch), xr, sr, sMat, scratch.allocator());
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
    const keel::Error fErr = stem::stats::filter_nan_rows(coerce::viewDouble(y, scratch), coerce::viewMatDouble(x, scratch), yClean, xClean, scratch.allocator());
    if (!fErr.is_ok() || yClean.empty()) throw Error("ridge: no valid observations", 0, 0, "ridge", "", "numkit:ridge:notEnoughObs");

    const keel::usize m = yClean.size(), kLen = kVec.numel(), outRows = scaled ? p : (p + 1u);
    Value bOut = Value::matrix(outRows, kLen, ValueType::DOUBLE, mr);
    const keel::Error rErr = stem::stats::ridge(
        keel::MatRef<keel::f64>(xClean.as_ref(), m, p), yClean.as_ref(), coerce::viewDouble(kVec, scratch), scaled,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bOut.dataMut<keel::f64>(), outRows * kLen), outRows, kLen),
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
            const auto yCol = coerce::viewDouble(tp->cols[keel::as<keel::usize>(respIdx)], scratch);
            keel::copy_n(yCol.data(), keel::min(n, yCol.size()), yVec.data());
        }
        p = pIdx.size();
        xBuf.assign(n * p, 0.0);
        keel::Array<keel::usize> pjIdx(p, scratch.allocator());
        keel::iota(pjIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(pjIdx.as_ref(), [&](keel::usize j) {
            const keel::usize ci = keel::as<keel::usize>(pIdx[j]);
            predNames.push_back(tp->varNames[ci].clone(alloc));
            const auto xc = coerce::viewDouble(tp->cols[ci], scratch);
            keel::copy_n(xc.data(), keel::min(n, xc.size()), xBuf.data() + j * n);
        });
    } else {
        if (opts.empty()) throw Error("fitlm: matrix X requires y", 0, 0, "fitlm", "", "numkit:fitlm:nargin");
        requireRealData(x, "fitlm", "X", 1); requireRealData(opts[0], "fitlm", "y", 2);
        n = x.dims().rows(); p = x.dims().cols();
        if (opts[0].numel() != n) throw Error("fitlm: rows(X) must match length(y)", 0, 0, "fitlm", "", "numkit:fitlm:sizeMismatch");
        yVec.assign(coerce::viewDouble(opts[0], scratch));
        const auto xm = coerce::viewMatDouble(x, scratch);
        xBuf.assign(keel::ArrayRef<keel::f64>(xm.data(), xm.size()));
        keel::Array<keel::usize> pjIdx(p, scratch.allocator());
        keel::iota(pjIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(pjIdx.as_ref(), [&](keel::usize j) { predNames.push_back(keel::format("x{}", j + 1u)); });
    }

    if (n == 0u || n <= p + 1u) throw Error("fitlm: insufficient observations", 0, 0, "fitlm", "", "numkit:fitlm:noDOF");
    const auto res = stem::stats::fitlm_ols(keel::MatRef<keel::f64>(xBuf.as_ref(), n, p), yVec.as_ref(), scratch.allocator());
    if (!res) throw Error(keel::format("fitlm: {}", keel::error_message(res.error())), 0, 0, "fitlm", "", "numkit:fitlm:singular");
    const auto &f = res.value();

    Value coefs = structs::create(mr);
    structs::fieldMut(coefs, "Estimate") = bufToCol(f.beta.as_ref(), mr);
    structs::fieldMut(coefs, "SE") = bufToCol(f.se.as_ref(), mr);
    structs::fieldMut(coefs, "tStat") = bufToCol(f.tstat.as_ref(), mr);
    structs::fieldMut(coefs, "pValue") = bufToCol(f.pval.as_ref(), mr);
    Value rsq = structs::create(mr);
    structs::fieldMut(rsq, "Ordinary") = Value::scalar(f.r2_ord, mr);
    structs::fieldMut(rsq, "Adjusted") = Value::scalar(f.r2_adj, mr);
    Value resStruct = structs::create(mr);
    structs::fieldMut(resStruct, "Raw") = bufToCol(f.resid.as_ref(), mr);
    Value pNamesCell = cells::create(1u, p, mr);
    keel::Array<keel::usize> pIdx(p, scratch.allocator());
    keel::iota(pIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(pIdx.as_ref(), [&](keel::usize j) { cells::atMut(pNamesCell, j) = Value::fromString(predNames[j], mr); });

    Value mdl = structs::create(mr);
    structs::fieldMut(mdl, "Coefficients") = keel::move(coefs);
    structs::fieldMut(mdl, "Rsquared") = keel::move(rsq);
    structs::fieldMut(mdl, "Fitted") = bufToCol(f.fitted.as_ref(), mr);
    structs::fieldMut(mdl, "Residuals") = keel::move(resStruct);
    structs::fieldMut(mdl, "MSE") = Value::scalar(f.mse, mr);
    structs::fieldMut(mdl, "RMSE") = Value::scalar(keel::sqrt(keel::max(0.0, f.mse)), mr);
    structs::fieldMut(mdl, "DFE") = Value::scalar(f.dfe, mr);
    structs::fieldMut(mdl, "NumObservations") = Value::scalar(keel::as<keel::f64>(n), mr);
    structs::fieldMut(mdl, "PredictorNames") = keel::move(pNamesCell);
    return mdl;
}

Value predict(const Value &mdl, const Value &xnew, const Value & /*opt3*/, const Value & /*opt4*/,
              const Value & /*opt5*/, const Value & /*opt6*/, keel::Allocator *mr)
{
    if (!mdl.isStruct() || !structs::hasField(mdl, "Coefficients"))
        throw Error("predict: first argument must be a fitted model", 0, 0, "predict", "", "numkit:predict:invalidModel");
    const Value &coefs = structs::field(mdl, "Coefficients");
    if (!coefs.isStruct() || !structs::hasField(coefs, "Estimate") || !structs::field(coefs, "Estimate").isNumeric())
        throw Error("predict: invalid model Coefficients", 0, 0, "predict", "", "numkit:predict:invalidModel");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = coerce::viewDouble(structs::field(coefs, "Estimate"), scratch);
    const keel::usize k = bv.size(), p = (k > 0u) ? (k - 1u) : 0u;
    const keel::f64 b0 = (k > 0u) ? bv[0] : 0.0;

    if (const TablePayload *tp = tablePayloadConst(xnew)) {
        const keel::usize m = tp->nrows;
        Value ypred = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
        keel::fill_n(ypred.dataMut<keel::f64>(), m, b0);
        const Value *pNames = structs::hasField(mdl, "PredictorNames") ? &structs::field(mdl, "PredictorNames") : nullptr;
        keel::Array<keel::usize> jIdx(p, scratch.allocator()), rIdx(m, scratch.allocator());
        keel::iota(jIdx.as_mut_ref(), keel::usize{0});
        keel::iota(rIdx.as_mut_ref(), keel::usize{0});
        keel::for_each(jIdx.as_ref(), [&](keel::usize j) {
            keel::i32 colIdx = -1;
            if (pNames != nullptr && pNames->isCell() && j < pNames->numel()) colIdx = tp->findVar(cells::at(*pNames, j).toString());
            if (colIdx < 0 && j < tp->width()) colIdx = keel::as<keel::i32>(j);
            if (colIdx >= 0 && keel::as<keel::usize>(colIdx) < tp->width()) {
                const auto col = coerce::viewDouble(tp->cols[keel::as<keel::usize>(colIdx)], scratch);
                const keel::f64 bj = bv[j + 1u];
                keel::for_each(rIdx.as_ref(), [&](keel::usize i) {
                    if (i < col.size()) ypred.dataMut<keel::f64>()[i] += bj * col[i];
                });
            }
        });
        return ypred;
    }

    if (!xnew.isNumeric()) throw Error("predict: Xnew must be numeric or table", 0, 0, "predict", "", "numkit:predict:invalidX");
    if (p <= 1u && (xnew.dims().rows() == 1u || xnew.dims().cols() == 1u)) {
        const auto xv = coerce::viewDouble(xnew, scratch);
        Value ypred = Value::matrix(xnew.dims().rows(), xnew.dims().cols(), ValueType::DOUBLE, mr);
        const keel::f64 b1 = (p == 1u) ? bv[1] : 0.0;
        keel::transform(xv, [&](keel::f64 v) { return b0 + b1 * v; },
                        keel::MutArrayRef<keel::f64>(ypred.dataMut<keel::f64>(), xv.size()));
        return ypred;
    }
    const keel::usize m = xnew.dims().rows();
    if (xnew.dims().cols() != p) throw Error("predict: column count mismatch", 0, 0, "predict", "", "numkit:predict:sizeMismatch");
    Value ypred = Value::matrix(m, 1u, ValueType::DOUBLE, mr);
    stem::stats::predict_linear_batch(coerce::viewMatDouble(xnew, scratch), bv, keel::MutArrayRef<keel::f64>(ypred.dataMut<keel::f64>(), m));
    return ypred;
}

} // namespace numkit::stats
