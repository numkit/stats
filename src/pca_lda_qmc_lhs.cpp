// src/pca_lda_qmc_lhs.cpp
//
// Flat C++20 numkit::stats implementations for PCA, LDA, QMC, and LHS:
//   pca, pcacov, pcares, classify, haltonset, net, scramble, lhsdesign, lhsnorm.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/stats.h>

#include <numkit/value/value_factory.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "stats_internal.hpp"

namespace numkit::stats {

namespace {

void checkPcaShape(const Value &x, keel::StringRef fn)
{
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();
    if (n < 2u || d < 1u) {
        throw Error(keel::format("{}: need at least 2 rows and 1 column", fn),
                    0, 0, fn, "", "numkit:pca:size");
    }
}

stem::stats::DiscrimType parseDiscrimType(const Value &type)
{
    if (type.isUnset() || type.isEmpty())
        return stem::stats::DiscrimType::Linear;
    if (!argcheck::isTextScalar(type)) {
        throw Error("classify: unsupported type (linear|diaglinear|quadratic|diagquadratic|mahalanobis)",
                    0, 0, "classify", "", "numkit:classify:type");
    }
    const keel::StringRef sr = type.asStringRef();
    if (sr.equals_ignore_ascii_case("linear"))        return stem::stats::DiscrimType::Linear;
    if (sr.equals_ignore_ascii_case("diaglinear"))    return stem::stats::DiscrimType::DiagLinear;
    if (sr.equals_ignore_ascii_case("quadratic"))     return stem::stats::DiscrimType::Quadratic;
    if (sr.equals_ignore_ascii_case("diagquadratic")) return stem::stats::DiscrimType::DiagQuadratic;
    if (sr.equals_ignore_ascii_case("mahalanobis"))   return stem::stats::DiscrimType::Mahalanobis;
    throw Error("classify: unsupported type (linear|diaglinear|quadratic|diagquadratic|mahalanobis)",
                0, 0, "classify", "", "numkit:classify:type");
}

} // namespace

// ── pca ──────────────────────────────────────────────────────────────────────

void pca(const Value &x, keel::ArrayRef<Value> opts,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 6, "pca");
    if (outs.empty()) return;
    checkPcaShape(x, "pca");
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> xv = coerce::viewMatDouble(x, scratch);

    bool centered = true;
    keel::usize numComp = 0u;
    keel::Array<keel::f64> varWts(scratch.allocator());

    static constexpr argcheck::EnumChoice<keel::i32> kAlgs[] = {{"svd", 0}, {"eig", 1}, {"als", 2}};
    keel::i32 algChoice = 0;
    argcheck::ArgParser ap(opts, "pca", 2u);
    ap.unknownTag("badOption");
    ap.parse(
        argcheck::optCustom("Algorithm", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            argcheck::detail::applyEnumChoice(algChoice, kAlgs, v, argPos, "Algorithm", fn, "badAlgorithm", false);
        }),
        argcheck::optCustom("NumComponents", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            const keel::i32 k = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(v, argPos, "NumComponents", fn), argPos, "NumComponents", fn);
            if (keel::as<keel::usize>(k) > d)
                throw Error("pca: NumComponents must not exceed number of variables",
                            0, 0, "pca", "", "numkit:pca:badNumComponents");
            numComp = keel::as<keel::usize>(k);
        }),
        argcheck::optCustom("Centered", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            const keel::f64 cv = argcheck::expectedReal(v, argPos, "Centered", fn);
            centered = (cv != 0.0);
        }),
        argcheck::optCustom("VariableWeights", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            if (v.isText()) {
                const keel::StringRef sr = v.asStringRef();
                if (!sr.equals_ignore_ascii_case("variance"))
                    throw Error("pca: VariableWeights string must be 'variance'",
                                0, 0, "pca", "", "numkit:pca:badVarWeights");
                varWts.resize(d);
                detail::eachIndex(d, scratch.allocator(), [&](keel::usize c) {
                    const keel::f64 s = stem::stats::stddev(xv.col(c), false);
                    varWts[c] = (s > 0.0) ? (1.0 / (s * s)) : 1.0;
                });
            } else {
                const auto wv = coerce::viewDouble(v, scratch);
                if (wv.size() != d)
                    throw Error("pca: VariableWeights vector length must match columns of X",
                                0, 0, "pca", "", "numkit:pca:badVarWeights");
                varWts.assign(wv);
                keel::for_each(varWts.as_ref(), [&](keel::f64 w) {
                    if (!keel::is_finite(w) || !(w > 0.0))
                        throw Error("pca: VariableWeights must be finite positive",
                                    argPos, 0, fn, "", "numkit:pca:badVarWeights");
                });
            }
        }),
        argcheck::optCustom("Economy", [&](const Value &, keel::i32, keel::StringRef) {}),
        argcheck::optCustom("Rows", [&](const Value &, keel::i32, keel::StringRef) {}),
        argcheck::optCustom("Weights", [&](const Value &, keel::i32, keel::StringRef) {})
    );

    const keel::usize kOut = (numComp > 0u && numComp < d) ? numComp : d;
    Value coeff = Value::matrix(d, kOut, ValueType::DOUBLE, mr);
    Value score;
    Value latent = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
    Value tsq;
    Value explained;
    Value mu;

    keel::MutMatRef<keel::f64> scoreRef{};
    if (outs.size() > 1u) {
        score = Value::matrix(n, kOut, ValueType::DOUBLE, mr);
        scoreRef = keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(score.dataMut<keel::f64>(), n * kOut), n, kOut);
    }
    keel::MutArrayRef<keel::f64> tsqRef{};
    if (outs.size() > 3u) {
        tsq = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        tsqRef = keel::MutArrayRef<keel::f64>(tsq.dataMut<keel::f64>(), n);
    }
    keel::MutArrayRef<keel::f64> explainedRef{};
    if (outs.size() > 4u) {
        explained = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
        explainedRef = keel::MutArrayRef<keel::f64>(explained.dataMut<keel::f64>(), d);
    }
    keel::MutArrayRef<keel::f64> muRef{};
    if (outs.size() > 5u) {
        mu = Value::matrix(1u, d, ValueType::DOUBLE, mr);
        muRef = keel::MutArrayRef<keel::f64>(mu.dataMut<keel::f64>(), d);
    }

    stem::stats::PcaOptions popts{};
    popts.centered = centered;
    popts.num_components = kOut;
    popts.var_weights = varWts.as_ref();
    keel::discard(stem::stats::pca_ex(
        xv, popts,
        keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(coeff.dataMut<keel::f64>(), d * kOut), d, kOut),
        scoreRef,
        keel::MutArrayRef<keel::f64>(latent.dataMut<keel::f64>(), d),
        tsqRef, explainedRef, muRef, scratch.allocator()));

    outs[0] = keel::move(coeff);
    if (outs.size() > 1u) outs[1] = keel::move(score);
    if (outs.size() > 2u) outs[2] = keel::move(latent);
    if (outs.size() > 3u) outs[3] = keel::move(tsq);
    if (outs.size() > 4u) outs[4] = keel::move(explained);
    if (outs.size() > 5u) outs[5] = keel::move(mu);
}

Value pca(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    pca(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── pcacov ───────────────────────────────────────────────────────────────────

void pcacov(const Value &v, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const keel::usize d = v.dims().rows();
    if (v.dims().cols() != d) {
        throw Error("pcacov: C must be square", 0, 0, "pcacov", "", "numkit:pcacov:size");
    }

    Value coeff = Value::matrix(d, d, ValueType::DOUBLE, mr);
    Value latent = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
    Value explained;
    keel::MutArrayRef<keel::f64> explainedRef{};
    if (outs.size() > 2u) {
        explained = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
        explainedRef = keel::MutArrayRef<keel::f64>(explained.dataMut<keel::f64>(), d);
    }

    if (d > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::stats::pcacov(
            coerce::viewMatDouble(v, scratch),
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(coeff.dataMut<keel::f64>(), d * d), d, d),
            keel::MutArrayRef<keel::f64>(latent.dataMut<keel::f64>(), d),
            explainedRef, scratch.allocator()));
    }

    outs[0] = keel::move(coeff);
    if (outs.size() > 1u) outs[1] = keel::move(latent);
    if (outs.size() > 2u) outs[2] = keel::move(explained);
}

Value pcacov(const Value &v, keel::Allocator *mr)
{
    Value out;
    pcacov(v, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── pcares ───────────────────────────────────────────────────────────────────

void pcares(const Value &x, const Value &ndim,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    checkPcaShape(x, "pcares");
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();
    const keel::i32 nd = argcheck::expectedInteger(
        argcheck::expectedReal(ndim, 2, "ndim", "pcares"), 2, "ndim", "pcares");
    if (nd < 0 || keel::as<keel::usize>(nd) > d) {
        throw Error("pcares: ndim must be in 0..D", 0, 0, "pcares", "", "numkit:pcares:badndim");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value res = Value::matrix(n, d, ValueType::DOUBLE, mr);
    Value recon = Value::matrix(n, d, ValueType::DOUBLE, mr);
    keel::discard(stem::stats::pcares(
        coerce::viewMatDouble(x, scratch), keel::as<keel::usize>(nd),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(res.dataMut<keel::f64>(), n * d), n, d),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(recon.dataMut<keel::f64>(), n * d), n, d),
        scratch.allocator()));

    outs[0] = keel::move(res);
    if (outs.size() > 1u) outs[1] = keel::move(recon);
}

Value pcares(const Value &x, const Value &ndim, keel::Allocator *mr)
{
    Value out;
    pcares(x, ndim, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── classify ─────────────────────────────────────────────────────────────────

void classify(const Value &sample, const Value &training, const Value &group,
              const Value &type, const Value &prior,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 5, "classify");
    if (outs.empty()) return;
    const keel::usize d = training.dims().cols();
    const keel::usize ntr = training.dims().rows();
    const keel::usize nsamp = sample.dims().rows();
    if (sample.dims().cols() != d) {
        throw Error("classify: sample and training must have the same number of columns",
                    0, 0, "classify", "", "numkit:classify:cols");
    }
    if (group.numel() != ntr) {
        throw Error("classify: group must have one entry per training row",
                    0, 0, "classify", "", "numkit:classify:group");
    }
    const stem::stats::DiscrimType dtype = parseDiscrimType(type);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> tv = coerce::viewMatDouble(training, scratch);
    const keel::ArrayRef<keel::f64> gv = coerce::viewDouble(group, scratch);
    const keel::MatRef<keel::f64> sv = coerce::viewMatDouble(sample, scratch);

    keel::Array<keel::f64> priorBuf(scratch.allocator());
    if (!prior.isUnset() && !prior.isEmpty()) {
        if (prior.isText()) {
            const keel::StringRef pr = prior.asStringRef();
            if (pr.equals_ignore_ascii_case("uniform")) {
                keel::Array<keel::f64> uniq(gv, scratch.allocator());
                keel::sort(uniq);
                const auto last = keel::unique(uniq.begin(), uniq.end(), [](keel::f64 a, keel::f64 b) { return a == b; });
                priorBuf.assign(keel::as<keel::usize>(last - uniq.begin()), 1.0);
            } else if (!pr.equals_ignore_ascii_case("empirical")) {
                throw Error("classify: prior must be 'empirical', 'uniform', or a numeric vector",
                            0, 0, "classify", "", "numkit:classify:prior");
            }
        } else {
            priorBuf.assign(coerce::viewDouble(prior, scratch));
        }
    }

    auto ldaRes = stem::stats::lda_classify(tv, gv, sv, dtype, scratch.allocator(), priorBuf.as_ref());
    if (nsamp == 0u && ldaRes.is_err() && ldaRes.error().code == keel::ErrorCode::InvalidArgument
        && ntr > 0u && d > 0u) {
        keel::Array<keel::f64> dummy(d, 0.0, scratch.allocator());
        ldaRes = stem::stats::lda_classify(
            tv, gv, keel::MatRef<keel::f64>(dummy.as_ref(), 1u, d), dtype, scratch.allocator(), priorBuf.as_ref());
    }
    if (ldaRes.is_err() && ldaRes.error().code == keel::ErrorCode::Singular) {
        throw Error("classify: covariance is not positive definite",
                    0, 0, "classify", "", "numkit:classify:psd");
    }

    stem::stats::LdaResult res = ldaRes.is_ok()
        ? keel::move(*ldaRes)
        : stem::stats::LdaResult(scratch.allocator());

    Value cV = Value::matrix(nsamp, 1u, ValueType::DOUBLE, mr);
    Value postV = Value::matrix(nsamp, res.num_classes, ValueType::DOUBLE, mr);
    Value logpV = Value::matrix(nsamp, 1u, ValueType::DOUBLE, mr);
    if (nsamp > 0u && ldaRes.is_ok()) {
        keel::copy_n(res.pred.data(), nsamp, cV.dataMut<keel::f64>());
        keel::copy_n(res.posterior.data(), nsamp * res.num_classes, postV.dataMut<keel::f64>());
        keel::copy_n(res.logp.data(), nsamp, logpV.dataMut<keel::f64>());
    }

    outs[0] = keel::move(cV);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.train_error, mr);
    if (outs.size() > 2u) outs[2] = keel::move(postV);
    if (outs.size() > 3u) outs[3] = keel::move(logpV);
    if (outs.size() > 4u) {
        const keel::usize K = res.num_classes;
        const bool isMahal = (dtype == stem::stats::DiscrimType::Mahalanobis);
        const bool isQuad = (dtype == stem::stats::DiscrimType::Quadratic ||
                             dtype == stem::stats::DiscrimType::DiagQuadratic || isMahal);
        keel::StringRef typeStr = (dtype == stem::stats::DiscrimType::DiagLinear) ? keel::StringRef("diaglinear")
                                : (dtype == stem::stats::DiscrimType::Quadratic) ? keel::StringRef("quadratic")
                                : (dtype == stem::stats::DiscrimType::DiagQuadratic) ? keel::StringRef("diagquadratic")
                                : isMahal ? keel::StringRef("mahalanobis") : keel::StringRef("linear");
        Value coeffArr = structs::createArray(K, K, mr);
        detail::eachIndex(K * K, scratch.allocator(), [&](keel::usize idx) {
            const keel::usize i = idx % K;
            const keel::usize j = idx / K;
            structs::setField(coeffArr, idx, "type", Value::fromString(typeStr, mr));
            if (i == j) {
                structs::setField(coeffArr, idx, "name1", Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
                structs::setField(coeffArr, idx, "name2", Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
                structs::setField(coeffArr, idx, "const", Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
                structs::setField(coeffArr, idx, "linear", Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
                if (isQuad) structs::setField(coeffArr, idx, "quadratic", Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
                return;
            }
            structs::setField(coeffArr, idx, "name1", Value::scalar(res.class_labels[i], mr));
            structs::setField(coeffArr, idx, "name2", Value::scalar(res.class_labels[j], mr));
            Value linV = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
            keel::f64 *ld = linV.dataMut<keel::f64>();
            const keel::f64 *mui = res.class_means.data() + i * d;
            const keel::f64 *muj = res.class_means.data() + j * d;
            if (!isQuad) {
                const keel::f64 *si = res.cov_inv.data();
                detail::eachIndex(d, scratch.allocator(), [&](keel::usize r) {
                    keel::f64 acc = 0.0;
                    detail::eachIndex(d, scratch.allocator(), [&](keel::usize c) {
                        acc += si[r + c * d] * (mui[c] - muj[c]);
                    });
                    ld[r] = acc;
                });
                keel::f64 dot = 0.0;
                detail::eachIndex(d, scratch.allocator(), [&](keel::usize r) { dot += (mui[r] + muj[r]) * ld[r]; });
                const keel::f64 cVal = -0.5 * dot + (res.class_log_prior[i] - res.class_log_prior[j]);
                structs::setField(coeffArr, idx, "const", Value::scalar(cVal, mr));
                structs::setField(coeffArr, idx, "linear", keel::move(linV));
            } else {
                const keel::f64 *si = res.cov_inv.data() + i * d * d;
                const keel::f64 *sj = res.cov_inv.data() + j * d * d;
                Value qV = Value::matrix(d, d, ValueType::DOUBLE, mr);
                keel::f64 *qd = qV.dataMut<keel::f64>();
                keel::f64 qform = 0.0;
                detail::eachIndex(d, scratch.allocator(), [&](keel::usize r) {
                    keel::f64 lval = 0.0, qi = 0.0, qj = 0.0;
                    detail::eachIndex(d, scratch.allocator(), [&](keel::usize c) {
                        qd[r + c * d] = -0.5 * (si[r + c * d] - sj[r + c * d]);
                        lval += si[r + c * d] * mui[c] - sj[r + c * d] * muj[c];
                        qi += si[r + c * d] * mui[c];
                        qj += sj[r + c * d] * muj[c];
                    });
                    ld[r] = lval;
                    qform += mui[r] * qi - muj[r] * qj;
                });
                const keel::f64 logTerm = isMahal ? 0.0
                    : (-0.5 * (res.log_det_cov[i] - res.log_det_cov[j]) + (res.class_log_prior[i] - res.class_log_prior[j]));
                structs::setField(coeffArr, idx, "const", Value::scalar(-0.5 * qform + logTerm, mr));
                structs::setField(coeffArr, idx, "linear", keel::move(linV));
                structs::setField(coeffArr, idx, "quadratic", keel::move(qV));
            }
        });
        outs[4] = keel::move(coeffArr);
    }
}

Value classify(const Value &sample, const Value &training, const Value &group,
               const Value &type, const Value &prior, keel::Allocator *mr)
{
    Value out;
    classify(sample, training, group, type, prior, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

// ── haltonset / net / scramble ───────────────────────────────────────────────

Value haltonset(const Value &dVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 d = (dVal.isUnset() || dVal.isEmpty())
        ? 1
        : argcheck::expectedPositiveInteger(
              argcheck::expectedReal(dVal, 1, "d", "haltonset"), 1, "d", "haltonset");
    keel::i64 skip = 0;
    keel::i64 leap = 0;
    argcheck::ArgParser ap(opts, "haltonset", 2u);
    ap.parse(argcheck::optInt(skip, "Skip", 0.0),
             argcheck::optInt(leap, "Leap", 0.0));

    keel::Allocator *objAlloc = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(objAlloc, objAlloc);
    st->className = keel::String("haltonset", objAlloc);
    st->props.put(keel::String("Dimensions", objAlloc), Value::scalar(keel::as<keel::f64>(d), objAlloc));
    st->props.put(keel::String("Skip", objAlloc), Value::scalar(keel::as<keel::f64>(skip), objAlloc));
    st->props.put(keel::String("Leap", objAlloc), Value::scalar(keel::as<keel::f64>(leap), objAlloc));
    st->props.put(keel::String("ScrambleMethod", objAlloc), Value::fromString("", objAlloc));
    return objects::create("haltonset", keel::move(st), /*isHandle=*/false, objAlloc);
}

Value net(const Value &p, const Value &nVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    keel::usize d = 0u;
    keel::i64 skip = 0;
    keel::i64 leap = 0;
    bool useRR2 = false;
    if (p.isObject() && objects::className(p) == "haltonset") {
        const ObjectState *st = objects::stateConst(p);
        if (!st) throw Error("net: invalid haltonset object", 0, 0, "net", "", "numkit:net:struct");
        const Value *vd = st->props.get("Dimensions");
        const Value *vs = st->props.get("Skip");
        const Value *vl = st->props.get("Leap");
        const Value *vr = st->props.get("ScrambleMethod");
        d = vd ? keel::as<keel::usize>(vd->toScalar()) : 1u;
        skip = vs ? keel::as<keel::i64>(vs->toScalar()) : 0;
        leap = vl ? keel::as<keel::i64>(vl->toScalar()) : 0;
        useRR2 = vr && vr->toString().equals_ignore_ascii_case("rr2");
    } else if (p.isStruct() && structs::hasField(p, "kind")) {
        if (structs::field(p, "kind").toString() != "halton")
            throw Error("net: only halton streams supported in this release", 0, 0, "net", "", "numkit:net:kind");
        d = keel::as<keel::usize>(structs::field(p, "dim").toScalar());
        skip = keel::as<keel::i64>(structs::field(p, "skip").toScalar());
        leap = keel::as<keel::i64>(structs::field(p, "leap").toScalar());
        useRR2 = structs::hasField(p, "scramble") && structs::field(p, "scramble").toString().equals_ignore_ascii_case("rr2");
    } else {
        throw Error("net: input must be a quasi-random point set",
                    0, 0, "net", "", "numkit:net:struct");
    }
    const keel::i64 n = keel::as<keel::i64>(argcheck::expectedReal(nVal, 2, "n", "net"));
    if (n < 0) {
        throw Error("net: n must be >= 0", 0, 0, "net", "", "numkit:net:n");
    }

    const keel::usize nu = keel::as<keel::usize>(n);
    Value x = Value::matrix(nu, d, ValueType::DOUBLE, mr);
    if (nu == 0u || d == 0u) return x;
    keel::discard(stem::stats::halton_net(
        skip, leap, useRR2,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(x.dataMut<keel::f64>(), nu * d), nu, d),
        mr));
    return x;
}

Value scramble(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::String type = (!opts.empty() && opts[0].isText())
        ? opts[0].toString()
        : keel::String::from("RR2");
    if (p.isObject() && objects::className(p) == "haltonset") {
        const ObjectState *src = objects::stateConst(p);
        if (!src) throw Error("scramble: invalid haltonset object", 0, 0, "scramble", "", "numkit:scramble:struct");
        keel::Allocator *objAlloc = mr ? mr : keel::default_allocator();
        auto st = keel::make_arc_in<ObjectState>(objAlloc, objAlloc);
        st->className = keel::String("haltonset", objAlloc);
        if (const Value *vd = src->props.get("Dimensions")) st->props.put(keel::String("Dimensions", objAlloc), *vd);
        if (const Value *vs = src->props.get("Skip")) st->props.put(keel::String("Skip", objAlloc), *vs);
        if (const Value *vl = src->props.get("Leap")) st->props.put(keel::String("Leap", objAlloc), *vl);
        st->props.put(keel::String("ScrambleMethod", objAlloc), Value::fromString(type, objAlloc));
        return objects::create("haltonset", keel::move(st), /*isHandle=*/false, objAlloc);
    }
    if (!p.isStruct() || !structs::hasField(p, "kind")) {
        throw Error("scramble: input must be a quasi-random stream struct",
                    0, 0, "scramble", "", "numkit:scramble:struct");
    }
    Value out = p;
    structs::fieldMut(out, "scramble") = Value::fromString(type, mr);
    return out;
}

namespace detail {

void registerHaltonsetClass(PluginContext &ctx)
{
    keel::Allocator *clsAlloc = ctx.allocator() ? ctx.allocator() : keel::default_allocator();
    BuiltinClass cls;
    cls.name = keel::String("haltonset", clsAlloc);
    cls.propNames.push_back(keel::String("Dimensions", clsAlloc));
    cls.propNames.push_back(keel::String("Skip", clsAlloc));
    cls.propNames.push_back(keel::String("Leap", clsAlloc));
    cls.propNames.push_back(keel::String("ScrambleMethod", clsAlloc));
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &c) -> Value {
        keel::Allocator *a = c.engine ? c.engine->allocator() : keel::default_allocator();
        const Value dVal = args.empty() ? Value() : args[0];
        const auto opts = (args.size() > 1u) ? args.slice(1u) : keel::ArrayRef<Value>{};
        return haltonset(dVal, opts, a);
    };
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &) -> bool {
        const ObjectState *st = objects::stateConst(self);
        if (!st) return false;
        if (const Value *v = st->props.get(name)) {
            out = *v;
            return true;
        }
        return false;
    };
    auto mSize = [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                    keel::MutArrayRef<Value> outs, CallContext &c) {
        if (outs.empty()) return;
        keel::Allocator *a = c.engine ? c.engine->allocator() : keel::default_allocator();
        const ObjectState *st = objects::stateConst(self);
        const Value *vd = st ? st->props.get("Dimensions") : nullptr;
        const keel::f64 d = vd ? vd->toScalar() : 1.0;
        constexpr keel::f64 kVirtualRows = 9007199254740992.0; // 2^53
        if (!args.empty()) {
            const keel::i32 dim = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(args[0], 2, "dim", "size"), 2, "dim", "size");
            outs[0] = Value::scalar((dim == 1) ? kVirtualRows : ((dim == 2) ? d : 1.0), a);
            return;
        }
        if (nargout <= 1u) {
            Value s = Value::matrix(1u, 2u, ValueType::DOUBLE, a);
            s.dataMut<keel::f64>()[0] = kVirtualRows;
            s.dataMut<keel::f64>()[1] = d;
            outs[0] = keel::move(s);
            return;
        }
        outs[0] = Value::scalar(kVirtualRows, a);
        if (outs.size() > 1u) outs[1] = Value::scalar(d, a);
        if (outs.size() > 2u) keel::fill_n(outs.data() + 2u, outs.size() - 2u, Value::scalar(1.0, a));
    };
    cls.methods.put(keel::String::from("size"), +mSize);
    ctx.registerClass(keel::move(cls));
}

} // namespace detail

// ── lhsdesign / lhsnorm ──────────────────────────────────────────────────────

Value lhsdesign(const Value &nVal, const Value &pVal, keel::ArrayRef<Value> opts,
                sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(nVal, "lhsdesign");
    const keel::usize p = argcheck::arrayDim(pVal, "lhsdesign");

    bool smooth = true;
    stem::stats::LhsCriterion crit = stem::stats::LhsCriterion::Maximin;
    keel::usize iters = 5u;

    static constexpr argcheck::EnumChoice<stem::stats::LhsCriterion> kCritChoices[] = {
        {"none",        stem::stats::LhsCriterion::None},
        {"maximin",     stem::stats::LhsCriterion::Maximin},
        {"correlation", stem::stats::LhsCriterion::Correlation},
    };

    argcheck::ArgParser ap(opts, "lhsdesign", 3u);
    ap.unknownTag("badOption");
    ap.parse(
        argcheck::optCustom("Smooth", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            const keel::StringRef sr = argcheck::expectedTextScalar(v, argPos, "Smooth", fn, "badOption");
            smooth = !sr.equals_ignore_ascii_case("off");
        }),
        argcheck::optEnum(crit, "Criterion", kCritChoices).tag("badOption"),
        argcheck::optCustom("Iterations", [&](const Value &v, keel::i32 argPos, keel::StringRef fn) {
            iters = argcheck::roundLength(v, argPos, "Iterations", fn);
            if (iters < 1u) iters = 1u;
        })
    );

    Value out = Value::matrix(n, p, ValueType::DOUBLE, mr);
    if (n == 0u || p == 0u) return out;

    detail::LocalRngBridge rngBridge(rng);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::stats::lhs_design(
        n, p, smooth, crit, iters, rngBridge.streams(),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n * p), n, p),
        scratch.allocator()));
    return out;
}

Value lhsnorm(const Value &mu, const Value &sigma, const Value &nVal,
              const Value &smoothVal, sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(nVal, "lhsnorm");
    const keel::usize d = mu.numel();
    if (d == 0u)
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (sigma.dims().rows() != d || sigma.dims().cols() != d) {
        throw Error("lhsnorm: Sigma must be d x d where d = length(mu)",
                    0, 0, "lhsnorm", "", "numkit:lhsnorm:shape");
    }

    bool smooth = true;
    if (!smoothVal.isUnset() && !smoothVal.isEmpty()) {
        smooth = smoothVal.isText()
            && smoothVal.asStringRef().equals_ignore_ascii_case("on");
    }

    Value out = Value::matrix(n, d, ValueType::DOUBLE, mr);
    if (n == 0u) return out;

    detail::LocalRngBridge rngBridge(rng);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = stem::stats::lhs_norm(
        keel::MatRef<keel::f64>{},
        coerce::viewDouble(mu, scratch),
        coerce::viewMatDouble(sigma, scratch),
        smooth,
        rngBridge.streams(),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n * d), n, d),
        scratch.allocator());
    if (err.is_err()) {
        throw Error("lhsnorm: Sigma must be symmetric positive semi-definite",
                    0, 0, "lhsnorm", "", "numkit:lhsnorm:badSigma");
    }
    return out;
}

} // namespace numkit::stats
