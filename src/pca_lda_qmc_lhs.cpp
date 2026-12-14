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
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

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
        throw Error("classify: unsupported type (linear|diaglinear|quadratic|diagquadratic)",
                    0, 0, "classify", "", "numkit:classify:type");
    }
    const keel::StringRef sr = type.asStringRef();
    if (sr.equals_ignore_ascii_case("linear"))        return stem::stats::DiscrimType::Linear;
    if (sr.equals_ignore_ascii_case("diaglinear"))    return stem::stats::DiscrimType::DiagLinear;
    if (sr.equals_ignore_ascii_case("quadratic"))     return stem::stats::DiscrimType::Quadratic;
    if (sr.equals_ignore_ascii_case("diagquadratic")) return stem::stats::DiscrimType::DiagQuadratic;
    throw Error("classify: unsupported type (linear|diaglinear|quadratic|diagquadratic)",
                0, 0, "classify", "", "numkit:classify:type");
}

} // namespace

// ── pca ──────────────────────────────────────────────────────────────────────

void pca(const Value &x, keel::ArrayRef<Value> opts,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(opts);
    if (outs.empty()) return;
    checkPcaShape(x, "pca");
    const keel::usize n = x.dims().rows();
    const keel::usize d = x.dims().cols();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> xv = x.viewMatDouble(scratch);

    Value coeff = Value::matrix(d, d, ValueType::DOUBLE, mr);
    Value score;
    Value latent = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
    Value tsq;
    Value explained;
    Value mu;

    keel::MutMatRef<keel::f64> scoreRef{};
    if (outs.size() > 1u) {
        score = Value::matrix(n, d, ValueType::DOUBLE, mr);
        scoreRef = keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(score.doubleDataMut(), n * d), n, d);
    }
    keel::MutArrayRef<keel::f64> tsqRef{};
    if (outs.size() > 3u) {
        tsq = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
        tsqRef = keel::MutArrayRef<keel::f64>(tsq.doubleDataMut(), n);
    }
    keel::MutArrayRef<keel::f64> explainedRef{};
    if (outs.size() > 4u) {
        explained = Value::matrix(d, 1u, ValueType::DOUBLE, mr);
        explainedRef = keel::MutArrayRef<keel::f64>(explained.doubleDataMut(), d);
    }
    keel::MutArrayRef<keel::f64> muRef{};
    if (outs.size() > 5u) {
        mu = Value::matrix(1u, d, ValueType::DOUBLE, mr);
        muRef = keel::MutArrayRef<keel::f64>(mu.doubleDataMut(), d);
    }

    keel::discard(stem::stats::pca(
        xv,
        keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(coeff.doubleDataMut(), d * d), d, d),
        scoreRef,
        keel::MutArrayRef<keel::f64>(latent.doubleDataMut(), d),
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
        explainedRef = keel::MutArrayRef<keel::f64>(explained.doubleDataMut(), d);
    }

    if (d > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::stats::pcacov(
            v.viewMatDouble(scratch),
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(coeff.doubleDataMut(), d * d), d, d),
            keel::MutArrayRef<keel::f64>(latent.doubleDataMut(), d),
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
        x.viewMatDouble(scratch), keel::as<keel::usize>(nd),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(res.doubleDataMut(), n * d), n, d),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(recon.doubleDataMut(), n * d), n, d),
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
    keel::unused(prior);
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
    const keel::MatRef<keel::f64> tv = training.viewMatDouble(scratch);
    const keel::ArrayRef<keel::f64> gv = group.viewDouble(scratch);
    const keel::MatRef<keel::f64> sv = sample.viewMatDouble(scratch);

    auto ldaRes = stem::stats::lda_classify(tv, gv, sv, dtype, scratch.allocator());
    if (nsamp == 0u && ldaRes.is_err() && ldaRes.error().code == keel::ErrorCode::InvalidArgument
        && ntr > 0u && d > 0u) {
        keel::Array<keel::f64> dummy(d, 0.0, scratch.allocator());
        ldaRes = stem::stats::lda_classify(
            tv, gv, keel::MatRef<keel::f64>(dummy.as_ref(), 1u, d), dtype, scratch.allocator());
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
        keel::copy_n(res.pred.data(), nsamp, cV.doubleDataMut());
        keel::copy_n(res.posterior.data(), nsamp * res.num_classes, postV.doubleDataMut());
        keel::copy_n(res.logp.data(), nsamp, logpV.doubleDataMut());
    }

    outs[0] = keel::move(cV);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.train_error, mr);
    if (outs.size() > 2u) outs[2] = keel::move(postV);
    if (outs.size() > 3u) outs[3] = keel::move(logpV);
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

    Value s = Value::structure(mr);
    s.field("kind") = Value::fromString("halton", mr);
    s.field("dim") = Value::scalar(keel::as<keel::f64>(d), mr);
    s.field("skip") = Value::scalar(keel::as<keel::f64>(skip), mr);
    s.field("leap") = Value::scalar(keel::as<keel::f64>(leap), mr);
    s.field("scramble") = Value::fromString("", mr);
    return s;
}

Value net(const Value &p, const Value &nVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!p.isStruct() || !p.hasField("kind")) {
        throw Error("net: input must be a quasi-random stream struct",
                    0, 0, "net", "", "numkit:net:struct");
    }
    if (p.field("kind").toString() != "halton") {
        throw Error("net: only halton streams supported in this release",
                    0, 0, "net", "", "numkit:net:kind");
    }
    const keel::i64 n = keel::as<keel::i64>(argcheck::expectedReal(nVal, 2, "n", "net"));
    if (n < 0) {
        throw Error("net: n must be >= 0", 0, 0, "net", "", "numkit:net:n");
    }
    const keel::usize d = keel::as<keel::usize>(p.field("dim").toScalar());
    const keel::i64 skip = keel::as<keel::i64>(p.field("skip").toScalar());
    const keel::i64 leap = keel::as<keel::i64>(p.field("leap").toScalar());
    const bool useRR2 = p.hasField("scramble")
        && p.field("scramble").toString().equals_ignore_ascii_case("rr2");

    const keel::usize nu = keel::as<keel::usize>(n);
    Value x = Value::matrix(nu, d, ValueType::DOUBLE, mr);
    if (nu == 0u || d == 0u) return x;
    keel::discard(stem::stats::halton_net(
        skip, leap, useRR2,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(x.doubleDataMut(), nu * d), nu, d),
        mr));
    return x;
}

Value scramble(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!p.isStruct() || !p.hasField("kind")) {
        throw Error("scramble: input must be a quasi-random stream struct",
                    0, 0, "scramble", "", "numkit:scramble:struct");
    }
    const keel::String type = (!opts.empty() && opts[0].isText())
        ? opts[0].toString()
        : keel::String::from("RR2");
    Value out = p;
    out.field("scramble") = Value::fromString(type, mr);
    return out;
}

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
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n * p), n, p),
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
        mu.viewDouble(scratch),
        sigma.viewMatDouble(scratch),
        smooth,
        rngBridge.streams(),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n * d), n, d),
        scratch.allocator());
    if (err.is_err()) {
        throw Error("lhsnorm: Sigma must be symmetric positive semi-definite",
                    0, 0, "lhsnorm", "", "numkit:lhsnorm:badSigma");
    }
    return out;
}

} // namespace numkit::stats
