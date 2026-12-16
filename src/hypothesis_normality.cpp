// src/hypothesis_normality.cpp — Goodness-of-fit normality & distribution tests: lillietest, jbtest, adtest.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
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

[[nodiscard]] Value singleOutFrom(const Value &in,
                                  void (*fn)(const Value &, keel::ArrayRef<Value>,
                                             keel::MutArrayRef<Value>, keel::Allocator *),
                                  keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    fn(in, opts, {&out, 1u}, mr);
    return out;
}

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

[[nodiscard]] keel::f64 parseAlphaScalar(const Value &v, keel::StringRef fnName, keel::StringRef tag = "badAlpha")
{
    if (v.isEmpty() || v.isComplex() || v.isText() || v.numel() != 1u)
        throw Error(keel::format("{}: Alpha must be a scalar in (0, 1)", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:{}", fnName, tag));
    const keel::f64 a = v.toScalar();
    if (!keel::is_finite(a) || a <= 0.0 || a >= 1.0)
        throw Error(keel::format("{}: Alpha must be in (0, 1) (got {})", fnName, a),
                    0, 0, fnName, "", keel::format("numkit:{}:{}", fnName, tag));
    return a;
}

[[nodiscard]] stem::stats::GofDist parseGofDist(const keel::String &dv, keel::StringRef fnName, bool allowWeibullLogn)
{
    using stem::stats::GofDist;
    if (dv == "norm" || dv == "normal") return GofDist::Normal;
    if (dv == "exp" || dv == "exponential") return GofDist::Exponential;
    if (dv == "ev" || dv == "extreme value" || dv == "extremevalue") return GofDist::ExtremeValue;
    if (allowWeibullLogn) {
        if (dv == "weibull" || dv == "wbl") return GofDist::Weibull;
        if (dv == "logn" || dv == "lognormal") return GofDist::Lognormal;
    }
    throw Error(keel::format("{}: unsupported distribution '{}'", fnName, dv),
                0, 0, fnName, "", keel::format("numkit:{}:badDist", fnName));
}

void parseLillieAdOptsRec(keel::ArrayRef<Value> opts, keel::usize idx, keel::StringRef fnName,
                          keel::StringRef alphaTag, bool allowWeibullLogn,
                          keel::f64 &alpha, stem::stats::GofDist &dist, keel::f64 *mctol = nullptr)
{
    if (idx >= opts.size()) return;
    const Value &cur = opts[idx];
    if (cur.isText()) {
        const keel::String low = lowerAscii(cur.toString().as_ref());
        if (low == "norm" || low == "normal" || low == "exp" || low == "exponential" ||
            low == "ev" || low == "extreme value" || low == "extremevalue" ||
            low == "weibull" || low == "wbl" || low == "logn" || low == "lognormal") {
            dist = parseGofDist(low, fnName, allowWeibullLogn);
            parseLillieAdOptsRec(opts, idx + 1u, fnName, alphaTag, allowWeibullLogn, alpha, dist, mctol);
            return;
        }
        if (idx + 1u >= opts.size())
            throw Error(keel::format("{}: missing option value", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:badOption", fnName));
        if (low == "alpha") {
            alpha = parseAlphaScalar(opts[idx + 1u], fnName, alphaTag);
        } else if (mctol != nullptr && low == "mctol") {
            *mctol = opts[idx + 1u].toScalar();
        } else if (low == "distribution" || low == "distr") {
            if (!opts[idx + 1u].isText())
                throw Error(keel::format("{}: distribution must be a string", fnName),
                            0, 0, fnName, "", keel::format("numkit:{}:badDist", fnName));
            dist = parseGofDist(lowerAscii(opts[idx + 1u].toString().as_ref()), fnName, allowWeibullLogn);
        } else if (low != "mctol" && low != "asymptotic") {
            throw Error(keel::format("{}: unrecognized option '{}'", fnName, low),
                        0, 0, fnName, "", keel::format("numkit:{}:badOption", fnName));
        }
        parseLillieAdOptsRec(opts, idx + 2u, fnName, alphaTag, allowWeibullLogn, alpha, dist, mctol);
        return;
    }
    if (!cur.isEmpty()) {
        if (idx == 0u) alpha = parseAlphaScalar(cur, fnName, alphaTag);
        else if (mctol != nullptr && idx == 2u) *mctol = cur.toScalar();
    }
    parseLillieAdOptsRec(opts, idx + 1u, fnName, alphaTag, allowWeibullLogn, alpha, dist, mctol);
}

void writeQuadOuts(keel::MutArrayRef<Value> outs, keel::Allocator *mr,
                   keel::f64 v0, keel::f64 v1, keel::f64 v2, keel::f64 v3, bool logicalH = false)
{
    outs[0] = logicalH ? Value::logicalScalar(v0 != 0.0, mr) : Value::scalar(v0, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(v1, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(v2, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(v3, mr);
}

} // namespace

// --- 1. lillietest ---

void lillietest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "lillietest");
    requireRealData(x, "lillietest", "x", 1);
    keel::f64 alpha = 0.05;
    keel::f64 mctol = keel::Limits<keel::f64>::quiet_nan();
    auto dist = stem::stats::GofDist::Normal;
    parseLillieAdOptsRec(opts, 0u, "lillietest", "alpha", false, alpha, dist, &mctol);
    if (!keel::is_nan(mctol) && (!keel::is_finite(mctol) || mctol <= 0.0 || mctol >= 1.0))
        throw Error("lillietest: MCTol must be in (0, 1)", 0, 0, "lillietest", "", "numkit:lillietest:badMCTol");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (keel::count_if(xv.begin(), xv.end(), [](keel::f64 v) { return keel::is_finite(v); }) < 4u)
        throw Error("lillietest: need >= 4 finite observations", 0, 0, "lillietest", "", "numkit:lillietest:nsamples");

    const auto res = stem::stats::lillietest(xv, alpha, scratch.allocator(), dist);
    if (!res) {
        if (res.error().code == keel::ErrorCode::Singular)
            throw Error("lillietest: sample has zero variance", 0, 0, "lillietest", "", "numkit:lillietest:zeroVar");
        throw Error(keel::format("lillietest: {}", keel::error_message(res.error())), 0, 0, "lillietest", "", "numkit:lillietest:failed");
    }
    const auto &r = res.value();
    writeQuadOuts(outs, mr, keel::as<keel::f64>(r.h), r.p, r.kstat, r.cv);
}

Value lillietest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, lillietest, opts, mr);
}

// --- 2. jbtest ---

void jbtest(const Value &x, const Value &alphaVal, const Value &mctolVal,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "jbtest");
    requireRealData(x, "jbtest", "x", 1);
    const bool hasMctol = !mctolVal.isUnset() && !mctolVal.isEmpty();
    const keel::f64 alpha = (alphaVal.isUnset() || alphaVal.isEmpty()) ? 0.05 : parseAlphaScalar(alphaVal, "jbtest", "alpha");
    keel::f64 mctol = keel::Limits<keel::f64>::quiet_nan();
    if (hasMctol) {
        requireRealData(mctolVal, "jbtest", "mctol", 3);
        mctol = mctolVal.toScalar();
        if (!keel::is_nan(mctol) && (!keel::is_finite(mctol) || mctol <= 0.0 || mctol >= 1.0))
            throw Error("jbtest: mctol must be in (0, 1)", 0, 0, "jbtest", "", "numkit:jbtest:badMCTol");
    } else if (alpha < 0.001 || alpha > 0.5) {
        throw Error("jbtest: alpha must be in [0.001, 0.5] when mctol is not specified",
                    0, 0, "jbtest", "", "numkit:jbtest:badAlpha");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (keel::count_if(xv.begin(), xv.end(), [](keel::f64 v) { return !keel::is_nan(v); }) < 4u)
        throw Error("jbtest: need >= 4 non-NaN observations", 0, 0, "jbtest", "", "numkit:jbtest:nsamples");
    const auto res = stem::stats::jbtest(xv, alpha, mctol, scratch.allocator());
    if (!res) throw Error(keel::format("jbtest: {}", keel::error_message(res.error())), 0, 0, "jbtest", "", "numkit:jbtest:failed");
    const auto &r = res.value();
    writeQuadOuts(outs, mr, keel::as<keel::f64>(r.h), r.p, r.jbstat, r.cv);
}

Value jbtest(const Value &x, const Value &alpha, const Value &mctol, keel::Allocator *mr)
{
    Value out;
    jbtest(x, alpha, mctol, {&out, 1u}, mr);
    return out;
}

// --- 3. adtest ---

void adtest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "adtest");
    requireRealData(x, "adtest", "x", 1);
    keel::f64 alpha = 0.05;
    auto dist = stem::stats::GofDist::Normal;
    parseLillieAdOptsRec(opts, 0u, "adtest", "badAlpha", true, alpha, dist);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    if (keel::count_if(xv.begin(), xv.end(), [](keel::f64 v) { return !keel::is_nan(v); }) < 4u)
        throw Error("adtest: need >= 4 non-NaN observations", 0, 0, "adtest", "", "numkit:adtest:tooFewObs");

    const auto res = stem::stats::adtest(xv, alpha, scratch.allocator(), dist);
    if (!res) {
        if (res.error().code == keel::ErrorCode::Singular)
            throw Error("adtest: sample has zero variance", 0, 0, "adtest", "", "numkit:adtest:zeroVar");
        throw Error(keel::format("adtest: {}", keel::error_message(res.error())), 0, 0, "adtest", "", "numkit:adtest:failed");
    }
    const auto &r = res.value();
    writeQuadOuts(outs, mr, keel::as<keel::f64>(r.h), r.p, r.adstat, r.cv, true);
}

Value adtest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, adtest, opts, mr);
}

} // namespace numkit::stats
