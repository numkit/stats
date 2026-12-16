// src/hypothesis_nonparam.cpp — Nonparametric, contingency & goodness-of-fit tests.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/slice_iter.hpp>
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

using stem::stats::RankMethod;
using stem::stats::TestTail;

[[nodiscard]] Value singleOutFrom(const Value &in,
                                  void (*fn)(const Value &, keel::ArrayRef<Value>,
                                             keel::MutArrayRef<Value>, keel::Allocator *),
                                  keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    fn(in, opts, {&out, 1u}, mr);
    return out;
}

[[nodiscard]] Value singleOutFrom2(const Value &a, const Value &b,
                                   void (*fn)(const Value &, const Value &, keel::ArrayRef<Value>,
                                              keel::MutArrayRef<Value>, keel::Allocator *),
                                   keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    fn(a, b, opts, {&out, 1u}, mr);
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

[[nodiscard]] keel::f64 parseAlphaScalar(const Value &v, keel::StringRef fnName)
{
    if (v.isEmpty() || v.isComplex() || v.isText() || v.numel() != 1u)
        throw Error(keel::format("{}: Alpha must be a scalar in (0, 1)", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badAlpha", fnName));
    const keel::f64 a = v.toScalar();
    if (!keel::is_finite(a) || a <= 0.0 || a >= 1.0)
        throw Error(keel::format("{}: Alpha must be in (0, 1) (got {})", fnName, a),
                    0, 0, fnName, "", keel::format("numkit:{}:badAlpha", fnName));
    return a;
}

[[nodiscard]] bool tryParseTail(keel::StringRef low, TestTail &t)
{
    if (low == "both" || low == "unequal") { t = TestTail::Both; return true; }
    if (low == "right" || low == "larger") { t = TestTail::Right; return true; }
    if (low == "left" || low == "smaller") { t = TestTail::Left; return true; }
    return false;
}

[[nodiscard]] RankMethod parseRankMethod(const Value &v, keel::StringRef fnName)
{
    if (!v.isText())
        throw Error(keel::format("{}: Method must be 'exact' or 'approximate'", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badMethod", fnName));
    const keel::String mv = lowerAscii(v.toString().as_ref());
    if (mv == "exact") return RankMethod::Exact;
    if (mv == "approximate") return RankMethod::Approximate;
    if (mv == "auto") return RankMethod::Auto;
    throw Error(keel::format("{}: Method must be 'exact' or 'approximate'", fnName),
                0, 0, fnName, "", keel::format("numkit:{}:badMethod", fnName));
}

struct NonparamOpts {
    keel::f64 alpha = 0.05;
    TestTail tail = TestTail::Both;
    RankMethod method = RankMethod::Auto;
    keel::i32 dim = 0;
};

void parseNonparamOptsRec(keel::ArrayRef<Value> opts, keel::usize idx, keel::StringRef fnName,
                          bool allowMethod, NonparamOpts &st)
{
    if (idx >= opts.size()) return;
    const Value &cur = opts[idx];
    if (cur.isText()) {
        const keel::String low = lowerAscii(cur.toString().as_ref());
        TestTail t = TestTail::Both;
        if (low == "alpha" && idx + 1u < opts.size()) {
            st.alpha = parseAlphaScalar(opts[idx + 1u], fnName);
            parseNonparamOptsRec(opts, idx + 2u, fnName, allowMethod, st);
            return;
        }
        if (low == "tail" && idx + 1u < opts.size()) {
            if (!opts[idx + 1u].isText() ||
                !tryParseTail(lowerAscii(opts[idx + 1u].toString().as_ref()).as_ref(), t))
                throw Error(keel::format("{}: bad Tail", fnName), 0, 0, fnName, "", keel::format("numkit:{}:badTail", fnName));
            st.tail = t;
            parseNonparamOptsRec(opts, idx + 2u, fnName, allowMethod, st);
            return;
        }
        if (allowMethod && low == "method" && idx + 1u < opts.size()) {
            st.method = parseRankMethod(opts[idx + 1u], fnName);
            parseNonparamOptsRec(opts, idx + 2u, fnName, allowMethod, st);
            return;
        }
        if (allowMethod && low == "dim" && idx + 1u < opts.size()) {
            st.dim = argcheck::dimArg(opts[idx + 1u], fnName);
            parseNonparamOptsRec(opts, idx + 2u, fnName, allowMethod, st);
            return;
        }
        if (tryParseTail(low.as_ref(), t)) {
            st.tail = t;
            parseNonparamOptsRec(opts, idx + 1u, fnName, allowMethod, st);
            return;
        }
        throw Error(keel::format("{}: unrecognized option '{}'", fnName, low),
                    0, 0, fnName, "", keel::format("numkit:{}:badOption", fnName));
    }
    if (!cur.isEmpty()) st.alpha = parseAlphaScalar(cur, fnName);
    parseNonparamOptsRec(opts, idx + 1u, fnName, allowMethod, st);
}

void splitPairedArg(const Value &x, keel::ArrayRef<Value> opts, keel::StringRef fnName,
                    keel::ArenaTemp &scratch, keel::ArrayRef<keel::f64> &yOut,
                    keel::f64 &m0Out, keel::usize &optStart)
{
    m0Out = 0.0;
    optStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            requireRealData(opts[0], fnName, "y", 2);
            if (opts[0].numel() > 1u) {
                if (opts[0].numel() != x.numel())
                    throw Error(keel::format("{}: paired inputs must have equal length", fnName),
                                0, 0, fnName, "", keel::format("numkit:{}:pairedLen", fnName));
                yOut = coerce::viewDouble(opts[0], scratch);
            } else {
                m0Out = opts[0].toScalar();
            }
        }
        optStart = 1u;
    }
}

[[nodiscard]] Value arrayToRow(keel::ArrayRef<keel::f64> src, keel::Allocator *mr)
{
    Value out = Value::matrix(1u, src.size(), ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), out.dataMut<keel::f64>());
    return out;
}

void parseRunsOptsRec(keel::ArrayRef<Value> opts, keel::usize idx, bool &useUd,
                      keel::f64 &thresh, NonparamOpts &p)
{
    if (idx >= opts.size()) return;
    const Value &cur = opts[idx];
    if (cur.isText()) {
        const keel::String low = lowerAscii(cur.toString().as_ref());
        TestTail t = TestTail::Both;
        if (low == "ud") { useUd = true; parseRunsOptsRec(opts, idx + 1u, useUd, thresh, p); return; }
        if (low == "alpha" && idx + 1u < opts.size()) {
            p.alpha = parseAlphaScalar(opts[idx + 1u], "runstest");
            parseRunsOptsRec(opts, idx + 2u, useUd, thresh, p);
            return;
        }
        if (low == "tail" && idx + 1u < opts.size()) {
            if (!opts[idx + 1u].isText() ||
                !tryParseTail(lowerAscii(opts[idx + 1u].toString().as_ref()).as_ref(), t))
                throw Error("runstest: bad 'Tail'", 0, 0, "runstest", "", "numkit:runstest:badTail");
            p.tail = t;
            parseRunsOptsRec(opts, idx + 2u, useUd, thresh, p);
            return;
        }
        if (low == "method" && idx + 1u < opts.size()) {
            p.method = parseRankMethod(opts[idx + 1u], "runstest");
            parseRunsOptsRec(opts, idx + 2u, useUd, thresh, p);
            return;
        }
        if (tryParseTail(low.as_ref(), t)) {
            p.tail = t;
            parseRunsOptsRec(opts, idx + 1u, useUd, thresh, p);
            return;
        }
        throw Error(keel::format("runstest: unrecognized option '{}'", low),
                    0, 0, "runstest", "", "numkit:runstest:badOption");
    }
    if (idx == 0u) {
        if (!cur.isEmpty()) {
            requireRealData(cur, "runstest", "v", 2);
            if (cur.numel() != 1u)
                throw Error("runstest: threshold v must be scalar", 0, 0, "runstest", "", "numkit:runstest:badThresh");
            thresh = cur.toScalar();
        }
    } else if (!cur.isEmpty()) {
        p.alpha = parseAlphaScalar(cur, "runstest");
    }
    parseRunsOptsRec(opts, idx + 1u, useUd, thresh, p);
}

} // namespace

// --- 1. signtest ---

void signtest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "signtest");
    requireRealData(x, "signtest", "x", 1);
    if (x.isEmpty()) throw Error("signtest: x must be non-empty", 0, 0, "signtest", "", "numkit:signtest:nsamples");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> yv;
    keel::f64 m0 = 0.0;
    keel::usize optStart = 0u;
    splitPairedArg(x, opts, "signtest", scratch, yv, m0, optStart);
    NonparamOpts p{};
    parseNonparamOptsRec(opts, optStart, "signtest", true, p);

    const auto res = stem::stats::signtest(coerce::viewDouble(x, scratch), yv, m0, p.alpha, p.tail, p.method);
    if (!res) throw Error(keel::format("signtest: {}", keel::error_message(res.error())), 0, 0, "signtest", "", "numkit:signtest:failed");
    const auto &r = res.value();
    outs[0] = Value::scalar(r.p, mr);
    if (outs.size() > 1u) outs[1] = Value::logicalScalar(r.h != 0, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "zval") = Value::scalar(r.zval, mr);
        structs::fieldMut(st, "sign") = Value::scalar(keel::as<keel::f64>(r.sign), mr);
        outs[2] = keel::move(st);
    }
}

Value signtest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, signtest, opts, mr);
}

// --- 2. signrank ---

void signrank(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "signrank");
    requireRealData(x, "signrank", "x", 1);
    if (x.isEmpty()) throw Error("signrank: x must be non-empty", 0, 0, "signrank", "", "numkit:signrank:nsamples");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> yv;
    keel::f64 m0 = 0.0;
    keel::usize optStart = 0u;
    splitPairedArg(x, opts, "signrank", scratch, yv, m0, optStart);
    NonparamOpts p{};
    parseNonparamOptsRec(opts, optStart, "signrank", true, p);

    const auto res = stem::stats::signrank(coerce::viewDouble(x, scratch), yv, m0, p.alpha, p.tail, p.method, scratch.allocator());
    if (!res) throw Error(keel::format("signrank: {}", keel::error_message(res.error())), 0, 0, "signrank", "", "numkit:signrank:failed");
    const auto &r = res.value();
    outs[0] = Value::scalar(r.p, mr);
    if (outs.size() > 1u) outs[1] = Value::logicalScalar(r.h != 0, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        if (!keel::is_nan(r.zval)) structs::fieldMut(st, "zval") = Value::scalar(r.zval, mr);
        structs::fieldMut(st, "signedrank") = Value::scalar(r.stat, mr);
        outs[2] = keel::move(st);
    }
}

Value signrank(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, signrank, opts, mr);
}

// --- 3. ranksum ---

void ranksum(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "ranksum");
    requireRealData(x, "ranksum", "x", 1);
    requireRealData(y, "ranksum", "y", 2);
    if (x.isEmpty() || y.isEmpty()) throw Error("ranksum: samples must be non-empty", 0, 0, "ranksum", "", "numkit:ranksum:nsamples");

    NonparamOpts p{};
    parseNonparamOptsRec(opts, 0u, "ranksum", true, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::ranksum(coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch),
                                          p.alpha, p.tail, p.method, scratch.allocator());
    if (!res) throw Error(keel::format("ranksum: {}", keel::error_message(res.error())), 0, 0, "ranksum", "", "numkit:ranksum:failed");
    const auto &r = res.value();
    outs[0] = Value::scalar(r.p, mr);
    if (outs.size() > 1u) outs[1] = Value::logicalScalar(r.h != 0, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        if (!keel::is_nan(r.zval)) structs::fieldMut(st, "zval") = Value::scalar(r.zval, mr);
        structs::fieldMut(st, "ranksum") = Value::scalar(r.stat, mr);
        outs[2] = keel::move(st);
    }
}

Value ranksum(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(x, y, ranksum, opts, mr);
}

// --- 4. ansaribradley ---

void ansaribradley(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "ansaribradley");
    requireRealData(x, "ansaribradley", "x", 1);
    requireRealData(y, "ansaribradley", "y", 2);

    NonparamOpts p{};
    parseNonparamOptsRec(opts, 0u, "ansaribradley", true, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const auto yv = coerce::viewDouble(y, scratch);
    if (p.dim == 0 && (x.isEmpty() || x.dims().isVector() || x.isScalar()) &&
        (y.isEmpty() || y.dims().isVector() || y.isScalar())) {
        const auto res = stem::stats::ansaribradley(xv, yv, p.alpha, p.tail, scratch.allocator(), p.method);
        if (!res) throw Error(keel::format("ansaribradley: {}", keel::error_message(res.error())), 0, 0, "ansaribradley", "", "numkit:ansaribradley:failed");
        const auto &r = res.value();
        outs[0] = Value::scalar(keel::as<keel::f64>(r.h), mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(r.p, mr);
        if (outs.size() > 2u) {
            Value st = structs::create(mr);
            structs::fieldMut(st, "W") = Value::scalar(r.stat, mr);
            structs::fieldMut(st, "Wstar") = Value::scalar(r.zval, mr);
            outs[2] = keel::move(st);
        }
        return;
    }

    const keel::i32 d = (p.dim > 0) ? p.dim : numkit::defaultWorkingDim(x.dims());
    const Dims xOutD = (d <= x.dims().ndim()) ? x.dims().withDim(d - 1, 1u) : x.dims();
    const Dims yOutD = (d <= y.dims().ndim()) ? y.dims().withDim(d - 1, 1u) : y.dims();
    if (xOutD != yOutD) {
        throw Error("ansaribradley: non-operating dimensions of x and y must match",
                    0, 0, "ansaribradley", "", "numkit:ansaribradley:dimMismatch");
    }
    keel::Array<keel::Array<keel::f64>> ySlices(scratch.allocator());
    numkit::forEachSliceAlongDim<keel::f64>(y.dims(), d, yv, [&](keel::usize, keel::ArrayRef<keel::f64> ys) {
        ySlices.push_back(keel::Array<keel::f64>(ys, scratch.allocator()));
    });
    Value hOut = Value::forDims(xOutD, ValueType::DOUBLE, mr);
    Value pOut = (outs.size() > 1u) ? Value::forDims(xOutD, ValueType::DOUBLE, mr) : Value();
    Value wOut = (outs.size() > 2u) ? Value::forDims(xOutD, ValueType::DOUBLE, mr) : Value();
    Value wsOut = (outs.size() > 2u) ? Value::forDims(xOutD, ValueType::DOUBLE, mr) : Value();
    keel::f64 *hd = hOut.dataMut<keel::f64>();
    keel::f64 *pd = (outs.size() > 1u) ? pOut.dataMut<keel::f64>() : nullptr;
    keel::f64 *wd = (outs.size() > 2u) ? wOut.dataMut<keel::f64>() : nullptr;
    keel::f64 *wsd = (outs.size() > 2u) ? wsOut.dataMut<keel::f64>() : nullptr;
    numkit::forEachSliceAlongDim<keel::f64>(x.dims(), d, xv, [&](keel::usize idx, keel::ArrayRef<keel::f64> xs) {
        const auto res = stem::stats::ansaribradley(xs, ySlices[idx].as_ref(), p.alpha, p.tail, scratch.allocator(), p.method);
        if (!res) throw Error(keel::format("ansaribradley: {}", keel::error_message(res.error())), 0, 0, "ansaribradley", "", "numkit:ansaribradley:failed");
        const auto &r = res.value();
        hd[idx] = keel::as<keel::f64>(r.h);
        if (pd) pd[idx] = r.p;
        if (wd) wd[idx] = r.stat;
        if (wsd) wsd[idx] = r.zval;
    });
    outs[0] = keel::move(hOut);
    if (outs.size() > 1u) outs[1] = keel::move(pOut);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "W") = keel::move(wOut);
        structs::fieldMut(st, "Wstar") = keel::move(wsOut);
        outs[2] = keel::move(st);
    }
}

Value ansaribradley(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(x, y, ansaribradley, opts, mr);
}

// --- 5. runstest ---

void runstest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "runstest");
    requireRealData(x, "runstest", "x", 1);
    if (x.isEmpty()) throw Error("runstest: x must be non-empty", 0, 0, "runstest", "", "numkit:runstest:nsamples");

    bool useUd = false;
    keel::f64 thresh = keel::Limits<keel::f64>::quiet_nan();
    NonparamOpts p{};
    parseRunsOptsRec(opts, 0u, useUd, thresh, p);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    const auto res = stem::stats::runstest_ex(xv, thresh, p.alpha, p.tail, p.method, useUd, scratch.allocator());
    if (!res) throw Error(keel::format("runstest: {}", keel::error_message(res.error())), 0, 0, "runstest", "", "numkit:runstest:failed");
    const auto &r = res.value();
    outs[0] = Value::scalar(keel::as<keel::f64>(r.h), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(r.p, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "nruns") = Value::scalar(keel::as<keel::f64>(r.nruns), mr);
        structs::fieldMut(st, "n1") = Value::scalar(keel::as<keel::f64>(r.n1), mr);
        structs::fieldMut(st, "n0") = Value::scalar(keel::as<keel::f64>(r.n0), mr);
        if (!keel::is_nan(r.zval)) structs::fieldMut(st, "z") = Value::scalar(r.zval, mr);
        outs[2] = keel::move(st);
    }
}

Value runstest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, runstest, opts, mr);
}

// --- 6. vartestn ---

void vartestn(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2, "vartestn");
    requireRealData(x, "vartestn", "x", 1);

    using stem::stats::VarTestNMethod;
    static constexpr argcheck::EnumChoice<VarTestNMethod> kMethods[] = {
        {"bartlett", VarTestNMethod::Bartlett},
        {"levenequadratic", VarTestNMethod::LeveneQuadratic},
        {"leveneabsolute", VarTestNMethod::LeveneAbsolute},
        {"brownforsythe", VarTestNMethod::BrownForsythe},
        {"obrien", VarTestNMethod::OBrien},
    };
    const Value *groupArg = (!opts.empty() && !opts[0].isText() && !opts[0].isEmpty()) ? &opts[0] : nullptr;
    const keel::usize nvStart = (!opts.empty() && !opts[0].isText()) ? 1u : 0u;
    VarTestNMethod method = VarTestNMethod::Bartlett;
    argcheck::ArgParser(opts.slice(nvStart), "vartestn", 2u + nvStart).forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        const keel::String low = lowerAscii(key);
        if (low == "testtype") argcheck::detail::applyEnumChoice(method, kMethods, val, 0, "TestType", "vartestn", "badTestType", true);
        else if (low == "alpha") keel::discard(parseAlphaScalar(val, "vartestn"));
        else if (low != "display")
            throw Error(keel::format("vartestn: unrecognized option '{}'", key), 0, 0, "vartestn", "", "numkit:vartestn:badOption");
    });

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yFlat(scratch.allocator()), gFlat(scratch.allocator());
    keel::ArrayRef<keel::f64> yRef, gRef;
    if (groupArg != nullptr) {
        requireRealData(*groupArg, "vartestn", "group", 2);
        if (groupArg->numel() != x.numel())
            throw Error("vartestn: x and group length mismatch", 0, 0, "vartestn", "", "numkit:vartestn:len");
        yRef = coerce::viewDouble(x, scratch);
        gRef = coerce::viewDouble(*groupArg, scratch);
    } else {
        const auto xm = coerce::viewMatDouble(x, scratch);
        if (xm.rows() < 2u || xm.cols() < 2u)
            throw Error("vartestn: matrix input needs >= 2 rows and 2 cols", 0, 0, "vartestn", "", "numkit:vartestn:nsamples");
        yFlat.resize(xm.rows() * xm.cols());
        gFlat.resize(xm.rows() * xm.cols());
        stem::stats::stack_cols_with_group(xm, yFlat.as_mut_ref(), gFlat.as_mut_ref());
        yRef = yFlat.as_ref();
        gRef = gFlat.as_ref();
    }

    const auto res = stem::stats::vartestn(yRef, gRef, method, scratch.allocator());
    if (!res) throw Error(keel::format("vartestn: {}", keel::error_message(res.error())), 0, 0, "vartestn", "", "numkit:vartestn:failed");
    const auto &r = res.value();
    outs[0] = Value::scalar(r.p, mr);
    if (outs.size() > 1u) {
        Value st = structs::create(mr);
        if (method == VarTestNMethod::Bartlett) {
            structs::fieldMut(st, "chisqstat") = Value::scalar(r.stat, mr);
            structs::fieldMut(st, "df") = Value::scalar(r.df1, mr);
        } else {
            structs::fieldMut(st, "fstat") = Value::scalar(r.stat, mr);
            Value dfv = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
            dfv.dataMut<keel::f64>()[0] = r.df1;
            dfv.dataMut<keel::f64>()[1] = r.df2;
            structs::fieldMut(st, "df") = keel::move(dfv);
        }
        outs[1] = keel::move(st);
    }
}

Value vartestn(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, vartestn, opts, mr);
}

// --- 7. chi2gof ---

void chi2gof(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "chi2gof");
    requireRealData(x, "chi2gof", "x", 1);

    const Value *freqVal = nullptr, *expVal = nullptr, *edgesVal = nullptr, *ctrsVal = nullptr;
    keel::i32 nbins = 10, nparams = -1;
    keel::f64 emin = 5.0, alpha = 0.05;

    argcheck::ArgParser(opts, "chi2gof", 2u).forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        const keel::String low = lowerAscii(key);
        if (low == "frequency") { requireRealData(val, "chi2gof", "Frequency", 0); freqVal = &val; }
        else if (low == "expected") { requireRealData(val, "chi2gof", "Expected", 0); expVal = &val; }
        else if (low == "edges") {
            if (val.isEmpty() || val.isComplex() || val.isText() || val.numel() < 2u)
                throw Error("chi2gof: Edges must have length >= 2", 0, 0, "chi2gof", "", "numkit:chi2gof:edges");
            edgesVal = &val;
        } else if (low == "ctrs") {
            if (val.isEmpty() || val.isComplex() || val.isText() || val.numel() < 2u)
                throw Error("chi2gof: Ctrs must have length >= 2", 0, 0, "chi2gof", "", "numkit:chi2gof:ctrs");
            ctrsVal = &val;
        } else if (low == "nbins") {
            nbins = argcheck::expectedPositiveInteger(argcheck::expectedReal(val, 0, "NBins", "chi2gof"), 0, "NBins", "chi2gof");
        } else if (low == "emin") {
            emin = val.toScalar();
            if (!keel::is_finite(emin) || emin < 0.0) throw Error("chi2gof: bad EMin", 0, 0, "chi2gof", "", "numkit:chi2gof:emin");
        } else if (low == "nparams") {
            const keel::f64 np = val.toScalar();
            if (!keel::is_finite(np) || np < 0.0 || np != keel::floor(np))
                throw Error("chi2gof: bad NParams", 0, 0, "chi2gof", "", "numkit:chi2gof:nparams");
            nparams = keel::as<keel::i32>(np);
        } else if (low == "alpha") alpha = parseAlphaScalar(val, "chi2gof");
        else if (low == "cdf") throw Error("chi2gof: 'CDF' not supported", 0, 0, "chi2gof", "", "numkit:chi2gof:cdf_nyi");
        else throw Error(keel::format("chi2gof: unrecognized option '{}'", key), 0, 0, "chi2gof", "", "numkit:chi2gof:badOption");
    });

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> obsBuf(scratch.allocator()), expBuf(scratch.allocator()), edgesBuf(scratch.allocator());
    keel::f64 chi2stat = 0.0, df = 0.0, p = 1.0;
    keel::i32 h = 0;

    if (freqVal != nullptr) {
        if (expVal == nullptr)
            throw Error("chi2gof: need Expected when Frequency is supplied", 0, 0, "chi2gof", "", "numkit:chi2gof:freqExpected");
        const auto ov = coerce::viewDouble(*freqVal, scratch), ev = coerce::viewDouble(*expVal, scratch);
        if (ov.size() != ev.size() || ov.size() < 2u)
            throw Error("chi2gof: Frequency and Expected length mismatch", 0, 0, "chi2gof", "", "numkit:chi2gof:sizeMismatch");
        const auto res = stem::stats::chi2gof_freq(ov, ev, (nparams >= 0) ? nparams : 0, alpha);
        if (!res) throw Error(keel::format("chi2gof: {}", keel::error_message(res.error())), 0, 0, "chi2gof", "", "numkit:chi2gof:failed");
        chi2stat = res.value().chi2stat; df = res.value().df; p = res.value().p; h = res.value().h;
        obsBuf.assign(ov); expBuf.assign(ev); edgesBuf.resize(ov.size() + 1u);
        const auto xv = coerce::viewDouble(x, scratch);
        const keel::f64 lo = xv.empty() ? 0.0 : xv[0];
        const keel::f64 hi = (xv.size() >= ov.size()) ? xv[ov.size() - 1u] : (lo + keel::as<keel::f64>(ov.size()));
        stem::stats::chi2gof_default_edges(lo, hi, ov.size(), edgesBuf.as_mut_ref());
    } else {
        const auto xv = coerce::viewDouble(x, scratch);
        if (xv.empty()) throw Error("chi2gof: x must be non-empty", 0, 0, "chi2gof", "", "numkit:chi2gof:nsamples");
        const keel::ArrayRef<keel::f64> expIn = (expVal != nullptr) ? coerce::viewDouble(*expVal, scratch) : keel::ArrayRef<keel::f64>{};
        keel::f64 mOut = 0.0, sOut = 0.0;
        const keel::Error err = stem::stats::chi2gof_auto_bin_and_test(
            xv, (edgesVal != nullptr) ? coerce::viewDouble(*edgesVal, scratch) : keel::ArrayRef<keel::f64>{}, edgesVal != nullptr,
            (ctrsVal != nullptr) ? coerce::viewDouble(*ctrsVal, scratch) : keel::ArrayRef<keel::f64>{}, ctrsVal != nullptr,
            nbins, emin, obsBuf, expBuf, edgesBuf, chi2stat, mOut, sOut, scratch.allocator(), expIn);
        if (!err.is_ok()) throw Error(keel::format("chi2gof: {}", keel::error_message(err)), 0, 0, "chi2gof", "", "numkit:chi2gof:failed");
        const keel::i32 np = (nparams >= 0) ? nparams : ((expVal != nullptr) ? 0 : 2);
        df = keel::as<keel::f64>(keel::as<keel::i32>(obsBuf.size()) - 1 - np);
        p = (df > 0.0) ? keel::max(0.0, 1.0 - stem::stats::chi2_cdf(chi2stat, df)) : 1.0;
        h = (p < alpha) ? 1 : 0;
    }

    outs[0] = Value::scalar(keel::as<keel::f64>(h), mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(p, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "chi2stat") = Value::scalar(chi2stat, mr);
        structs::fieldMut(st, "df") = Value::scalar(df, mr);
        structs::fieldMut(st, "edges") = arrayToRow(edgesBuf.as_ref(), mr);
        structs::fieldMut(st, "O") = arrayToRow(obsBuf.as_ref(), mr);
        structs::fieldMut(st, "E") = arrayToRow(expBuf.as_ref(), mr);
        outs[2] = keel::move(st);
    }
}

Value chi2gof(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, chi2gof, opts, mr);
}

// --- 8. fishertest ---

void fishertest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "fishertest");
    requireRealData(x, "fishertest", "x", 1);
    if (x.dims().rows() != 2u || x.dims().cols() != 2u)
        throw Error("fishertest: x must be 2-by-2", 0, 0, "fishertest", "", "numkit:fishertest:badShape");

    NonparamOpts p{};
    parseNonparamOptsRec(opts, 0u, "fishertest", false, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(x, scratch);
    const auto res = stem::stats::fishertest(tv[0], tv[2], tv[1], tv[3], p.alpha, p.tail, scratch.allocator());
    if (!res) throw Error(keel::format("fishertest: {}", keel::error_message(res.error())), 0, 0, "fishertest", "", "numkit:fishertest:failed");
    const auto &r = res.value();
    outs[0] = Value::logicalScalar(r.h != 0, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(r.p, mr);
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "OddsRatio") = Value::scalar(r.odds_ratio, mr);
        Value ci = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        ci.dataMut<keel::f64>()[0] = r.ci_lo;
        ci.dataMut<keel::f64>()[1] = r.ci_hi;
        structs::fieldMut(st, "ConfidenceInterval") = keel::move(ci);
        outs[2] = keel::move(st);
    }
}

Value fishertest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, fishertest, opts, mr);
}

} // namespace numkit::stats
