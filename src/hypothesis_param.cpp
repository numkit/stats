// src/hypothesis_param.cpp — Parametric & goodness-of-fit hypothesis tests.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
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

[[nodiscard]] bool isTailString(keel::StringRef s, TestTail &out)
{
    const keel::String low = lowerAscii(s);
    if (low == "both" || low == "unequal") { out = TestTail::Both; return true; }
    if (low == "right" || low == "larger") { out = TestTail::Right; return true; }
    if (low == "left" || low == "smaller") { out = TestTail::Left; return true; }
    return false;
}

[[nodiscard]] TestTail parseTailOrThrow(const Value &v, keel::StringRef fnName)
{
    TestTail t = TestTail::Both;
    if (!v.isText() || !isTailString(v.toString().as_ref(), t))
        throw Error(keel::format("{}: Tail must be 'both', 'right', or 'left'", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:badTail", fnName));
    return t;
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

void requireRealData(const Value &v, keel::StringRef fnName, keel::StringRef argName, keel::usize pos)
{
    if (v.isComplex() || v.isText() || (!v.isNumeric() && !v.isLogical()))
        argcheck::requireRealFloat(v, fnName, argName, keel::as<keel::i32>(pos));
}

struct ParamTestOpts {
    keel::f64 alpha = 0.05;
    TestTail tail = TestTail::Both;
    bool equalVar = true;
    keel::usize dim = 0u;
};

void parseParamOptsRec(keel::ArrayRef<Value> opts, keel::usize idx, keel::StringRef fnName,
                       bool allowVartype, ParamTestOpts &st)
{
    if (idx >= opts.size()) return;
    const Value &cur = opts[idx];
    if (cur.isText()) {
        const keel::String low = lowerAscii(cur.toString().as_ref());
        TestTail t = TestTail::Both;
        auto needNext = [&](keel::StringRef k) {
            if (idx + 1u >= opts.size())
                throw Error(keel::format("{}: missing value for '{}'", fnName, k),
                            0, 0, fnName, "", keel::format("numkit:{}:badOption", fnName));
        };
        if (low == "alpha") {
            needNext("Alpha");
            st.alpha = parseAlphaScalar(opts[idx + 1u], fnName);
            parseParamOptsRec(opts, idx + 2u, fnName, allowVartype, st);
            return;
        }
        if (low == "tail") {
            needNext("Tail");
            st.tail = parseTailOrThrow(opts[idx + 1u], fnName);
            parseParamOptsRec(opts, idx + 2u, fnName, allowVartype, st);
            return;
        }
        if (low == "dim") {
            needNext("Dim");
            const Value &dv = opts[idx + 1u];
            if (dv.isEmpty() || dv.isComplex() || dv.isText() || dv.numel() != 1u ||
                !keel::is_finite(dv.toScalar()) || (dv.toScalar() != 1.0 && dv.toScalar() != 2.0))
                throw Error(keel::format("{}: Dim must be 1 or 2", fnName),
                            0, 0, fnName, "", keel::format("numkit:{}:dim", fnName));
            st.dim = keel::as<keel::usize>(dv.toScalar());
            parseParamOptsRec(opts, idx + 2u, fnName, allowVartype, st);
            return;
        }
        if (allowVartype && low == "vartype") {
            needNext("Vartype");
            if (!opts[idx + 1u].isText())
                throw Error("ttest2: Vartype must be 'equal' or 'unequal'",
                            0, 0, fnName, "", "numkit:ttest2:badOption");
            const keel::String vt = lowerAscii(opts[idx + 1u].toString().as_ref());
            if (vt == "equal") st.equalVar = true;
            else if (vt == "unequal") st.equalVar = false;
            else throw Error("ttest2: Vartype must be 'equal' or 'unequal'",
                             0, 0, fnName, "", "numkit:ttest2:badOption");
            parseParamOptsRec(opts, idx + 2u, fnName, allowVartype, st);
            return;
        }
        if (isTailString(low.as_ref(), t)) {
            st.tail = t;
            parseParamOptsRec(opts, idx + 1u, fnName, allowVartype, st);
            return;
        }
        throw Error(keel::format("{}: unrecognized option '{}'", fnName, low),
                    0, 0, fnName, "", keel::format("numkit:{}:badOption", fnName));
    }
    if (!cur.isEmpty()) st.alpha = parseAlphaScalar(cur, fnName);
    parseParamOptsRec(opts, idx + 1u, fnName, allowVartype, st);
}

[[nodiscard]] keel::ArrayRef<keel::f64> extractSlice(keel::MatRef<keel::f64> m, keel::usize useDim,
                                                     keel::usize sliceIdx, keel::Array<keel::f64> &buf)
{
    const keel::usize r = m.rows();
    const keel::usize c = m.cols();
    if (useDim == 1u) return keel::ArrayRef<keel::f64>(m.data() + sliceIdx * r, r);
    keel::Array<keel::usize> colIdx(c, buf.allocator());
    keel::iota(colIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(colIdx.as_ref(), [&](keel::usize k) { buf[k] = m.data()[sliceIdx + k * r]; });
    return buf.as_ref();
}

void writeSliceScalar(Value &dst, keel::usize outR, keel::usize outC, keel::usize idx, keel::f64 v)
{
    const keel::usize r = (outC == 1u) ? idx : 0u;
    const keel::usize c = (outC == 1u) ? 0u : idx;
    dst.dataMut<keel::f64>()[r + c * outR] = v;
}

void writeCiPair(Value &ci, keel::usize outR, keel::usize useDim, keel::usize idx, keel::f64 lo, keel::f64 hi)
{
    keel::f64 *p = ci.dataMut<keel::f64>();
    if (useDim == 1u) { p[0u + idx * 2u] = lo; p[1u + idx * 2u] = hi; }
    else { p[idx] = lo; p[idx + outR] = hi; }
}

[[nodiscard]] Value makeDimMat(keel::usize nTests, keel::usize useDim, keel::Allocator *mr)
{
    if (nTests == 1u) return Value::scalar(0.0, mr);
    return Value::matrix((useDim == 1u) ? 1u : nTests, (useDim == 1u) ? nTests : 1u, ValueType::DOUBLE, mr);
}

[[nodiscard]] Value makeCiMat(keel::usize nTests, keel::usize useDim, keel::Allocator *mr)
{
    return Value::matrix((useDim == 1u) ? 2u : nTests, (useDim == 1u) ? nTests : 2u, ValueType::DOUBLE, mr);
}

template <typename Fn>
void runSliceLoop(keel::usize numTests, keel::Allocator *alloc, Fn &&fn)
{
    keel::Array<keel::usize> sliceIdx(numTests, alloc);
    keel::iota(sliceIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(sliceIdx.as_ref(), keel::forward<Fn>(fn));
}

template <typename Fn>
void runDimTest1(keel::MatRef<keel::f64> xm, keel::usize reqDim, keel::StringRef fnName,
                 keel::ArenaTemp &scratch, keel::Allocator *mr,
                 Value &hOut, Value &pOut, Value &ciOut, Fn &&onSlice)
{
    if (xm.rows() == 0u || xm.cols() == 0u)
        throw Error(keel::format("{}: sample must be non-empty", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:nsamples", fnName));
    const bool isRow = (xm.rows() == 1u && xm.cols() > 1u);
    const keel::usize useDim = (reqDim == 0u) ? (isRow ? 2u : 1u) : reqDim;
    const keel::usize sliceLen = (useDim == 1u) ? xm.rows() : xm.cols();
    const keel::usize numTests = (useDim == 1u) ? xm.cols() : xm.rows();
    const keel::usize outR = (useDim == 1u) ? 1u : numTests;
    const keel::usize outC = (useDim == 1u) ? numTests : 1u;

    hOut = makeDimMat(numTests, useDim, mr);
    pOut = makeDimMat(numTests, useDim, mr);
    ciOut = makeCiMat(numTests, useDim, mr);

    keel::Array<keel::f64> rowBuf(sliceLen, scratch.allocator());
    runSliceLoop(numTests, scratch.allocator(), [&](keel::usize k) {
        onSlice(k, useDim, outR, outC, extractSlice(xm, useDim, k, rowBuf));
    });
}

template <typename Fn>
void runDimTest2(keel::MatRef<keel::f64> xm, keel::MatRef<keel::f64> ym, keel::usize reqDim,
                 keel::StringRef fnName, keel::ArenaTemp &scratch, keel::Allocator *mr,
                 Value &hOut, Value &pOut, Value &ciOut, Fn &&onSlice)
{
    if (xm.rows() == 0u || xm.cols() == 0u || ym.rows() == 0u || ym.cols() == 0u)
        throw Error(keel::format("{}: samples must be non-empty", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:nsamples", fnName));
    const bool isRow = (xm.rows() == 1u && xm.cols() > 1u) && (ym.rows() == 1u && ym.cols() > 1u);
    const keel::usize useDim = (reqDim == 0u) ? (isRow ? 2u : 1u) : reqDim;
    const keel::usize numTests = (useDim == 1u) ? xm.cols() : xm.rows();
    const keel::usize numTestsY = (useDim == 1u) ? ym.cols() : ym.rows();
    if (numTests != numTestsY)
        throw Error(keel::format("{}: slice counts mismatch along dim {}", fnName, useDim),
                    0, 0, fnName, "", keel::format("numkit:{}:sizeMismatch", fnName));
    const keel::usize outR = (useDim == 1u) ? 1u : numTests;
    const keel::usize outC = (useDim == 1u) ? numTests : 1u;

    hOut = makeDimMat(numTests, useDim, mr);
    pOut = makeDimMat(numTests, useDim, mr);
    ciOut = makeCiMat(numTests, useDim, mr);

    keel::Array<keel::f64> bufX((useDim == 1u) ? xm.rows() : xm.cols(), scratch.allocator());
    keel::Array<keel::f64> bufY((useDim == 1u) ? ym.rows() : ym.cols(), scratch.allocator());
    runSliceLoop(numTests, scratch.allocator(), [&](keel::usize k) {
        onSlice(k, useDim, outR, outC, extractSlice(xm, useDim, k, bufX), extractSlice(ym, useDim, k, bufY));
    });
}

struct KsOpts {
    const Value *cdfVal = nullptr;
    keel::f64 alpha = 0.05;
    TestTail tail = TestTail::Both;
};

void parseKsOptsRec(keel::ArrayRef<Value> opts, keel::usize idx, keel::StringRef fnName,
                    bool allowCdf, KsOpts &st)
{
    if (idx >= opts.size()) return;
    const Value &cur = opts[idx];
    if (cur.isText()) {
        const keel::String low = lowerAscii(cur.toString().as_ref());
        TestTail t = TestTail::Both;
        if (low == "alpha" && idx + 1u < opts.size()) {
            st.alpha = parseAlphaScalar(opts[idx + 1u], fnName);
            parseKsOptsRec(opts, idx + 2u, fnName, allowCdf, st);
            return;
        }
        if (low == "tail" && idx + 1u < opts.size()) {
            st.tail = parseTailOrThrow(opts[idx + 1u], fnName);
            parseKsOptsRec(opts, idx + 2u, fnName, allowCdf, st);
            return;
        }
        if (allowCdf && low == "cdf" && idx + 1u < opts.size()) {
            st.cdfVal = &opts[idx + 1u];
            parseKsOptsRec(opts, idx + 2u, fnName, allowCdf, st);
            return;
        }
        if (isTailString(low.as_ref(), t)) {
            st.tail = t;
            parseKsOptsRec(opts, idx + 1u, fnName, allowCdf, st);
            return;
        }
        throw Error(keel::format("{}: unrecognized option '{}'", fnName, low),
                    0, 0, fnName, "", keel::format("numkit:{}:badOption", fnName));
    }
    if (allowCdf && idx == 0u) { if (!cur.isEmpty()) st.cdfVal = &cur; }
    else if (!cur.isEmpty()) st.alpha = parseAlphaScalar(cur, fnName);
    parseKsOptsRec(opts, idx + 1u, fnName, allowCdf, st);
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

// --- 1. ttest ---

void ttest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "ttest");
    requireRealData(x, "ttest", "x", 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 m0 = 0.0;
    keel::usize optStart = 0u;
    keel::MatRef<keel::f64> xm = coerce::viewMatDouble(x, scratch);
    keel::Array<keel::f64> diffBuf(scratch.allocator());

    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            requireRealData(opts[0], "ttest", "y", 2);
            if (opts[0].numel() > 1u) {
                if (opts[0].numel() != x.numel())
                    throw Error("ttest: paired x and y must have equal length",
                                0, 0, "ttest", "", "numkit:ttest:pairedLen");
                const auto yv = coerce::viewDouble(opts[0], scratch);
                diffBuf.resize(x.numel());
                runSliceLoop(x.numel(), scratch.allocator(), [&](keel::usize i) {
                    diffBuf[i] = xm.data()[i] - yv[i];
                });
                xm = keel::MatRef<keel::f64>(diffBuf.as_ref(), xm.rows(), xm.cols());
            } else {
                m0 = opts[0].toScalar();
            }
        }
        optStart = 1u;
    }

    ParamTestOpts p{};
    parseParamOptsRec(opts, optStart, "ttest", false, p);
    const keel::usize nTests = (p.dim == 1u || (p.dim == 0u && !(xm.rows() == 1u && xm.cols() > 1u))) ? xm.cols() : xm.rows();
    const keel::usize uDim = (p.dim == 0u) ? ((xm.rows() == 1u && xm.cols() > 1u) ? 2u : 1u) : p.dim;
    Value hOut, pOut, ciOut;
    Value tOut = makeDimMat(nTests, uDim, mr);
    Value dfOut = makeDimMat(nTests, uDim, mr);
    Value sdOut = makeDimMat(nTests, uDim, mr);

    runDimTest1(xm, p.dim, "ttest", scratch, mr, hOut, pOut, ciOut,
                [&](keel::usize k, keel::usize useDim, keel::usize outR, keel::usize outC, keel::ArrayRef<keel::f64> s) {
        const auto res = stem::stats::ttest_1sample(s, m0, p.alpha, p.tail);
        if (!res) throw Error(keel::format("ttest: {}", keel::error_message(res.error())), 0, 0, "ttest", "", "numkit:ttest:failed");
        const auto &r = res.value();
        writeSliceScalar(hOut, outR, outC, k, keel::as<keel::f64>(r.h));
        writeSliceScalar(pOut, outR, outC, k, r.p);
        writeCiPair(ciOut, outR, useDim, k, r.ci_lo, r.ci_hi);
        writeSliceScalar(tOut, outR, outC, k, r.tstat);
        writeSliceScalar(dfOut, outR, outC, k, r.df);
        writeSliceScalar(sdOut, outR, outC, k, r.sd);
    });

    outs[0] = keel::move(hOut);
    if (outs.size() > 1u) outs[1] = keel::move(pOut);
    if (outs.size() > 2u) outs[2] = keel::move(ciOut);
    if (outs.size() > 3u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "tstat") = keel::move(tOut);
        structs::fieldMut(st, "df") = keel::move(dfOut);
        structs::fieldMut(st, "sd") = keel::move(sdOut);
        outs[3] = keel::move(st);
    }
}

Value ttest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, ttest, opts, mr);
}

// --- 2. ttest2 ---

void ttest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "ttest2");
    requireRealData(x, "ttest2", "x", 1);
    requireRealData(y, "ttest2", "y", 2);

    ParamTestOpts p{};
    parseParamOptsRec(opts, 0u, "ttest2", true, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xm = coerce::viewMatDouble(x, scratch);
    const auto ym = coerce::viewMatDouble(y, scratch);
    const bool isRow = (xm.rows() == 1u && xm.cols() > 1u) && (ym.rows() == 1u && ym.cols() > 1u);
    const keel::usize uDim = (p.dim == 0u) ? (isRow ? 2u : 1u) : p.dim;
    const keel::usize nTests = (uDim == 1u) ? xm.cols() : xm.rows();

    Value hOut, pOut, ciOut;
    Value tOut = makeDimMat(nTests, uDim, mr);
    Value dfOut = makeDimMat(nTests, uDim, mr);
    Value sdOut = p.equalVar ? makeDimMat(nTests, uDim, mr) : makeCiMat(nTests, uDim, mr);

    runDimTest2(xm, ym, p.dim, "ttest2", scratch, mr, hOut, pOut, ciOut,
                [&](keel::usize k, keel::usize useDim, keel::usize outR, keel::usize outC,
                    keel::ArrayRef<keel::f64> sx, keel::ArrayRef<keel::f64> sy) {
        const auto res = stem::stats::ttest_2sample(sx, sy, p.alpha, p.tail, p.equalVar);
        if (!res) throw Error(keel::format("ttest2: {}", keel::error_message(res.error())), 0, 0, "ttest2", "", "numkit:ttest2:failed");
        const auto &r = res.value();
        writeSliceScalar(hOut, outR, outC, k, keel::as<keel::f64>(r.h));
        writeSliceScalar(pOut, outR, outC, k, r.p);
        writeCiPair(ciOut, outR, useDim, k, r.ci_lo, r.ci_hi);
        writeSliceScalar(tOut, outR, outC, k, r.tstat);
        writeSliceScalar(dfOut, outR, outC, k, r.df);
        if (p.equalVar) writeSliceScalar(sdOut, outR, outC, k, r.sd_pooled);
        else writeCiPair(sdOut, outR, useDim, k, r.sd_x, r.sd_y);
    });

    outs[0] = keel::move(hOut);
    if (outs.size() > 1u) outs[1] = keel::move(pOut);
    if (outs.size() > 2u) outs[2] = keel::move(ciOut);
    if (outs.size() > 3u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "tstat") = keel::move(tOut);
        structs::fieldMut(st, "df") = keel::move(dfOut);
        structs::fieldMut(st, "sd") = keel::move(sdOut);
        outs[3] = keel::move(st);
    }
}

Value ttest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(x, y, ttest2, opts, mr);
}

// --- 3. ztest ---

void ztest(const Value &x, const Value &m, const Value &sigma, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "ztest");
    requireRealData(x, "ztest", "x", 1);
    requireRealData(m, "ztest", "m", 2);
    requireRealData(sigma, "ztest", "sigma", 3);
    if (m.numel() != 1u || sigma.numel() != 1u)
        throw Error("ztest: m and sigma must be scalars", 0, 0, "ztest", "", "numkit:ztest:badParams");
    const keel::f64 m0 = m.toScalar();
    const keel::f64 sig = sigma.toScalar();
    if (!keel::is_finite(sig) || sig <= 0.0)
        throw Error("ztest: sigma must be positive finite", 0, 0, "ztest", "", "numkit:ztest:badSigma");

    ParamTestOpts p{};
    parseParamOptsRec(opts, 0u, "ztest", false, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xm = coerce::viewMatDouble(x, scratch);
    const keel::usize uDim = (p.dim == 0u) ? ((xm.rows() == 1u && xm.cols() > 1u) ? 2u : 1u) : p.dim;
    const keel::usize nTests = (uDim == 1u) ? xm.cols() : xm.rows();

    Value hOut, pOut, ciOut;
    Value zOut = makeDimMat(nTests, uDim, mr);
    runDimTest1(xm, p.dim, "ztest", scratch, mr, hOut, pOut, ciOut,
                [&](keel::usize k, keel::usize useDim, keel::usize outR, keel::usize outC, keel::ArrayRef<keel::f64> s) {
        const auto res = stem::stats::ztest_1sample(s, m0, sig, p.alpha, p.tail);
        if (!res) throw Error(keel::format("ztest: {}", keel::error_message(res.error())), 0, 0, "ztest", "", "numkit:ztest:failed");
        const auto &r = res.value();
        writeSliceScalar(hOut, outR, outC, k, keel::as<keel::f64>(r.h));
        writeSliceScalar(pOut, outR, outC, k, r.p);
        writeCiPair(ciOut, outR, useDim, k, r.ci_lo, r.ci_hi);
        writeSliceScalar(zOut, outR, outC, k, r.zval);
    });

    outs[0] = keel::move(hOut);
    if (outs.size() > 1u) outs[1] = keel::move(pOut);
    if (outs.size() > 2u) outs[2] = keel::move(ciOut);
    if (outs.size() > 3u) outs[3] = keel::move(zOut);
}

Value ztest(const Value &x, const Value &m, const Value &sigma, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    ztest(x, m, sigma, opts, {&out, 1u}, mr);
    return out;
}

// --- 4. vartest ---

void vartest(const Value &x, const Value &v, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "vartest");
    requireRealData(x, "vartest", "x", 1);
    requireRealData(v, "vartest", "v", 2);
    if (v.numel() != 1u || !keel::is_finite(v.toScalar()) || v.toScalar() <= 0.0)
        throw Error("vartest: variance V must be positive finite", 0, 0, "vartest", "", "numkit:vartest:badVariance");
    const keel::f64 v0 = v.toScalar();

    ParamTestOpts p{};
    parseParamOptsRec(opts, 0u, "vartest", false, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xm = coerce::viewMatDouble(x, scratch);
    const keel::usize uDim = (p.dim == 0u) ? ((xm.rows() == 1u && xm.cols() > 1u) ? 2u : 1u) : p.dim;
    const keel::usize nTests = (uDim == 1u) ? xm.cols() : xm.rows();

    Value hOut, pOut, ciOut;
    Value chiOut = makeDimMat(nTests, uDim, mr);
    Value dfOut = makeDimMat(nTests, uDim, mr);
    runDimTest1(xm, p.dim, "vartest", scratch, mr, hOut, pOut, ciOut,
                [&](keel::usize k, keel::usize useDim, keel::usize outR, keel::usize outC, keel::ArrayRef<keel::f64> s) {
        const auto res = stem::stats::vartest_1sample(s, v0, p.alpha, p.tail);
        if (!res) throw Error(keel::format("vartest: {}", keel::error_message(res.error())), 0, 0, "vartest", "", "numkit:vartest:failed");
        const auto &r = res.value();
        writeSliceScalar(hOut, outR, outC, k, keel::as<keel::f64>(r.h));
        writeSliceScalar(pOut, outR, outC, k, r.p);
        writeCiPair(ciOut, outR, useDim, k, r.ci_lo, r.ci_hi);
        writeSliceScalar(chiOut, outR, outC, k, r.chisqstat);
        writeSliceScalar(dfOut, outR, outC, k, r.df);
    });

    outs[0] = keel::move(hOut);
    if (outs.size() > 1u) outs[1] = keel::move(pOut);
    if (outs.size() > 2u) outs[2] = keel::move(ciOut);
    if (outs.size() > 3u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "chisqstat") = keel::move(chiOut);
        structs::fieldMut(st, "df") = keel::move(dfOut);
        outs[3] = keel::move(st);
    }
}

Value vartest(const Value &x, const Value &v, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(x, v, vartest, opts, mr);
}

// --- 5. vartest2 ---

void vartest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "vartest2");
    requireRealData(x, "vartest2", "x", 1);
    requireRealData(y, "vartest2", "y", 2);

    ParamTestOpts p{};
    parseParamOptsRec(opts, 0u, "vartest2", false, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xm = coerce::viewMatDouble(x, scratch);
    const auto ym = coerce::viewMatDouble(y, scratch);
    const bool isRow = (xm.rows() == 1u && xm.cols() > 1u) && (ym.rows() == 1u && ym.cols() > 1u);
    const keel::usize uDim = (p.dim == 0u) ? (isRow ? 2u : 1u) : p.dim;
    const keel::usize nTests = (uDim == 1u) ? xm.cols() : xm.rows();

    Value hOut, pOut, ciOut;
    Value fOut = makeDimMat(nTests, uDim, mr);
    Value df1Out = makeDimMat(nTests, uDim, mr);
    Value df2Out = makeDimMat(nTests, uDim, mr);
    runDimTest2(xm, ym, p.dim, "vartest2", scratch, mr, hOut, pOut, ciOut,
                [&](keel::usize k, keel::usize useDim, keel::usize outR, keel::usize outC,
                    keel::ArrayRef<keel::f64> sx, keel::ArrayRef<keel::f64> sy) {
        const auto res = stem::stats::vartest_2sample(sx, sy, p.alpha, p.tail);
        if (!res) throw Error(keel::format("vartest2: {}", keel::error_message(res.error())), 0, 0, "vartest2", "", "numkit:vartest2:failed");
        const auto &r = res.value();
        writeSliceScalar(hOut, outR, outC, k, keel::as<keel::f64>(r.h));
        writeSliceScalar(pOut, outR, outC, k, r.p);
        writeCiPair(ciOut, outR, useDim, k, r.ci_lo, r.ci_hi);
        writeSliceScalar(fOut, outR, outC, k, r.fstat);
        writeSliceScalar(df1Out, outR, outC, k, r.df1);
        writeSliceScalar(df2Out, outR, outC, k, r.df2);
    });

    outs[0] = keel::move(hOut);
    if (outs.size() > 1u) outs[1] = keel::move(pOut);
    if (outs.size() > 2u) outs[2] = keel::move(ciOut);
    if (outs.size() > 3u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "fstat") = keel::move(fOut);
        structs::fieldMut(st, "df1") = keel::move(df1Out);
        structs::fieldMut(st, "df2") = keel::move(df2Out);
        outs[3] = keel::move(st);
    }
}

Value vartest2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(x, y, vartest2, opts, mr);
}

// --- 6 & 7. kstest & kstest2 ---

void kstest(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "kstest");
    requireRealData(x, "kstest", "x", 1);
    if (x.isEmpty()) throw Error("kstest: x must be non-empty", 0, 0, "kstest", "", "numkit:kstest:nsamples");

    KsOpts p{};
    parseKsOptsRec(opts, 0u, "kstest", true, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> cdfX, cdfF;
    if (p.cdfVal != nullptr && !p.cdfVal->isEmpty()) {
        requireRealData(*p.cdfVal, "kstest", "CDF", 2);
        const auto cm = coerce::viewMatDouble(*p.cdfVal, scratch);
        if (cm.cols() != 2u || cm.rows() < 2u)
            throw Error("kstest: CDF must be M-by-2 with M >= 2", 0, 0, "kstest", "", "numkit:kstest:badCDF");
        cdfX = keel::ArrayRef<keel::f64>(cm.data(), cm.rows());
        cdfF = keel::ArrayRef<keel::f64>(cm.data() + cm.rows(), cm.rows());
    }
    const auto res = stem::stats::kstest_1sample(coerce::viewDouble(x, scratch), cdfX, cdfF, p.alpha, p.tail, scratch.allocator());
    if (!res) throw Error(keel::format("kstest: {}", keel::error_message(res.error())), 0, 0, "kstest", "", "numkit:kstest:failed");
    const auto &r = res.value();
    writeQuadOuts(outs, mr, keel::as<keel::f64>(r.h), r.p, r.ksstat, r.cv, true);
}

Value kstest(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(x, kstest, opts, mr);
}

void kstest2(const Value &x1, const Value &x2, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "kstest2");
    requireRealData(x1, "kstest2", "x1", 1);
    requireRealData(x2, "kstest2", "x2", 2);
    if (x1.isEmpty() || x2.isEmpty())
        throw Error("kstest2: samples must be non-empty", 0, 0, "kstest2", "", "numkit:kstest2:nsamples");

    KsOpts p{};
    parseKsOptsRec(opts, 0u, "kstest2", false, p);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::kstest_2sample(coerce::viewDouble(x1, scratch), coerce::viewDouble(x2, scratch),
                                                 p.alpha, p.tail, scratch.allocator());
    if (!res) throw Error(keel::format("kstest2: {}", keel::error_message(res.error())), 0, 0, "kstest2", "", "numkit:kstest2:failed");
    const auto &r = res.value();
    writeQuadOuts(outs, mr, keel::as<keel::f64>(r.h), r.p, r.ksstat, r.cv, true);
}

Value kstest2(const Value &x1, const Value &x2, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(x1, x2, kstest2, opts, mr);
}

// --- 8 & 9. adftest & dwtest ---

void adftest(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "adftest");
    if (y.isEmpty() || y.isComplex() || y.isText() || (!y.isNumeric() && !y.isLogical()) ||
        (y.dims().rows() > 1u && y.dims().cols() > 1u))
        throw Error("adftest: input y must be a non-empty real numeric vector",
                    0, 0, "adftest", "", "numkit:adftest:badData");

    keel::i32 model = 0;
    keel::usize lags = 0u;
    keel::f64 alpha = 0.05;
    static constexpr argcheck::EnumChoice<keel::i32> kModels[] = {{"ar", 0}, {"ard", 1}, {"ts", 2}};
    argcheck::ArgParser(opts, "adftest", 2u).forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        const keel::String low = lowerAscii(key);
        if (low == "model") {
            argcheck::detail::applyEnumChoice(model, kModels, val, 0, "Model", "adftest", "badModel", true);
        } else if (low == "lags") {
            if (val.isEmpty() || val.isComplex() || val.isText() || val.numel() != 1u ||
                !keel::is_finite(val.toScalar()) || val.toScalar() < 0.0 || val.toScalar() != keel::floor(val.toScalar()))
                throw Error("adftest: Lags must be a non-negative integer scalar",
                            0, 0, "adftest", "", "numkit:adftest:badLags");
            lags = keel::as<keel::usize>(val.toScalar());
        } else if (low == "alpha") {
            alpha = parseAlphaScalar(val, "adftest");
        } else {
            throw Error(keel::format("adftest: unrecognized parameter '{}'", key),
                        0, 0, "adftest", "", "numkit:adftest:badParam");
        }
    });

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::adftest_1d(coerce::viewDouble(y, scratch), model, lags, alpha, scratch.allocator());
    if (!res) {
        keel::StringRef tag = (res.error().code == keel::ErrorCode::InvalidArgument)
                                  ? keel::StringRef("numkit:adftest:smallSample")
                                  : keel::StringRef("numkit:adftest:singular");
        throw Error(keel::format("adftest: {}", keel::error_message(res.error())), 0, 0, "adftest", "", tag);
    }
    const auto &r = res.value();
    outs[0] = Value::logicalScalar(r.h != 0, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(r.p, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(r.stat, mr);
    if (outs.size() > 3u) outs[3] = Value::scalar(r.cval, mr);
}

Value adftest(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom(y, adftest, opts, mr);
}

void dwtest(const Value &r, const Value &x, keel::ArrayRef<Value> opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2, "dwtest");
    requireRealData(r, "dwtest", "r", 1);
    requireRealData(x, "dwtest", "X", 2);
    const keel::usize n = r.numel();
    if (n < 3u) throw Error("dwtest: need at least 3 observations", 0, 0, "dwtest", "", "numkit:dwtest:tooFewObs");
    if (x.dims().rows() != n) throw Error("dwtest: shape mismatch", 0, 0, "dwtest", "", "numkit:dwtest:shapeMismatch");
    if (x.dims().cols() >= n) throw Error("dwtest: no degrees of freedom", 0, 0, "dwtest", "", "numkit:dwtest:noDOF");

    TestTail tail = TestTail::Both;
    bool exact = true;
    auto parseMethod = [&](const Value &mvVal) {
        if (!mvVal.isText()) throw Error("dwtest: bad Method", 0, 0, "dwtest", "", "numkit:dwtest:badOption");
        const keel::String mv = lowerAscii(mvVal.toString().as_ref());
        if (mv == "exact") exact = true;
        else if (mv == "approximate") exact = false;
        else throw Error("dwtest: bad Method", 0, 0, "dwtest", "", "numkit:dwtest:badOption");
    };
    const bool positional = !opts.empty() && opts[0].isText() &&
                            lowerAscii(opts[0].toString().as_ref()) != "method" &&
                            lowerAscii(opts[0].toString().as_ref()) != "tail";
    if (positional) {
        parseMethod(opts[0]);
        if (opts.size() > 1u) tail = parseTailOrThrow(opts[1], "dwtest");
    } else {
        argcheck::ArgParser(opts, "dwtest", 3u).forEachRawNvPair([&](keel::StringRef key, const Value &val) {
            const keel::String low = lowerAscii(key);
            if (low == "tail") tail = parseTailOrThrow(val, "dwtest");
            else if (low == "method") parseMethod(val);
            else throw Error(keel::format("dwtest: unsupported option '{}'", key), 0, 0, "dwtest", "", "numkit:dwtest:badOption");
        });
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto rv = coerce::viewDouble(r, scratch);
    if (!(keel::accumulate(rv.begin(), rv.end(), 0.0, [](keel::f64 a, keel::f64 v) { return a + v * v; }) > 0.0))
        throw Error("dwtest: residuals are all zero", 0, 0, "dwtest", "", "numkit:dwtest:zeroResid");
    const auto res = stem::stats::dwtest(coerce::viewMatDouble(x, scratch), rv, exact, scratch.allocator());
    if (!res) {
        keel::StringRef tag = (res.error().code == keel::ErrorCode::Singular)
                                  ? keel::StringRef("numkit:dwtest:singular")
                                  : keel::StringRef("numkit:dwtest:failed");
        throw Error(keel::format("dwtest: {}", keel::error_message(res.error())), 0, 0, "dwtest", "", tag);
    }
    const keel::f64 pLeft = res.value().p_left;
    const keel::f64 pOut = (tail == TestTail::Right) ? pLeft
                         : (tail == TestTail::Left) ? (1.0 - pLeft)
                                                    : keel::min(1.0, 2.0 * keel::min(pLeft, 1.0 - pLeft));
    outs[0] = Value::scalar(pOut, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.value().dw, mr);
}

Value dwtest(const Value &r, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return singleOutFrom2(r, x, dwtest, opts, mr);
}

} // namespace numkit::stats
