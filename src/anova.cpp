// src/anova.cpp — ANOVA, multiple comparisons, Kruskal-Wallis, Friedman & dummyvar.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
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

[[nodiscard]] Value arrayToCol(keel::ArrayRef<keel::f64> src, keel::Allocator *mr)
{
    Value out = Value::matrix(src.size(), 1u, ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), out.doubleDataMut());
    return out;
}

[[nodiscard]] Value arrayToRow(keel::ArrayRef<keel::f64> src, keel::Allocator *mr)
{
    Value out = Value::matrix(1u, src.size(), ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), out.doubleDataMut());
    return out;
}

void setRow6(Value &tbl, keel::usize rows, keel::usize r, Value c0, Value c1, Value c2,
             Value c3, Value c4, Value c5)
{
    tbl.cellAt(r + 0u * rows) = keel::move(c0);
    tbl.cellAt(r + 1u * rows) = keel::move(c1);
    tbl.cellAt(r + 2u * rows) = keel::move(c2);
    tbl.cellAt(r + 3u * rows) = keel::move(c3);
    tbl.cellAt(r + 4u * rows) = keel::move(c4);
    tbl.cellAt(r + 5u * rows) = keel::move(c5);
}

void resolveGroupedOrMatrix(const Value &y, const Value &group, const char *fnName,
                            keel::ArenaTemp &scratch, keel::Array<keel::f64> &yFlat,
                            keel::Array<keel::f64> &gFlat, keel::ArrayRef<keel::f64> &yRef,
                            keel::ArrayRef<keel::f64> &gRef)
{
    const bool hasGroup = !group.isUnset() && !group.isEmpty() && !group.isText();
    if (hasGroup) {
        requireRealData(group, fnName, "group", 2);
        if (group.numel() != y.numel())
            throw Error(keel::format("{}: y and group must have equal length", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:len", fnName));
        yRef = y.viewDouble(scratch);
        gRef = group.viewDouble(scratch);
    } else if (y.dims().rows() > 1u && y.dims().cols() > 1u) {
        const auto xm = y.viewMatDouble(scratch);
        yFlat.resize(xm.rows() * xm.cols());
        gFlat.resize(xm.rows() * xm.cols());
        stem::stats::stack_cols_with_group(xm, yFlat.as_mut_ref(), gFlat.as_mut_ref());
        yRef = yFlat.as_ref();
        gRef = gFlat.as_ref();
    } else {
        throw Error(keel::format("{}: vector y requires explicit group argument", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:noGroup", fnName));
    }
}

void parseMultcompareOptsRec(keel::ArrayRef<Value> opts, keel::usize idx, keel::f64 &alpha,
                             stem::stats::McCorrection &ctype)
{
    using stem::stats::McCorrection;
    if (idx >= opts.size()) return;
    const Value &cur = opts[idx];
    if (idx == 0u && !cur.isText()) {
        if (!cur.isEmpty()) {
            if (cur.isComplex() || cur.numel() != 1u ||
                !keel::is_finite(cur.toScalar()) || cur.toScalar() <= 0.0 || cur.toScalar() >= 1.0)
                throw Error("multcompare: Alpha must be in (0, 1)", 0, 0, "multcompare", "", "numkit:multcompare:badAlpha");
            alpha = cur.toScalar();
        }
        parseMultcompareOptsRec(opts, idx + 1u, alpha, ctype);
        return;
    }
    if (!cur.isText())
        throw Error("multcompare: expected option name", 0, 0, "multcompare", "", "numkit:multcompare:badOption");
    const keel::String low = lowerAscii(cur.toString().as_ref());
    auto matchCtype = [&](keel::StringRef cv, McCorrection &out) -> bool {
        const keel::String lv = lowerAscii(cv);
        if (lv == "bonferroni") { out = McCorrection::Bonferroni; return true; }
        if (lv == "tukey-kramer" || lv == "hsd") { out = McCorrection::TukeyKramer; return true; }
        if (lv == "lsd") { out = McCorrection::Lsd; return true; }
        return false;
    };
    McCorrection mt = McCorrection::Bonferroni;
    if (low == "alpha" && idx + 1u < opts.size()) {
        const Value &av = opts[idx + 1u];
        if (av.isEmpty() || av.isComplex() || av.isText() || av.numel() != 1u ||
            !keel::is_finite(av.toScalar()) || av.toScalar() <= 0.0 || av.toScalar() >= 1.0)
            throw Error("multcompare: Alpha must be in (0, 1)", 0, 0, "multcompare", "", "numkit:multcompare:badAlpha");
        alpha = av.toScalar();
        parseMultcompareOptsRec(opts, idx + 2u, alpha, ctype);
        return;
    }
    if ((low == "ctype" || low == "criticalvaluetype") && idx + 1u < opts.size()) {
        if (!opts[idx + 1u].isText() || !matchCtype(opts[idx + 1u].toString().as_ref(), mt))
            throw Error("multcompare: unsupported CriticalValueType", 0, 0, "multcompare", "", "numkit:multcompare:badCType");
        ctype = mt;
        parseMultcompareOptsRec(opts, idx + 2u, alpha, ctype);
        return;
    }
    if ((low == "display" || low == "estimate") && idx + 1u < opts.size()) {
        parseMultcompareOptsRec(opts, idx + 2u, alpha, ctype);
        return;
    }
    if (matchCtype(low.as_ref(), mt)) {
        ctype = mt;
        parseMultcompareOptsRec(opts, idx + 1u, alpha, ctype);
        return;
    }
    throw Error(keel::format("multcompare: unrecognized option '{}'", low),
                0, 0, "multcompare", "", "numkit:multcompare:badOption");
}

} // namespace

// --- 1. anova1 ---

void anova1(const Value &y, const Value &group, const Value & /*displayopt*/, const Value & /*extra*/,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "anova1");
    requireRealData(y, "anova1", "y", 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yFlat(scratch.allocator()), gFlat(scratch.allocator());
    keel::ArrayRef<keel::f64> yRef, gRef;
    resolveGroupedOrMatrix(y, group, "anova1", scratch, yFlat, gFlat, yRef, gRef);

    stem::stats::Anova1Result res{};
    keel::Array<keel::f64> gnames(scratch.allocator()), counts(scratch.allocator()), means(scratch.allocator());
    keel::f64 sPooled = 0.0;
    const keel::Error err = stem::stats::anova1_from_arrays(
        yRef, gRef, res, &gnames, &counts, &means, &sPooled, scratch.allocator());
    if (!err.is_ok()) throw Error(keel::format("anova1: {}", keel::error_message(err)), 0, 0, "anova1", "", "numkit:anova1:failed");

    outs[0] = Value::scalar(res.p, mr);
    if (outs.size() > 1u) {
        const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
        Value tbl = Value::cell(4u, 6u, mr);
        setRow6(tbl, 4u, 0u, Value::fromString("Source", mr), Value::fromString("SS", mr),
                Value::fromString("df", mr), Value::fromString("MS", mr),
                Value::fromString("F", mr), Value::fromString("Prob>F", mr));
        setRow6(tbl, 4u, 1u, Value::fromString("Groups", mr), Value::scalar(res.ss_between, mr),
                Value::scalar(res.df_between, mr),
                Value::scalar(res.df_between > 0.0 ? res.ss_between / res.df_between : nan, mr),
                Value::scalar(res.f, mr), Value::scalar(res.p, mr));
        setRow6(tbl, 4u, 2u, Value::fromString("Error", mr), Value::scalar(res.ss_within, mr),
                Value::scalar(res.df_within, mr),
                Value::scalar(res.df_within > 0.0 ? res.ss_within / res.df_within : nan, mr),
                Value::scalar(nan, mr), Value::scalar(nan, mr));
        setRow6(tbl, 4u, 3u, Value::fromString("Total", mr), Value::scalar(res.ss_between + res.ss_within, mr),
                Value::scalar(res.df_between + res.df_within, mr),
                Value::scalar(nan, mr), Value::scalar(nan, mr), Value::scalar(nan, mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        Value st = Value::structure(mr);
        st.field("F") = Value::scalar(res.f, mr);
        st.field("df") = Value::scalar(res.df_within, mr);
        st.field("means") = arrayToCol(means.as_ref(), mr);
        st.field("n") = arrayToCol(counts.as_ref(), mr);
        st.field("gnames") = arrayToCol(gnames.as_ref(), mr);
        st.field("s") = Value::scalar(sPooled, mr);
        st.field("source") = Value::fromString("anova1", mr);
        outs[2] = keel::move(st);
    }
}

Value anova1(const Value &y, const Value &group, const Value &displayopt, const Value &extra, keel::Allocator *mr)
{
    Value out;
    anova1(y, group, displayopt, extra, {&out, 1u}, mr);
    return out;
}

// --- 2. multcompare ---

Value multcompare(const Value &stats, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!stats.isStruct() || !stats.hasField("means") || !stats.hasField("n") ||
        !stats.hasField("s") || !stats.hasField("df"))
        throw Error("multcompare: stats must contain means, n, s, and df",
                    0, 0, "multcompare", "", "numkit:multcompare:badStats");

    keel::f64 alpha = 0.05;
    auto ctype = stem::stats::McCorrection::Bonferroni;
    parseMultcompareOptsRec(opts, 0u, alpha, ctype);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto means = stats.field("means").viewDouble(scratch);
    const auto counts = stats.field("n").viewDouble(scratch);
    const keel::f64 s = stats.field("s").toScalar();
    const keel::f64 df = stats.field("df").toScalar();
    const keel::usize k = means.size();
    const keel::usize npairs = (k >= 2u) ? (k * (k - 1u)) / 2u : 0u;
    if (npairs == 0u) return Value::matrix(0u, 6u, ValueType::DOUBLE, mr);

    Value out = Value::matrix(npairs, 6u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::stats::multcompare(
        means, counts, s, df, alpha, ctype,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), npairs * 6u), npairs, 6u));
    if (!err.is_ok()) throw Error(keel::format("multcompare: {}", keel::error_message(err)), 0, 0, "multcompare", "", "numkit:multcompare:failed");

    keel::Array<keel::usize> rIdx(npairs, scratch.allocator());
    keel::iota(rIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(rIdx.as_ref(), [&](keel::usize r) {
        out.doubleDataMut()[r] += 1.0;
        out.doubleDataMut()[r + npairs] += 1.0;
    });
    return out;
}

// --- 3. anova2 ---

void anova2(const Value &y, const Value &repsVal, const Value & /*displayopt*/,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "anova2");
    requireRealData(y, "anova2", "y", 1);
    if (y.dims().ndim() != 2u) throw Error("anova2: y must be 2D", 0, 0, "anova2", "", "numkit:anova2:notMatrix");

    keel::i32 reps = 1;
    if (!repsVal.isUnset() && !repsVal.isEmpty() && !repsVal.isText())
        reps = argcheck::expectedPositiveInteger(argcheck::expectedReal(repsVal, 2, "reps", "anova2"), 2, "reps", "anova2");

    const keel::usize M = y.dims().rows(), C = y.dims().cols(), R = keel::as<keel::usize>(reps);
    if (C < 2u || M < 2u * R || (M % R) != 0u)
        throw Error("anova2: invalid row/rep/col counts", 0, 0, "anova2", "", "numkit:anova2:tooSmall");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::stats::Anova2RepResult res{};
    keel::Array<keel::f64> rowMeans(scratch.allocator()), colMeans(scratch.allocator());
    const keel::Error err = stem::stats::anova2_replicated_compute(
        y.viewMatDouble(scratch), R, res, &rowMeans, &colMeans, scratch.allocator());
    if (!err.is_ok()) throw Error(keel::format("anova2: {}", keel::error_message(err)), 0, 0, "anova2", "", "numkit:anova2:failed");

    Value pV = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
    pV.doubleDataMut()[0] = res.p_cols;
    pV.doubleDataMut()[1] = res.p_rows;
    pV.doubleDataMut()[2] = res.p_inter;
    outs[0] = keel::move(pV);

    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    if (outs.size() > 1u) {
        const keel::usize tblRows = (R > 1u) ? 6u : 5u;
        Value tbl = Value::cell(tblRows, 6u, mr);
        setRow6(tbl, tblRows, 0u, Value::fromString("Source", mr), Value::fromString("SS", mr),
                Value::fromString("df", mr), Value::fromString("MS", mr),
                Value::fromString("F", mr), Value::fromString("Prob>F", mr));
        setRow6(tbl, tblRows, 1u, Value::fromString("Columns", mr), Value::scalar(res.ss_cols, mr),
                Value::scalar(res.df_cols, mr), Value::scalar(res.df_cols > 0.0 ? res.ss_cols / res.df_cols : nan, mr),
                Value::scalar(res.f_cols, mr), Value::scalar(res.p_cols, mr));
        setRow6(tbl, tblRows, 2u, Value::fromString("Rows", mr), Value::scalar(res.ss_rows, mr),
                Value::scalar(res.df_rows, mr), Value::scalar(res.df_rows > 0.0 ? res.ss_rows / res.df_rows : nan, mr),
                Value::scalar(res.f_rows, mr), Value::scalar(res.p_rows, mr));
        keel::usize errRow = 3u;
        if (R > 1u) {
            setRow6(tbl, tblRows, 3u, Value::fromString("Interaction", mr), Value::scalar(res.ss_inter, mr),
                    Value::scalar(res.df_inter, mr), Value::scalar(res.df_inter > 0.0 ? res.ss_inter / res.df_inter : nan, mr),
                    Value::scalar(res.f_inter, mr), Value::scalar(res.p_inter, mr));
            errRow = 4u;
        }
        setRow6(tbl, tblRows, errRow, Value::fromString("Error", mr), Value::scalar(res.ss_err, mr),
                Value::scalar(res.df_err, mr), Value::scalar(res.df_err > 0.0 ? res.ss_err / res.df_err : nan, mr),
                Value::scalar(nan, mr), Value::scalar(nan, mr));
        setRow6(tbl, tblRows, errRow + 1u, Value::fromString("Total", mr),
                Value::scalar(res.ss_cols + res.ss_rows + res.ss_inter + res.ss_err, mr),
                Value::scalar(res.df_cols + res.df_rows + res.df_inter + res.df_err, mr),
                Value::scalar(nan, mr), Value::scalar(nan, mr), Value::scalar(nan, mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        const keel::usize r = M / R;
        Value st = Value::structure(mr);
        st.field("source") = Value::fromString("anova2", mr);
        st.field("sigmasq") = Value::scalar(res.df_err > 0.0 ? res.ss_err / res.df_err : nan, mr);
        st.field("colmeans") = arrayToRow(colMeans.as_ref(), mr);
        st.field("coln") = Value::scalar(keel::as<keel::f64>(r * R), mr);
        st.field("rowmeans") = arrayToRow(rowMeans.as_ref(), mr);
        st.field("rown") = Value::scalar(keel::as<keel::f64>(C * R), mr);
        st.field("inter") = Value::logicalScalar(R > 1u, mr);
        st.field("pval") = Value::scalar(res.p_inter, mr);
        st.field("df") = Value::scalar(res.df_err, mr);
        outs[2] = keel::move(st);
    }
}

Value anova2(const Value &y, const Value &reps, const Value &displayopt, keel::Allocator *mr)
{
    Value out;
    anova2(y, reps, displayopt, {&out, 1u}, mr);
    return out;
}

// --- 4. kruskalwallis ---

void kruskalwallis(const Value &y, const Value &group, const Value & /*displayopt*/,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "kruskalwallis");
    requireRealData(y, "kruskalwallis", "y", 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yFlat(scratch.allocator()), gFlat(scratch.allocator());
    keel::ArrayRef<keel::f64> yRef, gRef;
    resolveGroupedOrMatrix(y, group, "kruskalwallis", scratch, yFlat, gFlat, yRef, gRef);

    const keel::usize maxK = yRef.size();
    keel::Array<keel::f64> gnames(maxK, 0.0, scratch.allocator());
    keel::Array<keel::usize> counts(maxK, keel::usize{0}, scratch.allocator());
    keel::Array<keel::f64> meanRanks(maxK, 0.0, scratch.allocator());
    keel::usize K = 0u;
    keel::f64 sumt = 0.0;
    const keel::Error err = stem::stats::kruskal_group_stats(
        yRef, gRef, gnames.as_mut_ref(), counts.as_mut_ref(), meanRanks.as_mut_ref(), K, sumt, scratch.allocator());
    if (!err.is_ok()) throw Error(keel::format("kruskalwallis: {}", keel::error_message(err)), 0, 0, "kruskalwallis", "", "numkit:kruskalwallis:failed");

    keel::Array<keel::usize> kIdx(K, scratch.allocator());
    keel::iota(kIdx.as_mut_ref(), keel::usize{0});
    const keel::usize N = keel::accumulate(counts.begin(), counts.begin() + K, keel::usize{0});
    const keel::f64 Nd = keel::as<keel::f64>(N);
    const keel::f64 sumR2 = keel::accumulate(kIdx.begin(), kIdx.end(), 0.0, [&](keel::f64 acc, keel::usize i) {
        return acc + keel::as<keel::f64>(counts[i]) * meanRanks[i] * meanRanks[i];
    });
    const keel::f64 hRaw = (12.0 / (Nd * (Nd + 1.0))) * sumR2 - 3.0 * (Nd + 1.0);
    const keel::f64 denom = Nd * (Nd * Nd - 1.0);
    const keel::f64 tie = (denom > 0.0) ? (1.0 - sumt / denom) : 1.0;
    const keel::f64 H = (tie > 0.0) ? (hRaw / tie) : hRaw;
    const keel::f64 df = (K > 1u) ? keel::as<keel::f64>(K - 1u) : 0.0;
    const keel::f64 p = (df > 0.0) ? keel::max(0.0, 1.0 - stem::stats::chi2_cdf(H, df)) : 1.0;

    outs[0] = Value::scalar(p, mr);
    if (outs.size() > 1u) {
        const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
        Value tbl = Value::cell(4u, 6u, mr);
        setRow6(tbl, 4u, 0u, Value::fromString("Source", mr), Value::fromString("SS", mr),
                Value::fromString("df", mr), Value::fromString("MS", mr),
                Value::fromString("Chi-sq", mr), Value::fromString("Prob>Chi-sq", mr));
        setRow6(tbl, 4u, 1u, Value::fromString("Groups", mr), Value::scalar(sumR2, mr),
                Value::scalar(df, mr), Value::scalar(nan, mr), Value::scalar(H, mr), Value::scalar(p, mr));
        setRow6(tbl, 4u, 2u, Value::fromString("Error", mr), Value::scalar(nan, mr), Value::scalar(nan, mr),
                Value::scalar(nan, mr), Value::scalar(nan, mr), Value::scalar(nan, mr));
        setRow6(tbl, 4u, 3u, Value::fromString("Total", mr), Value::scalar(nan, mr), Value::scalar(nan, mr),
                Value::scalar(nan, mr), Value::scalar(nan, mr), Value::scalar(nan, mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        Value nVec = Value::matrix(K, 1u, ValueType::DOUBLE, mr);
        Value mrVec = Value::matrix(K, 1u, ValueType::DOUBLE, mr);
        Value gnCell = Value::cell(K, 1u, mr);
        keel::for_each(kIdx.as_ref(), [&](keel::usize i) {
            nVec.doubleDataMut()[i] = keel::as<keel::f64>(counts[i]);
            mrVec.doubleDataMut()[i] = meanRanks[i];
            gnCell.cellAt(i) = Value::fromString(keel::format("{}", gnames[i]), mr);
        });
        Value st = Value::structure(mr);
        st.field("gnames") = keel::move(gnCell);
        st.field("n") = keel::move(nVec);
        st.field("source") = Value::fromString("kruskalwallis", mr);
        st.field("meanranks") = keel::move(mrVec);
        st.field("sumt") = Value::scalar(sumt, mr);
        st.field("chi2stat") = Value::scalar(H, mr);
        st.field("df") = Value::scalar(df, mr);
        outs[2] = keel::move(st);
    }
}

Value kruskalwallis(const Value &y, const Value &group, const Value &displayopt, keel::Allocator *mr)
{
    Value out;
    kruskalwallis(y, group, displayopt, {&out, 1u}, mr);
    return out;
}

// --- 5. friedman ---

void friedman(const Value &x, const Value &repsVal, const Value & /*displayopt*/,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 3, "friedman");
    requireRealData(x, "friedman", "x", 1);
    keel::i32 reps = 1;
    if (!repsVal.isUnset() && !repsVal.isEmpty() && !repsVal.isText())
        reps = argcheck::expectedPositiveInteger(argcheck::expectedReal(repsVal, 2, "reps", "friedman"), 2, "reps", "friedman");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::friedman(x.viewMatDouble(scratch), reps, scratch.allocator());
    if (!res) throw Error(keel::format("friedman: {}", keel::error_message(res.error())), 0, 0, "friedman", "", "numkit:friedman:failed");
    outs[0] = Value::scalar(res.value().p, mr);
    if (outs.size() > 1u) outs[1] = Value::scalar(res.value().q, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res.value().df, mr);
}

Value friedman(const Value &x, const Value &reps, const Value &displayopt, keel::Allocator *mr)
{
    Value out;
    friedman(x, reps, displayopt, {&out, 1u}, mr);
    return out;
}

// --- 6. dummyvar ---

Value dummyvar(const Value &group, keel::Allocator *mr)
{
    if (group.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    requireRealData(group, "dummyvar", "group", 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto gv = group.viewDouble(scratch);
    keel::Array<keel::f64> uniq(scratch.allocator());
    const keel::Error err = stem::stats::sorted_unique_finite(gv, uniq, scratch.allocator());
    if (!err.is_ok()) throw Error(keel::format("dummyvar: {}", keel::error_message(err)), 0, 0, "dummyvar", "", "numkit:dummyvar:failed");
    const keel::usize K = uniq.size();
    Value out = Value::matrix(gv.size(), K, ValueType::DOUBLE, mr);
    if (K == 0u) return out;

    keel::Array<keel::i32> grp1(gv.size(), 0, scratch.allocator());
    keel::Array<keel::usize> idx(gv.size(), scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    keel::for_each(idx.as_ref(), [&](keel::usize i) {
        if (keel::is_finite(gv[i]))
            grp1[i] = keel::as<keel::i32>(keel::lower_bound(uniq.begin(), uniq.end(), gv[i]) - uniq.begin()) + 1;
    });
    stem::stats::dummyvar_from_indices(
        grp1.as_ref(), K,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), gv.size() * K), gv.size(), K));
    return out;
}

} // namespace numkit::stats
