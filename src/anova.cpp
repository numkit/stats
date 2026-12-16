// src/anova.cpp — ANOVA, multiple comparisons, Kruskal-Wallis, Friedman & dummyvar.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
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

template <typename Fn>
void eachIndex(keel::usize n, keel::Allocator *alloc, Fn &&fn)
{
    if (n == 0u) return;
    keel::Array<keel::usize> idx(n, alloc);
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    keel::for_each(idx.as_ref(), fn);
}

[[nodiscard]] keel::String lowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

[[nodiscard]] keel::String trimRightSpaces(keel::String s, keel::Allocator *scratchAlloc)
{
    keel::usize trimmed = 0u;
    eachIndex(s.size(), scratchAlloc, [&](keel::usize idx) {
        if (s[idx] != ' ') trimmed = idx + 1u;
    });
    s.resize(trimmed);
    return s;
}

[[nodiscard]] keel::String formatNumLabel(keel::f64 v)
{
    char buf[64];
    if (keel::is_finite(v) && keel::floor(v) == v && keel::abs(v) < 1e15)
        return keel::String::from(keel::format_i64_to(keel::as<keel::i64>(v), buf));
    return keel::String::from(keel::format_f64_general_to(v, 5, buf));
}

void requireRealData(const Value &v, keel::StringRef fnName, keel::StringRef argName, keel::usize pos)
{
    if (v.isComplex() || v.isText() || (!v.isNumeric() && !v.isLogical()))
        argcheck::requireRealFloat(v, fnName, argName, keel::as<keel::i32>(pos));
}

[[nodiscard]] Value emptyDouble(keel::Allocator *mr)
{
    return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
}

[[nodiscard]] Value arrayToRow(keel::ArrayRef<keel::f64> src, keel::Allocator *mr)
{
    Value out = Value::matrix(1u, src.size(), ValueType::DOUBLE, mr);
    if (!src.empty()) keel::copy_n(src.data(), src.size(), out.dataMut<keel::f64>());
    return out;
}

void setRow6(Value &tbl, keel::usize rows, keel::usize r, Value c0, Value c1, Value c2,
             Value c3, Value c4, Value c5)
{
    cells::atMut(tbl, r + 0u * rows) = keel::move(c0);
    cells::atMut(tbl, r + 1u * rows) = keel::move(c1);
    cells::atMut(tbl, r + 2u * rows) = keel::move(c2);
    cells::atMut(tbl, r + 3u * rows) = keel::move(c3);
    cells::atMut(tbl, r + 4u * rows) = keel::move(c4);
    cells::atMut(tbl, r + 5u * rows) = keel::move(c5);
}

[[nodiscard]] bool isTextGrouping(const Value &g) noexcept
{
    if (g.isUnset() || g.isEmpty()) return false;
    if (g.isCell() || g.isString()) return true;
    return g.isChar() && g.dims().rows() > 1u;
}

void extractTextLabels(const Value &g, keel::StringRef fnName, keel::Allocator *scratchAlloc,
                       keel::Array<keel::String> &out)
{
    out.clear();
    if (g.isCell()) {
        out.reserve(g.numel());
        cells::forEach(g, [&](keel::usize, const Value &e) {
            if (!e.isText())
                throw Error(keel::format("{}: group cell elements must be text", fnName),
                            0, 0, fnName, "", keel::format("numkit:{}:badGroupCell", fnName));
            out.push_back(e.toString());
        });
        return;
    }
    if (g.isString()) {
        out.reserve(g.numel());
        eachIndex(g.numel(), scratchAlloc, [&](keel::usize i) {
            out.push_back(strings::elem(g, i).clone());
        });
        return;
    }
    if (g.isChar()) {
        const keel::usize R = g.dims().rows();
        out.reserve(R);
        eachIndex(R, scratchAlloc, [&](keel::usize r) {
            out.push_back(trimRightSpaces(charRow(g, r), scratchAlloc));
        });
    }
}

[[nodiscard]] Value buildGnamesCell(keel::ArrayRef<keel::f64> gCodes,
                                    const keel::Array<keel::String> &groupLabels,
                                    keel::Allocator *mr)
{
    const keel::usize K = gCodes.size();
    if (K == 0u) return cells::create(0u, 1u, mr);
    return cells::fromGrid(K, 1u, mr, [&](keel::usize r, keel::usize) {
        const keel::usize gi = keel::as<keel::usize>(gCodes[r]);
        if (!groupLabels.empty() && gi >= 1u && gi <= groupLabels.size()) {
            return Value::fromString(groupLabels[gi - 1u], mr);
        }
        return Value::fromString(formatNumLabel(gCodes[r]), mr);
    });
}

void resolveGroupedOrMatrix(const Value &y, const Value &group, keel::StringRef fnName,
                            keel::ArenaTemp &scratch, keel::Array<keel::f64> &yFlat,
                            keel::Array<keel::f64> &gFlat, keel::ArrayRef<keel::f64> &yRef,
                            keel::ArrayRef<keel::f64> &gRef, keel::Array<keel::String> &groupLabels,
                            bool &isMatrixNoNan)
{
    groupLabels.clear();
    isMatrixNoNan = false;
    const bool isMat = y.dims().rows() > 1u && y.dims().cols() > 1u;
    const bool hasTextGrp = isTextGrouping(group);
    const bool hasLegacyEmpty = group.isUnset() || group.isEmpty() || (group.isChar() && !hasTextGrp);

    if (isMat && hasTextGrp) {
        extractTextLabels(group, fnName, scratch.allocator(), groupLabels);
        if (groupLabels.size() == y.dims().cols()) {
            const auto xm = coerce::viewMatDouble(y, scratch);
            yFlat.resize(xm.rows() * xm.cols());
            gFlat.resize(xm.rows() * xm.cols());
            stem::stats::stack_cols_with_group(xm, yFlat.as_mut_ref(), gFlat.as_mut_ref());
            yRef = yFlat.as_ref();
            gRef = gFlat.as_ref();
            isMatrixNoNan = !keel::any_of(yRef, [](keel::f64 v) { return keel::is_nan(v); });
            return;
        }
        groupLabels.clear();
    }

    if (hasTextGrp) {
        keel::Array<keel::String> raw(scratch.allocator());
        extractTextLabels(group, fnName, scratch.allocator(), raw);
        if (raw.size() != y.numel())
            throw Error(keel::format("{}: y and group must have equal length", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:len", fnName));
        gFlat.clear();
        gFlat.reserve(raw.size());
        keel::for_each(raw, [&](const keel::String &lbl) {
            if (lbl.empty()) {
                gFlat.push_back(keel::kNaN);
                return;
            }
            const auto it = keel::find(groupLabels.begin(), groupLabels.end(), lbl);
            keel::usize idx = 0u;
            if (it == groupLabels.end()) {
                idx = groupLabels.size();
                groupLabels.push_back(lbl.clone());
            } else {
                idx = keel::as<keel::usize>(it - groupLabels.begin());
            }
            gFlat.push_back(keel::as<keel::f64>(idx + 1u));
        });
        yRef = coerce::viewDouble(y, scratch);
        gRef = gFlat.as_ref();
        return;
    }

    if (!hasLegacyEmpty) {
        requireRealData(group, fnName, "group", 2);
        if (group.numel() != y.numel())
            throw Error(keel::format("{}: y and group must have equal length", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:len", fnName));
        yRef = coerce::viewDouble(y, scratch);
        gRef = coerce::viewDouble(group, scratch);
        return;
    }

    if (isMat) {
        const auto xm = coerce::viewMatDouble(y, scratch);
        yFlat.resize(xm.rows() * xm.cols());
        gFlat.resize(xm.rows() * xm.cols());
        stem::stats::stack_cols_with_group(xm, yFlat.as_mut_ref(), gFlat.as_mut_ref());
        yRef = yFlat.as_ref();
        gRef = gFlat.as_ref();
        isMatrixNoNan = !keel::any_of(yRef, [](keel::f64 v) { return keel::is_nan(v); });
        return;
    }

    throw Error(keel::format("{}: vector y requires explicit group argument", fnName),
                0, 0, fnName, "", keel::format("numkit:{}:noGroup", fnName));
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
        if (lv == "scheffe") { out = McCorrection::Scheffe; return true; }
        return false;
    };
    McCorrection mt = McCorrection::TukeyKramer;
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
    keel::Array<keel::String> groupLabels(scratch.allocator());
    bool isMatrixNoNan = false;
    resolveGroupedOrMatrix(y, group, "anova1", scratch, yFlat, gFlat, yRef, gRef, groupLabels, isMatrixNoNan);

    stem::stats::Anova1Result res{};
    keel::Array<keel::f64> gnames(scratch.allocator()), counts(scratch.allocator()), means(scratch.allocator());
    keel::f64 sPooled = 0.0;
    const keel::Error err = stem::stats::anova1_from_arrays(
        yRef, gRef, res, &gnames, &counts, &means, &sPooled, scratch.allocator());
    if (!err.is_ok()) throw Error(keel::format("anova1: {}", keel::error_message(err)), 0, 0, "anova1", "", "numkit:anova1:failed");

    outs[0] = Value::scalar(res.p, mr);
    if (outs.size() > 1u) {
        const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
        Value tbl = cells::create(4u, 6u, mr);
        setRow6(tbl, 4u, 0u, Value::fromString("Source", mr), Value::fromString("SS", mr),
                Value::fromString("df", mr), Value::fromString("MS", mr),
                Value::fromString("F", mr), Value::fromString("Prob>F", mr));
        setRow6(tbl, 4u, 1u, Value::fromString(isMatrixNoNan ? "Columns" : "Groups", mr),
                Value::scalar(res.ss_between, mr), Value::scalar(res.df_between, mr),
                Value::scalar(res.df_between > 0.0 ? res.ss_between / res.df_between : nan, mr),
                Value::scalar(res.f, mr), Value::scalar(res.p, mr));
        setRow6(tbl, 4u, 2u, Value::fromString("Error", mr), Value::scalar(res.ss_within, mr),
                Value::scalar(res.df_within, mr),
                Value::scalar(res.df_within > 0.0 ? res.ss_within / res.df_within : nan, mr),
                emptyDouble(mr), emptyDouble(mr));
        setRow6(tbl, 4u, 3u, Value::fromString("Total", mr), Value::scalar(res.ss_between + res.ss_within, mr),
                Value::scalar(res.df_between + res.df_within, mr),
                emptyDouble(mr), emptyDouble(mr), emptyDouble(mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "gnames") = buildGnamesCell(gnames.as_ref(), groupLabels, mr);
        structs::fieldMut(st, "n") = arrayToRow(counts.as_ref(), mr);
        structs::fieldMut(st, "source") = Value::fromString("anova1", mr);
        structs::fieldMut(st, "means") = arrayToRow(means.as_ref(), mr);
        structs::fieldMut(st, "df") = Value::scalar(res.df_within, mr);
        structs::fieldMut(st, "s") = Value::scalar(sPooled, mr);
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

void multcompare(const Value &stats, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 4, "multcompare");
    if (!stats.isStruct() || !structs::hasField(stats, "means") || !structs::hasField(stats, "n") ||
        !structs::hasField(stats, "s") || !structs::hasField(stats, "df"))
        throw Error("multcompare: stats must contain means, n, s, and df",
                    0, 0, "multcompare", "", "numkit:multcompare:badStats");

    keel::f64 alpha = 0.05;
    auto ctype = stem::stats::McCorrection::TukeyKramer;
    parseMultcompareOptsRec(opts, 0u, alpha, ctype);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto means = coerce::viewDouble(structs::field(stats, "means"), scratch);
    const auto counts = coerce::viewDouble(structs::field(stats, "n"), scratch);
    const keel::f64 s = structs::field(stats, "s").toScalar();
    const keel::f64 df = structs::field(stats, "df").toScalar();
    const keel::usize k = means.size();
    const keel::usize npairs = (k >= 2u) ? (k * (k - 1u)) / 2u : 0u;

    if (npairs == 0u) {
        outs[0] = Value::matrix(0u, 6u, ValueType::DOUBLE, mr);
    } else {
        Value out = Value::matrix(npairs, 6u, ValueType::DOUBLE, mr);
        const keel::Error err = stem::stats::multcompare(
            means, counts, s, df, alpha, ctype,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), npairs * 6u), npairs, 6u));
        if (!err.is_ok()) throw Error(keel::format("multcompare: {}", keel::error_message(err)), 0, 0, "multcompare", "", "numkit:multcompare:failed");

        eachIndex(npairs, scratch.allocator(), [&](keel::usize r) {
            out.dataMut<keel::f64>()[r] += 1.0;
            out.dataMut<keel::f64>()[r + npairs] += 1.0;
        });
        outs[0] = keel::move(out);
    }

    if (outs.size() > 1u) {
        Value m = Value::matrix(k, 2u, ValueType::DOUBLE, mr);
        keel::f64 *md = m.dataMut<keel::f64>();
        eachIndex(k, scratch.allocator(), [&](keel::usize g) {
            md[g] = means[g];
            md[g + k] = (counts[g] > 0.0) ? (s / keel::sqrt(counts[g])) : keel::Limits<keel::f64>::quiet_nan();
        });
        outs[1] = keel::move(m);
    }
    if (outs.size() > 2u) {
        outs[2] = emptyDouble(mr);
    }
    if (outs.size() > 3u) {
        if (structs::hasField(stats, "gnames") && structs::field(stats, "gnames").isCell() && structs::field(stats, "gnames").numel() == k) {
            const Value &gn = structs::field(stats, "gnames");
            outs[3] = cells::fromGrid(k, 1u, mr, [&](keel::usize r, keel::usize) {
                return Value::fromString(cells::at(gn, r).toString(), mr);
            });
        } else {
            outs[3] = cells::fromGrid(k, 1u, mr, [&](keel::usize r, keel::usize) {
                return Value::fromString(formatNumLabel(keel::as<keel::f64>(r + 1u)), mr);
            });
        }
    }
}

Value multcompare(const Value &stats, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    multcompare(stats, opts, {&out, 1u}, mr);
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
        coerce::viewMatDouble(y, scratch), R, res, &rowMeans, &colMeans, scratch.allocator());
    if (!err.is_ok()) throw Error(keel::format("anova2: {}", keel::error_message(err)), 0, 0, "anova2", "", "numkit:anova2:failed");

    Value pV = Value::matrix(1u, (R > 1u) ? 3u : 2u, ValueType::DOUBLE, mr);
    pV.dataMut<keel::f64>()[0] = res.p_cols;
    pV.dataMut<keel::f64>()[1] = res.p_rows;
    if (R > 1u) pV.dataMut<keel::f64>()[2] = res.p_inter;
    outs[0] = keel::move(pV);

    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    if (outs.size() > 1u) {
        const keel::usize tblRows = (R > 1u) ? 6u : 5u;
        Value tbl = cells::create(tblRows, 6u, mr);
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
                emptyDouble(mr), emptyDouble(mr));
        setRow6(tbl, tblRows, errRow + 1u, Value::fromString("Total", mr),
                Value::scalar(res.ss_cols + res.ss_rows + res.ss_inter + res.ss_err, mr),
                Value::scalar(res.df_cols + res.df_rows + res.df_inter + res.df_err, mr),
                emptyDouble(mr), emptyDouble(mr), emptyDouble(mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        const keel::usize r = M / R;
        Value st = structs::create(mr);
        structs::fieldMut(st, "source") = Value::fromString("anova2", mr);
        structs::fieldMut(st, "sigmasq") = Value::scalar(res.df_err > 0.0 ? res.ss_err / res.df_err : nan, mr);
        structs::fieldMut(st, "colmeans") = arrayToRow(colMeans.as_ref(), mr);
        structs::fieldMut(st, "coln") = Value::scalar(keel::as<keel::f64>(r * R), mr);
        structs::fieldMut(st, "rowmeans") = arrayToRow(rowMeans.as_ref(), mr);
        structs::fieldMut(st, "rown") = Value::scalar(keel::as<keel::f64>(C * R), mr);
        structs::fieldMut(st, "inter") = Value::logicalScalar(R > 1u, mr);
        structs::fieldMut(st, "pval") = Value::scalar(res.p_inter, mr);
        structs::fieldMut(st, "df") = Value::scalar(res.df_err, mr);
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
    keel::Array<keel::String> groupLabels(scratch.allocator());
    bool isMatrixNoNan = false;
    resolveGroupedOrMatrix(y, group, "kruskalwallis", scratch, yFlat, gFlat, yRef, gRef, groupLabels, isMatrixNoNan);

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
        const keel::f64 rmean = 0.5 * (Nd + 1.0);
        const keel::f64 ssBetween = keel::max(0.0, sumR2 - Nd * rmean * rmean);
        const keel::f64 ssTotal = keel::max(0.0, (Nd * (Nd * Nd - 1.0) - sumt) / 12.0);
        const keel::f64 ssWithin = keel::max(0.0, ssTotal - ssBetween);
        const keel::f64 dfWithin = (N > K) ? keel::as<keel::f64>(N - K) : 0.0;
        const keel::f64 dfTotal = (N > 1u) ? keel::as<keel::f64>(N - 1u) : 0.0;
        const keel::f64 msBetween = (df > 0.0) ? (ssBetween / df) : nan;
        const keel::f64 msWithin = (dfWithin > 0.0) ? (ssWithin / dfWithin) : nan;

        Value tbl = cells::create(4u, 6u, mr);
        setRow6(tbl, 4u, 0u, Value::fromString("Source", mr), Value::fromString("SS", mr),
                Value::fromString("df", mr), Value::fromString("MS", mr),
                Value::fromString("Chi-sq", mr), Value::fromString("Prob>Chi-sq", mr));
        setRow6(tbl, 4u, 1u, Value::fromString(isMatrixNoNan ? "Columns" : "Groups", mr),
                Value::scalar(ssBetween, mr), Value::scalar(df, mr), Value::scalar(msBetween, mr),
                Value::scalar(H, mr), Value::scalar(p, mr));
        setRow6(tbl, 4u, 2u, Value::fromString("Error", mr), Value::scalar(ssWithin, mr),
                Value::scalar(dfWithin, mr), Value::scalar(msWithin, mr), emptyDouble(mr), emptyDouble(mr));
        setRow6(tbl, 4u, 3u, Value::fromString("Total", mr), Value::scalar(ssTotal, mr),
                Value::scalar(dfTotal, mr), emptyDouble(mr), emptyDouble(mr), emptyDouble(mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        Value nVec = Value::matrix(1u, K, ValueType::DOUBLE, mr);
        Value mrVec = Value::matrix(1u, K, ValueType::DOUBLE, mr);
        keel::for_each(kIdx.as_ref(), [&](keel::usize i) {
            nVec.dataMut<keel::f64>()[i] = keel::as<keel::f64>(counts[i]);
            mrVec.dataMut<keel::f64>()[i] = meanRanks[i];
        });
        Value st = structs::create(mr);
        structs::fieldMut(st, "gnames") = buildGnamesCell(keel::ArrayRef<keel::f64>(gnames.data(), K), groupLabels, mr);
        structs::fieldMut(st, "n") = keel::move(nVec);
        structs::fieldMut(st, "source") = Value::fromString("kruskalwallis", mr);
        structs::fieldMut(st, "meanranks") = keel::move(mrVec);
        structs::fieldMut(st, "sumt") = Value::scalar(sumt, mr);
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
    keel::Array<keel::f64> meanRanks(scratch.allocator());
    const auto res = stem::stats::friedman(coerce::viewMatDouble(x, scratch), reps, scratch.allocator(), &meanRanks);
    if (!res) throw Error(keel::format("friedman: {}", keel::error_message(res.error())), 0, 0, "friedman", "", "numkit:friedman:failed");

    const auto &r = res.value();
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    outs[0] = Value::scalar(r.p, mr);
    if (outs.size() > 1u) {
        Value tbl = cells::create(4u, 6u, mr);
        setRow6(tbl, 4u, 0u, Value::fromString("Source", mr), Value::fromString("SS", mr),
                Value::fromString("df", mr), Value::fromString("MS", mr),
                Value::fromString("Chi-sq", mr), Value::fromString("Prob>Chi-sq", mr));
        setRow6(tbl, 4u, 1u, Value::fromString("Columns", mr), Value::scalar(r.ss_cols, mr),
                Value::scalar(r.df, mr), Value::scalar(r.df > 0.0 ? r.ss_cols / r.df : nan, mr),
                Value::scalar(r.q, mr), Value::scalar(r.p, mr));
        setRow6(tbl, 4u, 2u, Value::fromString("Error", mr), Value::scalar(r.ss_err, mr),
                Value::scalar(r.df_err, mr), Value::scalar(r.df_err > 0.0 ? r.ss_err / r.df_err : nan, mr),
                emptyDouble(mr), emptyDouble(mr));
        setRow6(tbl, 4u, 3u, Value::fromString("Total", mr), Value::scalar(r.ss_tot, mr),
                Value::scalar(r.df_tot, mr), emptyDouble(mr), emptyDouble(mr), emptyDouble(mr));
        outs[1] = keel::move(tbl);
    }
    if (outs.size() > 2u) {
        Value st = structs::create(mr);
        structs::fieldMut(st, "source") = Value::fromString("friedman", mr);
        structs::fieldMut(st, "n") = Value::scalar(r.n_blocks, mr);
        structs::fieldMut(st, "meanranks") = arrayToRow(meanRanks.as_ref(), mr);
        structs::fieldMut(st, "sigma") = Value::scalar(r.sigma, mr);
        outs[2] = keel::move(st);
    }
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
    if (group.dims().ndim() > 2) {
        throw Error("dummyvar: N-D inputs are not supported", 0, 0, "dummyvar", "", "numkit:dummyvar:ndInput");
    }

    const bool isVec = group.dims().isVector() || group.isScalar();
    const keel::usize N = isVec ? group.numel() : group.dims().rows();
    const keel::usize G = isVec ? 1u : group.dims().cols();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto gv = coerce::viewDouble(group, scratch);
    keel::Array<keel::usize> kCols(G, keel::usize{0u}, scratch.allocator());
    keel::Array<keel::usize> rowIdx(N, scratch.allocator());
    keel::iota(rowIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> colIdx(G, scratch.allocator());
    keel::iota(colIdx.as_mut_ref(), keel::usize{0});

    keel::usize totalK = 0u;
    keel::for_each(colIdx.as_ref(), [&](keel::usize j) {
        const keel::f64 *colPtr = gv.data() + j * N;
        keel::usize maxK = 0u;
        keel::for_each(rowIdx.as_ref(), [&](keel::usize i) {
            const keel::f64 v = colPtr[i];
            if (keel::is_nan(v)) return;
            if (!keel::is_finite(v) || v < 1.0 || keel::floor(v) != v) {
                throw Error("dummyvar: group must contain finite positive integers",
                            0, 0, "dummyvar", "", "numkit:dummyvar:badGroup");
            }
            const keel::usize iv = keel::as<keel::usize>(v);
            if (iv > maxK) maxK = iv;
        });
        kCols[j] = maxK;
        totalK += maxK;
    });

    Value out = Value::matrix(N, totalK, ValueType::DOUBLE, mr);
    if (totalK == 0u) return out;

    keel::Array<keel::i32> grp1(N, 0, scratch.allocator());
    keel::usize colOff = 0u;
    keel::for_each(colIdx.as_ref(), [&](keel::usize j) {
        const keel::usize K = kCols[j];
        if (K == 0u) return;
        const keel::f64 *colPtr = gv.data() + j * N;
        keel::for_each(rowIdx.as_ref(), [&](keel::usize i) {
            const keel::f64 v = colPtr[i];
            grp1[i] = keel::is_nan(v) ? 0 : keel::as<keel::i32>(v);
        });
        stem::stats::dummyvar_from_indices(
            grp1.as_ref(), K,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>() + colOff * N, N * K), N, K));
        colOff += K;
    });
    return out;
}

} // namespace numkit::stats
