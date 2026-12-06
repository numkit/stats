// modules/stats/src/test/hypothesis.cpp — Hypothesis tests delegated to stem::stats

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <keel/utf8.h>
#include <numkit/stats/test/hypothesis.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "hypothesis_detail.hpp"

namespace numkit::stats {

namespace {

stem::stats::TestTail to_keel_tail(TestTail tail) noexcept
{
    switch (tail) {
        case TestTail::Both:  return stem::stats::TestTail::Both;
        case TestTail::Right: return stem::stats::TestTail::Right;
        case TestTail::Left:  return stem::stats::TestTail::Left;
    }
    return stem::stats::TestTail::Both;
}

void ttest_argcheck(const Value &x)
{
    if (x.numel() < 2)
        throw Error("ttest: need at least 2 samples", 0, 0, "ttest", "", "numkit:ttest:nsamples");
}

void ttest2_argcheck(const Value &x, const Value &y)
{
    if (x.numel() < 2 || y.numel() < 2)
        throw Error("ttest2: need at least 2 samples per group", 0, 0, "ttest2", "", "numkit:ttest2:nsamples");
}

void ztest_argcheck(keel::f64 sigma)
{
    if (sigma <= 0.0)
        throw Error("ztest: sigma must be positive", 0, 0, "ztest", "", "numkit:ztest:badsigma");
}

void vartest_argcheck(keel::f64 v)
{
    if (v <= 0.0)
        throw Error("vartest: v must be positive", 0, 0, "vartest", "", "numkit:vartest:badv");
}

void vartest2_argcheck(const Value &x, const Value &y)
{
    if (x.numel() < 2 || y.numel() < 2)
        throw Error("vartest2: need >= 2 samples per group and var(y) > 0", 0, 0, "vartest2", "", "numkit:vartest2:nsamples");
}

void copyRow(keel::ArrayRef<keel::f64> mat, keel::usize R, keel::usize C,
             keel::usize r, keel::Array<keel::f64> &buf)
{
    buf.resize(C);
    for (keel::usize c = 0; c < C; ++c)
        buf[c] = mat[r + c * R];
}

stem::stats::TTestResult run_ttest_slice(keel::ArrayRef<keel::f64> xv, keel::f64 m,
                                         keel::f64 alpha, TestTail tail)
{
    const auto res_r = stem::stats::ttest_1sample(xv, m, alpha, to_keel_tail(tail));
    if (!res_r.is_ok())
        throw Error("ttest: need at least 2 samples", 0, 0, "ttest", "", "numkit:ttest:nsamples");
    return *res_r;
}

stem::stats::TTest2Result run_ttest2_slice(keel::ArrayRef<keel::f64> xv,
                                           keel::ArrayRef<keel::f64> yv,
                                           keel::f64 alpha, TestTail tail, bool equal_var)
{
    const auto res_r = stem::stats::ttest_2sample(xv, yv, alpha, to_keel_tail(tail), equal_var);
    if (!res_r.is_ok())
        throw Error("ttest2: need at least 2 samples per group", 0, 0, "ttest2", "", "numkit:ttest2:nsamples");
    return *res_r;
}

stem::stats::ZTestResult run_ztest_slice(keel::ArrayRef<keel::f64> xv, keel::f64 m,
                                         keel::f64 sigma, keel::f64 alpha, TestTail tail)
{
    if (xv.empty())
        throw Error("ztest: need at least 1 sample", 0, 0, "ztest", "", "numkit:ztest:nsamples");
    return stem::stats::ztest_1sample(xv, m, sigma, alpha, to_keel_tail(tail))
        .value_or(stem::stats::ZTestResult{});
}

stem::stats::VarTestResult run_vartest_slice(keel::ArrayRef<keel::f64> xv, keel::f64 v,
                                             keel::f64 alpha, TestTail tail)
{
    if (xv.size() < 2)
        throw Error("vartest: need at least 2 samples", 0, 0, "vartest", "", "numkit:vartest:nsamples");
    return stem::stats::vartest_1sample(xv, v, alpha, to_keel_tail(tail))
        .value_or(stem::stats::VarTestResult{});
}

stem::stats::VarTest2Result run_vartest2_slice(keel::ArrayRef<keel::f64> xv,
                                               keel::ArrayRef<keel::f64> yv,
                                               keel::f64 alpha, TestTail tail)
{
    const auto res_r = stem::stats::vartest_2sample(xv, yv, alpha, to_keel_tail(tail));
    if (!res_r.is_ok())
        throw Error("vartest2: need >= 2 samples per group and var(y) > 0",
                    0, 0, "vartest2", "", "numkit:vartest2:nsamples");
    return *res_r;
}

} // namespace

// ════════════════════════════════════════════════════════════════════
// ttest — one-sample
// ════════════════════════════════════════════════════════════════════

keel::Tuple<Value, Value, Value, Value>
ttest_dim(const Value &x, keel::f64 m, keel::f64 alpha, TestTail tail, keel::i32 dim,
          keel::Allocator *mr)
{
    ttest_argcheck(x);
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);

    if (R <= 1 || C <= 1) {
        const keel::i32 nsDim = (R == 1 && C > 1) ? 2 : 1;
        if (dim == 0 || dim == nsDim) {
            const auto res = run_ttest_slice(xv, m, alpha, tail);
            Value stats = Value::structure(mr);
            stats.field("tstat") = Value::scalar(res.tstat, mr);
            stats.field("df")    = Value::scalar(res.df, mr);
            stats.field("sd")    = Value::scalar(res.sd, mr);
            return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                                    Value::scalar(res.p, mr),
                                    Value::fromRow<keel::f64>({res.ci_lo, res.ci_hi}, mr),
                                    keel::move(stats));
        }
    }
    const keel::i32 effDim = (dim == 0) ? 1 : dim;
    if (effDim == 1) {
        Value hOut     = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value pOut     = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value ciOut    = Value::matrix(2, C, ValueType::DOUBLE, mr);
        Value tstatOut = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value dfOut    = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value sdOut    = Value::matrix(1, C, ValueType::DOUBLE, mr);
        for (keel::usize c = 0; c < C; ++c) {
            const auto res = run_ttest_slice(xv.slice(c * R, R), m, alpha, tail);
            hOut.doubleDataMut()[c]            = keel::f64(res.h);
            pOut.doubleDataMut()[c]            = res.p;
            ciOut.doubleDataMut()[0 + 2 * c]   = res.ci_lo;
            ciOut.doubleDataMut()[1 + 2 * c]   = res.ci_hi;
            tstatOut.doubleDataMut()[c]        = res.tstat;
            dfOut.doubleDataMut()[c]           = res.df;
            sdOut.doubleDataMut()[c]           = res.sd;
        }
        Value stats = Value::structure(mr);
        stats.field("tstat") = keel::move(tstatOut);
        stats.field("df")    = keel::move(dfOut);
        stats.field("sd")    = keel::move(sdOut);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    if (effDim == 2) {
        Value hOut     = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value pOut     = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value ciOut    = Value::matrix(R, 2, ValueType::DOUBLE, mr);
        Value tstatOut = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value dfOut    = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value sdOut    = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        keel::Array<keel::f64> rowBuf(scratch.allocator());
        for (keel::usize r = 0; r < R; ++r) {
            copyRow(xv, R, C, r, rowBuf);
            const auto res = run_ttest_slice(rowBuf.as_ref(), m, alpha, tail);
            hOut.doubleDataMut()[r]         = keel::f64(res.h);
            pOut.doubleDataMut()[r]         = res.p;
            ciOut.doubleDataMut()[r]        = res.ci_lo;
            ciOut.doubleDataMut()[r + R]    = res.ci_hi;
            tstatOut.doubleDataMut()[r]     = res.tstat;
            dfOut.doubleDataMut()[r]        = res.df;
            sdOut.doubleDataMut()[r]        = res.sd;
        }
        Value stats = Value::structure(mr);
        stats.field("tstat") = keel::move(tstatOut);
        stats.field("df")    = keel::move(dfOut);
        stats.field("sd")    = keel::move(sdOut);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    throw Error("ttest: need at least 2 samples along operating dimension",
                0, 0, "ttest", "", "numkit:ttest:nsamples");
}

keel::Tuple<Value, Value, Value, Value>
ttest(const Value &x, keel::f64 m, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    ttest_argcheck(x);
    return ttest_dim(x, m, alpha, tail, 0, mr);
}

// ════════════════════════════════════════════════════════════════════
// ttest2 — two-sample
// ════════════════════════════════════════════════════════════════════

keel::Tuple<Value, Value, Value, Value>
ttest2_dim(const Value &x, const Value &y, keel::f64 alpha, TestTail tail,
           keel::StringRef vartype, keel::i32 dim, keel::Allocator *mr)
{
    ttest2_argcheck(x, y);
    const keel::usize Rx = x.dims().rows(), Cx = x.dims().cols();
    const keel::usize Ry = y.dims().rows(), Cy = y.dims().cols();
    const bool equalVar = (vartype == "equal");
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto yv = y.viewDouble(scratch);

    if ((Rx <= 1 || Cx <= 1) && (Ry <= 1 || Cy <= 1)) {
        const keel::i32 nsDim = (Rx == 1 && Cx > 1) ? 2 : 1;
        if (dim == 0 || dim == nsDim) {
            const auto res = run_ttest2_slice(xv, yv, alpha, tail, equalVar);
            Value sdVal = equalVar
                ? Value::scalar(res.sd_pooled, mr)
                : Value::fromRow<keel::f64>({res.sd_x, res.sd_y}, mr);
            Value stats = Value::structure(mr);
            stats.field("tstat") = Value::scalar(res.tstat, mr);
            stats.field("df")    = Value::scalar(res.df, mr);
            stats.field("sd")    = keel::move(sdVal);
            return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                                    Value::scalar(res.p, mr),
                                    Value::fromRow<keel::f64>({res.ci_lo, res.ci_hi}, mr),
                                    keel::move(stats));
        }
    }
    const keel::i32 effDim = (dim == 0) ? 1 : dim;
    if (effDim == 1) {
        if (Cx != Cy)
            throw Error("ttest2: X and Y must have the same number of columns along Dim=1",
                        0, 0, "ttest2", "", "numkit:ttest2:size");
        Value hOut     = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value pOut     = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value ciOut    = Value::matrix(2, Cx, ValueType::DOUBLE, mr);
        Value tstatOut = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value dfOut    = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value sdOut    = Value::matrix(equalVar ? 1 : 2, Cx, ValueType::DOUBLE, mr);
        for (keel::usize c = 0; c < Cx; ++c) {
            const auto res = run_ttest2_slice(xv.slice(c * Rx, Rx), yv.slice(c * Ry, Ry), alpha, tail, equalVar);
            hOut.doubleDataMut()[c]            = keel::f64(res.h);
            pOut.doubleDataMut()[c]            = res.p;
            ciOut.doubleDataMut()[0 + 2 * c]   = res.ci_lo;
            ciOut.doubleDataMut()[1 + 2 * c]   = res.ci_hi;
            tstatOut.doubleDataMut()[c]        = res.tstat;
            dfOut.doubleDataMut()[c]           = res.df;
            if (equalVar) {
                sdOut.doubleDataMut()[c] = res.sd_pooled;
            } else {
                sdOut.doubleDataMut()[0 + 2 * c] = res.sd_x;
                sdOut.doubleDataMut()[1 + 2 * c] = res.sd_y;
            }
        }
        Value stats = Value::structure(mr);
        stats.field("tstat") = keel::move(tstatOut);
        stats.field("df")    = keel::move(dfOut);
        stats.field("sd")    = keel::move(sdOut);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    if (effDim == 2) {
        if (Rx != Ry)
            throw Error("ttest2: X and Y must have the same number of rows along Dim=2",
                        0, 0, "ttest2", "", "numkit:ttest2:size");
        Value hOut     = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value pOut     = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value ciOut    = Value::matrix(Rx, 2, ValueType::DOUBLE, mr);
        Value tstatOut = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value dfOut    = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value sdOut    = Value::matrix(Rx, equalVar ? 1 : 2, ValueType::DOUBLE, mr);
        keel::Array<keel::f64> rxBuf(scratch.allocator()), ryBuf(scratch.allocator());
        for (keel::usize r = 0; r < Rx; ++r) {
            copyRow(xv, Rx, Cx, r, rxBuf);
            copyRow(yv, Ry, Cy, r, ryBuf);
            const auto res = run_ttest2_slice(rxBuf.as_ref(), ryBuf.as_ref(), alpha, tail, equalVar);
            hOut.doubleDataMut()[r]         = keel::f64(res.h);
            pOut.doubleDataMut()[r]         = res.p;
            ciOut.doubleDataMut()[r]        = res.ci_lo;
            ciOut.doubleDataMut()[r + Rx]   = res.ci_hi;
            tstatOut.doubleDataMut()[r]     = res.tstat;
            dfOut.doubleDataMut()[r]        = res.df;
            if (equalVar) {
                sdOut.doubleDataMut()[r] = res.sd_pooled;
            } else {
                sdOut.doubleDataMut()[r]        = res.sd_x;
                sdOut.doubleDataMut()[r + Rx]   = res.sd_y;
            }
        }
        Value stats = Value::structure(mr);
        stats.field("tstat") = keel::move(tstatOut);
        stats.field("df")    = keel::move(dfOut);
        stats.field("sd")    = keel::move(sdOut);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    throw Error("ttest2: need at least 2 samples per group", 0, 0, "ttest2", "", "numkit:ttest2:nsamples");
}

keel::Tuple<Value, Value, Value, Value>
ttest2(const Value &x, const Value &y, keel::f64 alpha, TestTail tail,
       keel::StringRef vartype, keel::Allocator *mr)
{
    ttest2_argcheck(x, y);
    return ttest2_dim(x, y, alpha, tail, vartype, 0, mr);
}

// ════════════════════════════════════════════════════════════════════
// ztest — known-σ
// ════════════════════════════════════════════════════════════════════

keel::Tuple<Value, Value, Value, Value>
ztest_dim(const Value &x, keel::f64 m, keel::f64 sigma, keel::f64 alpha, TestTail tail,
          keel::i32 dim, keel::Allocator *mr)
{
    ztest_argcheck(sigma);
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);

    if (R <= 1 || C <= 1) {
        const keel::i32 nsDim = (R == 1 && C > 1) ? 2 : 1;
        if (dim == 0 || dim == nsDim) {
            const auto res = run_ztest_slice(xv, m, sigma, alpha, tail);
            return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                                    Value::scalar(res.p, mr),
                                    Value::fromRow<keel::f64>({res.ci_lo, res.ci_hi}, mr),
                                    Value::scalar(res.zval, mr));
        }
    }
    const keel::i32 effDim = (dim == 0) ? 1 : dim;
    if (effDim == 1) {
        Value hOut  = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value pOut  = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value ciOut = Value::matrix(2, C, ValueType::DOUBLE, mr);
        Value zOut  = Value::matrix(1, C, ValueType::DOUBLE, mr);
        for (keel::usize c = 0; c < C; ++c) {
            const auto res = run_ztest_slice(xv.slice(c * R, R), m, sigma, alpha, tail);
            hOut.doubleDataMut()[c]            = keel::f64(res.h);
            pOut.doubleDataMut()[c]            = res.p;
            ciOut.doubleDataMut()[0 + 2 * c]   = res.ci_lo;
            ciOut.doubleDataMut()[1 + 2 * c]   = res.ci_hi;
            zOut.doubleDataMut()[c]            = res.zval;
        }
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(zOut));
    }
    if (effDim == 2) {
        Value hOut  = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value pOut  = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value ciOut = Value::matrix(R, 2, ValueType::DOUBLE, mr);
        Value zOut  = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        keel::Array<keel::f64> rowBuf(scratch.allocator());
        for (keel::usize r = 0; r < R; ++r) {
            copyRow(xv, R, C, r, rowBuf);
            const auto res = run_ztest_slice(rowBuf.as_ref(), m, sigma, alpha, tail);
            hOut.doubleDataMut()[r]         = keel::f64(res.h);
            pOut.doubleDataMut()[r]         = res.p;
            ciOut.doubleDataMut()[r]        = res.ci_lo;
            ciOut.doubleDataMut()[r + R]    = res.ci_hi;
            zOut.doubleDataMut()[r]         = res.zval;
        }
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(zOut));
    }
    throw Error("ztest: unsupported dimension", 0, 0, "ztest", "", "numkit:ztest:dim");
}

keel::Tuple<Value, Value, Value, Value>
ztest(const Value &x, keel::f64 m, keel::f64 sigma, keel::f64 alpha, TestTail tail,
      keel::Allocator *mr)
{
    ztest_argcheck(sigma);
    return ztest_dim(x, m, sigma, alpha, tail, 0, mr);
}

// ════════════════════════════════════════════════════════════════════
// vartest — chi-squared one-sample
// ════════════════════════════════════════════════════════════════════

keel::Tuple<Value, Value, Value, Value>
vartest_dim(const Value &x, keel::f64 v, keel::f64 alpha, TestTail tail, keel::i32 dim,
            keel::Allocator *mr)
{
    vartest_argcheck(v);
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);

    if (R <= 1 || C <= 1) {
        const keel::i32 nsDim = (R == 1 && C > 1) ? 2 : 1;
        if (dim == 0 || dim == nsDim) {
            const auto res = run_vartest_slice(xv, v, alpha, tail);
            Value stats = Value::structure(mr);
            stats.field("chisqstat") = Value::scalar(res.chisqstat, mr);
            stats.field("df")        = Value::scalar(res.df, mr);
            return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                                    Value::scalar(res.p, mr),
                                    Value::fromRow<keel::f64>({res.ci_lo, res.ci_hi}, mr),
                                    keel::move(stats));
        }
    }
    const keel::i32 effDim = (dim == 0) ? 1 : dim;
    if (effDim == 1) {
        Value hOut     = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value pOut     = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value ciOut    = Value::matrix(2, C, ValueType::DOUBLE, mr);
        Value chisqOut = Value::matrix(1, C, ValueType::DOUBLE, mr);
        Value dfOut    = Value::matrix(1, C, ValueType::DOUBLE, mr);
        for (keel::usize c = 0; c < C; ++c) {
            const auto res = run_vartest_slice(xv.slice(c * R, R), v, alpha, tail);
            hOut.doubleDataMut()[c]            = keel::f64(res.h);
            pOut.doubleDataMut()[c]            = res.p;
            ciOut.doubleDataMut()[0 + 2 * c]   = res.ci_lo;
            ciOut.doubleDataMut()[1 + 2 * c]   = res.ci_hi;
            chisqOut.doubleDataMut()[c]        = res.chisqstat;
            dfOut.doubleDataMut()[c]           = res.df;
        }
        Value stats = Value::structure(mr);
        stats.field("chisqstat") = keel::move(chisqOut);
        stats.field("df")        = keel::move(dfOut);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    if (effDim == 2) {
        Value hOut     = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value pOut     = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value ciOut    = Value::matrix(R, 2, ValueType::DOUBLE, mr);
        Value chisqOut = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        Value dfOut    = Value::matrix(R, 1, ValueType::DOUBLE, mr);
        keel::Array<keel::f64> rowBuf(scratch.allocator());
        for (keel::usize r = 0; r < R; ++r) {
            copyRow(xv, R, C, r, rowBuf);
            const auto res = run_vartest_slice(rowBuf.as_ref(), v, alpha, tail);
            hOut.doubleDataMut()[r]         = keel::f64(res.h);
            pOut.doubleDataMut()[r]         = res.p;
            ciOut.doubleDataMut()[r]        = res.ci_lo;
            ciOut.doubleDataMut()[r + R]    = res.ci_hi;
            chisqOut.doubleDataMut()[r]     = res.chisqstat;
            dfOut.doubleDataMut()[r]        = res.df;
        }
        Value stats = Value::structure(mr);
        stats.field("chisqstat") = keel::move(chisqOut);
        stats.field("df")        = keel::move(dfOut);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    throw Error("vartest: need at least 2 samples", 0, 0, "vartest", "", "numkit:vartest:nsamples");
}

keel::Tuple<Value, Value, Value, Value>
vartest(const Value &x, keel::f64 v, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    vartest_argcheck(v);
    return vartest_dim(x, v, alpha, tail, 0, mr);
}

// ════════════════════════════════════════════════════════════════════
// vartest2 — F-test for equal variances
// ════════════════════════════════════════════════════════════════════

keel::Tuple<Value, Value, Value, Value>
vartest2_dim(const Value &x, const Value &y, keel::f64 alpha, TestTail tail, keel::i32 dim,
             keel::Allocator *mr)
{
    vartest2_argcheck(x, y);
    const keel::usize Rx = x.dims().rows(), Cx = x.dims().cols();
    const keel::usize Ry = y.dims().rows(), Cy = y.dims().cols();
    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto yv = y.viewDouble(scratch);

    if ((Rx <= 1 || Cx <= 1) && (Ry <= 1 || Cy <= 1)) {
        const keel::i32 nsDim = (Rx == 1 && Cx > 1) ? 2 : 1;
        if (dim == 0 || dim == nsDim) {
            const auto res = run_vartest2_slice(xv, yv, alpha, tail);
            Value stats = Value::structure(mr);
            stats.field("fstat") = Value::scalar(res.fstat, mr);
            stats.field("df1")   = Value::scalar(res.df1, mr);
            stats.field("df2")   = Value::scalar(res.df2, mr);
            return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                                    Value::scalar(res.p, mr),
                                    Value::fromRow<keel::f64>({res.ci_lo, res.ci_hi}, mr),
                                    keel::move(stats));
        }
    }
    const keel::i32 effDim = (dim == 0) ? 1 : dim;
    if (effDim == 1) {
        if (Cx != Cy)
            throw Error("vartest2: X and Y must have the same number of columns along Dim=1",
                        0, 0, "vartest2", "", "numkit:vartest2:size");
        Value hOut   = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value pOut   = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value ciOut  = Value::matrix(2, Cx, ValueType::DOUBLE, mr);
        Value fOut   = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value df1Out = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        Value df2Out = Value::matrix(1, Cx, ValueType::DOUBLE, mr);
        for (keel::usize c = 0; c < Cx; ++c) {
            const auto res = run_vartest2_slice(xv.slice(c * Rx, Rx), yv.slice(c * Ry, Ry), alpha, tail);
            hOut.doubleDataMut()[c]            = keel::f64(res.h);
            pOut.doubleDataMut()[c]            = res.p;
            ciOut.doubleDataMut()[0 + 2 * c]   = res.ci_lo;
            ciOut.doubleDataMut()[1 + 2 * c]   = res.ci_hi;
            fOut.doubleDataMut()[c]            = res.fstat;
            df1Out.doubleDataMut()[c]          = res.df1;
            df2Out.doubleDataMut()[c]          = res.df2;
        }
        Value stats = Value::structure(mr);
        stats.field("fstat") = keel::move(fOut);
        stats.field("df1")   = keel::move(df1Out);
        stats.field("df2")   = keel::move(df2Out);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    if (effDim == 2) {
        if (Rx != Ry)
            throw Error("vartest2: X and Y must have the same number of rows along Dim=2",
                        0, 0, "vartest2", "", "numkit:vartest2:size");
        Value hOut   = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value pOut   = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value ciOut  = Value::matrix(Rx, 2, ValueType::DOUBLE, mr);
        Value fOut   = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value df1Out = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        Value df2Out = Value::matrix(Rx, 1, ValueType::DOUBLE, mr);
        keel::Array<keel::f64> rxBuf(scratch.allocator()), ryBuf(scratch.allocator());
        for (keel::usize r = 0; r < Rx; ++r) {
            copyRow(xv, Rx, Cx, r, rxBuf);
            copyRow(yv, Ry, Cy, r, ryBuf);
            const auto res = run_vartest2_slice(rxBuf.as_ref(), ryBuf.as_ref(), alpha, tail);
            hOut.doubleDataMut()[r]         = keel::f64(res.h);
            pOut.doubleDataMut()[r]         = res.p;
            ciOut.doubleDataMut()[r]        = res.ci_lo;
            ciOut.doubleDataMut()[r + Rx]   = res.ci_hi;
            fOut.doubleDataMut()[r]         = res.fstat;
            df1Out.doubleDataMut()[r]       = res.df1;
            df2Out.doubleDataMut()[r]       = res.df2;
        }
        Value stats = Value::structure(mr);
        stats.field("fstat") = keel::move(fOut);
        stats.field("df1")   = keel::move(df1Out);
        stats.field("df2")   = keel::move(df2Out);
        return keel::make_tuple(keel::move(hOut), keel::move(pOut), keel::move(ciOut), keel::move(stats));
    }
    throw Error("vartest2: need >= 2 samples per group and var(y) > 0",
                0, 0, "vartest2", "", "numkit:vartest2:nsamples");
}

keel::Tuple<Value, Value, Value, Value>
vartest2(const Value &x, const Value &y, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    vartest2_argcheck(x, y);
    return vartest2_dim(x, y, alpha, tail, 0, mr);
}

// ════════════════════════════════════════════════════════════════════
// kstest / kstest2 / jbtest / signtest / fishertest / chi2gof /
// vartestn / runstest / ranksum / signrank / ansaribradley / lillietest
// ════════════════════════════════════════════════════════════════════

keel::Tuple<Value, Value, Value, Value>
kstest(const Value &x, const Value &cdf, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    if (x.numel() < 1)
        throw Error("kstest: empty sample", 0, 0, "kstest", "", "numkit:kstest:nsamples");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);

    keel::ArrayRef<keel::f64> xg, fg;
    if (cdf.numel() >= 2) {
        const keel::usize rows = cdf.dims().rows();
        const auto cv = cdf.viewDouble(scratch);
        xg = cv.slice(0, rows);
        fg = cv.slice(rows, rows);
    }

    const stem::stats::KsTestResult res = stem::stats::kstest_1sample(
        xv, xg, fg, alpha, to_keel_tail(tail), scratch.allocator())
        .value_or(stem::stats::KsTestResult{});

    return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.p, mr),
                            Value::scalar(res.ksstat, mr),
                            Value::scalar(res.cv, mr));
}

keel::Tuple<Value, Value, Value, Value>
kstest2(const Value &x, const Value &y, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    if (x.numel() < 1 || y.numel() < 1)
        throw Error("kstest2: empty sample", 0, 0, "kstest2", "", "numkit:kstest2:nsamples");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::KsTestResult res = stem::stats::kstest_2sample(
        x.viewDouble(scratch), y.viewDouble(scratch), alpha, to_keel_tail(tail),
        scratch.allocator()).value_or(stem::stats::KsTestResult{});

    return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.p, mr),
                            Value::scalar(res.ksstat, mr),
                            Value::scalar(res.cv, mr));
}

keel::Tuple<Value, Value, Value, Value>
jbtest(const Value &x, keel::f64 alpha, keel::f64 mctol, keel::Allocator *mr)
{
    if (x.numel() < 4)
        throw Error("jbtest: need at least 4 samples", 0, 0, "jbtest", "", "numkit:jbtest:nsamples");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::JbTestResult res = stem::stats::jbtest(
        x.viewDouble(scratch), alpha, mctol, scratch.allocator())
        .value_or(stem::stats::JbTestResult{});

    return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.p, mr),
                            Value::scalar(res.jbstat, mr),
                            Value::scalar(res.cv, mr));
}

keel::Tuple<Value, Value, Value, Value>
jbtest(const Value &x, keel::f64 alpha, keel::Allocator *mr)
{
    return jbtest(x, alpha, keel::Limits<keel::f64>::quiet_nan(), mr);
}

keel::Tuple<Value, Value, Value>
signtest(const Value &x, const Value &y_or_m, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    const keel::usize Nx = x.numel();
    const bool paired = (!y_or_m.isEmpty() && !y_or_m.isScalar());
    if (paired && y_or_m.numel() != Nx)
        throw Error("signtest: X and Y must have the same length", 0, 0, "signtest", "", "numkit:signtest:size");
    const keel::f64 m0 = (paired || y_or_m.isEmpty()) ? 0.0 : y_or_m.toScalar();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto yv = paired ? y_or_m.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};

    const stem::stats::SignTestResult res = stem::stats::signtest(
        xv, yv, m0, alpha, to_keel_tail(tail)).value_or(stem::stats::SignTestResult{});

    return keel::make_tuple(Value::scalar(res.p, mr),
                            Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(keel::f64(res.sign), mr));
}

keel::Tuple<Value, Value, Value, Value, Value>
fishertest(const Value &T, keel::f64 alpha, TestTail tail, keel::Allocator *mr)
{
    if (T.dims().rows() != 2 || T.dims().cols() != 2)
        throw Error("fishertest: T must be a 2×2 matrix", 0, 0, "fishertest", "", "numkit:fishertest:size");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = T.viewDouble(scratch);
    const stem::stats::FisherTestResult res = stem::stats::fishertest(
        tv[0], tv[2], tv[1], tv[3], alpha, to_keel_tail(tail),
        scratch.allocator()).value_or(stem::stats::FisherTestResult{});

    return keel::make_tuple(Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.p, mr),
                            Value::scalar(res.odds_ratio, mr),
                            Value::scalar(res.ci_lo, mr),
                            Value::scalar(res.ci_hi, mr));
}

keel::Tuple<Value, Value, Value, Value>
chi2gof(const Value &observed, const Value &expected, keel::i32 nparams, keel::f64 alpha,
        keel::Allocator *mr)
{
    if (expected.numel() != observed.numel())
        throw Error("chi2gof: observed and expected must have same length", 0, 0, "chi2gof", "", "numkit:chi2gof:size");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::Chi2GofResult res = stem::stats::chi2gof_freq(
        observed.viewDouble(scratch), expected.viewDouble(scratch), nparams, alpha)
        .value_or(stem::stats::Chi2GofResult{});

    return keel::make_tuple(Value::scalar(res.p, mr),
                            Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.chi2stat, mr),
                            Value::scalar(res.df, mr));
}

keel::Tuple<Value, Value, Value, Value>
vartestn_full(const Value &x, const Value &group, keel::i32 test, keel::Allocator *mr)
{
    const keel::usize Nx = x.numel();
    if (Nx == 0 || group.numel() != Nx)
        throw Error("vartestn: x and group must be same length", 0, 0, "vartestn", "", "numkit:vartestn:size");

    stem::stats::VarTestNMethod method = stem::stats::VarTestNMethod::Bartlett;
    switch (test) {
        case 1: method = stem::stats::VarTestNMethod::LeveneQuadratic; break;
        case 2: method = stem::stats::VarTestNMethod::LeveneAbsolute;  break;
        case 3: method = stem::stats::VarTestNMethod::BrownForsythe;   break;
        case 4: method = stem::stats::VarTestNMethod::OBrien;          break;
        default: method = stem::stats::VarTestNMethod::Bartlett;       break;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::VarTestNResult res = stem::stats::vartestn(
        x.viewDouble(scratch), group.viewDouble(scratch), method,
        scratch.allocator()).value_or(stem::stats::VarTestNResult{});

    return keel::make_tuple(Value::scalar(res.p, mr),
                            Value::scalar(res.stat, mr),
                            Value::scalar(res.df1, mr),
                            Value::scalar(res.df2, mr));
}

keel::Tuple<Value, Value, Value>
vartestn(const Value &x, const Value &group, keel::f64 /*alpha*/, keel::Allocator *mr)
{
    auto [p, stat, df1, df2] = vartestn_full(x, group, 0, mr);
    (void)df2;
    return keel::make_tuple(keel::move(p), keel::move(stat), keel::move(df1));
}

keel::Tuple<Value, Value, Value, Value, Value, Value>
runstest(const Value &x, keel::f64 v_in, keel::f64 alpha, TestTail tail,
         keel::StringRef method_in, keel::Allocator *mr)
{
    keel::String method = keel::String::from(method_in);
    method.to_ascii_lower_in_place();
    const bool exact = (method != "approximate");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::RunsTestResult res = stem::stats::runstest(
        x.viewDouble(scratch), v_in, alpha, to_keel_tail(tail), exact,
        scratch.allocator()).value_or(stem::stats::RunsTestResult{});

    return keel::make_tuple(Value::scalar(res.p, mr),
                            Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(keel::f64(res.nruns), mr),
                            Value::scalar(keel::f64(res.n1), mr),
                            Value::scalar(keel::f64(res.n0), mr),
                            Value::scalar(res.zval, mr));
}

keel::Tuple<Value, Value, Value, Value>
ranksum(const Value &x, const Value &y, keel::f64 alpha, TestTail tail,
        keel::StringRef method_in, keel::Allocator *mr)
{
    keel::String method = keel::String::from(method_in);
    method.to_ascii_lower_in_place();
    stem::stats::RankMethod method_mode = stem::stats::RankMethod::Auto;
    if (method == "exact")            method_mode = stem::stats::RankMethod::Exact;
    else if (method == "approximate") method_mode = stem::stats::RankMethod::Approximate;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::RankTestResult res = stem::stats::ranksum(
        x.viewDouble(scratch), y.viewDouble(scratch), alpha, to_keel_tail(tail),
        method_mode, scratch.allocator()).value_or(stem::stats::RankTestResult{});

    return keel::make_tuple(Value::scalar(res.p, mr),
                            Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.stat, mr),
                            Value::scalar(res.zval, mr));
}

keel::Tuple<Value, Value, Value, Value>
signrank(const Value &x, const Value &y_or_m, keel::f64 alpha, TestTail tail,
         keel::StringRef method_in, keel::Allocator *mr)
{
    const keel::usize Nx = x.numel();
    const bool paired = (!y_or_m.isEmpty() && !y_or_m.isScalar());
    if (paired && y_or_m.numel() != Nx)
        throw Error("signrank: X and Y must have the same length", 0, 0, "signrank", "", "numkit:signrank:size");
    const keel::f64 m0 = (paired || y_or_m.isEmpty()) ? 0.0 : y_or_m.toScalar();

    keel::String method = keel::String::from(method_in);
    method.to_ascii_lower_in_place();
    stem::stats::RankMethod method_mode = stem::stats::RankMethod::Auto;
    if (method == "exact")            method_mode = stem::stats::RankMethod::Exact;
    else if (method == "approximate") method_mode = stem::stats::RankMethod::Approximate;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const auto yv = paired ? y_or_m.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};

    const stem::stats::RankTestResult res = stem::stats::signrank(
        xv, yv, m0, alpha, to_keel_tail(tail),
        method_mode, scratch.allocator()).value_or(stem::stats::RankTestResult{});

    return keel::make_tuple(Value::scalar(res.p, mr),
                            Value::scalar(keel::f64(res.h), mr),
                            Value::scalar(res.stat, mr),
                            Value::scalar(res.zval, mr));
}

keel::Tuple<Value, Value, Value, Value>
ansaribradley(const Value &x, const Value &y, keel::f64 alpha, TestTail tail,
              keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::stats::RankTestResult res = stem::stats::ansaribradley(
        x.viewDouble(scratch), y.viewDouble(scratch), alpha, to_keel_tail(tail),
        scratch.allocator()).value_or(stem::stats::RankTestResult{});

    return keel::make_tuple(Value::scalar(keel::as<keel::f64>(res.h), mr),
                            Value::scalar(res.p, mr),
                            Value::scalar(res.stat, mr),
                            Value::scalar(res.zval, mr));
}

keel::Tuple<Value, Value, Value, Value>
lillietest(const Value &X, keel::f64 alpha, keel::Allocator *mr)
{
    if (X.numel() < 4)
        throw Error("lillietest: sample size must be >= 4", 0, 0, "lillietest", "", "numkit:lillietest:nsamples");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw Error("lillietest: alpha must be in (0, 1)", 0, 0, "lillietest", "", "numkit:lillietest:alpha");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res_r = stem::stats::lillietest(X.viewDouble(scratch), alpha, scratch.allocator());
    if (res_r.is_err() && res_r.error().code == keel::ErrorCode::Singular)
        throw Error("lillietest: sample has zero variance", 0, 0, "lillietest", "", "numkit:lillietest:zeroVar");
    const stem::stats::LillieTestResult res = res_r.value_or(stem::stats::LillieTestResult{});

    return keel::make_tuple(Value::scalar(keel::as<keel::f64>(res.h), mr),
                            Value::scalar(res.p, mr),
                            Value::scalar(res.kstat, mr),
                            Value::scalar(res.cv, mr));
}

} // namespace numkit::stats
