// src/dist_multivariate.cpp — Multivariate distributions & copulas (12 functions).

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/linalg/matfun.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/struct_ops.hpp>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

constexpr keel::f64 kCopulaTol = 1e-9;

[[noreturn]] void fail(keel::StringRef fn, keel::StringRef tag, keel::StringRef msg)
{
    throw Error(msg, 0, 0, fn, "", keel::format("numkit:{}:{}", fn, tag));
}

[[nodiscard]] bool isMatrixValue(const Value &v) noexcept
{
    return v.dims().ndim() <= 2u && v.numel() > 0u;
}

[[nodiscard]] keel::Array<keel::f64> replicateRowColMajor(
    keel::ArrayRef<keel::f64> row, keel::usize nRows, keel::usize d, keel::Allocator *alloc)
{
    keel::Array<keel::f64> buf(nRows * d, 0.0, alloc);
    keel::Array<keel::usize> cols(d, alloc);
    keel::iota(cols.as_mut_ref(), keel::usize{0});
    keel::for_each(cols.as_ref(), [&](keel::usize j) {
        keel::fill_n(buf.data() + j * nRows, nRows, row[j]);
    });
    return buf;
}

[[nodiscard]] keel::Array<keel::f64> buildDiagUpperFactor(
    keel::ArrayRef<keel::f64> diagVar, keel::usize d, keel::StringRef fn, keel::Allocator *alloc)
{
    if (!keel::all_of(diagVar, [](keel::f64 v) noexcept { return v >= 0.0; }))
        fail(fn, "badDiagSigma",
             keel::format("{}: all elements of diagonal SIGMA must be non-negative.", fn));
    keel::Array<keel::f64> tMat(d * d, 0.0, alloc);
    keel::Array<keel::usize> idx(d, alloc);
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    keel::for_each(idx.as_ref(), [&](keel::usize j) { tMat[j + j * d] = keel::sqrt(diagVar[j]); });
    return tMat;
}

[[nodiscard]] stem::stats::CopulaFamily parseCopulaFamily(const Value &family, keel::StringRef fn)
{
    if (!family.isText()) fail(fn, "badFamily", keel::format("{}: family must be a string.", fn));
    keel::String fam = family.toString();
    fam.to_ascii_lower_in_place();
    if (fam == "gaussian") return stem::stats::CopulaFamily::Gaussian;
    if (fam == "t")        return stem::stats::CopulaFamily::T;
    if (fam == "clayton")  return stem::stats::CopulaFamily::Clayton;
    if (fam == "frank")    return stem::stats::CopulaFamily::Frank;
    if (fam == "gumbel")   return stem::stats::CopulaFamily::Gumbel;
    fail(fn, "badFamily", keel::format("{}: unknown family '{}'.", fn, family.toString()));
}

[[nodiscard]] keel::ArrayRef<keel::f64> validateCopulaU(
    const Value &u, keel::usize dExpected, keel::StringRef fn,
    keel::ArenaTemp &scratch, keel::usize &nOut, keel::usize &dOut)
{
    if (u.isScalar()) {
        if (dExpected != 1u) fail(fn, "shapeU", keel::format("{}: U has wrong shape.", fn));
        nOut = 1u;
        dOut = 1u;
    } else if (u.dims().rows() == 1u) {
        nOut = 1u;
        dOut = u.dims().cols();
    } else {
        nOut = u.dims().rows();
        dOut = u.dims().cols();
    }
    if (dExpected > 0u && dOut != dExpected)
        fail(fn, "dimU", keel::format("{}: U has {} columns, expected {}.", fn, dOut, dExpected));
    const auto uv = coerce::viewDouble(u, scratch);
    if (!keel::all_of(uv, [](keel::f64 v) noexcept { return v > 0.0 && v < 1.0; }))
        fail(fn, "rangeU", keel::format("{}: U entries must lie in (0, 1).", fn));
    return uv;
}

[[nodiscard]] keel::ArrayRef<keel::f64> validateCopulaCorr(
    const Value &param, keel::usize d, keel::StringRef fn, keel::ArenaTemp &scratch)
{
    if (param.isScalar() && d == 2u) {
        const auto pv = coerce::viewDouble(param, scratch);
        if (!(pv[0] > -1.0 && pv[0] < 1.0))
            fail(fn, "Rrange", keel::format("{}: correlation must lie in (-1, 1).", fn));
        return pv;
    }
    if (param.dims().rows() != param.dims().cols() || param.dims().rows() != d || d < 2u)
        fail(fn, "dimR", keel::format("{}: R must be a square d x d matrix with d >= 2.", fn));
    const auto rv = coerce::viewDouble(param, scratch);
    keel::Array<keel::usize> idx(d * d, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    bool diagBad = false;
    bool symBad = false;
    keel::for_each(idx.as_ref(), [&](keel::usize k) {
        const keel::usize r = k % d;
        const keel::usize c = k / d;
        if (r == c && !(keel::abs(rv[k] - 1.0) <= kCopulaTol)) diagBad = true;
        if (r > c && !(keel::abs(rv[k] - rv[c + r * d]) <= kCopulaTol)) symBad = true;
    });
    if (diagBad) fail(fn, "Rdiag", keel::format("{}: R must have unit diagonal.", fn));
    if (symBad) fail(fn, "Rsym", keel::format("{}: R must be symmetric.", fn));
    return rv;
}

Value copulaEvalCommon(bool isPdf, const Value &family, const Value &u, const Value &param,
                       keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::StringRef fn = isPdf ? keel::StringRef("copulapdf") : keel::StringRef("copulacdf");
    const auto fam = parseCopulaFamily(family, fn);
    keel::f64 df = 0.0;
    if (fam == stem::stats::CopulaFamily::T) {
        if (opts.empty() || opts[0].isUnset() || opts[0].isEmpty())
            fail(fn, "nuMissing", keel::format("{} 't': requires nu (4th arg).", fn));
        df = opts[0].toScalar();
        if (!(df > 0.0)) fail(fn, "badNu", keel::format("{}: nu must be positive.", fn));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize n = 0u;
    keel::usize d = 0u;
    keel::ArrayRef<keel::f64> uv, pv;
    if (fam == stem::stats::CopulaFamily::Gaussian || fam == stem::stats::CopulaFamily::T) {
        const keel::usize dParam = param.isScalar() ? 2u : param.dims().rows();
        uv = validateCopulaU(u, dParam < 2u ? 2u : dParam, fn, scratch, n, d);
        pv = validateCopulaCorr(param, d, fn, scratch);
    } else {
        uv = validateCopulaU(u, 2u, fn, scratch, n, d);
        if (param.numel() != 1u)
            fail(fn, "badAlpha", keel::format("{}: scalar parameter expected.", fn));
        pv = coerce::viewDouble(param, scratch);
        const keel::f64 alpha = pv[0];
        if (fam == stem::stats::CopulaFamily::Clayton && !(alpha > 0.0))
            fail(fn, "badAlpha", keel::format("{}: Clayton alpha must be > 0.", fn));
        if (!isPdf && fam == stem::stats::CopulaFamily::Frank && alpha == 0.0)
            fail(fn, "badAlpha", keel::format("{}: Frank alpha must be non-zero.", fn));
        if (fam == stem::stats::CopulaFamily::Gumbel && !(alpha >= 1.0))
            fail(fn, "badAlpha", keel::format("{}: Gumbel alpha must be >= 1.", fn));
    }

    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    const keel::MatRef<keel::f64> uMat(uv, n, d);
    const keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), n);
    const keel::Error err = isPdf
        ? stem::stats::copula_pdf_batch(fam, uMat, pv, df, outRef, scratch.allocator())
        : stem::stats::copula_cdf_batch(fam, uMat, pv, df, 0u, 0.0, outRef, scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        fail(fn, "notPD", keel::format("{}: R must be positive definite.", fn));
    if (err.is_err())
        fail(fn, "invalidInput", keel::format("{}: invalid copula input.", fn));
    return out;
}

void parseMvncdfOptionsStruct(const Value &opts, keel::usize &maxFunEvals, keel::f64 &tolFun)
{
    if (!opts.isStruct()) return;
    const auto &fields = structs::fields(opts);
    keel::for_each(structs::fieldNamesInOrder(opts), [&](const auto &fname) {
        keel::String k = keel::String::from(fname.as_ref());
        k.to_ascii_lower_in_place();
        const Value *fv = fields.get(fname);
        if (!fv || fv->isEmpty() || !fv->isNumeric()) return;
        const keel::f64 v = fv->toScalar();
        if (k == "tolfun" && v > 0.0 && keel::is_finite(v)) tolFun = v;
        if (k == "maxfunevals" && v >= 100.0 && keel::is_finite(v))
            maxFunEvals = keel::as<keel::usize>(v);
    });
}

void wishrndCommon(bool inverseWishart, const Value &scaleMat, const Value &df,
                   const Value &factorIn, sys::RngContext *rng,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::StringRef fn = inverseWishart ? keel::StringRef("iwishrnd") : keel::StringRef("wishrnd");
    if (scaleMat.dims().rows() != scaleMat.dims().cols())
        fail(fn, "notSquare", keel::format("{}: scale matrix must be square.", fn));
    const keel::usize dim = scaleMat.dims().rows();
    if (dim == 0u) {
        if (!outs.empty()) outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }
    const keel::f64 dfVal = df.toScalar();
    if (!(dfVal > keel::as<keel::f64>(dim) - 1.0) || !keel::is_finite(dfVal))
        fail(fn, "badDf", keel::format("{}: df must exceed p - 1.", fn));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    detail::LocalRngBridge rngBridge(rng);
    const bool hasFactor = !factorIn.isUnset() && !factorIn.isEmpty();
    const bool wantFactor = (outs.size() >= 2u);
    Value outW = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
    keel::MutMatRef<keel::f64> wRef({outW.dataMut<keel::f64>(), dim * dim}, dim, dim);

    if (hasFactor) {
        if (factorIn.dims().rows() != dim || factorIn.dims().cols() != dim)
            fail(fn, inverseWishart ? "shapeDI" : "shapeD", keel::format("{}: factor must be p x p.", fn));
        const auto fv = coerce::viewDouble(factorIn, scratch);
        const keel::Error err = stem::stats::wishrnd_sample(
            keel::MatRef<keel::f64>(fv, dim, dim), true, dfVal, inverseWishart,
            rngBridge.streams(), wRef, scratch.allocator());
        if (err.is_err()) fail(fn, "notPD", keel::format("{}: invalid Cholesky factor.", fn));
        if (!outs.empty()) outs[0] = keel::move(outW);
        if (wantFactor) {
            Value outF = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
            keel::copy_n(fv.data(), dim * dim, outF.dataMut<keel::f64>());
            outs[1] = keel::move(outF);
        }
        return;
    }

    const auto sv = coerce::viewDouble(scaleMat, scratch);
    const keel::MatRef<keel::f64> sRef(sv, dim, dim);
    if (!wantFactor) {
        const keel::Error err = stem::stats::wishrnd_sample(
            sRef, false, dfVal, inverseWishart, rngBridge.streams(), wRef, scratch.allocator());
        if (err.is_err())
            fail(fn, "notPD", keel::format("{}: scale matrix must be symmetric positive definite.", fn));
        if (!outs.empty()) outs[0] = keel::move(outW);
        return;
    }

    if (!stem::stats::is_symmetric_matrix(sRef))
        fail(fn, "notPD", keel::format("{}: scale matrix must be symmetric positive definite.", fn));
    Value outF = Value::matrix(dim, dim, ValueType::DOUBLE, mr);
    keel::f64 *fd = outF.dataMut<keel::f64>();
    if (!inverseWishart) {
        if (keel::linalg::cholesky_upper_checked(
                sRef, keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(fd, dim * dim), dim, dim)) != 0u)
            fail("wishrnd", "notPD", "wishrnd: Sigma must be positive definite.");
    } else {
        keel::Array<keel::f64> invTau(dim * dim, 0.0, scratch.allocator());
        if (!keel::linalg::batch_inv(sv, dim, 0u, 1u, invTau.as_mut_ref(), scratch.allocator()))
            fail("iwishrnd", "notPD", "iwishrnd: Tau must be symmetric positive definite.");
        keel::Array<keel::f64> rUp(dim * dim, 0.0, scratch.allocator());
        const keel::MatRef<keel::f64> invRef(invTau.as_ref(), dim, dim);
        const keel::MutMatRef<keel::f64> rUpMut(rUp.as_mut_ref(), dim, dim);
        if (keel::linalg::cholesky_upper_checked(invRef, rUpMut) != 0u)
            fail("iwishrnd", "notPD", "iwishrnd: Tau must be symmetric positive definite.");
        keel::linalg::conj_transpose_square(
            keel::MatRef<keel::f64>(rUp.as_ref(), dim, dim),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(fd, dim * dim), dim, dim));
    }
    const keel::Error err = stem::stats::wishrnd_sample(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(fd, dim * dim), dim, dim), true, dfVal, inverseWishart,
        rngBridge.streams(), wRef, scratch.allocator());
    if (err.is_err()) fail(fn, "notPD", keel::format("{}: sampling failed.", fn));
    if (!outs.empty()) outs[0] = keel::move(outW);
    outs[1] = keel::move(outF);
}

} // namespace

Value mvnpdf(const Value &x, const Value &mu, const Value &sigma, keel::Allocator *mr)
{
    if (!isMatrixValue(x))
        fail("mvnpdf", "invalidData",
             keel::format("mvnpdf: X must be a non-empty matrix (got a {} array).", mtypeName(x.type())));
    keel::usize n = x.dims().dim(0);
    keel::usize d = x.dims().dim(1);
    if (d < 1u) fail("mvnpdf", "tooFewDimensions", "mvnpdf: X must have at least one column.");

    bool single = (x.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> xView = coerce::viewDouble(x, scratch);
    keel::Array<keel::f64> xBuf(scratch.allocator());

    keel::MatRef<keel::f64> muMat{};
    if (!mu.isUnset() && !mu.isEmpty()) {
        if (mu.isScalar()) {
            muMat = keel::MatRef<keel::f64>(coerce::viewDouble(mu, scratch), 1u, 1u);
        } else if (isMatrixValue(mu)) {
            const keel::usize n2 = mu.dims().dim(0);
            const keel::usize d2 = mu.dims().dim(1);
            if (d2 != d)
                fail("mvnpdf", "colSizeMismatch",
                     keel::format("mvnpdf: X and MU must have same columns (X={}, MU={}).", d, d2));
            const auto muView = coerce::viewDouble(mu, scratch);
            if (n2 == 1u || n2 == n) {
                muMat = keel::MatRef<keel::f64>(muView, n2, d2);
            } else if (n == 1u) {
                xBuf = replicateRowColMajor(xView, n2, d, scratch.allocator());
                xView = xBuf.as_ref();
                n = n2;
                muMat = keel::MatRef<keel::f64>(muView, n2, d2);
            } else {
                fail("mvnpdf", "rowSizeMismatch",
                     keel::format("mvnpdf: MU row count mismatch (X={}, MU={}).", n, n2));
            }
        } else {
            fail("mvnpdf", "badMu", "mvnpdf: MU must be a scalar or a matrix.");
        }
        single = single || (mu.type() == ValueType::SINGLE);
    }

    keel::i32 sigmaMode = 0;
    keel::usize pages = 1u;
    keel::ArrayRef<keel::f64> sigAll{};
    if (sigma.isUnset() || sigma.isEmpty()) {
        if (d == 1u && x.numel() > 1u) { d = n; n = 1u; }
    } else {
        keel::usize sz1 = sigma.dims().dim(0);
        const keel::usize sz2 = sigma.dims().dim(1);
        const bool sigmaIsDiag = (sigma.dims().ndim() <= 2u && sz1 == 1u && sz2 > 1u);
        if (sigmaIsDiag) sz1 = sz2;
        if (!sigmaIsDiag && d == 1u && x.numel() > 1u && sz1 == n) { d = n; n = 1u; }
        single = single || (sigma.type() == ValueType::SINGLE);
        pages = (sigma.dims().ndim() >= 3u) ? sigma.dims().dim(2) : 1u;
        sigAll = coerce::viewDouble(sigma, scratch);

        if (pages == 1u) {
            if (sz1 != sz2)
                fail("mvnpdf", "badCovariance",
                     "mvnpdf: SIGMA must be square, a diagonal row, or a 3-D stack.");
            if (sz1 != d)
                fail("mvnpdf", "covSizeMismatch",
                     keel::format("mvnpdf: SIGMA must be {}-by-{} to match X (got {}-by-{}).", d, d, sz1, sz2));
            if (sigmaIsDiag && !keel::all_of(sigAll.slice(0u, d), [](keel::f64 v) noexcept { return v > 0.0; }))
                fail("mvnpdf", "badDiagSigma", "mvnpdf: all elements of diagonal SIGMA must be positive.");
            sigmaMode = sigmaIsDiag ? 1 : 2;
        } else {
            if (n == 1u) {
                xBuf = replicateRowColMajor(xView, pages, d, scratch.allocator());
                xView = xBuf.as_ref();
                n = pages;
            }
            if (sz1 != sz2)
                fail("mvnpdf", "badCovarianceMultiple",
                     "mvnpdf: SIGMA must be square, a diagonal row, or a 3-D stack.");
            if (sz1 != d)
                fail("mvnpdf", "covSizeMismatchMultiple",
                     keel::format("mvnpdf: each SIGMA page must be {}-by-{} to match X.", d, d));
            if (pages != n)
                fail("mvnpdf", "covSizeMismatchPages",
                     keel::format("mvnpdf: SIGMA pages ({}) must match X rows ({}).", pages, n));
            if (sigmaIsDiag && !keel::all_of(sigAll, [](keel::f64 v) noexcept { return v > 0.0; }))
                fail("mvnpdf", "badDiagSigma", "mvnpdf: all elements of diagonal SIGMA must be positive.");
            sigmaMode = sigmaIsDiag ? 1 : 3;
        }
    }

    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    const keel::Error err = stem::stats::mvnpdf_batch(
        keel::MatRef<keel::f64>(xView, n, d), muMat, sigAll, sigmaMode,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n), scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        fail("mvnpdf", pages > 1u ? "badMatrixSigmaMultiple" : "badMatrixSigma",
             "mvnpdf: SIGMA must be a square, symmetric, positive semi-definite matrix.");
    return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
}

void mvnrnd(const Value &mu, const Value &sigma, const Value &cases, const Value &t,
            sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (mu.isUnset() || mu.isEmpty() || sigma.isUnset() || sigma.isEmpty())
        fail("mvnrnd", "tooFewInputs", "mvnrnd: requires MU and SIGMA.");
    if (!isMatrixValue(mu)) fail("mvnrnd", "badMu", "mvnrnd: MU must be a matrix.");
    if (sigma.dims().ndim() > 3u) fail("mvnrnd", "badSigma", "mvnrnd: SIGMA must be <= 3-D.");

    const bool hasCases = !cases.isUnset() && !cases.isEmpty();
    keel::i64 casesN = -1;
    if (hasCases) {
        const keel::f64 nReal = argcheck::expectedReal(cases, 3, "n", "mvnrnd");
        if (keel::is_nan(nReal) || nReal != keel::floor(nReal))
            fail("mvnrnd", "badCases", keel::format("mvnrnd: n must be an integer scalar (got {}).", nReal));
        casesN = keel::as<keel::i64>(nReal);
    }

    keel::usize n = mu.dims().dim(0);
    keel::usize d = mu.dims().dim(1);
    keel::usize sz1 = sigma.dims().dim(0);
    const keel::usize sz2 = sigma.dims().dim(1);
    const bool sigmaIsDiag = (sigma.dims().ndim() <= 2u && sz1 == 1u && sz2 > 1u);
    if (sigmaIsDiag) sz1 = sz2;
    const bool flipMu = (d == 1u && sz1 == n && !sigmaIsDiag);
    const keel::usize muRows = flipMu ? 1u : n;
    d = flipMu ? n : d;
    n = muRows;

    if (hasCases) {
        if (keel::as<keel::i64>(n) == casesN) {
        } else if (n == 1u) {
            n = keel::as<keel::usize>(keel::max(casesN, keel::i64{0}));
        } else {
            fail("mvnrnd", "inputSizeMismatchMu",
                 keel::format("mvnrnd: MU must be a row or have {} rows (got {}).", casesN, n));
        }
    }
    const keel::usize pages = (sigma.dims().ndim() >= 3u) ? sigma.dims().dim(2) : 1u;
    if (!hasCases && pages > 1u && n == 1u) n = pages;

    const bool single = (mu.type() == ValueType::SINGLE) || (sigma.type() == ValueType::SINGLE);
    const bool wantT = (outs.size() >= 2u);
    if (n == 0u) {
        if (!outs.empty()) outs[0] = Value::matrix(0u, d, ValueType::DOUBLE, mr);
        if (wantT) outs[1] = Value::matrix(0u, d, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    detail::LocalRngBridge rngBridge(rng);
    const auto muView = coerce::viewDouble(mu, scratch);
    const keel::MatRef<keel::f64> muMat(muView, muRows, d);
    const auto sigView = coerce::viewDouble(sigma, scratch);
    const bool hasT = !t.isUnset() && !t.isEmpty();

    Value outR = Value::matrix(n, d, ValueType::DOUBLE, mr);
    keel::MutMatRef<keel::f64> rRef({outR.dataMut<keel::f64>(), n * d}, n, d);

    if (pages == 1u) {
        if (sz1 != sz2)
            fail("mvnrnd", "badCovariance2DSize",
                 keel::format("mvnrnd: SIGMA must be square (got {}-by-{}).", sz1, sz2));
        if (sz1 != d)
            fail("mvnrnd", "inputSizeMismatch2DSigma",
                 keel::format("mvnrnd: SIGMA must be {}-by-{} to match MU.", d, d));

        keel::Array<keel::f64> tOut(scratch.allocator());
        keel::usize rankOut = d;
        if (hasT) {
            const auto tView = coerce::viewDouble(t, scratch);
            if (t.dims().cols() != d) fail("mvnrnd", "inputSizeMismatchT", "mvnrnd: T cols must match MU.");
            const keel::Error err = stem::stats::mvnrnd_sample(
                muMat, keel::MatRef<keel::f64>(tView, t.dims().rows(), d), true, n,
                rngBridge.streams(), rRef, wantT ? &tOut : nullptr, &rankOut, scratch.allocator());
            if (err.is_err()) fail("mvnrnd", "badT", "mvnrnd: invalid T factor.");
        } else if (sigmaIsDiag) {
            const auto tDiag = buildDiagUpperFactor(sigView.slice(0u, d), d, "mvnrnd", scratch.allocator());
            keel::discard(stem::stats::mvnrnd_sample(
                muMat, keel::MatRef<keel::f64>(tDiag.as_ref(), d, d), true, n,
                rngBridge.streams(), rRef, wantT ? &tOut : nullptr, &rankOut, scratch.allocator()));
        } else {
            const keel::MatRef<keel::f64> sRef(sigView.slice(0u, d * d), d, d);
            if (!stem::stats::is_symmetric_matrix(sRef))
                fail("mvnrnd", "badCovariance2DSym", "mvnrnd: SIGMA must be symmetric.");
            const keel::Error err = stem::stats::mvnrnd_sample(
                muMat, sRef, false, n, rngBridge.streams(), rRef,
                wantT ? &tOut : nullptr, &rankOut, scratch.allocator());
            if (err.is_err()) fail("mvnrnd", "badCovariance2DPos", "mvnrnd: SIGMA must be positive semi-definite.");
        }

        if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(outR, single, mr);
        if (wantT) {
            Value outT = Value::matrix(rankOut, d, ValueType::DOUBLE, mr);
            if (rankOut > 0u) keel::copy_n(tOut.data(), rankOut * d, outT.dataMut<keel::f64>());
            outs[1] = numkit::coerce::narrowDoubleToSingleIf(outT, single, mr);
        }
        return;
    }

    if (sz1 != sz2) fail("mvnrnd", "badCovariance3DSize", "mvnrnd: each SIGMA page must be square.");
    if (sz1 != d)
        fail("mvnrnd", "inputSizeMismatch3DSigma",
             keel::format("mvnrnd: each SIGMA page must be {}-by-{} to match MU.", d, d));
    if (pages != n)
        fail("mvnrnd", "inputSizeMismatchSigmaDimension",
             keel::format("mvnrnd: SIGMA pages ({}) must match CASES ({}).", pages, n));

    Value outT = wantT ? Value::matrix3d(d, d, pages, ValueType::DOUBLE, mr) : Value();
    keel::Array<keel::usize> pageIdx(pages, scratch.allocator());
    keel::iota(pageIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> colIdx(d, scratch.allocator());
    keel::iota(colIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::f64> rowOut(d, 0.0, scratch.allocator());
    keel::Array<keel::f64> muRow(d, 0.0, scratch.allocator());
    keel::Array<keel::f64> tPage(scratch.allocator());

    keel::for_each(pageIdx.as_ref(), [&](keel::usize p) {
        keel::for_each(colIdx.as_ref(), [&](keel::usize j) {
            muRow[j] = muView[(muRows == 1u ? 0u : p) + j * muRows];
        });
        const keel::MatRef<keel::f64> muOne(muRow.as_ref(), 1u, d);
        keel::MutMatRef<keel::f64> rOne(rowOut.as_mut_ref(), 1u, d);
        keel::usize rankP = d;

        if (sigmaIsDiag) {
            const auto tDiag = buildDiagUpperFactor(sigView.slice(p * d, d), d, "mvnrnd", scratch.allocator());
            keel::discard(stem::stats::mvnrnd_sample(
                muOne, keel::MatRef<keel::f64>(tDiag.as_ref(), d, d), true, 1u,
                rngBridge.streams(), rOne, wantT ? &tPage : nullptr, &rankP, scratch.allocator()));
        } else {
            const keel::MatRef<keel::f64> sPage(sigView.slice(p * d * d, d * d), d, d);
            if (!stem::stats::is_symmetric_matrix(sPage))
                fail("mvnrnd", "badCovariance3DSym", "mvnrnd: SIGMA must be symmetric.");
            const keel::Error err = stem::stats::mvnrnd_sample(
                muOne, sPage, false, 1u, rngBridge.streams(), rOne,
                wantT ? &tPage : nullptr, &rankP, scratch.allocator());
            if (err.is_err()) fail("mvnrnd", "badCovariance3DPos", "mvnrnd: SIGMA must be positive semi-definite.");
        }
        keel::for_each(colIdx.as_ref(), [&](keel::usize j) {
            rRef(p, j) = rowOut[j];
            if (wantT && rankP > 0u)
                keel::copy_n(tPage.data() + j * rankP, rankP, outT.dataMut<keel::f64>() + p * d * d + j * d);
        });
    });
    if (!outs.empty()) outs[0] = numkit::coerce::narrowDoubleToSingleIf(outR, single, mr);
    if (wantT) outs[1] = numkit::coerce::narrowDoubleToSingleIf(outT, single, mr);
}

Value mvnrnd(const Value &mu, const Value &sigma, const Value &cases, const Value &t,
             sys::RngContext *rng, keel::Allocator *mr)
{
    Value out;
    mvnrnd(mu, sigma, cases, t, rng, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void mvncdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    keel::usize nOpts = opts.size();
    keel::usize maxFunEvals = 10000u;
    keel::f64 tolFun = 1e-5;
    if (nOpts > 0u && (opts[nOpts - 1u].isObject() || opts[nOpts - 1u].isStruct())) {
        parseMvncdfOptionsStruct(opts[nOpts - 1u], maxFunEvals, tolFun);
        --nOpts;
    }

    const bool box = (1u + nOpts >= 4u);
    const Value &xuVal = box ? opts[0] : x;
    const Value xlVal = box ? x : Value();
    const Value muVal = box ? opts[1] : (nOpts >= 1u ? opts[0] : Value());
    const Value sigVal = box ? opts[2] : (nOpts >= 2u ? opts[1] : Value());

    if (!isMatrixValue(xuVal))
        fail("mvncdf", box ? "invalidDataMatrices" : "invalidDataMatrix", "mvncdf: X must be a non-empty matrix.");
    if (box && (xlVal.dims().dim(0) != xuVal.dims().dim(0) || xlVal.dims().dim(1) != xuVal.dims().dim(1)))
        fail("mvncdf", "invalidDataMatrices", "mvncdf: XL and XU must be matrices of the same size.");

    keel::usize n = xuVal.dims().dim(0);
    keel::usize d = xuVal.dims().dim(1);
    if (d < 1u) fail("mvncdf", "tooFewDimensions", "mvncdf: X must have at least one column.");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xuView = coerce::viewDouble(xuVal, scratch);
    const auto xlView = box ? coerce::viewDouble(xlVal, scratch) : keel::ArrayRef<keel::f64>{};
    if (box) {
        keel::Array<keel::usize> idx(xuVal.numel(), scratch.allocator());
        keel::iota(idx.as_mut_ref(), keel::usize{0});
        if (keel::any_of(idx.as_ref(), [&](keel::usize k) noexcept { return xlView[k] > xuView[k]; }))
            fail("mvncdf", "nonincreasingLimits", "mvncdf: XL must be <= XU.");
    }

    bool single = (xuVal.type() == ValueType::SINGLE);
    bool sigmaIsDiag = false;
    keel::MatRef<keel::f64> sigMat{};
    if (sigVal.isUnset() || sigVal.isEmpty()) {
        if (d == 1u && xuVal.numel() > 1u) { d = n; n = 1u; }
    } else {
        keel::usize sz1 = sigVal.dims().dim(0);
        const keel::usize sz2 = sigVal.dims().dim(1);
        sigmaIsDiag = (sigVal.dims().ndim() <= 2u && sz1 == 1u && sz2 > 1u);
        if (sigmaIsDiag) sz1 = sz2;
        if (!sigmaIsDiag && d == 1u && xuVal.numel() > 1u && sz1 == n) {
            d = n;
            n = 1u;
        } else if (d == 1u && !muVal.isUnset() && !muVal.isScalar() && !muVal.isEmpty()) {
            fail("mvncdf", "inputSizeMismatch", "mvncdf: MU dimensions mismatch X.");
        }
        single = single || (sigVal.type() == ValueType::SINGLE);
        if (sz1 != sz2) fail("mvncdf", "badCovariance", "mvncdf: SIGMA must be a square covariance matrix.");
        if (sz1 != d) fail("mvncdf", "covSizeMismatch", keel::format("mvncdf: SIGMA must be {}-by-{}.", d, d));
        const auto sv = coerce::viewDouble(sigVal, scratch);
        if (sigmaIsDiag) {
            if (!keel::all_of(sv, [](keel::f64 v) noexcept { return v > 0.0; }))
                fail("mvncdf", "badDiagSigma", "mvncdf: all elements of diagonal SIGMA must be positive.");
            sigMat = keel::MatRef<keel::f64>(sv, 1u, d);
        } else {
            sigMat = keel::MatRef<keel::f64>(sv, d, d);
        }
    }

    keel::MatRef<keel::f64> muMat{};
    if (!muVal.isUnset() && !muVal.isEmpty()) {
        single = single || (muVal.type() == ValueType::SINGLE);
        if (muVal.isScalar()) {
            muMat = keel::MatRef<keel::f64>(coerce::viewDouble(muVal, scratch), 1u, 1u);
        } else {
            if (!isMatrixValue(muVal)) fail("mvncdf", "invalidMu", "mvncdf: MU must be a scalar or a matrix.");
            const keel::usize n2 = muVal.dims().dim(0);
            const keel::usize d2 = muVal.dims().dim(1);
            if (d2 != d || !(n2 == 1u || n2 == n))
                fail("mvncdf", "inputSizeMismatch", "mvncdf: MU dimensions mismatch X.");
            muMat = keel::MatRef<keel::f64>(coerce::viewDouble(muVal, scratch), n2, d2);
        }
    }

    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    const bool wantErr = (outs.size() >= 2u);
    Value outErr = wantErr ? Value::matrix(n, 1u, ValueType::DOUBLE, mr) : Value();
    const keel::Error err = stem::stats::mvncdf_batch(
        box ? keel::MatRef<keel::f64>(xlView, n, d) : keel::MatRef<keel::f64>{},
        keel::MatRef<keel::f64>(xuView, n, d), muMat, sigMat,
        maxFunEvals, tolFun, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n),
        wantErr ? keel::MutArrayRef<keel::f64>(outErr.dataMut<keel::f64>(), n) : keel::MutArrayRef<keel::f64>{},
        scratch.allocator());
    if (err.is_err())
        fail("mvncdf", "badMatrixSigma", "mvncdf: SIGMA must be symmetric positive semi-definite.");
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
    if (wantErr) outs[1] = numkit::coerce::narrowDoubleToSingleIf(outErr, single, mr);
}

Value mvncdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    mvncdf(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value mvtrnd(const Value &c, const Value &df, const Value &cases,
             sys::RngContext *rng, keel::Allocator *mr)
{
    keel::usize n = 1u;
    if (!cases.isUnset() && !cases.isEmpty()) {
        const keel::f64 nReal = argcheck::expectedReal(cases, 3, "cases", "mvtrnd");
        if (keel::is_nan(nReal) || nReal != keel::floor(nReal))
            fail("mvtrnd", "badCases", keel::format("mvtrnd: cases must be integer (got {}).", nReal));
        n = keel::as<keel::usize>(keel::max(keel::as<keel::i64>(nReal), keel::i64{0}));
    }
    const keel::usize m1 = c.dims().dim(0);
    const keel::usize m2 = c.dims().dim(1);
    if (m1 != m2)
        fail("mvtrnd", "badCorrelationNotSquare",
             keel::format("mvtrnd: C must be square (got {}-by-{}).", m1, m2));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dfView = coerce::viewDouble(df, scratch);
    const bool scalarDf = df.isScalar();
    if (!scalarDf && (!df.dims().isVector() || df.numel() != n))
        fail("mvtrnd", "inputSizeMismatch", "mvtrnd: DF must be scalar or length CASES vector.");
    if (!keel::all_of(dfView, [](keel::f64 v) noexcept { return v > 0.0; }))
        fail("mvtrnd", "badDF", "mvtrnd: DF must be positive.");

    const bool single = (c.type() == ValueType::SINGLE) || (df.type() == ValueType::SINGLE);
    if (n == 0u || m1 == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(Value::matrix(n, m1, ValueType::DOUBLE, mr), single, mr);

    detail::LocalRngBridge rngBridge(rng);
    const keel::MatRef<keel::f64> cRef(coerce::viewDouble(c, scratch), m1, m1);
    Value out = Value::matrix(n, m1, ValueType::DOUBLE, mr);
    keel::MutMatRef<keel::f64> outRef({out.dataMut<keel::f64>(), n * m1}, n, m1);

    if (scalarDf) {
        if (stem::stats::mvtrnd_sample(cRef, dfView[0], n, rngBridge.streams(), outRef, scratch.allocator()).is_err())
            fail("mvtrnd", "badCorrelationSymPos", "mvtrnd: C must be symmetric positive semi-definite.");
        return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
    }

    keel::Array<keel::usize> rowIdx(n, scratch.allocator());
    keel::iota(rowIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> colIdx(m1, scratch.allocator());
    keel::iota(colIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::f64> rowBuf(m1, 0.0, scratch.allocator());
    keel::for_each(rowIdx.as_ref(), [&](keel::usize r) {
        keel::MutMatRef<keel::f64> rOne(rowBuf.as_mut_ref(), 1u, m1);
        if (stem::stats::mvtrnd_sample(cRef, dfView[r], 1u, rngBridge.streams(), rOne, scratch.allocator()).is_err())
            fail("mvtrnd", "badCorrelationSymPos", "mvtrnd: C must be symmetric positive semi-definite.");
        keel::for_each(colIdx.as_ref(), [&](keel::usize j) { outRef(r, j) = rowBuf[j]; });
    });
    return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
}

void mvtcdf(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (opts.size() < 2u || opts.size() > 4u)
        fail("mvtcdf", "nargin", "mvtcdf: requires (X, C, df) or (L, U, C, df[, tol]).");
    const bool box = (opts.size() >= 3u);
    const Value &xuVal = box ? opts[0] : x;
    const Value &cVal = box ? opts[1] : opts[0];
    const Value &dfVal = box ? opts[2] : opts[1];
    const keel::f64 tol = (opts.size() == 4u) ? opts[3].toScalar() : 0.01;
    const keel::f64 df = dfVal.toScalar();
    if (!(df > 0.0)) fail("mvtcdf", "badDf", "mvtcdf: df must be positive.");
    if (cVal.dims().rows() != cVal.dims().cols()) fail("mvtcdf", "notSquareC", "mvtcdf: C must be square.");

    const keel::usize d = cVal.dims().rows();
    const bool wantErr = (outs.size() >= 2u);
    if (d == 0u) {
        outs[0] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        if (wantErr) outs[1] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }
    keel::usize n = 0u;
    if (xuVal.isScalar()) {
        if (d != 1u) fail("mvtcdf", "shapeX", "mvtcdf: X is scalar but d > 1.");
        n = 1u;
    } else if (xuVal.dims().rows() == 1u && xuVal.dims().cols() == d) {
        n = 1u;
    } else if (xuVal.dims().cols() == d) {
        n = xuVal.dims().rows();
    } else {
        fail("mvtcdf", "shapeX", "mvtcdf: X must be 1 x d or n x d.");
    }
    if (box && x.numel() != xuVal.numel())
        fail("mvtcdf", "shapeUL", "mvtcdf: L and U must have the same shape.");

    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    Value outErr = wantErr ? Value::matrix(n, 1u, ValueType::DOUBLE, mr) : Value();
    if (n == 0u) {
        outs[0] = keel::move(out);
        if (wantErr) outs[1] = keel::move(outErr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = stem::stats::mvtcdf_batch(
        box ? keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), n, d) : keel::MatRef<keel::f64>{},
        keel::MatRef<keel::f64>(coerce::viewDouble(xuVal, scratch), n, d),
        keel::MatRef<keel::f64>(coerce::viewDouble(cVal, scratch), d, d),
        df, 0u, tol, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n),
        wantErr ? keel::MutArrayRef<keel::f64>(outErr.dataMut<keel::f64>(), n) : keel::MutArrayRef<keel::f64>{},
        scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        fail("mvtcdf", "notPD", "mvtcdf: C must be symmetric positive definite.");
    if (err.is_err())
        fail("mvtcdf", "invalidInput", "mvtcdf: invalid limits or parameters.");
    outs[0] = keel::move(out);
    if (wantErr) outs[1] = keel::move(outErr);
}

Value mvtcdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    mvtcdf(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value mvtpdf(const Value &x, const Value &c, const Value &df, keel::Allocator *mr)
{
    if (x.dims().ndim() != 2u) fail("mvtpdf", "invalidData", "mvtpdf: X must be a matrix.");
    keel::usize n = x.dims().dim(0);
    keel::usize d = x.dims().dim(1);
    if (d < 1u) fail("mvtpdf", "tooFewDimensions", "mvtpdf: X must have at least one column.");
    if (x.dims().isVector() && c.dims().dim(0) == n) { d = n; n = 1u; }
    const keel::usize cr = c.dims().dim(0);
    const keel::usize cc = c.dims().dim(1);
    if (cr != cc)
        fail("mvtpdf", "badCorrelationNotSquare", keel::format("mvtpdf: C must be square (got {}-by-{}).", cr, cc));
    if (cr != d)
        fail("mvtpdf", "inputSizeMismatchC",
             keel::format("mvtpdf: C must be {}-by-{} to match X (got {}-by-{}).", d, d, cr, cc));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!df.isScalar() && !(df.dims().isVector() && df.numel() == n))
        fail("mvtpdf", "inputSizeMismatchDF", "mvtpdf: DF must be scalar or one entry per X row.");
    const auto dfRef = coerce::viewDouble(df, scratch);
    if (!keel::all_of(dfRef, [](keel::f64 v) noexcept { return v > 0.0; }))
        fail("mvtpdf", "invalidDF", "mvtpdf: DF must be positive.");

    const bool single = (x.type() == ValueType::SINGLE) || (c.type() == ValueType::SINGLE)
                        || (df.type() == ValueType::SINGLE);
    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    if (n == 0u) return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
    const keel::Error err = stem::stats::mvtpdf_batch(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), n, d),
        keel::MatRef<keel::f64>(coerce::viewDouble(c, scratch), d, d),
        dfRef, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n), scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        fail("mvtpdf", "badCorrelationSymPos", "mvtpdf: C must be symmetric positive semi-definite.");
    return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
}

Value mnrnd(const Value &n, const Value &p, const Value &m,
            sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize nTrials = argcheck::roundLength(n, 1, "N", "mnrnd");
    keel::usize cases = 1u;
    if (!m.isUnset() && !m.isEmpty()) cases = argcheck::arrayDim(m, "mnrnd");

    const keel::usize k = p.numel();
    if (k == 0u) fail("mnrnd", "emptyP", "mnrnd: P must be a non-empty probability vector.");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(p, scratch);
    if (keel::any_of(pv, [](keel::f64 v) noexcept { return v < 0.0; }))
        fail("mnrnd", "negProb", "mnrnd: probabilities must be non-negative.");

    const keel::usize pRows = (p.dims().rows() == cases && p.dims().cols() > 1u) ? cases : 1u;
    const keel::usize pCols = k / pRows;
    Value out = Value::matrix(cases, pCols, ValueType::DOUBLE, mr);
    detail::LocalRngBridge rngBridge(rng);
    if (stem::stats::mnrnd_sample(
            keel::MatRef<keel::f64>(pv, pRows, pCols), nTrials, cases, rngBridge.streams(),
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), cases * pCols}, cases, pCols),
            scratch.allocator()).is_err()) {
        fail("mnrnd", "zeroP", "mnrnd: sum(P) must be positive.");
    }
    return out;
}

Value mnpdf(const Value &x, const Value &p, keel::Allocator *mr)
{
    const bool single = (x.type() == ValueType::SINGLE) || (p.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    keel::usize m = x.dims().dim(0);
    keel::usize k = x.dims().dim(1);
    keel::usize mm = p.dims().dim(0);
    keel::usize kk = p.dims().dim(1);
    const auto xv = coerce::viewDouble(x, scratch);
    const auto pv = coerce::viewDouble(p, scratch);

    if (kk == 1u && mm > 1u) {
        keel::f64 sumP = 0.0;
        keel::for_each(pv, [&](keel::f64 v) noexcept { sumP += v; });
        if (keel::abs(sumP - 1.0) <= keel::as<keel::f64>(pv.size()) * keel::Limits<keel::f64>::kEpsilon) {
            kk = mm;
            mm = 1u;
            if (k == 1u && m > 1u) { k = m; m = 1u; }
        }
    }
    if (k < 1u) fail("mnpdf", "noCategories", "mnpdf: X must have at least one column.");
    if (kk != k) fail("mnpdf", "colSizeMismatch", keel::format("mnpdf: P/X columns mismatch (X={}, P={}).", k, kk));
    if (mm != 1u && m != 1u && mm != m)
        fail("mnpdf", "rowSizeMismatch", keel::format("mnpdf: P/X rows mismatch (X={}, P={}).", m, mm));

    const keel::usize mOut = (m == 1u && mm > 1u) ? mm : m;
    Value out = Value::matrix(mOut, 1u, ValueType::DOUBLE, mr);
    if (m == 0u || mm == 0u) return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
    keel::discard(stem::stats::mnpdf_batch(
        keel::MatRef<keel::f64>(xv, m, k), keel::MatRef<keel::f64>(pv, mm, kk),
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), mOut), scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(out, single, mr);
}

void wishrnd(const Value &sigma, const Value &df, const Value &d,
             sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    wishrndCommon(false, sigma, df, d, rng, outs, mr);
}

Value wishrnd(const Value &sigma, const Value &df, const Value &d,
              sys::RngContext *rng, keel::Allocator *mr)
{
    Value out;
    wishrnd(sigma, df, d, rng, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void iwishrnd(const Value &tau, const Value &df, const Value &di, sys::RngContext *rng,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr) { wishrndCommon(true, tau, df, di, rng, outs, mr); }

Value iwishrnd(const Value &tau, const Value &df, const Value &di, sys::RngContext *rng, keel::Allocator *mr)
{ Value out; iwishrnd(tau, df, di, rng, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

Value copulapdf(const Value &family, const Value &u, const Value &param, keel::ArrayRef<Value> opts,
                keel::Allocator *mr) { return copulaEvalCommon(true, family, u, param, opts, mr); }

Value copulacdf(const Value &family, const Value &u, const Value &param, keel::ArrayRef<Value> opts,
                keel::Allocator *mr) { return copulaEvalCommon(false, family, u, param, opts, mr); }

} // namespace numkit::stats
