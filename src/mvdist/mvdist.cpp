// modules/stats/src/mvdist/mvdist.cpp
//
// mvnpdf / mvtpdf / mnpdf — closed-form multivariate PDFs/PMFs.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/ops/coercions.hpp>
#include <numkit/stats/mvdist/mvdist.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {

namespace {

bool isMatrixValue(const Value &V)
{
    return V.dims().ndim() <= 2 && V.numel() > 0;
}

void mvnpdf_argcheck(const Value &X)
{
    if (!isMatrixValue(X))
        throw Error(keel::format("mvnpdf: X must be a non-empty matrix (got a {} array).",
                                 mtypeName(X.type())),
                    0, 0, "mvnpdf", "", "numkit:mvnpdf:invalidData");
    const keel::usize d = keel::as<keel::usize>(X.dims().dim(1));
    if (d < 1)
        throw Error("mvnpdf: X must have at least one column.",
                    0, 0, "mvnpdf", "", "numkit:mvnpdf:tooFewDimensions");
}

} // namespace

Value mvnpdf(const Value &X, const Value &mu, const Value &Sigma, keel::Allocator *mr)
{
    mvnpdf_argcheck(X);
    keel::usize n = keel::as<keel::usize>(X.dims().dim(0));
    keel::usize d = keel::as<keel::usize>(X.dims().dim(1));
    bool single = (X.type() == ValueType::SINGLE);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = X.viewDouble(scratch);
    keel::Array<keel::f64> x0(scratch.allocator());

    if (mu.isEmpty()) {
        x0.assign(xv);
    } else if (mu.isScalar()) {
        const keel::f64 m = mu.toScalar();
        x0.resize(n * d);
        for (keel::usize k = 0; k < n * d; ++k) x0[k] = xv[k] - m;
    } else if (isMatrixValue(mu)) {
        const keel::usize n2 = keel::as<keel::usize>(mu.dims().dim(0));
        const keel::usize d2 = keel::as<keel::usize>(mu.dims().dim(1));
        if (d2 != d)
            throw Error(keel::format("mvnpdf: X and MU must have the same number of "
                                     "columns (X has {}, MU has {}).", d, d2),
                        0, 0, "mvnpdf", "", "numkit:mvnpdf:colSizeMismatch");
        const auto muv = mu.viewDouble(scratch);
        if (n2 == 1 || n2 == n) {
            x0.resize(n * d);
            for (keel::usize j = 0; j < d; ++j)
                for (keel::usize r = 0; r < n; ++r)
                    x0[r + j * n] = xv[r + j * n] - muv[(n2 == 1 ? 0 : r) + j * n2];
        } else if (n == 1) {
            n = n2;
            x0.resize(n * d);
            for (keel::usize j = 0; j < d; ++j)
                for (keel::usize r = 0; r < n; ++r)
                    x0[r + j * n] = xv[j] - muv[r + j * n];
        } else {
            throw Error(keel::format("mvnpdf: MU must be a row vector or have one row "
                                     "per X row (X has {} rows, MU has {}).", n, n2),
                        0, 0, "mvnpdf", "", "numkit:mvnpdf:rowSizeMismatch");
        }
    } else {
        throw Error("mvnpdf: MU must be a scalar or a matrix.",
                    0, 0, "mvnpdf", "", "numkit:mvnpdf:badMu");
    }
    single = single || (mu.type() == ValueType::SINGLE);

    keel::usize pages = 1;
    bool sigmaIsDiag = false;
    keel::Array<keel::f64> unitDiag(scratch.allocator());
    keel::ArrayRef<keel::f64> sigAll;

    if (Sigma.isEmpty()) {
        if (d == 1 && X.numel() > 1) {
            d = n;
            n = 1;
        }
        sigmaIsDiag = true;
        unitDiag.assign(d, 1.0);
        sigAll = unitDiag.as_ref();
    } else {
        keel::usize sz1 = keel::as<keel::usize>(Sigma.dims().dim(0));
        const keel::usize sz2 = keel::as<keel::usize>(Sigma.dims().dim(1));
        if (Sigma.dims().ndim() <= 2 && sz1 == 1 && sz2 > 1) {
            sigmaIsDiag = true;
            sz1 = sz2;
        }
        if (!sigmaIsDiag && d == 1 && X.numel() > 1 && sz1 == n) {
            d = n;
            n = 1;
        }
        single = single || (Sigma.type() == ValueType::SINGLE);
        pages = Sigma.dims().ndim() >= 3 ? keel::as<keel::usize>(Sigma.dims().dim(2)) : 1;
        sigAll = Sigma.viewDouble(scratch);

        if (pages == 1) {
            if (sz1 != sz2)
                throw Error("mvnpdf: SIGMA must be a square covariance "
                            "matrix, the diagonal of one as a row vector, "
                            "or a stack of matrices.",
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:badCovariance");
            if (sz1 != d)
                throw Error(keel::format("mvnpdf: SIGMA must be {}-by-{} to match X "
                                         "(got {}-by-{}).", d, d, sz1, sz2),
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:covSizeMismatch");
            if (sigmaIsDiag) {
                for (keel::usize j = 0; j < d; ++j) {
                    if (!(sigAll[j] > 0.0))
                        throw Error(keel::format("mvnpdf: all elements of the diagonal "
                                                 "SIGMA must be positive (got {} at position {}).",
                                                 sigAll[j], j + 1),
                                    0, 0, "mvnpdf", "", "numkit:mvnpdf:badDiagSigma");
                }
            }
        } else {
            if (n == 1) {
                keel::Array<keel::f64> xr(pages * d, scratch.allocator());
                for (keel::usize j = 0; j < d; ++j)
                    for (keel::usize r = 0; r < pages; ++r)
                        xr[r + j * pages] = x0[j];
                x0 = keel::move(xr);
                n = pages;
            }
            if (sz1 != sz2)
                throw Error("mvnpdf: SIGMA must be a square covariance "
                            "matrix, the diagonal of one as a row vector, "
                            "or a stack of matrices.",
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:badCovarianceMultiple");
            if (sz1 != d)
                throw Error(keel::format("mvnpdf: each SIGMA page must be {}-by-{} to match X.",
                                         d, d),
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:covSizeMismatchMultiple");
            if (pages != n)
                throw Error(keel::format("mvnpdf: SIGMA must have one page per X row "
                                         "(X has {} rows, SIGMA has {} pages).", n, pages),
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:covSizeMismatchPages");
            if (sigmaIsDiag) {
                for (keel::usize k = 0; k < d * pages; ++k) {
                    if (!(sigAll[k] > 0.0))
                        throw Error("mvnpdf: all elements of the diagonal SIGMA must be positive.",
                                    0, 0, "mvnpdf", "", "numkit:mvnpdf:badDiagSigma");
                }
            }
        }
    }

    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();

    if (pages == 1) {
        if (sigmaIsDiag) {
            (void)stem::stats::mvnpdf_diag(
                keel::MatRef<keel::f64>(x0.as_ref(), n, d), sigAll.slice(0, d),
                keel::MutArrayRef<keel::f64>(od, n));
        } else {
            const keel::Error err = stem::stats::mvnpdf_full(
                keel::MatRef<keel::f64>(x0.as_ref(), n, d),
                keel::MatRef<keel::f64>(sigAll.slice(0, d * d), d, d),
                keel::MutArrayRef<keel::f64>(od, n), scratch.allocator());
            if (err.code == keel::ErrorCode::Singular)
                throw Error("mvnpdf: SIGMA must be a square, symmetric, "
                            "positive semi-definite matrix.",
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:badMatrixSigma");
        }
    } else if (sigmaIsDiag) {
        keel::Array<keel::f64> xrow(d, scratch.allocator());
        for (keel::usize r = 0; r < n; ++r) {
            for (keel::usize j = 0; j < d; ++j) xrow[j] = x0[r + j * n];
            (void)stem::stats::mvnpdf_diag(
                keel::MatRef<keel::f64>(xrow.as_ref(), 1, d), sigAll.slice(r * d, d),
                keel::MutArrayRef<keel::f64>(od + r, 1));
        }
    } else {
        keel::Array<keel::f64> xrow(d, scratch.allocator());
        for (keel::usize r = 0; r < n; ++r) {
            for (keel::usize j = 0; j < d; ++j) xrow[j] = x0[r + j * n];
            const keel::Error err = stem::stats::mvnpdf_full(
                keel::MatRef<keel::f64>(xrow.as_ref(), 1, d),
                keel::MatRef<keel::f64>(sigAll.slice(r * d * d, d * d), d, d),
                keel::MutArrayRef<keel::f64>(od + r, 1), scratch.allocator());
            if (err.code == keel::ErrorCode::Singular)
                throw Error("mvnpdf: SIGMA must be a square, symmetric, "
                            "positive semi-definite matrix.",
                            0, 0, "mvnpdf", "", "numkit:mvnpdf:badMatrixSigmaMultiple");
        }
    }
    return ::numkit::ops::narrowDoubleToSingleIf(out, single, mr);
}

Value mvtpdfCompute(const Value &X, const Value &C, const Value &df,
                    bool single, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize d = keel::as<keel::usize>(X.dims().dim(1));
    const keel::usize cr = keel::as<keel::usize>(C.dims().dim(0));
    const keel::usize cc = keel::as<keel::usize>(C.dims().dim(1));
    if (cr != cc)
        throw Error(keel::format("mvtpdf: C must be a square matrix (got {}-by-{}).", cr, cc),
                    0, 0, "mvtpdf", "", "numkit:mvtpdf:badCorrelationNotSquare");
    if (cr != d)
        throw Error(keel::format("mvtpdf: C must be a square matrix with size equal to "
                                 "the number of columns of X ({}-by-{}, got {}-by-{}).",
                                 d, d, cr, cc),
                    0, 0, "mvtpdf", "", "numkit:mvtpdf:inputSizeMismatchC");
    single = single || (C.type() == ValueType::SINGLE);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> dfBuf(scratch.allocator());
    keel::ArrayRef<keel::f64> dfv;
    if (df.isScalar()) {
        dfBuf.assign(n, df.toScalar());
        dfv = dfBuf.as_ref();
    } else if (df.dims().isVector() && df.numel() == n) {
        dfv = df.viewDouble(scratch);
    } else {
        throw Error("mvtpdf: DF must be a scalar or a vector with one "
                    "element for each row of X.",
                    0, 0, "mvtpdf", "", "numkit:mvtpdf:inputSizeMismatchDF");
    }
    for (keel::f64 v : dfv)
        if (!(v > 0.0))
            throw Error(keel::format("mvtpdf: DF must be positive (got {}).", v),
                        0, 0, "mvtpdf", "", "numkit:mvtpdf:invalidDF");
    single = single || (df.type() == ValueType::SINGLE);

    const auto xb = X.viewMatDouble(scratch);
    const auto cb = C.viewMatDouble(scratch);

    Value out = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    if (n == 0) return ::numkit::ops::narrowDoubleToSingleIf(out, single, mr);
    const keel::Error err = stem::stats::mvtpdf_full(
        xb, cb, dfv,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n), scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        throw Error("mvtpdf: C must be a symmetric positive "
                    "(semi-)definite matrix.",
                    0, 0, "mvtpdf", "", "numkit:mvtpdf:badCorrelationSymPos");
    return ::numkit::ops::narrowDoubleToSingleIf(out, single, mr);
}

Value mvtpdf(const Value &X, const Value &C, const Value &df, keel::Allocator *mr)
{
    if (X.dims().ndim() != 2)
        throw Error("mvtpdf: X must be a matrix.",
                    0, 0, "mvtpdf", "", "numkit:mvtpdf:invalidData");
    const keel::usize n = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize d = keel::as<keel::usize>(X.dims().dim(1));
    if (d < 1)
        throw Error("mvtpdf: X must have at least one column.",
                    0, 0, "mvtpdf", "", "numkit:mvtpdf:tooFewDimensions");
    const bool single = (X.type() == ValueType::SINGLE);

    if (X.dims().isVector() && C.dims().dim(0) == n) {
        auto scratch = keel::get_scratch(mr);
        Value Xt = Value::fromRow<keel::f64>(X.viewDouble(scratch), mr);
        return mvtpdfCompute(Xt, C, df, single, mr);
    }
    return mvtpdfCompute(X, C, df, single, mr);
}

Value mnpdf(const Value &X, const Value &P, keel::Allocator *mr)
{
    Value x = X, p = P;
    const bool single = (X.type() == ValueType::SINGLE) || (P.type() == ValueType::SINGLE);
    const keel::f64 epsD = keel::Limits<keel::f64>::kEpsilon;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (p.dims().dim(1) == 1 && p.dims().dim(0) > 1) {
        const auto pv0 = p.viewDouble(scratch);
        keel::f64 s = 0.0;
        for (keel::f64 v : pv0) s += v;
        if (keel::abs(s - 1.0) <= keel::as<keel::f64>(pv0.size()) * epsD) {
            p = Value::fromRow<keel::f64>(pv0, mr);
            if (x.dims().dim(1) == 1 && x.dims().dim(0) > 1)
                x = Value::fromRow<keel::f64>(x.viewDouble(scratch), mr);
        }
    }

    keel::usize m = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize k = keel::as<keel::usize>(x.dims().dim(1));
    if (k < 1)
        throw Error("mnpdf: X must have at least one column.",
                    0, 0, "mnpdf", "", "numkit:mnpdf:noCategories");

    const keel::usize mm = keel::as<keel::usize>(p.dims().dim(0));
    const keel::usize kk = keel::as<keel::usize>(p.dims().dim(1));
    if (kk != k)
        throw Error(keel::format("mnpdf: P and X must have the same number of columns "
                                 "(X has {}, P has {}).", k, kk),
                    0, 0, "mnpdf", "", "numkit:mnpdf:colSizeMismatch");

    if (mm != 1 && m != 1 && mm != m)
        throw Error(keel::format("mnpdf: P and X must have the same number of rows "
                                 "(X has {}, P has {}).", m, mm),
                    0, 0, "mnpdf", "", "numkit:mnpdf:rowSizeMismatch");

    const auto x_in = x.viewDouble(scratch);
    keel::Array<keel::f64> xbBuf(scratch.allocator());
    keel::ArrayRef<keel::f64> xb;
    if (m == 1 && mm > 1) {
        xbBuf.resize(mm * k);
        for (keel::usize j = 0; j < k; ++j)
            for (keel::usize r = 0; r < mm; ++r)
                xbBuf[r + j * mm] = x_in[j];
        m = mm;
        xb = xbBuf.as_ref();
    } else {
        xb = x_in;
    }

    const auto pb = p.viewMatDouble(scratch);
    Value out = Value::matrix(m, 1, ValueType::DOUBLE, mr);
    if (m == 0 || mm == 0) return ::numkit::ops::narrowDoubleToSingleIf(out, single, mr);
    (void)stem::stats::mnpdf_rows(
        keel::MatRef<keel::f64>(xb, m, k), pb,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), m));
    return ::numkit::ops::narrowDoubleToSingleIf(out, single, mr);
}

} // namespace numkit::stats
