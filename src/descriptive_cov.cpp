// modules/stats/src/descriptive_cov.cpp
//
// Covariance and correlation matrices: cov, corrcoef.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::stats {
namespace {

using detail::collectFixedArgs;
using detail::eachIndex;
using detail::isIntClass;

enum class CovNan { Include, Omitrows, Partialrows };
enum class CorrcoefRows { All, Complete, Pairwise };

bool parseCovNanFlag(const Value &v, CovNan &mode)
{
    if (!v.isText()) return false;
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    if (s.as_ref() == "includenan") { mode = CovNan::Include; return true; }
    if (s.as_ref() == "omitrows") { mode = CovNan::Omitrows; return true; }
    if (s.as_ref() == "partialrows") { mode = CovNan::Partialrows; return true; }
    return false;
}

void validateCovInput(const Value &x, keel::StringRef fn)
{
    if (x.dims().is3D() || x.dims().ndim() > 2)
        throw Error(keel::format("{}: only vector and 2D matrix inputs are supported", fn), 0, 0, fn, "", keel::format("numkit:{}:rank", fn));
}

template <typename C, typename R>
Value pairwiseComplexCovMat(keel::MatRef<C> mat, keel::i32 normFlag, ValueType outVt, keel::Allocator *mr)
{
    const keel::usize n = mat.rows(), p = mat.cols();
    Value out = Value::matrix(p, p, outVt, mr);
    C *o = out.dataMut<C>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const R kNan = keel::Limits<R>::quiet_nan();
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p, j = idx / p;
        if (j < i) return;
        keel::c64 si(0.0, 0.0), sj(0.0, 0.0);
        keel::usize m = 0u;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) {
            const C a = mat(r, i), b = mat(r, j);
            if (!keel::is_nan(a.real()) && !keel::is_nan(a.imag())
                && !keel::is_nan(b.real()) && !keel::is_nan(b.imag())) {
                si += keel::c64(a.real(), a.imag());
                sj += keel::c64(b.real(), b.imag());
                ++m;
            }
        });
        C res(kNan, R(0));
        if (m >= 1u) {
            const keel::c64 mi = si / keel::as<keel::f64>(m), mj = sj / keel::as<keel::f64>(m);
            keel::c64 sxy(0.0, 0.0);
            eachIndex(n, scratch.allocator(), [&](keel::usize r) {
                const C a = mat(r, i), b = mat(r, j);
                if (keel::is_nan(a.real()) || keel::is_nan(a.imag())
                    || keel::is_nan(b.real()) || keel::is_nan(b.imag())) return;
                sxy += keel::conj(keel::c64(a.real(), a.imag()) - mi) * (keel::c64(b.real(), b.imag()) - mj);
            });
            const keel::f64 div = (normFlag == 0) ? keel::max(1.0, keel::as<keel::f64>(m) - 1.0) : keel::as<keel::f64>(m);
            res = C(keel::as<R>(sxy.real() / div), keel::as<R>((i == j) ? 0.0 : (sxy.imag() / div)));
        }
        o[idx] = res;
        if (i != j) o[i * p + j] = keel::conj(res);
    });
    return out;
}

Value pairwiseCovOrCorrMat(keel::MatRef<keel::f64> mat, keel::i32 normFlag, bool isCorr,
                           Value *MCounts, keel::Allocator *mr)
{
    const keel::usize n = mat.rows(), p = mat.cols();
    Value out = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::f64 *o = out.dataMut<keel::f64>();
    keel::f64 *mc = nullptr;
    if (MCounts) { *MCounts = Value::matrix(p, p, ValueType::DOUBLE, mr); mc = MCounts->dataMut<keel::f64>(); }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p, j = idx / p;
        if (!isCorr && j < i) return;
        keel::f64 si = 0.0, sj = 0.0;
        keel::usize m = 0u;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) {
            const keel::f64 a = mat(r, i), b = mat(r, j);
            if (!keel::is_nan(a) && !keel::is_nan(b)) { si += a; sj += b; ++m; }
        });
        if (mc) mc[idx] = keel::as<keel::f64>(m);
        keel::f64 res = keel::kNaN;
        if (m >= (isCorr ? 2u : 1u)) {
            const keel::f64 mi = si / keel::as<keel::f64>(m), mj = sj / keel::as<keel::f64>(m);
            keel::f64 sxy = 0.0, sxx = 0.0, syy = 0.0;
            eachIndex(n, scratch.allocator(), [&](keel::usize r) {
                const keel::f64 a = mat(r, i), b = mat(r, j);
                if (keel::is_nan(a) || keel::is_nan(b)) return;
                const keel::f64 da = a - mi, db = b - mj;
                sxy += da * db;
                if (isCorr) { sxx += da * da; syy += db * db; }
            });
            if (isCorr) { const keel::f64 den = keel::sqrt(sxx * syy); res = (den > 0.0) ? (sxy / den) : keel::kNaN; }
            else { res = sxy / ((normFlag == 0) ? keel::max(1.0, keel::as<keel::f64>(m) - 1.0) : keel::as<keel::f64>(m)); }
        }
        o[idx] = res;
        if (!isCorr) o[i * p + j] = res;
    });
    return out;
}

Value covMatrixDispatch(const Value &matSrc, bool isVec, keel::i32 normFlag, CovNan mode, keel::Allocator *mr)
{
    if (normFlag != 0 && normFlag != 1)
        throw Error("cov: normalization flag must be 0 or 1", 0, 0, "cov", "", "numkit:cov:badFlag");
    const keel::usize n = isVec ? matSrc.numel() : matSrc.dims().rows();
    const keel::usize p = isVec ? 1u : matSrc.dims().cols();
    const ValueType vt = (matSrc.type() == ValueType::COMPLEX_SINGLE || matSrc.type() == ValueType::COMPLEX
                          || matSrc.type() == ValueType::SINGLE) ? matSrc.type() : ValueType::DOUBLE;

    if (n == 0u) {
        if (p == 1u || (p == 0u && matSrc.dims().ndim() == 2u && matSrc.dims().rows() == 0u && matSrc.dims().cols() == 0u)) {
            Value s = Value::matrix(1u, 1u, vt, mr);
            if (vt == ValueType::COMPLEX_SINGLE) s.dataMut<keel::c32>()[0] = keel::c32(keel::Limits<keel::f32>::quiet_nan(), 0.0f);
            else if (vt == ValueType::COMPLEX) s.dataMut<keel::c64>()[0] = keel::c64(keel::kNaN, 0.0);
            else if (vt == ValueType::SINGLE) s.dataMut<keel::f32>()[0] = keel::Limits<keel::f32>::quiet_nan();
            else s.dataMut<keel::f64>()[0] = keel::kNaN;
            return s;
        }
        return Value::matrix(p, p, vt, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool omitRows = (mode == CovNan::Omitrows);
    if (mode == CovNan::Partialrows) {
        if (vt == ValueType::COMPLEX_SINGLE) {
            Value m = pairwiseComplexCovMat<keel::c32, keel::f32>({coerce::viewComplexSingle(matSrc, scratch), n, p}, normFlag, vt, mr);
            return (p == 1u) ? Value::complexSingleScalar(m.data<keel::c32>()[0], mr) : m;
        }
        if (vt == ValueType::COMPLEX) {
            Value m = pairwiseComplexCovMat<keel::c64, keel::f64>({coerce::viewComplex(matSrc, scratch), n, p}, normFlag, vt, mr);
            return (p == 1u) ? Value::complexScalar(m.data<keel::c64>()[0], mr) : m;
        }
        Value m = pairwiseCovOrCorrMat({coerce::viewDouble(matSrc, scratch), n, p}, normFlag, false, nullptr, mr);
        if (p == 1u) return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(m.data<keel::f64>()[0], mr), vt == ValueType::SINGLE, mr);
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(m), vt == ValueType::SINGLE, mr);
    }

    Value out = (p == 1u) ? Value::matrix(1u, 1u, vt, mr) : Value::matrix(p, p, vt, mr);
    if (vt == ValueType::COMPLEX_SINGLE) {
        keel::discard(stem::stats::complex_cov_matrix_c32(
            {coerce::viewComplexSingle(matSrc, scratch), n, p}, normFlag, omitRows,
            keel::MutMatRef<keel::c32>({out.dataMut<keel::c32>(), p * p}, p, p), scratch.allocator()));
    } else if (vt == ValueType::COMPLEX) {
        keel::discard(stem::stats::complex_cov_matrix_c64(
            {coerce::viewComplex(matSrc, scratch), n, p}, normFlag, omitRows,
            keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), p * p}, p, p), scratch.allocator()));
    } else if (vt == ValueType::SINGLE) {
        keel::discard(stem::stats::cov_matrix_f32(
            {coerce::viewSingle(matSrc, scratch), n, p}, normFlag, omitRows,
            keel::MutMatRef<keel::f32>({out.dataMut<keel::f32>(), p * p}, p, p), scratch.allocator()));
    } else {
        keel::discard(stem::stats::cov_matrix_f64(
            {coerce::viewDouble(matSrc, scratch), n, p}, normFlag, omitRows,
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), p * p}, p, p), scratch.allocator()));
    }
    return out;
}

Value assembleXYMat(const Value &x, const Value &y, keel::StringRef fn, keel::Allocator *mr)
{
    if (!x.dims().isVector() || !y.dims().isVector())
        throw Error(keel::format("{}: two-input form requires vector arguments", fn), 0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    if (x.numel() != y.numel())
        throw Error(keel::format("{}: x and y must have the same length", fn), 0, 0, fn, "", keel::format("numkit:{}:lengthMismatch", fn));
    const keel::usize n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool anySingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE
                            || y.type() == ValueType::SINGLE || y.type() == ValueType::COMPLEX_SINGLE);
    if (x.isComplex() || y.isComplex()) {
        if (anySingle) {
            Value out = Value::matrix(n, 2u, ValueType::COMPLEX_SINGLE, mr);
            keel::copy_n(coerce::viewComplexSingle(x, scratch).data(), n, out.dataMut<keel::c32>());
            keel::copy_n(coerce::viewComplexSingle(y, scratch).data(), n, out.dataMut<keel::c32>() + n);
            return out;
        }
        Value out = createComplexMatrix(n, 2u, mr);
        keel::copy_n(coerce::viewComplex(x, scratch).data(), n, out.dataMut<keel::c64>());
        keel::copy_n(coerce::viewComplex(y, scratch).data(), n, out.dataMut<keel::c64>() + n);
        return out;
    }
    if (anySingle) {
        Value out = Value::matrix(n, 2u, ValueType::SINGLE, mr);
        keel::copy_n(coerce::viewSingle(x, scratch).data(), n, out.dataMut<keel::f32>());
        keel::copy_n(coerce::viewSingle(y, scratch).data(), n, out.dataMut<keel::f32>() + n);
        return out;
    }
    Value out = Value::matrix(n, 2u, ValueType::DOUBLE, mr);
    keel::copy_n(coerce::viewDouble(x, scratch).data(), n, out.dataMut<keel::f64>());
    keel::copy_n(coerce::viewDouble(y, scratch).data(), n, out.dataMut<keel::f64>() + n);
    return out;
}

template <typename C, typename R>
Value corrcoefFromComplexCov(const Value &covMat, ValueType cVt, ValueType rVt, keel::Allocator *mr)
{
    const keel::usize p = covMat.dims().rows();
    if (p == 0u) return Value::matrix(0u, 0u, cVt, mr);
    const C *cd = covMat.data<C>();
    Value Rmat = Value::matrix(p, p, cVt, mr);
    C *rd = Rmat.dataMut<C>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<R> diag(p, R(0), scratch.allocator());
    bool allNan = true;
    eachIndex(p, scratch.allocator(), [&](keel::usize i) {
        const R v = cd[i * p + i].real();
        diag[i] = (v > R(0)) ? keel::sqrt(v) : (keel::is_nan(v) ? keel::Limits<R>::quiet_nan() : R(0));
        if (!keel::is_nan(v)) allNan = false;
    });
    if (allNan) {
        Value out = Value::matrix(p, p, rVt, mr);
        keel::fill_n(out.dataMut<R>(), p * p, keel::Limits<R>::quiet_nan());
        return out;
    }
    eachIndex(p * p, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p, j = idx / p;
        if (i == j) {
            const R v = cd[idx].real();
            rd[idx] = (v > R(0)) ? C(R(1), R(0)) : C(keel::Limits<R>::quiet_nan(), R(0));
        } else {
            const R den = diag[i] * diag[j];
            rd[idx] = (den > R(0)) ? C(cd[idx].real() / den, cd[idx].imag() / den)
                                   : C(keel::Limits<R>::quiet_nan(), R(0));
        }
    });
    return Rmat;
}

Value corrcoefComplexDispatch(const Value &X, CorrcoefRows rows, keel::Allocator *mr)
{
    const bool isVec = X.dims().isVector() || X.isScalar();
    const keel::usize n = isVec ? X.numel() : X.dims().rows(), p = isVec ? 1u : X.dims().cols();
    const bool isCS = (X.type() == ValueType::COMPLEX_SINGLE || X.type() == ValueType::SINGLE);
    const ValueType cVt = isCS ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    const ValueType rVt = isCS ? ValueType::SINGLE : ValueType::DOUBLE;
    if (p == 0u) return Value::matrix(0u, 0u, cVt, mr);
    if (n <= 1u) {
        Value R = Value::matrix(p, p, rVt, mr);
        if (isCS) keel::fill_n(R.dataMut<keel::f32>(), p * p, keel::Limits<keel::f32>::quiet_nan());
        else keel::fill_n(R.dataMut<keel::f64>(), p * p, keel::kNaN);
        return R;
    }
    const CovNan covMode = (rows == CorrcoefRows::Complete) ? CovNan::Omitrows
                         : (rows == CorrcoefRows::Pairwise) ? CovNan::Partialrows : CovNan::Include;
    const Value Cmat = covMatrixDispatch(X, isVec, 0, covMode, mr);
    if (isCS) return corrcoefFromComplexCov<keel::c32, keel::f32>(Cmat, cVt, rVt, mr);
    return corrcoefFromComplexCov<keel::c64, keel::f64>(Cmat, cVt, rVt, mr);
}

void computeCorrConfAndP(const Value &R, const Value *MCounts, keel::f64 nConst, keel::f64 alpha,
                         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.size() < 2u) return;
    const keel::usize p = R.dims().rows();
    const keel::MatRef<keel::f64> rMat(keel::ArrayRef<keel::f64>(R.data<keel::f64>(), p * p), p, p);
    const keel::MatRef<keel::f64> mcMat = MCounts
        ? keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(MCounts->data<keel::f64>(), p * p), p, p)
        : keel::MatRef<keel::f64>{};
    const keel::usize nObs = MCounts ? 0u : keel::as<keel::usize>(keel::max(0.0, nConst));

    outs[1] = Value::matrix(p, p, ValueType::DOUBLE, mr);
    const keel::MutMatRef<keel::f64> pMat(keel::MutArrayRef<keel::f64>(outs[1].dataMut<keel::f64>(), p * p), p, p);
    keel::MutMatRef<keel::f64> rlMat, ruMat;
    if (outs.size() >= 3u) {
        outs[2] = Value::matrix(p, p, ValueType::DOUBLE, mr);
        rlMat = keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(outs[2].dataMut<keel::f64>(), p * p), p, p);
    }
    if (outs.size() >= 4u) {
        outs[3] = Value::matrix(p, p, ValueType::DOUBLE, mr);
        ruMat = keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(outs[3].dataMut<keel::f64>(), p * p), p, p);
    }
    keel::discard(stem::stats::corr_pearson_stats_matrix(
        rMat, mcMat, nObs, alpha, stem::stats::CorrTail::Both, true, pMat, rlMat, ruMat));
}

keel::usize countCompleteRowsMat(keel::MatRef<keel::f64> m, keel::Allocator *alloc)
{
    keel::usize cnt = 0u;
    eachIndex(m.rows(), alloc, [&](keel::usize r) {
        keel::Array<keel::usize> cols(m.cols(), alloc);
        keel::iota(cols.as_mut_ref(), keel::usize{0u});
        if (keel::all_of(cols.as_ref(), [&](keel::usize c) { return !keel::is_nan(m(r, c)); })) ++cnt;
    });
    return cnt;
}

} // namespace

Value cov(const Value &x, const Value &y, const Value &w, const Value &nanflag, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> argv = collectFixedArgs(x, y, w, nanflag, scratch.allocator());
    CovNan nanMode = CovNan::Include;
    keel::usize nargs = argv.size();
    if (nargs >= 2u && parseCovNanFlag(argv[nargs - 1u], nanMode)) --nargs;
    keel::i32 normFlag = 0; Value matSrc; bool twoVec = false;
    if (nargs == 1u) { matSrc = argv[0]; }
    else if (nargs == 2u && !argv[1].isComplex() && argv[1].isScalar() && (argv[1].toScalar() == 0.0 || argv[1].toScalar() == 1.0)) {
        normFlag = keel::as<keel::i32>(argv[1].toScalar()); matSrc = argv[0];
    } else {
        if (nargs >= 3u) {
            const keel::f64 wv = argcheck::expectedReal(argv[2], 3u, "w", "cov");
            argcheck::expectedFlag01(wv, 3u, "w", "cov");
            normFlag = keel::as<keel::i32>(wv);
        }
        validateCovInput(argv[0], "cov"); validateCovInput(argv[1], "cov");
        matSrc = assembleXYMat(argv[0], argv[1], "cov", mr); twoVec = true;
    }
    validateCovInput(matSrc, "cov");
    if (twoVec && matSrc.dims().rows() == 0u) return Value::matrix(2u, 2u, matSrc.type(), mr);
    const bool isVec = !twoVec && (matSrc.dims().isVector() || matSrc.isScalar());
    return covMatrixDispatch(matSrc, isVec, normFlag, nanMode, mr);
}

void corrcoef(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool twoArg = (!opts.empty() && !opts[0].isText());
    if (isIntClass(x.type()) || (twoArg && isIntClass(opts[0].type())))
        throw Error("corrcoef: integers can only be combined with integers of the same class, or scalar doubles.", 0, 0, "corrcoef", "", "numkit:corrcoef:mixedClasses");
    const keel::usize nvStart = twoArg ? 1u : 0u;
    CorrcoefRows rows = CorrcoefRows::All;
    keel::f64 alpha = 0.05;
    if (nvStart < opts.size()) {
        if ((opts.size() - nvStart) % 2u != 0u) throw Error("corrcoef: Unmatched parameter name/value pair.", 0, 0, "corrcoef", "", "numkit:corrcoef:unmatchedPVPair");
        static constexpr keel::StringRef kNames[] = {"rows", "alpha"}, kRows[] = {"all", "complete", "pairwise"};
        argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNames),
                                "corrcoef", "numkit:corrcoef:invalidArgName", [&](keel::usize idx, const Value &val) {
            if (idx == 0u) {
                const keel::i32 hit = argcheck::matchStringChoice(val, keel::ArrayRef<const keel::StringRef>(kRows));
                if (hit < 0) throw Error("corrcoef: Valid row choices are 'all', 'complete', and 'pairwise'.", 0, 0, "corrcoef", "", "numkit:corrcoef:invalidRowChoice");
                rows = (hit == 0) ? CorrcoefRows::All : (hit == 1 ? CorrcoefRows::Complete : CorrcoefRows::Pairwise);
            } else {
                alpha = val.toScalar();
                if (!(alpha > 0.0 && alpha < 1.0)) throw Error("corrcoef: Alpha must be in the interval (0,1)", 0, 0, "corrcoef", "", "numkit:corrcoef:BadAlpha");
            }
        });
    }
    const bool hasComplex = x.isComplex() || (twoArg && opts[0].isComplex());
    if (hasComplex && outs.size() >= 2u) throw Error("corrcoef: cannot compute p-values for complex inputs.", 0, 0, "corrcoef", "", "numkit:corrcoef:ComplexInputs");
    if (x.dims().ndim() > 2 || (twoArg && opts[0].dims().ndim() > 2)) throw Error("corrcoef: input must be 1D or 2D", 0, 0, "corrcoef", "", "numkit:corrcoef:ndim");
    if ((!x.isComplex() && x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE)
        || (twoArg && !opts[0].isComplex() && opts[0].type() != ValueType::DOUBLE && opts[0].type() != ValueType::SINGLE))
        throw Error("corrcoef: input must be floating-point (double or single)", 0, 0, "corrcoef", "", "numkit:corrcoef:notFloat");

    if (hasComplex) {
        outs[0] = corrcoefComplexDispatch(twoArg ? assembleXYMat(x, opts[0], "corrcoef", mr) : x, rows, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool wantSingle = (x.type() == ValueType::SINGLE || (twoArg && opts[0].type() == ValueType::SINGLE));
    const Value M = twoArg ? assembleXYMat(x, opts[0], "corrcoef", mr) : x;
    const bool isVec = !twoArg && (M.dims().isVector() || M.isScalar());
    const keel::usize n = isVec ? M.numel() : M.dims().rows(), p = isVec ? 1u : M.dims().cols();

    if (rows == CorrcoefRows::All) {
        Value R64;
        keel::f64 nObs = 0.0;
        if (isVec) {
            nObs = keel::as<keel::f64>(n);
            const auto xv = coerce::viewDouble(M, scratch);
            R64 = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
            R64.dataMut<keel::f64>()[0] = (n == 0u || keel::any_of(xv, [](keel::f64 v) noexcept { return keel::is_nan(v); })) ? keel::kNaN : 1.0;
        } else if (wantSingle && outs.size() < 2u) {
            Value Rs = Value::matrix(p, p, ValueType::SINGLE, mr);
            keel::discard(stem::stats::corrcoef_matrix_f32(
                {coerce::viewSingle(M, scratch), n, p}, false,
                keel::MutMatRef<keel::f32>({Rs.dataMut<keel::f32>(), p * p}, p, p), scratch.allocator()));
            outs[0] = keel::move(Rs);
            return;
        } else {
            R64 = Value::matrix(p, p, ValueType::DOUBLE, mr);
            nObs = keel::as<keel::f64>(n);
            keel::discard(stem::stats::corrcoef_matrix_f64(
                {coerce::viewDouble(M, scratch), n, p}, false,
                keel::MutMatRef<keel::f64>({R64.dataMut<keel::f64>(), p * p}, p, p), scratch.allocator()));
        }
        computeCorrConfAndP(R64, nullptr, nObs, alpha, outs, mr);
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(R64), wantSingle, mr);
        return;
    }

    const keel::MatRef<keel::f64> mat(coerce::viewDouble(M, scratch), n, p);
    if (isVec) {
        const keel::usize nValid = countCompleteRowsMat(mat, scratch.allocator());
        Value R64 = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
        R64.dataMut<keel::f64>()[0] = (nValid <= 1u) ? keel::kNaN : 1.0;
        computeCorrConfAndP(R64, nullptr, keel::as<keel::f64>(nValid), alpha, outs, mr);
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(R64), wantSingle, mr);
        return;
    }
    Value MCounts;
    Value R64;
    if (rows == CorrcoefRows::Complete) {
        if (wantSingle && outs.size() < 2u) {
            Value Rs = Value::matrix(p, p, ValueType::SINGLE, mr);
            keel::discard(stem::stats::corrcoef_matrix_f32(
                {coerce::viewSingle(M, scratch), n, p}, true,
                keel::MutMatRef<keel::f32>({Rs.dataMut<keel::f32>(), p * p}, p, p), scratch.allocator()));
            outs[0] = keel::move(Rs);
            return;
        }
        R64 = Value::matrix(p, p, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::corrcoef_matrix_f64(
            mat, true,
            keel::MutMatRef<keel::f64>({R64.dataMut<keel::f64>(), p * p}, p, p), scratch.allocator()));
    } else {
        R64 = pairwiseCovOrCorrMat(mat, 0, true, outs.size() >= 2u ? &MCounts : nullptr, mr);
    }
    computeCorrConfAndP(R64, (rows == CorrcoefRows::Pairwise && outs.size() >= 2u) ? &MCounts : nullptr,
                        (rows == CorrcoefRows::Complete) ? keel::as<keel::f64>(countCompleteRowsMat(mat, scratch.allocator())) : 0.0,
                        alpha, outs, mr);
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(R64), wantSingle, mr);
}

Value corrcoef(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    corrcoef(x, opts, {&out, 1u}, mr);
    return out;
}

} // namespace numkit::stats
