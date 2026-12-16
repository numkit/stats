// modules/stats/src/descriptive_ts_cov.cpp
//
// Time-series sample correlation and covariance matrix utilities:
// autocorr, crosscorr, parcorr, corrcov, cholcov, nearcorr.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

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

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::stats {
namespace {

using detail::eachIndex;

template <typename KernelFn>
void runSampleCorr(const Value &y, keel::ArrayRef<Value> opts, keel::usize baseArgIdx, keel::StringRef fn,
                   bool twoSided, bool allowNumMA, KernelFn &&kernel, keel::MutArrayRef<Value> outs,
                   keel::Allocator *mr)
{
    keel::i32 numLags = -1;
    keel::i32 numMA = 0;
    keel::f64 numSTD = 2.0;
    keel::usize start = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            const keel::i32 argNum = keel::as<keel::i32>(baseArgIdx + 1u);
            numLags = argcheck::expectedInteger(argcheck::expectedReal(opts[0], argNum, "NumLags", fn), argNum, "NumLags", fn);
            argcheck::expectedPositive(keel::as<keel::f64>(numLags), argNum, "NumLags", fn);
        }
        start = 1u;
    }
    static constexpr keel::StringRef kNamesBase[] = {"numlags", "numstd"};
    static constexpr keel::StringRef kNamesAc[] = {"numlags", "numstd", "numma"};
    const auto nvNames = allowNumMA
        ? keel::ArrayRef<const keel::StringRef>(kNamesAc)
        : keel::ArrayRef<const keel::StringRef>(kNamesBase);
    argcheck::forEachNvPair(opts, start, nvNames, fn, keel::format_small<64>("numkit:{}:nv", fn).as_ref(),
                            [&](keel::usize hit, const Value &val) {
        if (hit == 0u) {
            const keel::i32 argNum = keel::as<keel::i32>(baseArgIdx + 2u);
            numLags = argcheck::expectedInteger(argcheck::expectedReal(val, argNum, "NumLags", fn), argNum, "NumLags", fn);
            argcheck::expectedPositive(keel::as<keel::f64>(numLags), argNum, "NumLags", fn);
        } else if (hit == 1u) {
            numSTD = argcheck::expectedReal(val, keel::as<keel::i32>(baseArgIdx + 2u), "NumSTD", fn);
        } else {
            const keel::i32 argNum = keel::as<keel::i32>(baseArgIdx + 2u);
            numMA = argcheck::expectedInteger(argcheck::expectedReal(val, argNum, "NumMA", fn), argNum, "NumMA", fn);
            argcheck::expectedNonNegative(keel::as<keel::f64>(numMA), argNum, "NumMA", fn);
        }
    });
    const keel::usize N = y.numel();
    if (N < 2u)
        throw Error(keel::format("{}: input series must have at least 2 observations", fn), 0, 0, fn, "", keel::format("numkit:{}:nsamples", fn));
    if (numLags >= 0 && keel::as<keel::usize>(numLags) >= N)
        throw Error(keel::format("{}: NumLags must be less than series length {}", fn, N), 0, 0, fn, "", keel::format("numkit:{}:badLags", fn));

    const keel::usize K = (numLags >= 0) ? keel::as<keel::usize>(numLags) : keel::min<keel::usize>(20u, N - 1u);
    if (keel::as<keel::usize>(numMA) > K)
        throw Error(keel::format("{}: NumMA ({}) must not exceed NumLags ({})", fn, numMA, K), 0, 0, fn, "", keel::format("numkit:{}:badNumMA", fn));

    const keel::usize len = twoSided ? (2u * K + 1u) : (K + 1u);
    Value coef = Value::matrix(len, 1u, ValueType::DOUBLE, mr);
    Value lags = Value::matrix(len, 1u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    kernel(coerce::viewDouble(y, scratch), K, keel::MutArrayRef<keel::f64>(coef.dataMut<keel::f64>(), len), scratch.allocator());
    keel::iota(lags.dataMut<keel::f64>(), lags.dataMut<keel::f64>() + len, twoSided ? -keel::as<keel::f64>(K) : 0.0);

    if (outs.size() > 2u) {
        keel::f64 qSum = 1.0;
        if (allowNumMA && numMA > 0) {
            const keel::f64 *cd = coef.data<keel::f64>();
            keel::Array<keel::usize> maIdx(keel::as<keel::usize>(numMA), scratch.allocator());
            keel::iota(maIdx.as_mut_ref(), keel::usize{1u});
            qSum = keel::accumulate(maIdx.begin(), maIdx.end(), 1.0, [&](keel::f64 acc, keel::usize j) {
                return acc + 2.0 * cd[j] * cd[j];
            });
        }
        const keel::f64 b = numSTD * keel::sqrt(qSum / keel::as<keel::f64>(N));
        Value bnd = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
        bnd.dataMut<keel::f64>()[0] = b;
        bnd.dataMut<keel::f64>()[1] = -b;
        outs[2] = keel::move(bnd);
    }
    outs[0] = keel::move(coef);
    if (outs.size() > 1u) outs[1] = keel::move(lags);
}

} // namespace

void autocorr(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runSampleCorr(y, opts, 1u, "autocorr", false, true,
                  [](keel::ArrayRef<keel::f64> yv, keel::usize K, keel::MutArrayRef<keel::f64> out, keel::Allocator *a) {
                      keel::discard(stem::stats::autocorr_1d(yv, K, out, a));
                  }, outs, mr);
}
Value autocorr(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; autocorr(y, opts, {&o, 1u}, mr); return o; }

void crosscorr(const Value &y1, const Value &y2, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (y2.numel() != y1.numel())
        throw Error("crosscorr: y1 and y2 must have the same length", 0, 0, "crosscorr", "", "numkit:crosscorr:lengthMismatch");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto y2v = coerce::viewDouble(y2, scratch);
    runSampleCorr(y1, opts, 2u, "crosscorr", true, false,
                  [&](keel::ArrayRef<keel::f64> y1v, keel::usize K, keel::MutArrayRef<keel::f64> out, keel::Allocator *a) {
                      keel::discard(stem::stats::crosscorr_1d(y1v, y2v, K, out, a));
                  }, outs, mr);
}
Value crosscorr(const Value &y1, const Value &y2, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; crosscorr(y1, y2, opts, {&o, 1u}, mr); return o; }

void parcorr(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runSampleCorr(y, opts, 1u, "parcorr", false, false,
                  [](keel::ArrayRef<keel::f64> yv, keel::usize K, keel::MutArrayRef<keel::f64> out, keel::Allocator *a) {
                      keel::discard(stem::stats::parcorr_1d(yv, K, out, a));
                  }, outs, mr);
}
Value parcorr(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; parcorr(y, opts, {&o, 1u}, mr); return o; }

void corrcov(const Value &c, const Value &checkflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (c.dims().ndim() > 2 || c.dims().rows() != c.dims().cols())
        throw Error("corrcov: input must be a square matrix", 0, 0, "corrcov", "", "numkit:corrcov:NotSquare");
    const keel::usize R = c.dims().rows();
    if (R == 0u) throw Error("corrcov: input must be non-empty", 0, 0, "corrcov", "", "numkit:corrcov:Empty");

    bool doCheck = true;
    if (!checkflag.isUnset() && !checkflag.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(checkflag, 2u, "checkflag", "corrcov");
        argcheck::expectedFlag01(fv, 2u, "checkflag", "corrcov");
        doCheck = (fv != 0.0);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cv = coerce::viewDouble(c, scratch);
    if (doCheck) {
        const auto cc = stem::stats::cholcov({cv, R, R}, scratch.allocator(), true);
        if (!cc.is_ok() || cc->non_pd_count > 0u)
            throw Error("corrcov: input must be a symmetric positive semi-definite covariance matrix",
                        0, 0, "corrcov", "", "numkit:corrcov:NotCov");
    }

    const bool wantSingle = (c.type() == ValueType::SINGLE);
    Value Rv = Value::matrix(R, R, ValueType::DOUBLE, mr), Sv = Value::matrix(R, 1u, ValueType::DOUBLE, mr);
    if (!stem::stats::corrcov({cv, R, R}, {{Rv.dataMut<keel::f64>(), R * R}, R, R}, {Sv.dataMut<keel::f64>(), R}).is_ok())
        throw Error("corrcov: negative variance on diagonal", 0, 0, "corrcov", "", "numkit:corrcov:NegativeVar");
    outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(Rv), wantSingle, mr);
    if (outs.size() > 1u) outs[1] = numkit::coerce::narrowDoubleToSingleIf(keel::move(Sv), wantSingle, mr);
}
Value corrcov(const Value &c, const Value &checkflag, keel::Allocator *mr) { Value o; corrcov(c, checkflag, {&o, 1u}, mr); return o; }

void cholcov(const Value &sigma, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    bool allowPsd = true;
    if (!flag.isUnset() && !flag.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(flag, 2u, "flag", "cholcov");
        argcheck::expectedFlag01(fv, 2u, "flag", "cholcov");
        allowPsd = (fv != 0.0);
    }
    if (sigma.dims().rows() != sigma.dims().cols())
        throw Error("cholcov: SIGMA must be square", 0, 0, "cholcov", "", "numkit:cholcov:NotSquare");
    const keel::usize R = sigma.dims().rows();
    if (R == 0u) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto resR = stem::stats::cholcov({coerce::viewDouble(sigma, scratch), R, R}, mr, allowPsd);
    if (!resR.is_ok()) throw Error("cholcov: invalid matrix", 0, 0, "cholcov", "", "numkit:cholcov:Invalid");
    const auto &res = *resR;
    if (res.non_pd_count > 0u) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(keel::as<keel::f64>(res.non_pd_count), mr);
        return;
    }
    Value T = Value::matrix(res.rows, res.cols, ValueType::DOUBLE, mr);
    if (!res.t.empty()) keel::copy_n(res.t.data(), res.rows * res.cols, T.dataMut<keel::f64>());
    outs[0] = keel::move(T);
    if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr);
}
Value cholcov(const Value &sigma, const Value &flag, keel::Allocator *mr) { Value o; cholcov(sigma, flag, {&o, 1u}, mr); return o; }

Value nearcorr(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const auto rejectA = [&](keel::StringRef why) {
        throw Error(keel::format("nearcorr: invalid value of 'A'. Expected A to be a symmetric matrix with unit diagonal and entries in [-1,1] of double or single class ({}).", why),
                    0, 0, "nearcorr", "", "numkit:nearcorr:invalidInputA");
    };
    if (!a.isNumeric() || a.numel() == 0u || a.dims().ndim() > 2)
        rejectA(keel::format("got a {}{}", keel::StringRef(mtypeName(a.type())), a.numel() == 0u ? " empty" : " non-matrix"));
    if (a.type() != ValueType::DOUBLE && a.type() != ValueType::SINGLE) rejectA("integer classes are not accepted; pass double or single");
    if (a.isComplex()) rejectA("got a complex array");
    const keel::usize N = a.dims().rows();
    if (a.dims().cols() != N) rejectA("the matrix is not square");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = coerce::viewDouble(a, scratch);
    eachIndex(N * N, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % N, j = idx / N;
        if (av[idx] < -1.0 || av[idx] > 1.0) rejectA(keel::format("entry ({},{}) is outside [-1,1]", i + 1u, j + 1u));
        if (i < j && av[idx] != av[j + i * N]) rejectA("the matrix is not symmetric");
        if (i == j && av[idx] != 1.0) rejectA(keel::format("diagonal entry ({},{}) is not 1", i + 1u, i + 1u));
    });

    const bool wantSingle = (a.type() == ValueType::SINGLE);
    keel::f64 tol = 1e-6, maxIterD = 200.0;
    keel::Array<keel::f64> wScale(scratch.allocator());
    static constexpr keel::StringRef kNv[] = {"tolerance", "maxiterations", "method", "weights"};
    const auto badOpt = [&](keel::StringRef why) {
        throw Error(keel::format("nearcorr: error in optional input arguments ({}).", why), 0, 0, "nearcorr", "", "numkit:nearcorr:optionalInputError");
    };
    argcheck::forEachNvPair(opts, 0u, keel::ArrayRef<const keel::StringRef>(kNv),
                            "nearcorr", "numkit:nearcorr:optionalInputError", [&](keel::usize hit, const Value &v) {
        if (hit == 0u) {
            if (v.type() != ValueType::DOUBLE || !v.isScalar()) badOpt("'Tolerance' must be a double scalar");
            tol = v.toScalar(); if (!(tol > 0.0)) badOpt(keel::format("'Tolerance' must be positive, got {}", tol));
        } else if (hit == 1u) {
            if (v.type() != ValueType::DOUBLE || !v.isScalar()) badOpt("'MaxIterations' must be a double scalar");
            maxIterD = v.toScalar();
            if (!(maxIterD > 0.0) || maxIterD != keel::floor(maxIterD)) badOpt(keel::format("'MaxIterations' must be a positive integer, got {}", maxIterD));
        } else if (hit == 2u) {
            keel::String mv = v.toString(); mv.to_ascii_lower_in_place();
            if (mv != "newton" && mv != "projection") badOpt(keel::format("'Method' must be 'newton' or 'projection', got '{}'", v.toString()));
        } else {
            if (!v.isNumeric() || v.isComplex() || v.numel() == 0u || v.dims().ndim() > 2 || (v.type() != ValueType::DOUBLE && v.type() != ValueType::SINGLE))
                badOpt("'Weights' must be a real float vector or symmetric matrix");
            const bool isVec = v.dims().isVector() && v.numel() == N, isMat = (v.dims().rows() == N && v.dims().cols() == N);
            if (!isVec && !isMat) badOpt("'Weights' must be a length-N vector or N-by-N matrix");
            const auto wv = coerce::viewDouble(v, scratch);
            keel::for_each(wv, [&](keel::f64 wk) { if (!(wk > 0.0) || !keel::is_finite(wk)) badOpt("'Weights' entries must be finite and positive"); });
            wScale.resize(N * N);
            eachIndex(N * N, scratch.allocator(), [&](keel::usize idx) {
                const keel::usize i = idx % N, j = idx / N;
                if (isVec) wScale[idx] = keel::sqrt(wv[i] * wv[j]);
                else { if (i < j && wv[idx] != wv[j + i * N]) badOpt("'Weights' matrix must be symmetric"); wScale[idx] = keel::sqrt(wv[idx]); }
            });
        }
    });
    if (N == 1u) return wantSingle ? Value::scalar(keel::as<keel::f32>(1.0)) : Value::scalar(1.0);
    keel::Array<keel::f64> res(N * N, 0.0, scratch.allocator());
    keel::discard(stem::stats::nearcorr(keel::MatRef<keel::f64>(av, N, N),
                                wScale.empty() ? keel::MatRef<keel::f64>{} : keel::MatRef<keel::f64>(wScale.as_ref(), N, N),
                                tol, keel::as<keel::i64>(maxIterD),
                                keel::MutMatRef<keel::f64>(res.as_mut_ref(), N, N), scratch.allocator()));
    return fromBuffer(Dims{N, N}, res.as_ref(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

} // namespace numkit::stats
