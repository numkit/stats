// modules/stats/src/descriptive/descriptive_extras.cpp
//
// Descriptive summary and utility Value adapters (bounds, iqr, maxk, mink,
// partialcorr_of/xx/xz, corr_xx/xy, detrend_of, filloutliers, range, mad,
// geomean, harmmean, moment, trimmean, prepareCurveData, prepareSurfaceData, datastats).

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
#include <keel/tuple.h>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/stats/descriptive/descriptive.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include "descriptive_detail.hpp"
#include "descriptive_extras_detail.hpp"

namespace numkit::stats {

keel::Tuple<Value, Value>
bounds(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "bounds");
    auto lo = applyAlongDim(x, d,
        [](keel::usize, const keel::f64 *s, keel::usize n) { return sliceMin(s, n); }, mr);
    auto hi = applyAlongDim(x, d,
        [](keel::usize, const keel::f64 *s, keel::usize n) { return sliceMax(s, n); }, mr);
    return keel::make_tuple(keel::move(lo), keel::move(hi));
}

Value iqr(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "iqr");
    return applyAlongDim(x, d,
        [](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            keel::Array<keel::f64> buf;
            buf.reserve(n);
            for (keel::usize i = 0; i < n; ++i)
                if (!keel::is_nan(s[i])) buf.push_back(s[i]);
            const keel::usize k = buf.size();
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            keel::Array<keel::f64> buf2 = buf.clone();
            const keel::f64 q3 = slice_quantile(buf.data(), k, 0.75);
            const keel::f64 q1 = slice_quantile(buf2.data(), k, 0.25);
            return q3 - q1;
        }, mr);
}

Value maxk(const Value &x, keel::i32 k, keel::i32 dim, keel::Allocator *mr)
{
    return topKAlongDim(x, dim, k, /*ascending=*/false, "maxk", mr);
}

Value mink(const Value &x, keel::i32 k, keel::i32 dim, keel::Allocator *mr)
{
    return topKAlongDim(x, dim, k, /*ascending=*/true, "mink", mr);
}

namespace {

void partialcorr_of_argcheck(const Value &X, const Value &Y, const Value &Z)
{
    if (X.dims().ndim() != 2 || Y.dims().ndim() != 2 || Z.dims().ndim() != 2)
        throw Error("partialcorr: X, Y, Z must be 2D matrices",
                    0, 0, "partialcorr", "", "numkit:partialcorr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize mY = keel::as<keel::usize>(Y.dims().dim(0));
    const keel::usize mZ = keel::as<keel::usize>(Z.dims().dim(0));
    if (mY != m || mZ != m)
        throw Error("partialcorr: X, Y, Z must have the same number of rows",
                    0, 0, "partialcorr", "", "numkit:partialcorr:dimMismatch");
}

} // namespace

Value partialcorr_of(const Value &X, const Value &Y, const Value &Z, keel::Allocator *mr)
{
    partialcorr_of_argcheck(X, Y, Z);
    const keel::usize m = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize pX = keel::as<keel::usize>(X.dims().dim(1));
    const keel::usize pY = keel::as<keel::usize>(Y.dims().dim(1));
    const keel::usize pZ = keel::as<keel::usize>(Z.dims().dim(1));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize pZ1 = pZ + 1;
    keel::Array<keel::f64> Zf(m * pZ1, scratch.allocator());
    for (keel::usize i = 0; i < m; ++i) Zf[i + 0 * m] = 1.0;
    const keel::f64 *Zd = Z.doubleData();
    for (keel::usize j = 0; j < pZ; ++j)
        for (keel::usize i = 0; i < m; ++i)
            Zf[i + (j + 1) * m] = Zd[i + j * m];

    keel::Array<keel::f64> M(pZ1 * pZ1, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < pZ1; ++i)
        for (keel::usize j = 0; j < pZ1; ++j) {
            keel::f64 s = 0.0;
            for (keel::usize k = 0; k < m; ++k)
                s += Zf[k + i * m] * Zf[k + j * m];
            M[i + j * pZ1] = s;
        }

    auto regressOut = [&](const Value &W) -> keel::Array<keel::f64> {
        const keel::usize p = keel::as<keel::usize>(W.dims().dim(1));
        const keel::f64 *Wd = W.doubleData();
        keel::Array<keel::f64> Res(m * p, 0.0, scratch.allocator());
        for (keel::usize col = 0; col < p; ++col) {
            residualiseColumn_local(Zf.data(), m, pZ1, M.data(),
                                    Wd + col * m, Res.data() + col * m, mr);
        }
        return Res;
    };

    auto Xres_data = regressOut(X);
    auto Yres_data = regressOut(Y);

    auto Rout = Value::matrix(pX, pY, ValueType::DOUBLE, mr);
    keel::f64 *R = Rout.doubleDataMut();
    for (keel::usize i = 0; i < pX; ++i)
        for (keel::usize j = 0; j < pY; ++j)
            R[i + j * pX] = pearsonOnResiduals(Xres_data.data() + i * m,
                                                Yres_data.data() + j * m, m);
    return Rout;
}

Value partialcorr_xx(const Value &X, keel::Allocator *mr)
{
    if (X.dims().ndim() != 2)
        throw Error("partialcorr: X must be a 2D matrix",
                    0, 0, "partialcorr", "", "numkit:partialcorr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize p = keel::as<keel::usize>(X.dims().dim(1));

    auto Rout = Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::f64 *R = Rout.doubleDataMut();
    for (keel::usize i = 0; i < p; ++i) R[i + i * p] = 1.0;
    if (p < 2 || m < 2) return Rout;

    const keel::f64 *Xd = X.doubleData();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize pC = (p >= 2) ? (p - 1) : 1;
    keel::Array<keel::f64> C(m * pC, 0.0, scratch.allocator());
    keel::Array<keel::f64> MM(pC * pC, 0.0, scratch.allocator());
    keel::Array<keel::f64> ri(m, 0.0, scratch.allocator());
    keel::Array<keel::f64> rj(m, 0.0, scratch.allocator());

    for (keel::usize i = 0; i < p; ++i) {
        for (keel::usize j = i + 1; j < p; ++j) {
            keel::fill(C.begin(), C.end(), 0.0);
            for (keel::usize k = 0; k < m; ++k) C[k + 0 * m] = 1.0;
            keel::usize cidx = 1;
            for (keel::usize k = 0; k < p; ++k) {
                if (k == i || k == j) continue;
                for (keel::usize r = 0; r < m; ++r)
                    C[r + cidx * m] = Xd[r + k * m];
                ++cidx;
            }
            keel::fill(MM.begin(), MM.end(), 0.0);
            for (keel::usize a = 0; a < pC; ++a)
                for (keel::usize b = 0; b < pC; ++b) {
                    keel::f64 s = 0.0;
                    for (keel::usize k = 0; k < m; ++k)
                        s += C[k + a * m] * C[k + b * m];
                    MM[a + b * pC] = s;
                }
            residualiseColumn_local(C.data(), m, pC, MM.data(),
                                    Xd + i * m, ri.data(), mr);
            residualiseColumn_local(C.data(), m, pC, MM.data(),
                                    Xd + j * m, rj.data(), mr);
            const keel::f64 rij = pearsonOnResiduals(ri.data(), rj.data(), m);
            R[i + j * p] = rij;
            R[j + i * p] = rij;
        }
    }
    return Rout;
}

Value partialcorr_xz(const Value &X, const Value &Z, keel::Allocator *mr)
{
    auto R = partialcorr_of(X, X, Z, mr);
    const keel::usize p = keel::as<keel::usize>(R.dims().dim(0));
    keel::f64 *Rd = R.doubleDataMut();
    for (keel::usize i = 0; i < p; ++i) Rd[i + i * p] = 1.0;
    for (keel::usize i = 0; i < p; ++i)
        for (keel::usize j = i + 1; j < p; ++j) {
            const keel::f64 m = 0.5 * (Rd[i + j * p] + Rd[j + i * p]);
            Rd[i + j * p] = m;
            Rd[j + i * p] = m;
        }
    return R;
}

Value corr_xx(const Value &X, keel::Allocator *mr)
{
    return corrcoef(X, mr);
}

Value corr_xy(const Value &X, const Value &Y, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize p = (X.dims().ndim() >= 2) ? keel::as<keel::usize>(X.dims().dim(1)) : 1;
    if (keel::as<keel::usize>(Y.dims().dim(0)) != n)
        throw Error("corr: X and Y must have the same number of rows",
                    0, 0, "corr", "", "numkit:corr:rows");
    const keel::usize q = (Y.dims().ndim() >= 2) ? keel::as<keel::usize>(Y.dims().dim(1)) : 1;

    auto out = Value::matrix(p, q, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    keel::Array<keel::f64> mx(p), my(q), nrmX(p), nrmY(q);
    for (keel::usize i = 0; i < p; ++i) {
        keel::f64 s = 0.0;
        for (keel::usize r = 0; r < n; ++r) s += X.elemAsDouble(r + i * n);
        mx[i] = s / keel::f64(n);
    }
    for (keel::usize j = 0; j < q; ++j) {
        keel::f64 s = 0.0;
        for (keel::usize r = 0; r < n; ++r) s += Y.elemAsDouble(r + j * n);
        my[j] = s / keel::f64(n);
    }
    for (keel::usize i = 0; i < p; ++i) {
        keel::f64 ss = 0.0;
        for (keel::usize r = 0; r < n; ++r) {
            const keel::f64 d = X.elemAsDouble(r + i * n) - mx[i];
            ss += d * d;
        }
        nrmX[i] = keel::sqrt(ss);
    }
    for (keel::usize j = 0; j < q; ++j) {
        keel::f64 ss = 0.0;
        for (keel::usize r = 0; r < n; ++r) {
            const keel::f64 d = Y.elemAsDouble(r + j * n) - my[j];
            ss += d * d;
        }
        nrmY[j] = keel::sqrt(ss);
    }
    for (keel::usize j = 0; j < q; ++j) {
        for (keel::usize i = 0; i < p; ++i) {
            keel::f64 s = 0.0;
            for (keel::usize r = 0; r < n; ++r) {
                const keel::f64 dx = X.elemAsDouble(r + i * n) - mx[i];
                const keel::f64 dy = Y.elemAsDouble(r + j * n) - my[j];
                s += dx * dy;
            }
            const keel::f64 denom = nrmX[i] * nrmY[j];
            od[i + j * p] = (denom > 0.0) ? (s / denom)
                                          : keel::Limits<keel::f64>::quiet_nan();
        }
    }
    return out;
}

Value detrend_of(const Value &x, keel::i32 order, keel::Allocator *mr)
{
    const Value ord = Value::scalar(keel::as<keel::f64>(order), mr);
    return detrend_full(x, keel::ArrayRef<Value>(&ord, 1), mr);
}

Value detrendBP_of(const Value &x, keel::ArrayRef<keel::f64> bpUser,
                   keel::Allocator *mr)
{
    if (x.numel() == 0) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    const keel::usize r = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize c = (x.dims().ndim() >= 2) ? keel::as<keel::usize>(x.dims().dim(1)) : 1;
    const keel::usize N = (r == 1 || c == 1) ? r * c : r;
    if (N < 2) {
        auto out = Value::matrix(r, c, ValueType::DOUBLE, mr);
        const keel::f64 *src0 = x.doubleData();
        keel::f64 *dst0 = out.doubleDataMut();
        for (keel::usize i = 0; i < N; ++i) dst0[i] = src0[i];
        return out;
    }

    keel::Array<keel::f64> bps;
    bps.push_back(0.0);
    for (keel::f64 v : bpUser) {
        const keel::f64 off = keel::floor(v + 0.5);
        if (off > 0.0 && off < keel::as<keel::f64>(N - 1)) bps.push_back(off);
    }
    bps.push_back(keel::as<keel::f64>(N - 1));
    keel::sort(bps.begin(), bps.end());
    bps.resize(keel::unique(bps.begin(), bps.end()) - bps.begin());
    const keel::usize lb = bps.size() - 1;
    const keel::usize k = lb + 1;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> a(N * k, 0.0, scratch.allocator());
    for (keel::usize row = 0; row < N; ++row) a[(k - 1) * N + row] = 1.0;
    for (keel::usize kb = 0; kb < lb; ++kb) {
        const keel::usize off = keel::as<keel::usize>(bps[kb]);
        const keel::usize M = N - off;
        for (keel::usize i = 0; i < M; ++i)
            a[kb * N + (off + i)] = keel::as<keel::f64>(i + 1) / keel::as<keel::f64>(M);
    }

    auto out = Value::matrix(r, c, ValueType::DOUBLE, mr);
    const keel::f64 *xd = x.doubleData();
    keel::f64 *od = out.doubleDataMut();
    if (r == 1 || c == 1) {
        detrendColumnBP(a.data(), N, k, xd, od, scratch.allocator());
    } else {
        for (keel::usize j = 0; j < c; ++j)
            detrendColumnBP(a.data(), N, k, xd + j * r, od + j * r, scratch.allocator());
    }
    return out;
}

Value isoutlier_of(const Value &x, keel::Allocator *mr)
{
    return isoutlier_full(x, keel::ArrayRef<Value>(), false, mr).tf;
}

Value filloutliers_of(const Value &x, const Value &fillArg, keel::StringRef detect,
                      keel::f64 thresholdFactor, keel::f64 loP, keel::f64 hiP,
                      keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n == 0) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    const keel::f64 *xd = x.doubleData();
    const keel::usize r = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize c = (x.dims().ndim() >= 2) ? keel::as<keel::usize>(x.dims().dim(1)) : 1;
    auto out = Value::matrix(r, c, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    keel::copy(xd, xd + n, od);

    bool fill_is_constant = false;
    keel::f64 constVal = 0.0;
    keel::String fillMethod;
    if (fillArg.isChar() || fillArg.isString()) {
        fillMethod = fillArg.toString();
        const keel::StringRef fm = fillMethod.as_ref();
        if (fm != "center" && fm != "clip" &&
            fm != "previous" && fm != "next" &&
            fm != "nearest" && fm != "linear")
            throw Error("filloutliers: fillmethod must be a scalar, "
                        "'center', 'clip', 'previous', 'next', "
                        "'nearest', or 'linear'",
                        0, 0, "filloutliers", "", "numkit:filloutliers:fillmethod");
    } else {
        fill_is_constant = true;
        constVal = fillArg.toScalar();
    }

    auto run_col = [&](keel::f64 *p, keel::usize len) {
        FoDetect d = (detect == "percentiles")
                       ? detect_percentile_column(p, len, loP, hiP)
                       : detect_one_column(p, len, detect, thresholdFactor);
        apply_fill(p, len, d.mask, d.center, d.lo, d.hi,
                   fillMethod.as_ref(), constVal, fill_is_constant);
    };
    if (r == 1) {
        run_col(od, c);
    } else {
        for (keel::usize col = 0; col < c; ++col)
            run_col(od + col * r, r);
    }
    return out;
}

Value filloutliers(const Value &A, const Value &fillMethod,
                   keel::StringRef findMethod, keel::f64 thresholdFactor,
                   keel::Allocator *mr)
{
    keel::String detect = keel::String::from(findMethod);
    detect.to_ascii_lower_in_place();
    const keel::StringRef detRef = detect.as_ref();
    if (detRef != "median" && detRef != "mean" && detRef != "quartiles")
        throw Error("filloutliers: findMethod must be 'median', 'mean', or "
                    "'quartiles' for the C++ API ('percentiles' and "
                    "grubbs/gesd/movmedian/movmean are script-only / deferred)",
                    0, 0, "filloutliers", "", "numkit:filloutliers:findmethod");
    keel::f64 tf = keel::is_nan(thresholdFactor)
        ? 3.0
        : ((detRef == "quartiles") ? 2.0 * thresholdFactor : thresholdFactor);
    return filloutliers_of(A, fillMethod, detRef, tf, 0.0, 0.0, mr);
}

Value rmoutliers_of(const Value &x, keel::Allocator *mr)
{
    return rmoutliers_full(x, keel::ArrayRef<Value>(), mr).B;
}

Value fillmissing_of(const Value &x, keel::StringRef method, keel::f64 constVal,
                     keel::Allocator *mr)
{
    const Value m = Value::fromString(method, mr);
    if (method == "constant") {
        const Value cv = Value::scalar(constVal, mr);
        const Value tail[2] = {m, cv};
        return fillmissing_full(x, keel::ArrayRef<Value>(tail, 2), false, mr).B;
    }
    return fillmissing_full(x, keel::ArrayRef<Value>(&m, 1), false, mr).B;
}

Value rmmissing_of(const Value &x, keel::Allocator *mr)
{
    return rmmissing_full(x, keel::ArrayRef<Value>(), mr).B;
}

Value standardizeMissing_of(const Value &x, const Value &indicators,
                            keel::Allocator *mr)
{
    return standardizeMissing_full(x, indicators, mr);
}

Value range_of(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "range");
    return applyAlongDim(x, d,
        [](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            if (n == 0) return keel::Limits<keel::f64>::quiet_nan();
            keel::f64 lo = s[0], hi = s[0];
            for (keel::usize i = 1; i < n; ++i) {
                if (s[i] < lo) lo = s[i];
                if (s[i] > hi) hi = s[i];
            }
            return hi - lo;
        }, mr);
}

Value mad_of(const Value &x, keel::i32 flag, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "mad");
    if (flag == 0) {
        return applyAlongDim(x, d,
            [](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
                keel::Array<keel::f64> v;
                v.reserve(n);
                for (keel::usize i = 0; i < n; ++i)
                    if (!keel::is_nan(s[i])) v.push_back(s[i]);
                const keel::usize k = v.size();
                if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
                keel::f64 mean = 0.0;
                for (keel::usize i = 0; i < k; ++i) mean += v[i];
                mean /= keel::as<keel::f64>(k);
                keel::f64 sum = 0.0;
                for (keel::usize i = 0; i < k; ++i) sum += keel::abs(v[i] - mean);
                return sum / keel::as<keel::f64>(k);
            }, mr);
    }
    return applyAlongDim(x, d,
        [](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            keel::Array<keel::f64> buf;
            buf.reserve(n);
            for (keel::usize i = 0; i < n; ++i)
                if (!keel::is_nan(s[i])) buf.push_back(s[i]);
            const keel::usize k = buf.size();
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 med = slice_quantile(buf.data(), k, 0.5);
            keel::Array<keel::f64> dev(k);
            for (keel::usize i = 0; i < k; ++i) dev[i] = keel::abs(buf[i] - med);
            return slice_quantile(dev.data(), k, 0.5);
        }, mr);
}

Value geomean_of(const Value &x, keel::i32 dim, bool omitnan, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "geomean");
    return applyAlongDim(x, d,
        [omitnan](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            keel::f64 sum = 0.0;
            keel::usize k = 0;
            for (keel::usize i = 0; i < n; ++i) {
                if (omitnan && keel::is_nan(s[i])) continue;
                if (s[i] < 0.0) return keel::Limits<keel::f64>::quiet_nan();
                if (s[i] == 0.0) return 0.0;
                sum += keel::log(s[i]);
                ++k;
            }
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            return keel::exp(sum / keel::as<keel::f64>(k));
        }, mr);
}

Value harmmean_of(const Value &x, keel::i32 dim, bool omitnan, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "harmmean");
    return applyAlongDim(x, d,
        [omitnan](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            keel::f64 sum = 0.0;
            keel::usize k = 0;
            for (keel::usize i = 0; i < n; ++i) {
                if (omitnan && keel::is_nan(s[i])) continue;
                if (s[i] <= 0.0) return keel::Limits<keel::f64>::quiet_nan();
                sum += 1.0 / s[i];
                ++k;
            }
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            return keel::as<keel::f64>(k) / sum;
        }, mr);
}

Value moment_of(const Value &x, keel::i32 order, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "moment");
    const keel::i32 k = order;
    return applyAlongDim(x, d,
        [k](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            if (n == 0 || k < 0) return keel::Limits<keel::f64>::quiet_nan();
            if (k == 0) return 1.0;
            if (k == 1) return 0.0;
            keel::f64 mean = 0.0;
            for (keel::usize i = 0; i < n; ++i) mean += s[i];
            mean /= keel::as<keel::f64>(n);
            keel::f64 sum = 0.0;
            for (keel::usize i = 0; i < n; ++i) {
                const keel::f64 d2 = s[i] - mean;
                sum += keel::pow(d2, k);
            }
            return sum / keel::as<keel::f64>(n);
        }, mr);
}

Value trimmean_of(const Value &x, keel::f64 pct, keel::i32 dim, bool useFloor,
                  keel::Allocator *mr)
{
    if (pct < 0.0 || pct >= 100.0)
        throw Error("trimmean: percent must be in [0, 100)",
                    0, 0, "trimmean", "", "numkit:trimmean:badPct");
    const keel::i32 d = resolveDim(x, dim, "trimmean");
    const keel::f64 p = pct;
    return applyAlongDim(x, d,
        [p, useFloor](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            if (n == 0) return keel::Limits<keel::f64>::quiet_nan();
            const keel::f64 kf = keel::as<keel::f64>(n) * p / 200.0;
            const keel::usize k = useFloor
                ? keel::as<keel::usize>(keel::floor(kf))
                : keel::as<keel::usize>(keel::max(0.0, keel::ceil(kf - 0.5)));
            if (2 * k >= n) return keel::Limits<keel::f64>::quiet_nan();
            keel::Array<keel::f64> buf(keel::ArrayRef<keel::f64>(s, n));
            keel::sort(buf.begin(), buf.end());
            keel::f64 sum = 0.0;
            for (keel::usize i = k; i < n - k; ++i) sum += buf[i];
            return sum / keel::as<keel::f64>(n - 2 * k);
        }, mr);
}

keel::Tuple<Value, Value, Value>
prepareCurveData(const Value &x, const Value &y, const Value &w, keel::Allocator *mr)
{
    const keel::usize Nx = x.numel();
    const keel::usize Ny = y.numel();
    const bool hasW = !w.isEmpty();
    const keel::usize Nw = hasW ? w.numel() : Nx;
    if (Nx != Ny || (hasW && Nw != Nx))
        throw Error(keel::format("prepareCurveData: x, y{} must be same length",
                                 hasW ? ", w" : ""),
                    0, 0, "prepareCurveData", "", "numkit:prepCD:size");

    keel::Array<keel::f64> xv(Nx), yv(Nx), wv(hasW ? Nx : 0);
    keel::Array<keel::u8> keep(Nx, 1);
    for (keel::usize i = 0; i < Nx; ++i) {
        xv[i] = x.elemAsDouble(i);
        yv[i] = y.elemAsDouble(i);
        if (hasW) wv[i] = w.elemAsDouble(i);
        if (!finite_double(xv[i]) || !finite_double(yv[i]) ||
            (hasW && !finite_double(wv[i])))
            keep[i] = 0;
    }

    Value xo = pack_filtered(xv, keep, mr);
    Value yo = pack_filtered(yv, keep, mr);
    Value wo = hasW ? pack_filtered(wv, keep, mr)
                    : Value::matrix(0, 1, ValueType::DOUBLE, mr);
    return {keel::move(xo), keel::move(yo), keel::move(wo)};
}

keel::Tuple<Value, Value, Value>
prepareSurfaceData(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize Nz = z.numel();
    auto broadcastTo = [&](const Value &v, keel::usize target) -> keel::Array<keel::f64> {
        keel::Array<keel::f64> out(target);
        if (v.numel() == target) {
            for (keel::usize i = 0; i < target; ++i) out[i] = v.elemAsDouble(i);
        } else {
            const auto &dz = z.dims();
            const keel::usize rows = dz.rows();
            const keel::usize cols = dz.cols();
            if (v.numel() == cols) {
                for (keel::usize c = 0; c < cols; ++c)
                    for (keel::usize r = 0; r < rows; ++r)
                        out[r + c * rows] = v.elemAsDouble(c);
            } else if (v.numel() == rows) {
                for (keel::usize c = 0; c < cols; ++c)
                    for (keel::usize r = 0; r < rows; ++r)
                        out[r + c * rows] = v.elemAsDouble(r);
            } else {
                throw Error("prepareSurfaceData: x, y, z size mismatch",
                            0, 0, "prepareSurfaceData", "", "numkit:prepSD:size");
            }
        }
        return out;
    };

    keel::Array<keel::f64> xv = broadcastTo(x, Nz);
    keel::Array<keel::f64> yv = broadcastTo(y, Nz);
    keel::Array<keel::f64> zv(Nz);
    for (keel::usize i = 0; i < Nz; ++i) zv[i] = z.elemAsDouble(i);

    keel::Array<keel::u8> keep(Nz, 1);
    for (keel::usize i = 0; i < Nz; ++i) {
        if (!finite_double(xv[i]) || !finite_double(yv[i]) || !finite_double(zv[i]))
            keep[i] = 0;
    }

    Value xo = pack_filtered(xv, keep, mr);
    Value yo = pack_filtered(yv, keep, mr);
    Value zo = pack_filtered(zv, keep, mr);
    return {keel::move(xo), keel::move(yo), keel::move(zo)};
}

keel::Tuple<Value, Value, Value, Value, Value, Value, Value>
datastats(const Value &x, keel::Allocator *mr)
{
    const keel::usize N = x.numel();
    keel::Array<keel::f64> v;
    v.reserve(N);
    for (keel::usize i = 0; i < N; ++i) v.push_back(x.elemAsDouble(i));

    const auto nan = keel::Limits<keel::f64>::quiet_nan();
    if (N == 0) {
        return keel::make_tuple(Value::scalar(0.0, mr),
                                Value::scalar(nan, mr),
                                Value::scalar(nan, mr),
                                Value::scalar(nan, mr),
                                Value::scalar(nan, mr),
                                Value::scalar(nan, mr),
                                Value::scalar(nan, mr));
    }

    keel::f64 mn = v[0], mx = v[0], sum = 0.0;
    for (keel::f64 vi : v) {
        if (vi < mn) mn = vi;
        if (vi > mx) mx = vi;
        sum += vi;
    }
    const keel::f64 mean = sum / keel::as<keel::f64>(N);

    keel::Array<keel::f64> sorted = v.clone();
    keel::sort(sorted.begin(), sorted.end());
    const keel::f64 median = (N % 2 == 1)
        ? sorted[N / 2]
        : 0.5 * (sorted[N / 2 - 1] + sorted[N / 2]);

    keel::f64 sd = 0.0;
    if (N > 1) {
        keel::f64 sq = 0.0;
        for (keel::f64 vi : v) { const keel::f64 d = vi - mean; sq += d * d; }
        sd = keel::sqrt(sq / keel::as<keel::f64>(N - 1));
    }
    const keel::f64 range = mx - mn;

    return keel::make_tuple(Value::scalar(keel::as<keel::f64>(N), mr),
                            Value::scalar(mx,     mr),
                            Value::scalar(mn,     mr),
                            Value::scalar(mean,   mr),
                            Value::scalar(median, mr),
                            Value::scalar(range,  mr),
                            Value::scalar(sd,     mr));
}

} // namespace numkit::stats
