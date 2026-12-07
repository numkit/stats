// modules/stats/src/descriptive/descriptive_extras.cpp
//
// Descriptive summary and utility Value adapters (bounds, iqr, maxk, mink,
// partialcorr_of/xx/xz, corr_xx/xy, detrend_of, filloutliers, range, mad,
// geomean, harmmean, moment, trimmean, prepareCurveData, prepareSurfaceData, datastats),
// delegating numerical kernels to stem::stats and keel::vmath.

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
#include <stem/stats.h>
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
        [mr](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Array<keel::f64> buf(scratch.allocator());
            buf.reserve(n);
            for (keel::usize i = 0; i < n; ++i)
                if (!keel::is_nan(s[i])) buf.push_back(s[i]);
            const keel::usize k = buf.size();
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            keel::Array<keel::f64> buf2(buf.as_ref(), scratch.allocator());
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
    auto Rout = Value::matrix(pX, pY, ValueType::DOUBLE, mr);
    (void)stem::stats::partialcorr_xyz(
        keel::MatRef<keel::f64>(X.viewDouble(scratch), m, pX),
        keel::MatRef<keel::f64>(Y.viewDouble(scratch), m, pY),
        keel::MatRef<keel::f64>(Z.viewDouble(scratch), m, pZ),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Rout.doubleDataMut(), pX * pY), pX, pY),
        scratch.allocator());
    return Rout;
}

Value partialcorr_xx(const Value &X, keel::Allocator *mr)
{
    if (X.dims().ndim() != 2)
        throw Error("partialcorr: X must be a 2D matrix",
                    0, 0, "partialcorr", "", "numkit:partialcorr:notMatrix");
    const keel::usize m = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize p = keel::as<keel::usize>(X.dims().dim(1));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto Rout = Value::matrix(p, p, ValueType::DOUBLE, mr);
    (void)stem::stats::partialcorr_xx(
        keel::MatRef<keel::f64>(X.viewDouble(scratch), m, p),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Rout.doubleDataMut(), p * p), p, p),
        scratch.allocator());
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

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto out = Value::matrix(p, q, ValueType::DOUBLE, mr);
    (void)stem::stats::corr_xy_matrix(
        keel::MatRef<keel::f64>(X.viewDouble(scratch), n, p),
        keel::MatRef<keel::f64>(Y.viewDouble(scratch), n, q),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), p * q), p, q),
        scratch.allocator());
    return out;
}

Value detrend_of(const Value &x, keel::i32 order, keel::Allocator *mr)
{
    const Value ord = Value::scalar(keel::as<keel::f64>(order), mr);
    return detrend_full(x, keel::ArrayRef<Value>(&ord, 1), mr);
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
    const keel::usize r = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize c = (x.dims().ndim() >= 2) ? keel::as<keel::usize>(x.dims().dim(1)) : 1;
    auto out = Value::matrix(r, c, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    x.copyAsDouble(keel::MutArrayRef<keel::f64>(od, n));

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
            return (n == 0) ? keel::Limits<keel::f64>::quiet_nan()
                            : (sliceMax(s, n) - sliceMin(s, n));
        }, mr);
}

Value mad_of(const Value &x, keel::i32 flag, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "mad");
    const bool medianBased = (flag != 0);
    return applyAlongDim(x, d,
        [medianBased, mr](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            return stem::stats::mad_1d(keel::ArrayRef<keel::f64>(s, n), medianBased, mr);
        }, mr);
}

Value geomean_of(const Value &x, keel::i32 dim, bool omitnan, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "geomean");
    return applyAlongDim(x, d,
        [omitnan](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            return stem::stats::geomean_1d(keel::ArrayRef<keel::f64>(s, n), omitnan);
        }, mr);
}

Value harmmean_of(const Value &x, keel::i32 dim, bool omitnan, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "harmmean");
    return applyAlongDim(x, d,
        [omitnan](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            return stem::stats::harmmean_1d(keel::ArrayRef<keel::f64>(s, n), omitnan);
        }, mr);
}

Value moment_of(const Value &x, keel::i32 order, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 d = resolveDim(x, dim, "moment");
    return applyAlongDim(x, d,
        [order](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            return stem::stats::central_moment_1d(keel::ArrayRef<keel::f64>(s, n), order);
        }, mr);
}

Value trimmean_of(const Value &x, keel::f64 pct, keel::i32 dim, bool useFloor,
                  keel::Allocator *mr)
{
    if (pct < 0.0 || pct >= 100.0)
        throw Error("trimmean: percent must be in [0, 100)",
                    0, 0, "trimmean", "", "numkit:trimmean:badPct");
    const keel::i32 d = resolveDim(x, dim, "trimmean");
    return applyAlongDim(x, d,
        [pct, useFloor, mr](keel::usize, const keel::f64 *s, keel::usize n) -> keel::f64 {
            return stem::stats::trimmean_1d(keel::ArrayRef<keel::f64>(s, n), pct, useFloor, mr);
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

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> wv = hasW ? w.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::u8> keep(Nx, 1, scratch.allocator());
    for (keel::usize i = 0; i < Nx; ++i) {
        if (!finite_double(xv[i]) || !finite_double(yv[i]) ||
            (hasW && !finite_double(wv[i])))
            keep[i] = 0;
    }

    Value xo = pack_filtered(xv, keep.as_ref(), mr);
    Value yo = pack_filtered(yv, keep.as_ref(), mr);
    Value wo = hasW ? pack_filtered(wv, keep.as_ref(), mr)
                    : Value::matrix(0, 1, ValueType::DOUBLE, mr);
    return {keel::move(xo), keel::move(yo), keel::move(wo)};
}

keel::Tuple<Value, Value, Value>
prepareSurfaceData(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize Nz = z.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto broadcastTo = [&](const Value &v, keel::usize target) -> keel::Array<keel::f64> {
        const keel::ArrayRef<keel::f64> vd = v.viewDouble(scratch);
        keel::Array<keel::f64> out(target, 0.0, scratch.allocator());
        if (vd.size() == target) {
            keel::copy_n(vd.data(), target, out.data());
        } else {
            const auto &dz = z.dims();
            const keel::usize rows = dz.rows();
            const keel::usize cols = dz.cols();
            if (vd.size() == cols) {
                for (keel::usize c = 0; c < cols; ++c)
                    keel::fill_n(out.data() + c * rows, rows, vd[c]);
            } else if (vd.size() == rows) {
                for (keel::usize c = 0; c < cols; ++c)
                    keel::copy_n(vd.data(), rows, out.data() + c * rows);
            } else {
                throw Error("prepareSurfaceData: x, y, z size mismatch",
                            0, 0, "prepareSurfaceData", "", "numkit:prepSD:size");
            }
        }
        return out;
    };

    keel::Array<keel::f64> xv = broadcastTo(x, Nz);
    keel::Array<keel::f64> yv = broadcastTo(y, Nz);
    const keel::ArrayRef<keel::f64> zv = z.viewDouble(scratch);

    keel::Array<keel::u8> keep(Nz, 1, scratch.allocator());
    for (keel::usize i = 0; i < Nz; ++i) {
        if (!finite_double(xv[i]) || !finite_double(yv[i]) || !finite_double(zv[i]))
            keep[i] = 0;
    }

    Value xo = pack_filtered(xv.as_ref(), keep.as_ref(), mr);
    Value yo = pack_filtered(yv.as_ref(), keep.as_ref(), mr);
    Value zo = pack_filtered(zv, keep.as_ref(), mr);
    return {keel::move(xo), keel::move(yo), keel::move(zo)};
}

keel::Tuple<Value, Value, Value, Value, Value, Value, Value>
datastats(const Value &x, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto st = stem::stats::datastats_1d(x.viewDouble(scratch), scratch.allocator());
    return keel::make_tuple(Value::scalar(keel::as<keel::f64>(st.count), mr),
                            Value::scalar(st.max_val,    mr),
                            Value::scalar(st.min_val,    mr),
                            Value::scalar(st.mean_val,   mr),
                            Value::scalar(st.median_val, mr),
                            Value::scalar(st.range_val,  mr),
                            Value::scalar(st.std_val,    mr));
}

} // namespace numkit::stats
