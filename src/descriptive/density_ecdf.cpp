// modules/stats/src/descriptive/density_ecdf.cpp
//
// MATLAB `ksdensity`, `ecdf`, and `ecdfhist` Value adapters delegating pure
// numerical density/CDF/hazard math to stem::stats.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <numkit/stats/descriptive/descriptive.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "descriptive_extras_detail.hpp"

namespace numkit::stats {
namespace {

stem::stats::KsKernel parseKsKernel(keel::StringRef raw)
{
    keel::String s = keel::String::from(raw);
    s.to_ascii_lower_in_place();
    const keel::StringRef sr = s.as_ref();
    if (sr == "normal" || sr == "gauss" || sr == "gaussian")
        return stem::stats::KsKernel::Normal;
    if (sr == "box" || sr == "rectangular" || sr == "rect")
        return stem::stats::KsKernel::Box;
    if (sr == "triangle" || sr == "triangular")
        return stem::stats::KsKernel::Triangle;
    if (sr == "epanechnikov" || sr == "epan")
        return stem::stats::KsKernel::Epanechnikov;
    throw Error(keel::format("ksdensity: unknown Kernel '{}'", raw),
                0, 0, "ksdensity", "", "numkit:ksdensity:kernel");
}

stem::stats::KsMode parseKsMode(keel::StringRef raw)
{
    if (raw.empty()) return stem::stats::KsMode::Pdf;
    keel::String s = keel::String::from(raw);
    s.to_ascii_lower_in_place();
    const keel::StringRef sr = s.as_ref();
    if (sr == "pdf") return stem::stats::KsMode::Pdf;
    if (sr == "cdf") return stem::stats::KsMode::Cdf;
    if (sr == "survivor") return stem::stats::KsMode::Survivor;
    if (sr == "cumhazard" || sr == "cumulative hazard")
        return stem::stats::KsMode::CumHazard;
    if (sr == "icdf") return stem::stats::KsMode::Icdf;
    throw Error(keel::format("ksdensity: unknown Function '{}'", sr),
                0, 0, "ksdensity", "", "numkit:ksdensity:badfn");
}

stem::stats::EcdfMode parseEcdfMode(keel::StringRef raw)
{
    if (raw.empty()) return stem::stats::EcdfMode::Cdf;
    keel::String s = keel::String::from(raw);
    s.to_ascii_lower_in_place();
    const keel::StringRef sr = s.as_ref();
    if (sr == "cdf") return stem::stats::EcdfMode::Cdf;
    if (sr == "survivor") return stem::stats::EcdfMode::Survivor;
    if (sr == "cumulative hazard" || sr == "cumhazard")
        return stem::stats::EcdfMode::CumHazard;
    throw Error(keel::format("ecdf: unknown Function mode '{}'", sr),
                0, 0, "ecdf", "", "numkit:ecdf:badmode");
}

} // namespace

KsdensityFull ksdensity_full(const Value &x, const Value &pts, keel::f64 bw_user,
                             keel::StringRef kernel_name, keel::StringRef function_mode,
                             keel::usize numpoints, const Value *weights, keel::Allocator *mr,
                             keel::f64 supportLo, keel::f64 supportHi,
                             keel::StringRef boundary_correction)
{
    const keel::usize N = x.numel();
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    if (N == 0) {
        return {Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::matrix(0, 0, ValueType::DOUBLE, mr),
                Value::scalar(nan, mr)};
    }

    const stem::stats::KsKernel kernel = parseKsKernel(kernel_name);
    const stem::stats::KsMode mode = parseKsMode(function_mode);
    const bool hasLo = keel::is_finite(supportLo);
    const bool hasHi = keel::is_finite(supportHi);
    const bool useReflection =
        (hasLo || hasHi) && boundary_correction.equals_ignore_ascii_case("reflection");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xv(N, scratch.allocator());
    for (keel::usize i = 0; i < N; ++i) {
        const keel::f64 v = x.elemAsDouble(i);
        if (hasLo && !(v > supportLo))
            throw Error("ksdensity: data values must be strictly greater than lower Support bound",
                        0, 0, "ksdensity", "", "numkit:ksdensity:support");
        if (hasHi && !(v < supportHi))
            throw Error("ksdensity: data values must be strictly less than upper Support bound",
                        0, 0, "ksdensity", "", "numkit:ksdensity:support");
        xv[i] = v;
    }

    keel::Array<keel::f64> wv(scratch.allocator());
    if (weights && weights->numel() == N) {
        wv.resize(N);
        for (keel::usize i = 0; i < N; ++i) wv[i] = weights->elemAsDouble(i);
    }

    keel::Array<keel::f64> qpts(scratch.allocator());
    if (!pts.isEmpty()) {
        qpts.resize(pts.numel());
        for (keel::usize i = 0; i < pts.numel(); ++i) qpts[i] = pts.elemAsDouble(i);
    }

    const auto res = stem::stats::ksdensity_1d(
        xv.as_ref(), wv.as_ref(), qpts.as_ref(), numpoints, bw_user,
        kernel, mode, supportLo, supportHi, useReflection, scratch.allocator());
    if (res.is_err()) {
        throw Error("ksdensity: invalid density parameters",
                    0, 0, "ksdensity", "", "numkit:ksdensity:invalid");
    }

    const keel::usize M = res->f.size();
    const keel::usize outRows = pts.isEmpty() ? 1 : pts.dims().rows();
    const keel::usize outCols = pts.isEmpty() ? M : pts.dims().cols();
    Value fv = Value::matrix(outRows, outCols, ValueType::DOUBLE, mr);
    Value xiV = Value::matrix(outRows, outCols, ValueType::DOUBLE, mr);
    keel::copy_n(res->f.data(), M, fv.doubleDataMut());
    keel::copy_n(res->xi.data(), M, xiV.doubleDataMut());
    return {keel::move(fv), keel::move(xiV), Value::scalar(res->bandwidth, mr)};
}

keel::Tuple<Value, Value, Value>
ksdensity(const Value &x, const Value &pts, keel::f64 bw_user, keel::Allocator *mr)
{
    auto R = ksdensity_full(x, pts, bw_user, "normal", "pdf", 100, nullptr, mr);
    return keel::make_tuple(keel::move(R.f), keel::move(R.xi), keel::move(R.bw));
}

keel::Tuple<Value, Value>
ecdfhist(const Value &f, const Value &x, keel::i32 m, keel::Allocator *mr)
{
    if (m < 1)
        throw Error("ecdfhist: number of bins must be >= 1",
                    0, 0, "ecdfhist", "", "numkit:ecdfhist:nbins");
    const keel::usize Lf = f.numel();
    const keel::usize Lx = x.numel();
    if (Lf != Lx)
        throw Error("ecdfhist: f and x must have the same length",
                    0, 0, "ecdfhist", "", "numkit:ecdfhist:size");
    const keel::usize nb = keel::as<keel::usize>(m);
    Value n_out = Value::matrix(1, nb, ValueType::DOUBLE, mr);
    Value c_out = Value::matrix(1, nb, ValueType::DOUBLE, mr);
    if (Lf < 2) {
        return {keel::move(n_out), keel::move(c_out)};
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> fv(Lf, scratch.allocator()), xv(Lx, scratch.allocator());
    for (keel::usize k = 0; k < Lf; ++k) {
        fv[k] = f.elemAsDouble(k);
        xv[k] = x.elemAsDouble(k);
    }
    (void)stem::stats::ecdfhist_1d(fv.as_ref(), xv.as_ref(), nb,
                                   keel::MutArrayRef<keel::f64>(n_out.doubleDataMut(), nb),
                                   keel::MutArrayRef<keel::f64>(c_out.doubleDataMut(), nb));
    return {keel::move(n_out), keel::move(c_out)};
}

EcdfFull ecdf_full(const Value &y, const Value *freq, keel::StringRef function_mode,
                   keel::f64 alpha, bool want_bounds, keel::Allocator *mr)
{
    const keel::usize n = y.numel();
    if (freq && freq->numel() != 0 && freq->numel() != n)
        throw Error("ecdf: Frequency length must match data length",
                    0, 0, "ecdf", "", "numkit:ecdf:freqsize");
    const stem::stats::EcdfMode mode = parseEcdfMode(function_mode);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> yv(n, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) yv[i] = y.elemAsDouble(i);

    keel::Array<keel::f64> fv(scratch.allocator());
    if (freq && freq->numel() == n) {
        fv.resize(n);
        for (keel::usize i = 0; i < n; ++i) fv[i] = freq->elemAsDouble(i);
    }

    const auto res = stem::stats::ecdf_1d(yv.as_ref(), fv.as_ref(), mode, alpha,
                                          want_bounds, scratch.allocator());
    EcdfFull R{};
    if (res.is_err() || res->f.empty()) {
        R.f   = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        R.x   = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        R.flo = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        R.fup = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        return R;
    }

    const keel::usize L = res->f.size();
    R.f = Value::matrix(L, 1, ValueType::DOUBLE, mr);
    R.x = Value::matrix(L, 1, ValueType::DOUBLE, mr);
    keel::copy_n(res->f.data(), L, R.f.doubleDataMut());
    keel::copy_n(res->x.data(), L, R.x.doubleDataMut());
    if (!want_bounds) {
        R.flo = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        R.fup = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        return R;
    }
    R.flo = Value::matrix(L, 1, ValueType::DOUBLE, mr);
    R.fup = Value::matrix(L, 1, ValueType::DOUBLE, mr);
    keel::copy_n(res->flo.data(), L, R.flo.doubleDataMut());
    keel::copy_n(res->fup.data(), L, R.fup.doubleDataMut());
    return R;
}

keel::Tuple<Value, Value>
ecdf(const Value &y, keel::Allocator *mr)
{
    auto R = ecdf_full(y, nullptr, "cdf", 0.05, false, mr);
    return {keel::move(R.f), keel::move(R.x)};
}

} // namespace numkit::stats
