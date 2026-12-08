// modules/stats/src/descriptive_group_kde.cpp
//
// Empirical distributions, density estimation, data preparation, and grouped
// tabulation: ecdf, datastats, ksdensity, kde, prepareCurveData,
// prepareSurfaceData, ecdfhist, tabulate, grp2idx, crosstab, grpstats.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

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
#include <keel/vmath.h>

#include <numkit/ops/helpers.hpp>
#include <numkit/ops/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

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

[[nodiscard]] keel::String toLowerAscii(keel::StringRef raw)
{
    keel::String s = keel::String::from(raw);
    s.to_ascii_lower_in_place();
    return s;
}

[[nodiscard]] keel::String formatNumLabel(keel::f64 v)
{
    char buf[64];
    if (keel::is_finite(v) && keel::floor(v) == v && keel::abs(v) < 1e15)
        return keel::String::from(keel::format_i64_to(keel::as<keel::i64>(v), buf));
    return keel::String::from(keel::format_f64_general_to(v, 5, buf));
}

[[nodiscard]] Value packFiniteFiltered(keel::ArrayRef<keel::f64> src,
                                       keel::ArrayRef<keel::u8> keep,
                                       keel::usize keptCount,
                                       keel::Allocator *mr)
{
    Value out = Value::matrix(keptCount, 1u, ValueType::DOUBLE, mr);
    if (keptCount > 0u) {
        (void)keel::vmath::compact_mask(src, keep,
                                        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), keptCount));
    }
    return out;
}

[[nodiscard]] Value buildDatastatsStruct(const Value &v, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto st = stem::stats::datastats_1d(v.viewDouble(scratch), scratch.allocator());
    Value s = Value::structure(mr);
    s.field("num") = Value::scalar(keel::as<keel::f64>(st.count), mr);
    s.field("max") = Value::scalar(st.max_val, mr);
    s.field("min") = Value::scalar(st.min_val, mr);
    s.field("mean") = Value::scalar(st.mean_val, mr);
    s.field("median") = Value::scalar(st.median_val, mr);
    s.field("range") = Value::scalar(st.range_val, mr);
    s.field("std") = Value::scalar(st.std_val, mr);
    return s;
}

[[nodiscard]] stem::stats::KsKernel parseKsKernel(keel::StringRef raw)
{
    const keel::String s = toLowerAscii(raw);
    const keel::StringRef sr = s.as_ref();
    if (sr == "normal" || sr == "gauss" || sr == "gaussian") return stem::stats::KsKernel::Normal;
    if (sr == "box" || sr == "rectangular" || sr == "rect") return stem::stats::KsKernel::Box;
    if (sr == "triangle" || sr == "triangular") return stem::stats::KsKernel::Triangle;
    if (sr == "epanechnikov" || sr == "epan") return stem::stats::KsKernel::Epanechnikov;
    throw Error(keel::format("ksdensity: unknown Kernel '{}'", raw),
                0, 0, "ksdensity", "", "numkit:ksdensity:kernel");
}

[[nodiscard]] stem::stats::KsMode parseKsMode(keel::StringRef raw)
{
    if (raw.empty()) return stem::stats::KsMode::Pdf;
    const keel::String s = toLowerAscii(raw);
    const keel::StringRef sr = s.as_ref();
    if (sr == "pdf") return stem::stats::KsMode::Pdf;
    if (sr == "cdf") return stem::stats::KsMode::Cdf;
    if (sr == "survivor") return stem::stats::KsMode::Survivor;
    if (sr == "cumhazard" || sr == "cumulative hazard") return stem::stats::KsMode::CumHazard;
    if (sr == "icdf") return stem::stats::KsMode::Icdf;
    throw Error(keel::format("ksdensity: unknown Function '{}'", sr),
                0, 0, "ksdensity", "", "numkit:ksdensity:badfn");
}

[[nodiscard]] stem::stats::EcdfMode parseEcdfMode(keel::StringRef raw)
{
    if (raw.empty()) return stem::stats::EcdfMode::Cdf;
    const keel::String s = toLowerAscii(raw);
    const keel::StringRef sr = s.as_ref();
    if (sr == "cdf") return stem::stats::EcdfMode::Cdf;
    if (sr == "survivor") return stem::stats::EcdfMode::Survivor;
    if (sr == "cumulative hazard" || sr == "cumhazard") return stem::stats::EcdfMode::CumHazard;
    throw Error(keel::format("ecdf: unknown Function mode '{}'", sr),
                0, 0, "ecdf", "", "numkit:ecdf:badmode");
}

void ksDensityCore(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value pts = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    keel::f64 bwUser = 0.0;
    keel::String kernelName = keel::String::from("normal");
    keel::String funcMode = keel::String::from("pdf");
    keel::String boundaryCorr = keel::String::from("log");
    keel::f64 supportLo = -keel::Limits<keel::f64>::infinity();
    keel::f64 supportHi = keel::Limits<keel::f64>::infinity();
    keel::usize numpoints = 100u;
    const Value *weights = nullptr;

    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) pts = opts[0];
        nvStart = 1u;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize nPairs = (opts.size() > nvStart) ? ((opts.size() - nvStart) / 2u) : 0u;
    bool stopped = false;
    eachIndex(nPairs, scratch.allocator(), [&](keel::usize pIdx) {
        if (stopped) return;
        const keel::usize idx = nvStart + pIdx * 2u;
        if (!opts[idx].isText()) { stopped = true; return; }
        const keel::String nameStr = toLowerAscii(opts[idx].toString().as_ref());
        const keel::StringRef name = nameStr.as_ref();
        const Value &v = opts[idx + 1u];
        if (name == "bandwidth" || name == "width") {
            if (v.isText()) {
                const keel::String sStr = toLowerAscii(v.toString().as_ref());
                if (sStr.as_ref() != "normal-approx" && sStr.as_ref() != "plug-in")
                    throw Error(keel::format("ksdensity: unknown Bandwidth string '{}'", sStr.as_ref()),
                                0, 0, "ksdensity", "", "numkit:ksdensity:bw");
                bwUser = 0.0;
            } else {
                bwUser = v.toScalar();
            }
        } else if (name == "kernel") {
            kernelName = v.toString();
        } else if (name == "function") {
            funcMode = v.toString();
        } else if (name == "numpoints") {
            numpoints = keel::as<keel::usize>(v.toScalar());
        } else if (name == "weights") {
            if (!v.isEmpty()) weights = &v;
        } else if (name == "support") {
            if (v.isText()) {
                const keel::String sStr = toLowerAscii(v.toString().as_ref());
                if (sStr.as_ref() == "unbounded") {
                    supportLo = -keel::Limits<keel::f64>::infinity();
                    supportHi = keel::Limits<keel::f64>::infinity();
                } else if (sStr.as_ref() == "positive") {
                    supportLo = 0.0;
                    supportHi = keel::Limits<keel::f64>::infinity();
                } else {
                    throw Error(keel::format("ksdensity: unknown Support '{}'", sStr.as_ref()),
                                0, 0, "ksdensity", "", "numkit:ksdensity:support");
                }
            } else if (v.isNumeric() && v.numel() == 2u) {
                const auto sv = v.viewDouble(scratch);
                supportLo = sv[0];
                supportHi = sv[1];
                if (!(supportLo < supportHi))
                    throw Error("ksdensity: Support bounds must satisfy L < U",
                                0, 0, "ksdensity", "", "numkit:ksdensity:support");
            } else {
                throw Error("ksdensity: Support must be 'unbounded', 'positive', or a 2-element [L U] vector",
                            0, 0, "ksdensity", "", "numkit:ksdensity:support");
            }
        } else if (name == "boundarycorrection") {
            const keel::String sStr = toLowerAscii(v.toString().as_ref());
            if (sStr.as_ref() != "log" && sStr.as_ref() != "reflection")
                throw Error(keel::format("ksdensity: unknown BoundaryCorrection '{}'", sStr.as_ref()),
                            0, 0, "ksdensity", "", "numkit:ksdensity:boundaryCorrection");
            boundaryCorr = sStr.clone();
        } else if (name == "censoring") {
            if (!v.isEmpty())
                throw Error("ksdensity: 'censoring' is not yet supported",
                            0, 0, "ksdensity", "", "numkit:ksdensity:nyi");
        }
    });

    const keel::usize N = x.numel();
    Value fv, xiV;
    keel::f64 bwOut = keel::kNaN;
    if (N == 0u) {
        fv = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        xiV = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    } else {
        const stem::stats::KsKernel kernel = parseKsKernel(kernelName.as_ref());
        const stem::stats::KsMode mode = parseKsMode(funcMode.as_ref());
        const bool hasLo = keel::is_finite(supportLo);
        const bool hasHi = keel::is_finite(supportHi);
        const bool useRefl = (hasLo || hasHi) && boundaryCorr.as_ref().equals_ignore_ascii_case("reflection");
        const auto xv = x.viewDouble(scratch);
        keel::for_each(xv, [&](keel::f64 v) {
            if (hasLo && !(v > supportLo))
                throw Error("ksdensity: data values must be strictly greater than lower Support bound",
                            0, 0, "ksdensity", "", "numkit:ksdensity:support");
            if (hasHi && !(v < supportHi))
                throw Error("ksdensity: data values must be strictly less than upper Support bound",
                            0, 0, "ksdensity", "", "numkit:ksdensity:support");
        });
        const auto wv = (weights && weights->numel() == N) ? weights->viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
        const auto qpts = !pts.isEmpty() ? pts.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
        const auto res = stem::stats::ksdensity_1d(
            xv, wv, qpts, numpoints, bwUser, kernel, mode, supportLo, supportHi, useRefl, scratch.allocator());
        if (res.is_err())
            throw Error("ksdensity: invalid density parameters", 0, 0, "ksdensity", "", "numkit:ksdensity:invalid");
        const keel::usize M = res->f.size();
        const keel::usize outR = pts.isEmpty() ? 1u : pts.dims().rows();
        const keel::usize outC = pts.isEmpty() ? M : pts.dims().cols();
        fv = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
        xiV = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
        keel::copy_n(res->f.data(), M, fv.doubleDataMut());
        keel::copy_n(res->xi.data(), M, xiV.doubleDataMut());
        bwOut = res->bandwidth;
    }

    if (outs.empty()) {
        if (ctx) {
            if (const ExternalFunc *plotFn = ctx->findExternal("plot")) {
                Value plotArgs[2] = {keel::move(xiV), keel::move(fv)};
                Value plotOut[1];
                CallContext cctx{};
                cctx.engine = ctx;
                (*plotFn)(keel::ArrayRef<Value>(plotArgs, 2u), 0u, keel::MutArrayRef<Value>(plotOut, 1u), cctx);
            }
        }
        return;
    }
    outs[0] = keel::move(fv);
    if (outs.size() > 1u) outs[1] = keel::move(xiV);
    if (outs.size() > 2u) outs[2] = Value::scalar(bwOut, mr);
}

[[nodiscard]] keel::Array<keel::f64> sortedUniqueNoNaN(const Value &x, keel::Allocator *alloc)
{
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const auto xv = x.viewDouble(scratch);
    keel::Array<keel::f64> uniq(alloc);
    (void)stem::stats::sorted_unique_finite(xv, uniq, alloc);
    return uniq;
}

[[nodiscard]] keel::usize lookupSortedIdx(const keel::Array<keel::f64> &u, keel::f64 val) noexcept
{
    const auto it = keel::lower_bound(u.begin(), u.end(), val);
    return keel::as<keel::usize>(it - u.begin());
}

[[nodiscard]] keel::i32 parseAggCode(keel::StringRef name)
{
    if (name == "mean") return 0;
    if (name == "std") return 1;
    if (name == "sum") return 2;
    if (name == "numel") return 3;
    if (name == "min") return 4;
    if (name == "max") return 5;
    if (name == "var") return 6;
    if (name == "sem") return 7;
    throw Error(keel::format("grpstats: unsupported fn name (got '{}'); expected one of {{mean,std,sum,numel,min,max,var,sem}}", name),
                0, 0, "grpstats", "", "numkit:grpstats:UnsupportedFn");
}

} // namespace

void ecdf(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::String funcMode = keel::String::from("cdf");
    keel::f64 alpha = 0.05;
    const Value *freq = nullptr;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize nPairs = opts.size() / 2u;
    bool stopped = false;
    eachIndex(nPairs, scratch.allocator(), [&](keel::usize pIdx) {
        if (stopped) return;
        const keel::usize idx = pIdx * 2u;
        if (!opts[idx].isText()) { stopped = true; return; }
        const keel::String keyStr = toLowerAscii(opts[idx].toString().as_ref());
        const keel::StringRef key = keyStr.as_ref();
        const Value &v = opts[idx + 1u];
        if (key == "function") funcMode = v.toString();
        else if (key == "frequency") { if (!v.isEmpty()) freq = &v; }
        else if (key == "alpha") alpha = v.toScalar();
        else if (key == "censoring") {
            if (!v.isEmpty())
                throw Error("ecdf: 'Censoring' is not yet supported (Kaplan-Meier estimator). Skip the arg or filter censored observations beforehand.",
                            0, 0, "ecdf", "", "numkit:ecdf:censoring_nyi");
        }
    });

    const keel::usize n = y.numel();
    if (freq && freq->numel() != 0u && freq->numel() != n)
        throw Error("ecdf: Frequency length must match data length", 0, 0, "ecdf", "", "numkit:ecdf:freqsize");
    const stem::stats::EcdfMode mode = parseEcdfMode(funcMode.as_ref());
    const bool wantBounds = outs.size() > 2u;

    const auto yv = y.viewDouble(scratch);
    const auto fv = (freq && freq->numel() == n) ? freq->viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto res = stem::stats::ecdf_1d(yv, fv, mode, alpha, wantBounds, scratch.allocator());

    if (res.is_err() || res->f.empty()) {
        Value emptyCol = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        outs[0] = emptyCol;
        if (outs.size() > 1u) outs[1] = emptyCol;
        if (outs.size() > 2u) outs[2] = emptyCol;
        if (outs.size() > 3u) outs[3] = emptyCol;
        return;
    }
    const keel::usize L = res->f.size();
    Value fOut = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    Value xOut = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
    keel::copy_n(res->f.data(), L, fOut.doubleDataMut());
    keel::copy_n(res->x.data(), L, xOut.doubleDataMut());
    outs[0] = keel::move(fOut);
    if (outs.size() > 1u) outs[1] = keel::move(xOut);
    if (wantBounds) {
        Value flo = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
        Value fup = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
        keel::copy_n(res->flo.data(), L, flo.doubleDataMut());
        keel::copy_n(res->fup.data(), L, fup.doubleDataMut());
        outs[2] = keel::move(flo);
        if (outs.size() > 3u) outs[3] = keel::move(fup);
    }
}

Value ecdf(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    ecdf(y, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void datastats(const Value &x, const Value &y, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    outs[0] = buildDatastatsStruct(x, mr);
    if (!y.isUnset() && outs.size() > 1u) outs[1] = buildDatastatsStruct(y, mr);
}

Value datastats(const Value &x, const Value &y, keel::Allocator *mr)
{
    Value out;
    datastats(x, y, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void ksdensity(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    ksDensityCore(x, opts, ctx, outs, mr);
}

Value ksdensity(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    ksDensityCore(x, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void kde(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    ksDensityCore(x, opts, ctx, outs, mr);
}

Value kde(const Value &x, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    ksDensityCore(x, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void prepareCurveData(const Value &x, const Value &y, const Value &w,
                      keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize Nx = x.numel(), Ny = y.numel();
    const bool hasW = !w.isUnset() && !w.isEmpty();
    const keel::usize Nw = hasW ? w.numel() : Nx;
    if (Nx != Ny || (hasW && Nw != Nx))
        throw Error(keel::format("prepareCurveData: x, y{} must be same length", hasW ? ", w" : ""),
                    0, 0, "prepareCurveData", "", "numkit:prepCD:size");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch), yv = y.viewDouble(scratch);
    const auto wv = hasW ? w.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::u8> keep(Nx, keel::u8{1u}, scratch.allocator());
    eachIndex(Nx, scratch.allocator(), [&](keel::usize i) {
        if (!keel::is_finite(xv[i]) || !keel::is_finite(yv[i]) || (hasW && !keel::is_finite(wv[i])))
            keep[i] = 0u;
    });
    const keel::usize kept = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), keel::u8{1u}));
    outs[0] = packFiniteFiltered(xv, keep.as_ref(), kept, mr);
    if (outs.size() > 1u) outs[1] = packFiniteFiltered(yv, keep.as_ref(), kept, mr);
    if (outs.size() > 2u) {
        outs[2] = hasW ? packFiniteFiltered(wv, keep.as_ref(), kept, mr)
                       : Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    }
}

Value prepareCurveData(const Value &x, const Value &y, const Value &w, keel::Allocator *mr)
{
    Value out;
    prepareCurveData(x, y, w, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void prepareSurfaceData(const Value &x, const Value &y, const Value &z, const Value &w,
                        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    (void)w;
    const keel::usize Nz = z.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto broadcast = [&](const Value &v) -> keel::Array<keel::f64> {
        const auto vd = v.viewDouble(scratch);
        keel::Array<keel::f64> out(Nz, 0.0, scratch.allocator());
        if (vd.size() == Nz) {
            keel::copy_n(vd.data(), Nz, out.data());
            return out;
        }
        const keel::usize rows = z.dims().rows(), cols = z.dims().cols();
        if (vd.size() == cols) {
            eachIndex(cols, scratch.allocator(), [&](keel::usize c) {
                keel::fill_n(out.data() + c * rows, rows, vd[c]);
            });
        } else if (vd.size() == rows) {
            eachIndex(cols, scratch.allocator(), [&](keel::usize c) {
                keel::copy_n(vd.data(), rows, out.data() + c * rows);
            });
        } else {
            throw Error("prepareSurfaceData: x, y, z size mismatch",
                        0, 0, "prepareSurfaceData", "", "numkit:prepSD:size");
        }
        return out;
    };

    const keel::Array<keel::f64> xv = broadcast(x);
    const keel::Array<keel::f64> yv = broadcast(y);
    const auto zv = z.viewDouble(scratch);
    keel::Array<keel::u8> keep(Nz, keel::u8{1u}, scratch.allocator());
    eachIndex(Nz, scratch.allocator(), [&](keel::usize i) {
        if (!keel::is_finite(xv[i]) || !keel::is_finite(yv[i]) || !keel::is_finite(zv[i]))
            keep[i] = 0u;
    });
    const keel::usize kept = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), keel::u8{1u}));
    outs[0] = packFiniteFiltered(xv.as_ref(), keep.as_ref(), kept, mr);
    if (outs.size() > 1u) outs[1] = packFiniteFiltered(yv.as_ref(), keep.as_ref(), kept, mr);
    if (outs.size() > 2u) outs[2] = packFiniteFiltered(zv, keep.as_ref(), kept, mr);
}

Value prepareSurfaceData(const Value &x, const Value &y, const Value &z, const Value &w, keel::Allocator *mr)
{
    Value out;
    prepareSurfaceData(x, y, z, w, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void ecdfhist(const Value &f, const Value &x, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 m = 10;
    if (!opts.empty() && !opts[0].isEmpty())
        m = keel::as<keel::i32>(argcheck::roundLength(opts[0], 3u, "m", "ecdfhist"));
    if (m < 1)
        throw Error("ecdfhist: number of bins must be >= 1", 0, 0, "ecdfhist", "", "numkit:ecdfhist:nbins");
    const keel::usize Lf = f.numel(), Lx = x.numel();
    if (Lf != Lx)
        throw Error("ecdfhist: f and x must have the same length", 0, 0, "ecdfhist", "", "numkit:ecdfhist:size");
    const keel::usize nb = keel::as<keel::usize>(m);
    Value nOut = Value::matrix(1u, nb, ValueType::DOUBLE, mr);
    Value cOut = Value::matrix(1u, nb, ValueType::DOUBLE, mr);
    if (Lf >= 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)stem::stats::ecdfhist_1d(f.viewDouble(scratch), x.viewDouble(scratch), nb,
                                       keel::MutArrayRef<keel::f64>(nOut.doubleDataMut(), nb),
                                       keel::MutArrayRef<keel::f64>(cOut.doubleDataMut(), nb));
    }
    outs[0] = keel::move(nOut);
    if (outs.size() > 1u) outs[1] = keel::move(cOut);
}

Value ecdfhist(const Value &f, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    ecdfhist(f, x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value tabulate(const Value &x, keel::Allocator *mr)
{
    if (x.isStruct() || x.isFuncHandle() || x.isObject() || x.isComplex())
        throw Error("tabulate: unsupported input type", 0, 0, "tabulate", "", "numkit:tabulate:InvalidInput");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isCell()) {
        x.forEachCell([](keel::usize, const Value &el) {
            if (!el.isText())
                throw Error("tabulate: cell input must be a cell array of character vectors",
                            0, 0, "tabulate", "", "numkit:tabulate:InvalidInput");
        });
    }

    if (x.isCell() || x.isText()) {
        keel::Array<keel::String> items(scratch.allocator());
        if (x.isCell()) {
            items.reserve(x.numel());
            x.forEachCell([&](keel::usize, const Value &el) { items.push_back(el.toString()); });
        } else if (x.isString()) {
            items.reserve(x.numel());
            eachIndex(x.numel(), scratch.allocator(), [&](keel::usize i) {
                items.push_back(x.stringElem(i).clone());
            });
        } else if (x.numel() > 0u) {
            const keel::usize R = x.dims().rows();
            items.reserve(R);
            eachIndex(R, scratch.allocator(), [&](keel::usize r) {
                keel::String s = x.charRow(r);
                keel::usize trimmed = 0u;
                eachIndex(s.size(), scratch.allocator(), [&](keel::usize idx) {
                    if (s[idx] != ' ') trimmed = idx + 1u;
                });
                s.resize(trimmed);
                items.push_back(keel::move(s));
            });
        }
        if (items.empty()) return Value::cell(0u, 3u, mr);
        keel::Array<keel::String> uniq(scratch.allocator());
        keel::Array<keel::usize> cnt(scratch.allocator());
        keel::for_each(items, [&](const keel::String &s) {
            const auto it = keel::find(uniq.begin(), uniq.end(), s);
            if (it == uniq.end()) { uniq.push_back(s.clone()); cnt.push_back(1u); }
            else { ++cnt[keel::as<keel::usize>(it - uniq.begin())]; }
        });
        const keel::usize N = items.size();
        return Value::cellFromGrid(uniq.size(), 3u, mr, [&](keel::usize r, keel::usize c) {
            if (c == 0u) return Value::fromString(uniq[r], mr);
            if (c == 1u) return Value::scalar(keel::as<keel::f64>(cnt[r]), mr);
            return Value::scalar(keel::as<keel::f64>(cnt[r]) * 100.0 / keel::as<keel::f64>(N), mr);
        });
    }

    if (x.numel() == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    const auto xv = x.viewDouble(scratch);
    keel::Array<keel::f64> v(scratch.allocator());
    v.reserve(xv.size());
    bool allPosInt = true;
    keel::f64 maxVal = 0.0;
    keel::for_each(xv, [&](keel::f64 xi) {
        if (keel::is_nan(xi)) return;
        if (xi <= 0.0 || keel::floor(xi) != xi) allPosInt = false;
        else if (xi > maxVal) maxVal = xi;
        v.push_back(xi);
    });
    const keel::usize N = v.size();
    if (N == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);

    if (allPosInt) {
        const keel::usize K = keel::as<keel::usize>(maxVal);
        keel::Array<keel::usize> count(K, keel::usize{0u}, scratch.allocator());
        keel::for_each(v, [&](keel::f64 xi) { ++count[keel::as<keel::usize>(xi) - 1u]; });
        Value T = Value::matrix(K, 3u, ValueType::DOUBLE, mr);
        keel::f64 *o = T.doubleDataMut();
        eachIndex(K, scratch.allocator(), [&](keel::usize k) {
            o[k] = keel::as<keel::f64>(k + 1u);
            o[k + K] = keel::as<keel::f64>(count[k]);
            o[k + 2u * K] = keel::as<keel::f64>(count[k]) * 100.0 / keel::as<keel::f64>(N);
        });
        return T;
    }

    keel::sort(v.begin(), v.end());
    keel::Array<keel::f64> uniq(scratch.allocator());
    keel::Array<keel::usize> cnt(scratch.allocator());
    eachIndex(N, scratch.allocator(), [&](keel::usize i) {
        if (i == 0u || v[i] != v[i - 1u]) { uniq.push_back(v[i]); cnt.push_back(1u); }
        else { ++cnt.back(); }
    });
    const keel::usize K = uniq.size();
    Value T = Value::matrix(K, 3u, ValueType::DOUBLE, mr);
    keel::f64 *o = T.doubleDataMut();
    eachIndex(K, scratch.allocator(), [&](keel::usize k) {
        o[k] = uniq[k];
        o[k + K] = keel::as<keel::f64>(cnt[k]);
        o[k + 2u * K] = keel::as<keel::f64>(cnt[k]) * 100.0 / keel::as<keel::f64>(N);
    });
    return T;
}

void grp2idx(const Value &s, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (s.isStruct() || s.isComplex())
        throw Error("grp2idx: grouping variable must be real numeric, logical, char, string, or cellstr",
                    0, 0, "grp2idx", "", "numkit:grp2idx:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> g(scratch.allocator());
    keel::Array<keel::String> names(scratch.allocator());

    if (s.isCell() || (s.isString() && s.numel() != 1u)) {
        const auto &vec = s.cellDataVec();
        g.reserve(vec.size());
        keel::for_each(vec, [&](const Value &e) {
            keel::String str = e.toString();
            const auto it = keel::find(names.begin(), names.end(), str);
            keel::usize idx = 0u;
            if (it == names.end()) { idx = names.size(); names.push_back(keel::move(str)); }
            else { idx = keel::as<keel::usize>(it - names.begin()); }
            g.push_back(keel::as<keel::f64>(idx + 1u));
        });
    } else if (s.isText()) {
        names.push_back(s.toString());
        g.push_back(1.0);
    } else {
        const auto sv = s.viewDouble(scratch);
        keel::Array<keel::f64> uniq(scratch.allocator());
        (void)stem::stats::sorted_unique_finite(sv, uniq, scratch.allocator());
        names.reserve(uniq.size());
        keel::for_each(uniq, [&](keel::f64 u) { names.push_back(formatNumLabel(u)); });
        g.resize(sv.size());
        keel::transform(sv,
                        [&](keel::f64 xi) {
                            if (keel::is_nan(xi)) return keel::kNaN;
                            return keel::as<keel::f64>(lookupSortedIdx(uniq, xi) + 1u);
                        },
                        g.as_mut_ref());
    }

    Value G = Value::matrix(g.size(), 1u, ValueType::DOUBLE, mr);
    if (!g.empty()) keel::copy_n(g.data(), g.size(), G.doubleDataMut());
    outs[0] = keel::move(G);
    if (outs.size() > 1u) {
        auto makeCell = [&]() {
            if (names.empty()) return Value::cell(0u, 1u, mr);
            return Value::cellFromGrid(names.size(), 1u, mr, [&](keel::usize r, keel::usize) {
                return Value::fromString(names[r], mr);
            });
        };
        outs[1] = makeCell();
        if (outs.size() > 2u) outs[2] = makeCell();
    }
}

Value grp2idx(const Value &s, keel::Allocator *mr)
{
    Value out;
    grp2idx(s, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void crosstab(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value yOpt = (!opts.empty() && !opts[0].isEmpty()) ? opts[0] : Value();
    const bool haveY = !yOpt.isUnset() && !yOpt.isEmpty();
    if (haveY && yOpt.numel() != x.numel())
        throw Error("crosstab: x and y must have the same length", 0, 0, "crosstab", "", "numkit:crosstab:LenMismatch");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const keel::Array<keel::f64> ux = sortedUniqueNoNaN(x, scratch.allocator());
    const keel::usize R = ux.size();

    if (!haveY) {
        keel::Array<keel::usize> cnt(R, keel::usize{0u}, scratch.allocator());
        keel::for_each(xv, [&](keel::f64 xk) {
            if (!keel::is_nan(xk)) ++cnt[lookupSortedIdx(ux, xk)];
        });
        outs[0] = ops::fromVectorDouble(cnt.as_ref(), false, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr);
        if (outs.size() > 2u) outs[2] = Value::scalar(1.0, mr);
        if (outs.size() > 3u) {
            outs[3] = (R == 0u) ? Value::cell(0u, 1u, mr)
                : Value::cellFromGrid(R, 1u, mr, [&](keel::usize r, keel::usize) {
                    return Value::fromString(formatNumLabel(ux[r]), mr);
                });
        }
        return;
    }

    const auto yv = yOpt.viewDouble(scratch);
    const keel::Array<keel::f64> uy = sortedUniqueNoNaN(yOpt, scratch.allocator());
    const keel::usize C = uy.size();
    Value T = Value::matrix(R, C, ValueType::DOUBLE, mr);
    keel::f64 *o = T.doubleDataMut();
    keel::usize nTot = 0u;
    eachIndex(x.numel(), scratch.allocator(), [&](keel::usize k) {
        const keel::f64 xk = xv[k], yk = yv[k];
        if (keel::is_nan(xk) || keel::is_nan(yk)) return;
        o[lookupSortedIdx(ux, xk) + lookupSortedIdx(uy, yk) * R] += 1.0;
        ++nTot;
    });

    keel::f64 chi2 = 0.0;
    if (nTot > 0u) {
        keel::Array<keel::f64> rowTot(R, 0.0, scratch.allocator());
        keel::Array<keel::f64> colTot(C, 0.0, scratch.allocator());
        eachIndex(R * C, scratch.allocator(), [&](keel::usize idx) {
            const keel::usize i = idx % R, j = idx / R;
            rowTot[i] += o[idx];
            colTot[j] += o[idx];
        });
        eachIndex(R * C, scratch.allocator(), [&](keel::usize idx) {
            const keel::usize i = idx % R, j = idx / R;
            const keel::f64 e = rowTot[i] * colTot[j] / keel::as<keel::f64>(nTot);
            if (e > 0.0) {
                const keel::f64 diff = o[idx] - e;
                chi2 += (diff * diff) / e;
            }
        });
    }
    const keel::f64 p = (R > 1u && C > 1u)
        ? (1.0 - stem::stats::chi2_cdf(chi2, keel::as<keel::f64>((R - 1u) * (C - 1u))))
        : 1.0;

    outs[0] = keel::move(T);
    if (outs.size() > 1u) outs[1] = Value::scalar(chi2, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(p, mr);
    if (outs.size() > 3u) {
        const keel::usize maxR = keel::max(R, C);
        outs[3] = (maxR == 0u) ? Value::cell(0u, 2u, mr)
            : Value::cellFromGrid(maxR, 2u, mr, [&](keel::usize i, keel::usize j) {
                const auto &u = (j == 0u) ? ux : uy;
                return (i < u.size()) ? Value::fromString(formatNumLabel(u[i]), mr) : Value();
            });
    }
}

Value crosstab(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    crosstab(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 8, "grpstats");
    const keel::usize Nrows = x.dims().rows(), Ncols = x.dims().cols();
    if (group.numel() != Nrows && !(Nrows == 1u && group.numel() == Ncols))
        throw Error("grpstats: group length must match number of rows of X",
                    0, 0, "grpstats", "", "numkit:grpstats:LenMismatch");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> aggCodes(scratch.allocator());
    if (!opts.empty()) {
        const Value &fnArg = opts[0];
        if (fnArg.isText()) {
            aggCodes.push_back(parseAggCode(fnArg.toString().as_ref()));
        } else if (fnArg.isCell()) {
            fnArg.forEachCell([&](keel::usize, const Value &el) {
                if (!el.isText())
                    throw Error("grpstats: cell fn names must be strings", 0, 0, "grpstats", "", "numkit:grpstats:BadCell");
                aggCodes.push_back(parseAggCode(el.toString().as_ref()));
            });
        } else {
            throw Error("grpstats: fn arg must be a string or cell of strings",
                        0, 0, "grpstats", "", "numkit:grpstats:BadFnArg");
        }
    }
    if (aggCodes.empty()) {
        static constexpr keel::i32 kDefaultCodes[] = {0, 7, 3}; // mean, sem, numel
        const keel::usize k = keel::min<keel::usize>(keel::max<keel::usize>(outs.size(), 1u), 3u);
        eachIndex(k, scratch.allocator(), [&](keel::usize i) { aggCodes.push_back(kDefaultCodes[i]); });
    }

    const bool rowVec = (Nrows == 1u && Ncols >= 1u);
    const keel::usize N = rowVec ? Ncols : Nrows;
    const keel::usize C = rowVec ? 1u : Ncols;
    if (outs.empty()) return;
    if (N == 0u) {
        eachIndex(outs.size(), scratch.allocator(), [&](keel::usize i) {
            outs[i] = Value::matrix(0u, C, ValueType::DOUBLE, mr);
        });
        return;
    }

    const auto xv = x.viewDouble(scratch), gv = group.viewDouble(scratch);
    keel::Array<keel::Array<keel::f64>> mats(scratch.allocator());
    (void)stem::stats::grpstats_matrix(keel::MatRef<keel::f64>(xv, N, C), gv, aggCodes.as_ref(),
                                        mats, scratch.allocator());
    const keel::usize emit = keel::min(mats.size(), outs.size());
    eachIndex(emit, scratch.allocator(), [&](keel::usize f) {
        const keel::usize Ng = mats[f].size() / keel::max<keel::usize>(C, 1u);
        Value m = Value::matrix(Ng, C, ValueType::DOUBLE, mr);
        if (!mats[f].empty()) keel::copy_n(mats[f].data(), mats[f].size(), m.doubleDataMut());
        outs[f] = keel::move(m);
    });
}

Value grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    grpstats(x, group, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
