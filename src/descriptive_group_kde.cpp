// modules/stats/src/descriptive_group_kde.cpp
//
// Empirical distributions, density estimation, and data preparation:
// ecdf, datastats, ksdensity, kde, prepareCurveData, prepareSurfaceData, ecdfhist.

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

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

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

[[nodiscard]] Value packFiniteFiltered(keel::ArrayRef<keel::f64> src,
                                       keel::ArrayRef<keel::u8> keep,
                                       keel::usize keptCount,
                                       keel::Allocator *mr)
{
    Value out = Value::matrix(keptCount, 1u, ValueType::DOUBLE, mr);
    if (keptCount > 0u) {
        keel::discard(keel::vmath::compact_mask(src, keep,
                                        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), keptCount)));
    }
    return out;
}

[[nodiscard]] Value datastatsMetricValue(keel::f64 val, bool isSingle, keel::Allocator *mr)
{
    if (!isSingle) return Value::scalar(val, mr);
    Value out = Value::matrix(1u, 1u, ValueType::SINGLE, mr);
    out.dataMut<keel::f32>()[0] = keel::as<keel::f32>(val);
    return out;
}

[[nodiscard]] Value buildDatastatsStruct(const Value &v, keel::Allocator *mr)
{
    if (!v.isEmpty() && !v.dims().isVector())
        throw Error("datastats: input must be a vector",
                    0, 0, "datastats", "", "numkit:datastats:notVector");
    const bool isSingle = (v.type() == ValueType::SINGLE || v.type() == ValueType::COMPLEX_SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto st = stem::stats::datastats_1d(coerce::viewDouble(v, scratch), scratch.allocator());
    Value s = structs::create(mr);
    structs::fieldMut(s, "num") = Value::scalar(keel::as<keel::f64>(st.count), mr);
    structs::fieldMut(s, "max") = datastatsMetricValue(st.max_val, isSingle, mr);
    structs::fieldMut(s, "min") = datastatsMetricValue(st.min_val, isSingle, mr);
    structs::fieldMut(s, "mean") = datastatsMetricValue(st.mean_val, isSingle, mr);
    structs::fieldMut(s, "median") = datastatsMetricValue(st.median_val, isSingle, mr);
    structs::fieldMut(s, "range") = datastatsMetricValue(st.range_val, isSingle, mr);
    structs::fieldMut(s, "std") = datastatsMetricValue(st.std_val, isSingle, mr);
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
            } else if (!v.isEmpty()) {
                bwUser = v.toScalar();
                if (!keel::is_finite(bwUser) || !(bwUser > 0.0))
                    throw Error("ksdensity: Bandwidth must be a positive finite scalar",
                                0, 0, "ksdensity", "", "numkit:ksdensity:badBandwidth");
            }
        } else if (name == "kernel") {
            kernelName = v.toString();
        } else if (name == "function" || name == "probabilityfcn") {
            funcMode = v.toString();
        } else if (name == "evaluationpoints") {
            if (!v.isEmpty()) pts = v;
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
                const auto sv = coerce::viewDouble(v, scratch);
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
        const auto xv = coerce::viewDouble(x, scratch);
        keel::for_each(xv, [&](keel::f64 v) {
            if (hasLo && !(v > supportLo))
                throw Error("ksdensity: data values must be strictly greater than lower Support bound",
                            0, 0, "ksdensity", "", "numkit:ksdensity:support");
            if (hasHi && !(v < supportHi))
                throw Error("ksdensity: data values must be strictly less than upper Support bound",
                            0, 0, "ksdensity", "", "numkit:ksdensity:support");
        });
        const auto wv = (weights && weights->numel() == N) ? coerce::viewDouble(*weights, scratch) : keel::ArrayRef<keel::f64>{};
        const auto qpts = !pts.isEmpty() ? coerce::viewDouble(pts, scratch) : keel::ArrayRef<keel::f64>{};
        const auto res = stem::stats::ksdensity_1d(
            xv, wv, qpts, numpoints, bwUser, kernel, mode, supportLo, supportHi, useRefl, scratch.allocator());
        if (res.is_err())
            throw Error("ksdensity: invalid density parameters", 0, 0, "ksdensity", "", "numkit:ksdensity:invalid");
        const keel::usize M = res->f.size();
        const keel::usize outR = pts.isEmpty() ? 1u : pts.dims().rows();
        const keel::usize outC = pts.isEmpty() ? M : pts.dims().cols();
        fv = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
        xiV = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
        keel::copy_n(res->f.data(), M, fv.dataMut<keel::f64>());
        keel::copy_n(res->xi.data(), M, xiV.dataMut<keel::f64>());
        bwOut = res->bandwidth;
    }

    const bool wantSingle = (x.type() == ValueType::SINGLE);
    fv = numkit::coerce::narrowDoubleToSingleIf(keel::move(fv), wantSingle, mr);
    xiV = numkit::coerce::narrowDoubleToSingleIf(keel::move(xiV), wantSingle, mr);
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
    if (outs.size() > 2u) {
        outs[2] = numkit::coerce::narrowDoubleToSingleIf(Value::scalar(bwOut, mr), wantSingle, mr);
    }
}

} // namespace

void ecdf(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!y.dims().isVector() && !y.isScalar() && !y.isEmpty())
        throw Error("ecdf: input y must be a vector", 0, 0, "ecdf", "", "numkit:ecdf:notVector");
    keel::String funcMode = keel::String::from("cdf");
    keel::f64 alpha = 0.05;
    const Value *freq = nullptr;
    const Value *cens = nullptr;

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
        else if (key == "censoring") { if (!v.isEmpty()) cens = &v; }
    });

    const keel::usize n = y.numel();
    if (freq && freq->numel() != 0u && freq->numel() != n)
        throw Error("ecdf: Frequency length must match data length", 0, 0, "ecdf", "", "numkit:ecdf:freqsize");
    if (cens && cens->numel() != 0u && cens->numel() != n)
        throw Error("ecdf: Censoring length must match data length", 0, 0, "ecdf", "", "numkit:ecdf:censsize");
    const stem::stats::EcdfMode mode = parseEcdfMode(funcMode.as_ref());
    const bool wantBounds = outs.size() > 2u;

    const auto yv = coerce::viewDouble(y, scratch);
    const auto fv = (freq && freq->numel() == n) ? coerce::viewDouble(*freq, scratch) : keel::ArrayRef<keel::f64>{};
    const auto cv = (cens && cens->numel() == n) ? coerce::viewDouble(*cens, scratch) : keel::ArrayRef<keel::f64>{};
    const auto res = stem::stats::ecdf_1d(yv, fv, mode, alpha, wantBounds, scratch.allocator(), cv);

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
    keel::copy_n(res->f.data(), L, fOut.dataMut<keel::f64>());
    keel::copy_n(res->x.data(), L, xOut.dataMut<keel::f64>());
    outs[0] = keel::move(fOut);
    if (outs.size() > 1u) outs[1] = keel::move(xOut);
    if (wantBounds) {
        Value flo = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
        Value fup = Value::matrix(L, 1u, ValueType::DOUBLE, mr);
        keel::copy_n(res->flo.data(), L, flo.dataMut<keel::f64>());
        keel::copy_n(res->fup.data(), L, fup.dataMut<keel::f64>());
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
    const auto xv = coerce::viewDouble(x, scratch), yv = coerce::viewDouble(y, scratch);
    const auto wv = hasW ? coerce::viewDouble(w, scratch) : keel::ArrayRef<keel::f64>{};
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
    const keel::usize Nz = z.numel();
    const bool hasW = !w.isUnset() && !w.isEmpty();
    if (hasW && w.numel() != Nz)
        throw Error("prepareSurfaceData: x, y, z size mismatch",
                    0, 0, "prepareSurfaceData", "", "numkit:prepSD:size");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto broadcast = [&](const Value &v) -> keel::Array<keel::f64> {
        const auto vd = coerce::viewDouble(v, scratch);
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
    const auto zv = coerce::viewDouble(z, scratch);
    const auto wv = hasW ? coerce::viewDouble(w, scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::u8> keep(Nz, keel::u8{1u}, scratch.allocator());
    eachIndex(Nz, scratch.allocator(), [&](keel::usize i) {
        if (!keel::is_finite(xv[i]) || !keel::is_finite(yv[i]) || !keel::is_finite(zv[i]) ||
            (hasW && !keel::is_finite(wv[i])))
            keep[i] = 0u;
    });
    const keel::usize kept = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), keel::u8{1u}));
    outs[0] = packFiniteFiltered(xv.as_ref(), keep.as_ref(), kept, mr);
    if (outs.size() > 1u) outs[1] = packFiniteFiltered(yv.as_ref(), keep.as_ref(), kept, mr);
    if (outs.size() > 2u) outs[2] = packFiniteFiltered(zv, keep.as_ref(), kept, mr);
    if (outs.size() > 3u) {
        outs[3] = hasW ? packFiniteFiltered(wv, keep.as_ref(), kept, mr)
                       : Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    }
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
    const keel::usize Lf = f.numel(), Lx = x.numel();
    if (Lf != Lx)
        throw Error("ecdfhist: f and x must have the same length", 0, 0, "ecdfhist", "", "numkit:ecdfhist:size");
    const bool hasCenters = (!opts.empty() && !opts[0].isEmpty() && opts[0].numel() > 1u);
    if (hasCenters) {
        const keel::usize nb = opts[0].numel();
        Value nOut = Value::matrix(1u, nb, ValueType::DOUBLE, mr);
        Value cOut = Value::matrix(1u, nb, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::Error err = stem::stats::ecdfhist_centers_1d(
            coerce::viewDouble(f, scratch), coerce::viewDouble(x, scratch), coerce::viewDouble(opts[0], scratch),
            keel::MutArrayRef<keel::f64>(nOut.dataMut<keel::f64>(), nb),
            keel::MutArrayRef<keel::f64>(cOut.dataMut<keel::f64>(), nb));
        if (!err.is_ok())
            throw Error("ecdfhist: invalid bin centers", 0, 0, "ecdfhist", "", "numkit:ecdfhist:centers");
        outs[0] = keel::move(nOut);
        if (outs.size() > 1u) outs[1] = keel::move(cOut);
        return;
    }

    keel::i32 m = 10;
    if (!opts.empty() && !opts[0].isEmpty())
        m = keel::as<keel::i32>(argcheck::roundLength(opts[0], 3u, "m", "ecdfhist"));
    if (m < 1)
        throw Error("ecdfhist: number of bins must be >= 1", 0, 0, "ecdfhist", "", "numkit:ecdfhist:nbins");
    const keel::usize nb = keel::as<keel::usize>(m);
    Value nOut = Value::matrix(1u, nb, ValueType::DOUBLE, mr);
    Value cOut = Value::matrix(1u, nb, ValueType::DOUBLE, mr);
    if (Lf >= 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::stats::ecdfhist_1d(coerce::viewDouble(f, scratch), coerce::viewDouble(x, scratch), nb,
                                       keel::MutArrayRef<keel::f64>(nOut.dataMut<keel::f64>(), nb),
                                       keel::MutArrayRef<keel::f64>(cOut.dataMut<keel::f64>(), nb)));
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

} // namespace numkit::stats
