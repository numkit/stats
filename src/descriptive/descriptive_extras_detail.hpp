// toolboxes/.../descriptive_extras_detail.hpp — private compute/register substrate (anon-in-
// header, internal linkage per TU) shared by descriptive_extras.cpp + descriptive_extras_reg.cpp.
// Phase 2b compute/register split — see project_layering_refactor memory.
#pragma once

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/function_ref.h>
#include <keel/linalg.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/math.h>
#include <stem/stats.h>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/ops/helpers.hpp>            // createForDims/createMatrix/DimsArg (engine-free)
#include <numkit/ops/reductions.hpp>  // numkit::builtin::detail dim-infra (engine-free, ops re-export)
#include <numkit/ops/quantile_select.hpp>   // ops::sliceQuantile (visible via the using-directive below)
#include <numkit/builtin/polyfun.hpp>       // spline / pchip / makima



namespace numkit::stats {

using namespace ::numkit::ops;

// result structs (Value-based) + file-scope worker forward-decls (defs in
// descriptive_extras.cpp, external) — the reg adapters call these.
struct EcdfFull { Value f, x, flo, fup; };
struct KsdensityFull { Value f, xi, bw; };

// ── correlation family full entries (correlation.cpp + nearcorr.cpp) ─
// corr_full / partialcorr_full / nearcorr_full own the complete
// parse+validate+compute contracts (probed against the reference engine:
// build/probe71.out, build/probe71b.out). The regs marshal only.

struct CorrOut { Value rho, p; };   // p empty unless requested
CorrOut corr_full(const Value &x, const Value *y, keel::ArrayRef<Value> nv,
                  bool wantP, keel::Allocator *mr);
CorrOut partialcorr_full(const Value &x, const Value *y, const Value *z,
                         keel::ArrayRef<Value> nv, bool wantP,
                         keel::Allocator *mr);
Value nearcorr_full(const Value &A, keel::ArrayRef<Value> nv,
                    keel::Allocator *mr);

// ── cleaning family full entries (cleaning.cpp) ─────────────────────
// The *_full functions own the complete parse+validate+compute contract
// (probed against the reference engine; see cleaning.cpp's header
// comment). The regs marshal only: they forward A plus the raw tail.

struct IsOutlierPlan {
    keel::String method = keel::String::from("median");
    bool haveWin = false;
    keel::i64 hb = 0, hf = 0;
    bool winTwoElem = false;
    keel::f64 hbSpan = 0.0, hfSpan = 0.0;
    bool haveTf = false;
    keel::f64 tf = 0.0;
    keel::f64 loP = 0.0, hiP = 100.0;
    keel::i64 maxOut = -1;
    keel::i64 minNum = 1;
    keel::i32 dim = 0;                 // 0 → first non-singleton dim
    const Value *samplePointsRaw = nullptr;
    keel::Array<keel::f64> samplePoints;
    keel::Array<keel::usize> dropIdx;  // rm-only NV positions to strip
};                                      // before detection delegation
struct IsOutlierOut { Value tf, lo, hi, center; };
IsOutlierOut isoutlier_full(const Value &A, keel::ArrayRef<Value> in,
                            bool wantThresholds, keel::Allocator *mr);
struct RmOutliersOut { Value B, ind, tf, lo, hi, center; }; // 3rd..6th outputs = the isoutlier outputs
RmOutliersOut rmoutliers_full(const Value &A, keel::ArrayRef<Value> in,
                              keel::Allocator *mr);
struct RmMissingOut { Value B, ind; };
RmMissingOut rmmissing_full(const Value &A, keel::ArrayRef<Value> in,
                            keel::Allocator *mr);
Value standardizeMissing_full(const Value &A, const Value &indicators,
                              keel::Allocator *mr);
struct FillMissingOut { Value B, filled; };
FillMissingOut fillmissing_full(
    const Value &A, keel::ArrayRef<Value> in, bool wantFilled,
    keel::Allocator *mr,
    keel::FunctionRef<Value(const Value &, keel::ArrayRef<Value>)> callFn = nullptr);
Value detrend_full(const Value &x, keel::ArrayRef<Value> in,
                   keel::Allocator *mr);

// ── error-metrics family (rmse / mape): flags + Weights contract ────
// Probed R2025b (build/probe71.m, parseErrorMetricsInput.m):
//   * F and A must be FLOAT (single/double; complex allowed, real
//     result) — anything else is the InvalidData class;
//   * flags, prefix-matched case-insensitively: rmse takes
//     omitnan/includenan/omitmissing/includemissing (NO ambiguity
//     error: 'omit' just means omitnan); mape adds omitzero/
//     includezero and ERRORS on an ambiguous prefix ('omit' matches
//     three entries) or two flags from the same family;
//   * 'Weights' (prefix) value: real single/double, nonnegative
//     (includenan requires ALL >= 0; omitnan only rejects any < 0, so
//     NaN weights pass), sized as D, as size(D,dim) (vector, applied
//     along the operating dim), or as A / F.
struct ErrorMetricOpts {
    bool omitnan = false;
    bool omitzero = false;          // mape only
    const Value *weights = nullptr; // raw; validated by parseErrorMetricOpts
};

// Parse the flag positions + the Weights NV tail starting at
// tail[start] (after the optional dim). Throws nk-voiced errors with
// the probed classes; returns the filled opts.
ErrorMetricOpts parseErrorMetricOpts(keel::ArrayRef<Value> tail, keel::usize start,
                                     bool forMape, const Value &F,
                                     const Value &A, keel::usize dimLen,
                                     const char *fn);

Value corr_xx(const Value &X, keel::Allocator *mr);
Value partialcorr_xx(const Value &X, keel::Allocator *mr);
Value rmmissing_of(const Value &x, keel::Allocator *mr);
Value detrend_of(const Value &x, keel::i32 order, keel::Allocator *mr);
Value range_of(const Value &x, keel::i32 dim, keel::Allocator *mr);
Value geomean_of(const Value &x, keel::i32 dim, bool omitnan, keel::Allocator *mr);
Value harmmean_of(const Value &x, keel::i32 dim, bool omitnan, keel::Allocator *mr);
Value mad_of(const Value &x, keel::i32 flag, keel::i32 dim, keel::Allocator *mr);
Value moment_of(const Value &x, keel::i32 order, keel::i32 dim, keel::Allocator *mr);
Value standardizeMissing_of(const Value &x, keel::f64 sentinel, keel::Allocator *mr);
Value fillmissing_of(const Value &x, keel::StringRef method, keel::f64 constVal, keel::Allocator *mr);
Value partialcorr_of(const Value &X, const Value &Y, const Value &Z, keel::Allocator *mr);
Value partialcorr_xz(const Value &X, const Value &Z, keel::Allocator *mr);
Value detrendBP_of(const Value &x, keel::ArrayRef<keel::f64> bpUser, keel::Allocator *mr);
Value filloutliers_of(const Value &x, const Value &fillArg, keel::StringRef detect, keel::f64 thresholdFactor, keel::f64 loP, keel::f64 hiP, keel::Allocator *mr);
Value trimmean_of(const Value &x, keel::f64 pct, keel::i32 dim, bool useFloor, keel::Allocator *mr);
EcdfFull ecdf_full(const Value &y, const Value *freq, keel::StringRef function_mode, keel::f64 alpha, bool want_bounds, keel::Allocator *mr);
KsdensityFull ksdensity_full(const Value &x, const Value &pts, keel::f64 bw_user, keel::StringRef kernel_name, keel::StringRef function_mode, keel::usize numpoints, const Value *weights, keel::Allocator *mr, keel::f64 supportLo = -keel::Limits<keel::f64>::infinity(), keel::f64 supportHi = keel::Limits<keel::f64>::infinity(), keel::StringRef boundary_correction = "log");

namespace {

using ::numkit::ops::applyAlongDim;
using ::numkit::ops::firstNonSingletonDim;
using ::numkit::ops::validateDim;
using ::numkit::ops::applyAlongDimWithIndex;
using ::numkit::ops::resolveDim;   // 0 -> first non-singleton, else validate

[[maybe_unused]] keel::f64 sliceMin(const keel::f64 *s, keel::usize n)
{
    if (n == 0) return keel::Limits<keel::f64>::quiet_nan();
    keel::f64 m = s[0];
    for (keel::usize i = 1; i < n; ++i)
        if (s[i] < m || keel::is_nan(m)) m = s[i];
    return m;
}

[[maybe_unused]] keel::f64 sliceMax(const keel::f64 *s, keel::usize n)
{
    if (n == 0) return keel::Limits<keel::f64>::quiet_nan();
    keel::f64 m = s[0];
    for (keel::usize i = 1; i < n; ++i)
        if (s[i] > m || keel::is_nan(m)) m = s[i];
    return m;
}

// sliceQuantile (linear-interpolation quantile of a flat buffer, MATLAB type 5)
// moved to the kernel layer — numkit::ops::sliceQuantile (nk/ops/
// quantile_select.hpp), reached here through the `using namespace ::numkit::ops`
// directive above. iqr / mad / median-of-slice call it unqualified, unchanged.

} // namespace
namespace {

// k-largest along a generic dim. Output keeps the input shape but with
// the chosen dim shrunk to k. We allocate via createMatrix on the
// 2D / 3D fast path, and fall back to matrixND otherwise.
// When `idxOut` is non-null it receives the 1-based indices (along the
// operating dimension) of the returned elements, like MATLAB's
// [M, I] = mink/maxk(...). Ties keep the lower original index (stable sort).
[[maybe_unused]] Value topKAlongDim(const Value &x, keel::i32 dim, keel::i32 kReq, bool ascending, const char *fn, keel::Allocator *mr, Value *idxOut = nullptr, bool byAbs = false)
{
    if (kReq < 0)
        throw Error(keel::format("{}: k must be non-negative", fn),
                     0, 0, fn, "", keel::format("numkit:{}:badK", fn));
    if (x.isEmpty()) {
        if (idxOut) *idxOut = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    }

    // Vector / scalar — single-slice fast path.
    if (x.dims().isVector() || x.isScalar()) {
        const keel::usize n = x.numel();
        const keel::usize k = keel::min<keel::usize>(keel::as<keel::usize>(kReq), n);
        keel::Array<keel::f64> vals(n);
        keel::Array<keel::usize> ord(n);
        for (keel::usize i = 0; i < n; ++i) { vals[i] = x.elemAsDouble(i); ord[i] = i; }
        keel::stable_sort(ord.begin(), ord.end(),
                  [&](keel::usize ia, keel::usize ib) {
                      const keel::f64 a = byAbs ? keel::abs(vals[ia]) : vals[ia];
                      const keel::f64 b = byAbs ? keel::abs(vals[ib]) : vals[ib];
                      if (keel::is_nan(a)) return false;
                      if (keel::is_nan(b)) return true;
                      return ascending ? (a < b) : (a > b);
                  });
        // Output orientation matches input row/col-vector orientation.
        const bool isRow = (x.dims().rows() == 1);
        auto out = isRow
                    ? Value::matrix(1, k, ValueType::DOUBLE, mr)
                    : Value::matrix(k, 1, ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < k; ++i) out.doubleDataMut()[i] = vals[ord[i]];
        if (idxOut) {
            *idxOut = isRow ? Value::matrix(1, k, ValueType::DOUBLE, mr)
                            : Value::matrix(k, 1, ValueType::DOUBLE, mr);
            for (keel::usize i = 0; i < k; ++i)
                idxOut->doubleDataMut()[i] = keel::as<keel::f64>(ord[i] + 1);
        }
        return out;
    }

    const keel::i32 d = resolveDim(x, dim, fn);
    const auto &dd = x.dims();
    if (dd.ndim() >= 4)
        throw Error(keel::format("{}: ND (rank>=4) input not yet supported", fn),
                     0, 0, fn, "", keel::format("numkit:{}:nd", fn));

    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1;
    const keel::usize pageStride = R * C;
    keel::usize Ro = R, Co = C, Po = P;
    keel::usize sliceLen = 0;
    if (d == 1)      { sliceLen = R; Ro = keel::min<keel::usize>(keel::as<keel::usize>(kReq), R); }
    else if (d == 2) { sliceLen = C; Co = keel::min<keel::usize>(keel::as<keel::usize>(kReq), C); }
    else if (d == 3) { sliceLen = P; Po = keel::min<keel::usize>(keel::as<keel::usize>(kReq), P); }
    else {
        // Out-of-rank → identity copy.
        return createLike(x, ValueType::DOUBLE, mr);
    }

    auto out = dd.is3D()
                ? Value::matrix3d(Ro, Co, Po, ValueType::DOUBLE, mr)
                : Value::matrix(Ro, Co, ValueType::DOUBLE, mr);
    if (idxOut)
        *idxOut = dd.is3D()
                    ? Value::matrix3d(Ro, Co, Po, ValueType::DOUBLE, mr)
                    : Value::matrix(Ro, Co, ValueType::DOUBLE, mr);
    const keel::f64 *src = x.doubleData();
    keel::f64 *dst = out.doubleDataMut();
    keel::f64 *idst = idxOut ? idxOut->doubleDataMut() : nullptr;
    keel::Array<keel::f64> buf(sliceLen);
    keel::Array<keel::usize> ord(sliceLen);

    // Sort the index permutation of the current slice (stable → ties keep the
    // lower position), leaving the sorted order in `ord`.
    auto sortSlice = [&]() {
        for (keel::usize i = 0; i < sliceLen; ++i) ord[i] = i;
        keel::stable_sort(ord.begin(), ord.end(),
            [&](keel::usize ia, keel::usize ib) {
                const keel::f64 a = byAbs ? keel::abs(buf[ia]) : buf[ia];
                const keel::f64 b = byAbs ? keel::abs(buf[ib]) : buf[ib];
                if (keel::is_nan(a)) return false;
                if (keel::is_nan(b)) return true;
                return ascending ? (a < b) : (a > b);
            });
    };

    if (d == 1) {
        const keel::usize outPageStride = Ro * Co;
        for (keel::usize p = 0; p < P; ++p)
            for (keel::usize c = 0; c < C; ++c) {
                for (keel::usize r = 0; r < R; ++r)
                    buf[r] = src[p * pageStride + c * R + r];
                sortSlice();
                for (keel::usize i = 0; i < Ro; ++i) {
                    dst[p * outPageStride + c * Ro + i] = buf[ord[i]];
                    if (idst) idst[p * outPageStride + c * Ro + i] =
                                  keel::as<keel::f64>(ord[i] + 1);
                }
            }
    } else if (d == 2) {
        const keel::usize outPageStride = Ro * Co;
        for (keel::usize p = 0; p < P; ++p)
            for (keel::usize r = 0; r < R; ++r) {
                for (keel::usize c = 0; c < C; ++c)
                    buf[c] = src[p * pageStride + c * R + r];
                sortSlice();
                for (keel::usize i = 0; i < Co; ++i) {
                    dst[p * outPageStride + i * Ro + r] = buf[ord[i]];
                    if (idst) idst[p * outPageStride + i * Ro + r] =
                                  keel::as<keel::f64>(ord[i] + 1);
                }
            }
    } else { // d == 3
        const keel::usize outPageStride = Ro * Co;
        for (keel::usize c = 0; c < C; ++c)
            for (keel::usize r = 0; r < R; ++r) {
                for (keel::usize p = 0; p < P; ++p)
                    buf[p] = src[p * pageStride + c * R + r];
                sortSlice();
                for (keel::usize i = 0; i < Po; ++i) {
                    dst[i * outPageStride + c * Ro + r] = buf[ord[i]];
                    if (idst) idst[i * outPageStride + c * Ro + r] =
                                  keel::as<keel::f64>(ord[i] + 1);
                }
            }
    }
    return out;
}

} // namespace
namespace {

// Residualise `wCol` (length m) on a column-major design matrix `C`
// of size m × pC (already includes intercept if needed). Returns the
// residual vector via `out`. Uses (C'C)\C'·w via Gauss elimination.
[[maybe_unused]] void residualiseColumn_local(const keel::f64 *C, keel::usize m,
                              keel::usize pC, const keel::f64 *MM,
                              const keel::f64 *wCol, keel::f64 *out,
                              keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> b(pC, 0.0, scratch.allocator());
    for (keel::usize i = 0; i < pC; ++i)
        for (keel::usize k = 0; k < m; ++k)
            b[i] += C[k + i * m] * wCol[k];
    // Solve MM · coef = b. MM is column-major pC×pC.
    keel::Array<keel::f64> Mc(keel::ArrayRef<keel::f64>(MM, pC * pC), scratch.allocator());
    bool singular = false;
    for (keel::usize kc = 0; kc < pC && !singular; ++kc) {
        keel::usize piv = kc;
        keel::f64 pmax = keel::abs(Mc[kc + kc * pC]);
        for (keel::usize r = kc + 1; r < pC; ++r) {
            const keel::f64 v = keel::abs(Mc[r + kc * pC]);
            if (v > pmax) { pmax = v; piv = r; }
        }
        if (pmax == 0.0) { singular = true; break; }
        if (piv != kc) {
            for (keel::usize j = 0; j < pC; ++j)
                keel::swap(Mc[kc + j * pC], Mc[piv + j * pC]);
            keel::swap(b[kc], b[piv]);
        }
        const keel::f64 pivVal = Mc[kc + kc * pC];
        for (keel::usize r = kc + 1; r < pC; ++r) {
            const keel::f64 f = Mc[r + kc * pC] / pivVal;
            for (keel::usize j = kc; j < pC; ++j)
                Mc[r + j * pC] -= f * Mc[kc + j * pC];
            b[r] -= f * b[kc];
        }
    }
    if (singular) {
        keel::fill(b.begin(), b.end(), 0.0);
    } else {
        for (keel::usize kk = pC; kk-- > 0;) {
            keel::f64 s = b[kk];
            for (keel::usize j = kk + 1; j < pC; ++j)
                s -= Mc[kk + j * pC] * b[j];
            b[kk] = s / Mc[kk + kk * pC];
        }
    }
    for (keel::usize k = 0; k < m; ++k) {
        keel::f64 pred = 0.0;
        for (keel::usize i = 0; i < pC; ++i)
            pred += C[k + i * m] * b[i];
        out[k] = wCol[k] - pred;
    }
}

[[maybe_unused]] keel::f64 pearsonOnResiduals(const keel::f64 *a, const keel::f64 *b, keel::usize m)
{
    // Residuals from a regression with an intercept have mean ≈ 0, but
    // we still subtract the mean defensively for numerical safety.
    keel::f64 ma = 0.0, mb = 0.0;
    for (keel::usize k = 0; k < m; ++k) { ma += a[k]; mb += b[k]; }
    ma /= keel::as<keel::f64>(m);
    mb /= keel::as<keel::f64>(m);
    keel::f64 sab = 0.0, saa = 0.0, sbb = 0.0;
    for (keel::usize k = 0; k < m; ++k) {
        const keel::f64 da = a[k] - ma;
        const keel::f64 db = b[k] - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    if (saa <= 0.0 || sbb <= 0.0) return keel::kNaN;
    return sab / keel::sqrt(saa * sbb);
}

} // namespace
namespace {

// Detrend one length-N column against a prebuilt design matrix `a`
// (column-major, N×k): subtract the least-squares fit a·(a\src).
// Used by the piecewise-linear (breakpoint) detrend path.
[[maybe_unused]] void detrendColumnBP(const keel::f64 *a, keel::usize N, keel::usize k,
                     const keel::f64 *src, keel::f64 *dst,
                     keel::Allocator *mr)
{
    keel::ArenaTemp sc = keel::get_scratch(mr);
    keel::Array<keel::f64> G(k * k, 0.0, sc.allocator()), rhs(k, 0.0, sc.allocator());
    for (keel::usize i = 0; i < k; ++i) {
        for (keel::usize j = 0; j < k; ++j) {
            keel::f64 s = 0.0;
            for (keel::usize r = 0; r < N; ++r) s += a[i * N + r] * a[j * N + r];
            G[i + j * k] = s;
        }
        keel::f64 s = 0.0;
        for (keel::usize r = 0; r < N; ++r) s += a[i * N + r] * src[r];
        rhs[i] = s;
    }
    keel::Array<keel::f64> coef(k, 0.0, sc.allocator());
    if (k == 0 || !keel::linalg::solve(keel::MatRef<keel::f64>(G.as_ref(), k, k),
                                       rhs.as_ref(), coef.as_mut_ref(), sc.allocator()).is_ok()) {
        for (keel::usize r = 0; r < N; ++r) dst[r] = src[r];
        return;
    }
    for (keel::usize r = 0; r < N; ++r) {
        keel::f64 fit = 0.0;
        for (keel::usize i = 0; i < k; ++i) fit += a[i * N + r] * coef[i];
        dst[r] = src[r] - fit;
    }
}

} // anonymous namespace
namespace {

void fill_one_column(keel::f64 *p, keel::usize len, keel::StringRef method,
                     keel::f64 constVal, const keel::f64 *s = nullptr,
                     keel::Allocator *mr = nullptr);

struct FoDetect {
    keel::Array<keel::u8> mask;  // 1 where outlier
    keel::f64 center, lo, hi;    // threshold center, L, U
};

[[maybe_unused]] FoDetect detect_one_column(const keel::f64 *x, keel::usize n,
                           keel::StringRef method, keel::f64 tf)
{
    FoDetect r;
    r.mask.assign(n, 0);
    stem::stats::OutlierMethod om = stem::stats::OutlierMethod::Median;
    keel::f64 factor = tf;
    if (method == "mean") {
        om = stem::stats::OutlierMethod::Mean;
    } else if (method == "quartiles") {
        om = stem::stats::OutlierMethod::Quartiles;
        // Legacy internal convention passed 2*IQR-multiplier for quartiles.
        factor = 0.5 * tf;
    }
    const auto res = stem::stats::detect_outliers_1d(
        keel::ArrayRef<keel::f64>(x, n), om, factor, 0.0, 100.0,
        keel::MutArrayRef<keel::u8>(r.mask.data(), n));
    if (res.is_ok()) {
        r.center = res->center;
        r.lo = res->lo;
        r.hi = res->hi;
    } else {
        r.center = keel::Limits<keel::f64>::quiet_nan();
        r.lo = -keel::Limits<keel::f64>::infinity();
        r.hi = keel::Limits<keel::f64>::infinity();
    }
    return r;
}

[[maybe_unused]] FoDetect detect_percentile_column(const keel::f64 *x, keel::usize n,
                                  keel::f64 loP, keel::f64 hiP)
{
    FoDetect r;
    r.mask.assign(n, 0);
    const auto res = stem::stats::detect_outliers_1d(
        keel::ArrayRef<keel::f64>(x, n), stem::stats::OutlierMethod::Percentiles,
        0.0, loP, hiP, keel::MutArrayRef<keel::u8>(r.mask.data(), n));
    if (res.is_ok()) {
        r.center = res->center;
        r.lo = res->lo;
        r.hi = res->hi;
    } else {
        r.center = keel::Limits<keel::f64>::quiet_nan();
        r.lo = -keel::Limits<keel::f64>::infinity();
        r.hi = keel::Limits<keel::f64>::infinity();
    }
    return r;
}

// Apply a per-column fill given the column data, outlier mask, and
// detection thresholds. p is overwritten in place.
[[maybe_unused]] void apply_fill(keel::f64 *p, keel::usize n,
                keel::ArrayRef<keel::u8> mask, keel::f64 centerVal,
                keel::f64 lo, keel::f64 hi, keel::StringRef fill,
                keel::f64 constVal, bool fill_is_constant)
{
    if (n == 0) return;
    if (fill_is_constant) {
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i]) p[i] = constVal;
        return;
    }
    if (fill == "center") {
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i]) p[i] = centerVal;
        return;
    }
    if (fill == "clip") {
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i]) p[i] = (p[i] > hi ? hi : (p[i] < lo ? lo : p[i]));
        return;
    }
    // For previous/next/nearest/linear, treat outliers as NaN, run
    // the fillmissing per-column path, then restore non-outlier
    // values unchanged.
    keel::Array<keel::f64> work(keel::ArrayRef<keel::f64>(p, n));
    for (keel::usize i = 0; i < n; ++i) if (mask[i]) work[i] = keel::Limits<keel::f64>::quiet_nan();
    fill_one_column(work.data(), n, fill, 0.0);  // constVal unused
    for (keel::usize i = 0; i < n; ++i)
        if (mask[i]) p[i] = work[i];
}

} // anonymous
namespace {

// Fill a single column of length `len` (stride 1 in column-major
// storage) according to the named method.
void fill_one_column(keel::f64 *p, keel::usize len, keel::StringRef method,
                     keel::f64 constVal, const keel::f64 *s,
                     keel::Allocator *mr)
{
    if (len == 0) return;
    auto is_nan = [&](keel::usize i) { return keel::is_nan(p[i]); };
    auto s_at = [&](keel::usize i) {
        return s ? s[i] : keel::as<keel::f64>(i + 1);
    };

    if (method == "constant") {
        for (keel::usize i = 0; i < len; ++i)
            if (is_nan(i)) p[i] = constVal;
        return;
    }
    if (method == "previous") {
        keel::f64 last_good = keel::Limits<keel::f64>::quiet_nan();
        bool have = false;
        for (keel::usize i = 0; i < len; ++i) {
            if (!is_nan(i)) { last_good = p[i]; have = true; }
            else if (have) p[i] = last_good;
        }
        return;
    }
    if (method == "next") {
        keel::f64 next_good = keel::Limits<keel::f64>::quiet_nan();
        bool have = false;
        for (keel::usize ii = len; ii-- > 0;) {
            if (!is_nan(ii)) { next_good = p[ii]; have = true; }
            else if (have) p[ii] = next_good;
        }
        return;
    }
    if (method == "nearest") {
        // For each NaN, fill with whichever of (previous-good,
        // next-good) is closer in SamplePoints. Ties → NEXT wins.
        keel::Array<keel::usize> good_idx;
        good_idx.reserve(len);
        for (keel::usize i = 0; i < len; ++i)
            if (!is_nan(i)) good_idx.push_back(i);
        if (good_idx.empty()) return;
        keel::usize k = 0;
        for (keel::usize i = 0; i < len; ++i) {
            if (!is_nan(i)) continue;
            while (k < good_idx.size() && good_idx[k] <= i) ++k;
            const bool has_next = (k < good_idx.size());
            const bool has_prev = (k > 0);
            if (!has_prev) { p[i] = p[good_idx[k]]; continue; }
            if (!has_next) { p[i] = p[good_idx[k - 1]]; continue; }
            const keel::usize pi = good_idx[k - 1];
            const keel::usize ni = good_idx[k];
            // Tie → next.
            p[i] = ((s_at(i) - s_at(pi)) < (s_at(ni) - s_at(i))) ? p[pi] : p[ni];
        }
        return;
    }
    if (method == "linear") {
        // Internal NaN runs: linearly interpolate between the
        // flanking good values. Leading / trailing NaN runs: linearly
        // extrapolate using the slope of the closest interior good-
        // value pair. With < 2 good values, extrapolation slope is
        // undefined → leave leading/trailing NaNs in place.
        keel::Array<keel::usize> good_idx;
        good_idx.reserve(len);
        for (keel::usize i = 0; i < len; ++i)
            if (!is_nan(i)) good_idx.push_back(i);
        const keel::usize G = good_idx.size();
        if (G == 0) return;
        // Interior linear interp.
        for (keel::usize k = 0; k + 1 < G; ++k) {
            const keel::usize a = good_idx[k];
            const keel::usize b = good_idx[k + 1];
            if (b == a + 1) continue;
            const keel::f64 va = p[a];
            const keel::f64 vb = p[b];
            const keel::f64 slope = (vb - va) / (s_at(b) - s_at(a));
            for (keel::usize j = a + 1; j < b; ++j)
                p[j] = va + slope * (s_at(j) - s_at(a));
        }
        if (G < 2) return;
        // Leading NaNs: extrapolate via slope of first two good values.
        if (good_idx.front() > 0) {
            const keel::usize a = good_idx[0];
            const keel::usize b = good_idx[1];
            const keel::f64 va = p[a];
            const keel::f64 slope = (p[b] - va) / (s_at(b) - s_at(a));
            for (keel::usize i = 0; i < a; ++i)
                p[i] = va - slope * (s_at(a) - s_at(i));
        }
        // Trailing NaNs: slope of last two good values.
        if (good_idx.back() + 1 < len) {
            const keel::usize a = good_idx[G - 2];
            const keel::usize b = good_idx[G - 1];
            const keel::f64 vb = p[b];
            const keel::f64 slope = (vb - p[a]) / (s_at(b) - s_at(a));
            for (keel::usize i = b + 1; i < len; ++i)
                p[i] = vb + slope * (s_at(i) - s_at(b));
        }
        return;
    }
    if (method == "spline" || method == "pchip" || method == "makima") {
        keel::Array<keel::usize> good_idx, miss_idx;
        good_idx.reserve(len);
        miss_idx.reserve(len);
        for (keel::usize i = 0; i < len; ++i) {
            if (is_nan(i)) miss_idx.push_back(i);
            else           good_idx.push_back(i);
        }
        if (good_idx.size() < 2 || miss_idx.empty()) return;
        Value xg = Value::matrix(good_idx.size(), 1, ValueType::DOUBLE, mr);
        Value yg = Value::matrix(good_idx.size(), 1, ValueType::DOUBLE, mr);
        Value xq = Value::matrix(miss_idx.size(), 1, ValueType::DOUBLE, mr);
        keel::f64 *xgd = xg.doubleDataMut();
        keel::f64 *ygd = yg.doubleDataMut();
        keel::f64 *xqd = xq.doubleDataMut();
        for (keel::usize k = 0; k < good_idx.size(); ++k) {
            xgd[k] = s_at(good_idx[k]);
            ygd[k] = p[good_idx[k]];
        }
        for (keel::usize q = 0; q < miss_idx.size(); ++q)
            xqd[q] = s_at(miss_idx[q]);
        Value yq = (method == "spline")
                       ? ::numkit::builtin::spline(xg, yg, xq, mr)
                   : (method == "pchip")
                       ? ::numkit::builtin::pchip(xg, yg, xq, mr)
                       : ::numkit::builtin::makima(xg, yg, xq, mr);
        for (keel::usize q = 0; q < miss_idx.size(); ++q)
            p[miss_idx[q]] = yq.elemAsDouble(q);
        return;
    }
    // Other methods handled by caller (mean/median use whole column).
}

// fillmissing 'EndValues' post-processing. The 'EndValues' option
// governs ONLY the *endpoint* missing entries — those before the first
// original non-missing value and those after the last. Interior missing
// runs are always filled by the method itself. The default 'extrap' is a
// no-op (the method already extrapolates / leaves the endpoints per its
// own nature, which matches MATLAB R2025b).
enum class FmEndMode { Extrap, None, Const, Nearest, PrevEnd, NextEnd };

[[maybe_unused]] void apply_end_values_column(const keel::f64 *orig, keel::f64 *out, keel::usize len,
                             FmEndMode mode, keel::f64 endVal)
{
    if (len == 0 || mode == FmEndMode::Extrap) return;
    keel::usize first = 0, last = 0;
    bool any = false;
    for (keel::usize i = 0; i < len; ++i) {
        if (!keel::is_nan(orig[i])) {
            if (!any) { first = i; any = true; }
            last = i;
        }
    }
    auto set_end = [&](keel::usize i, bool leading) {
        switch (mode) {
        case FmEndMode::None:
            out[i] = keel::Limits<keel::f64>::quiet_nan();
            break;
        case FmEndMode::Const:
            out[i] = endVal;
            break;
        case FmEndMode::Nearest:
            out[i] = any ? ((i < first) ? orig[first] : orig[last])
                         : keel::Limits<keel::f64>::quiet_nan();
            break;
        case FmEndMode::PrevEnd:
            // 'previous' can only supply the trailing edge.
            out[i] = leading ? keel::Limits<keel::f64>::quiet_nan()
                             : (any ? orig[last]
                                    : keel::Limits<keel::f64>::quiet_nan());
            break;
        case FmEndMode::NextEnd:
            // 'next' can only supply the leading edge.
            out[i] = leading ? (any ? orig[first]
                                    : keel::Limits<keel::f64>::quiet_nan())
                             : keel::Limits<keel::f64>::quiet_nan();
            break;
        default:
            break;
        }
    };
    if (!any) {                                   // all-missing column
        for (keel::usize i = 0; i < len; ++i) set_end(i, i < (len + 1) / 2);
        return;
    }
    for (keel::usize i = 0; i < first; ++i) set_end(i, true);   // leading
    for (keel::usize i = last + 1; i < len; ++i) set_end(i, false);   // trailing
}

} // anonymous
namespace {

inline bool finite_double(keel::f64 v) {
    return !keel::is_nan(v) && !keel::is_inf(v);
}

// Flatten + filter helper. `srcs` give pointer/numel pairs (already
// linearised), `keep_mask[i]` indicates whether row i survives.
[[maybe_unused]] Value pack_filtered(keel::ArrayRef<keel::f64> src, keel::ArrayRef<keel::u8> keep, keel::Allocator *mr)
{
    keel::usize kept = 0;
    for (keel::u8 k : keep) if (k) ++kept;
    Value out = Value::matrix(kept, 1, ValueType::DOUBLE, mr);
    if (kept == 0) return out;
    keel::f64 *od = out.doubleDataMut();
    keel::usize j = 0;
    for (keel::usize i = 0; i < src.size(); ++i)
        if (keep[i]) od[j++] = src[i];
    return out;
}

} // anonymous

} // namespace numkit::stats
