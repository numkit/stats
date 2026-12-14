// modules/stats/src/descriptive_corr_norm.cpp
//
// Correlation, normalization, ranking, and covariance-matrix utilities:
// corr, partialcorr, partialcorri, canoncorr, normalize, rescale, zscore,
// tiedrank, autocorr, crosscorr, parcorr, corrcov, cholcov, nearcorr.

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

#include <numkit/value/coercions.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/vecdim.hpp>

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

[[nodiscard]] Value nanMat(keel::usize r, keel::usize c, bool wantSingle, keel::Allocator *mr)
{
    Value m = Value::matrix(r, c, ValueType::DOUBLE, mr);
    keel::fill_n(m.doubleDataMut(), r * c, keel::kNaN);
    return numkit::narrowDoubleToSingleIf(keel::move(m), wantSingle, mr);
}

[[nodiscard]] keel::i32 parseChoice(const Value &v, keel::ArrayRef<keel::StringRef> list,
                                    const char *fn, const char *tag, const char *errFmt)
{
    const keel::i32 m = argcheck::matchStringChoice(v, list);
    if (m < 0) {
        keel::String s = v.toString();
        throw Error(keel::format(errFmt, fn, s.as_ref()), 0, 0, fn, "", tag);
    }
    return m;
}

[[nodiscard]] keel::i32 parseCorrTail(const Value &v)
{
    static constexpr keel::StringRef kTails[] = {"both", "right", "left"};
    if (v.isEmpty()) return 0;
    if (v.isText()) {
        keel::String s = v.toString();
        s.to_ascii_lower_in_place();
        if (s.as_ref() == "ne") return 0;
    }
    return parseChoice(v, kTails, "corr", "numkit:corr:unknownTail", "{}: Tail must be 'both', 'right', or 'left', got '{}'.");
}

[[nodiscard]] Value complexPearsonCorr(const Value &x, const Value *yPtr, bool sameXY,
                                       keel::ArrayRef<keel::f64> wts, keel::i32 rowsMode, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(0)), p1 = keel::as<keel::usize>(x.dims().dim(1));
    const keel::usize p2 = sameXY ? p1 : keel::as<keel::usize>(yPtr->dims().dim(1));
    const auto xv = x.viewComplex(scratch), yv = sameXY ? xv : yPtr->viewComplex(scratch);
    const bool weighted = !wts.empty();
    Value out = Value::complexMatrix(p1, p2, mr);
    keel::c64 *cd = out.complexDataMut();
    auto isCpxNaN = [](keel::c64 c) noexcept { return keel::is_nan(c.real()) || keel::is_nan(c.imag()); };

    keel::Array<keel::u8> keep(n, keel::u8{1u}, scratch.allocator());
    if (rowsMode == 1 || weighted) {
        eachIndex(n, scratch.allocator(), [&](keel::usize r) {
            if (rowsMode == 1) {
                eachIndex(p1, scratch.allocator(), [&](keel::usize c) { if (isCpxNaN(xv[r + c * n])) keep[r] = 0u; });
                if (!sameXY) eachIndex(p2, scratch.allocator(), [&](keel::usize c) { if (isCpxNaN(yv[r + c * n])) keep[r] = 0u; });
                if (weighted && !(wts[r] > 0.0)) keep[r] = 0u;
            } else if (rowsMode == 0 ? (wts[r] == 0.0) : !(wts[r] > 0.0)) {
                keep[r] = 0u;
            }
        });
    }
    eachIndex(p1 * p2, scratch.allocator(), [&](keel::usize idx) {
        const keel::usize i = idx % p1, j = idx / p1;
        keel::f64 sw = 0.0; keel::c64 sa(0.0, 0.0), sb(0.0, 0.0); keel::usize cnt = 0u;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) {
            if (!keep[r]) return;
            const keel::c64 a = xv[r + i * n], b = yv[r + j * n];
            if (rowsMode == 2 && (isCpxNaN(a) || isCpxNaN(b))) return;
            const keel::f64 w = weighted ? wts[r] : 1.0;
            sw += w; sa += w * a; sb += w * b; ++cnt;
        });
        if (cnt < 2u || sw <= 0.0) { cd[idx] = keel::c64(keel::kNaN, keel::kNaN); return; }
        const keel::c64 ma = sa / sw, mb = sb / sw;
        keel::c64 sab(0.0, 0.0); keel::f64 saa = 0.0, sbb = 0.0;
        eachIndex(n, scratch.allocator(), [&](keel::usize r) {
            if (!keep[r]) return;
            const keel::c64 a = xv[r + i * n], b = yv[r + j * n];
            if (rowsMode == 2 && (isCpxNaN(a) || isCpxNaN(b))) return;
            const keel::f64 w = weighted ? wts[r] : 1.0;
            const keel::c64 da = a - ma, db = b - mb;
            sab += w * keel::conj(da) * db; saa += w * keel::norm(da); sbb += w * keel::norm(db);
        });
        const keel::f64 den = keel::sqrt(saa * sbb);
        cd[idx] = (den > 0.0) ? (sab / den) : keel::c64(keel::kNaN, keel::kNaN);
    });
    return out;
}

[[nodiscard]] Value compactMatrixByMask(const Value &M, keel::ArrayRef<keel::u8> mask, keel::usize keptCount, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(M.dims().dim(0)), p = keel::as<keel::usize>(M.dims().dim(1));
    Value out = Value::matrix(keptCount, p, ValueType::DOUBLE, mr);
    if (keptCount == 0u || p == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto mv = M.viewDouble(scratch);
    keel::f64 *od = out.doubleDataMut();
    eachIndex(p, scratch.allocator(), [&](keel::usize c) {
        keel::discard(keel::vmath::compact_mask(mv.slice(c * n, n), mask, {od + c * keptCount, keptCount}));
    });
    return out;
}

[[nodiscard]] Value rankColumnsMat(const Value &M, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(M.dims().dim(0)), p = keel::as<keel::usize>(M.dims().dim(1));
    Value out = Value::matrix(n, p, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto mv = M.viewDouble(scratch);
    keel::f64 *od = out.doubleDataMut();
    eachIndex(p, scratch.allocator(), [&](keel::usize c) {
        keel::discard(stem::stats::tiedrank(mv.slice(c * n, n), {od + c * n, n}, scratch.allocator()));
    });
    return out;
}

[[nodiscard]] constexpr stem::stats::CorrTail toCorrTail(keel::i32 tail) noexcept
{
    if (tail == 1) return stem::stats::CorrTail::Right;
    if (tail == 2) return stem::stats::CorrTail::Left;
    return stem::stats::CorrTail::Both;
}

void emitPartialResult(Value R, bool crossCorr, keel::i32 tail, keel::usize dfObs, bool wantSingle,
                       keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.size() >= 2u) {
        const keel::usize dx = R.dims().rows(), dy = R.dims().cols();
        Value P = Value::matrix(dx, dy, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::corr_pearson_stats_matrix(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(R.doubleData(), dx * dy), dx, dy),
            {}, dfObs, 0.05, toCorrTail(tail), !crossCorr,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(P.doubleDataMut(), dx * dy), dx, dy)));
        outs[1] = numkit::narrowDoubleToSingleIf(keel::move(P), wantSingle, mr);
    }
    outs[0] = numkit::narrowDoubleToSingleIf(keel::move(R), wantSingle, mr);
}

[[nodiscard]] Value zscoreCore(const Value &A, keel::i32 flag, keel::i32 dim,
                               Value *muOut, Value *sigmaOut, keel::Allocator *mr)
{
    if (A.isEmpty()) {
        if (muOut) *muOut = numkit::createLike(A, ValueType::DOUBLE, mr);
        if (sigmaOut) *sigmaOut = numkit::createLike(A, ValueType::DOUBLE, mr);
        return numkit::createLike(A, ValueType::DOUBLE, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::i32 d = numkit::resolveDim(A, dim, "zscore");
    const auto outShape = numkit::outShapeForDimND(A, d, scratch.allocator());
    const Dims outD(outShape.data(), keel::as<keel::i32>(outShape.size()));
    Value out = numkit::createForDims(A.dims(), ValueType::DOUBLE, mr);
    Value mu = numkit::createForDims(outD, ValueType::DOUBLE, mr), sg = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *mud = mu.doubleDataMut(), *sgd = sg.doubleDataMut();
    numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
        A.dims(), d, A.dims().dim(d - 1), A.viewDouble(scratch), {out.doubleDataMut(), out.numel()},
        [&](keel::usize idx, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
            const keel::usize n = inS.size();
            const keel::f64 m = (n > 0u) ? (keel::vmath::sum(inS.data(), n) / keel::as<keel::f64>(n)) : 0.0;
            const keel::f64 sd = ((flag == 1 && n > 0u) || (flag == 0 && n >= 2u))
                ? stem::stats::stddev(inS, flag == 1)
                : 0.0;
            const keel::f64 inv = (sd != 0.0) ? (1.0 / sd) : 0.0;
            keel::transform(inS, [m, inv](keel::f64 v) noexcept { return (v - m) * inv; }, outS);
            mud[idx] = m; sgd[idx] = sd;
        });
    if (muOut) *muOut = keel::move(mu);
    if (sigmaOut) *sigmaOut = keel::move(sg);
    return out;
}

template <typename KernelFn>
void runSampleCorr(const Value &y, keel::ArrayRef<Value> opts, keel::usize baseArgIdx, const char *fn,
                   bool twoSided, KernelFn &&kernel, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 numLags = -1; keel::f64 numSTD = 2.0;
    keel::usize start = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            const keel::i32 argNum = keel::as<keel::i32>(baseArgIdx + 1u);
            numLags = argcheck::expectedInteger(argcheck::expectedReal(opts[0], argNum, "NumLags", fn), argNum, "NumLags", fn);
            argcheck::expectedPositive(keel::as<keel::f64>(numLags), argNum, "NumLags", fn);
        }
        start = 1u;
    }
    static constexpr keel::StringRef kNames[] = {"numlags", "numstd"};
    argcheck::forEachNvPair(opts, start, keel::ArrayRef<const keel::StringRef>(kNames),
                            fn, keel::format_small<64>("numkit:{}:nv", fn).as_ref(),
                            [&](keel::usize hit, const Value &val) {
        if (hit == 0u) {
            const keel::i32 argNum = keel::as<keel::i32>(baseArgIdx + 2u);
            numLags = argcheck::expectedInteger(argcheck::expectedReal(val, argNum, "NumLags", fn), argNum, "NumLags", fn);
            argcheck::expectedPositive(keel::as<keel::f64>(numLags), argNum, "NumLags", fn);
        } else { numSTD = val.toScalar(); }
    });
    const keel::usize N = y.numel();
    const keel::usize K = (numLags >= 0) ? keel::as<keel::usize>(numLags) : keel::min<keel::usize>(20u, N >= 1u ? N - 1u : 0u);
    const keel::usize len = twoSided ? (2u * K + 1u) : (K + 1u);
    Value coef = Value::matrix(len, 1u, ValueType::DOUBLE, mr);
    Value lags = Value::matrix(len, 1u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    kernel(y.viewDouble(scratch), K, keel::MutArrayRef<keel::f64>(coef.doubleDataMut(), len), scratch.allocator());
    keel::iota(lags.doubleDataMut(), lags.doubleDataMut() + len, twoSided ? -keel::as<keel::f64>(K) : 0.0);
    outs[0] = keel::move(coef);
    if (outs.size() > 1u) outs[1] = keel::move(lags);
    if (outs.size() > 2u) {
        const keel::f64 b = (N > 0u) ? (numSTD / keel::sqrt(keel::as<keel::f64>(N))) : 0.0;
        Value bnd = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
        bnd.doubleDataMut()[0] = b; bnd.doubleDataMut()[1] = -b;
        outs[2] = keel::move(bnd);
    }
}

} // namespace

void corr(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool twoArg = (!opts.empty() && !opts[0].isText());
    const Value *yPtr = twoArg ? &opts[0] : nullptr;
    const keel::ArrayRef<Value> nv = twoArg ? opts.slice(1u) : opts;
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(0)), p1 = keel::as<keel::usize>(x.dims().dim(1));
    if (yPtr && keel::as<keel::usize>(yPtr->dims().dim(0)) != n)
        throw Error(keel::format("corr: X and Y must have the same number of rows (X has {}, Y has {}).", n, yPtr->dims().dim(0)),
                    0, 0, "corr", "", "numkit:corr:inputSizeMismatch");
    const keel::usize p2 = yPtr ? keel::as<keel::usize>(yPtr->dims().dim(1)) : p1;
    const bool anySingle = (x.type() == ValueType::SINGLE) || (yPtr && yPtr->type() == ValueType::SINGLE);

    Value typeRaw, rowsRaw, tailRaw, wtsRaw;
    static constexpr keel::StringRef kNv[] = {"type", "rows", "tail", "weights"};
    argcheck::forEachNvPair(nv, 0u, keel::ArrayRef<const keel::StringRef>(kNv),
                            "corr", "numkit:corr:badParamName", [&](keel::usize hit, const Value &v) {
        if (hit == 0u) typeRaw = v; else if (hit == 1u) rowsRaw = v; else if (hit == 2u) tailRaw = v; else wtsRaw = v;
    });

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> wtsRef;
    if (!wtsRaw.isEmpty()) {
        argcheck::ArgVoice wVoice;
        wVoice.badClass = "invalidWeight";
        wVoice.notReal = "invalidWeight";
        argcheck::requireRealFloat(wtsRaw, "corr", "Weights", 0, argcheck::Attr::Nonnegative, wVoice);
        if (wtsRaw.dims().rows() != n || wtsRaw.dims().cols() != 1u)
            throw Error(keel::format("corr: Weights must have size {}x1, but the received array is {}x{}.", n, wtsRaw.dims().rows(), wtsRaw.dims().cols()),
                        0, 0, "corr", "", "numkit:corr:incorrectSize");
        wtsRef = wtsRaw.viewDouble(scratch);
    }

    static constexpr keel::StringRef kRows[] = {"all", "complete", "pairwise"};
    static constexpr keel::StringRef kTypes[] = {"pearson", "kendall", "spearman"};
    const keel::i32 rowsMode = !rowsRaw.isEmpty() ? parseChoice(rowsRaw, kRows, "corr", "numkit:corr:unknownRows", "{}: the Rows parameter value must be 'all', 'complete', or 'pairwise', got '{}'.") : 0;
    const keel::i32 kind = !typeRaw.isEmpty() ? parseChoice(typeRaw, kTypes, "corr", "numkit:corr:unknownType", "{}: the Type parameter value must be 'Pearson', 'Kendall', or 'Spearman', got '{}'.") : 0;
    const keel::i32 tail = parseCorrTail(tailRaw);
    const bool wantP = outs.size() >= 2u;

    if (x.isComplex() || (yPtr && yPtr->isComplex())) {
        if (wantP) throw Error("corr: p-values cannot be computed for complex inputs.", 0, 0, "corr", "", "numkit:corr:pValComplexData");
        if (kind != 0) throw Error("corr: rank correlation types cannot be computed for complex inputs.", 0, 0, "corr", "", "numkit:corr:rankCorComplexData");
        outs[0] = complexPearsonCorr(x, yPtr, !twoArg, wtsRef, rowsMode, mr);
        return;
    }
    if (n < 2u) { outs[0] = nanMat(p1, p2, anySingle, mr); if (wantP) outs[1] = nanMat(p1, p2, anySingle, mr); return; }

    Value R = Value::matrix(p1, p2, ValueType::DOUBLE, mr);
    Value P = wantP ? Value::matrix(p1, p2, ValueType::DOUBLE, mr) : Value();
    const auto xv = x.viewDouble(scratch), yv = twoArg ? yPtr->viewDouble(scratch) : xv;
    keel::MutMatRef<keel::f64> pm = wantP ? keel::MutMatRef<keel::f64>({P.doubleDataMut(), p1 * p2}, p1, p2) : keel::MutMatRef<keel::f64>{};
    keel::discard(stem::stats::corr_weighted_matrix({xv, n, p1}, {yv, n, p2}, !twoArg, wtsRef, kind, rowsMode,
                                            {{R.doubleDataMut(), p1 * p2}, p1, p2}, pm, tail, scratch.allocator()));
    if (wantP && !wtsRef.empty()) P = nanMat(p1, p2, false, mr);
    outs[0] = numkit::narrowDoubleToSingleIf(keel::move(R), anySingle, mr);
    if (wantP) outs[1] = numkit::narrowDoubleToSingleIf(keel::move(P), anySingle, mr);
}
Value corr(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; corr(x, opts, {&o, 1u}, mr); return o; }

void partialcorr(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value *y = nullptr, *z = nullptr;
    keel::usize nvStart = 0u;
    if (!opts.empty() && opts[0].isNumeric()) {
        z = &opts[0]; nvStart = 1u;
        if (opts.size() > 1u && opts[1].isNumeric()) { y = &opts[0]; z = &opts[1]; nvStart = 2u; }
    }
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(0)), dx = keel::as<keel::usize>(x.dims().dim(1));
    auto checkM = [&](const Value &M, keel::StringRef lbl, bool checkRows) {
        if (!M.isNumeric() || M.dims().ndim() > 2 || M.numel() == 0u)
            throw Error(keel::format("partialcorr: all input arrays must be numeric matrices ({} is {} {}x{}).",
                                     lbl, keel::StringRef(mtypeName(M.type())), M.dims().dim(0), M.dims().dim(1)),
                        0, 0, "partialcorr", "", "numkit:partialcorr:inputsMustBeMatrices");
        if (checkRows && keel::as<keel::usize>(M.dims().dim(0)) != n)
            throw Error(keel::format("partialcorr: all input arrays must have the same number of rows ({} has {}, expected {}).",
                                     lbl, M.dims().dim(0), n),
                        0, 0, "partialcorr", "", "numkit:partialcorr:inputSizeMismatch");
    };
    checkM(x, "X", false);
    if (y) { checkM(*y, "Y", true); checkM(*z, "Z", true); } else if (z) checkM(*z, "Z", true);

    auto isFl = [](ValueType t) noexcept { return isFloatType(t); };
    if (!isFl(x.type()) && !(y && isFl(y->type())) && !(z && isFl(z->type())))
        throw Error("partialcorr: inputs must be floats, namely single or double.", 0, 0, "partialcorr", "", "numkit:partialcorr:inputsMustBeFloats");
    const bool wantSingle = (x.type() == ValueType::SINGLE) || (y && y->type() == ValueType::SINGLE) || (z && z->type() == ValueType::SINGLE);

    static constexpr keel::StringRef kRows[] = {"all", "complete", "pairwise"};
    static constexpr keel::StringRef kTypes[] = {"pearson", "kendall", "spearman"};
    static constexpr keel::StringRef kTails[] = {"both", "right", "left"};
    keel::i32 rows = 0, ct = 0, tail = 0;
    static constexpr keel::StringRef kNv[] = {"rows", "type", "tail"};
    argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNv),
                            "partialcorr", "numkit:partialcorr:badParamName", [&](keel::usize hit, const Value &v) {
        if (hit == 0u) rows = parseChoice(v, kRows, "partialcorr", "numkit:partialcorr:unknownRows", "{}: the Rows parameter value must be 'all', 'complete', or 'pairwise', got '{}'.");
        else if (hit == 1u) {
            ct = parseChoice(v, kTypes, "partialcorr", "numkit:partialcorr:unknownType", "{}: the Type parameter value must be 'Pearson', 'Kendall', or 'Spearman', got '{}'.");
            if (ct == 1) throw Error("partialcorr: Kendall's partial rank correlation cannot be computed.", 0, 0, "partialcorr", "", "numkit:partialcorr:kendall");
        } else tail = parseChoice(v, kTails, "partialcorr", "numkit:partialcorr:unknownTail", "{}: Tail must be 'both', 'right', or 'left', got '{}'.");
    });

    const bool wantP = outs.size() >= 2u;
    const keel::usize dy = y ? keel::as<keel::usize>(y->dims().dim(1)) : dx;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!z) {
        Value Xw = x;
        if (rows >= 1) {
            const auto xv = Xw.viewDouble(scratch);
            keel::Array<keel::u8> keep(n, keel::u8{1u}, scratch.allocator());
            eachIndex(n, scratch.allocator(), [&](keel::usize r) {
                eachIndex(dx, scratch.allocator(), [&](keel::usize c) { if (keel::is_nan(xv[r + c * n])) keep[r] = 0u; });
            });
            Xw = compactMatrixByMask(Xw, keep.as_ref(), keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), keel::u8{1u})), mr);
        }
        const keel::usize m = keel::as<keel::usize>(Xw.dims().dim(0));
        if (m < 2u) { outs[0] = nanMat(dx, dx, wantSingle, mr); if (wantP) outs[1] = nanMat(dx, dx, wantSingle, mr); return; }
        if (ct == 2) Xw = rankColumnsMat(Xw, mr);
        Value R = Value::matrix(dx, dx, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::partialcorr_xx({Xw.viewDouble(scratch), m, dx}, {{R.doubleDataMut(), dx * dx}, dx, dx}, scratch.allocator()));
        emitPartialResult(keel::move(R), false, tail, (dx >= 2u && m >= dx) ? (m - (dx - 2u)) : 0u, wantSingle, outs, mr);
        return;
    }

    if (rows == 2) {
        const Value &yRef = y ? *y : x;
        const keel::usize dz = keel::as<keel::usize>(z->dims().dim(1));
        const auto xv = x.viewDouble(scratch), yv = yRef.viewDouble(scratch), zv = z->viewDouble(scratch);
        Value R = Value::matrix(dx, dy, ValueType::DOUBLE, mr), P = wantP ? Value::matrix(dx, dy, ValueType::DOUBLE, mr) : Value();
        keel::f64 *rd = R.doubleDataMut(), *pd = wantP ? P.doubleDataMut() : nullptr;
        eachIndex(dx * dy, scratch.allocator(), [&](keel::usize idx) {
            const keel::usize i = idx % dx, j = idx / dx;
            if (!y && j < i) return;
            keel::Array<keel::u8> keep(n, keel::u8{1u}, scratch.allocator());
            eachIndex(n, scratch.allocator(), [&](keel::usize r) {
                if (!keel::is_finite(xv[r + i * n]) || !keel::is_finite(yv[r + j * n])) { keep[r] = 0u; return; }
                eachIndex(dz, scratch.allocator(), [&](keel::usize c) { if (!keel::is_finite(zv[r + c * n])) keep[r] = 0u; });
            });
            const keel::usize m = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), keel::u8{1u}));
            if (m < 2u) { rd[idx] = keel::kNaN; if (pd) pd[idx] = keel::kNaN; return; }
            Value xS = Value::matrix(m, 1u, ValueType::DOUBLE, mr), yS = Value::matrix(m, 1u, ValueType::DOUBLE, mr), zS = compactMatrixByMask(*z, keep.as_ref(), m, mr);
            keel::discard(keel::vmath::compact_mask(xv.slice(i * n, n), keep.as_ref(), {xS.doubleDataMut(), m}));
            keel::discard(keel::vmath::compact_mask(yv.slice(j * n, n), keep.as_ref(), {yS.doubleDataMut(), m}));
            if (ct == 2) { xS = rankColumnsMat(xS, mr); yS = rankColumnsMat(yS, mr); zS = rankColumnsMat(zS, mr); }
            const auto zSV = zS.viewDouble(scratch);
            const keel::i64 df = keel::as<keel::i64>(m) - keel::as<keel::i64>(stem::stats::centered_rank({zSV, m, dz}, scratch.allocator())) - 2;
            if (df < 0) { rd[idx] = keel::kNaN; if (pd) pd[idx] = keel::kNaN; return; }
            if (!y && i == j) { rd[idx] = 1.0; if (pd) pd[idx] = 1.0; return; }
            keel::f64 rij = 0.0;
            keel::discard(stem::stats::partialcorr_xyz(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(xS.doubleData(), m), m, 1u),
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(yS.doubleData(), m), m, 1u),
                keel::MatRef<keel::f64>(zSV, m, dz),
                keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(&rij, 1u), 1u, 1u),
                scratch.allocator()));
            if (keel::abs(rij) > 1.0) rij = (rij > 0.0) ? 1.0 : -1.0;
            rd[idx] = rij;
            if (pd) pd[idx] = (df >= 1 && !keel::is_nan(rij))
                ? stem::stats::corr_pearson_pval(toCorrTail(tail), rij, keel::as<keel::usize>(df) + 2u)
                : keel::kNaN;
        });
        if (!y) eachIndex(dx * dx, scratch.allocator(), [&](keel::usize idx) {
            const keel::usize i = idx % dx, j = idx / dx;
            if (j < i) { rd[idx] = rd[j + i * dx]; if (pd) pd[idx] = pd[j + i * dx]; }
        });
        outs[0] = numkit::narrowDoubleToSingleIf(keel::move(R), wantSingle, mr);
        if (wantP) outs[1] = numkit::narrowDoubleToSingleIf(keel::move(P), wantSingle, mr);
        return;
    }

    Value Xv = x, Yv = y ? *y : Value(), Zv = *z;
    if (rows == 1) {
        keel::Array<keel::u8> keep(n, keel::u8{1u}, scratch.allocator());
        auto mark = [&](const Value &M) {
            const keel::usize p = keel::as<keel::usize>(M.dims().dim(1));
            const auto mv = M.viewDouble(scratch);
            eachIndex(n, scratch.allocator(), [&](keel::usize r) {
                eachIndex(p, scratch.allocator(), [&](keel::usize c) { if (keel::is_nan(mv[r + c * n])) keep[r] = 0u; });
            });
        };
        mark(Xv); if (y) mark(Yv); mark(Zv);
        const keel::usize m = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), keel::u8{1u}));
        Xv = compactMatrixByMask(Xv, keep.as_ref(), m, mr);
        if (y) Yv = compactMatrixByMask(Yv, keep.as_ref(), m, mr);
        Zv = compactMatrixByMask(Zv, keep.as_ref(), m, mr);
    }
    const keel::usize m = keel::as<keel::usize>(Zv.dims().dim(0)), dz = keel::as<keel::usize>(Zv.dims().dim(1));
    const auto zv0 = Zv.viewDouble(scratch);
    if (m < 2u || !keel::all_of(zv0, [](keel::f64 v) noexcept { return keel::is_finite(v); })) {
        outs[0] = nanMat(dx, dy, wantSingle, mr); if (wantP) outs[1] = nanMat(dx, dy, wantSingle, mr); return;
    }
    if (ct == 2) { Xv = rankColumnsMat(Xv, mr); Zv = rankColumnsMat(Zv, mr); if (y) Yv = rankColumnsMat(Yv, mr); }
    const auto xView = Xv.viewDouble(scratch), zView = Zv.viewDouble(scratch);
    const keel::i64 df = keel::as<keel::i64>(m) - keel::as<keel::i64>(stem::stats::centered_rank({zView, m, dz}, scratch.allocator())) - 2;
    if (df < 0) { outs[0] = nanMat(dx, dy, wantSingle, mr); if (wantP) outs[1] = nanMat(dx, dy, wantSingle, mr); return; }
    Value R = Value::matrix(dx, dy, ValueType::DOUBLE, mr);
    const auto yView = y ? Yv.viewDouble(scratch) : xView;
    keel::discard(stem::stats::partialcorr_xyz({xView, m, dx}, {yView, m, dy}, {zView, m, dz}, {{R.doubleDataMut(), dx * dy}, dx, dy}, scratch.allocator()));
    emitPartialResult(keel::move(R), y != nullptr, tail, keel::as<keel::usize>(df) + 2u, wantSingle, outs, mr);
}
Value partialcorr(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; partialcorr(x, opts, {&o, 1u}, mr); return o; }

Value partialcorri(const Value &Y, const Value &X, const Value &Z, keel::ArrayRef<Value>, keel::Allocator *mr)
{
    if (X.dims().ndim() > 2 || Y.dims().ndim() > 2)
        throw Error("partialcorri: X, Y must be 2D matrices", 0, 0, "partialcorri", "", "numkit:partialcorri:notMatrix");
    const keel::usize n = keel::as<keel::usize>(Y.dims().dim(0)), pY = keel::as<keel::usize>(Y.dims().dim(1)), pX = keel::as<keel::usize>(X.dims().dim(1));
    if (keel::as<keel::usize>(X.dims().dim(0)) != n)
        throw Error("partialcorri: rows(X) must equal rows(Y)", 0, 0, "partialcorri", "", "numkit:partialcorri:dimMismatch");
    const bool hasZ = !Z.isUnset() && !Z.isEmpty();
    const keel::usize pZ = hasZ ? keel::as<keel::usize>(Z.dims().dim(1)) : 0u;
    if (hasZ && (Z.dims().ndim() > 2 || keel::as<keel::usize>(Z.dims().dim(0)) != n))
        throw Error("partialcorri: invalid Z dimensions", 0, 0, "partialcorri", "", Z.dims().ndim() > 2 ? "numkit:partialcorri:notMatrix" : "numkit:partialcorri:dimMismatch");
    Value Rout = Value::matrix(pY, pX, ValueType::DOUBLE, mr);
    if (n == 0u || pY == 0u || pX == 0u) return Rout;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto zv = (hasZ && pZ > 0u) ? Z.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    keel::discard(stem::stats::partialcorri({Y.viewDouble(scratch), n, pY}, {X.viewDouble(scratch), n, pX},
                                    (hasZ && pZ > 0u) ? keel::MatRef<keel::f64>(zv, n, pZ) : keel::MatRef<keel::f64>{},
                                    {{Rout.doubleDataMut(), pY * pX}, pY, pX}, mr));
    return Rout;
}

void canoncorr(const Value &X, const Value &Y, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (X.dims().ndim() > 2 || Y.dims().ndim() > 2)
        throw Error("canoncorr: X, Y must be 2D matrices", 0, 0, "canoncorr", "", "numkit:canoncorr:notMatrix");
    const keel::usize n = keel::as<keel::usize>(X.dims().dim(0)), p = keel::as<keel::usize>(X.dims().dim(1)), q = keel::as<keel::usize>(Y.dims().dim(1));
    if (keel::as<keel::usize>(Y.dims().dim(0)) != n)
        throw Error("canoncorr: rows(Y) must equal rows(X)", 0, 0, "canoncorr", "", "numkit:canoncorr:dimMismatch");
    if (n < p + q) throw Error("canoncorr: insufficient observations (need n >= p + q)", 0, 0, "canoncorr", "", "numkit:canoncorr:tooFewRows");
    const keel::usize k = keel::min(p, q);
    Value A = Value::matrix(p, k, ValueType::DOUBLE, mr), B = Value::matrix(q, k, ValueType::DOUBLE, mr), r = Value::matrix(k, 1u, ValueType::DOUBLE, mr);
    if (n > 0u && k > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::stats::canoncorr({X.viewDouble(scratch), n, p}, {Y.viewDouble(scratch), n, q},
                                     {{A.doubleDataMut(), p * k}, p, k}, {{B.doubleDataMut(), q * k}, q, k}, {r.doubleDataMut(), k}, mr));
    }
    outs[0] = keel::move(A);
    if (outs.size() > 1u) outs[1] = keel::move(B);
    if (outs.size() > 2u) outs[2] = keel::move(r);
}
Value canoncorr(const Value &X, const Value &Y, keel::Allocator *mr) { Value o; canoncorr(X, Y, {&o, 1u}, mr); return o; }

void normalize(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 methodId = 0;
    const Value *param = nullptr;
    keel::i32 explicitDim = 0;
    keel::usize optIdx = 0u;
    if (optIdx < opts.size() && !opts[optIdx].isText()) {
        if (!opts[optIdx].isEmpty()) explicitDim = argcheck::dimArg(opts[optIdx], "normalize");
        ++optIdx;
    }
    if (optIdx < opts.size() && !opts[optIdx].isEmpty()) {
        if (!opts[optIdx].isText()) throw Error("normalize: method must be a string", 0, 0, "normalize", "", "numkit:normalize:type");
        static constexpr keel::StringRef kMethods[] = {"zscore", "norm", "center", "scale", "range", "medianiqr"};
        methodId = parseChoice(opts[optIdx], kMethods, "normalize", "numkit:normalize:method", "{}: unknown method '{}'");
        if (optIdx + 1u < opts.size() && !opts[optIdx + 1u].isEmpty()) param = &opts[optIdx + 1u];
    }
    const keel::usize H = a.dims().rows(), W = a.dims().cols();
    if (a.numel() != H * W) throw Error("normalize/rescale/zscore: only 1-D or 2-D inputs supported", 0, 0, "normalize", "", "numkit:normalize:nd");
    const bool wantSingle = (a.type() == ValueType::SINGLE);
    const ValueType outVt = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (H == 0u || W == 0u) {
        outs[0] = Value::matrix(H, W, outVt, mr);
        if (outs.size() > 1u) outs[1] = Value::matrix(0u, 0u, outVt, mr);
        if (outs.size() > 2u) outs[2] = Value::matrix(0u, 0u, outVt, mr);
        return;
    }

    keel::f64 param1 = keel::kNaN, param2 = 0.0;
    auto paramLower = [&]() { keel::String s = param->toString(); s.to_ascii_lower_in_place(); return s; };
    if (methodId == 0 && param && param->isText() && paramLower().as_ref() == "robust") param1 = 1.0;
    else if (methodId == 1) param1 = (param && !param->isText()) ? param->toScalar() : 2.0;
    else if (methodId == 2 && param) { if (!param->isText()) param1 = param->toScalar(); else if (paramLower().as_ref() == "median") param2 = 1.0; }
    else if (methodId == 3 && param) {
        if (!param->isText()) param1 = param->toScalar();
        else { const keel::String s = paramLower(); param2 = (s.as_ref() == "first") ? 1.0 : (s.as_ref() == "iqr" ? 2.0 : (s.as_ref() == "mad" ? 3.0 : 0.0)); }
    } else if (methodId == 4) {
        param2 = keel::kNaN;
        if (param && !param->isText() && param->numel() >= 2u) {
            keel::ArenaTemp psc = keel::get_scratch(mr);
            const auto pv = param->viewDouble(psc);
            param1 = pv[0]; param2 = pv[1];
        }
    }

    const keel::i32 opDim = (explicitDim > 0) ? explicitDim : ((H == 1u && W > 1u) ? 2 : 1);
    const keel::usize csH = (opDim == 1) ? 1u : H;
    const keel::usize csW = (opDim == 2) ? 1u : W;
    Value N = Value::matrix(H, W, outVt, mr), C = Value::matrix(csH, csW, outVt, mr), S = Value::matrix(csH, csW, outVt, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize sliceLen = (opDim == 1) ? H : ((opDim == 2) ? W : 1u);
    if (wantSingle) {
        keel::f32 *cd = C.singleDataMut(), *sd = S.singleDataMut();
        numkit::transformSlicesAlongDim<keel::f32, keel::f32>(
            a.dims(), opDim, sliceLen, a.viewSingle(scratch), {N.singleDataMut(), N.numel()},
            [&](keel::usize idx, keel::ArrayRef<keel::f32> inS, keel::MutArrayRef<keel::f32> outS) {
                keel::discard(stem::stats::normalize_1d_f32(inS, methodId, param1, param2, outS, cd[idx], sd[idx], scratch.allocator()));
            });
    } else {
        keel::f64 *cd = C.doubleDataMut(), *sd = S.doubleDataMut();
        numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
            a.dims(), opDim, sliceLen, a.viewDouble(scratch), {N.doubleDataMut(), N.numel()},
            [&](keel::usize idx, keel::ArrayRef<keel::f64> inS, keel::MutArrayRef<keel::f64> outS) {
                keel::discard(stem::stats::normalize_1d(inS, methodId, param1, param2, outS, cd[idx], sd[idx], scratch.allocator()));
            });
    }
    outs[0] = keel::move(N);
    if (outs.size() > 1u) outs[1] = keel::move(C);
    if (outs.size() > 2u) outs[2] = keel::move(S);
}
Value normalize(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; normalize(a, opts, {&o, 1u}, mr); return o; }

Value rescale(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!(a.isNumeric() || a.isLogical()) || a.isComplex())
        throw Error("rescale: first argument must be a real numeric or logical array.", 0, 0, "rescale", "", "numkit:rescale:InvalidA");
    keel::f64 lo = 0.0, hi = 1.0;
    Value inMinVal, inMaxVal;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) lo = opts[0].toScalar();
        nvStart = 1u;
        if (opts.size() >= 2u && !opts[1].isText()) { if (!opts[1].isEmpty()) hi = opts[1].toScalar(); nvStart = 2u; }
    }
    if (lo > hi)
        throw Error("rescale: lower bound must not exceed upper bound.", 0, 0, "rescale", "", "numkit:rescale:badBounds");
    static constexpr keel::StringRef kNames[] = {"inputmin", "inputmax"};
    argcheck::forEachNvPair(opts, nvStart, keel::ArrayRef<const keel::StringRef>(kNames),
                            "rescale", "numkit:rescale:badOpt", [&](keel::usize hit, const Value &v) {
        if (hit == 0u) inMinVal = v; else inMaxVal = v;
    });
    const bool haveMn = !inMinVal.isUnset() && !inMinVal.isEmpty();
    const bool haveMx = !inMaxVal.isUnset() && !inMaxVal.isEmpty();
    Dims outD = a.dims();
    if (haveMn && !numkit::broadcastDimsND(outD, inMinVal.dims(), outD))
        throw Error("rescale: InputMin dimensions are incompatible with A.", 0, 0, "rescale", "", "numkit:rescale:size");
    if (haveMx && !numkit::broadcastDimsND(outD, inMaxVal.dims(), outD))
        throw Error("rescale: InputMax dimensions are incompatible with A.", 0, 0, "rescale", "", "numkit:rescale:size");
    if (outD.numel() == 0u)
        return numkit::createForDims(outD, (a.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = a.viewDouble(scratch);
    const auto mnV = haveMn ? inMinVal.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    const auto mxV = haveMx ? inMaxVal.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    keel::f64 globalMn = keel::kInf, globalMx = -keel::kInf;
    if (!haveMn || !haveMx) {
        keel::for_each(av, [&](keel::f64 v) noexcept {
            if (!keel::is_nan(v)) {
                if (v < globalMn) globalMn = v;
                if (v > globalMx) globalMx = v;
            }
        });
    }

    Value out = numkit::createForDims(outD, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    const keel::i32 ndim = outD.ndim();
    keel::Array<keel::usize> coords(keel::as<keel::usize>(ndim), 0u, scratch.allocator());
    detail::eachIndex(out.numel(), scratch.allocator(), [&](keel::usize idx) {
        keel::usize rem = idx;
        detail::eachIndex(keel::as<keel::usize>(ndim), scratch.allocator(), [&](keel::usize d) noexcept {
            const keel::usize dimSz = outD.dim(keel::as<keel::i32>(d));
            coords[d] = (dimSz > 0u) ? (rem % dimSz) : 0u;
            if (dimSz > 0u) rem /= dimSz;
        });
        const keel::f64 v = av[numkit::broadcastOffsetND(coords.data(), ndim, a.dims())];
        const keel::f64 mn = haveMn ? mnV[numkit::broadcastOffsetND(coords.data(), ndim, inMinVal.dims())] : globalMn;
        const keel::f64 mx = haveMx ? mxV[numkit::broadcastOffsetND(coords.data(), ndim, inMaxVal.dims())] : globalMx;
        if (keel::is_nan(v) || keel::is_nan(mn) || keel::is_nan(mx)) {
            od[idx] = keel::kNaN;
        } else if (!keel::is_finite(mn) || !keel::is_finite(mx) || mx == mn) {
            od[idx] = lo;
        } else {
            const keel::f64 vc = (v < mn) ? mn : ((v > mx) ? mx : v);
            od[idx] = lo + (vc - mn) * ((hi - lo) / (mx - mn));
        }
    });
    return numkit::narrowDoubleToSingleIf(keel::move(out), a.type() == ValueType::SINGLE, mr);
}

void zscore(const Value &x, const Value &flagArg, const Value &dimArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 flag = 0, dim = 0;
    vecdim::DimSet vecdimSet;
    if (!flagArg.isUnset() && !flagArg.isEmpty()) {
        const keel::f64 fv = argcheck::expectedReal(flagArg, 2u, "flag", "zscore");
        argcheck::expectedFlag01(fv, 2u, "flag", "zscore");
        flag = keel::as<keel::i32>(fv);
    }
    if (!dimArg.isUnset()) vecdim::parseDimSlot(x, dimArg, "zscore", dim, vecdimSet);
    const bool isSingle = (x.type() == ValueType::SINGLE);
    Value mu, sigma;
    Value *muP = (outs.size() >= 2u) ? &mu : nullptr, *sgP = (outs.size() >= 3u) ? &sigma : nullptr;
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        Value zc = zscoreCore(c, flag, keel::as<keel::i32>(c.dims().ndim()), muP, sgP, mr);
        outs[0] = numkit::narrowDoubleToSingleIf(vecdim::uncollapseFull(keel::move(zc), x, vecdimSet, mr), isSingle, mr);
        if (muP) outs[1] = numkit::narrowDoubleToSingleIf(vecdim::expandReduced(keel::move(mu), x, vecdimSet, mr), isSingle, mr);
        if (sgP) outs[2] = numkit::narrowDoubleToSingleIf(vecdim::expandReduced(keel::move(sigma), x, vecdimSet, mr), isSingle, mr);
        return;
    }
    outs[0] = numkit::narrowDoubleToSingleIf(zscoreCore(x, flag, dim, muP, sgP, mr), isSingle, mr);
    if (muP) outs[1] = numkit::narrowDoubleToSingleIf(keel::move(mu), isSingle, mr);
    if (sgP) outs[2] = numkit::narrowDoubleToSingleIf(keel::move(sigma), isSingle, mr);
}
Value zscore(const Value &x, const Value &flag, const Value &dim, keel::Allocator *mr) { Value o; zscore(x, flag, dim, {&o, 1u}, mr); return o; }

void tiedrank(const Value &x, const Value &tieflag, const Value &bidirectional, const Value &dim, const Value &extra,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(dim); keel::unused(extra);
    if (x.dims().ndim() > 2) throw Error("tiedrank: X must be a vector or 2D matrix", 0, 0, "tiedrank", "", "numkit:tiedrank:ndim");
    const bool tf = !tieflag.isUnset() && !tieflag.isEmpty() && (tieflag.toScalar() != 0.0);
    const bool bd = !bidirectional.isUnset() && !bidirectional.isEmpty() && (bidirectional.toScalar() != 0.0);
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    Value ranks = Value::matrix(R, C, ValueType::DOUBLE, mr);
    if (R == 1u || C == 1u) {
        const auto tr = stem::stats::tiedrank_ex(xv, tf, bd, {ranks.doubleDataMut(), x.numel()}, scratch.allocator())
                            .value_or(stem::stats::TiedrankOut{});
        outs[0] = numkit::narrowDoubleToSingleIf(keel::move(ranks), x.type() == ValueType::SINGLE, mr);
        if (outs.size() > 1u) {
            if (tf) {
                Value ta = Value::matrix(3u, 1u, ValueType::DOUBLE, mr);
                keel::copy_n(tr.tieadj, 3u, ta.doubleDataMut());
                outs[1] = keel::move(ta);
            } else {
                outs[1] = Value::scalar(tr.tieadj[0], mr);
            }
        }
        return;
    }
    const keel::usize taRows = tf ? 3u : 1u;
    Value ta = Value::matrix(taRows, C, ValueType::DOUBLE, mr);
    keel::f64 *ro = ranks.doubleDataMut(), *to = ta.doubleDataMut();
    eachIndex(C, scratch.allocator(), [&](keel::usize c) {
        const auto tr = stem::stats::tiedrank_ex(xv.slice(c * R, R), tf, bd, {ro + c * R, R}, scratch.allocator())
                            .value_or(stem::stats::TiedrankOut{});
        keel::copy_n(tr.tieadj, taRows, to + c * taRows);
    });
    outs[0] = numkit::narrowDoubleToSingleIf(keel::move(ranks), x.type() == ValueType::SINGLE, mr);
    if (outs.size() > 1u) outs[1] = keel::move(ta);
}
Value tiedrank(const Value &x, const Value &tf, const Value &bd, const Value &dim, const Value &ex, keel::Allocator *mr)
{
    Value o; tiedrank(x, tf, bd, dim, ex, {&o, 1u}, mr); return o;
}

void autocorr(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runSampleCorr(y, opts, 1u, "autocorr", false,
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
    const auto y2v = y2.viewDouble(scratch);
    runSampleCorr(y1, opts, 2u, "crosscorr", true,
                  [&](keel::ArrayRef<keel::f64> y1v, keel::usize K, keel::MutArrayRef<keel::f64> out, keel::Allocator *a) {
                      keel::discard(stem::stats::crosscorr_1d(y1v, y2v, K, out, a));
                  }, outs, mr);
}
Value crosscorr(const Value &y1, const Value &y2, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; crosscorr(y1, y2, opts, {&o, 1u}, mr); return o; }

void parcorr(const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runSampleCorr(y, opts, 1u, "parcorr", false,
                  [](keel::ArrayRef<keel::f64> yv, keel::usize K, keel::MutArrayRef<keel::f64> out, keel::Allocator *a) {
                      keel::discard(stem::stats::parcorr_1d(yv, K, out, a));
                  }, outs, mr);
}
Value parcorr(const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr) { Value o; parcorr(y, opts, {&o, 1u}, mr); return o; }

void corrcov(const Value &c, const Value &checkflag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(checkflag);
    if (c.dims().rows() != c.dims().cols()) throw Error("corrcov: input must be a square matrix", 0, 0, "corrcov", "", "numkit:corrcov:NotSquare");
    const keel::usize R = c.dims().rows();
    if (R == 0u) throw Error("corrcov: input must be non-empty", 0, 0, "corrcov", "", "numkit:corrcov:Empty");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Rv = Value::matrix(R, R, ValueType::DOUBLE, mr), Sv = Value::matrix(1u, R, ValueType::DOUBLE, mr);
    if (!stem::stats::corrcov({c.viewDouble(scratch), R, R}, {{Rv.doubleDataMut(), R * R}, R, R}, {Sv.doubleDataMut(), R}).is_ok())
        throw Error("corrcov: negative variance on diagonal", 0, 0, "corrcov", "", "numkit:corrcov:NegativeVar");
    outs[0] = keel::move(Rv);
    if (outs.size() > 1u) outs[1] = keel::move(Sv);
}
Value corrcov(const Value &c, const Value &checkflag, keel::Allocator *mr) { Value o; corrcov(c, checkflag, {&o, 1u}, mr); return o; }

void cholcov(const Value &sigma, const Value &flag, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::unused(flag);
    if (sigma.dims().rows() != sigma.dims().cols()) throw Error("cholcov: SIGMA must be square", 0, 0, "cholcov", "", "numkit:cholcov:NotSquare");
    const keel::usize R = sigma.dims().rows();
    if (R == 0u) { outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr); if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr); return; }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto resR = stem::stats::cholcov({sigma.viewDouble(scratch), R, R}, mr);
    if (!resR.is_ok()) throw Error("cholcov: invalid matrix", 0, 0, "cholcov", "", "numkit:cholcov:Invalid");
    const auto &res = *resR;
    if (res.non_pd_count > 0u) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(keel::as<keel::f64>(res.non_pd_count), mr);
        return;
    }
    Value T = Value::matrix(res.rows, res.cols, ValueType::DOUBLE, mr);
    if (!res.t.empty()) keel::copy_n(res.t.data(), res.rows * res.cols, T.doubleDataMut());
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
    const auto av = a.viewDouble(scratch);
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
            const auto wv = v.viewDouble(scratch);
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
    return Value::fromBuffer(Dims{N, N}, res.as_ref(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

} // namespace numkit::stats
