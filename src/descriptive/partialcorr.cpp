// modules/stats/src/descriptive/partialcorr.cpp
//
// MATLAB `partialcorr` Value adapter (Rows, Type, Tail, single/double promotion).

#include "correlation_shared.hpp"

#include <keel/algo.h>
#include <keel/arena.h>

namespace numkit::stats {
namespace {

using namespace corr_detail;

void dropNaNRowsAny(keel::Array<Value> &M, keel::Allocator *mr)
{
    const keel::usize n = keel::as<keel::usize>(M[0].dims().dim(0));
    keel::Array<keel::u8> keep(n, 1);
    for (keel::usize t = 0; t < M.size(); ++t) {
        const keel::usize nn = keel::as<keel::usize>(M[t].dims().dim(0));
        const keel::usize p = keel::as<keel::usize>(M[t].dims().dim(1));
        for (keel::usize r = 0; r < keel::min(nn, n); ++r)
            for (keel::usize c = 0; c < p && keep[r]; ++c)
                if (keel::is_nan(M[t].elemAsDouble(r + c * nn))) keep[r] = 0;
    }
    const keel::usize m = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), 1));
    for (auto &Mt : M) {
        const keel::usize nn = keel::as<keel::usize>(Mt.dims().dim(0));
        const keel::usize p = keel::as<keel::usize>(Mt.dims().dim(1));
        Value out = Value::matrix(m, p, ValueType::DOUBLE, mr);
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize c = 0; c < p; ++c)
            for (keel::usize r = 0, w = 0; r < nn; ++r)
                if (keep[r]) od[w++ + c * m] = Mt.elemAsDouble(r + c * nn);
        Mt = keel::move(out);
    }
}

keel::usize centeredRank(const Value &Z, keel::Allocator *mr)
{
    const keel::usize m = keel::as<keel::usize>(Z.dims().dim(0));
    const keel::usize pZ = keel::as<keel::usize>(Z.dims().dim(1));
    if (m < 2 || pZ == 0) return 0;
    keel::ArenaTemp sc = keel::get_scratch(mr);
    keel::Array<keel::f64> A(m * pZ, 0.0, sc.allocator());
    const keel::f64 *zd = Z.doubleData();
    keel::f64 maxNorm = 0.0;
    for (keel::usize j = 0; j < pZ; ++j) {
        keel::f64 mean = 0.0;
        for (keel::usize i = 0; i < m; ++i) mean += zd[i + j * m];
        mean /= keel::as<keel::f64>(m);
        keel::f64 colNorm2 = 0.0;
        for (keel::usize i = 0; i < m; ++i) {
            const keel::f64 d = zd[i + j * m] - mean;
            A[i + j * m] = d;
            colNorm2 += d * d;
        }
        maxNorm = keel::max(maxNorm, keel::sqrt(colNorm2));
    }
    if (maxNorm == 0.0) return 0;
    const keel::f64 tol = keel::as<keel::f64>(keel::max(m, pZ))
                        * keel::Limits<keel::f64>::kEpsilon * maxNorm;
    keel::usize rnk = 0;
    keel::Array<keel::u8> used(pZ, 0, sc.allocator());
    for (keel::usize step = 0; step < keel::min(m, pZ); ++step) {
        keel::usize bestCol = 0;
        keel::f64 bestNorm = -1.0;
        for (keel::usize j = 0; j < pZ; ++j) {
            if (used[j]) continue;
            keel::f64 s = 0.0;
            for (keel::usize i = 0; i < m; ++i) s += A[i + j * m] * A[i + j * m];
            const keel::f64 nrm = keel::sqrt(s);
            if (nrm > bestNorm) { bestNorm = nrm; bestCol = j; }
        }
        if (bestNorm <= tol) break;
        used[bestCol] = 1;
        ++rnk;
        for (keel::usize i = 0; i < m; ++i) A[i + bestCol * m] /= bestNorm;
        for (keel::usize j = 0; j < pZ; ++j) {
            if (used[j]) continue;
            keel::f64 dot = 0.0;
            for (keel::usize i = 0; i < m; ++i)
                dot += A[i + bestCol * m] * A[i + j * m];
            for (keel::usize i = 0; i < m; ++i)
                A[i + j * m] -= dot * A[i + bestCol * m];
        }
    }
    return rnk;
}

} // namespace

CorrOut partialcorr_full(const Value &x, const Value *y, const Value *z,
                         keel::ArrayRef<Value> nv, bool wantP,
                         keel::Allocator *mr)
{
    using namespace corr_detail;

    const auto matricesErr = [](keel::StringRef what) {
        throw Error(keel::format("partialcorr: all input arrays must be numeric matrices ({}).",
                                 what),
                    0, 0, "partialcorr", "",
                    "numkit:partialcorr:inputsMustBeMatrices");
    };
    const auto isMatrixNumeric = [](const Value &M) {
        return M.isNumeric() && M.dims().ndim() <= 2 && M.numel() > 0;
    };
    const auto mismatchErr = [](keel::StringRef which,
                                keel::usize got, keel::usize want) {
        throw Error(keel::format("partialcorr: all input arrays must have the same number "
                                 "of rows ({} has {} rows, expected {}).",
                                 which, got, want),
                    0, 0, "partialcorr", "",
                    "numkit:partialcorr:inputSizeMismatch");
    };
    const auto describe = [](const Value &M) {
        return keel::format("{} {}x{}", mtypeName(M.type()),
                            M.dims().dim(0), M.dims().dim(1));
    };

    if (!isMatrixNumeric(x)) {
        keel::String dsc = describe(x);
        matricesErr(keel::format("X is {}", dsc.as_ref()).as_ref());
    }
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize d = keel::as<keel::usize>(x.dims().dim(1));
    if (y) {
        if (keel::as<keel::usize>(y->dims().dim(0)) != n)
            mismatchErr("Y", keel::as<keel::usize>(y->dims().dim(0)), n);
        if (!isMatrixNumeric(*y)) {
            keel::String dsc = describe(*y);
            matricesErr(keel::format("Y is {}", dsc.as_ref()).as_ref());
        }
        if (!isMatrixNumeric(*z)) {
            keel::String dsc = describe(*z);
            matricesErr(keel::format("Z is {}", dsc.as_ref()).as_ref());
        }
        if (keel::as<keel::usize>(z->dims().dim(0)) != n)
            mismatchErr("Z", keel::as<keel::usize>(z->dims().dim(0)), n);
    } else if (z) {
        if (!isMatrixNumeric(*z)) {
            keel::String dsc = describe(*z);
            matricesErr(keel::format("Z is {}", dsc.as_ref()).as_ref());
        }
        if (keel::as<keel::usize>(z->dims().dim(0)) != n)
            mismatchErr("Z", keel::as<keel::usize>(z->dims().dim(0)), n);
    }

    const bool anyFloat = isFloatType(x.type())
                          || (y && isFloatType(y->type()))
                          || (z && isFloatType(z->type()));
    if (!anyFloat)
        throw Error("partialcorr: inputs must be floats, namely single or "
                    "double (integer classes need at least one float input "
                    "to promote; got none).",
                    0, 0, "partialcorr", "",
                    "numkit:partialcorr:inputsMustBeFloats");
    const bool wantSingle = (x.type() == ValueType::SINGLE)
                            || (y && y->type() == ValueType::SINGLE)
                            || (z && z->type() == ValueType::SINGLE);
    const Value xD = asComputeDouble(x, mr);
    Value yD, zD;
    if (y) yD = asComputeDouble(*y, mr);
    if (z) zD = asComputeDouble(*z, mr);

    CorrRows rows = CorrRows::All;
    CorrType ct = CorrType::Pearson;
    CorrTail tail = CorrTail::Both;
    static constexpr keel::StringRef kNv[] = { "rows", "type", "tail" };
    argcheck::forEachNvPair(
        nv, 0, keel::ArrayRef<keel::StringRef>(kNv), "partialcorr",
        "numkit:partialcorr:badParamName", [&](keel::usize hit, const Value &v) {
            switch (hit) {
            case 0: {
                static constexpr keel::StringRef kRows[] = { "all", "complete", "pairwise" };
                const keel::i32 m = argcheck::matchStringChoice(
                    v, keel::ArrayRef<keel::StringRef>(kRows));
                if (m < 0) {
                    keel::String vStr = v.toString();
                    throw Error(keel::format("partialcorr: the Rows parameter value must "
                                             "be 'all', 'complete', or 'pairwise', got '{}'.",
                                             vStr.as_ref()),
                                0, 0, "partialcorr", "",
                                "numkit:partialcorr:unknownRows");
                }
                rows = keel::from_underlying<CorrRows>(m);
                break;
            }
            case 1: {
                static constexpr keel::StringRef kTypes[] = { "pearson", "kendall", "spearman" };
                const keel::i32 m = argcheck::matchStringChoice(
                    v, keel::ArrayRef<keel::StringRef>(kTypes));
                if (m < 0) {
                    keel::String vStr = v.toString();
                    throw Error(keel::format("partialcorr: the Type parameter value must "
                                             "be 'Pearson', 'Kendall', or 'Spearman', "
                                             "got '{}'.", vStr.as_ref()),
                                0, 0, "partialcorr", "",
                                "numkit:partialcorr:unknownType");
                }
                if (m == 1)
                    throw Error("partialcorr: Kendall's partial rank "
                                "correlation cannot be computed (the "
                                "reference engine refuses it too; use "
                                "Pearson or Spearman).",
                                0, 0, "partialcorr", "",
                                "numkit:partialcorr:kendall");
                ct = keel::from_underlying<CorrType>(m);
                break;
            }
            case 2:
                tail = parseTailChoice(v, "partialcorr");
                break;
            default: break;
            }
        });

    const bool combinedXZ = (z == nullptr);
    const bool crossCorr = (y != nullptr);
    const keel::usize dx = d;
    const keel::usize dy = y ? keel::as<keel::usize>(y->dims().dim(1)) : d;

    auto makeNanOut = [&]() -> CorrOut {
        CorrOut co;
        co.rho = nanMatrix(dx, dy, wantSingle, mr);
        if (wantP) co.p = nanMatrix(dx, dy, wantSingle, mr);
        return co;
    };

    auto buildPMatrix = [&](const Value &R, keel::i64 df) -> Value {
        Value P = Value::matrix(dx, dy, ValueType::DOUBLE, mr);
        keel::f64 *pd = P.doubleDataMut();
        const keel::f64 *rd = R.doubleData();
        for (keel::usize j = 0; j < dy; ++j) {
            for (keel::usize i = 0; i < dx; ++i) {
                const keel::f64 rij = rd[i + j * dx];
                if (!crossCorr && i == j) {
                    pd[i + j * dx] = keel::is_nan(rij) ? kNaN : 1.0;
                    continue;
                }
                if (df < 1 || keel::is_nan(rij))
                    pd[i + j * dx] = kNaN;
                else
                    pd[i + j * dx] = corrPearsonTailP(
                        tail, rij, keel::as<keel::usize>(df) + 2, mr);
            }
        }
        return P;
    };

    Value R, P;
    if (combinedXZ) {
        keel::Array<Value> M;
        M.push_back(xD);
        if (rows != CorrRows::All) dropNaNRowsAny(M, mr);
        const keel::usize m = keel::as<keel::usize>(M[0].dims().dim(0));
        const keel::i64 dz = (d >= 2) ? keel::as<keel::i64>(d - 2) : 0;
        const keel::i64 df = keel::as<keel::i64>(m) - dz - 2;
        if (!allFinite(M[0]) || m < 2 || df < 0)
            return makeNanOut();
        if (ct == CorrType::Spearman) M[0] = tiedrank(M[0], mr).first;
        R = partialcorr_xx(M[0], mr);
        if (wantP) P = buildPMatrix(R, df);
    } else if (rows == CorrRows::Pairwise) {
        const keel::usize dz = keel::as<keel::usize>(zD.dims().dim(1));
        const Value &yRef = y ? yD : xD;
        R = Value::matrix(dx, dy, ValueType::DOUBLE, mr);
        keel::f64 *rd = R.doubleDataMut();
        if (wantP) P = Value::matrix(dx, dy, ValueType::DOUBLE, mr);
        keel::f64 *pd = wantP ? P.doubleDataMut() : nullptr;

        for (keel::usize i = 0; i < dx; ++i) {
            const keel::usize j1 = crossCorr ? dy : (i + 1);
            for (keel::usize j = 0; j < j1; ++j) {
                keel::Array<keel::u8> keep(n, 1);
                keel::usize m = 0;
                for (keel::usize r = 0; r < n; ++r) {
                    if (keel::is_nan(xD.elemAsDouble(r + i * n)) ||
                        keel::is_nan(yRef.elemAsDouble(r + j * n))) {
                        keep[r] = 0;
                        continue;
                    }
                    for (keel::usize c = 0; c < dz; ++c) {
                        if (keel::is_nan(zD.elemAsDouble(r + c * n))) {
                            keep[r] = 0;
                            break;
                        }
                    }
                    if (keep[r]) ++m;
                }
                if (m < 2) {
                    rd[i + j * dx] = kNaN;
                    if (pd) pd[i + j * dx] = kNaN;
                    continue;
                }
                Value xSub = Value::matrix(m, 1, ValueType::DOUBLE, mr);
                Value ySub = Value::matrix(m, 1, ValueType::DOUBLE, mr);
                Value zSub = Value::matrix(m, dz, ValueType::DOUBLE, mr);
                for (keel::usize r = 0, w = 0; r < n; ++r) {
                    if (!keep[r]) continue;
                    xSub.doubleDataMut()[w] = xD.elemAsDouble(r + i * n);
                    ySub.doubleDataMut()[w] = yRef.elemAsDouble(r + j * n);
                    for (keel::usize c = 0; c < dz; ++c)
                        zSub.doubleDataMut()[w + c * m] = zD.elemAsDouble(r + c * n);
                    ++w;
                }
                if (!allFinite(xSub) || !allFinite(ySub) || !allFinite(zSub)) {
                    rd[i + j * dx] = kNaN;
                    if (pd) pd[i + j * dx] = kNaN;
                    continue;
                }
                if (ct == CorrType::Spearman) {
                    xSub = tiedrank(xSub, mr).first;
                    ySub = tiedrank(ySub, mr).first;
                    zSub = tiedrank(zSub, mr).first;
                }
                const keel::usize dz0 = centeredRank(zSub, mr);
                const keel::i64 df = keel::as<keel::i64>(m) - keel::as<keel::i64>(dz0) - 2;
                if (df < 0) {
                    rd[i + j * dx] = kNaN;
                    if (pd) pd[i + j * dx] = kNaN;
                    continue;
                }
                if (!crossCorr && i == j) {
                    rd[i + i * dx] = 1.0;
                    if (pd) pd[i + i * dx] = 1.0;
                    continue;
                }
                Value r1 = partialcorr_of(xSub, ySub, zSub, mr);
                keel::f64 rij = r1.elemAsDouble(0);
                if (keel::abs(rij) > 1.0) rij = (rij > 0.0) ? 1.0 : -1.0;
                rd[i + j * dx] = rij;
                if (pd) {
                    pd[i + j * dx] = (df >= 1 && !keel::is_nan(rij))
                        ? corrPearsonTailP(tail, rij, keel::as<keel::usize>(df) + 2, mr)
                        : kNaN;
                }
            }
        }
        if (!crossCorr) {
            for (keel::usize i = 0; i < dx; ++i)
                for (keel::usize j = 0; j < i; ++j) {
                    rd[j + i * dx] = rd[i + j * dx];
                    if (pd) pd[j + i * dx] = pd[i + j * dx];
                }
        }
    } else {
        Value Xv = xD, Yv, Zv = zD;
        if (y) Yv = yD;
        if (rows == CorrRows::Complete) {
            keel::Array<Value> M;
            M.push_back(xD);
            if (y) M.push_back(yD);
            M.push_back(zD);
            dropNaNRowsAny(M, mr);
            Xv = keel::move(M[0]);
            if (y) Yv = keel::move(M[1]);
            Zv = keel::move(M.back());
        }
        const keel::usize m = keel::as<keel::usize>(Zv.dims().dim(0));
        if (!allFinite(Zv) || m < 2)
            return makeNanOut();
        if (ct == CorrType::Spearman) {
            Xv = tiedrank(Xv, mr).first;
            Zv = tiedrank(Zv, mr).first;
            if (y) Yv = tiedrank(Yv, mr).first;
        }
        const keel::usize dz0 = centeredRank(Zv, mr);
        const keel::i64 df = keel::as<keel::i64>(m) - keel::as<keel::i64>(dz0) - 2;
        if (df < 0)
            return makeNanOut();
        R = y ? partialcorr_of(Xv, Yv, Zv, mr)
              : partialcorr_xz(Xv, Zv, mr);
        if (wantP) P = buildPMatrix(R, df);
    }

    CorrOut out;
    out.rho = wantSingle ? castToSingle(R, mr) : keel::move(R);
    if (wantP) out.p = wantSingle ? castToSingle(P, mr) : keel::move(P);
    return out;
}

} // namespace numkit::stats
