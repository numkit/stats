// modules/stats/src/descriptive/corr.cpp
//
// MATLAB `corr` Value adapter (Pearson / Kendall / Spearman, Rows, Tail, Weights),
// delegating rank/Kendall/p-value math to stem::stats.

#include "correlation_shared.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <numkit/stats/distributions/students_t.hpp>

namespace numkit::stats {
namespace {

using namespace corr_detail;

Value rankColumnsWeighted(const Value &X, const Value *wts, keel::Allocator *mr)
{
    if (!wts) return tiedrank(X, mr).first;
    const keel::usize n = corrRowsOf(X);
    const keel::usize p = corrColsOf(X);
    Value R = Value::matrix(n, p, ValueType::DOUBLE, mr);
    keel::f64 *rd = R.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> colX(n, scratch.allocator());
    keel::Array<keel::f64> wVec(n, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) wVec[i] = wts->elemAsDouble(i);
    for (keel::usize c = 0; c < p; ++c) {
        for (keel::usize i = 0; i < n; ++i) colX[i] = X.elemAsDouble(i + c * n);
        (void)stem::stats::weighted_midranks(
            colX.as_ref(), wVec.as_ref(),
            keel::MutArrayRef<keel::f64>(rd + c * n, n), scratch.allocator());
    }
    return R;
}

keel::f64 kendallTauB(const Value &X, keel::usize ci,
                      const Value &Y, keel::usize cj, keel::usize n,
                      const Value *wts = nullptr)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    keel::Array<keel::f64> xv(n, scratch.allocator());
    keel::Array<keel::f64> yv(n, scratch.allocator());
    keel::Array<keel::f64> wv(wts ? n : 0, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) {
        xv[i] = X.elemAsDouble(i + ci * n);
        yv[i] = Y.elemAsDouble(i + cj * n);
        if (wts) wv[i] = wts->elemAsDouble(i);
    }
    return stem::stats::kendall_tau_b(xv.as_ref(), yv.as_ref(),
                                      wts ? wv.as_ref() : keel::ArrayRef<keel::f64>{});
}

Value kendallMatrix(const Value &X, const Value &Y, const Value *wts,
                    keel::Allocator *mr)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize p = corrColsOf(X);
    if (corrRowsOf(Y) != n)
        throw Error("corr: X and Y must have the same number of rows",
                    0, 0, "corr", "", "numkit:corr:rows");
    const keel::usize q = corrColsOf(Y);
    Value out = Value::matrix(p, q, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize j = 0; j < q; ++j)
        for (keel::usize i = 0; i < p; ++i)
            od[i + j * p] = kendallTauB(X, i, Y, j, n, wts);
    return out;
}

bool elemIsNaN(const Value &V, keel::usize idx)
{
    if (V.type() == ValueType::COMPLEX) {
        const keel::c64 c = V.complexData()[idx];
        return keel::is_nan(c.real()) || keel::is_nan(c.imag());
    }
    return keel::is_nan(V.elemAsDouble(idx));
}

void gatherRows(const Value &X, const Value *Y, const Value *wts,
                keel::ArrayRef<keel::u8> keep, keel::Allocator *mr,
                Value &Xo, Value *Yo, Value &wo)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize pX = corrColsOf(X);
    const keel::usize pY = Y ? corrColsOf(*Y) : 0;
    const keel::usize m = keel::as<keel::usize>(keel::count(keep.begin(), keep.end(), 1));
    if (X.type() == ValueType::COMPLEX) {
        Xo = Value::matrix(m, pX, ValueType::COMPLEX, mr);
        keel::c64 *xo = Xo.complexDataMut();
        for (keel::usize c = 0; c < pX; ++c)
            for (keel::usize r = 0, w = 0; r < n; ++r)
                if (keep[r]) xo[w++ + c * m] = X.complexData()[r + c * n];
    } else {
        Xo = Value::matrix(m, pX, ValueType::DOUBLE, mr);
        keel::f64 *xo = Xo.doubleDataMut();
        for (keel::usize c = 0; c < pX; ++c)
            for (keel::usize r = 0, w = 0; r < n; ++r)
                if (keep[r]) xo[w++ + c * m] = X.elemAsDouble(r + c * n);
    }
    if (Y && Yo) {
        if (Y->type() == ValueType::COMPLEX) {
            *Yo = Value::matrix(m, pY, ValueType::COMPLEX, mr);
            keel::c64 *yo = Yo->complexDataMut();
            for (keel::usize c = 0; c < pY; ++c)
                for (keel::usize r = 0, w = 0; r < n; ++r)
                    if (keep[r]) yo[w++ + c * m] = Y->complexData()[r + c * n];
        } else {
            *Yo = Value::matrix(m, pY, ValueType::DOUBLE, mr);
            keel::f64 *yo = Yo->doubleDataMut();
            for (keel::usize c = 0; c < pY; ++c)
                for (keel::usize r = 0, w = 0; r < n; ++r)
                    if (keep[r]) yo[w++ + c * m] = Y->elemAsDouble(r + c * n);
        }
    }
    if (wts) {
        wo = Value::matrix(m, 1, ValueType::DOUBLE, mr);
        keel::f64 *wd = wo.doubleDataMut();
        for (keel::usize r = 0, w = 0; r < n; ++r)
            if (keep[r]) wd[w++] = wts->elemAsDouble(r);
    }
}

void dropCompleteRows(const Value &X, const Value *Y, const Value *wts,
                      keel::Allocator *mr,
                      Value &Xo, Value *Yo, Value &wo)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize pX = corrColsOf(X);
    const keel::usize pY = Y ? corrColsOf(*Y) : 0;
    keel::Array<keel::u8> keep(n, 1);
    for (keel::usize r = 0; r < n; ++r) {
        for (keel::usize c = 0; c < pX && keep[r]; ++c)
            if (elemIsNaN(X, r + c * n)) keep[r] = 0;
        if (Y)
            for (keel::usize c = 0; c < pY && keep[r]; ++c)
                if (elemIsNaN(*Y, r + c * n)) keep[r] = 0;
        if (wts && keep[r] && !(wts->elemAsDouble(r) > 0.0)) keep[r] = 0;
    }
    gatherRows(X, Y, wts, keep, mr, Xo, Yo, wo);
}

Value pearsonMatrixFull(const Value &X, const Value &Y, const Value *wts,
                        bool corrXX, bool complexData, keel::Allocator *mr)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize p = corrColsOf(X);
    const keel::usize q = corrColsOf(Y);
    const bool weighted = (wts != nullptr);
    auto wOf = [&](keel::usize k) {
        return weighted ? wts->elemAsDouble(k) : 1.0;
    };
    auto readX = [&](keel::usize k, keel::usize c) {
        if (X.type() == ValueType::COMPLEX)
            return keel::c64(X.complexData()[k + c * n]);
        return keel::c64(X.elemAsDouble(k + c * n), 0.0);
    };
    auto readY = [&](keel::usize k, keel::usize c) {
        if (Y.type() == ValueType::COMPLEX)
            return keel::c64(Y.complexData()[k + c * n]);
        return keel::c64(Y.elemAsDouble(k + c * n), 0.0);
    };

    keel::Array<keel::c64> mx(p), my(q);
    keel::f64 sw = 0.0;
    if (weighted) {
        keel::f64 s = 0.0;
        for (keel::usize k = 0; k < n; ++k) s += wOf(k);
        sw = s;
    } else {
        sw = keel::as<keel::f64>(n);
    }
    for (keel::usize c = 0; c < p; ++c) {
        keel::c64 s(0.0, 0.0);
        for (keel::usize k = 0; k < n; ++k) s += wOf(k) * readX(k, c);
        mx[c] = s / sw;
    }
    for (keel::usize c = 0; c < q; ++c) {
        keel::c64 s(0.0, 0.0);
        for (keel::usize k = 0; k < n; ++k) s += wOf(k) * readY(k, c);
        my[c] = s / sw;
    }
    Value out = complexData ? Value::matrix(p, q, ValueType::COMPLEX, mr)
                            : Value::matrix(p, q, ValueType::DOUBLE, mr);
    keel::Array<keel::f64> nx(p), ny(q);
    for (keel::usize i = 0; i < p; ++i) {
        keel::f64 s = 0.0;
        for (keel::usize k = 0; k < n; ++k) {
            const auto d = (readX(k, i) - mx[i]) * keel::sqrt(wOf(k));
            s += keel::norm(d);
        }
        nx[i] = keel::sqrt(s);
    }
    for (keel::usize j = 0; j < q; ++j) {
        keel::f64 s = 0.0;
        for (keel::usize k = 0; k < n; ++k) {
            const auto d = (readY(k, j) - my[j]) * keel::sqrt(wOf(k));
            s += keel::norm(d);
        }
        ny[j] = keel::sqrt(s);
    }
    for (keel::usize j = 0; j < q; ++j)
        for (keel::usize i = 0; i < p; ++i) {
            keel::c64 s(0.0, 0.0);
            for (keel::usize k = 0; k < n; ++k)
                s += keel::conj((readX(k, i) - mx[i]) * keel::sqrt(wOf(k)))
                     * ((readY(k, j) - my[j]) * keel::sqrt(wOf(k)));
            const keel::c64 c = s / (nx[i] * ny[j]);
            if (complexData)
                out.complexDataMut()[i + j * p] = keel::c64(c.real(), c.imag());
            else
                out.doubleDataMut()[i + j * p] = c.real();
        }
    if (complexData) {
        keel::c64 *od = out.complexDataMut();
        for (keel::usize k = 0; k < p * q; ++k) {
            const keel::c64 c(od[k].real(), od[k].imag());
            if (keel::abs(c) > 1.0)
                od[k] = keel::c64(c.real() / keel::abs(c), c.imag() / keel::abs(c));
        }
        if (corrXX)
            for (keel::usize i = 0; i < p; ++i) {
                const keel::c64 c(od[i + i * p].real(), od[i + i * p].imag());
                od[i + i * p] = keel::is_nan(c.real())
                    ? keel::c64(kNaN, 0.0) : keel::c64(1.0, 0.0);
            }
    } else {
        keel::f64 *od = out.doubleDataMut();
        for (keel::usize k = 0; k < p * q; ++k)
            if (keel::abs(od[k]) > 1.0) od[k] = od[k] / keel::abs(od[k]);
        if (corrXX)
            for (keel::usize i = 0; i < p; ++i)
                od[i + i * p] = keel::is_nan(od[i + i * p])
                    ? od[i + i * p]
                    : (od[i + i * p] < 0.0 ? -1.0 : 1.0);
    }
    return out;
}

struct PairwisePearsonOut { Value coef, nij; };

PairwisePearsonOut corrPairwisePearson(const Value &X, const Value &Y,
                                       const Value *wts, bool corrXX,
                                       bool complexData, keel::Allocator *mr)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize p = corrColsOf(X);
    const keel::usize q = corrColsOf(Y);
    Value out = complexData ? Value::matrix(p, q, ValueType::COMPLEX, mr)
                            : Value::matrix(p, q, ValueType::DOUBLE, mr);
    Value nij = Value::matrix(p, q, ValueType::DOUBLE, mr);
    keel::f64 *nd = nij.doubleDataMut();

    auto readC = [](const Value &V, keel::usize idx) -> keel::c64 {
        if (V.type() == ValueType::COMPLEX) return keel::c64(V.complexData()[idx]);
        return keel::c64(V.elemAsDouble(idx), 0.0);
    };

    auto pairDot = [&](const Value &A, keel::usize ci, const Value &B, keel::usize cj) {
        keel::usize m = 0;
        keel::f64 sw = 0.0;
        keel::c64 sai(0.0, 0.0), sbj(0.0, 0.0);
        for (keel::usize k = 0; k < n; ++k) {
            if (elemIsNaN(A, k + ci * n) || elemIsNaN(B, k + cj * n)) continue;
            const auto a = readC(A, k + ci * n);
            const auto b = readC(B, k + cj * n);
            const keel::f64 w = wts ? wts->elemAsDouble(k) : 1.0;
            sw += w; sai += w * a; sbj += w * b;
            ++m;
        }
        nd[ci + cj * p] = keel::as<keel::f64>(m);
        keel::c64 rij(kNaN, 0.0);
        if (m >= 1 && sw > 0.0) {
            const auto ma = sai / sw, mb = sbj / sw;
            keel::c64 sab(0.0, 0.0);
            keel::f64 saa = 0.0, sbb = 0.0;
            for (keel::usize k = 0; k < n; ++k) {
                if (elemIsNaN(A, k + ci * n) || elemIsNaN(B, k + cj * n)) continue;
                const auto a = readC(A, k + ci * n);
                const auto b = readC(B, k + cj * n);
                const keel::f64 w = wts ? wts->elemAsDouble(k) : 1.0;
                const keel::f64 s = keel::sqrt(w);
                const auto da = (a - ma) * s, db = (b - mb) * s;
                sab += keel::conj(da) * db;
                saa += keel::norm(da);
                sbb += keel::norm(db);
            }
            const keel::f64 den = keel::sqrt(saa * sbb);
            if (den > 0.0) {
                rij = sab / den;
                if (keel::abs(rij) > 1.0) rij /= keel::abs(rij);
            }
        }
        if (complexData) out.complexDataMut()[ci + cj * p] = keel::c64(rij.real(), rij.imag());
        else             out.doubleDataMut()[ci + cj * p] = rij.real();
    };

    for (keel::usize i = 0; i < p; ++i) {
        const keel::usize j1 = corrXX ? i : q;
        for (keel::usize j = 0; j < j1; ++j)
            pairDot(X, i, Y, j);
        if (corrXX) {
            keel::usize m = 0;
            for (keel::usize k = 0; k < n; ++k)
                if (!elemIsNaN(X, k + i * n)) ++m;
            nd[i + i * p] = keel::as<keel::f64>(m);
            if (complexData)
                out.complexDataMut()[i + i * p] = (m >= 1) ? keel::c64(1.0, 0.0) : keel::c64(kNaN, 0.0);
            else
                out.doubleDataMut()[i + i * p] = (m >= 1) ? 1.0 : kNaN;
        }
    }
    if (corrXX) {
        for (keel::usize i = 0; i < p; ++i)
            for (keel::usize j = 0; j < i; ++j) {
                if (complexData) {
                    const keel::c64 c = out.complexData()[i + j * p];
                    out.complexDataMut()[j + i * p] = keel::c64(c.real(), -c.imag());
                } else {
                    out.doubleDataMut()[j + i * p] = out.doubleData()[i + j * p];
                }
                nd[j + i * p] = nd[i + j * p];
            }
    }
    return { keel::move(out), keel::move(nij) };
}

PairwisePearsonOut corrPairwiseKendall(const Value &X, const Value &Y,
                                       const Value *wts, bool corrXX,
                                       keel::Allocator *mr)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize p = corrColsOf(X);
    const keel::usize q = corrColsOf(Y);
    Value out = Value::matrix(p, q, ValueType::DOUBLE, mr);
    Value nij = Value::matrix(p, q, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    keel::f64 *nd = nij.doubleDataMut();

    for (keel::usize i = 0; i < p; ++i) {
        const keel::usize j1 = corrXX ? (i + 1) : q;
        for (keel::usize j = 0; j < j1; ++j) {
            keel::Array<keel::u8> keep(n, 0);
            keel::usize m = 0;
            for (keel::usize k = 0; k < n; ++k) {
                if (!keel::is_nan(X.elemAsDouble(k + i * n)) &&
                    !keel::is_nan(Y.elemAsDouble(k + j * n))) {
                    keep[k] = 1;
                    ++m;
                }
            }
            nd[i + j * p] = keel::as<keel::f64>(m);
            if (m < 2) {
                od[i + j * p] = kNaN;
                continue;
            }
            Value Xa = Value::matrix(m, 1, ValueType::DOUBLE, mr);
            Value Yb = Value::matrix(m, 1, ValueType::DOUBLE, mr);
            Value Wa;
            if (wts) Wa = Value::matrix(m, 1, ValueType::DOUBLE, mr);
            for (keel::usize k = 0, w = 0; k < n; ++k) {
                if (keep[k]) {
                    Xa.doubleDataMut()[w] = X.elemAsDouble(k + i * n);
                    Yb.doubleDataMut()[w] = Y.elemAsDouble(k + j * n);
                    if (wts) Wa.doubleDataMut()[w] = wts->elemAsDouble(k);
                    ++w;
                }
            }
            const keel::f64 tau = kendallTauB(Xa, 0, Yb, 0, m, wts ? &Wa : nullptr);
            od[i + j * p] = (corrXX && i == j && !keel::is_nan(tau)) ? 1.0 : tau;
        }
    }
    if (corrXX) {
        for (keel::usize i = 0; i < p; ++i)
            for (keel::usize j = 0; j < i; ++j) {
                od[j + i * p] = od[i + j * p];
                nd[j + i * p] = nd[i + j * p];
            }
    }
    return { keel::move(out), keel::move(nij) };
}

keel::f64 rankTailFromLU(CorrTail tail, keel::f64 lower, keel::f64 upper)
{
    switch (tail) {
    case CorrTail::Left:  return keel::min(1.0, lower);
    case CorrTail::Right: return keel::min(1.0, upper);
    case CorrTail::Both:  return keel::min(1.0, 2.0 * keel::min(lower, upper));
    }
    return kNaN;
}

keel::Pair<keel::f64, keel::f64> corrKendallExactLU(keel::f64 tau, keel::usize n,
                                                    keel::Allocator *mr)
{
    const auto res = stem::stats::corr_kendall_exact_lu(tau, n, mr);
    if (!res.is_ok()) return { kNaN, kNaN };
    return { res->lower, res->upper };
}

keel::f64 corrSpearmanNoTiesTailP(CorrTail tail, keel::f64 rho, keel::usize n,
                                  keel::Allocator *mr)
{
    return stem::stats::corr_spearman_no_ties_pval(toKeelTail(tail), rho, n, mr).value_or(kNaN);
}

keel::Pair<keel::f64, keel::f64> spearmanExactMidrankLU(const keel::f64 *xr,
                                                        const keel::f64 *yr,
                                                        keel::usize n, keel::f64 Dobs,
                                                        keel::Allocator *mr)
{
    const auto res = stem::stats::corr_spearman_exact_midrank_lu(
        keel::ArrayRef<keel::f64>(xr, n), keel::ArrayRef<keel::f64>(yr, n), Dobs, mr);
    if (!res.is_ok()) return { kNaN, kNaN };
    return { res->lower, res->upper };
}

void spearmanFull(const Value &X, const Value &Y, bool corrXX, CorrTail tail,
                  bool wantP, keel::Allocator *mr, Value &coef, Value &p)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize p1 = corrColsOf(X);
    const keel::usize p2 = corrXX ? p1 : corrColsOf(Y);
    auto xrP = tiedrank(X, mr);
    Value xr = xrP.first, xadjV = xrP.second;
    Value yr, yadjV;
    if (corrXX) {
        yr = xr;
        yadjV = xadjV;
    } else {
        auto yrP = tiedrank(Y, mr);
        yr = yrP.first;
        yadjV = yrP.second;
    }
    const keel::f64 *xadj = xadjV.doubleData();
    const keel::f64 *yadj = yadjV.doubleData();
    bool anyTies = false;
    for (keel::usize c = 0; c < p1; ++c) anyTies = anyTies || (xadj[c] > 0.0);
    if (!corrXX)
        for (keel::usize c = 0; c < p2; ++c) anyTies = anyTies || (yadj[c] > 0.0);

    if (!wantP || !anyTies) {
        coef = corrXX ? corr_xx(xr, mr) : corr_xy(xr, yr, mr);
        if (!wantP) return;
        p = Value::matrix(p1, p2, ValueType::DOUBLE, mr);
        keel::f64 *pd = p.doubleDataMut();
        const keel::f64 *rd = coef.doubleData();
        for (keel::usize j = 0; j < p2; ++j)
            for (keel::usize i = 0; i < p1; ++i) {
                const keel::f64 rij = rd[i + j * p1];
                if (corrXX && i == j) {
                    pd[i + j * p1] = keel::is_nan(rij) ? kNaN : 1.0;
                    continue;
                }
                pd[i + j * p1] = corrSpearmanNoTiesTailP(tail, rij, n, mr);
            }
        return;
    }

    const keel::f64 n3c = (keel::as<keel::f64>(n) + 1.0) * n
                        * (keel::as<keel::f64>(n) - 1.0) / 3.0;
    const keel::f64 n3c2 = (keel::as<keel::f64>(n) + 1.0) * n
                         * (keel::as<keel::f64>(n) - 1.0) / 2.0;
    const keel::f64 *xd = xr.doubleData();
    const keel::f64 *yd = yr.doubleData();
    coef = Value::matrix(p1, p2, ValueType::DOUBLE, mr);
    keel::f64 *cd = coef.doubleDataMut();
    p = Value::matrix(p1, p2, ValueType::DOUBLE, mr);
    keel::f64 *pd = p.doubleDataMut();
    for (keel::usize i = 0; i < p1; ++i) {
        const keel::usize j1 = corrXX ? i + 1 : p2;
        for (keel::usize j = 0; j < j1; ++j) {
            keel::f64 D = 0.0;
            for (keel::usize k = 0; k < n; ++k) {
                const keel::f64 d = xd[k + i * n] - yd[k + j * n];
                D += d * d;
            }
            const keel::f64 meanD = (n3c - (xadj[i] + yadj[j]) / 3.0) / 2.0;
            const keel::f64 vx = n3c / 2.0 - xadj[i] / 3.0;
            const keel::f64 vy = n3c / 2.0 - yadj[j] / 3.0;
            const bool constantCol = (xadj[i] == n3c2) || (yadj[j] == n3c2);
            const keel::f64 stdD = constantCol ? 0.0 : keel::sqrt(vx * vy / (n - 1.0));
            if (stdD == 0.0) {
                cd[i + j * p1] = kNaN;
                pd[i + j * p1] = kNaN;
                continue;
            }
            const keel::f64 rho = (meanD - D) / (keel::sqrt(n - 1.0) * stdD);
            cd[i + j * p1] = rho;
            if (corrXX && i == j) {
                pd[i + j * p1] = kNaN;
                continue;
            }
            if (n < 10) {
                const auto lu = spearmanExactMidrankLU(xd + i * n, yd + j * n, n, D, mr);
                pd[i + j * p1] = rankTailFromLU(tail, lu.first, lu.second);
            } else {
                keel::f64 t = keel::copysign(kInf, rho);
                if (keel::abs(rho) < 1.0)
                    t = rho * keel::sqrt((n - 2.0) / (1.0 - rho * rho));
                const keel::f64 df = n - 2.0;
                switch (tail) {
                case CorrTail::Both:
                    pd[i + j * p1] = keel::min(1.0, 2.0 * tcdf(
                        Value::scalar(-keel::abs(t), mr), df, mr).toScalar());
                    break;
                case CorrTail::Right:
                    pd[i + j * p1] = keel::min(1.0, tcdf(
                        Value::scalar(-t, mr), df, mr).toScalar());
                    break;
                case CorrTail::Left:
                    pd[i + j * p1] = keel::min(1.0, tcdf(
                        Value::scalar(t, mr), df, mr).toScalar());
                    break;
                }
            }
        }
    }
    for (keel::usize k = 0; k < p1 * p2; ++k)
        if (keel::abs(cd[k]) > 1.0) cd[k] = cd[k] / keel::abs(cd[k]);
    if (corrXX) {
        for (keel::usize i = 0; i < p1; ++i)
            for (keel::usize j = 0; j < i; ++j) {
                cd[j + i * p1] = cd[i + j * p1];
                pd[j + i * p1] = pd[i + j * p1];
            }
        for (keel::usize i = 0; i < p1; ++i) {
            cd[i + i * p1] = keel::is_nan(cd[i + i * p1])
                ? cd[i + i * p1]
                : (cd[i + i * p1] < 0.0 ? -1.0 : 1.0);
            pd[i + i * p1] = keel::is_nan(cd[i + i * p1]) ? kNaN : 1.0;
        }
    }
}

void corrPairwiseSpearman(const Value &X, const Value &Y, const Value *wts,
                          bool corrXX, CorrTail tail, bool wantP,
                          keel::Allocator *mr, Value &coef, Value &p)
{
    const keel::usize n = corrRowsOf(X);
    const keel::usize p1 = corrColsOf(X);
    const keel::usize p2 = corrXX ? p1 : corrColsOf(Y);
    coef = Value::matrix(p1, p2, ValueType::DOUBLE, mr);
    keel::f64 *cd = coef.doubleDataMut();
    if (wantP) p = Value::matrix(p1, p2, ValueType::DOUBLE, mr);
    keel::f64 *pd = wantP ? p.doubleDataMut() : nullptr;

    for (keel::usize i = 0; i < p1; ++i) {
        const keel::usize j1 = corrXX ? (i + 1) : p2;
        for (keel::usize j = 0; j < j1; ++j) {
            keel::Array<keel::u8> keep(n, 0);
            keel::usize m = 0;
            for (keel::usize k = 0; k < n; ++k) {
                if (!keel::is_nan(X.elemAsDouble(k + i * n)) &&
                    !keel::is_nan(Y.elemAsDouble(k + j * n))) {
                    keep[k] = 1;
                    ++m;
                }
            }
            if (m < 2) {
                cd[i + j * p1] = kNaN;
                if (pd) pd[i + j * p1] = kNaN;
                continue;
            }
            Value Xa = Value::matrix(m, 1, ValueType::DOUBLE, mr);
            Value Yb = Value::matrix(m, 1, ValueType::DOUBLE, mr);
            Value Wa;
            if (wts) Wa = Value::matrix(m, 1, ValueType::DOUBLE, mr);
            for (keel::usize k = 0, w = 0; k < n; ++k) {
                if (keep[k]) {
                    Xa.doubleDataMut()[w] = X.elemAsDouble(k + i * n);
                    Yb.doubleDataMut()[w] = Y.elemAsDouble(k + j * n);
                    if (wts) Wa.doubleDataMut()[w] = wts->elemAsDouble(k);
                    ++w;
                }
            }
            if (wts) {
                Value xr = rankColumnsWeighted(Xa, &Wa, mr);
                Value yr = (corrXX && i == j) ? xr : rankColumnsWeighted(Yb, &Wa, mr);
                Value r1 = pearsonMatrixFull(xr, yr, &Wa, corrXX && (i == j), false, mr);
                cd[i + j * p1] = r1.elemAsDouble(0);
                if (pd) pd[i + j * p1] = kNaN;
            } else {
                Value r1, pv1;
                spearmanFull(Xa, Yb, corrXX && (i == j), tail, wantP, mr, r1, pv1);
                cd[i + j * p1] = r1.elemAsDouble(0);
                if (pd) pd[i + j * p1] = pv1.elemAsDouble(0);
            }
        }
    }
    if (corrXX) {
        for (keel::usize i = 0; i < p1; ++i)
            for (keel::usize j = 0; j < i; ++j) {
                cd[j + i * p1] = cd[i + j * p1];
                if (pd) pd[j + i * p1] = pd[i + j * p1];
            }
    }
}

keel::f64 corrKendallNormalP(CorrTail tail, keel::f64 tau, keel::usize n)
{
    return stem::stats::corr_kendall_normal_pval(toKeelTail(tail), tau, n);
}

Value corrPValueMatrix(const Value &r, const Value *nij, keel::usize n,
                       CorrType ct, CorrTail tail, bool corrXX,
                       keel::Allocator *mr)
{
    const keel::usize p = keel::as<keel::usize>(r.dims().dim(0));
    const keel::usize q = keel::as<keel::usize>(r.dims().dim(1));
    Value P = Value::matrix(p, q, ValueType::DOUBLE, mr);
    keel::f64 *pd = P.doubleDataMut();
    const keel::f64 *rd = r.doubleData();
    const keel::f64 *nd = nij ? nij->doubleData() : nullptr;
    for (keel::usize j = 0; j < q; ++j)
        for (keel::usize i = 0; i < p; ++i) {
            const keel::f64 rij = rd[i + j * p];
            if (corrXX && i == j) {
                pd[i + j * p] = keel::is_nan(rij) ? kNaN : 1.0;
                continue;
            }
            const keel::usize nn = nd ? keel::as<keel::usize>(nd[i + j * p]) : n;
            keel::f64 pv;
            if (ct == CorrType::Pearson)
                pv = corrPearsonTailP(tail, rij, nn, mr);
            else if (ct == CorrType::Kendall && nn <= 100) {
                const auto [lo, up] = corrKendallExactLU(rij, nn, mr);
                pv = rankTailFromLU(tail, lo, up);
            } else {
                pv = corrKendallNormalP(tail, rij, nn);
            }
            pd[i + j * p] = pv;
        }
    return P;
}

void corr_full_argcheck(const Value &x, const Value *Y)
{
    const keel::usize n = corrRowsOf(x);
    if (Y != nullptr && corrRowsOf(*Y) != n)
        throw Error(keel::format("corr: X and Y must have the same number of rows "
                                 "(X has {}, Y has {}).", n, corrRowsOf(*Y)),
                    0, 0, "corr", "", "numkit:corr:inputSizeMismatch");
}

} // namespace

CorrOut corr_full(const Value &x, const Value *Y, keel::ArrayRef<Value> nv,
                  bool wantP, keel::Allocator *mr)
{
    using namespace corr_detail;
    corr_full_argcheck(x, Y);
    const keel::usize n = corrRowsOf(x);
    const keel::usize p1 = corrColsOf(x);
    const bool corrXX = (Y == nullptr);
    const keel::usize p2 = corrXX ? p1 : corrColsOf(*Y);
    const bool anySingle = (x.type() == ValueType::SINGLE)
                           || (!corrXX && Y->type() == ValueType::SINGLE);
    const Value xD = asComputeDouble(x, mr);
    Value YDstore;
    const Value *YD = Y;
    if (!corrXX) {
        YDstore = asComputeDouble(*Y, mr);
        YD = &YDstore;
    }

    Value typeRaw, rowsRaw, tailRaw, wtsRaw;
    static constexpr keel::StringRef kNv[] = { "type", "rows", "tail", "weights" };
    argcheck::forEachNvPair(
        nv, 0, keel::ArrayRef<keel::StringRef>(kNv), "corr",
        "numkit:corr:badParamName", [&](keel::usize hit, const Value &v) {
            switch (hit) {
            case 0: typeRaw = v; break;
            case 1: rowsRaw = v; break;
            case 2: tailRaw = v; break;
            case 3: wtsRaw = v; break;
            default: break;
            }
        });

    bool weighted = false;
    Value wts;
    if (!wtsRaw.isEmpty()) {
        argcheck::requireClassSet(wtsRaw, kFloatReal, "corr", "Weights",
                                  argcheck::RejectionVoice{ "invalidWeight", "", "" });
        if (wtsRaw.dims().rows() != n || wtsRaw.dims().cols() != 1)
            throw Error(keel::format("corr: Weights must have size {}x1, "
                                     "but the received array is {}x{}.",
                                     n, wtsRaw.dims().rows(), wtsRaw.dims().cols()),
                        0, 0, "corr", "", "numkit:corr:incorrectSize");
        for (keel::usize k = 0; k < n; ++k) {
            const keel::f64 w = wtsRaw.elemAsDouble(k);
            if (!(w >= 0.0))
                throw Error(keel::format("corr: expected Weights to be nonnegative (got {} "
                                         "at position {}).", w, k + 1),
                            0, 0, "corr", "", "numkit:corr:expectedNonnegative");
        }
        weighted = true;
        wts = wtsRaw;
    }

    CorrRows rows = CorrRows::All;
    if (!rowsRaw.isEmpty()) {
        static constexpr keel::StringRef kRows[] = { "all", "complete", "pairwise" };
        const keel::i32 m = argcheck::matchStringChoice(
            rowsRaw, keel::ArrayRef<keel::StringRef>(kRows));
        if (m < 0) {
            keel::String rowsStr = rowsRaw.toString();
            throw Error(keel::format("corr: the Rows parameter value must be 'all', "
                                     "'complete', or 'pairwise', got '{}'.",
                                     rowsStr.as_ref()),
                        0, 0, "corr", "", "numkit:corr:unknownRows");
        }
        rows = keel::from_underlying<CorrRows>(m);
    }
    const Value *Yin = corrXX ? nullptr : YD;
    Value Xe, Ye, wEff;
    {
        Value Xo, Yo, Wo;
        if (rows == CorrRows::Complete) {
            dropCompleteRows(xD, Yin, weighted ? &wts : nullptr, mr, Xo,
                             Yin ? &Yo : nullptr, Wo);
        } else if (!weighted) {
            Xo = xD;
            if (Yin) Yo = *Yin;
        } else {
            keel::Array<keel::u8> keep(n, 1);
            for (keel::usize k = 0; k < n; ++k)
                if (rows == CorrRows::All
                        ? (wts.elemAsDouble(k) == 0.0)
                        : !(wts.elemAsDouble(k) > 0.0))
                    keep[k] = 0;
            gatherRows(xD, Yin, &wts, keep, mr, Xo, Yin ? &Yo : nullptr, Wo);
        }
        Xe = keel::move(Xo);
        if (Yin) Ye = keel::move(Yo);
        wEff = keel::move(Wo);
    }
    const bool wActive = weighted;
    const keel::usize nn = corrRowsOf(Xe);

    CorrOut out;
    if (nn < 2) {
        out.rho = nanMatrix(p1, p2, anySingle, mr);
        if (wantP) out.p = nanMatrix(p1, p2, anySingle, mr);
        return out;
    }

    CorrType ct = CorrType::Pearson;
    if (!typeRaw.isEmpty()) {
        static constexpr keel::StringRef kTypes[] = { "pearson", "kendall", "spearman" };
        const keel::i32 m = argcheck::matchStringChoice(
            typeRaw, keel::ArrayRef<keel::StringRef>(kTypes));
        if (m < 0) {
            keel::String typeStr = typeRaw.toString();
            throw Error(keel::format("corr: the Type parameter value must be 'Pearson', "
                                     "'Kendall', or 'Spearman', got '{}'.",
                                     typeStr.as_ref()),
                        0, 0, "corr", "", "numkit:corr:unknownType");
        }
        ct = keel::from_underlying<CorrType>(m);
    }
    CorrTail tail = CorrTail::Both;
    if (!tailRaw.isEmpty())
        tail = parseTailChoice(tailRaw, "corr");

    const bool complexData = xD.isComplex() || (!corrXX && YD->isComplex());
    if (complexData) {
        if (wantP)
            throw Error("corr: p-values cannot be computed for complex "
                        "inputs (request only rho, or pass real data).",
                        0, 0, "corr", "", "numkit:corr:pValComplexData");
        if (ct != CorrType::Pearson)
            throw Error("corr: rank correlation types cannot be computed "
                        "for complex inputs (use the Pearson type).",
                        0, 0, "corr", "", "numkit:corr:rankCorComplexData");
    }

    Value r;
    Value pmat;
    bool pDone = false;
    Value nijStore;
    const Value *nij = nullptr;
    if (rows == CorrRows::Pairwise) {
        if (ct == CorrType::Pearson) {
            auto pw = corrPairwisePearson(Xe, corrXX ? Xe : Ye,
                                          wActive ? &wEff : nullptr, corrXX,
                                          complexData, mr);
            r = keel::move(pw.coef);
            nijStore = keel::move(pw.nij);
            nij = &nijStore;
        } else if (ct == CorrType::Kendall) {
            auto pw = corrPairwiseKendall(Xe, corrXX ? Xe : Ye,
                                          wActive ? &wEff : nullptr, corrXX, mr);
            r = keel::move(pw.coef);
            nijStore = keel::move(pw.nij);
            nij = &nijStore;
        } else {
            corrPairwiseSpearman(Xe, corrXX ? Xe : Ye,
                                 wActive ? &wEff : nullptr, corrXX,
                                 tail, wantP, mr, r, pmat);
            pDone = wantP;
        }
    } else if (ct == CorrType::Spearman) {
        if (wActive) {
            Value xr = rankColumnsWeighted(Xe, &wEff, mr);
            Value yr = corrXX ? xr : rankColumnsWeighted(Ye, &wEff, mr);
            r = pearsonMatrixFull(xr, yr, &wEff, corrXX, false, mr);
        } else {
            spearmanFull(Xe, corrXX ? Xe : Ye, corrXX, tail, wantP, mr, r, pmat);
            pDone = wantP;
        }
    } else if (complexData) {
        r = pearsonMatrixFull(Xe, corrXX ? Xe : Ye, wActive ? &wEff : nullptr,
                              corrXX, true, mr);
    } else if (wActive) {
        if (ct == CorrType::Kendall)
            r = kendallMatrix(Xe, corrXX ? Xe : Ye, &wEff, mr);
        else
            r = pearsonMatrixFull(Xe, corrXX ? Xe : Ye, &wEff, corrXX, false, mr);
    } else {
        if (ct == CorrType::Kendall)
            r = kendallMatrix(Xe, corrXX ? Xe : Ye, nullptr, mr);
        else
            r = corrXX ? corr_xx(Xe, mr) : corr_xy(Xe, Ye, mr);
    }

    if (wantP && !pDone) {
        if (wActive)
            pmat = nanMatrix(p1, p2, anySingle, mr);
        else
            pmat = corrPValueMatrix(r, nij, nn, ct, tail, corrXX, mr);
    }
    out.rho = keel::move(r);
    out.p = keel::move(pmat);
    if (anySingle && !out.rho.isComplex()) out.rho = castToSingle(out.rho, mr);
    if (anySingle && !out.p.isEmpty() && !out.p.isComplex())
        out.p = castToSingle(out.p, mr);
    return out;
}

} // namespace numkit::stats
