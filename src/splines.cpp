// splines.cpp — B-spline knot utilities and spline constructors (`aveknt`, `augknt`, `brk2knt`, `knt2brk`, `ppmak`, `csapi`, `csaps`).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/interp.h>
#include <stem/stats.h>

#include "stats_internal.hpp"

namespace numkit::stats {
namespace detail {

Value buildPp1D(keel::ArrayRef<keel::f64> breaks,
                keel::ArrayRef<keel::f64> coefsCM,
                keel::usize L, keel::usize K, keel::usize d,
                keel::Allocator *mr)
{
    const keel::usize cR = d * L;
    Value bv = fromRow<keel::f64>(breaks, mr);
    Value cv = Value::matrix(cR, K, ValueType::DOUBLE, mr);
    if (cR * K > 0u && !coefsCM.empty()) {
        keel::mem_copy(cv.dataMut<keel::f64>(), coefsCM.data(), cR * K * sizeof(keel::f64));
    }
    Value s = structs::create(mr);
    structs::fieldMut(s, "form") = Value::fromString("pp", mr);
    structs::fieldMut(s, "breaks") = keel::move(bv);
    structs::fieldMut(s, "coefs") = keel::move(cv);
    structs::fieldMut(s, "pieces") = Value::scalar(keel::as<keel::f64>(L), mr);
    structs::fieldMut(s, "order") = Value::scalar(keel::as<keel::f64>(K), mr);
    structs::fieldMut(s, "dim") = Value::scalar(keel::as<keel::f64>(d), mr);
    return s;
}

Value buildPp2D(const Value &b1, const Value &b2,
                keel::ArrayRef<keel::f64> coefs4D,
                keel::usize L1, keel::usize k1,
                keel::usize L2, keel::usize k2,
                keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value b1v = fromRow<keel::f64>(coerce::viewDouble(b1, scratch), mr);
    Value b2v = fromRow<keel::f64>(coerce::viewDouble(b2, scratch), mr);
    Value breaksCell = cells::create(1u, 2u, mr);
    cells::atMut(breaksCell, 0) = keel::move(b1v);
    cells::atMut(breaksCell, 1) = keel::move(b2v);

    const keel::usize dims4[4] = {L1, k1, L2, k2};
    Value cv = Value::forDims(Dims(dims4, 4), ValueType::DOUBLE, mr);
    const keel::usize total = L1 * k1 * L2 * k2;
    if (total > 0u && !coefs4D.empty()) {
        keel::mem_copy(cv.dataMut<keel::f64>(), coefs4D.data(), total * sizeof(keel::f64));
    }

    Value pieces = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    pieces.dataMut<keel::f64>()[0] = keel::as<keel::f64>(L1);
    pieces.dataMut<keel::f64>()[1] = keel::as<keel::f64>(L2);
    Value order = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    order.dataMut<keel::f64>()[0] = keel::as<keel::f64>(k1);
    order.dataMut<keel::f64>()[1] = keel::as<keel::f64>(k2);

    Value s = structs::create(mr);
    structs::fieldMut(s, "form") = Value::fromString("pp", mr);
    structs::fieldMut(s, "breaks") = keel::move(breaksCell);
    structs::fieldMut(s, "coefs") = keel::move(cv);
    structs::fieldMut(s, "pieces") = keel::move(pieces);
    structs::fieldMut(s, "order") = keel::move(order);
    structs::fieldMut(s, "dim") = Value::scalar(1.0, mr);
    return s;
}

} // namespace detail

Value aveknt(const Value &knots, const Value &k, keel::Allocator *mr)
{
    const keel::i32 ki = argcheck::expectedInteger(
        argcheck::expectedReal(k, 2, "k", "aveknt"), 2, "k", "aveknt");
    const keel::usize n = knots.numel();
    if (ki < 2 || keel::as<keel::usize>(ki) > n) {
        throw Error("aveknt: order k must satisfy 2 <= k <= length(t)",
                    0, 0, "aveknt", "", "numkit:aveknt:k");
    }
    const keel::usize m = n - keel::as<keel::usize>(ki);
    Value out = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    if (m == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> tv = coerce::viewDouble(knots, scratch);
    keel::discard(stem::interp::aveknt(tv, ki, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), m)));
    return out;
}

void augknt(const Value &knots, const Value &k, const Value &mults,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 ki = argcheck::expectedInteger(
        argcheck::expectedReal(k, 2, "k", "augknt"), 2, "k", "augknt");
    const keel::usize n = knots.numel();
    if (ki < 1 || n < 2u) {
        throw Error("augknt: k must be >= 1 and knots must have at least 2 entries",
                    0, 0, "augknt", "", "numkit:augknt:k");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> kv = coerce::viewDouble(knots, scratch);
    const bool hasMults = (!mults.isUnset() && !mults.isEmpty());
    keel::Array<keel::usize> multsU(hasMults ? mults.numel() : 0u, scratch.allocator());
    if (hasMults) {
        const keel::ArrayRef<keel::f64> mRaw = coerce::viewDouble(mults, scratch);
        if (!stem::stats::doubles_to_nonneg_usize(mRaw, multsU.as_mut_ref())) {
            throw Error("augknt: multiplicities must be non-negative",
                        0, 0, "augknt", "", "numkit:augknt:mults");
        }
    }

    auto res = stem::interp::augknt_ex(
        kv, ki, multsU.as_ref(), hasMults, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("augknt: invalid knot sequence or multiplicities",
                    0, 0, "augknt", "", "numkit:augknt:mults");
    }

    outs[0] = fromRow<keel::f64>(res->knots.as_ref(), mr);
    if (outs.size() > 1u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(res->addl), mr);
    }
}

Value augknt(const Value &knots, const Value &k, const Value &mults, keel::Allocator *mr)
{
    Value out;
    augknt(knots, k, mults, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value brk2knt(const Value &breaks, const Value &mults, keel::Allocator *mr)
{
    const keel::usize n = breaks.numel();
    if (mults.numel() != n && mults.numel() != 1u) {
        throw Error("brk2knt: breaks and mults must have same length",
                    0, 0, "brk2knt", "", "numkit:brk2knt:size");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(breaks, scratch);
    const keel::ArrayRef<keel::f64> mraw = coerce::viewDouble(mults, scratch);
    keel::Array<keel::usize> mv(n, scratch.allocator());
    if (mults.numel() == n) {
        if (!stem::stats::doubles_to_nonneg_usize(mraw, mv.as_mut_ref())) {
            throw Error("brk2knt: multiplicities must be non-negative",
                        0, 0, "brk2knt", "", "numkit:brk2knt:m");
        }
    } else {
        keel::usize m0 = 0u;
        if (!stem::stats::doubles_to_nonneg_usize(mraw, keel::MutArrayRef<keel::usize>(&m0, 1u))) {
            throw Error("brk2knt: multiplicities must be non-negative",
                        0, 0, "brk2knt", "", "numkit:brk2knt:m");
        }
        keel::fill_n(mv.data(), n, m0);
    }
    auto knotsRes = stem::interp::brk2knt(bv, mv.as_ref(), scratch.allocator());
    if (!knotsRes.is_ok()) {
        return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    }
    return fromRow<keel::f64>(knotsRes->as_ref(), mr);
}

void knt2brk(const Value &knots, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value bv, mv;
    if (knots.numel() == 0u) {
        bv = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        mv = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> kv = coerce::viewDouble(knots, scratch);
        const stem::interp::KnotBreaks kb = stem::interp::knt2brk(kv, scratch.allocator());
        const keel::usize k = kb.breaks.size();
        bv = fromRow<keel::f64>(kb.breaks.as_ref(), mr);
        mv = Value::matrix(1u, k, ValueType::DOUBLE, mr);
        if (k > 0u) {
            stem::stats::usize_to_doubles(
                kb.mults.as_ref(), keel::MutArrayRef<keel::f64>(mv.dataMut<keel::f64>(), k));
        }
    }
    if (!outs.empty()) outs[0] = keel::move(bv);
    if (outs.size() > 1u) outs[1] = keel::move(mv);
}

Value knt2brk(const Value &knots, keel::Allocator *mr)
{
    Value out;
    knt2brk(knots, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value ppmak(const Value &breaks, const Value &coefs, const Value &d, keel::Allocator *mr)
{
    keel::i32 di = 1;
    if (!d.isUnset() && !d.isEmpty()) {
        di = argcheck::expectedInteger(
            argcheck::expectedReal(d, 3, "d", "ppmak"), 3, "d", "ppmak");
    }
    const keel::usize l1 = breaks.numel();
    if (l1 < 2u) {
        throw Error("ppmak: breaks must have at least 2 entries",
                    0, 0, "ppmak", "", "numkit:ppmak:breaks");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bIn = coerce::viewDouble(breaks, scratch);
    if (!stem::stats::is_strictly_increasing(bIn)) {
        throw Error("ppmak: the breaks sequence must be strictly increasing",
                    0, 0, "ppmak", "", "numkit:ppmak:breaks");
    }

    const keel::usize l = l1 - 1u;
    const keel::usize cR = coefs.dims().rows();
    const keel::usize cC = coefs.dims().cols();
    if (di < 1) di = 1;
    keel::usize effD = keel::as<keel::usize>(di);
    keel::usize effK = cC;
    bool reshapeDbyLK = false;
    if (cR != effD * l) {
        if (cR >= 1u && cC >= l && (cC % l) == 0u && (di == 1 || cR == effD)) {
            effD = cR;
            effK = cC / l;
            reshapeDbyLK = true;
        } else {
            throw Error("ppmak: coefs must be d*L x K (rows = dim*pieces)",
                        0, 0, "ppmak", "", "numkit:ppmak:coefs");
        }
    }

    const keel::usize outR = effD * l;
    keel::Array<keel::f64> cv(outR * effK, 0.0, scratch.allocator());
    if (outR * effK > 0u) {
        if (reshapeDbyLK) {
            const keel::ArrayRef<keel::f64> cIn = coerce::viewDouble(coefs, scratch);
            stem::stats::ppmak_repack_coefs(cIn, cR, cC, effD, l, cv.as_mut_ref());
        } else {
            coerce::copyAsDouble(coefs, cv.data());
        }
    }
    return detail::buildPp1D(bIn, cv.as_ref(), l, effK, effD, mr);
}

Value csapi(const Value &x, const Value &y, const Value &xx, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isCell()) {
        if (x.numel() != 2u || y.isCell() || y.dims().ndim() != 2u) {
            throw Error("csapi: x and y must be vectors of the same length >= 2",
                        0, 0, "csapi", "", "numkit:csapi:size");
        }
        const Value &g1 = cells::at(x, 0);
        const Value &g2 = cells::at(x, 1);
        const keel::usize n1 = g1.numel();
        const keel::usize n2 = g2.numel();
        if (n1 < 2u || n2 < 2u || y.dims().rows() != n1 || y.dims().cols() != n2) {
            throw Error("csapi: gridded y dimensions must match grid vectors",
                        0, 0, "csapi", "", "numkit:csapi:size");
        }
        const keel::usize l1 = n1 - 1u;
        const keel::usize l2 = n2 - 1u;
        keel::Array<keel::f64> coefs(l1 * 4u * l2 * 4u, 0.0, scratch.allocator());
        if (!stem::interp::csapi_2d(
                coerce::viewDouble(g1, scratch), coerce::viewDouble(g2, scratch), coerce::viewMatDouble(y, scratch),
                coefs.as_mut_ref(), scratch.allocator()).is_ok()) {
            throw Error("csapi: singular system (duplicate breaks?)",
                        0, 0, "csapi", "", "numkit:csapi:singular");
        }
        Value pp = detail::buildPp2D(g1, g2, coefs.as_ref(), l1, 4u, l2, 4u, mr);
        if (!xx.isUnset()) return fnval(pp, xx, {}, mr);
        return pp;
    }

    const keel::usize n = x.numel();
    if (n < 2u) {
        throw Error("csapi: x and y must be vectors of the same length >= 2",
                    0, 0, "csapi", "", "numkit:csapi:size");
    }
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::usize l = n - 1u;

    Value pp;
    if (y.dims().isVector() && y.numel() == n) {
        const keel::ArrayRef<keel::f64> yv = coerce::viewDouble(y, scratch);
        keel::Array<keel::f64> coefs(l * 4u, 0.0, scratch.allocator());
        if (!stem::interp::spline_pp_coefs(
                xv, yv, keel::MutMatRef<keel::f64>(coefs.as_mut_ref(), l, 4u),
                scratch.allocator()).is_ok()) {
            throw Error("csapi: singular system (duplicate breaks?)",
                        0, 0, "csapi", "", "numkit:csapi:singular");
        }
        pp = detail::buildPp1D(xv, coefs.as_ref(), l, 4u, 1u, mr);
    } else if (y.dims().ndim() == 2u && y.dims().cols() == n && y.dims().rows() >= 1u) {
        const keel::usize d = y.dims().rows();
        keel::Array<keel::f64> coefs(d * l * 4u, 0.0, scratch.allocator());
        if (!stem::interp::csapi_1d_nd(
                xv, coerce::viewMatDouble(y, scratch),
                keel::MutMatRef<keel::f64>(coefs.as_mut_ref(), d * l, 4u),
                scratch.allocator()).is_ok()) {
            throw Error("csapi: singular system (duplicate breaks?)",
                        0, 0, "csapi", "", "numkit:csapi:singular");
        }
        pp = detail::buildPp1D(xv, coefs.as_ref(), l, 4u, d, mr);
    } else {
        throw Error("csapi: x and y must be vectors of the same length >= 2",
                    0, 0, "csapi", "", "numkit:csapi:size");
    }

    if (!xx.isUnset()) {
        return fnval(pp, xx, {}, mr);
    }
    return pp;
}

void csaps(const Value &x, const Value &y, const Value &p, const Value &xx, const Value &w,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n < 2u || y.numel() != n) {
        throw Error("csaps: x and y must be vectors of the same length >= 2",
                    0, 0, "csaps", "", "numkit:csaps:size");
    }
    const keel::f64 pIn = (!p.isUnset() && !p.isEmpty()) ? p.toScalar() : keel::kNaN;
    const bool hasW = (!w.isUnset() && !w.isEmpty());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::ArrayRef<keel::f64> yv = coerce::viewDouble(y, scratch);
    const keel::ArrayRef<keel::f64> wv = hasW ? coerce::viewDouble(w, scratch) : keel::ArrayRef<keel::f64>{};

    const keel::usize l = n - 1u;
    keel::Array<keel::f64> coefs(l * 4u, 0.0, scratch.allocator());
    keel::f64 usedP = 1.0;
    if (!stem::interp::csaps_pp_coefs(
            xv, yv, pIn, wv,
            keel::MutMatRef<keel::f64>(coefs.as_mut_ref(), l, 4u),
            &usedP, scratch.allocator()).is_ok()) {
        throw Error("csaps: invalid arguments or singular smoothing system",
                    0, 0, "csaps", "", "numkit:csaps:arg");
    }

    Value pp = detail::buildPp1D(xv, coefs.as_ref(), l, 4u, 1u, mr);
    outs[0] = (!xx.isUnset() && !xx.isEmpty()) ? fnval(pp, xx, {}, mr) : keel::move(pp);
    if (outs.size() > 1u) {
        outs[1] = Value::scalar(usedP, mr);
    }
}

Value csaps(const Value &x, const Value &y, const Value &p, const Value &xx, const Value &w,
            keel::Allocator *mr)
{
    Value out;
    csaps(x, y, p, xx, w, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
