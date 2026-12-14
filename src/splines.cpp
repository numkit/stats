// splines.cpp — B-spline knot utilities and piecewise-polynomial calculus.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/interp.h>
#include <stem/stats.h>

namespace numkit::stats {
namespace {

struct PPView {
    Value breaks;
    Value coefs;
    keel::usize L = 0u;
    keel::usize K = 0u;
    keel::usize d = 0u;
};

keel::String toLowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

PPView readPP(const Value &pp)
{
    if (!pp.hasField("form") || pp.field("form").toString() != "pp") {
        throw Error("fnder/fnint: only pp form supported",
                    0, 0, "fn", "", "numkit:fn:form");
    }
    PPView v;
    v.breaks = pp.field("breaks");
    v.coefs = pp.field("coefs");
    v.L = keel::as<keel::usize>(pp.field("pieces").toScalar());
    v.K = keel::as<keel::usize>(pp.field("order").toScalar());
    v.d = keel::as<keel::usize>(pp.field("dim").toScalar());
    return v;
}

Value buildPP(const Value &breaks, keel::ArrayRef<keel::f64> coefsCM,
              keel::usize cR, keel::usize cC, keel::usize L, keel::usize d,
              keel::Allocator *mr)
{
    Value bv = Value::matrix(1u, breaks.numel(), ValueType::DOUBLE, mr);
    if (breaks.numel() > 0u) {
        breaks.copyAsDouble(bv.doubleDataMut());
    }
    Value cv = Value::matrix(cR, cC, ValueType::DOUBLE, mr);
    if (cR * cC > 0u) {
        keel::mem_copy(cv.doubleDataMut(), coefsCM.data(), cR * cC * sizeof(keel::f64));
    }
    Value s = Value::structure(mr);
    s.field("form") = Value::fromString("pp", mr);
    s.field("breaks") = keel::move(bv);
    s.field("coefs") = keel::move(cv);
    s.field("pieces") = Value::scalar(keel::as<keel::f64>(L), mr);
    s.field("order") = Value::scalar(keel::as<keel::f64>(cC), mr);
    s.field("dim") = Value::scalar(keel::as<keel::f64>(d), mr);
    return s;
}

Value copyFieldValue(const Value &v, keel::Allocator *mr)
{
    if (v.isText()) {
        const keel::String sv = v.toString();
        return Value::fromString(sv.as_ref(), mr);
    }
    Value out = Value::forDims(v.dims(), ValueType::DOUBLE, mr);
    if (v.numel() > 0u) {
        v.copyAsDouble(out.doubleDataMut());
    }
    return out;
}

} // namespace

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
    const keel::ArrayRef<keel::f64> tv = knots.viewDouble(scratch);
    keel::discard(stem::interp::aveknt(tv, ki, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), m)));
    return out;
}

Value augknt(const Value &knots, const Value &k, const Value & /*mults*/, keel::Allocator *mr)
{
    const keel::i32 ki = argcheck::expectedInteger(
        argcheck::expectedReal(k, 2, "k", "augknt"), 2, "k", "augknt");
    const keel::usize n = knots.numel();
    if (ki < 1 || n == 0u) {
        throw Error("augknt: k must be >= 1 and knots non-empty",
                    0, 0, "augknt", "", "numkit:augknt:k");
    }
    const keel::usize outN = n + 2u * (keel::as<keel::usize>(ki) - 1u);
    Value out = Value::matrix(1u, outN, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> kv = knots.viewDouble(scratch);
    keel::discard(stem::interp::augknt(kv, ki, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), outN)));
    return out;
}

Value brk2knt(const Value &breaks, const Value &mults, keel::Allocator *mr)
{
    const keel::usize n = breaks.numel();
    if (mults.numel() != n) {
        throw Error("brk2knt: breaks and mults must have same length",
                    0, 0, "brk2knt", "", "numkit:brk2knt:size");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = breaks.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> mraw = mults.viewDouble(scratch);
    keel::Array<keel::usize> mv(n, scratch.allocator());
    if (!stem::stats::doubles_to_nonneg_usize(mraw, mv.as_mut_ref())) {
        throw Error("brk2knt: multiplicities must be non-negative",
                    0, 0, "brk2knt", "", "numkit:brk2knt:m");
    }
    auto knotsRes = stem::interp::brk2knt(bv, mv.as_ref(), scratch.allocator());
    if (!knotsRes.is_ok()) {
        return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    }
    return Value::fromRow<keel::f64>(knotsRes->as_ref(), mr);
}

void knt2brk(const Value &knots, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value bv, mv;
    if (knots.numel() == 0u) {
        bv = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        mv = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> kv = knots.viewDouble(scratch);
        const stem::interp::KnotBreaks kb = stem::interp::knt2brk(kv, scratch.allocator());
        const keel::usize k = kb.breaks.size();
        bv = Value::fromRow<keel::f64>(kb.breaks.as_ref(), mr);
        mv = Value::matrix(1u, k, ValueType::DOUBLE, mr);
        if (k > 0u) {
            stem::stats::usize_to_doubles(
                kb.mults.as_ref(), keel::MutArrayRef<keel::f64>(mv.doubleDataMut(), k));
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
    const keel::ArrayRef<keel::f64> bIn = breaks.viewDouble(scratch);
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

    Value bv = Value::fromRow<keel::f64>(bIn, mr);
    const keel::usize outR = effD * l;
    Value cv = Value::matrix(outR, effK, ValueType::DOUBLE, mr);
    if (outR * effK > 0u) {
        if (reshapeDbyLK) {
            const keel::ArrayRef<keel::f64> cIn = coefs.viewDouble(scratch);
            stem::stats::ppmak_repack_coefs(
                cIn, cR, cC, effD, l, keel::MutArrayRef<keel::f64>(cv.doubleDataMut(), outR * effK));
        } else {
            coefs.copyAsDouble(cv.doubleDataMut());
        }
    }

    Value s = Value::structure(mr);
    s.field("form") = Value::fromString("pp", mr);
    s.field("breaks") = keel::move(bv);
    s.field("coefs") = keel::move(cv);
    s.field("pieces") = Value::scalar(keel::as<keel::f64>(l), mr);
    s.field("order") = Value::scalar(keel::as<keel::f64>(effK), mr);
    s.field("dim") = Value::scalar(keel::as<keel::f64>(effD), mr);
    return s;
}

Value fnval(const Value &f, const Value &x, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    if (!f.hasField("form") || f.field("form").toString() != "pp") {
        throw Error("fnval: only pp form supported in this release",
                    0, 0, "fnval", "", "numkit:fnval:form");
    }
    const Value &breaks = f.field("breaks");
    const Value &coefs = f.field("coefs");
    const keel::usize l = keel::as<keel::usize>(f.field("pieces").toScalar());
    const keel::usize k = keel::as<keel::usize>(f.field("order").toScalar());
    const keel::usize d = keel::as<keel::usize>(f.field("dim").toScalar());
    const keel::usize cR = coefs.dims().rows();
    if (cR != d * l || coefs.dims().cols() != k || breaks.numel() != l + 1u) {
        throw Error("fnval: pp struct fields are inconsistent",
                    0, 0, "fnval", "", "numkit:fnval:struct");
    }

    const keel::usize nx = x.numel();
    Value out = (d == 1u)
        ? Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr)
        : Value::matrix(d, nx, ValueType::DOUBLE, mr);
    if (nx == 0u || cR == 0u || k == 0u || d == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = breaks.viewDouble(scratch);
    const keel::MatRef<keel::f64> cv = coefs.viewMatDouble(scratch);
    const keel::ArrayRef<keel::f64> qv = x.viewDouble(scratch);
    keel::discard(stem::interp::ppval_nd(
        bv, cv, d, qv,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), d * nx), d, nx)));
    return out;
}

Value fnder(const Value &f, const Value &dorder, keel::Allocator *mr)
{
    keel::i32 order = 1;
    if (!dorder.isUnset() && !dorder.isEmpty()) {
        order = keel::as<keel::i32>(argcheck::roundLength(dorder, 2, "order", "fnder"));
    }
    if (order < 0) {
        throw Error("fnder: order must be >= 0",
                    0, 0, "fnder", "", "numkit:fnder:order");
    }
    PPView v = readPP(f);
    const keel::usize cR = v.d * v.L;
    if (cR == 0u || v.K == 0u) {
        const keel::usize newK = stem::interp::pp_deriv_order(v.K, order);
        return buildPP(v.breaks, {}, cR, newK, v.L, v.d, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> cv = v.coefs.viewMatDouble(scratch);
    const auto res = stem::interp::pp_deriv(cv, order, scratch.allocator());
    if (!res.is_ok()) {
        const keel::usize newK = stem::interp::pp_deriv_order(v.K, order);
        keel::Array<keel::f64> zeros(cR * newK, 0.0, scratch.allocator());
        return buildPP(v.breaks, zeros.as_ref(), cR, newK, v.L, v.d, mr);
    }
    return buildPP(v.breaks, res->coefs.as_ref(), cR, res->order, v.L, v.d, mr);
}

Value fnint(const Value &f, const Value &val, keel::Allocator *mr)
{
    PPView v = readPP(f);
    const keel::usize cR = v.d * v.L;
    const keel::usize newK = v.K + 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = v.breaks.viewDouble(scratch);
    const keel::MatRef<keel::f64> cv = v.coefs.viewMatDouble(scratch);
    keel::Array<keel::f64> nc(cR * newK, 0.0, scratch.allocator());
    if (cR > 0u && v.K > 0u) {
        keel::discard(stem::interp::pp_integ(
            bv, cv, v.d, keel::MutMatRef<keel::f64>(nc.as_mut_ref(), cR, newK)));
        if (!val.isUnset() && !val.isEmpty() && val.isScalar()) {
            const keel::f64 c0 = val.toScalar();
            const keel::usize constColOffset = (newK - 1u) * cR;
            keel::MutArrayRef<keel::f64> constTerms(nc.data() + constColOffset, cR);
            keel::transform(constTerms.as_ref(),
                            [c0](keel::f64 t) { return t + c0; },
                            constTerms);
        }
    }
    return buildPP(v.breaks, nc.as_ref(), cR, newK, v.L, v.d, mr);
}

Value csapi(const Value &x, const Value &y, const Value &xx, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (y.numel() != n || n < 2u) {
        throw Error("csapi: x and y must be vectors of the same length >= 2",
                    0, 0, "csapi", "", "numkit:csapi:size");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    keel::Array<keel::usize> adjIdx(n - 1u, scratch.allocator());
    keel::iota(adjIdx.as_mut_ref(), keel::usize{0});
    if (keel::any_of(adjIdx.as_ref(), [&](keel::usize i) { return xv[i + 1u] == xv[i]; })) {
        throw Error("csapi: singular system (duplicate breaks?)",
                    0, 0, "csapi", "", "numkit:csapi:singular");
    }

    const keel::usize l = n - 1u;
    keel::Array<keel::f64> coefs(l * 4u, 0.0, scratch.allocator());
    if (!stem::interp::spline_pp_coefs(
            xv, yv, keel::MutMatRef<keel::f64>(coefs.as_mut_ref(), l, 4u),
            scratch.allocator()).is_ok()) {
        throw Error("csapi: singular system (duplicate breaks?)",
                    0, 0, "csapi", "", "numkit:csapi:singular");
    }

    Value bv = Value::fromRow<keel::f64>(xv, mr);
    Value pp = buildPP(bv, coefs.as_ref(), l, 4u, l, 1u, mr);
    if (!xx.isUnset()) {
        return fnval(pp, xx, {}, mr);
    }
    return pp;
}

Value fnbrk(const Value &f, const Value &part, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    if (!f.hasField("form")) {
        throw Error("fnbrk: input must be a spline struct",
                    0, 0, "fnbrk", "", "numkit:fnbrk:struct");
    }
    if (!part.isText()) {
        throw Error("fnbrk: numkit only supports the named-part form",
                    0, 0, "fnbrk", "", "numkit:fnbrk:type");
    }
    const keel::String p = toLowerAscii(part.toString().as_ref());
    if (p == "form")   return copyFieldValue(f.field("form"), mr);
    if (p == "breaks") return copyFieldValue(f.field("breaks"), mr);
    if (p == "coefs")  return copyFieldValue(f.field("coefs"), mr);
    if (p == "pieces" || p == "l") return Value::scalar(f.field("pieces").toScalar(), mr);
    if (p == "order" || p == "k")  return Value::scalar(f.field("order").toScalar(), mr);
    if (p == "dim" || p == "d")    return Value::scalar(f.field("dim").toScalar(), mr);
    return copyFieldValue(f.field("breaks"), mr);
}

Value fncmb(const Value &f1, const Value &c1, const Value &f2, const Value &c2, keel::Allocator *mr)
{
    const bool twoArg = (!f1.isUnset() && !c1.isUnset() && f2.isUnset() && c2.isUnset());
    const bool fourArg = (!f1.isUnset() && !c1.isUnset() && !f2.isUnset() && !c2.isUnset());
    if (!twoArg && !fourArg) {
        throw Error("fncmb: requires (pp, c) or (pp1, c1, pp2, c2)",
                    0, 0, "fncmb", "", "numkit:fncmb:nargin");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (twoArg) {
        const Value *ppPtr = nullptr;
        keel::f64 w = 0.0;
        if (f1.isStruct() && !c1.isStruct()) {
            ppPtr = &f1;
            w = c1.toScalar();
        } else if (!f1.isStruct() && c1.isStruct()) {
            ppPtr = &c1;
            w = f1.toScalar();
        } else {
            throw Error("fncmb: 2-arg form requires (pp, scalar) or (scalar, pp)",
                        0, 0, "fncmb", "", "numkit:fncmb:nargin");
        }
        PPView v1 = readPP(*ppPtr);
        const keel::usize cR = v1.coefs.dims().rows();
        const keel::usize cC = v1.coefs.dims().cols();
        const keel::ArrayRef<keel::f64> c1v = v1.coefs.viewDouble(scratch);
        keel::Array<keel::f64> nc(cR * cC, 0.0, scratch.allocator());
        stem::stats::linear_combine_f64(c1v, w, {}, 0.0, nc.as_mut_ref());
        return buildPP(v1.breaks, nc.as_ref(), cR, cC, v1.L, v1.d, mr);
    }

    const keel::f64 s1 = c1.toScalar();
    const keel::f64 s2 = c2.toScalar();
    PPView v1 = readPP(f1);
    PPView v2 = readPP(f2);
    if (v2.L != v1.L || v2.K != v1.K || v2.d != v1.d) {
        throw Error("fncmb: pp1 and pp2 must share pieces / order / dim",
                    0, 0, "fncmb", "", "numkit:fncmb:shape");
    }
    if (v1.breaks.numel() != v2.breaks.numel()) {
        throw Error("fncmb: pp1 and pp2 must have same breaks",
                    0, 0, "fncmb", "", "numkit:fncmb:breaks");
    }
    const keel::ArrayRef<keel::f64> b1v = v1.breaks.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> b2v = v2.breaks.viewDouble(scratch);
    if (!stem::stats::fncmb_breaks_equal(b1v, b2v, 0.0)) {
        throw Error("fncmb: pp1 and pp2 must have same breaks",
                    0, 0, "fncmb", "", "numkit:fncmb:breaks");
    }
    const keel::usize cR = v1.coefs.dims().rows();
    const keel::usize cC = v1.coefs.dims().cols();
    const keel::ArrayRef<keel::f64> c1v = v1.coefs.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> c2v = v2.coefs.viewDouble(scratch);
    keel::Array<keel::f64> nc(cR * cC, 0.0, scratch.allocator());
    stem::stats::linear_combine_f64(c1v, s1, c2v, s2, nc.as_mut_ref());
    return buildPP(v1.breaks, nc.as_ref(), cR, cC, v1.L, v1.d, mr);
}

} // namespace numkit::stats
