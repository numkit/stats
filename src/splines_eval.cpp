// splines_eval.cpp — Piecewise-polynomial calculus and query helpers (`fnval`, `fnder`, `fnint`, `fnbrk`, `fncmb`).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/interp.h>
#include <stem/stats.h>

#include "stats_internal.hpp"

namespace numkit::stats {
namespace {

struct PPView {
    Value breaks;
    Value coefs;
    keel::usize L = 0u;
    keel::usize K = 0u;
    keel::usize d = 0u;
};

[[nodiscard]] keel::String toLowerAscii(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

[[nodiscard]] PPView readPP(const Value &pp, keel::StringRef fn)
{
    if (!pp.isStruct() || !structs::hasField(pp, "form") || structs::field(pp, "form").toString() != "pp") {
        throw Error("only pp form supported", 0, 0, fn, "", "numkit:fn:form");
    }
    PPView v;
    v.breaks = structs::field(pp, "breaks");
    v.coefs = structs::field(pp, "coefs");
    v.L = keel::as<keel::usize>(structs::field(pp, "pieces").toScalar());
    v.K = keel::as<keel::usize>(structs::field(pp, "order").toScalar());
    v.d = keel::as<keel::usize>(structs::field(pp, "dim").toScalar());
    return v;
}

[[nodiscard]] Value copyFieldValue(const Value &v, keel::Allocator *mr)
{
    if (v.isText()) {
        const keel::String sv = v.toString();
        return Value::fromString(sv.as_ref(), mr);
    }
    if (v.isCell()) {
        Value out = cells::create(v.dims().rows(), v.dims().cols(), mr);
        detail::eachIndex(v.numel(), mr, [&](keel::usize i) {
            cells::atMut(out, i) = copyFieldValue(cells::at(v, i), mr);
        });
        return out;
    }
    Value out = Value::forDims(v.dims(), ValueType::DOUBLE, mr);
    if (v.numel() > 0u) {
        coerce::copyAsDouble(v, out.dataMut<keel::f64>());
    }
    return out;
}

[[nodiscard]] Value buildPpFromRestrict(const stem::interp::PpRestrictResult &r,
                                        keel::usize d, keel::Allocator *mr)
{
    return detail::buildPp1D(r.breaks.as_ref(), r.coefs.as_ref(), r.pieces, r.order, d, mr);
}

[[nodiscard]] Value extractNamedPart(const Value &f, keel::StringRef rawPart, keel::Allocator *mr)
{
    const keel::String p = toLowerAscii(rawPart);
    if (p.empty()) {
        throw Error("fnbrk: empty part name", 0, 0, "fnbrk", "", "numkit:fnbrk:part");
    }
    const char c0 = p.as_ref()[0];
    switch (c0) {
    case 'f': return copyFieldValue(structs::field(f, "form"), mr);
    case 'b': return copyFieldValue(structs::field(f, "breaks"), mr);
    case 'c': return copyFieldValue(structs::field(f, "coefs"), mr);
    case 'p':
    case 'l': return copyFieldValue(structs::field(f, "pieces"), mr);
    case 'o':
    case 'k': return copyFieldValue(structs::field(f, "order"), mr);
    case 'd': return copyFieldValue(structs::field(f, "dim"), mr);
    case 'i': {
        const Value &br = structs::field(f, "breaks");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (br.isCell()) {
            const keel::usize d = br.numel();
            Value iv = Value::matrix(d, 2u, ValueType::DOUBLE, mr);
            keel::f64 *dst = iv.dataMut<keel::f64>();
            detail::eachIndex(d, scratch.allocator(), [&](keel::usize i) {
                const keel::ArrayRef<keel::f64> bi = coerce::viewDouble(cells::at(br, i), scratch);
                dst[i] = bi[0];
                dst[i + d] = bi[bi.size() - 1u];
            });
            return iv;
        }
        const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(br, scratch);
        Value iv = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        iv.dataMut<keel::f64>()[0] = bv[0];
        iv.dataMut<keel::f64>()[1] = bv[bv.size() - 1u];
        return iv;
    }
    default:
        throw Error("fnbrk: unknown part selector", 0, 0, "fnbrk", "", "numkit:fnbrk:part");
    }
}

[[nodiscard]] bool parseLeftLimit(keel::ArrayRef<Value> opts)
{
    if (opts.empty()) return false;
    if (!opts[0].isText()) {
        throw Error("fnval: limit option must be text", 0, 0, "fnval", "", "numkit:fnval:arg");
    }
    const keel::String s = toLowerAscii(opts[0].toString().as_ref());
    if (s.empty()) return false;
    const char c0 = s.as_ref()[0];
    if (c0 == 'l') return true;
    if (c0 == 'r') return false;
    throw Error("fnval: invalid limit option", 0, 0, "fnval", "", "numkit:fnval:arg");
}

} // namespace

Value fnval(const Value &f, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *ppPtr = &f;
    const Value *xqPtr = &x;
    if (!(f.isStruct() && structs::hasField(f, "form")) && (x.isStruct() && structs::hasField(x, "form"))) {
        ppPtr = &x;
        xqPtr = &f;
    }
    if (!ppPtr->isStruct() || !structs::hasField(*ppPtr, "form") || structs::field(*ppPtr, "form").toString() != "pp") {
        throw Error("fnval: only pp form supported in this release",
                    0, 0, "fnval", "", "numkit:fnval:form");
    }
    const bool leftLimit = parseLeftLimit(opts);
    const Value &breaks = structs::field(*ppPtr, "breaks");
    const Value &coefs = structs::field(*ppPtr, "coefs");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (breaks.isCell()) {
        if (breaks.numel() != 2u) {
            throw Error("fnval: only 1D and 2D gridded pp supported",
                        0, 0, "fnval", "", "numkit:fnval:struct");
        }
        const Value &b1 = cells::at(breaks, 0);
        const Value &b2 = cells::at(breaks, 1);
        const Value &piecesV = structs::field(*ppPtr, "pieces");
        const Value &orderV = structs::field(*ppPtr, "order");
        const keel::ArrayRef<keel::f64> pv = coerce::viewDouble(piecesV, scratch);
        const keel::ArrayRef<keel::f64> ov = coerce::viewDouble(orderV, scratch);
        const keel::usize l1 = keel::as<keel::usize>(pv[0]);
        const keel::usize l2 = keel::as<keel::usize>(pv[1]);
        const keel::usize k1 = keel::as<keel::usize>(ov[0]);
        const keel::usize k2 = keel::as<keel::usize>(ov[1]);
        if (b1.numel() != l1 + 1u || b2.numel() != l2 + 1u || coefs.numel() != l1 * k1 * l2 * k2) {
            throw Error("fnval: 2D pp struct fields are inconsistent",
                        0, 0, "fnval", "", "numkit:fnval:struct");
        }
        const keel::ArrayRef<keel::f64> b1v = coerce::viewDouble(b1, scratch);
        const keel::ArrayRef<keel::f64> b2v = coerce::viewDouble(b2, scratch);
        const keel::ArrayRef<keel::f64> cv = coerce::viewDouble(coefs, scratch);

        if (xqPtr->isCell()) {
            if (xqPtr->numel() != 2u) {
                throw Error("fnval: 2D grid query must contain 2 coordinate vectors",
                            0, 0, "fnval", "", "numkit:fnval:arg");
            }
            const keel::ArrayRef<keel::f64> q1 = coerce::viewDouble(cells::at(*xqPtr, 0), scratch);
            const keel::ArrayRef<keel::f64> q2 = coerce::viewDouble(cells::at(*xqPtr, 1), scratch);
            Value out = Value::matrix(q1.size(), q2.size(), ValueType::DOUBLE, mr);
            if (!stem::interp::ppval_2d_grid(
                    b1v, b2v, cv, k1, k2, q1, q2, leftLimit, leftLimit,
                    keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), q1.size() * q2.size()),
                                               q1.size(), q2.size())).is_ok()) {
                throw Error("fnval: 2D grid evaluation failed", 0, 0, "fnval", "", "numkit:fnval:struct");
            }
            return out;
        }

        if (xqPtr->dims().ndim() != 2u || xqPtr->dims().rows() != 2u) {
            throw Error("fnval: scattered 2D query points must have 2 rows",
                        0, 0, "fnval", "", "numkit:fnval:arg");
        }
        const keel::usize npts = xqPtr->dims().cols();
        const keel::MatRef<keel::f64> xm = coerce::viewMatDouble(*xqPtr, scratch);
        keel::Array<keel::f64> q1(npts, scratch.allocator());
        keel::Array<keel::f64> q2(npts, scratch.allocator());
        detail::eachIndex(npts, scratch.allocator(), [&](keel::usize p) {
            q1[p] = xm(0u, p);
            q2[p] = xm(1u, p);
        });
        Value out = Value::matrix(1u, npts, ValueType::DOUBLE, mr);
        if (!stem::interp::ppval_2d_pts(
                b1v, b2v, cv, k1, k2, q1.as_ref(), q2.as_ref(), leftLimit, leftLimit,
                keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), npts)).is_ok()) {
            throw Error("fnval: 2D point evaluation failed", 0, 0, "fnval", "", "numkit:fnval:struct");
        }
        return out;
    }

    const keel::usize l = keel::as<keel::usize>(structs::field(*ppPtr, "pieces").toScalar());
    const keel::usize k = keel::as<keel::usize>(structs::field(*ppPtr, "order").toScalar());
    const keel::usize d = keel::as<keel::usize>(structs::field(*ppPtr, "dim").toScalar());
    const keel::usize cR = coefs.dims().rows();
    if (cR != d * l || coefs.dims().cols() != k || breaks.numel() != l + 1u) {
        throw Error("fnval: pp struct fields are inconsistent",
                    0, 0, "fnval", "", "numkit:fnval:struct");
    }

    const keel::usize nx = xqPtr->numel();
    Value out = (d == 1u)
        ? Value::matrix(xqPtr->dims().rows(), xqPtr->dims().cols(), ValueType::DOUBLE, mr)
        : Value::matrix(d, nx, ValueType::DOUBLE, mr);
    if (nx == 0u || cR == 0u || k == 0u || d == 0u) return out;

    const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(breaks, scratch);
    const keel::MatRef<keel::f64> cv = coerce::viewMatDouble(coefs, scratch);
    const keel::ArrayRef<keel::f64> qv = coerce::viewDouble(*xqPtr, scratch);
    keel::discard(stem::interp::ppval_nd_ex(
        bv, cv, d, qv, leftLimit,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), d * nx), d, nx)));
    return out;
}

Value fnder(const Value &f, const Value &dorder, keel::Allocator *mr)
{
    if (!f.isStruct() || !structs::hasField(f, "form") || structs::field(f, "form").toString() != "pp") {
        throw Error("fnder/fnint: only pp form supported",
                    0, 0, "fnder", "", "numkit:fn:form");
    }
    const Value &breaks = structs::field(f, "breaks");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (breaks.isCell()) {
        if (breaks.numel() != 2u) {
            throw Error("fnder: only 1D and 2D pp supported", 0, 0, "fnder", "", "numkit:fnder:struct");
        }
        keel::i32 d1 = 1;
        keel::i32 d2 = 1;
        if (!dorder.isUnset() && !dorder.isEmpty()) {
            if (dorder.numel() != 2u) {
                throw Error("fnder: 2D dorder must have 2 entries", 0, 0, "fnder", "", "numkit:fnder:order");
            }
            const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(dorder, scratch);
            if (!keel::is_finite(dv[0]) || !keel::is_finite(dv[1]) ||
                keel::floor(dv[0]) != dv[0] || keel::floor(dv[1]) != dv[1]) {
                throw Error("fnder: derivative orders must be finite integers",
                            0, 0, "fnder", "", "numkit:fnder:order");
            }
            d1 = keel::as<keel::i32>(dv[0]);
            d2 = keel::as<keel::i32>(dv[1]);
        }
        if (d1 < 0 || d2 < 0) {
            throw Error("fnder: order must be >= 0", 0, 0, "fnder", "", "numkit:fnder:order");
        }
        const keel::ArrayRef<keel::f64> pv = coerce::viewDouble(structs::field(f, "pieces"), scratch);
        const keel::ArrayRef<keel::f64> ov = coerce::viewDouble(structs::field(f, "order"), scratch);
        const keel::usize l1 = keel::as<keel::usize>(pv[0]);
        const keel::usize l2 = keel::as<keel::usize>(pv[1]);
        const keel::usize k1 = keel::as<keel::usize>(ov[0]);
        const keel::usize k2 = keel::as<keel::usize>(ov[1]);
        const keel::usize nk1 = stem::interp::pp_deriv_order(k1, d1);
        const keel::usize nk2 = stem::interp::pp_deriv_order(k2, d2);
        keel::Array<keel::f64> outCoefs(l1 * nk1 * l2 * nk2, 0.0, scratch.allocator());
        keel::discard(stem::interp::pp_deriv_2d(
            coerce::viewDouble(structs::field(f, "coefs"), scratch), l1, k1, l2, k2, d1, d2, outCoefs.as_mut_ref()));
        return detail::buildPp2D(cells::at(breaks, 0), cells::at(breaks, 1),
                                 outCoefs.as_ref(), l1, nk1, l2, nk2, mr);
    }

    keel::i32 order = 1;
    if (!dorder.isUnset() && !dorder.isEmpty()) {
        order = keel::as<keel::i32>(argcheck::roundLength(dorder, 2, "order", "fnder"));
    }
    if (order < 0) {
        throw Error("fnder: order must be >= 0", 0, 0, "fnder", "", "numkit:fnder:order");
    }
    PPView v = readPP(f, "fnder");
    const keel::usize cR = v.d * v.L;
    const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(v.breaks, scratch);
    if (cR == 0u || v.K == 0u) {
        const keel::usize newK = stem::interp::pp_deriv_order(v.K, order);
        return detail::buildPp1D(bv, {}, v.L, newK, v.d, mr);
    }
    const keel::MatRef<keel::f64> cv = coerce::viewMatDouble(v.coefs, scratch);
    const auto res = stem::interp::pp_deriv(cv, order, scratch.allocator());
    if (!res.is_ok()) {
        const keel::usize newK = stem::interp::pp_deriv_order(v.K, order);
        keel::Array<keel::f64> zeros(cR * newK, 0.0, scratch.allocator());
        return detail::buildPp1D(bv, zeros.as_ref(), v.L, newK, v.d, mr);
    }
    return detail::buildPp1D(bv, res->coefs.as_ref(), v.L, res->order, v.d, mr);
}

Value fnint(const Value &f, const Value &val, keel::Allocator *mr)
{
    PPView v = readPP(f, "fnint");
    const keel::usize cR = v.d * v.L;
    const keel::usize newK = v.K + 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(v.breaks, scratch);
    const keel::MatRef<keel::f64> cv = coerce::viewMatDouble(v.coefs, scratch);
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
    return detail::buildPp1D(bv, nc.as_ref(), v.L, newK, v.d, mr);
}

void fnbrk(const Value &f, const Value &part, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!f.isStruct() || !structs::hasField(f, "form")) {
        throw Error("fnbrk: input must be a spline struct",
                    0, 0, "fnbrk", "", "numkit:fnbrk:struct");
    }
    if (part.isUnset()) {
        static constexpr keel::StringRef kParts[5] = {"breaks", "coefs", "pieces", "order", "dim"};
        if (outs.size() > 5u) {
            throw Error("fnbrk: too many outputs requested", 0, 0, "fnbrk", "", "numkit:fnbrk:nout");
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        detail::eachIndex(outs.size(), scratch.allocator(), [&](keel::usize i) {
            outs[i] = extractNamedPart(f, kParts[i], mr);
        });
        return;
    }

    if (!part.isText()) {
        if (!part.isNumeric() || !opts.empty() || structs::field(f, "breaks").isCell()) {
            throw Error("fnbrk: unsupported piece/interval selection",
                        0, 0, "fnbrk", "", "numkit:fnbrk:part");
        }
        PPView v = readPP(f, "fnbrk");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> pv = coerce::viewDouble(part, scratch);
        const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(v.breaks, scratch);
        const keel::MatRef<keel::f64> cv = coerce::viewMatDouble(v.coefs, scratch);
        if (pv.size() == 1u) {
            if (!keel::is_finite(pv[0]) || keel::floor(pv[0]) != pv[0] || pv[0] < 1.0) {
                throw Error("fnbrk: piece index must be positive integer",
                            0, 0, "fnbrk", "", "numkit:fnbrk:part");
            }
            const auto res = stem::interp::pp_piece(
                bv, cv, v.d, keel::as<keel::usize>(pv[0]), scratch.allocator());
            if (!res.is_ok()) {
                throw Error("fnbrk: piece index out of range", 0, 0, "fnbrk", "", "numkit:fnbrk:part");
            }
            outs[0] = buildPpFromRestrict(*res, v.d, mr);
            return;
        }
        if (pv.size() == 2u) {
            const auto res = stem::interp::pp_restrict(
                bv, cv, v.d, pv[0], pv[1], scratch.allocator());
            if (!res.is_ok()) {
                throw Error("fnbrk: invalid subinterval", 0, 0, "fnbrk", "", "numkit:fnbrk:part");
            }
            outs[0] = buildPpFromRestrict(*res, v.d, mr);
            return;
        }
        throw Error("fnbrk: numeric selector must be scalar piece or [a, b]",
                    0, 0, "fnbrk", "", "numkit:fnbrk:part");
    }

    if (outs.size() > 1u + opts.size()) {
        throw Error("fnbrk: fewer part selectors than output arguments",
                    0, 0, "fnbrk", "", "numkit:fnbrk:nout");
    }
    outs[0] = extractNamedPart(f, part.toString().as_ref(), mr);
    if (outs.size() > 1u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        detail::eachIndex(outs.size() - 1u, scratch.allocator(), [&](keel::usize i) {
            const Value &sel = opts[i];
            if (!sel.isText()) {
                throw Error("fnbrk: part selector must be text", 0, 0, "fnbrk", "", "numkit:fnbrk:type");
            }
            outs[i + 1u] = extractNamedPart(f, sel.toString().as_ref(), mr);
        });
    }
}

Value fnbrk(const Value &f, const Value &part, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    fnbrk(f, part, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value fncmb(const Value &f1, const Value &c1, const Value &f2, const Value &c2, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!f1.isUnset() && !c1.isUnset() && f2.isUnset() && c2.isUnset()) {
        if (f1.isStruct() && c1.isStruct()) {
            PPView v1 = readPP(f1, "fncmb");
            PPView v2 = readPP(c1, "fncmb");
            const keel::ArrayRef<keel::f64> b1v = coerce::viewDouble(v1.breaks, scratch);
            const keel::ArrayRef<keel::f64> b2v = coerce::viewDouble(v2.breaks, scratch);
            if (v2.L != v1.L || v2.d != v1.d || !stem::stats::fncmb_breaks_equal(b1v, b2v, 0.0)) {
                throw Error("fncmb: pp1 and pp2 must share breaks and dim",
                            0, 0, "fncmb", "", "numkit:fncmb:shape");
            }
            const keel::usize maxK = keel::max(v1.K, v2.K);
            keel::Array<keel::f64> nc(v1.d * v1.L * maxK, 0.0, scratch.allocator());
            keel::discard(stem::interp::pp_combine_lin(
                coerce::viewMatDouble(v1.coefs, scratch), 1.0,
                coerce::viewMatDouble(v2.coefs, scratch), 1.0,
                keel::MutMatRef<keel::f64>(nc.as_mut_ref(), v1.d * v1.L, maxK)));
            return detail::buildPp1D(b1v, nc.as_ref(), v1.L, maxK, v1.d, mr);
        }

        if (f1.isStruct() && c1.isNumeric() && !c1.isScalar()) {
            PPView v1 = readPP(f1, "fncmb");
            const keel::usize outD = c1.dims().rows();
            if (c1.dims().cols() != v1.d || outD == 0u) {
                throw Error("fncmb: matrix column count must match pp dim",
                            0, 0, "fncmb", "", "numkit:fncmb:shape");
            }
            keel::Array<keel::f64> nc(outD * v1.L * v1.K, 0.0, scratch.allocator());
            keel::discard(stem::interp::pp_mat_transform(
                coerce::viewMatDouble(c1, scratch), coerce::viewMatDouble(v1.coefs, scratch), v1.d, v1.L,
                keel::MutMatRef<keel::f64>(nc.as_mut_ref(), outD * v1.L, v1.K)));
            return detail::buildPp1D(coerce::viewDouble(v1.breaks, scratch), nc.as_ref(), v1.L, v1.K, outD, mr);
        }

        const Value *ppPtr = nullptr;
        keel::f64 w = 0.0;
        if (f1.isStruct() && !c1.isStruct()) {
            ppPtr = &f1;
            w = c1.toScalar();
        } else if (!f1.isStruct() && c1.isStruct()) {
            ppPtr = &c1;
            w = f1.toScalar();
        } else {
            throw Error("fncmb: 2-arg form requires (pp, scalar/matrix) or (scalar, pp)",
                        0, 0, "fncmb", "", "numkit:fncmb:nargin");
        }
        PPView v1 = readPP(*ppPtr, "fncmb");
        const keel::usize cR = v1.coefs.dims().rows();
        const keel::usize cC = v1.coefs.dims().cols();
        keel::Array<keel::f64> nc(cR * cC, 0.0, scratch.allocator());
        stem::stats::linear_combine_f64(coerce::viewDouble(v1.coefs, scratch), w, {}, 0.0, nc.as_mut_ref());
        return detail::buildPp1D(coerce::viewDouble(v1.breaks, scratch), nc.as_ref(), v1.L, cC, v1.d, mr);
    }

    if (!f1.isUnset() && c1.isText() && !f2.isUnset() && c2.isUnset()) {
        const keel::String op = toLowerAscii(c1.toString().as_ref());
        if (op != "+" && op != "-" && op != "*") {
            throw Error("fncmb: unsupported binary operator", 0, 0, "fncmb", "", "numkit:fncmb:op");
        }
        PPView v1 = readPP(f1, "fncmb");
        PPView v2 = readPP(f2, "fncmb");
        const keel::ArrayRef<keel::f64> b1v = coerce::viewDouble(v1.breaks, scratch);
        const keel::ArrayRef<keel::f64> b2v = coerce::viewDouble(v2.breaks, scratch);
        if (v2.L != v1.L || v2.d != v1.d || !stem::stats::fncmb_breaks_equal(b1v, b2v, 0.0)) {
            throw Error("fncmb: pp1 and pp2 must share breaks and dim",
                        0, 0, "fncmb", "", "numkit:fncmb:shape");
        }
        if (op == "*") {
            const keel::usize outK = v1.K + v2.K - 1u;
            keel::Array<keel::f64> nc(v1.d * v1.L * outK, 0.0, scratch.allocator());
            keel::discard(stem::interp::pp_combine_mul(
                coerce::viewMatDouble(v1.coefs, scratch), coerce::viewMatDouble(v2.coefs, scratch), v1.d, v1.L,
                keel::MutMatRef<keel::f64>(nc.as_mut_ref(), v1.d * v1.L, outK)));
            return detail::buildPp1D(b1v, nc.as_ref(), v1.L, outK, v1.d, mr);
        }
        const keel::f64 wb = (op == "+") ? 1.0 : -1.0;
        const keel::usize maxK = keel::max(v1.K, v2.K);
        keel::Array<keel::f64> nc(v1.d * v1.L * maxK, 0.0, scratch.allocator());
        keel::discard(stem::interp::pp_combine_lin(
            coerce::viewMatDouble(v1.coefs, scratch), 1.0, coerce::viewMatDouble(v2.coefs, scratch), wb,
            keel::MutMatRef<keel::f64>(nc.as_mut_ref(), v1.d * v1.L, maxK)));
        return detail::buildPp1D(b1v, nc.as_ref(), v1.L, maxK, v1.d, mr);
    }

    if (!f1.isUnset() && !c1.isUnset() && !f2.isUnset() && !c2.isUnset()) {
        const keel::f64 s1 = c1.toScalar();
        const keel::f64 s2 = c2.toScalar();
        PPView v1 = readPP(f1, "fncmb");
        PPView v2 = readPP(f2, "fncmb");
        const keel::ArrayRef<keel::f64> b1v = coerce::viewDouble(v1.breaks, scratch);
        const keel::ArrayRef<keel::f64> b2v = coerce::viewDouble(v2.breaks, scratch);
        if (v2.L != v1.L || v2.K != v1.K || v2.d != v1.d ||
            !stem::stats::fncmb_breaks_equal(b1v, b2v, 0.0)) {
            throw Error("fncmb: pp1 and pp2 must share breaks, order, and dim",
                        0, 0, "fncmb", "", "numkit:fncmb:shape");
        }
        const keel::usize cR = v1.coefs.dims().rows();
        const keel::usize cC = v1.coefs.dims().cols();
        keel::Array<keel::f64> nc(cR * cC, 0.0, scratch.allocator());
        stem::stats::linear_combine_f64(
            coerce::viewDouble(v1.coefs, scratch), s1, coerce::viewDouble(v2.coefs, scratch), s2, nc.as_mut_ref());
        return detail::buildPp1D(b1v, nc.as_ref(), v1.L, cC, v1.d, mr);
    }

    throw Error("fncmb: invalid arguments", 0, 0, "fncmb", "", "numkit:fncmb:nargin");
}

} // namespace numkit::stats
