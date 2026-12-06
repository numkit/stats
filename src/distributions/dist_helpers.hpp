// modules/stats/src/distributions/dist_helpers.hpp
//
// Shared N-D elementwise + parameter-broadcasting + RNG-sizing substrate for
// all scalar probability distributions in numkit::stats.

#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/ops/rng_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::stats {

// Canonical N-D elementwise mapper into a fresh DOUBLE Value of identical shape.
// Uses zero-copy f64 view when `x` is already DOUBLE and SIMD conversion into
// thread-local scratch otherwise, with parallel_for for large arrays.
template <typename Op>
inline Value elementwise(const Value &x, Op op, keel::Allocator *mr)
{
    if (x.isScalar()) return Value::scalar(op(x.toScalar()), mr);
    const keel::usize n = x.numel();
    if (n == 0) return Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto scratch = keel::get_scratch();
    const auto xv = x.viewDouble(scratch);
    const keel::f64 *xp = xv.data();
    ::numkit::detail::parallel_for(n, 4096, [xp, od, op](keel::usize lo, keel::usize hi) {
        for (keel::usize i = lo; i < hi; ++i)
            od[i] = op(xp[i]);
    });
    return out;
}

namespace detail {

inline keel::usize stripUpperFlag(keel::ArrayRef<Value> args, bool &upper)
{
    upper = false;
    if (args.empty()) return 0;
    const Value &last = args[args.size() - 1];
    if (!last.isChar() && !last.isString()) return args.size();
    keel::String s = last.toString();
    s.to_ascii_lower_in_place();
    if (s == "upper") {
        upper = true;
        return args.size() - 1;
    }
    return args.size();
}

inline void applyUpperInPlace(Value &y)
{
    if (y.type() != ValueType::DOUBLE) return;
    keel::f64 *d = y.doubleDataMut();
    const keel::usize n = y.numel();
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = d[i];
        if (!keel::is_nan(v)) d[i] = 1.0 - v;
    }
}

// ── *stat vectorisation helpers ───────────────────────────────────────

template <class Stat1>
inline void emit_vec_stat_1arg(keel::ArrayRef<Value> args, keel::usize nargout,
                               keel::MutArrayRef<Value> outs, keel::Allocator *mr,
                               const char *fnName, Stat1 stat_impl)
{
    if (args.empty())
        throw Error(keel::format("{}: requires 1 arg", fnName),
                    0, 0, fnName, "", "numkit:nargin");
    const Value &p = args[0];
    if (p.isScalar()) {
        auto [m, v] = stat_impl(p.toScalar());
        outs[0] = Value::scalar(m, mr);
        if (nargout > 1) outs[1] = Value::scalar(v, mr);
        return;
    }
    const keel::usize n = p.numel();
    Value out_m = Value::forDims(p.dims(), ValueType::DOUBLE, mr);
    Value out_v = Value::forDims(p.dims(), ValueType::DOUBLE, mr);
    if (n > 0) {
        keel::f64 *pm = out_m.doubleDataMut();
        keel::f64 *pv = out_v.doubleDataMut();
        auto scratch = keel::get_scratch();
        const auto pv_in = p.viewDouble(scratch);
        for (keel::usize i = 0; i < n; ++i) {
            auto [m, v] = stat_impl(pv_in[i]);
            pm[i] = m;
            pv[i] = v;
        }
    }
    outs[0] = keel::move(out_m);
    if (nargout > 1) outs[1] = keel::move(out_v);
}

template <class Stat2>
inline void emit_vec_stat_2arg(keel::ArrayRef<Value> args, keel::usize nargout,
                               keel::MutArrayRef<Value> outs, keel::Allocator *mr,
                               const char *fnName, Stat2 stat_impl)
{
    if (args.size() < 2)
        throw Error(keel::format("{}: requires 2 args", fnName),
                    0, 0, fnName, "", "numkit:nargin");
    const Value &av = args[0];
    const Value &bv = args[1];
    const keel::usize na = av.numel();
    const keel::usize nb = bv.numel();
    if (na == 1 && nb == 1) {
        auto [m, v] = stat_impl(av.toScalar(), bv.toScalar());
        outs[0] = Value::scalar(m, mr);
        if (nargout > 1) outs[1] = Value::scalar(v, mr);
        return;
    }
    if (na > 1 && nb > 1 && na != nb)
        throw Error(keel::format("{}: args must be same size or scalar", fnName),
                    0, 0, fnName, "", "numkit:dim");
    const Value &ref = (na >= nb) ? av : bv;
    const keel::usize n = ref.numel();
    Value out_m = Value::forDims(ref.dims(), ValueType::DOUBLE, mr);
    Value out_v = Value::forDims(ref.dims(), ValueType::DOUBLE, mr);
    if (n > 0 && na > 0 && nb > 0) {
        keel::f64 *pm = out_m.doubleDataMut();
        keel::f64 *pv = out_v.doubleDataMut();
        auto scratch = keel::get_scratch();
        const auto aa = av.viewDouble(scratch);
        const auto bb = bv.viewDouble(scratch);
        for (keel::usize i = 0; i < n; ++i) {
            auto [m, v] = stat_impl(aa[na == 1 ? 0 : i], bb[nb == 1 ? 0 : i]);
            pm[i] = m;
            pv[i] = v;
        }
    }
    outs[0] = keel::move(out_m);
    if (nargout > 1) outs[1] = keel::move(out_v);
}

template <class Stat3>
inline void emit_vec_stat_3arg(keel::ArrayRef<Value> args, keel::usize nargout,
                               keel::MutArrayRef<Value> outs, keel::Allocator *mr,
                               const char *fnName, Stat3 stat_impl)
{
    if (args.size() < 3)
        throw Error(keel::format("{}: requires 3 args", fnName),
                    0, 0, fnName, "", "numkit:nargin");
    const Value &av = args[0];
    const Value &bv = args[1];
    const Value &cv = args[2];
    const keel::usize na = av.numel(), nb = bv.numel(), nc = cv.numel();
    const keel::usize nmax = keel::max({na, nb, nc});
    if (nmax == 1 && na == 1 && nb == 1 && nc == 1) {
        auto [m, v] = stat_impl(av.toScalar(), bv.toScalar(), cv.toScalar());
        outs[0] = Value::scalar(m, mr);
        if (nargout > 1) outs[1] = Value::scalar(v, mr);
        return;
    }
    auto sizeOK = [&](keel::usize n) { return n == 1 || n == nmax; };
    if (!sizeOK(na) || !sizeOK(nb) || !sizeOK(nc))
        throw Error(keel::format("{}: args must be same size or scalar", fnName),
                    0, 0, fnName, "", "numkit:dim");
    const Value &ref = (na == nmax) ? av : (nb == nmax ? bv : cv);
    Value out_m = Value::forDims(ref.dims(), ValueType::DOUBLE, mr);
    Value out_v = Value::forDims(ref.dims(), ValueType::DOUBLE, mr);
    if (nmax > 0 && na > 0 && nb > 0 && nc > 0) {
        keel::f64 *pm = out_m.doubleDataMut();
        keel::f64 *pv = out_v.doubleDataMut();
        auto scratch = keel::get_scratch();
        const auto aa = av.viewDouble(scratch);
        const auto bb = bv.viewDouble(scratch);
        const auto cc = cv.viewDouble(scratch);
        for (keel::usize i = 0; i < nmax; ++i) {
            auto [m, v] = stat_impl(aa[na == 1 ? 0 : i], bb[nb == 1 ? 0 : i], cc[nc == 1 ? 0 : i]);
            pm[i] = m;
            pv[i] = v;
        }
    }
    outs[0] = keel::move(out_m);
    if (nargout > 1) outs[1] = keel::move(out_v);
}

// ── *pdf / *cdf / *inv parameter-broadcast helpers ───────────────────

inline const Value &dist_param(keel::ArrayRef<Value> args, keel::usize idx, keel::f64 defv,
                               keel::Allocator *mr, Value &holder)
{
    if (idx < args.size() && !args[idx].isEmpty()) return args[idx];
    holder = Value::scalar(defv, mr);
    return holder;
}

inline Value dist_empty_like(const Value &x, keel::Allocator *mr)
{
    return Value::forDims(x.dims(), ValueType::DOUBLE, mr);
}

inline keel::usize dist_match_numel(std::initializer_list<keel::usize> sizes,
                                    const char *fnName)
{
    keel::usize N = 0;
    for (keel::usize s : sizes) N = keel::max(N, s);
    for (keel::usize s : sizes)
        if (s != 1 && s != N)
            throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                        0, 0, fnName, "", "numkit:dist:size");
    return N;
}

template <class K>
inline Value broadcast_dist2(const Value &av, const Value &bv,
                             keel::Allocator *mr,
                             const char *fnName, K kernel)
{
    const keel::usize na = av.numel(), nb = bv.numel();
    if (na == 0) return dist_empty_like(av, mr);
    if (nb == 0) return dist_empty_like(bv, mr);
    if (na == 1 && nb == 1)
        return Value::scalar(kernel(av.toScalar(), bv.toScalar()), mr);
    if (na > 1 && nb > 1 && na != nb)
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", "numkit:dist:size");
    const Value &ref = (na >= nb) ? av : bv;
    const keel::usize n = ref.numel();
    Value out = Value::forDimsUninit(ref.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto scratch = keel::get_scratch();
    const auto aa = av.viewDouble(scratch);
    const auto bb = bv.viewDouble(scratch);
    const keel::f64 *ap = aa.data();
    const keel::f64 *bp = bb.data();
    ::numkit::detail::parallel_for(n, 4096, [ap, bp, na, nb, od, kernel](keel::usize lo, keel::usize hi) {
        for (keel::usize i = lo; i < hi; ++i)
            od[i] = kernel(ap[na == 1 ? 0 : i], bp[nb == 1 ? 0 : i]);
    });
    return out;
}

template <class K>
inline Value broadcast_dist3(const Value &av, const Value &bv, const Value &cv,
                             keel::Allocator *mr,
                             const char *fnName, K kernel)
{
    const keel::usize na = av.numel(), nb = bv.numel(), nc = cv.numel();
    if (na == 0) return dist_empty_like(av, mr);
    if (nb == 0) return dist_empty_like(bv, mr);
    if (nc == 0) return dist_empty_like(cv, mr);
    const keel::usize nmax = keel::max({na, nb, nc});
    if (nmax == 1)
        return Value::scalar(kernel(av.toScalar(), bv.toScalar(), cv.toScalar()), mr);
    auto ok = [&](keel::usize k) { return k == 1 || k == nmax; };
    if (!ok(na) || !ok(nb) || !ok(nc))
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", "numkit:dist:size");
    const Value &ref = (na == nmax) ? av : (nb == nmax ? bv : cv);
    Value out = Value::forDimsUninit(ref.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto scratch = keel::get_scratch();
    const auto aa = av.viewDouble(scratch);
    const auto bb = bv.viewDouble(scratch);
    const auto cc = cv.viewDouble(scratch);
    const keel::f64 *ap = aa.data();
    const keel::f64 *bp = bb.data();
    const keel::f64 *cp = cc.data();
    ::numkit::detail::parallel_for(nmax, 4096, [ap, bp, cp, na, nb, nc, od, kernel](keel::usize lo, keel::usize hi) {
        for (keel::usize i = lo; i < hi; ++i)
            od[i] = kernel(ap[na == 1 ? 0 : i], bp[nb == 1 ? 0 : i], cp[nc == 1 ? 0 : i]);
    });
    return out;
}

template <class K>
inline Value broadcast_dist4(const Value &av, const Value &bv, const Value &cv,
                             const Value &dv, keel::Allocator *mr,
                             const char *fnName, K kernel)
{
    const keel::usize na = av.numel(), nb = bv.numel(), nc = cv.numel(), nd = dv.numel();
    if (na == 0) return dist_empty_like(av, mr);
    if (nb == 0) return dist_empty_like(bv, mr);
    if (nc == 0) return dist_empty_like(cv, mr);
    if (nd == 0) return dist_empty_like(dv, mr);
    const keel::usize nmax = keel::max({na, nb, nc, nd});
    if (nmax == 1)
        return Value::scalar(
            kernel(av.toScalar(), bv.toScalar(), cv.toScalar(), dv.toScalar()), mr);
    auto ok = [&](keel::usize k) { return k == 1 || k == nmax; };
    if (!ok(na) || !ok(nb) || !ok(nc) || !ok(nd))
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", "numkit:dist:size");
    const Value &ref = (na == nmax) ? av : (nb == nmax ? bv : (nc == nmax ? cv : dv));
    Value out = Value::forDimsUninit(ref.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    auto scratch = keel::get_scratch();
    const auto aa = av.viewDouble(scratch);
    const auto bb = bv.viewDouble(scratch);
    const auto cc = cv.viewDouble(scratch);
    const auto dd = dv.viewDouble(scratch);
    const keel::f64 *ap = aa.data();
    const keel::f64 *bp = bb.data();
    const keel::f64 *cp = cc.data();
    const keel::f64 *dp = dd.data();
    ::numkit::detail::parallel_for(nmax, 4096, [ap, bp, cp, dp, na, nb, nc, nd, od, kernel](keel::usize lo, keel::usize hi) {
        for (keel::usize i = lo; i < hi; ++i)
            od[i] = kernel(ap[na == 1 ? 0 : i], bp[nb == 1 ? 0 : i],
                           cp[nc == 1 ? 0 : i], dp[nd == 1 ? 0 : i]);
    });
    return out;
}

// ── RNG size-arg parser ──────────────────────────────────────────────

inline void parse_rng_size(keel::ArrayRef<Value> args, keel::usize start,
                           keel::usize &rows, keel::usize &cols, const char *fn)
{
    rows = 1;
    cols = 1;
    if (args.size() <= start)
        return;
    const Value &a0 = args[start];
    if (a0.numel() > 1) {
        if (args.size() > start + 1)
            throw Error(keel::format("{}: too many input arguments — a size "
                        "vector cannot be followed by additional size inputs.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:maxnargin", fn));
        argcheck::arrayDimReal(a0, fn);
        auto scratch = keel::get_scratch();
        const auto sv = a0.viewDouble(scratch);
        rows = argcheck::arrayDim(sv[0], fn);
        cols = 1;
        for (keel::usize i = 1; i < sv.size(); ++i)
            cols *= argcheck::arrayDim(sv[i], fn);
        return;
    }
    if (args.size() == start + 1) {
        if (a0.isEmpty()) {
            rows = 0;
            cols = 0;
        } else {
            rows = argcheck::arrayDim(a0, fn);
            cols = rows;
        }
        return;
    }
    for (keel::usize i = start; i < args.size(); ++i) {
        if (args[i].numel() > 1)
            throw Error(keel::format("{}: size inputs must be scalars when "
                        "more than one size argument is supplied.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:sizeNotScalar", fn));
    }
    rows = a0.isEmpty() ? 0 : argcheck::arrayDim(a0, fn);
    cols = 1;
    for (keel::usize i = start + 1; i < args.size(); ++i) {
        const keel::usize d = args[i].isEmpty() ? 0 : argcheck::arrayDim(args[i], fn);
        cols *= d;
    }
}

inline Value reshape_rng_nd(Value v, keel::ArrayRef<Value> args, keel::usize start,
                            keel::Allocator *mr, const char *fn)
{
    if (args.size() <= start)
        return v;
    keel::Array<keel::usize> shape;
    if (args.size() == start + 1 && args[start].numel() > 1) {
        auto scratch = keel::get_scratch();
        const auto sv = args[start].viewDouble(scratch);
        shape.reserve(sv.size());
        for (keel::f64 x : sv)
            shape.push_back(argcheck::arrayDim(x, fn));
    } else if (args.size() >= start + 3) {
        shape.reserve(args.size() - start);
        for (keel::usize i = start; i < args.size(); ++i)
            shape.push_back(args[i].isEmpty() ? 0 : argcheck::arrayDim(args[i], fn));
    } else {
        return v;
    }
    while (shape.size() > 2 && shape.back() == 1)
        shape.pop_back();
    if (shape.size() <= 2)
        return v;
    return builtin::reshape(keel::move(v), keel::ArrayRef<keel::usize>(shape.data(), shape.size()), mr);
}

template <class Rng1>
inline void emit_rng_1param(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs,
                            ops::RngContext &rng, keel::Allocator *mr,
                            const char *fnName, Rng1 rngFn)
{
    const Value &a = args[0];
    if (a.isScalar()) {
        keel::usize rows = 1u, cols = 1u;
        parse_rng_size(args, 1, rows, cols, fnName);
        outs[0] = reshape_rng_nd(rngFn(rng, a.toScalar(), rows, cols, mr), args, 1, mr, fnName);
        return;
    }
    if (!a.isNumeric() && !a.isLogical())
        throw Error(keel::format("{}: parameter must be numeric", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:type", fnName));
    const keel::usize na = a.numel();
    keel::usize rows = 0u, cols = 0u;
    if (args.size() > 1) {
        parse_rng_size(args, 1, rows, cols, fnName);
    } else {
        rows = a.dims().rows();
        cols = (rows == 0) ? a.dims().cols() : (na / rows);
    }
    const keel::usize total = (args.size() > 1) ? (rows * cols) : na;
    if (na != 1u && na != total)
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:size", fnName));
    Value out = (args.size() > 1) ? Value::matrix(rows, cols, ValueType::DOUBLE, mr)
                                  : Value::forDims(a.dims(), ValueType::DOUBLE, mr);
    if (total > 0u) {
        keel::f64 *od = out.doubleDataMut();
        auto scratch = keel::get_scratch();
        const auto av = a.viewDouble(scratch);
        for (keel::usize i = 0u; i < total; ++i) {
            Value sample = rngFn(rng, av[na == 1u ? 0u : i], 1u, 1u, mr);
            od[i] = (sample.numel() >= 1u) ? sample.toScalar()
                                           : keel::Limits<keel::f64>::quiet_nan();
        }
    }
    outs[0] = (args.size() > 1) ? reshape_rng_nd(keel::move(out), args, 1, mr, fnName)
                                : keel::move(out);
}

template <class Rng2>
inline void emit_rng_2param(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs,
                            ops::RngContext &rng, keel::Allocator *mr,
                            const char *fnName, Rng2 rngFn)
{
    const Value &a = args[0];
    const Value &b = args[1];
    if (a.isScalar() && b.isScalar()) {
        keel::usize rows = 1u, cols = 1u;
        parse_rng_size(args, 2, rows, cols, fnName);
        outs[0] = reshape_rng_nd(rngFn(rng, a.toScalar(), b.toScalar(), rows, cols, mr), args, 2, mr, fnName);
        return;
    }
    if ((!a.isNumeric() && !a.isLogical()) || (!b.isNumeric() && !b.isLogical()))
        throw Error(keel::format("{}: parameters must be numeric", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:type", fnName));
    const keel::usize na = a.numel();
    const keel::usize nb = b.numel();
    if (args.size() == 2 && (na == 0u || nb == 0u)) {
        outs[0] = dist_empty_like(na == 0u ? a : b, mr);
        return;
    }
    keel::usize rows = 0u, cols = 0u;
    const Value &ref = (na >= nb) ? a : b;
    if (args.size() > 2) {
        parse_rng_size(args, 2, rows, cols, fnName);
    } else {
        (void)dist_match_numel({na, nb}, fnName);
    }
    const keel::usize total = (args.size() > 2) ? (rows * cols) : ref.numel();
    if ((na != 1u && na != total) || (nb != 1u && nb != total))
        throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:size", fnName));
    Value out = (args.size() > 2) ? Value::matrix(rows, cols, ValueType::DOUBLE, mr)
                                  : Value::forDims(ref.dims(), ValueType::DOUBLE, mr);
    if (total > 0u) {
        keel::f64 *od = out.doubleDataMut();
        auto scratch = keel::get_scratch();
        const auto av = a.viewDouble(scratch);
        const auto bv = b.viewDouble(scratch);
        for (keel::usize i = 0u; i < total; ++i) {
            Value sample = rngFn(rng, av[na == 1u ? 0u : i], bv[nb == 1u ? 0u : i], 1u, 1u, mr);
            od[i] = (sample.numel() >= 1u) ? sample.toScalar()
                                           : keel::Limits<keel::f64>::quiet_nan();
        }
    }
    outs[0] = (args.size() > 2) ? reshape_rng_nd(keel::move(out), args, 2, mr, fnName)
                                : keel::move(out);
}

} // namespace detail
} // namespace numkit::stats
