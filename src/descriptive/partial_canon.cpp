// toolboxes/stats/src/descriptive/partial_canon.cpp
// Thin Value wrappers over keel::stats::partialcorri and keel::stats::canoncorr.

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/stats.h>
#include <numkit/stats/descriptive/descriptive.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::stats {

namespace {

void partialcorri_argcheck(const Value &Y, const Value &X, const Value &Z)
{
    if (X.dims().ndim() > 2 || Y.dims().ndim() > 2)
        throw Error("partialcorri: X, Y must be 2D matrices",
                    0, 0, "partialcorri", "", "numkit:partialcorri:notMatrix");
    const keel::usize n = Y.dims().dim(0);
    if (X.dims().dim(0) != n)
        throw Error("partialcorri: rows(X) must equal rows(Y)",
                    0, 0, "partialcorri", "", "numkit:partialcorri:dimMismatch");
    if (!Z.isEmpty()) {
        if (Z.dims().ndim() > 2)
            throw Error("partialcorri: Z must be a 2D matrix",
                        0, 0, "partialcorri", "", "numkit:partialcorri:notMatrix");
        if (Z.dims().dim(0) != n)
            throw Error("partialcorri: rows(Z) must equal rows(Y)",
                        0, 0, "partialcorri", "", "numkit:partialcorri:dimMismatch");
    }
}

void canoncorr_argcheck(const Value &X, const Value &Y)
{
    if (X.dims().ndim() > 2 || Y.dims().ndim() > 2)
        throw Error("canoncorr: X, Y must be 2D matrices",
                    0, 0, "canoncorr", "", "numkit:canoncorr:notMatrix");
    const keel::usize n = X.dims().dim(0);
    const keel::usize p = X.dims().dim(1);
    const keel::usize q = Y.dims().dim(1);
    if (Y.dims().dim(0) != n)
        throw Error("canoncorr: rows(Y) must equal rows(X)",
                    0, 0, "canoncorr", "", "numkit:canoncorr:dimMismatch");
    if (n < p + q)
        throw Error("canoncorr: insufficient observations (need n >= p + q)",
                    0, 0, "canoncorr", "", "numkit:canoncorr:tooFewRows");
}

} // namespace

Value partialcorri(const Value &Y, const Value &X, const Value &Z,
                   keel::Allocator *mr)
{
    partialcorri_argcheck(Y, X, Z);
    const keel::usize n  = keel::as<keel::usize>(Y.dims().dim(0));
    const keel::usize pY = keel::as<keel::usize>(Y.dims().dim(1));
    const keel::usize pX = keel::as<keel::usize>(X.dims().dim(1));
    const bool hasZ = !Z.isEmpty();
    const keel::usize pZ = hasZ ? keel::as<keel::usize>(Z.dims().dim(1)) : 0;

    auto Rout = Value::matrix(pY, pX, ValueType::DOUBLE, mr);
    if (n == 0 || pY == 0 || pX == 0) return Rout;
    const keel::MatRef<keel::f64> z_view = (hasZ && pZ > 0)
        ? keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Z.doubleData(), n * pZ), n, pZ)
        : keel::MatRef<keel::f64>{};
    (void)keel::stats::partialcorri(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Y.doubleData(), n * pY), n, pY),
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(X.doubleData(), n * pX), n, pX),
        z_view,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Rout.doubleDataMut(), pY * pX), pY, pX),
        mr);
    return Rout;
}

CanoncorrResult canoncorr(const Value &X, const Value &Y,
                           keel::Allocator *mr)
{
    canoncorr_argcheck(X, Y);
    const keel::usize n = X.dims().dim(0);
    const keel::usize p = X.dims().dim(1);
    const keel::usize q = Y.dims().dim(1);
    const keel::usize k = keel::min(p, q);

    auto A = Value::matrix(p, k, ValueType::DOUBLE, mr);
    auto B = Value::matrix(q, k, ValueType::DOUBLE, mr);
    auto r = Value::matrix(k, 1, ValueType::DOUBLE, mr);
    if (n == 0 || k == 0) return { keel::move(A), keel::move(B), keel::move(r) };
    (void)keel::stats::canoncorr(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(X.doubleData(), n * p), n, p),
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Y.doubleData(), n * q), n, q),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(A.doubleDataMut(), p * k), p, k),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(B.doubleDataMut(), q * k), q, k),
        keel::MutArrayRef<keel::f64>(r.doubleDataMut(), k), mr);
    return { keel::move(A), keel::move(B), keel::move(r) };
}

} // namespace numkit::stats
