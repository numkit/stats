// modules/stats/src/nan_aware.cpp
//
// NaN-aware descriptive reductions: nansum, nanmean, nanmedian, nanmax, nanmin,
// nanvar, nanstd, nancov.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::stats {
namespace {

[[nodiscard]] keel::f64 medianSlice(keel::f64 *data, keel::usize n) noexcept
{
    if (n == 0u) return keel::kNaN;
    if (n == 1u) return data[0];
    const keel::usize mid = n / 2u;
    keel::nth_element(data, data + mid, data + n);
    if ((n & 1u) == 1u) return data[mid];
    const keel::f64 upper = data[mid];
    const keel::f64 lower = *keel::max_element(data, data + mid);
    return 0.5 * (lower + upper);
}

[[nodiscard]] keel::i32 parseNormFlagVal(const Value &w, keel::usize argPos, keel::StringRef fn)
{
    if (w.isUnset() || w.isEmpty()) return 0;
    const keel::i32 pos = keel::as<keel::i32>(argPos);
    const keel::f64 wv = argcheck::expectedReal(w, pos, "w", fn);
    argcheck::expectedFlag01(wv, pos, "w", fn);
    return keel::as<keel::i32>(wv);
}

template <typename Fn>
[[nodiscard]] Value runNanDimOrVecdim(const Value &x, const Value &dimArg, keel::StringRef fn,
                                      bool narrowSingle, Fn &&scalarOrCollapsed,
                                      keel::Allocator *mr)
{
    keel::i32 dim = 0;
    vecdim::DimSet vecdimSet;
    if (!dimArg.isUnset())
        vecdim::parseDimSlot(x, dimArg, fn, dim, vecdimSet);

    Value res;
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(x, vecdimSet, mr);
        res = vecdim::expandReduced(
            scalarOrCollapsed(c, keel::as<keel::i32>(c.dims().ndim())),
            x, vecdimSet, mr);
    } else {
        res = scalarOrCollapsed(x, dim);
    }
    if (narrowSingle && x.type() == ValueType::SINGLE && !res.isComplex())
        res = numkit::coerce::narrowDoubleToSingle(res, mr);
    return res;
}

[[nodiscard]] Value emptyNanFill(const Value &x, keel::i32 dim, keel::f64 fill, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dim < 1 && dd.ndim() == 2u && dd.rows() == 0u && dd.cols() == 0u)
        return Value::scalar(fill, mr);
    const keel::i32 opDim = (dim < 1) ? numkit::defaultWorkingDim(dd) : dim;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto shape = numkit::outShapeForDimND(x, opDim, scratch.allocator());
    Value out = numkit::createForDims(Dims(shape.data(), keel::as<keel::i32>(shape.size())),
                                    ValueType::DOUBLE, mr);
    keel::fill_n(out.dataMut<keel::f64>(), out.numel(), fill);
    return out;
}

[[nodiscard]] Value nansumImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return emptyNanFill(x, dim, 0.0, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(keel::vmath::nan_sum<keel::f64>(x.data<keel::f64>(), x.numel()), mr);

    const keel::i32 d = numkit::resolveDim(x, dim, "nansum");
    return numkit::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            return keel::vmath::nan_sum<keel::f64>(slice, n);
        }, mr);
}

[[nodiscard]] Value nanmeanImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return emptyNanFill(x, dim, keel::kNaN, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE) {
        const auto r = keel::vmath::nan_sum_count<keel::f64>(x.data<keel::f64>(), x.numel());
        return Value::scalar(r.count > 0u ? r.sum / keel::as<keel::f64>(r.count) : keel::kNaN, mr);
    }

    const keel::i32 d = numkit::resolveDim(x, dim, "nanmean");
    return numkit::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            const auto r = keel::vmath::nan_sum_count<keel::f64>(slice, n);
            return r.count > 0u ? r.sum / keel::as<keel::f64>(r.count) : keel::kNaN;
        }, mr);
}

[[nodiscard]] Value nanmedianImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return emptyNanFill(x, dim, keel::kNaN, mr);
    const keel::i32 d = numkit::resolveDim(x, dim, "nanmedian");
    return numkit::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            const keel::usize k = numkit::compactNonNan(slice, n);
            return medianSlice(slice, k);
        }, mr);
}

[[nodiscard]] Value nanmaxImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(keel::vmath::nan_max<keel::f64>(x.data<keel::f64>(), x.numel()), mr);

    const keel::i32 d = numkit::resolveDim(x, dim, "nanmax");
    return numkit::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            return keel::vmath::nan_max<keel::f64>(slice, n);
        }, mr);
}

[[nodiscard]] Value nanminImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(keel::vmath::nan_min<keel::f64>(x.data<keel::f64>(), x.numel()), mr);

    const keel::i32 d = numkit::resolveDim(x, dim, "nanmin");
    return numkit::applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            return keel::vmath::nan_min<keel::f64>(slice, n);
        }, mr);
}

[[nodiscard]] Value nanvarImpl(const Value &x, keel::i32 normFlag, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(keel::vmath::nan_variance_two_pass(x.data<keel::f64>(), x.numel(), normFlag), mr);

    const keel::i32 d = numkit::resolveDim(x, dim, "nanvar");
    return numkit::applyAlongDim(x, d,
        [normFlag](keel::usize, keel::f64 *slice, keel::usize n) {
            return keel::vmath::nan_variance_two_pass(slice, n, normFlag);
        }, mr);
}

[[nodiscard]] Value nanstdImpl(const Value &x, keel::i32 normFlag, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if ((x.dims().isVector() || x.isScalar()) && x.type() == ValueType::DOUBLE)
        return Value::scalar(keel::sqrt(keel::vmath::nan_variance_two_pass(x.data<keel::f64>(), x.numel(), normFlag)), mr);

    const keel::i32 d = numkit::resolveDim(x, dim, "nanstd");
    return numkit::applyAlongDim(x, d,
        [normFlag](keel::usize, keel::f64 *slice, keel::usize n) {
            return keel::sqrt(keel::vmath::nan_variance_two_pass(slice, n, normFlag));
        }, mr);
}

[[nodiscard]] Value nancovMatrix(keel::MatRef<keel::f64> mat, keel::i32 normFlag,
                                 bool returnScalar, keel::Allocator *mr)
{
    const keel::usize p = mat.cols();
    Value out = returnScalar
        ? Value::scalar(0.0, mr)
        : Value::matrix(p, p, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto err = stem::stats::nan_cov_matrix(
        mat, normFlag,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), p * p), p, p),
        scratch.allocator());
    if (err.is_err())
        throw Error("nancov: covariance computation failed", 0, 0, "nancov", "", "numkit:nancov:failed");
    return out;
}

} // namespace

Value nansum(const Value &x, const Value &dim, keel::Allocator *mr)
{
    return runNanDimOrVecdim(
        x, dim, "nansum", true,
        [mr](const Value &v, keel::i32 d) { return nansumImpl(v, d, mr); },
        mr);
}

Value nanmean(const Value &x, const Value &dim, keel::Allocator *mr)
{
    return runNanDimOrVecdim(
        x, dim, "nanmean", true,
        [mr](const Value &v, keel::i32 d) { return nanmeanImpl(v, d, mr); },
        mr);
}

Value nanmedian(const Value &x, const Value &dim, keel::Allocator *mr)
{
    return runNanDimOrVecdim(
        x, dim, "nanmedian", true,
        [mr](const Value &v, keel::i32 d) { return nanmedianImpl(v, d, mr); },
        mr);
}

Value nanmax(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *dimPtr = nullptr;
    if (opts.size() == 1u && !opts[0].isEmpty()) dimPtr = &opts[0];
    else if (opts.size() >= 2u && !opts[1].isEmpty()) dimPtr = &opts[1];
    const Value emptyArg;
    return runNanDimOrVecdim(
        x, dimPtr ? *dimPtr : emptyArg, "nanmax", false,
        [mr](const Value &v, keel::i32 d) { return nanmaxImpl(v, d, mr); },
        mr);
}

Value nanmin(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *dimPtr = nullptr;
    if (opts.size() == 1u && !opts[0].isEmpty()) dimPtr = &opts[0];
    else if (opts.size() >= 2u && !opts[1].isEmpty()) dimPtr = &opts[1];
    const Value emptyArg;
    return runNanDimOrVecdim(
        x, dimPtr ? *dimPtr : emptyArg, "nanmin", false,
        [mr](const Value &v, keel::i32 d) { return nanminImpl(v, d, mr); },
        mr);
}

Value nanvar(const Value &x, const Value &w, const Value &dim, keel::Allocator *mr)
{
    if (!w.isUnset() && !w.isEmpty() && w.numel() > 1u)
        return var(x, w, dim, Value::fromString("omitnan", mr), mr);
    const keel::i32 normFlag = parseNormFlagVal(w, 2u, "nanvar");
    return runNanDimOrVecdim(
        x, dim, "nanvar", true,
        [normFlag, mr](const Value &v, keel::i32 d) { return nanvarImpl(v, normFlag, d, mr); },
        mr);
}

Value nanstd(const Value &x, const Value &w, const Value &dim, keel::Allocator *mr)
{
    if (!w.isUnset() && !w.isEmpty() && w.numel() > 1u)
        return stdev(x, w, dim, Value::fromString("omitnan", mr), mr);
    const keel::i32 normFlag = parseNormFlagVal(w, 2u, "nanstd");
    return runNanDimOrVecdim(
        x, dim, "nanstd", true,
        [normFlag, mr](const Value &v, keel::i32 d) { return nanstdImpl(v, normFlag, d, mr); },
        mr);
}

Value nancov(const Value &x, const Value &y, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool anySingle = (x.type() == ValueType::SINGLE) || (!y.isUnset() && y.type() == ValueType::SINGLE);
    auto finish = [&](Value res) {
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(res), anySingle, mr);
    };

    if (y.isUnset()) {
        if (x.isEmpty()) return finish(Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
        const auto xv = coerce::viewDouble(x, scratch);
        const bool isVec = x.dims().isVector() || x.isScalar();
        const keel::usize n = isVec ? x.numel() : x.dims().rows();
        const keel::usize p = isVec ? 1u : x.dims().cols();
        if (!isVec && x.dims().ndim() > 2u)
            throw Error("nancov: 3-D and higher arrays are not supported",
                        0, 0, "nancov", "", "numkit:nancov:notMatrix");
        return finish(nancovMatrix(keel::MatRef<keel::f64>(xv, n, p), 0, isVec, mr));
    }

    if (y.isText()) {
        keel::String flag = y.toString();
        flag.to_ascii_lower_in_place();
        const bool isPw = (flag.as_ref() == "pairwise");
        if (!isPw && flag.as_ref() != "complete")
            throw Error("nancov: invalid flag (expected 'pairwise' or 'complete')",
                        0, 0, "nancov", "", "numkit:nancov:badFlag");
        if (x.isEmpty()) return finish(Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
        const auto xv = coerce::viewDouble(x, scratch);
        const bool isVec = x.dims().isVector() || x.isScalar();
        const keel::usize n = isVec ? x.numel() : x.dims().rows();
        const keel::usize p = isVec ? 1u : x.dims().cols();
        if (!isVec && x.dims().ndim() > 2u)
            throw Error("nancov: 3-D and higher arrays are not supported",
                        0, 0, "nancov", "", "numkit:nancov:notMatrix");
        if (!isPw) return finish(nancovMatrix(keel::MatRef<keel::f64>(xv, n, p), 0, isVec, mr));
        Value out = isVec ? Value::scalar(0.0, mr) : Value::matrix(p, p, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::nan_cov_matrix_pairwise(
            keel::MatRef<keel::f64>(xv, n, p), 0,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), p * p), p, p)));
        return finish(keel::move(out));
    }

    const bool secondIsScalar = (y.numel() == 1u) && !y.isEmpty();
    if (secondIsScalar) {
        const keel::i32 normFlag = parseNormFlagVal(y, 2u, "nancov");
        if (x.isEmpty()) return finish(Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
        const auto xv = coerce::viewDouble(x, scratch);
        const bool isVec = x.dims().isVector() || x.isScalar();
        const keel::usize n = isVec ? x.numel() : x.dims().rows();
        const keel::usize p = isVec ? 1u : x.dims().cols();
        if (!isVec && x.dims().ndim() > 2u)
            throw Error("nancov: 3-D and higher arrays are not supported",
                        0, 0, "nancov", "", "numkit:nancov:notMatrix");
        return finish(nancovMatrix(keel::MatRef<keel::f64>(xv, n, p), normFlag, isVec, mr));
    }

    if (!x.dims().isVector() || !y.dims().isVector())
        throw Error("nancov: two-input form requires vector arguments",
                    0, 0, "nancov", "", "numkit:nancov:notVector");
    if (x.numel() != y.numel())
        throw Error("nancov: x and y must have the same length",
                    0, 0, "nancov", "", "numkit:nancov:lengthMismatch");
    const keel::usize n = x.numel();
    if (n == 0u) return finish(Value::matrix(2u, 2u, ValueType::DOUBLE, mr));

    const auto xv = coerce::viewDouble(x, scratch);
    const auto yv = coerce::viewDouble(y, scratch);
    keel::Array<keel::f64> combined(n * 2u, scratch.allocator());
    keel::copy_n(xv.data(), n, combined.data());
    keel::copy_n(yv.data(), n, combined.data() + n);
    return finish(nancovMatrix(keel::MatRef<keel::f64>(combined.as_ref(), n, 2u), 0, false, mr));
}

} // namespace numkit::stats
