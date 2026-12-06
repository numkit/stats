// modules/stats/src/descriptive/error_metrics.cpp
//
// MATLAB `rmse` and `mape` error metrics over Value (including flag + Weights NV contracts).

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/stats/descriptive/descriptive.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include "descriptive_detail.hpp"
#include "descriptive_extras_detail.hpp"

namespace numkit::stats {
namespace {

void rmse_argcheck(const Value &f, const Value &a)
{
    if (f.dims() != a.dims() && !(f.isScalar() || a.isScalar()))
        throw Error("rmse: F and A must have compatible sizes",
                    0, 0, "rmse", "", "numkit:rmse:sizeMismatch");
}

void mape_argcheck(const Value &f, const Value &a)
{
    if (f.dims() != a.dims() && !(f.isScalar() || a.isScalar()))
        throw Error("mape: F and A must have compatible sizes",
                    0, 0, "mape", "", "numkit:mape:sizeMismatch");
}

keel::f64 reduceMetricRun(const keel::f64 *X, const keel::f64 *w, keel::usize n,
                          bool omit, bool anyMadeNaN)
{
    keel::f64 sw = 0.0, sx = 0.0;
    keel::usize cnt = 0;
    for (keel::usize j = 0; j < n; ++j) {
        if (omit && keel::is_nan(X[j])) continue;
        const keel::f64 wj = w ? w[j] : 1.0;
        if (omit && keel::is_nan(wj)) continue;
        sw += wj;
        sx += wj * X[j];
        ++cnt;
    }
    if (cnt == 0 || sw == 0.0)
        return keel::Limits<keel::f64>::quiet_nan();
    const keel::f64 r = sx / sw;
    if (omit && anyMadeNaN && keel::is_nan(r))
        return keel::Limits<keel::f64>::quiet_nan();
    return r;
}

} // namespace

Value rmse(const Value &f, const Value &a, keel::i32 dim, keel::Allocator *mr)
{
    rmse_argcheck(f, a);
    const keel::usize n = keel::max(f.numel(), a.numel());
    auto diff = (f.numel() >= a.numel())
                  ? createLike(f, ValueType::DOUBLE, mr)
                  : createLike(a, ValueType::DOUBLE, mr);
    keel::f64 *dst = diff.doubleDataMut();
    if (f.isScalar()) {
        const keel::f64 fs = f.toScalar();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 d = a.elemAsDouble(i) - fs;
            dst[i] = d * d;
        }
    } else if (a.isScalar()) {
        const keel::f64 as = a.toScalar();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 d = f.elemAsDouble(i) - as;
            dst[i] = d * d;
        }
    } else {
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 d = f.elemAsDouble(i) - a.elemAsDouble(i);
            dst[i] = d * d;
        }
    }
    const keel::i32 dResolved = resolveDim(diff, dim, "rmse");
    return applyAlongDim(diff, dResolved,
        [](keel::usize, const keel::f64 *s, keel::usize k) -> keel::f64 {
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            keel::f64 sum = 0.0;
            for (keel::usize i = 0; i < k; ++i) sum += s[i];
            return keel::sqrt(sum / keel::as<keel::f64>(k));
        }, mr);
}

Value mape(const Value &f, const Value &a, keel::i32 dim, keel::Allocator *mr)
{
    mape_argcheck(f, a);
    const keel::usize n = keel::max(f.numel(), a.numel());
    auto pct = (f.numel() >= a.numel())
                  ? createLike(f, ValueType::DOUBLE, mr)
                  : createLike(a, ValueType::DOUBLE, mr);
    keel::f64 *dst = pct.doubleDataMut();

    if (f.isScalar()) {
        const keel::f64 fs = f.toScalar();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 ai = a.elemAsDouble(i);
            dst[i] = keel::abs((ai - fs) / ai) * 100.0;
        }
    } else if (a.isScalar()) {
        const keel::f64 as = a.toScalar();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 fi = f.elemAsDouble(i);
            dst[i] = keel::abs((as - fi) / as) * 100.0;
        }
    } else {
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 fi = f.elemAsDouble(i);
            const keel::f64 ai = a.elemAsDouble(i);
            dst[i] = keel::abs((ai - fi) / ai) * 100.0;
        }
    }

    const keel::i32 dResolved = resolveDim(pct, dim, "mape");
    return applyAlongDim(pct, dResolved,
        [](keel::usize, const keel::f64 *s, keel::usize k) -> keel::f64 {
            if (k == 0) return keel::Limits<keel::f64>::quiet_nan();
            keel::f64 sum = 0.0;
            for (keel::usize i = 0; i < k; ++i) sum += s[i];
            return sum / keel::as<keel::f64>(k);
        }, mr);
}

ErrorMetricOpts parseErrorMetricOpts(keel::ArrayRef<Value> tail,
                                     keel::usize start, bool forMape,
                                     const Value &F, const Value &A,
                                     keel::usize dimLen, const char *fn)
{
    ErrorMetricOpts o;
    static constexpr keel::StringRef kNanFlags[] = {
        "omitnan", "includenan", "omitmissing", "includemissing"};
    static constexpr keel::StringRef kZeroFlags[] = {"omitzero", "includezero"};
    auto matchFamily = [](const Value &v, keel::ArrayRef<keel::StringRef> list) {
        keel::String low;
        if (v.isChar() || v.isString()) {
            low = v.toString();
            low.to_ascii_lower_in_place();
        }
        keel::i32 hit = -1; keel::i32 cnt = 0;
        const keel::StringRef lref = low.as_ref();
        for (keel::usize i = 0; i < list.size(); ++i)
            if (lref.size() <= list[i].size() && list[i].substr(0, lref.size()) == lref) {
                ++cnt; hit = keel::as<keel::i32>(i);
            }
        return keel::Pair<keel::i32, keel::i32>(hit, cnt);
    };
    keel::usize i = start;
    for (keel::i32 flagPos = 0; flagPos < (forMape ? 2 : 1); ++flagPos) {
        if (i >= tail.size() || !(tail[i].isChar() || tail[i].isString()))
            break;
        const auto nanM = matchFamily(tail[i], keel::ArrayRef<keel::StringRef>(kNanFlags));
        const auto zeroM = matchFamily(tail[i], keel::ArrayRef<keel::StringRef>(kZeroFlags));
        const keel::i32 total = nanM.second + zeroM.second;
        if (total == 0) {
            if (i + 1 >= tail.size()) {
                keel::String rawFlag = tail[i].toString();
                throw Error(keel::format("{}: unrecognized flag '{}' (expected omitnan, "
                                         "includenan{}; prefixes allowed)",
                                         fn, rawFlag.as_ref(),
                                         forMape ? ", omitzero, includezero" : ""),
                            0, 0, fn, "",
                            keel::format("numkit:{}{}", fn,
                                         forMape ? ":unknownFlagMape" : ":unknownFlag"));
            }
            break;
        }
        if (forMape && total > 1) {
            keel::String rawFlag = tail[i].toString();
            throw Error(keel::format("{}: ambiguous flag '{}' (matches several of "
                                     "omitnan, includenan, omitmissing, includemissing, "
                                     "omitzero, includezero)",
                                     fn, rawFlag.as_ref()),
                        0, 0, fn, "",
                        keel::format("numkit:{}:unknownFlagMape", fn));
        }
        if (nanM.second == 1)
            o.omitnan = o.omitnan || (nanM.first == 0 || nanM.first == 2);
        else if (zeroM.second == 1)
            o.omitzero = o.omitzero || (zeroM.first == 0);
        ++i;
    }

    static constexpr keel::StringRef kWNames[] = {"weights"};
    keel::String badWId = keel::format("numkit:{}:badWeights", fn);
    argcheck::forEachNvPair(
        tail, i, keel::ArrayRef<keel::StringRef>(kWNames), fn,
        badWId.as_ref(),
        [&](keel::usize, const Value &w) {
            if (!w.isNumeric() || w.isComplex() ||
                (w.type() != ValueType::DOUBLE && w.type() != ValueType::SINGLE))
                throw Error(keel::format("{}: Weights must be a double "
                                         "or single array of real nonnegative values "
                                         "(got {})", fn, mtypeName(w.type())),
                            0, 0, fn, "",
                            keel::format("numkit:{}:invalidWeight", fn));
            for (keel::usize k = 0; k < w.numel(); ++k) {
                const keel::f64 wv = w.elemAsDouble(k);
                if (o.omitnan ? (wv < 0.0) : !(wv >= 0.0))
                    throw Error(keel::format("{}: Weights must be "
                                             "nonnegative (got {})", fn, wv),
                                0, 0, fn, "",
                                keel::format("numkit:{}:invalidWeight", fn));
            }
            const keel::usize dn = keel::max(F.numel(), A.numel());
            const bool okSize =
                (w.numel() == dn) ||
                (w.dims().isVector() && w.numel() == dimLen) ||
                (w.numel() == A.numel()) || (w.numel() == F.numel());
            if (!okSize)
                throw Error(keel::format("{}: Weights must have the same "
                                         "size as the inputs or be a vector of length {} "
                                         "along the operating dimension", fn, dimLen),
                            0, 0, fn, "",
                            keel::format("numkit:{}:invalidWeight", fn));
            o.weights = &w;
        });
    return o;
}

Value rmse(const Value &f, const Value &a, keel::i32 dim, const ErrorMetricOpts &o,
           keel::Allocator *mr)
{
    const char *fn = "rmse";
    argcheck::requireClassSet(
        f, argcheck::classMaskOf(argcheck::ClsDbl) |
              argcheck::classMaskOf(argcheck::ClsSgl) |
              argcheck::classMaskOf(argcheck::ClsCpx),
        fn, "F");
    argcheck::requireClassSet(
        a, argcheck::classMaskOf(argcheck::ClsDbl) |
              argcheck::classMaskOf(argcheck::ClsSgl) |
              argcheck::classMaskOf(argcheck::ClsCpx),
        fn, "A");
    const bool single = (f.type() == ValueType::SINGLE || a.type() == ValueType::SINGLE);
    const keel::usize n = keel::max(f.numel(), a.numel());
    keel::ArenaTemp sc = keel::get_scratch(mr);
    keel::Array<keel::f64> X(n, 0.0, sc.allocator());
    const bool fCpx = f.type() == ValueType::COMPLEX;
    const bool aCpx = a.type() == ValueType::COMPLEX;
    for (keel::usize i = 0; i < n; ++i) {
        keel::f64 dr, di = 0.0;
        if (fCpx || aCpx) {
            const keel::c64 fz = fCpx ? f.complexData()[f.numel() == 1 ? 0 : i]
                                      : keel::c64(f.elemAsDouble(f.numel() == 1 ? 0 : i), 0.0);
            const keel::c64 az = aCpx ? a.complexData()[a.numel() == 1 ? 0 : i]
                                      : keel::c64(a.elemAsDouble(a.numel() == 1 ? 0 : i), 0.0);
            dr = az.real() - fz.real();
            di = az.imag() - fz.imag();
        } else {
            dr = a.elemAsDouble(a.numel() == 1 ? 0 : i) -
                 f.elemAsDouble(f.numel() == 1 ? 0 : i);
        }
        X[i] = dr * dr + di * di;
    }
    const bool omit = o.omitnan;
    const keel::i32 d = (dim == 0) ? 1 : dim;
    const auto &fd = f.dims();
    const keel::usize r = keel::as<keel::usize>(fd.dim(0));
    const keel::usize c = (fd.ndim() >= 2)
        ? keel::as<keel::usize>(fd.numel() / keel::max<keel::usize>(r, 1)) : 1;
    const bool vecInput = (f.dims().isVector() || f.isScalar()) &&
                          (a.dims().isVector() || a.isScalar());
    if (vecInput) {
        const keel::f64 *wd = o.weights ? o.weights->doubleData() : nullptr;
        const keel::f64 v = keel::sqrt(reduceMetricRun(X.data(), wd, n, omit, false));
        return single ? narrowToSingle(Value::scalar(v, mr), mr)
                      : Value::scalar(v, mr);
    }
    const bool along2 = (d == 2);
    const keel::usize runLen = along2 ? c : r;
    const keel::usize nRuns = along2 ? r : c;
    Value R = Value::matrix(along2 ? r : 1, along2 ? 1 : c, ValueType::DOUBLE, mr);
    keel::f64 *rd = R.doubleDataMut();
    keel::Array<keel::f64> run(runLen, sc.allocator());
    for (keel::usize k = 0; k < nRuns; ++k) {
        for (keel::usize j = 0; j < runLen; ++j) {
            const keel::usize lin = along2 ? k + j * r : k * runLen + j;
            run[j] = X[lin];
        }
        const keel::f64 *wd = nullptr;
        if (o.weights) {
            if (o.weights->numel() == n)
                wd = o.weights->doubleData() + (along2 ? 0 : k * runLen);
            else
                wd = o.weights->doubleData();
        }
        keel::f64 v = reduceMetricRun(run.data(), wd, runLen, omit, false);
        rd[k] = keel::sqrt(v);
    }
    if (single) R = narrowToSingle(keel::move(R), mr);
    return R;
}

Value mape(const Value &f, const Value &a, keel::i32 dim, const ErrorMetricOpts &o,
           keel::Allocator *mr)
{
    const char *fn = "mape";
    argcheck::requireClassSet(
        f, argcheck::classMaskOf(argcheck::ClsDbl) |
              argcheck::classMaskOf(argcheck::ClsSgl) |
              argcheck::classMaskOf(argcheck::ClsCpx),
        fn, "F");
    argcheck::requireClassSet(
        a, argcheck::classMaskOf(argcheck::ClsDbl) |
              argcheck::classMaskOf(argcheck::ClsSgl) |
              argcheck::classMaskOf(argcheck::ClsCpx),
        fn, "A");
    const bool single = (f.type() == ValueType::SINGLE || a.type() == ValueType::SINGLE);
    const keel::usize n = keel::max(f.numel(), a.numel());
    keel::ArenaTemp sc = keel::get_scratch(mr);
    keel::Array<keel::f64> X(n, 0.0, sc.allocator());
    keel::Array<keel::u8> madeNaN(n, 0, sc.allocator());
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 fi = f.elemAsDouble(f.numel() == 1 ? 0 : i);
        const keel::f64 ai = a.elemAsDouble(a.numel() == 1 ? 0 : i);
        X[i] = keel::abs(ai - fi) / keel::abs(ai);
        if (o.omitzero && !keel::is_finite(X[i]) && keel::is_finite(ai - fi))
            madeNaN[i] = 1;
    }
    if (o.omitzero)
        for (keel::usize i = 0; i < n; ++i)
            if (madeNaN[i]) X[i] = keel::Limits<keel::f64>::quiet_nan();
    const bool omit = o.omitnan || o.omitzero;
    const bool vecInput = (f.dims().isVector() || f.isScalar()) &&
                          (a.dims().isVector() || a.isScalar());
    if (vecInput) {
        const keel::f64 *wd = o.weights ? o.weights->doubleData() : nullptr;
        keel::f64 v = reduceMetricRun(X.data(), wd, n, omit, false) * 100.0;
        return single ? narrowToSingle(Value::scalar(v, mr), mr)
                      : Value::scalar(v, mr);
    }
    const keel::i32 d = (dim == 0) ? 1 : dim;
    const auto &fd = f.dims();
    const keel::usize r = keel::as<keel::usize>(fd.dim(0));
    const keel::usize c = (fd.ndim() >= 2)
        ? keel::as<keel::usize>(fd.numel() / keel::max<keel::usize>(r, 1)) : 1;
    const bool along2 = (d == 2);
    const keel::usize runLen = along2 ? c : r;
    const keel::usize nRuns = along2 ? r : c;
    Value R = Value::matrix(along2 ? r : 1, along2 ? 1 : c, ValueType::DOUBLE, mr);
    keel::f64 *rd = R.doubleDataMut();
    keel::Array<keel::f64> run(runLen, sc.allocator());
    for (keel::usize k = 0; k < nRuns; ++k) {
        bool anyMade = false;
        for (keel::usize j = 0; j < runLen; ++j) {
            const keel::usize lin = along2 ? k + j * r : k * runLen + j;
            run[j] = X[lin];
            anyMade = anyMade || (madeNaN[lin] != 0);
        }
        const keel::f64 *wd = nullptr;
        if (o.weights) {
            if (o.weights->numel() == n)
                wd = o.weights->doubleData() + (along2 ? 0 : k * runLen);
            else
                wd = o.weights->doubleData();
        }
        keel::f64 v;
        if (!omit) {
            bool anyNaN = false;
            for (keel::f64 xj : run) anyNaN = anyNaN || keel::is_nan(xj);
            v = anyNaN ? keel::Limits<keel::f64>::quiet_nan()
                       : reduceMetricRun(run.data(), wd, runLen, false, false);
        } else {
            v = reduceMetricRun(run.data(), wd, runLen, true, anyMade);
        }
        rd[k] = v * 100.0;
    }
    if (single) R = narrowToSingle(keel::move(R), mr);
    return R;
}

} // namespace numkit::stats
