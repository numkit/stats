// modules/stats/src/descriptive/correlation_shared.hpp
//
// Shared MATLAB option types and Value conversion helpers for corr.cpp and partialcorr.cpp.

#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/stats/descriptive/descriptive.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "descriptive/descriptive_extras_detail.hpp"

namespace numkit::stats::corr_detail {

using argcheck::ClsDbl;
using argcheck::ClsSgl;
using argcheck::classMaskOf;

inline constexpr argcheck::ClassMask kFloatReal =
    classMaskOf(ClsDbl) | classMaskOf(ClsSgl);

enum class CorrType { Pearson, Kendall, Spearman };
enum class CorrRows { All, Complete, Pairwise };
enum class CorrTail { Left, Both, Right };

inline constexpr keel::f64 kNaN = keel::Limits<keel::f64>::quiet_nan();
inline constexpr keel::f64 kInf = keel::Limits<keel::f64>::infinity();

inline CorrTail parseTailChoice(const Value &v, keel::StringRef fn)
{
    static constexpr keel::StringRef kTail[] = {"left", "both", "right"};
    static constexpr keel::StringRef kAlias[] = {"lt", "ne", "gt"};
    keel::i32 m = argcheck::matchStringChoice(v, keel::ArrayRef<keel::StringRef>(kTail));
    if (auto t = keel::try_enum(m, CorrTail::Left, CorrTail::Right)) return *t;
    m = argcheck::matchStringChoice(v, keel::ArrayRef<keel::StringRef>(kAlias));
    if (auto t = keel::try_enum(m, CorrTail::Left, CorrTail::Right)) return *t;
    keel::String vStr = v.toString();
    throw Error(keel::format("{}: Tail must be 'left', 'both', or 'right' "
                             "(aliases 'lt', 'ne', 'gt'), got '{}'.",
                             fn, vStr.as_ref()),
                0, 0, fn, "", keel::format("numkit:{}:unknownTail", fn));
}

inline keel::usize corrRowsOf(const Value &X)
{
    return keel::as<keel::usize>(X.dims().dim(0));
}

inline keel::usize corrColsOf(const Value &X)
{
    return (X.dims().ndim() >= 2) ? keel::as<keel::usize>(X.dims().dim(1)) : 1;
}

inline stem::stats::CorrTail toKeelTail(CorrTail tail) noexcept
{
    switch (tail) {
    case CorrTail::Both:  return stem::stats::CorrTail::Both;
    case CorrTail::Right: return stem::stats::CorrTail::Right;
    case CorrTail::Left:  return stem::stats::CorrTail::Left;
    }
    return stem::stats::CorrTail::Both;
}

inline keel::f64 corrPearsonTailP(CorrTail tail, keel::f64 r, keel::usize n,
                                  keel::Allocator * /*mr*/) noexcept
{
    return stem::stats::corr_pearson_pval(toKeelTail(tail), r, n);
}

inline bool allFinite(const Value &X)
{
    const keel::usize cnt = X.numel();
    for (keel::usize k = 0; k < cnt; ++k)
        if (!keel::is_finite(X.elemAsDouble(k))) return false;
    return true;
}

inline Value nanMatrix(keel::usize r, keel::usize c, bool single, keel::Allocator *mr)
{
    Value out = single ? Value::matrix(r, c, ValueType::SINGLE, mr)
                       : Value::matrix(r, c, ValueType::DOUBLE, mr);
    const keel::usize cnt = r * c;
    for (keel::usize k = 0; k < cnt; ++k) {
        if (single) out.singleDataMut()[k] = keel::Limits<keel::f32>::quiet_nan();
        else        out.doubleDataMut()[k] = kNaN;
    }
    return out;
}

inline Value castToSingle(const Value &X, keel::Allocator *mr)
{
    const keel::usize r = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize c = keel::as<keel::usize>(X.dims().dim(1));
    Value out = Value::matrix(r, c, ValueType::SINGLE, mr);
    const keel::usize cnt = r * c;
    for (keel::usize k = 0; k < cnt; ++k)
        out.singleDataMut()[k] = keel::as<keel::f32>(X.elemAsDouble(k));
    return out;
}

inline Value asComputeDouble(const Value &X, keel::Allocator *mr)
{
    if (X.type() == ValueType::DOUBLE || X.type() == ValueType::COMPLEX)
        return X;
    const keel::usize r = keel::as<keel::usize>(X.dims().dim(0));
    const keel::usize c = keel::as<keel::usize>(X.dims().dim(1));
    Value out = Value::matrix(r, c, ValueType::DOUBLE, mr);
    const keel::usize cnt = r * c;
    for (keel::usize k = 0; k < cnt; ++k)
        out.doubleDataMut()[k] = X.elemAsDouble(k);
    return out;
}

} // namespace numkit::stats::corr_detail
