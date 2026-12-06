// modules/stats/src/descriptive/cleaning_shared.hpp
//
// Shared MATLAB argument gates and SamplePoints / Window parsers for
// outliers.cpp, fillmissing.cpp, and missing_rm_detrend.cpp.

#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/string.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include "descriptive_detail.hpp"
#include "descriptive_extras_detail.hpp"

namespace numkit::stats::cleaning_detail {

using argcheck::ClsCpx;
using argcheck::ClsDbl;
using argcheck::ClsSgl;
using argcheck::classMaskOf;

inline constexpr argcheck::ClassMask kFloatComplex =
    classMaskOf(ClsDbl) | classMaskOf(ClsSgl) | classMaskOf(ClsCpx);
inline constexpr argcheck::ClassMask kFloatReal =
    classMaskOf(ClsDbl) | classMaskOf(ClsSgl);

inline keel::String lowerCopy(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

inline bool startsWith(keel::StringRef text, keel::StringRef prefix)
{
    return prefix.size() <= text.size() && text.substr(0, prefix.size()) == prefix;
}

inline bool isStringValue(const Value &v)
{
    return v.isChar() || v.isString();
}

inline void parseWindowHalfSpans(const Value &wl, const char *fn, keel::i64 &hb, keel::i64 &hf,
                                 keel::f64 *hbSpan = nullptr, keel::f64 *hfSpan = nullptr,
                                 bool *twoElem = nullptr)
{
    const bool numeric = wl.isNumeric() && !wl.isComplex();
    auto bad = [&]() {
        throw Error(keel::format("{}: window length must be a positive "
                                 "scalar or a 2-element nonnegative [back forward] "
                                 "vector of finite values", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidWindow", fn));
    };
    if (!(numeric || wl.isLogical())) bad();
    if (wl.numel() == 1) {
        const keel::f64 k = wl.elemAsDouble(0);
        if (!(k > 0.0) || !keel::is_finite(k)) bad();
        const keel::i64 ki = keel::as<keel::i64>(k);
        if (ki % 2 == 1) { hb = hf = (ki - 1) / 2; }
        else             { hb = ki / 2; hf = ki / 2 - 1; }
        if (hbSpan) *hbSpan = 0.5 * k;
        if (hfSpan) *hfSpan = 0.5 * k;
        if (twoElem) *twoElem = false;
    } else if (wl.numel() == 2) {
        const keel::f64 b = wl.elemAsDouble(0), f = wl.elemAsDouble(1);
        if (b < 0.0 || f < 0.0 || !keel::is_finite(b) || !keel::is_finite(f)) bad();
        hb = keel::as<keel::i64>(b);
        hf = keel::as<keel::i64>(f);
        if (hbSpan) *hbSpan = b;
        if (hfSpan) *hfSpan = f;
        if (twoElem) *twoElem = true;
    } else {
        bad();
    }
}

inline keel::Array<keel::f64> validateSamplePoints(const Value &sp, keel::usize expectedLen,
                                                   bool arrayIsEmpty, bool floatOnly,
                                                   const char *fn)
{
    const bool isFloat = (sp.type() == ValueType::DOUBLE || sp.type() == ValueType::SINGLE);
    if (floatOnly && !isFloat)
        throw Error(keel::format("{}: 'SamplePoints' must be a floating-point vector", fn),
                    0, 0, fn, "",
                    keel::format("numkit:{}:samplePointsInvalidDatatype", fn));
    if (arrayIsEmpty) {
        if (sp.isNumeric() && !sp.isEmpty())
            throw Error(keel::format("{}: 'SamplePoints' length must match the operating dimension", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:samplePointsLength", fn));
        return {};
    }
    if ((!sp.dims().isVector() && !sp.isEmpty()) || !sp.isNumeric())
        throw Error(keel::format("{}: 'SamplePoints' must be a numeric vector", fn),
                    0, 0, fn, "",
                    keel::format("numkit:{}:samplePointsInvalidDatatype", fn));
    if (sp.numel() != expectedLen)
        throw Error(keel::format("{}: 'SamplePoints' length ({}) must match the operating dimension ({})",
                                 fn, sp.numel(), expectedLen),
                    0, 0, fn, "",
                    keel::format("numkit:{}:samplePointsLength", fn));
    if (sp.isComplex())
        throw Error(keel::format("{}: 'SamplePoints' must be real", fn),
                    0, 0, fn, "",
                    keel::format("numkit:{}:samplePointsComplex", fn));
    keel::Array<keel::f64> out(expectedLen);
    for (keel::usize j = 0; j < expectedLen; ++j) {
        const keel::f64 v = sp.elemAsDouble(j);
        if (!keel::is_finite(v))
            throw Error(keel::format("{}: 'SamplePoints' must contain finite values", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:samplePointsNonFinite", fn));
        out[j] = v;
    }
    for (keel::usize j = 1; j < expectedLen; ++j) {
        if (out[j] == out[j - 1])
            throw Error(keel::format("{}: 'SamplePoints' must contain unique values", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:samplePointsDuplicate", fn));
        if (out[j] < out[j - 1])
            throw Error(keel::format("{}: 'SamplePoints' must be sorted in strictly increasing order", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:samplePointsSorted", fn));
    }
    return out;
}

} // namespace numkit::stats::cleaning_detail
