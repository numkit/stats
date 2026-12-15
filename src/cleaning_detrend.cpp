// cleaning_detrend.cpp — Polynomial and breakpoint detrending.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

#include "stats_internal.hpp"

namespace numkit::stats {
namespace {

inline constexpr argcheck::ClassMask kFloatComplex =
    argcheck::classMaskOf(argcheck::ClsDbl) |
    argcheck::classMaskOf(argcheck::ClsSgl) |
    argcheck::classMaskOf(argcheck::ClsCpx);

bool startsWithAscii(keel::StringRef text, keel::StringRef prefix) noexcept
{
    return prefix.size() <= text.size() && text.substr(0u, prefix.size()) == prefix;
}

} // namespace

Value detrend(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::requireClassSet(a, kFloatComplex, "detrend", "A");

    keel::i32 polyDeg = 1;
    bool bpLogical = false;
    keel::Array<keel::usize> bpLogIdx;
    keel::Array<keel::f64> bp;
    bool omitNan = false;
    bool continuity = true;
    const Value *samplePointsRaw = nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    keel::usize i = 0u;
    if (!opts.empty()) {
        const Value &a0 = opts[0];
        if (a0.isText()) {
            keel::String low = a0.toString();
            low.to_ascii_lower_in_place();
            const keel::StringRef lr = low.as_ref();
            if (lr.size() >= 4u && startsWithAscii("constant", lr)) {
                polyDeg = 0;
                i = 1u;
            } else if (!lr.empty() && startsWithAscii("linear", lr)) {
                polyDeg = 1;
                i = 1u;
            }
        } else if (a0.isNumeric() || a0.isLogical()) {
            const keel::f64 dv = a0.numel() == 1u ? a0.toScalar() : -1.0;
            if (a0.isComplex() || a0.numel() != 1u ||
                (!a0.isLogical() && (dv < 0.0 || keel::floor(dv) != dv))) {
                throw Error("detrend: polynomial degree must be a non-negative "
                            "integer scalar, 'constant', or 'linear'",
                            0, 0, "detrend", "", "numkit:detrend:invalidTrendInput");
            }
            polyDeg = keel::as<keel::i32>(dv);
            i = 1u;
        } else {
            throw Error("detrend: polynomial degree must be a non-negative "
                        "integer scalar, 'constant', or 'linear'",
                        0, 0, "detrend", "", "numkit:detrend:invalidTrendInput");
        }
    }

    if (i < opts.size() && !opts[i].isText()) {
        const Value &b = opts[i];
        if (b.isLogical()) {
            bpLogical = true;
            keel::Array<keel::usize> allIdx(b.numel(), scratch.allocator());
            keel::iota(allIdx.begin(), allIdx.end(), keel::usize{0});
            bpLogIdx.resize(b.numel());
            const keel::usize nBp = keel::vmath::compact_mask(
                allIdx.as_ref(), keel::ArrayRef<keel::u8>(b.logicalSpan().data(), b.numel()), bpLogIdx.as_mut_ref());
            bpLogIdx.resize(nBp);
        } else if (b.isNumeric() && !b.isComplex()) {
            bp = coerce::toDoubleArray(b, scratch.allocator());
        } else {
            throw Error("detrend: breakpoints must be a real numeric or logical vector of sample positions",
                        0, 0, "detrend", "", "numkit:detrend:breakpointsInvalid");
        }
        ++i;
    }

    if (i < opts.size() && opts[i].isText()) {
        keel::String f = opts[i].toString();
        f.to_ascii_lower_in_place();
        const keel::StringRef fr = f.as_ref();
        if (startsWithAscii("omitnan", fr) || startsWithAscii("omitmissing", fr)) {
            omitNan = true;
            ++i;
        } else if (startsWithAscii("includenan", fr) || startsWithAscii("includemissing", fr)) {
            ++i;
        }
    }

    if ((opts.size() - i) % 2u != 0u) {
        throw Error("detrend: each parameter name needs a value (unmatched name in the name-value list)",
                    0, 0, "detrend", "", "numkit:detrend:keyWithoutValue");
    }

    static constexpr keel::StringRef kDtNv[] = {
        "continuous", "samplepoints", "datavariables", "replacevalues"};
    argcheck::forEachNvPair(
        opts, i, keel::ArrayRef<keel::StringRef>(kDtNv), "detrend", "numkit:detrend:parseFlags",
        [&](keel::usize idx, const Value &v) {
            if (idx == 0u) {
                continuity = !((v.isLogical() || v.isNumeric()) && v.numel() == 1u && v.toScalar() == 0.0);
            } else if (idx == 1u) {
                samplePointsRaw = &v;
            } else {
                throw Error(keel::format("detrend: '{}' is supported only for table inputs", kDtNv[idx]),
                            0, 0, "detrend", "", "numkit:detrend:tableOnly");
            }
        });

    const Dims &d = a.dims();
    const bool isRow = (d.ndim() == 2 && d.dim(0) == 1u);
    const keel::usize nLen = isRow ? a.numel() : d.dim(0);
    const keel::usize nCols = isRow ? 1u : (a.numel() / keel::max<keel::usize>(nLen, 1u));
    const bool single = (a.type() == ValueType::SINGLE || a.type() == ValueType::COMPLEX_SINGLE);
    const bool complex = a.isComplex();

    keel::Array<keel::f64> sVec(nLen, scratch.allocator());
    keel::f64 minS = 1.0;
    if (samplePointsRaw) {
        keel::Array<keel::f64> sp = detail::validateSamplePts(
            *samplePointsRaw, nLen, a.isEmpty(), true, "detrend", scratch.allocator());
        minS = sp.empty() ? 0.0 : sp[0];
        keel::transform(sp.as_ref(), [minS](keel::f64 v) { return v - minS; }, sVec.as_mut_ref());
    } else {
        keel::iota(sVec.begin(), sVec.end(), 0.0);
    }

    keel::Array<keel::f64> rawKnots(scratch.allocator());
    if (bpLogical) {
        const keel::usize keepCount = keel::lower_bound(bpLogIdx.as_ref(), nLen);
        rawKnots.resize(keepCount);
        keel::vmath::gather(sVec.as_ref(), bpLogIdx.as_ref().slice(0u, keepCount), rawKnots.as_mut_ref());
    } else if (!bp.empty()) {
        rawKnots.resize(bp.size());
        keel::transform(bp.as_ref(), [minS](keel::f64 v) { return v - minS; }, rawKnots.as_mut_ref());
    }
    const bool hasExplicitBp = bpLogical || !bp.empty();

    Value out = Value::forDims(d, complex ? ValueType::COMPLEX : single ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (a.numel() == 0u) return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), single, mr);

    const Dims runDims(isRow ? 1u : nLen, isRow ? nLen : nCols);
    auto runDetrend = [&](keel::ArrayRef<keel::f64> srcRe, keel::MutArrayRef<keel::f64> dstRe) {
        numkit::transformSlicesAlongDim<keel::f64, keel::f64>(
            runDims, isRow ? 2 : 1, nLen, srcRe, dstRe,
            [&](keel::usize, keel::ArrayRef<keel::f64> inSlice, keel::MutArrayRef<keel::f64> outSlice) {
                keel::discard(stem::stats::detrend_1d(inSlice, sVec.as_ref(), polyDeg, rawKnots.as_ref(),
                                              hasExplicitBp, omitNan, continuity, outSlice, scratch.allocator()));
            });
    };

    if (complex) {
        const keel::usize total = a.numel();
        keel::Array<keel::f64> inRe(total, scratch.allocator()), inIm(total, scratch.allocator());
        keel::Array<keel::f64> outRe(total, scratch.allocator()), outIm(total, scratch.allocator());
        keel::vmath::unpack_complex(coerce::viewComplex(a, scratch).data(), inRe.data(), inIm.data(), total);
        runDetrend(inRe.as_ref(), outRe.as_mut_ref());
        runDetrend(inIm.as_ref(), outIm.as_mut_ref());
        keel::vmath::pack_complex(outRe.data(), outIm.data(), out.dataMut<keel::c64>(), total);
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), single, mr);
    } else if (single) {
        const keel::usize total = a.numel();
        keel::Array<keel::f64> outRe(total, scratch.allocator());
        runDetrend(coerce::viewDouble(a, scratch), outRe.as_mut_ref());
        keel::vmath::convert<keel::f64, keel::f32>(outRe.data(), out.dataMut<keel::f32>(), total);
    } else {
        runDetrend(coerce::viewDouble(a, scratch), out.spanMut<keel::f64>());
    }
    return out;
}

} // namespace numkit::stats
