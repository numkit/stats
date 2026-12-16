// src/dist_objects.cpp — Distribution objects & generic dispatch (makedist, truncate, cdf, pdf, icdf, random).

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/stats.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/stats.h>

#include "stats_internal.hpp"

namespace numkit::stats {
namespace {

inline Value argOrUnset(keel::ArrayRef<Value> opts, keel::usize idx) noexcept
{
    return (idx < opts.size()) ? opts[idx] : Value();
}

inline bool isUpperText(const Value &v)
{
    return argcheck::isTextScalar(v) && v.asStringRef().equals_ignore_ascii_case("upper");
}

inline keel::ArrayRef<Value> stripUpper(keel::ArrayRef<Value> opts, bool &upper)
{
    upper = false;
    if (opts.empty()) return opts;
    if (isUpperText(opts[opts.size() - 1u])) {
        upper = true;
        return opts.slice(0u, opts.size() - 1u);
    }
    return opts;
}

inline void requireMinParams(keel::ArrayRef<Value> opts, keel::usize minP, keel::StringRef fn)
{
    if (opts.size() < minP) {
        throw Error(keel::format("{}: not enough input arguments.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:nargin", fn));
    }
}

// ── Generic Dispatch Trampolines ────────────────────────────────────────────

template <Value (*Fn)(const Value &, const Value &, keel::Allocator *)>
Value pdfReq1(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 1u, "pdf");
    return Fn(x, opts[0], mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::Allocator *)>
Value pdfOpt2(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return Fn(x, argOrUnset(opts, 0u), argOrUnset(opts, 1u), mr);
}

template <Value (*Fn)(const Value &, const Value &, keel::Allocator *)>
Value pdfOpt1(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return Fn(x, argOrUnset(opts, 0u), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::Allocator *)>
Value pdfReq2(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "pdf");
    return Fn(x, opts[0], opts[1], mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, keel::Allocator *)>
Value pdfReq2Opts(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "pdf");
    return Fn(x, opts[0], opts[1], opts.slice(2u), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value pdfReq3(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 3u, "pdf");
    return Fn(x, opts[0], opts[1], opts[2], mr);
}

template <Value (*Fn)(const Value &, keel::ArrayRef<Value>, keel::Allocator *)>
Value cdfOpts(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return Fn(x, opts, mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::Allocator *)>
Value cdfFlag1(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 1u, "cdf");
    return Fn(x, opts[0], argOrUnset(opts, 1u), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value cdfFlag2(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "cdf");
    return Fn(x, opts[0], opts[1], argOrUnset(opts, 2u), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value cdfFlag3(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 3u, "cdf");
    return Fn(x, opts[0], opts[1], opts[2], argOrUnset(opts, 3u), mr);
}

Value cdfBetaWrap(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "cdf");
    return betacdf(x, opts[0], opts[1], opts.slice(2u), mr);
}

Value cdfGamWrap(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 1u, "cdf");
    return gamcdf(x, opts[0], argOrUnset(opts, 1u), argOrUnset(opts, 2u), argOrUnset(opts, 3u), mr);
}

template <Value (*Fn)(const Value &, const Value &, keel::Allocator *)>
Value icdfReq1(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 1u, "icdf");
    return Fn(p, opts[0], mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::Allocator *)>
Value icdfOpt2(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return Fn(p, argOrUnset(opts, 0u), argOrUnset(opts, 1u), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value icdfOpt1Pcov(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return Fn(p, argOrUnset(opts, 0u), Value(), Value(), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value icdfOpt2Pcov(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return Fn(p, argOrUnset(opts, 0u), argOrUnset(opts, 1u), Value(), Value(), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::Allocator *)>
Value icdfReq2(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "icdf");
    return Fn(p, opts[0], opts[1], mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value icdfReq2Pcov(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "icdf");
    return Fn(p, opts[0], opts[1], Value(), Value(), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, keel::Allocator *)>
Value icdfReq2Opts(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 2u, "icdf");
    return Fn(p, opts[0], opts[1], opts.slice(2u), mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, const Value &, keel::Allocator *)>
Value icdfReq3(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 3u, "icdf");
    return Fn(p, opts[0], opts[1], opts[2], mr);
}

template <Value (*Fn)(const Value &, keel::ArrayRef<Value>, sys::RngContext *, keel::Allocator *)>
Value rnd1(const Value &p1, const Value &, const Value &,
           keel::ArrayRef<Value> sz, sys::RngContext *rng, keel::Allocator *mr)
{
    return Fn(p1, sz, rng, mr);
}

template <Value (*Fn)(const Value &, const Value &, keel::ArrayRef<Value>, sys::RngContext *, keel::Allocator *)>
Value rnd2(const Value &p1, const Value &p2, const Value &,
           keel::ArrayRef<Value> sz, sys::RngContext *rng, keel::Allocator *mr)
{
    return Fn(p1, p2, sz, rng, mr);
}

template <Value (*Fn)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, sys::RngContext *, keel::Allocator *)>
Value rnd3(const Value &p1, const Value &p2, const Value &p3,
           keel::ArrayRef<Value> sz, sys::RngContext *rng, keel::Allocator *mr)
{
    return Fn(p1, p2, p3, sz, rng, mr);
}

// ── tLocationScale Helpers ──────────────────────────────────────────────────

Value tlsPdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 3u, "pdf");
    return numkit::mapSameNumelDouble(
        [](keel::f64 xv, keel::f64 mu, keel::f64 sig, keel::f64 nu) {
            return (sig > 0.0) ? (stem::stats::t_pdf((xv - mu) / sig, nu) / sig)
                               : keel::Limits<keel::f64>::quiet_nan();
        },
        mr, "pdf", x, opts[0], opts[1], opts[2]);
}

Value tlsCdf(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    bool upper = false;
    const keel::ArrayRef<Value> a = stripUpper(opts, upper);
    requireMinParams(a, 3u, "cdf");
    Value out = numkit::mapSameNumelDouble(
        [](keel::f64 xv, keel::f64 mu, keel::f64 sig, keel::f64 nu) {
            return (sig > 0.0) ? stem::stats::t_cdf((xv - mu) / sig, nu)
                               : keel::Limits<keel::f64>::quiet_nan();
        },
        mr, "cdf", x, a[0], a[1], a[2]);
    if (upper) detail::applyUpperComplementInPlace(out);
    return out;
}

Value tlsIcdf(const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    requireMinParams(opts, 3u, "icdf");
    return numkit::mapSameNumelDouble(
        [](keel::f64 pv, keel::f64 mu, keel::f64 sig, keel::f64 nu) {
            return (sig > 0.0) ? (mu + sig * stem::stats::t_inv(pv, nu))
                               : keel::Limits<keel::f64>::quiet_nan();
        },
        mr, "icdf", p, opts[0], opts[1], opts[2]);
}

Value tlsRnd(const Value &p1, const Value &p2, const Value &p3,
             keel::ArrayRef<Value> sz, sys::RngContext *rng, keel::Allocator *mr)
{
    Value t = trnd(p3, sz, rng, mr);
    return numkit::mapSameNumelDouble(
        [](keel::f64 y, keel::f64 mu, keel::f64 sig) {
            return (sig >= 0.0) ? (mu + sig * y) : keel::Limits<keel::f64>::quiet_nan();
        },
        mr, "random", t, p1, p2);
}

// ── Static Distribution Table ───────────────────────────────────────────────

struct DistSpec {
    keel::i32 nparams;
    keel::f64 def1, def2, def3;
    keel::StringRef n1, n2, n3;
    Value (*evalPdf)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
    Value (*evalCdf)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
    Value (*evalIcdf)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
    Value (*evalRnd)(const Value &, const Value &, const Value &,
                     keel::ArrayRef<Value>, sys::RngContext *, keel::Allocator *);
};

constexpr DistSpec kSpecNorm{2, 0.0, 1.0, 0.0, "mu", "sigma", "",
    &pdfOpt2<normpdf>, &cdfOpts<normcdf>, &icdfOpt2Pcov<norminv>, &rnd2<normrnd>};
constexpr DistSpec kSpecLogn{2, 0.0, 1.0, 0.0, "mu", "sigma", "",
    &pdfOpt2<lognpdf>, &cdfOpts<logncdf>, &icdfOpt2Pcov<logninv>, &rnd2<lognrnd>};
constexpr DistSpec kSpecTls{3, 0.0, 1.0, 5.0, "mu", "sigma", "nu",
    &tlsPdf, &tlsCdf, &tlsIcdf, &tlsRnd};
constexpr DistSpec kSpecGam{2, 1.0, 1.0, 0.0, "a", "b", "",
    &pdfReq2<gampdf>, &cdfGamWrap, &icdfReq2Pcov<gaminv>, &rnd2<gamrnd>};
constexpr DistSpec kSpecBeta{2, 1.0, 1.0, 0.0, "a", "b", "",
    &pdfReq2<betapdf>, &cdfBetaWrap, &icdfReq2<betainv>, &rnd2<betarnd>};
constexpr DistSpec kSpecWbl{2, 1.0, 1.0, 0.0, "a", "b", "",
    &pdfOpt2<wblpdf>, &cdfOpts<wblcdf>, &icdfOpt2Pcov<wblinv>, &rnd2<wblrnd>};
constexpr DistSpec kSpecUnif{2, 0.0, 1.0, 0.0, "lower", "upper", "",
    &pdfOpt2<unifpdf>, &cdfOpts<unifcdf>, &icdfOpt2<unifinv>, &rnd2<unifrnd>};
constexpr DistSpec kSpecExp{1, 1.0, 0.0, 0.0, "mu", "", "",
    &pdfOpt1<exppdf>, &cdfOpts<expcdf>, &icdfOpt1Pcov<expinv>, &rnd1<exprnd>};
constexpr DistSpec kSpecPoiss{1, 1.0, 0.0, 0.0, "lambda", "", "",
    &pdfReq1<poisspdf>, &cdfFlag1<poisscdf>, &icdfReq1<poissinv>, &rnd1<poissrnd>};
constexpr DistSpec kSpecT{1, 1.0, 0.0, 0.0, "nu", "", "",
    &pdfReq1<tpdf>, &cdfFlag1<tcdf>, &icdfReq1<tinv>, &rnd1<trnd>};
constexpr DistSpec kSpecChi2{1, 1.0, 0.0, 0.0, "nu", "", "",
    &pdfReq1<chi2pdf>, &cdfFlag1<chi2cdf>, &icdfReq1<chi2inv>, &rnd1<chi2rnd>};
constexpr DistSpec kSpecRayl{1, 1.0, 0.0, 0.0, "b", "", "",
    &pdfReq1<raylpdf>, &cdfFlag1<raylcdf>, &icdfReq1<raylinv>, &rnd1<raylrnd>};
constexpr DistSpec kSpecBino{2, 1.0, 0.5, 0.0, "N", "p", "",
    &pdfReq2<binopdf>, &cdfFlag2<binocdf>, &icdfReq2<binoinv>, &rnd2<binornd>};
constexpr DistSpec kSpecEv{2, 0.0, 1.0, 0.0, "mu", "sigma", "",
    &pdfOpt2<evpdf>, &cdfOpts<evcdf>, &icdfOpt2Pcov<evinv>, &rnd2<evrnd>};
constexpr DistSpec kSpecGev{3, 0.0, 1.0, 0.0, "k", "sigma", "mu",
    &pdfReq3<gevpdf>, &cdfOpts<gevcdf>, &icdfReq3<gevinv>, &rnd3<gevrnd>};
constexpr DistSpec kSpecGp{3, 1.0, 1.0, 0.0, "k", "sigma", "theta",
    &pdfReq3<gppdf>, &cdfOpts<gpcdf>, &icdfReq3<gpinv>, &rnd3<gprnd>};
constexpr DistSpec kSpecUnid{1, 1.0, 0.0, 0.0, "N", "", "",
    &pdfReq1<unidpdf>, &cdfFlag1<unidcdf>, &icdfReq1<unidinv>, &rnd1<unidrnd>};
constexpr DistSpec kSpecGeo{1, 0.5, 0.0, 0.0, "p", "", "",
    &pdfReq1<geopdf>, &cdfFlag1<geocdf>, &icdfReq1<geoinv>, &rnd1<geornd>};
constexpr DistSpec kSpecNbin{2, 1.0, 0.5, 0.0, "R", "p", "",
    &pdfReq2<nbinpdf>, &cdfFlag2<nbincdf>, &icdfReq2<nbininv>, &rnd2<nbinrnd>};
constexpr DistSpec kSpecHyge{3, 1.0, 1.0, 1.0, "M", "K", "N",
    &pdfReq3<hygepdf>, &cdfFlag3<hygecdf>, &icdfReq3<hygeinv>, &rnd3<hygernd>};
constexpr DistSpec kSpecNaka{2, 1.0, 1.0, 0.0, "mu", "omega", "",
    &pdfReq2Opts<nakapdf>, &cdfOpts<nakacdf>, &icdfReq2Opts<nakainv>, &rnd2<nakarnd>};
constexpr DistSpec kSpecRice{2, 0.0, 1.0, 0.0, "s", "sigma", "",
    &pdfReq2Opts<ricepdf>, &cdfOpts<ricecdf>, &icdfReq2Opts<riceinv>, &rnd2<ricernd>};
constexpr DistSpec kSpecNcx2{2, 1.0, 0.0, 0.0, "nu", "delta", "",
    &pdfReq2<ncx2pdf>, &cdfFlag2<ncx2cdf>, &icdfReq2<ncx2inv>, &rnd2<ncx2rnd>};
constexpr DistSpec kSpecNct{2, 1.0, 0.0, 0.0, "nu", "delta", "",
    &pdfReq2<nctpdf>, &cdfFlag2<nctcdf>, &icdfReq2<nctinv>, &rnd2<nctrnd>};
constexpr DistSpec kSpecF{2, 1.0, 1.0, 0.0, "nu1", "nu2", "",
    &pdfReq2<fpdf>, &cdfFlag2<fcdf>, &icdfReq2<finv>, &rnd2<frnd>};
constexpr DistSpec kSpecNcf{3, 1.0, 1.0, 0.0, "nu1", "nu2", "delta",
    &pdfReq3<ncfpdf>, &cdfFlag3<ncfcdf>, &icdfReq3<ncfinv>, &rnd3<ncfrnd>};

struct DistAlias {
    keel::StringRef name;
    const DistSpec *spec;
};

constexpr DistAlias kDistAliases[] = {
    {"normal", &kSpecNorm}, {"norm", &kSpecNorm}, {"gaussian", &kSpecNorm},
    {"lognormal", &kSpecLogn}, {"logn", &kSpecLogn},
    {"tlocationscale", &kSpecTls},
    {"gamma", &kSpecGam}, {"gam", &kSpecGam},
    {"beta", &kSpecBeta},
    {"weibull", &kSpecWbl}, {"wbl", &kSpecWbl},
    {"uniform", &kSpecUnif}, {"unif", &kSpecUnif},
    {"exponential", &kSpecExp}, {"exp", &kSpecExp},
    {"poisson", &kSpecPoiss}, {"poiss", &kSpecPoiss},
    {"t", &kSpecT}, {"students t", &kSpecT},
    {"chisquare", &kSpecChi2}, {"chi-square", &kSpecChi2}, {"chi2", &kSpecChi2},
    {"rayleigh", &kSpecRayl}, {"rayl", &kSpecRayl},
    {"binomial", &kSpecBino}, {"bino", &kSpecBino},
    {"extreme value", &kSpecEv}, {"extremevalue", &kSpecEv}, {"ev", &kSpecEv},
    {"generalized extreme value", &kSpecGev}, {"generalizedextremevalue", &kSpecGev}, {"gev", &kSpecGev},
    {"generalized pareto", &kSpecGp}, {"generalizedpareto", &kSpecGp}, {"gp", &kSpecGp},
    {"discrete uniform", &kSpecUnid}, {"discreteuniform", &kSpecUnid}, {"unid", &kSpecUnid},
    {"geometric", &kSpecGeo}, {"geo", &kSpecGeo},
    {"negative binomial", &kSpecNbin}, {"negativebinomial", &kSpecNbin}, {"nbin", &kSpecNbin},
    {"hypergeometric", &kSpecHyge}, {"hypergeom", &kSpecHyge}, {"hyge", &kSpecHyge},
    {"nakagami", &kSpecNaka}, {"naka", &kSpecNaka},
    {"rician", &kSpecRice}, {"rice", &kSpecRice},
    {"noncentral chi-square", &kSpecNcx2}, {"noncentralchisquare", &kSpecNcx2}, {"ncx2", &kSpecNcx2},
    {"noncentral t", &kSpecNct}, {"noncentralt", &kSpecNct}, {"nct", &kSpecNct},
    {"f", &kSpecF},
    {"noncentral f", &kSpecNcf}, {"noncentralf", &kSpecNcf}, {"ncf", &kSpecNcf},
};

inline const DistSpec *lookupDistSpec(keel::StringRef name) noexcept
{
    constexpr keel::usize kCount = sizeof(kDistAliases) / sizeof(kDistAliases[0]);
    const DistAlias *it = keel::find_if(kDistAliases, kDistAliases + kCount, [name](const DistAlias &a) {
        return a.name.equals_ignore_ascii_case(name);
    });
    return (it != kDistAliases + kCount) ? it->spec : nullptr;
}

inline const Value *distFieldPtr(const Value &v, keel::StringRef name) noexcept
{
    if (v.isObject()) {
        const ObjectState *st = objects::stateConst(v);
        return st ? st->props.get(name) : nullptr;
    }
    if (v.isStruct()) {
        return structs::hasField(v, name) ? &structs::field(v, name) : nullptr;
    }
    return nullptr;
}

inline bool isDistStruct(const Value &v)
{
    return distFieldPtr(v, "DistributionName") != nullptr
        && (distFieldPtr(v, "__nparams") != nullptr || distFieldPtr(v, "ParameterValues") != nullptr);
}

inline const DistSpec *readStructParams(const Value &pd, keel::StringRef fnName, keel::Allocator *mr,
                                        keel::i32 &nparams, keel::f64 &p1, keel::f64 &p2, keel::f64 &p3)
{
    const Value *distF = distFieldPtr(pd, "DistributionName");
    const keel::String dist = distF->toString();
    const DistSpec *spec = lookupDistSpec(dist.as_ref());
    if (!spec) {
        throw Error(keel::format("{}: unsupported distribution '{}'", fnName, dist),
                    0, 0, fnName, "", "numkit:dist:unsupported");
    }
    p1 = spec->def1;
    p2 = spec->def2;
    p3 = spec->def3;
    if (const Value *npF = distFieldPtr(pd, "__nparams")) {
        nparams = keel::as<keel::i32>(npF->toScalar());
        if (const Value *f1 = distFieldPtr(pd, "p1"); nparams >= 1 && f1) p1 = f1->toScalar();
        if (const Value *f2 = distFieldPtr(pd, "p2"); nparams >= 2 && f2) p2 = f2->toScalar();
        if (const Value *f3 = distFieldPtr(pd, "p3"); nparams >= 3 && f3) p3 = f3->toScalar();
    } else {
        const Value *pv = distFieldPtr(pd, "ParameterValues");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto arr = coerce::viewDouble(*pv, scratch);
        nparams = keel::as<keel::i32>(arr.size());
        if (nparams >= 1) p1 = arr[0];
        if (nparams >= 2) p2 = arr[1];
        if (nparams >= 3) p3 = arr[2];
    }
    return spec;
}

inline Value evalStructBase(const DistSpec *spec, keel::i32 nparams,
                            keel::f64 p1, keel::f64 p2, keel::f64 p3,
                            keel::StringRef op, const Value &xVal,
                            bool upper, keel::Allocator *mr)
{
    Value pVals[4] = {
        Value::scalar(p1, mr),
        Value::scalar(p2, mr),
        Value::scalar(p3, mr),
        Value::fromString("upper", mr),
    };
    const keel::usize nBase = keel::as<keel::usize>(keel::clamp<keel::i32>(nparams, 0, 3));
    if (op == "pdf") return spec->evalPdf(xVal, keel::ArrayRef<Value>(pVals, nBase), mr);
    if (op == "icdf") return spec->evalIcdf(xVal, keel::ArrayRef<Value>(pVals, nBase), mr);
    if (upper) {
        pVals[nBase] = Value::fromString("upper", mr);
        return spec->evalCdf(xVal, keel::ArrayRef<Value>(pVals, nBase + 1u), mr);
    }
    return spec->evalCdf(xVal, keel::ArrayRef<Value>(pVals, nBase), mr);
}

inline Value dispatchDistStruct(keel::StringRef fnName, keel::StringRef op,
                                const Value &pd, const Value &xVal,
                                keel::ArrayRef<Value> opts, sys::RngContext *rng,
                                keel::Allocator *mr)
{
    keel::i32 nparams = 0;
    keel::f64 p1 = 0.0, p2 = 1.0, p3 = 1.0;
    const DistSpec *spec = readStructParams(pd, fnName, mr, nparams, p1, p2, p3);
    const Value *truncF = distFieldPtr(pd, "IsTruncated");
    const Value *loF = distFieldPtr(pd, "TruncLower");
    const Value *hiF = distFieldPtr(pd, "TruncUpper");
    const bool isTrunc = truncF && truncF->toBool();
    const keel::f64 tLo = loF ? loF->toScalar() : -keel::Limits<keel::f64>::infinity();
    const keel::f64 tHi = hiF ? hiF->toScalar() : keel::Limits<keel::f64>::infinity();

    if (op == "rnd") {
        if (!isTrunc) {
            return spec->evalRnd(Value::scalar(p1, mr), Value::scalar(p2, mr), Value::scalar(p3, mr),
                                 opts, rng, mr);
        }
        const keel::f64 pl = (keel::is_inf(tLo) && tLo < 0.0)
            ? 0.0
            : evalStructBase(spec, nparams, p1, p2, p3, "cdf", Value::scalar(tLo, mr), false, mr).toScalar();
        const keel::f64 pu = (keel::is_inf(tHi) && tHi > 0.0)
            ? 1.0
            : evalStructBase(spec, nparams, p1, p2, p3, "cdf", Value::scalar(tHi, mr), false, mr).toScalar();
        const keel::f64 span = keel::max(pu - pl, 0.0);
        detail::LocalRngBridge rngBridge(rng);
        Value u = sys::sampleRngSameNumel(
            *rngBridge.active,
            [pl, span](sys::RngContext &r, keel::f64) { return pl + span * r.nextUniform(); },
            opts, mr, "random", Value::scalar(0.0, mr));
        return evalStructBase(spec, nparams, p1, p2, p3, "icdf", u, false, mr);
    }

    bool upper = false;
    if (op == "cdf") keel::discard(stripUpper(opts, upper));

    if (!isTrunc) {
        return evalStructBase(spec, nparams, p1, p2, p3, op, xVal, upper, mr);
    }

    const keel::f64 pl = (keel::is_inf(tLo) && tLo < 0.0)
        ? 0.0
        : evalStructBase(spec, nparams, p1, p2, p3, "cdf", Value::scalar(tLo, mr), false, mr).toScalar();
    const keel::f64 pu = (keel::is_inf(tHi) && tHi > 0.0)
        ? 1.0
        : evalStructBase(spec, nparams, p1, p2, p3, "cdf", Value::scalar(tHi, mr), false, mr).toScalar();
    const keel::f64 normZ = keel::max(pu - pl, 1e-300);

    if (op == "pdf") {
        Value base = evalStructBase(spec, nparams, p1, p2, p3, "pdf", xVal, false, mr);
        return numkit::mapSameNumelDouble(
            [tLo, tHi, normZ](keel::f64 xi, keel::f64 yi) {
                return (xi < tLo || xi > tHi) ? 0.0 : (yi / normZ);
            },
            mr, "pdf", xVal, base);
    }
    if (op == "cdf") {
        Value base = evalStructBase(spec, nparams, p1, p2, p3, "cdf", xVal, false, mr);
        Value out = numkit::mapSameNumelDouble(
            [tLo, tHi, pl, normZ](keel::f64 xi, keel::f64 fi) {
                if (keel::is_nan(xi) || keel::is_nan(fi)) return keel::Limits<keel::f64>::quiet_nan();
                if (xi <= tLo) return 0.0;
                if (xi >= tHi) return 1.0;
                return keel::clamp((fi - pl) / normZ, 0.0, 1.0);
            },
            mr, "cdf", xVal, base);
        if (upper) detail::applyUpperComplementInPlace(out);
        return out;
    }
    Value pScaled = numkit::mapUnaryDouble(
        xVal,
        [pl, pu](keel::f64 pi) {
            return (pi < 0.0 || pi > 1.0) ? keel::Limits<keel::f64>::quiet_nan()
                                          : (pl + pi * (pu - pl));
        },
        mr);
    return evalStructBase(spec, nparams, p1, p2, p3, "icdf", pScaled, false, mr);
}

inline const DistSpec *requireNamedSpec(const Value &pd, keel::StringRef fnName)
{
    if (pd.isUnset() || !pd.isText()) {
        throw Error(keel::format("{}: first argument must be a distribution name or object", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:name", fnName));
    }
    const keel::String rawName = pd.toString();
    const DistSpec *spec = lookupDistSpec(rawName.as_ref());
    if (!spec) {
        throw Error(keel::format("{}: unsupported distribution '{}'", fnName, rawName),
                    0, 0, fnName, "", keel::format("numkit:{}:dist", fnName));
    }
    return spec;
}

} // namespace

Value makedist(const Value &distname, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (distname.isUnset() || !distname.isText()) {
        throw Error("makedist: first argument must be a distribution name",
                    0, 0, "makedist", "", "numkit:makedist:name");
    }
    const keel::String rawName = distname.toString();
    const DistSpec *spec = lookupDistSpec(rawName.as_ref());
    if (!spec) {
        throw Error(keel::format("makedist: unsupported distribution '{}'", rawName),
                    0, 0, "makedist", "", "numkit:makedist:dist");
    }

    keel::f64 p1 = spec->def1;
    keel::f64 p2 = spec->def2;
    keel::f64 p3 = spec->def3;

    if (!opts.empty()) {
        if (opts[0].isText()) {
            keel::StringRef nvNames[6]{};
            keel::usize nNames = 0u;
            nvNames[nNames++] = spec->n1;
            nvNames[nNames++] = "p1";
            if (spec->nparams >= 2) {
                nvNames[nNames++] = spec->n2;
                nvNames[nNames++] = "p2";
            }
            if (spec->nparams >= 3) {
                nvNames[nNames++] = spec->n3;
                nvNames[nNames++] = "p3";
            }
            argcheck::forEachNvPair(opts, 0u, keel::ArrayRef<keel::StringRef>(nvNames, nNames),
                                    "makedist", "numkit:makedist:badParam",
                                    [&](keel::usize idx, const Value &val) {
                const keel::f64 v = val.toScalar();
                if (idx <= 1u) p1 = v;
                else if (idx <= 3u) p2 = v;
                else p3 = v;
            });
        } else {
            if (opts.size() >= 1u) p1 = opts[0].toScalar();
            if (opts.size() >= 2u && spec->nparams >= 2) p2 = opts[1].toScalar();
            if (opts.size() >= 3u && spec->nparams >= 3) p3 = opts[2].toScalar();
        }
    }

    Value pd = structs::create(mr);
    structs::setFieldAll(pd, "DistributionName", Value::fromString(rawName.as_ref(), mr));
    structs::setFieldAll(pd, "__nparams", Value::scalar(keel::as<keel::f64>(spec->nparams), mr));
    structs::setFieldAll(pd, "p1", Value::scalar(p1, mr));
    structs::setFieldAll(pd, "p2", Value::scalar(p2, mr));
    structs::setFieldAll(pd, "p3", Value::scalar(p3, mr));
    structs::setFieldAll(pd, spec->n1, Value::scalar(p1, mr));
    if (spec->nparams >= 2) structs::setFieldAll(pd, spec->n2, Value::scalar(p2, mr));
    if (spec->nparams >= 3) structs::setFieldAll(pd, spec->n3, Value::scalar(p3, mr));
    structs::setFieldAll(pd, "IsTruncated", Value::logicalScalar(false, mr));
    structs::setFieldAll(pd, "TruncLower", Value::scalar(-keel::Limits<keel::f64>::infinity(), mr));
    structs::setFieldAll(pd, "TruncUpper", Value::scalar(keel::Limits<keel::f64>::infinity(), mr));
    return pd;
}

Value truncate(const Value &pd, const Value &lower, const Value &upper, keel::Allocator *mr)
{
    if (!isDistStruct(pd)) {
        throw Error("truncate: first argument must be a probability distribution object",
                    0, 0, "truncate", "", "numkit:truncate:pd");
    }
    const keel::f64 lo = lower.toScalar();
    const keel::f64 hi = upper.toScalar();
    if (!(lo < hi)) {
        throw Error("truncate: lower bound must be strictly less than upper bound",
                    0, 0, "truncate", "", "numkit:truncate:bounds");
    }
    if (pd.isObject() && objects::stateConst(pd)) {
        keel::Allocator *alloc = mr ? mr : keel::default_allocator();
        auto st = objects::stateConst(pd)->deepCopy(alloc);
        st->props.put(keel::String::from("IsTruncated", alloc), Value::logicalScalar(true, alloc));
        st->props.put(keel::String::from("TruncLower", alloc), Value::scalar(lo, alloc));
        st->props.put(keel::String::from("TruncUpper", alloc), Value::scalar(hi, alloc));
        return objects::create(objects::classNameRef(pd), keel::move(st), false, alloc);
    }
    Value out = pd;
    structs::setFieldAll(out, "IsTruncated", Value::logicalScalar(true, mr));
    structs::setFieldAll(out, "TruncLower", Value::scalar(lo, mr));
    structs::setFieldAll(out, "TruncUpper", Value::scalar(hi, mr));
    return out;
}

Value cdf(const Value &pd, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (isDistStruct(pd)) return dispatchDistStruct("cdf", "cdf", pd, x, opts, nullptr, mr);
    return requireNamedSpec(pd, "cdf")->evalCdf(x, opts, mr);
}

Value pdf(const Value &pd, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (isDistStruct(pd)) return dispatchDistStruct("pdf", "pdf", pd, x, opts, nullptr, mr);
    return requireNamedSpec(pd, "pdf")->evalPdf(x, opts, mr);
}

Value icdf(const Value &pd, const Value &p, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (isDistStruct(pd)) return dispatchDistStruct("icdf", "icdf", pd, p, opts, nullptr, mr);
    return requireNamedSpec(pd, "icdf")->evalIcdf(p, opts, mr);
}

Value random(const Value &pd, keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    if (isDistStruct(pd)) return dispatchDistStruct("random", "rnd", pd, Value(), opts, rng, mr);
    const DistSpec *spec = requireNamedSpec(pd, "random");
    const keel::usize np = keel::as<keel::usize>(spec->nparams);
    requireMinParams(opts, np, "random");
    const Value p1 = (np >= 1u) ? opts[0] : Value();
    const Value p2 = (np >= 2u) ? opts[1] : Value();
    const Value p3 = (np >= 3u) ? opts[2] : Value();
    const keel::ArrayRef<Value> sizeOpts = (opts.size() > np) ? opts.slice(np) : keel::ArrayRef<Value>{};
    return spec->evalRnd(p1, p2, p3, sizeOpts, rng, mr);
}

namespace detail {

Value makeProbDistObject(keel::StringRef className,
                         keel::StringRef distName,
                         keel::ArrayRef<keel::StringRef> paramNames,
                         const Value &paramValues,
                         keel::usize nObs,
                         keel::Allocator *mr)
{
    keel::Allocator *alloc = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(alloc, alloc);
    st->props.put(keel::String::from("DistributionName", alloc), Value::fromString(distName, alloc));
    st->props.put(keel::String::from("ParameterValues", alloc), paramValues);
    Value namesCell = cells::create(1u, paramNames.size(), alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const auto pv = coerce::viewDouble(paramValues, scratch);
    eachIndex(paramNames.size(), alloc, [&](keel::usize i) {
        cells::atMut(namesCell, i) = Value::fromString(paramNames[i], alloc);
        if (i < pv.size()) {
            st->props.put(keel::String::from(paramNames[i], alloc), Value::scalar(pv[i], alloc));
        }
    });
    st->props.put(keel::String::from("ParameterNames", alloc), keel::move(namesCell));
    st->props.put(keel::String::from("NumObservations", alloc), Value::scalar(keel::as<keel::f64>(nObs), alloc));
    st->props.put(keel::String::from("IsTruncated", alloc), Value::logicalScalar(false, alloc));
    st->props.put(keel::String::from("TruncLower", alloc), Value::scalar(-keel::Limits<keel::f64>::infinity(), alloc));
    st->props.put(keel::String::from("TruncUpper", alloc), Value::scalar(keel::Limits<keel::f64>::infinity(), alloc));
    return objects::create(className, keel::move(st), false, alloc);
}

void registerProbDistClasses(PluginContext &ctx)
{
    static constexpr keel::StringRef kClasses[] = {
        "prob.NormalDistribution", "prob.ExponentialDistribution", "prob.GammaDistribution",
        "prob.LognormalDistribution", "prob.PoissonDistribution", "prob.WeibullDistribution",
        "prob.BetaDistribution", "prob.RayleighDistribution", "prob.ExtremeValueDistribution",
        "prob.GeneralizedExtremeValueDistribution", "prob.GeneralizedParetoDistribution",
        "prob.NegativeBinomialDistribution", "prob.UniformDistribution", "prob.BinomialDistribution"
    };
    auto mPdf = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
        if (outs.empty()) return;
        const Value x = args.empty() ? Value() : args[0];
        outs[0] = pdf(self, x, args.empty() ? keel::ArrayRef<Value>{} : args.slice(1u), c.engine ? c.engine->allocator() : nullptr);
    };
    auto mCdf = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
        if (outs.empty()) return;
        const Value x = args.empty() ? Value() : args[0];
        outs[0] = cdf(self, x, args.empty() ? keel::ArrayRef<Value>{} : args.slice(1u), c.engine ? c.engine->allocator() : nullptr);
    };
    auto mIcdf = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
        if (outs.empty()) return;
        const Value x = args.empty() ? Value() : args[0];
        outs[0] = icdf(self, x, args.empty() ? keel::ArrayRef<Value>{} : args.slice(1u), c.engine ? c.engine->allocator() : nullptr);
    };
    auto mRnd = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
        if (outs.empty()) return;
        outs[0] = random(self, args, c.engine ? &c.engine->rng() : nullptr, c.engine ? c.engine->allocator() : nullptr);
    };
    auto mTrunc = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &c) {
        if (outs.empty() || args.size() < 2u) return;
        outs[0] = truncate(self, args[0], args[1], c.engine ? c.engine->allocator() : nullptr);
    };
    keel::for_each(keel::ArrayRef<const keel::StringRef>(kClasses), [&](keel::StringRef clsName) {
        BuiltinClass cls;
        cls.name = keel::String::from(clsName);
        cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &) -> bool {
            const ObjectState *st = objects::stateConst(self);
            if (!st) return false;
            if (const Value *v = st->props.get(name)) {
                out = *v;
                return true;
            }
            return false;
        };
        cls.methods.put(keel::String::from("pdf"), +mPdf);
        cls.methods.put(keel::String::from("cdf"), +mCdf);
        cls.methods.put(keel::String::from("icdf"), +mIcdf);
        cls.methods.put(keel::String::from("random"), +mRnd);
        cls.methods.put(keel::String::from("truncate"), +mTrunc);
        ctx.registerClass(keel::move(cls));
    });
}

} // namespace detail

} // namespace numkit::stats
