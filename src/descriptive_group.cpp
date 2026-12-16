// modules/stats/src/descriptive_group.cpp
//
// Grouped tabulation and summary statistics: tabulate, grp2idx, crosstab, grpstats.

#include "stats_internal.hpp"
#include <numkit/stats.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::stats {
namespace {

template <typename Fn>
void eachIndex(keel::usize n, keel::Allocator *alloc, Fn &&fn)
{
    if (n == 0u) return;
    keel::Array<keel::usize> idx(n, alloc);
    keel::iota(idx.as_mut_ref(), keel::usize{0u});
    keel::for_each(idx.as_ref(), fn);
}

[[nodiscard]] keel::String toLowerAscii(keel::StringRef raw)
{
    keel::String s = keel::String::from(raw);
    s.to_ascii_lower_in_place();
    return s;
}

[[nodiscard]] keel::String formatNumLabel(keel::f64 v)
{
    char buf[64];
    if (keel::is_finite(v) && keel::floor(v) == v && keel::abs(v) < 1e15)
        return keel::String::from(keel::format_i64_to(keel::as<keel::i64>(v), buf));
    return keel::String::from(keel::format_f64_general_to(v, 5, buf));
}

[[nodiscard]] keel::String trimRightSpaces(keel::String s, keel::Allocator *scratchAlloc)
{
    keel::usize trimmed = 0u;
    eachIndex(s.size(), scratchAlloc, [&](keel::usize idx) {
        if (s[idx] != ' ') trimmed = idx + 1u;
    });
    s.resize(trimmed);
    return s;
}

[[nodiscard]] keel::usize lookupSortedIdx(const keel::Array<keel::f64> &u, keel::f64 val) noexcept
{
    const auto it = keel::lower_bound(u.begin(), u.end(), val);
    return keel::as<keel::usize>(it - u.begin());
}

[[nodiscard]] keel::usize obsLength(const Value &v) noexcept
{
    if (v.isChar()) return v.isEmpty() ? 0u : v.dims().rows();
    return v.numel();
}

void extractGroupIndex(const Value &s,
                       keel::Array<keel::f64> &g,
                       keel::Array<keel::String> &names,
                       Value *glOut,
                       keel::StringRef fn,
                       keel::Allocator *scratchAlloc,
                       keel::Allocator *mr)
{
    if (s.isStruct() || s.isComplex() || s.isFuncHandle() || s.isObject()) {
        throw Error(keel::format("{}: grouping variable must be real numeric, logical, char, string, or cellstr", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badType", fn));
    }
    if (!s.isChar() && !s.dims().isVector() && !s.isScalar() && !s.isEmpty()) {
        throw Error(keel::format("{}: grouping variable must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badDims", fn));
    }
    if (s.isChar() && s.dims().ndim() > 2) {
        throw Error(keel::format("{}: character grouping variable must be 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badDims", fn));
    }

    auto appendUniqueName = [&](keel::String str) -> keel::f64 {
        const auto it = keel::find(names.begin(), names.end(), str);
        keel::usize idx = 0u;
        if (it == names.end()) {
            idx = names.size();
            names.push_back(keel::move(str));
        } else {
            idx = keel::as<keel::usize>(it - names.begin());
        }
        return keel::as<keel::f64>(idx + 1u);
    };

    if (s.isString()) {
        const keel::usize n = s.numel();
        g.reserve(n);
        eachIndex(n, scratchAlloc, [&](keel::usize i) {
            if (strings::isMissing(s, i)) {
                g.push_back(keel::kNaN);
            } else {
                g.push_back(appendUniqueName(strings::elem(s, i).clone()));
            }
        });
        if (glOut) {
            Value gl = strings::array(names.size(), 1u, mr);
            eachIndex(names.size(), scratchAlloc, [&](keel::usize r) {
                strings::elemSet(gl, r, names[r].as_ref());
            });
            *glOut = keel::move(gl);
        }
        return;
    }

    if (s.isCell()) {
        g.reserve(s.numel());
        cells::forEach(s, [&](keel::usize, const Value &e) {
            if (e.isEmpty()) {
                g.push_back(keel::kNaN);
                return;
            }
            if (!e.isText()) {
                throw Error(keel::format("{}: cell elements must be character vectors or strings", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badCell", fn));
            }
            if (e.isString() && e.isScalar() && strings::isMissing(e, 0u)) {
                g.push_back(keel::kNaN);
                return;
            }
            keel::String str = e.toString();
            if (str.empty()) {
                g.push_back(keel::kNaN);
                return;
            }
            g.push_back(appendUniqueName(keel::move(str)));
        });
        if (glOut) {
            *glOut = names.empty() ? cells::create(0u, 1u, mr)
                : cells::fromGrid(names.size(), 1u, mr, [&](keel::usize r, keel::usize) {
                      return Value::fromString(names[r], mr);
                  });
        }
        return;
    }

    if (s.isChar()) {
        if (!s.isEmpty()) {
            const keel::usize R = s.dims().rows();
            g.reserve(R);
            eachIndex(R, scratchAlloc, [&](keel::usize r) {
                keel::String str = trimRightSpaces(charRow(s, r), scratchAlloc);
                if (str.empty()) g.push_back(keel::kNaN);
                else g.push_back(appendUniqueName(keel::move(str)));
            });
        }
        if (glOut) {
            if (names.empty()) {
                *glOut = Value::matrix(0u, 0u, ValueType::CHAR, mr);
            } else {
                keel::usize maxLen = 0u;
                keel::for_each(names, [&](const keel::String &st) {
                    if (st.size() > maxLen) maxLen = st.size();
                });
                Value cm = Value::matrix(names.size(), maxLen, ValueType::CHAR, mr);
                char *dst = cm.dataMut<char>();
                const keel::usize K = names.size();
                keel::fill_n(dst, K * maxLen, ' ');
                eachIndex(K, scratchAlloc, [&](keel::usize r) {
                    const keel::String &st = names[r];
                    eachIndex(st.size(), scratchAlloc, [&](keel::usize c) {
                        dst[r + c * K] = st[c];
                    });
                });
                *glOut = keel::move(cm);
            }
        }
        return;
    }

    const ValueType ot = s.type();
    keel::ArenaTemp innerScratch = keel::get_scratch(scratchAlloc);
    const auto sv = coerce::viewDouble(s, innerScratch);
    keel::Array<keel::f64> uniq(scratchAlloc);
    keel::discard(stem::stats::sorted_unique_finite(sv, uniq, scratchAlloc));
    names.reserve(uniq.size());
    keel::for_each(uniq, [&](keel::f64 u) { names.push_back(formatNumLabel(u)); });
    g.resize(sv.size());
    keel::transform(sv,
                    [&](keel::f64 xi) {
                        if (keel::is_nan(xi)) return keel::kNaN;
                        return keel::as<keel::f64>(lookupSortedIdx(uniq, xi) + 1u);
                    },
                    g.as_mut_ref());
    if (glOut) {
        Value col = Value::matrix(uniq.size(), 1u, ValueType::DOUBLE, mr);
        if (!uniq.empty()) keel::copy_n(uniq.data(), uniq.size(), col.dataMut<keel::f64>());
        if (ot == ValueType::LOGICAL) {
            Value lv = Value::matrix(uniq.size(), 1u, ValueType::LOGICAL, mr);
            keel::u8 *ld = lv.logicalSpanMut().data();
            eachIndex(uniq.size(), scratchAlloc, [&](keel::usize i) {
                ld[i] = (uniq[i] != 0.0) ? keel::u8{1} : keel::u8{0};
            });
            *glOut = keel::move(lv);
        } else if (ot != ValueType::DOUBLE) {
            *glOut = numkit::coerce::castDoubleToValueType(col, ot, mr);
        } else {
            *glOut = keel::move(col);
        }
    }
}

[[nodiscard]] keel::i32 parseAggCode(keel::StringRef name)
{
    const keel::String low = toLowerAscii(name);
    const keel::StringRef sr = low.as_ref();
    if (sr == "mean") return 0;
    if (sr == "std") return 1;
    if (sr == "sum") return 2;
    if (sr == "numel") return 3;
    if (sr == "min") return 4;
    if (sr == "max") return 5;
    if (sr == "var") return 6;
    if (sr == "sem") return 7;
    if (sr == "median") return 8;
    if (sr == "range") return 9;
    if (sr == "gname") return -1;
    throw Error(keel::format("grpstats: unsupported fn name (got '{}'); expected one of "
                             "{{mean,std,sum,numel,min,max,var,sem,median,range,gname}}", name),
                0, 0, "grpstats", "", "numkit:grpstats:UnsupportedFn");
}

struct GrpStatSpec {
    keel::i32 code = 0; // >=0 builtin, -1 gname, -2 custom fh
    const Value *fh = nullptr;
};

[[nodiscard]] bool isScalarCellText(const Value &c)
{
    bool ok = true;
    cells::forEach(c, [&](keel::usize, const Value &el) {
        if (!el.isText() || (!el.isChar() && el.numel() > 1u)) ok = false;
    });
    return ok;
}

[[nodiscard]] bool isCellOfGroupVars(const Value &c, keel::usize N)
{
    if (c.isEmpty() || N == 0u) return false;
    if (isScalarCellText(c) && N > 1u && c.numel() == N) {
        // Cell of 1x1 text strings matching N rows is a single cellstr grouping variable.
        bool allScalar = true;
        cells::forEach(c, [&](keel::usize, const Value &el) {
            if (el.isChar() && el.dims().rows() > 1u) allScalar = false;
        });
        if (allScalar) return false;
    }
    bool allMatch = true;
    cells::forEach(c, [&](keel::usize, const Value &el) {
        if (obsLength(el) != N) allMatch = false;
    });
    return allMatch;
}

} // namespace

Value tabulate(const Value &x, keel::Allocator *mr)
{
    if (x.isStruct() || x.isFuncHandle() || x.isObject() || x.isComplex())
        throw Error("tabulate: unsupported input type", 0, 0, "tabulate", "", "numkit:tabulate:InvalidInput");
    if (!x.isChar() && !x.dims().isVector() && !x.isScalar() && !x.isEmpty())
        throw Error("tabulate: input must be a vector", 0, 0, "tabulate", "", "numkit:tabulate:notVector");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isCell()) {
        cells::forEach(x, [](keel::usize, const Value &el) {
            if (!el.isText())
                throw Error("tabulate: cell input must be a cell array of character vectors",
                            0, 0, "tabulate", "", "numkit:tabulate:InvalidInput");
        });
    }

    if (x.isCell() || x.isText()) {
        keel::Array<keel::String> items(scratch.allocator());
        if (x.isCell()) {
            items.reserve(x.numel());
            cells::forEach(x, [&](keel::usize, const Value &el) { items.push_back(el.toString()); });
        } else if (x.isString()) {
            items.reserve(x.numel());
            eachIndex(x.numel(), scratch.allocator(), [&](keel::usize i) {
                if (!strings::isMissing(x, i))
                    items.push_back(strings::elem(x, i).clone());
            });
        } else if (x.numel() > 0u) {
            const keel::usize R = x.dims().rows();
            items.reserve(R);
            eachIndex(R, scratch.allocator(), [&](keel::usize r) {
                items.push_back(trimRightSpaces(charRow(x, r), scratch.allocator()));
            });
        }
        if (items.empty()) return cells::create(0u, 3u, mr);
        keel::Array<keel::String> uniq(scratch.allocator());
        keel::Array<keel::usize> cnt(scratch.allocator());
        keel::for_each(items, [&](const keel::String &s) {
            const auto it = keel::find(uniq.begin(), uniq.end(), s);
            if (it == uniq.end()) { uniq.push_back(s.clone()); cnt.push_back(1u); }
            else { ++cnt[keel::as<keel::usize>(it - uniq.begin())]; }
        });
        const keel::usize N = items.size();
        return cells::fromGrid(uniq.size(), 3u, mr, [&](keel::usize r, keel::usize c) {
            if (c == 0u) return Value::fromString(uniq[r], mr);
            if (c == 1u) return Value::scalar(keel::as<keel::f64>(cnt[r]), mr);
            return Value::scalar(keel::as<keel::f64>(cnt[r]) * 100.0 / keel::as<keel::f64>(N), mr);
        });
    }

    if (x.numel() == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    const auto xv = coerce::viewDouble(x, scratch);
    keel::Array<keel::f64> v(scratch.allocator());
    v.reserve(xv.size());
    bool allPosInt = true;
    keel::f64 maxVal = 0.0;
    keel::for_each(xv, [&](keel::f64 xi) {
        if (keel::is_nan(xi)) return;
        if (xi <= 0.0 || keel::floor(xi) != xi) allPosInt = false;
        else if (xi > maxVal) maxVal = xi;
        v.push_back(xi);
    });
    const keel::usize N = v.size();
    if (N == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);

    if (allPosInt) {
        const keel::usize K = keel::as<keel::usize>(maxVal);
        keel::Array<keel::usize> count(K, keel::usize{0u}, scratch.allocator());
        keel::for_each(v, [&](keel::f64 xi) { ++count[keel::as<keel::usize>(xi) - 1u]; });
        Value T = Value::matrix(K, 3u, ValueType::DOUBLE, mr);
        keel::f64 *o = T.dataMut<keel::f64>();
        eachIndex(K, scratch.allocator(), [&](keel::usize k) {
            o[k] = keel::as<keel::f64>(k + 1u);
            o[k + K] = keel::as<keel::f64>(count[k]);
            o[k + 2u * K] = keel::as<keel::f64>(count[k]) * 100.0 / keel::as<keel::f64>(N);
        });
        return T;
    }

    keel::sort(v.begin(), v.end());
    keel::Array<keel::f64> uniq(scratch.allocator());
    keel::Array<keel::usize> cnt(scratch.allocator());
    eachIndex(N, scratch.allocator(), [&](keel::usize i) {
        if (i == 0u || v[i] != v[i - 1u]) { uniq.push_back(v[i]); cnt.push_back(1u); }
        else { ++cnt.back(); }
    });
    const keel::usize K = uniq.size();
    Value T = Value::matrix(K, 3u, ValueType::DOUBLE, mr);
    keel::f64 *o = T.dataMut<keel::f64>();
    eachIndex(K, scratch.allocator(), [&](keel::usize k) {
        o[k] = uniq[k];
        o[k + K] = keel::as<keel::f64>(cnt[k]);
        o[k + 2u * K] = keel::as<keel::f64>(cnt[k]) * 100.0 / keel::as<keel::f64>(N);
    });
    return T;
}

void grp2idx(const Value &s, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> g(scratch.allocator());
    keel::Array<keel::String> names(scratch.allocator());
    Value glVal;
    extractGroupIndex(s, g, names, (outs.size() > 2u) ? &glVal : nullptr, "grp2idx", scratch.allocator(), mr);

    Value G = Value::matrix(g.size(), 1u, ValueType::DOUBLE, mr);
    if (!g.empty()) keel::copy_n(g.data(), g.size(), G.dataMut<keel::f64>());
    outs[0] = keel::move(G);
    if (outs.size() > 1u) {
        outs[1] = names.empty() ? cells::create(0u, 1u, mr)
            : cells::fromGrid(names.size(), 1u, mr, [&](keel::usize r, keel::usize) {
                  return Value::fromString(names[r], mr);
              });
        if (outs.size() > 2u) outs[2] = keel::move(glVal);
    }
}

Value grp2idx(const Value &s, keel::Allocator *mr)
{
    Value out;
    grp2idx(s, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void crosstab(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<const Value *> args(scratch.allocator());
    args.push_back(&x);
    keel::for_each(opts, [&](const Value &o) {
        if (!o.isUnset() && !o.isEmpty()) args.push_back(&o);
    });

    const keel::usize M = args.size();
    const keel::usize N = obsLength(*args[0]);
    eachIndex(M, scratch.allocator(), [&](keel::usize m) {
        if (obsLength(*args[m]) != N) {
            throw Error("crosstab: grouping variables must have the same length",
                        0, 0, "crosstab", "", "numkit:crosstab:LenMismatch");
        }
    });

    keel::Array<keel::Array<keel::f64>> gList(scratch.allocator());
    keel::Array<keel::Array<keel::String>> namesList(scratch.allocator());
    keel::Array<keel::usize> shape(M, scratch.allocator());
    keel::usize maxK = 0u;
    eachIndex(M, scratch.allocator(), [&](keel::usize m) {
        gList.push_back(keel::Array<keel::f64>(scratch.allocator()));
        namesList.push_back(keel::Array<keel::String>(scratch.allocator()));
        extractGroupIndex(*args[m], gList.back(), namesList.back(), nullptr, "crosstab", scratch.allocator(), mr);
        const keel::usize km = namesList.back().size();
        shape[m] = km;
        if (km > maxK) maxK = km;
    });

    auto emitLabels = [&]() {
        if (outs.size() <= 3u) return;
        outs[3] = (maxK == 0u) ? cells::create(0u, M, mr)
            : cells::fromGrid(maxK, M, mr, [&](keel::usize r, keel::usize col) {
                  const auto &nm = namesList[col];
                  return (r < nm.size()) ? Value::fromString(nm[r], mr) : Value();
              });
    };

    if (M == 1u) {
        const keel::usize R = shape[0];
        keel::Array<keel::usize> cnt(R, keel::usize{0u}, scratch.allocator());
        keel::for_each(gList[0], [&](keel::f64 gk) {
            if (!keel::is_nan(gk)) ++cnt[keel::as<keel::usize>(gk) - 1u];
        });
        outs[0] = numkit::fromVectorDouble(cnt.as_ref(), false, mr);
        if (outs.size() > 1u) outs[1] = Value::scalar(0.0, mr);
        if (outs.size() > 2u) outs[2] = Value::scalar(1.0, mr);
        emitLabels();
        return;
    }

    Dims outDims(shape.data(), keel::as<keel::i32>(shape.size()));
    Value T = Value::forDims(outDims, ValueType::DOUBLE, mr);
    const keel::usize totalCells = T.numel();
    keel::Array<keel::usize> strides(M, keel::usize{1u}, scratch.allocator());
    eachIndex(M - 1u, scratch.allocator(), [&](keel::usize m) {
        strides[m + 1u] = strides[m] * shape[m];
    });

    keel::f64 *td = T.dataMut<keel::f64>();
    keel::usize nTot = 0u;
    if (totalCells > 0u) {
        eachIndex(N, scratch.allocator(), [&](keel::usize k) {
            bool valid = true;
            keel::usize lin = 0u;
            eachIndex(M, scratch.allocator(), [&](keel::usize m) {
                const keel::f64 gm = gList[m][k];
                if (keel::is_nan(gm)) { valid = false; return; }
                lin += (keel::as<keel::usize>(gm) - 1u) * strides[m];
            });
            if (valid) { td[lin] += 1.0; ++nTot; }
        });
    }

    keel::f64 chi2 = 0.0;
    keel::f64 dfVal = 0.0;
    if (nTot > 0u && totalCells > 0u) {
        if (M == 2u) {
            const keel::usize R = shape[0], C = shape[1];
            keel::Array<keel::f64> rowTot(R, 0.0, scratch.allocator());
            keel::Array<keel::f64> colTot(C, 0.0, scratch.allocator());
            eachIndex(totalCells, scratch.allocator(), [&](keel::usize idx) {
                rowTot[idx % R] += td[idx];
                colTot[idx / R] += td[idx];
            });
            eachIndex(totalCells, scratch.allocator(), [&](keel::usize idx) {
                const keel::f64 e = rowTot[idx % R] * colTot[idx / R] / keel::as<keel::f64>(nTot);
                if (e > 0.0) { const keel::f64 d = td[idx] - e; chi2 += (d * d) / e; }
            });
            if (R > 1u && C > 1u) dfVal = keel::as<keel::f64>((R - 1u) * (C - 1u));
        } else {
            keel::Array<keel::Array<keel::f64>> marg(scratch.allocator());
            keel::usize sumK = 0u;
            eachIndex(M, scratch.allocator(), [&](keel::usize m) {
                marg.push_back(keel::Array<keel::f64>(shape[m], 0.0, scratch.allocator()));
                sumK += shape[m];
            });
            eachIndex(totalCells, scratch.allocator(), [&](keel::usize idx) {
                const keel::f64 val = td[idx];
                if (val == 0.0) return;
                eachIndex(M, scratch.allocator(), [&](keel::usize m) {
                    const keel::usize coord = (idx / strides[m]) % shape[m];
                    marg[m][coord] += val;
                });
            });
            const keel::f64 denom = keel::pow(keel::as<keel::f64>(nTot), keel::as<keel::f64>(M - 1u));
            eachIndex(totalCells, scratch.allocator(), [&](keel::usize idx) {
                keel::f64 prod = 1.0;
                eachIndex(M, scratch.allocator(), [&](keel::usize m) {
                    prod *= marg[m][(idx / strides[m]) % shape[m]];
                });
                const keel::f64 e = prod / denom;
                if (e > 0.0) { const keel::f64 d = td[idx] - e; chi2 += (d * d) / e; }
            });
            if (totalCells + M > sumK + 1u) dfVal = keel::as<keel::f64>(totalCells + M - sumK - 1u);
        }
    }
    const keel::f64 p = (dfVal > 0.0) ? (1.0 - stem::stats::chi2_cdf(chi2, dfVal)) : 1.0;

    outs[0] = keel::move(T);
    if (outs.size() > 1u) outs[1] = Value::scalar(chi2, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(p, mr);
    emitLabels();
}

Value crosstab(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    crosstab(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts,
              PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 8, "grpstats");
    const keel::usize Nrows = x.dims().rows(), Ncols = x.dims().cols();
    const bool xIsRow = (Nrows == 1u && Ncols > 1u);

    keel::usize N = Nrows;
    keel::usize C = Ncols;
    bool multiGroup = false;
    if (group.isCell()) {
        if (isCellOfGroupVars(group, Nrows)) {
            multiGroup = true;
        } else if (xIsRow && isCellOfGroupVars(group, Ncols)) {
            N = Ncols;
            C = 1u;
            multiGroup = true;
        } else if (group.numel() == Nrows) {
            N = Nrows;
            C = Ncols;
        } else if (xIsRow && group.numel() == Ncols) {
            N = Ncols;
            C = 1u;
        } else {
            throw Error("grpstats: group length must match number of rows of X",
                        0, 0, "grpstats", "", "numkit:grpstats:LenMismatch");
        }
    } else {
        const keel::usize gLen = obsLength(group);
        if (gLen == Nrows) {
            N = Nrows;
            C = Ncols;
        } else if (xIsRow && gLen == Ncols) {
            N = Ncols;
            C = 1u;
        } else {
            throw Error("grpstats: group length must match number of rows of X",
                        0, 0, "grpstats", "", "numkit:grpstats:LenMismatch");
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<GrpStatSpec> specs(scratch.allocator());
    auto pushSpec = [&](const Value &item) {
        if (item.isFuncHandle()) {
            specs.push_back(GrpStatSpec{-2, &item});
        } else if (item.isText()) {
            specs.push_back(GrpStatSpec{parseAggCode(item.toString().as_ref()), nullptr});
        } else {
            throw Error("grpstats: fn arg must be a string, function handle, or cell array",
                        0, 0, "grpstats", "", "numkit:grpstats:BadFnArg");
        }
    };
    if (!opts.empty()) {
        const Value &fnArg = opts[0];
        if (fnArg.isCell()) {
            cells::forEach(fnArg, [&](keel::usize, const Value &el) { pushSpec(el); });
        } else {
            pushSpec(fnArg);
        }
    }
    if (specs.empty()) {
        static constexpr keel::i32 kDefaultCodes[] = {0, 7, 3}; // mean, sem, numel
        const keel::usize k = keel::min<keel::usize>(keel::max<keel::usize>(outs.size(), 1u), 3u);
        eachIndex(k, scratch.allocator(), [&](keel::usize i) {
            specs.push_back(GrpStatSpec{kDefaultCodes[i], nullptr});
        });
    }

    if (outs.empty()) return;
    if (N == 0u) {
        eachIndex(outs.size(), scratch.allocator(), [&](keel::usize i) {
            outs[i] = Value::matrix(0u, C, ValueType::DOUBLE, mr);
        });
        return;
    }

    keel::Array<keel::f64> gJoint(N, keel::kNaN, scratch.allocator());
    keel::usize G = 1u;
    keel::Array<keel::Array<keel::String>> jointNames(scratch.allocator());

    if (!multiGroup) {
        keel::Array<keel::String> names0(scratch.allocator());
        gJoint.clear();
        extractGroupIndex(group, gJoint, names0, nullptr, "grpstats", scratch.allocator(), mr);
        jointNames.reserve(names0.size());
        eachIndex(names0.size(), scratch.allocator(), [&](keel::usize r) {
            jointNames.push_back(keel::Array<keel::String>(scratch.allocator()));
            jointNames.back().push_back(names0[r].clone());
        });
    } else {
        G = group.numel();
        keel::Array<keel::Array<keel::f64>> perG(scratch.allocator());
        keel::Array<keel::Array<keel::String>> perNames(scratch.allocator());
        eachIndex(G, scratch.allocator(), [&](keel::usize j) {
            perG.push_back(keel::Array<keel::f64>(scratch.allocator()));
            perNames.push_back(keel::Array<keel::String>(scratch.allocator()));
            extractGroupIndex(cells::at(group, j), perG.back(), perNames.back(), nullptr,
                              "grpstats", scratch.allocator(), mr);
        });

        keel::Array<keel::usize> validRows(scratch.allocator());
        keel::Array<keel::usize> tupleBuf(N * G, scratch.allocator());
        eachIndex(N, scratch.allocator(), [&](keel::usize r) {
            bool ok = true;
            eachIndex(G, scratch.allocator(), [&](keel::usize j) {
                const keel::f64 v = perG[j][r];
                if (keel::is_nan(v)) { ok = false; return; }
                tupleBuf[r * G + j] = keel::as<keel::usize>(v) - 1u;
            });
            if (ok) validRows.push_back(r);
        });

        auto tupleLess = [&](keel::usize ra, keel::usize rb) {
            keel::i32 cmp = 0;
            eachIndex(G, scratch.allocator(), [&](keel::usize j) {
                if (cmp != 0) return;
                const keel::usize va = tupleBuf[ra * G + j];
                const keel::usize vb = tupleBuf[rb * G + j];
                if (va != vb) cmp = (va < vb) ? -1 : 1;
            });
            return cmp < 0;
        };
        auto tupleEq = [&](keel::usize ra, keel::usize rb) {
            bool eq = true;
            eachIndex(G, scratch.allocator(), [&](keel::usize j) {
                if (tupleBuf[ra * G + j] != tupleBuf[rb * G + j]) eq = false;
            });
            return eq;
        };

        keel::Array<keel::usize> sortedRows(validRows.as_ref(), scratch.allocator());
        keel::sort(sortedRows.begin(), sortedRows.end(), tupleLess);
        keel::Array<keel::usize> repRows(scratch.allocator());
        eachIndex(sortedRows.size(), scratch.allocator(), [&](keel::usize i) {
            const keel::usize r = sortedRows[i];
            if (repRows.empty() || !tupleEq(repRows.back(), r)) {
                repRows.push_back(r);
                jointNames.push_back(keel::Array<keel::String>(scratch.allocator()));
                eachIndex(G, scratch.allocator(), [&](keel::usize j) {
                    const keel::usize cIdx = tupleBuf[r * G + j];
                    jointNames.back().push_back(perNames[j][cIdx].clone());
                });
            }
            gJoint[r] = keel::as<keel::f64>(repRows.size());
        });
    }

    const keel::usize Ng = jointNames.size();
    keel::Array<keel::i32> builtinCodes(scratch.allocator());
    eachIndex(specs.size(), scratch.allocator(), [&](keel::usize i) {
        if (specs[i].code >= 0) builtinCodes.push_back(specs[i].code);
    });

    const auto xv = coerce::viewDouble(x, scratch);
    keel::Array<keel::Array<keel::f64>> mats(scratch.allocator());
    if (!builtinCodes.empty() && Ng > 0u) {
        keel::discard(stem::stats::grpstats_matrix(
            keel::MatRef<keel::f64>(xv, N, C), gJoint.as_ref(), builtinCodes.as_ref(), mats, scratch.allocator()));
    }

    keel::usize bIdx = 0u;
    const keel::usize emit = keel::min(specs.size(), outs.size());
    eachIndex(emit, scratch.allocator(), [&](keel::usize f) {
        const GrpStatSpec &sp = specs[f];
        if (sp.code >= 0) {
            if (Ng == 0u) {
                outs[f] = Value::matrix(0u, C, ValueType::DOUBLE, mr);
            } else {
                const auto &arr = mats[bIdx];
                const keel::usize matNg = arr.size() / keel::max<keel::usize>(C, 1u);
                Value m = Value::matrix(matNg, C, ValueType::DOUBLE, mr);
                if (!arr.empty()) keel::copy_n(arr.data(), arr.size(), m.dataMut<keel::f64>());
                outs[f] = keel::move(m);
            }
            ++bIdx;
            return;
        }
        if (sp.code == -1) {
            outs[f] = (Ng == 0u) ? cells::create(0u, G, mr)
                : cells::fromGrid(Ng, G, mr, [&](keel::usize gi, keel::usize j) {
                      return Value::fromString(jointNames[gi][j], mr);
                  });
            return;
        }
        if (Ng == 0u) {
            outs[f] = Value::matrix(0u, C, ValueType::DOUBLE, mr);
            return;
        }
        Value outMat;
        keel::usize outC = 0u;
        eachIndex(Ng, scratch.allocator(), [&](keel::usize gi) {
            const keel::f64 gCode = keel::as<keel::f64>(gi + 1u);
            keel::Array<keel::usize> rowsInGrp(scratch.allocator());
            eachIndex(N, scratch.allocator(), [&](keel::usize r) {
                if (gJoint[r] == gCode) rowsInGrp.push_back(r);
            });
            Value subX = Value::matrix(rowsInGrp.size(), C, ValueType::DOUBLE, scratch.allocator());
            keel::f64 *sd = subX.dataMut<keel::f64>();
            const keel::usize nG = rowsInGrp.size();
            eachIndex(C, scratch.allocator(), [&](keel::usize col) {
                eachIndex(nG, scratch.allocator(), [&](keel::usize rIdx) {
                    sd[rIdx + col * nG] = xv[rowsInGrp[rIdx] + col * N];
                });
            });
            const Value argArr[1] = {keel::move(subX)};
            const Value res = detail::invokeCallbackScalar(
                ctx, *sp.fh, keel::ArrayRef<Value>(argArr, 1u), "grpstats", scratch.allocator());
            const auto rv = coerce::viewDouble(res, scratch);
            if (gi == 0u) {
                outC = rv.size();
                outMat = Value::matrix(Ng, outC, ValueType::DOUBLE, mr);
            } else if (rv.size() != outC) {
                throw Error("grpstats: custom function outputs must have consistent width across groups",
                            0, 0, "grpstats", "", "numkit:grpstats:CustomWidth");
            }
            keel::f64 *om = outMat.dataMut<keel::f64>();
            eachIndex(outC, scratch.allocator(), [&](keel::usize col) {
                om[gi + col * Ng] = rv[col];
            });
        });
        outs[f] = keel::move(outMat);
    });
}

Value grpstats(const Value &x, const Value &group, keel::ArrayRef<Value> opts,
               PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    grpstats(x, group, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::stats
