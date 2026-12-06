// modules/stats/src/regress/regress_detail.hpp
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <numkit/value/value.hpp>

namespace numkit::stats {

// regress_full: full regress() worker -> [b, bint, r, rint, stats]. Def in regress.cpp.
keel::Tuple<Value, Value, Value, Value, Value>
regress_full(const Value &y, const Value &X, keel::f64 alpha,
             keel::Allocator *mr);

} // namespace numkit::stats
