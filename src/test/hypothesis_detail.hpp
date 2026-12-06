// modules/stats/src/test/hypothesis_detail.hpp
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <numkit/stats/test/hypothesis.hpp>
#include <numkit/value/value.hpp>

namespace numkit::stats {

inline TestTail parse_tail(keel::StringRef s, TestTail def) noexcept
{
    if (s == "both" || s == "unequal")  return TestTail::Both;
    if (s == "right" || s == "larger")  return TestTail::Right;
    if (s == "left" || s == "smaller")  return TestTail::Left;
    return def;
}

keel::Tuple<Value, Value, Value, Value>
vartestn_full(const Value &x, const Value &group, keel::i32 test,
              keel::Allocator *mr);

keel::Tuple<Value, Value, Value, Value>
ttest_dim(const Value &x, keel::f64 m, keel::f64 alpha, TestTail tail, keel::i32 dim,
          keel::Allocator *mr);

keel::Tuple<Value, Value, Value, Value>
ttest2_dim(const Value &x, const Value &y, keel::f64 alpha, TestTail tail,
           keel::StringRef vartype, keel::i32 dim,
           keel::Allocator *mr);

keel::Tuple<Value, Value, Value, Value>
ztest_dim(const Value &x, keel::f64 m, keel::f64 sigma, keel::f64 alpha, TestTail tail,
          keel::i32 dim, keel::Allocator *mr);

keel::Tuple<Value, Value, Value, Value>
vartest_dim(const Value &x, keel::f64 v, keel::f64 alpha, TestTail tail, keel::i32 dim,
            keel::Allocator *mr);

keel::Tuple<Value, Value, Value, Value>
vartest2_dim(const Value &x, const Value &y, keel::f64 alpha, TestTail tail,
             keel::i32 dim, keel::Allocator *mr);

} // namespace numkit::stats
