// toolboxes/stats/src/descriptive/cholcov.cpp
// Thin Value wrapper over stem::stats::cholcov.

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <stem/stats.h>
#include <numkit/stats/descriptive/descriptive.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::stats {

namespace {

void cholcov_argcheck(const Value &SIGMA)
{
    if (SIGMA.dims().rows() != SIGMA.dims().cols())
        throw Error("cholcov: SIGMA must be square",
                    0, 0, "cholcov", "", "numkit:cholcov:NotSquare");
}

} // namespace

keel::Pair<Value, Value>
cholcov(const Value &SIGMA, keel::Allocator *mr)
{
    cholcov_argcheck(SIGMA);
    const keel::usize R = SIGMA.dims().rows();
    if (R == 0) {
        Value T = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return {keel::move(T), Value::scalar(0.0, mr)};
    }

    const auto res_r = stem::stats::cholcov(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(SIGMA.doubleData(), R * R), R, R), mr);
    if (!res_r.is_ok())
        throw Error("cholcov: invalid matrix", 0, 0, "cholcov", "", "numkit:cholcov:Invalid");

    const auto &res = *res_r;
    if (res.non_pd_count > 0) {
        Value T = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        return {keel::move(T), Value::scalar(keel::as<keel::f64>(res.non_pd_count), mr)};
    }

    Value T = Value::matrix(res.rows, res.cols, ValueType::DOUBLE, mr);
    if (!res.t.empty())
        keel::copy_n(res.t.data(), res.rows * res.cols, T.doubleDataMut());
    return {keel::move(T), Value::scalar(0.0, mr)};
}

} // namespace numkit::stats
