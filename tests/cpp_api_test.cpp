// tests/cpp_api_test.cpp — Direct C++20 public API tests for flat <numkit/stats.hpp>.

#include <gtest/gtest.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/sys/rng_context.hpp>
#include <numkit/stats.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

using namespace numkit;

namespace {

Value vec1xN(keel::ArrayRef<keel::f64> xs)
{
    return fromBuffer(Dims{1u, xs.size()}, xs, ValueType::DOUBLE);
}

Value vecNx1(keel::ArrayRef<keel::f64> xs)
{
    return fromBuffer(Dims{xs.size(), 1u}, xs, ValueType::DOUBLE);
}

Value matColMajor(keel::usize rows, keel::usize cols, keel::ArrayRef<keel::f64> xs)
{
    return fromBuffer(Dims{rows, cols}, xs, ValueType::DOUBLE);
}

} // namespace

TEST(StatsCppApiTest, DescriptiveCoreAndStructuredBindings)
{
    const keel::f64 xs[6] = {1.0, 2.0, 2.0, 3.0, 4.0, 6.0};
    Value x = vec1xN(xs);

    EXPECT_NEAR(stats::median(x).toScalar(), 2.5, 1e-12);
    EXPECT_NEAR(stats::quantile(x, Value::scalar(0.5)).toScalar(), 2.5, 1e-12);
    EXPECT_NEAR(stats::var(x).toScalar(), 3.2, 1e-12);
    EXPECT_NEAR(stats::stdev(x).toScalar(), keel::sqrt(3.2), 1e-12);

    auto [m, f, c] = stats::mode<3>(x);
    EXPECT_NEAR(m.toScalar(), 2.0, 1e-12);
    EXPECT_NEAR(f.toScalar(), 2.0, 1e-12);
    EXPECT_TRUE(c.isCell());

    const keel::f64 x2[4] = {1.0, 2.0, 3.0, 4.0};
    const keel::f64 y2[4] = {2.0, 4.0, 6.0, 8.0};
    auto [r, p] = stats::corrcoef<2>(vecNx1(x2), {vecNx1(y2)});
    EXPECT_NEAR(r.data<keel::f64>()[1], 1.0, 1e-12);
    EXPECT_LT(p.data<keel::f64>()[1], 1e-6);
}

TEST(StatsCppApiTest, CleaningMovingAndSplines)
{
    const keel::f64 ox[7] = {1.0, 1.1, 0.9, 50.0, 1.05, 0.95, 1.0};
    Value x = vec1xN(ox);

    auto [tf, lo, hi, center] = stats::isoutlier<4>(x);
    EXPECT_TRUE(tf.isLogical());
    EXPECT_EQ(tf.logicalSpan().data()[3], keel::u8{1});
    EXPECT_LT(lo.toScalar(), hi.toScalar());
    EXPECT_NEAR(center.toScalar(), 1.0, 1e-12);

    auto [b, rmTf] = stats::rmoutliers<2>(x);
    EXPECT_EQ(b.numel(), 6u);
    EXPECT_EQ(rmTf.logicalSpan().data()[3], keel::u8{1});

    Value filled = stats::filloutliers(x, Value::fromString("clip"));
    EXPECT_LT(filled.data<keel::f64>()[3], 50.0);

    const keel::f64 lin[4] = {3.0, 5.0, 7.0, 9.0};
    Value det = stats::detrend(vec1xN(lin));
    EXPECT_NEAR(det.data<keel::f64>()[0], 0.0, 1e-12);
    EXPECT_NEAR(det.data<keel::f64>()[3], 0.0, 1e-12);

    Value mv = stats::movmean(vec1xN(lin), Value::scalar(3.0));
    EXPECT_NEAR(mv.data<keel::f64>()[1], 5.0, 1e-12);

    auto [yh, idx, xm, xs] = stats::hampel<4>(x);
    EXPECT_EQ(idx.numel(), 7u);
    EXPECT_NEAR(xm.data<keel::f64>()[3], 1.0, 1e-12);
    (void)yh;
    (void)xs;

    const keel::f64 sx[4] = {0.0, 1.0, 2.0, 3.0};
    const keel::f64 sy[4] = {0.0, 1.0, 4.0, 9.0};
    Value pp = stats::csapi(vec1xN(sx), vec1xN(sy));
    Value yq = stats::fnval(pp, Value::scalar(1.5));
    EXPECT_NEAR(yq.toScalar(), 2.25, 0.15);
}

TEST(StatsCppApiTest, DistributionsObjectsAndFitting)
{
    EXPECT_NEAR(stats::normpdf(Value::scalar(0.0)).toScalar(), 0.3989422804014327, 1e-12);
    EXPECT_NEAR(stats::normcdf(Value::scalar(0.0)).toScalar(), 0.5, 1e-12);
    EXPECT_NEAR(stats::norminv(Value::scalar(0.5)).toScalar(), 0.0, 1e-12);

    auto [mn, vr] = stats::normstat<2>(Value::scalar(2.0), Value::scalar(3.0));
    EXPECT_NEAR(mn.toScalar(), 2.0, 1e-12);
    EXPECT_NEAR(vr.toScalar(), 9.0, 1e-12);

    sys::RngContext rng1, rng2;
    rng1.seed(42u);
    rng2.seed(42u);
    const Value szOpts[2] = {Value::scalar(1.0), Value::scalar(4.0)};
    Value r1 = stats::normrnd(Value::scalar(0.0), Value::scalar(1.0),
                              keel::ArrayRef<Value>(szOpts, 2u), &rng1);
    Value r2 = stats::normrnd(Value::scalar(0.0), Value::scalar(1.0),
                              keel::ArrayRef<Value>(szOpts, 2u), &rng2);
    EXPECT_EQ(r1.numel(), 4u);
    EXPECT_NEAR(r1.data<keel::f64>()[0], r2.data<keel::f64>()[0], 1e-15);

    const Value mkOpts[4] = {
        Value::fromString("mu"), Value::scalar(0.0),
        Value::fromString("sigma"), Value::scalar(1.0),
    };
    Value pd = stats::makedist(Value::fromString("Normal"), keel::ArrayRef<Value>(mkOpts, 4u));
    Value pdTrunc = stats::truncate(pd, Value::scalar(-1.0), Value::scalar(1.0));
    EXPECT_NEAR(stats::cdf(pdTrunc, Value::scalar(0.0)).toScalar(), 0.5, 1e-12);
    EXPECT_GT(stats::pdf(pdTrunc, Value::scalar(0.0)).toScalar(), 0.39894228);
    EXPECT_NEAR(stats::icdf(pdTrunc, Value::scalar(0.5)).toScalar(), 0.0, 1e-12);

    const keel::f64 sample[8] = {1.2, 2.0, 2.3, 2.8, 3.1, 3.5, 3.9, 4.4};
    auto [muhat, sighat, muci, sigci] = stats::normfit<4>(vecNx1(sample));
    EXPECT_NEAR(muhat.toScalar(), 2.9, 1e-12);
    EXPECT_GT(sighat.toScalar(), 0.5);
    EXPECT_EQ(muci.numel(), 2u);
    EXPECT_EQ(sigci.numel(), 2u);

    const keel::f64 grp[5] = {10.0, 20.0, 10.0, 30.0, 20.0};
    auto [g, gn, gl] = stats::grp2idx<3>(vecNx1(grp));
    EXPECT_EQ(g.numel(), 5u);
    EXPECT_NEAR(g.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(g.data<keel::f64>()[1], 2.0, 1e-12);
    EXPECT_NEAR(g.data<keel::f64>()[2], 1.0, 1e-12);
    EXPECT_EQ(gn.numel(), 3u);
    EXPECT_EQ(gl.numel(), 3u);

    auto [hl, pl, kl, cl] = stats::lillietest<4>(vecNx1(sample));
    EXPECT_EQ(hl.toScalar(), 0.0);
    EXPECT_GT(pl.toScalar(), 0.05);
    EXPECT_GT(kl.toScalar(), 0.0);
    EXPECT_GT(cl.toScalar(), 0.0);
}

TEST(StatsCppApiTest, ClusterPcaHypothesisAnovaAndRegress)
{
    const keel::f64 pts[6] = {0.0, 0.1, 10.0, 0.0, 0.1, 10.0};
    Value Xpts = matColMajor(3u, 2u, pts);
    Value d = stats::pdist(Xpts);
    EXPECT_EQ(d.numel(), 3u);

    auto [idx, centers] = stats::kmeans<2>(Xpts, Value::scalar(2.0));
    EXPECT_EQ(idx.numel(), 3u);
    EXPECT_EQ(centers.dims().rows(), 2u);
    EXPECT_EQ(centers.dims().cols(), 2u);

    const keel::f64 fcmPts[12] = {0.0, 0.1, 0.2, 10.0, 10.1, 10.2,
                                  0.0, 0.1, 0.2, 10.0, 10.1, 10.2};
    auto [fCenters, fU, fObj] = stats::fcm<3>(matColMajor(6u, 2u, fcmPts), Value::scalar(2.0));
    EXPECT_EQ(fCenters.dims().rows(), 2u);
    EXPECT_EQ(fCenters.dims().cols(), 2u);
    EXPECT_EQ(fU.dims().rows(), 2u);
    EXPECT_EQ(fU.dims().cols(), 6u);
    EXPECT_GE(fObj.dims().rows(), 1u);
    EXPECT_EQ(fObj.dims().cols(), 1u);
    for (keel::usize c = 0u; c < 6u; ++c) {
        EXPECT_NEAR(fU.data<keel::f64>()[0u + c * 2u] + fU.data<keel::f64>()[1u + c * 2u], 1.0, 1e-12);
    }

    const keel::f64 pcaData[8] = {1.0, 2.0, 3.0, 4.0, 2.0, 4.1, 5.9, 8.0};
    auto [coeff, score, latent] = stats::pca<3>(matColMajor(4u, 2u, pcaData));
    EXPECT_EQ(coeff.dims().rows(), 2u);
    EXPECT_EQ(score.dims().rows(), 4u);
    EXPECT_GT(latent.data<keel::f64>()[0], latent.data<keel::f64>()[1]);

    const keel::f64 tx[6] = {5.1, 5.2, 4.9, 5.0, 5.1, 4.8};
    auto [ht, pt, ci, st] = stats::ttest<4>(vecNx1(tx));
    EXPECT_NEAR(ht.toScalar(), 1.0, 1e-12);
    EXPECT_LT(pt.toScalar(), 0.001);
    EXPECT_EQ(ci.numel(), 2u);
    EXPECT_TRUE(st.isStruct());

    const keel::f64 ay[6] = {1.0, 2.0, 3.0, 10.0, 11.0, 12.0};
    const keel::f64 ag[6] = {1.0, 1.0, 1.0, 2.0, 2.0, 2.0};
    auto [pa, tbl, ast] = stats::anova1<3>(vecNx1(ay), vecNx1(ag));
    EXPECT_LT(pa.toScalar(), 0.001);
    EXPECT_TRUE(tbl.isCell());
    EXPECT_TRUE(ast.isStruct());

    const keel::f64 rx[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0};
    const keel::f64 ry[4] = {3.0, 5.0, 7.0, 9.0};
    auto [beta, bint] = stats::regress<2>(vecNx1(ry), matColMajor(4u, 2u, rx));
    EXPECT_NEAR(beta.data<keel::f64>()[0], 1.0, 1e-10);
    EXPECT_NEAR(beta.data<keel::f64>()[1], 2.0, 1e-10);
    EXPECT_EQ(bint.dims().rows(), 2u);

    const keel::f64 xpred[4] = {1.0, 2.0, 3.0, 4.0};
    Value mdl = stats::fitlm(matColMajor(4u, 1u, xpred), {vecNx1(ry)});
    Value yhat = stats::predict(mdl, vecNx1(xpred));
    EXPECT_NEAR(yhat.data<keel::f64>()[0], 3.0, 1e-10);
    EXPECT_NEAR(yhat.data<keel::f64>()[3], 9.0, 1e-10);
}

TEST(StatsCppApiTest, InstallRegistersAllManifestBuiltins)
{
    sys::RngContext rng;
    sys::LitePluginContext ctx(&rng);
    stats::install(ctx);

    EXPECT_TRUE(ctx.hasFunction("stats", "var"));
    EXPECT_TRUE(ctx.hasFunction("stats", "std"));
    EXPECT_TRUE(ctx.hasFunction("stats", "ksdensity"));
    EXPECT_TRUE(ctx.hasFunction("stats", "kde"));
    EXPECT_TRUE(ctx.hasFunction("stats", "fitlm"));
    EXPECT_TRUE(ctx.hasFunction("stats", "copulacdf"));
    EXPECT_TRUE(ctx.hasFunction("stats", "fcm"));
    EXPECT_TRUE(ctx.hasFunction("stats", "nlinfit"));
}
