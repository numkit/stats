// toolboxes/stats/tests/rng_size_test.cpp
// the 14 stats.dist RNG functions.
// Closes: betarnd, binornd, chi2rnd, exprnd, frnd, gamrnd, lognrnd,
// normrnd, poissrnd, raylrnd, trnd, unidrnd, unifrnd, wblrnd.

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/bundle/standard_engine.hpp>
#include <gtest/gtest.h>

using namespace numkit;

class RngSizeTest : public ::testing::Test
{
public:
    StandardEngine engine;
    void SetUp() override {}
    Value eval(const std::string &c) { return engine.eval(c); }
    double evalScalar(const std::string &c) { return eval(c).toScalar(); }
};

// 2026-05-08 — gap closure: vector-size form `<rnd>(..., [m n])`
// previously threw "Cannot convert double to scalar". Now uses shared
// `parse_rng_size` helper.

TEST_F(RngSizeTest, NormrndVectorSize)
{
    eval("a = normrnd(0, 1, [2 5]);");
    EXPECT_DOUBLE_EQ(evalScalar("size(a, 1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(a, 2)"), 5.0);
}

TEST_F(RngSizeTest, NormrndScalarShortcut)
{
    eval("a = normrnd(0, 1, 4);");  // n×n
    EXPECT_DOUBLE_EQ(evalScalar("size(a, 1)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(a, 2)"), 4.0);
}

TEST_F(RngSizeTest, NormrndScalarMxN)
{
    eval("a = normrnd(0, 1, 3, 7);");
    EXPECT_DOUBLE_EQ(evalScalar("size(a, 1)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(a, 2)"), 7.0);
}

#define VECTOR_SZ_TEST(NAME, EXPR)                                           \
    TEST_F(RngSizeTest, NAME)                                                \
    {                                                                        \
        eval("a = " EXPR ";");                                               \
        EXPECT_DOUBLE_EQ(evalScalar("size(a, 1)"), 2.0);                    \
        EXPECT_DOUBLE_EQ(evalScalar("size(a, 2)"), 3.0);                    \
    }

VECTOR_SZ_TEST(BetarndVecSz,   "betarnd(2, 5, [2 3])")
VECTOR_SZ_TEST(BinorndVecSz,   "binornd(10, 0.5, [2 3])")
VECTOR_SZ_TEST(Chi2rndVecSz,   "chi2rnd(5, [2 3])")
VECTOR_SZ_TEST(ExprndVecSz,    "exprnd(1, [2 3])")
VECTOR_SZ_TEST(FrndVecSz,      "frnd(5, 10, [2 3])")
VECTOR_SZ_TEST(GamrndVecSz,    "gamrnd(2, 1, [2 3])")
VECTOR_SZ_TEST(LognrndVecSz,   "lognrnd(0, 1, [2 3])")
VECTOR_SZ_TEST(PoissrndVecSz,  "poissrnd(2, [2 3])")
VECTOR_SZ_TEST(RaylrndVecSz,   "raylrnd(1, [2 3])")
VECTOR_SZ_TEST(TrndVecSz,      "trnd(5, [2 3])")
VECTOR_SZ_TEST(UnidrndVecSz,   "unidrnd(10, [2 3])")
VECTOR_SZ_TEST(UnifrndVecSz,   "unifrnd(0, 1, [2 3])")
VECTOR_SZ_TEST(WblrndVecSz,    "wblrnd(1, 1, [2 3])")

TEST_F(RngSizeTest, ParamArrayBroadcastAllDistributions)
{
    eval("b1 = betarnd([2 3 4], [5 6 7]);"
         "b2 = betarnd(2, [5 6 7; 8 9 10]);"
         "p1 = poissrnd([1 2 3 4]);"
         "u1 = unifrnd([0 10], [1 20]);"
         "n1 = binornd([5 10], 0.5);"
         "e1 = exprnd([1; 2; 3]);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(b1)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(b2, 1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(b2, 2)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(p1)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(u1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(n1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(e1, 1)"), 3.0);
}
