#include <gtest/gtest.h>

#include <random>

#include "loc_eskf/so3.hpp"

using namespace loc_eskf;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector4d;

namespace {
Vector3d randVec(std::mt19937& g, double s) {
  std::normal_distribution<double> n(0.0, s);
  return Vector3d(n(g), n(g), n(g));
}
}  // namespace

TEST(So3, ExpIsRotation) {
  std::mt19937 g(1);
  for (int k = 0; k < 50; ++k) {
    const Matrix3d R = so3::exp(randVec(g, 1.0));
    EXPECT_LT((R.transpose() * R - Matrix3d::Identity()).norm(), 1e-12);
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
  }
}

TEST(So3, LogInvertsExpIncludingSmallAndNearPi) {
  std::mt19937 g(2);
  for (double s : {1e-9, 1e-4, 0.5, 2.0}) {
    for (int k = 0; k < 20; ++k) {
      Vector3d phi = randVec(g, s);
      if (phi.norm() > M_PI - 1e-3) phi *= (M_PI - 1e-3) / phi.norm();
      EXPECT_LT((so3::log(so3::exp(phi)) - phi).norm(), 1e-9 * std::max(1.0, phi.norm()));
    }
  }
  const Vector3d a = Vector3d(1, 2, -0.5).normalized();
  const Vector3d phi = (M_PI - 1e-6) * a;
  EXPECT_LT((so3::log(so3::exp(phi)) - phi).norm(), 1e-5);
}

TEST(So3, QuaternionMatchesMatrix) {
  std::mt19937 g(3);
  for (int k = 0; k < 30; ++k) {
    const Vector3d a = randVec(g, 1.0), b = randVec(g, 1.0);
    const Vector4d q = so3::quatMul(so3::quatExp(a), so3::quatExp(b));
    EXPECT_LT((so3::quatToR(q) - so3::exp(a) * so3::exp(b)).norm(), 1e-12);
    EXPECT_LT((so3::quatToR(so3::RToQuat(so3::exp(a))) - so3::exp(a)).norm(), 1e-12);
  }
}

TEST(So3, RightJacobian) {
  std::mt19937 g(4);
  for (int k = 0; k < 20; ++k) {
    const Vector3d phi = randVec(g, 1.0), d = randVec(g, 1e-6);
    const Matrix3d lhs = so3::exp(phi + d);
    const Matrix3d rhs = so3::exp(phi) * so3::exp(so3::rightJacobian(phi) * d);
    EXPECT_LT((lhs - rhs).norm(), 1e-11);
    EXPECT_LT((so3::rightJacobian(phi) * so3::rightJacobianInv(phi) - Matrix3d::Identity()).norm(),
              1e-10);
  }
}
