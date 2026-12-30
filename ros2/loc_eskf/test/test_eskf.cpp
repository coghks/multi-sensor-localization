// Analytic Jacobians against central finite differences (same checks as
// tests/test_eskf_jacobians.py).
#include <gtest/gtest.h>

#include <random>

#include "loc_eskf/eskf.hpp"
#include "loc_eskf/so3.hpp"

using namespace loc_eskf;

namespace {
constexpr double kG = 9.79;

struct Case {
  NominalState x;
  Vector3d w0, f0, w1, f1;
};

Case randomCase(unsigned seed) {
  std::mt19937 g(seed);
  auto n = [&](double s) {
    std::normal_distribution<double> d(0.0, s);
    return Vector3d(d(g), d(g), d(g));
  };
  Case c;
  c.x.p = n(10);
  c.x.v = n(5);
  c.x.q = so3::RToQuat(so3::exp(n(1)));
  c.x.ba = n(0.1);
  c.x.bg = n(0.01);
  c.w0 = n(0.5);
  c.w1 = n(0.5);
  c.f0 = n(1) + Vector3d(0, 0, kG);
  c.f1 = c.f0 + n(0.5);
  return c;
}
}  // namespace

class FTest : public ::testing::TestWithParam<std::tuple<Scheme, double, unsigned>> {};

TEST_P(FTest, MatchesFiniteDifference) {
  const auto [scheme, dt, seed] = GetParam();
  const Case c = randomCase(seed);
  const Matrix15d Fa = errorJacobian(c.x, c.w0, c.f0, c.w1, c.f1, dt, scheme);
  const double eps = 1e-6;
  const NominalState n1 = propagateNominal(c.x, c.w0, c.f0, c.w1, c.f1, dt, kG, scheme);
  Matrix15d Fn;
  for (int j = 0; j < kN; ++j) {
    Vector15d d = Vector15d::Zero();
    d[j] = eps;
    const NominalState tp = propagateNominal(inject(c.x, d), c.w0, c.f0, c.w1, c.f1, dt, kG, scheme);
    const NominalState tm = propagateNominal(inject(c.x, -d), c.w0, c.f0, c.w1, c.f1, dt, kG, scheme);
    Fn.col(j) = (difference(tp, n1) - difference(tm, n1)) / (2 * eps);
  }
  EXPECT_LT((Fa - Fn).cwiseAbs().maxCoeff(), 1e-7 * std::max(1.0, dt * dt * 20));
}

INSTANTIATE_TEST_SUITE_P(Schemes, FTest,
                         ::testing::Combine(::testing::Values(Scheme::Midpoint, Scheme::Euler),
                                            ::testing::Values(0.005, 0.1, 1.0),
                                            ::testing::Values(0u, 1u, 2u, 3u)));

TEST(Eskf, InjectDifferenceRoundTrip) {
  const Case c = randomCase(9);
  std::mt19937 g(1);
  std::normal_distribution<double> d(0, 0.1);
  Vector15d dx;
  for (int i = 0; i < kN; ++i) dx[i] = d(g);
  EXPECT_LT((difference(inject(c.x, dx), c.x) - dx).norm(), 1e-12);
}

TEST(Eskf, GnssAndNhcJacobians) {
  const Case c = randomCase(5);
  Eskf f(c.x, Matrix15d::Identity(), {}, kG, Vector3d(0.5, -0.2, 1.2));
  Vector3d h;
  Eigen::Matrix<double, 3, kN> Ha;
  f.gnssModel(&h, &Ha);
  Eigen::Vector2d h2;
  Eigen::Matrix<double, 2, kN> Na;
  f.nhcModel(&h2, &Na);
  const double eps = 1e-6;
  for (int j = 0; j < kN; ++j) {
    Vector15d d = Vector15d::Zero();
    d[j] = eps;
    const NominalState xp = inject(c.x, d), xm = inject(c.x, -d);
    const Vector3d gp = xp.p + xp.R() * f.lever(), gm = xm.p + xm.R() * f.lever();
    EXPECT_LT((Ha.col(j) - (gp - gm) / (2 * eps)).norm(), 1e-8);
    const Vector3d vp = xp.R().transpose() * xp.v, vm = xm.R().transpose() * xm.v;
    EXPECT_LT((Na.col(j) - (vp - vm).tail<2>() / (2 * eps)).norm(), 1e-7);
  }
}

TEST(Eskf, NhcYawAndRelativePoseJacobians) {
  const Case c = randomCase(5);
  Matrix15d A = Matrix15d::Random() * 0.1;
  Eskf f(c.x, A * A.transpose() + 1e-3 * Matrix15d::Identity());
  f.clonePose();
  for (int k = 0; k < 20; ++k) f.predict(c.w0, c.f0, c.w1, c.f1, 0.02);
  const Vector3d pc = f.clonePosition();
  const Matrix3d Rc = f.cloneRotation();
  Vector3d dp0;
  Matrix3d dR0;
  Eigen::Matrix<double, 6, kNc> Ha;
  f.relativePoseModel(&dp0, &dR0, &Ha);
  const double yaw = -0.3, eps = 1e-6;
  Eigen::Vector2d h2;
  Eigen::Matrix<double, 2, kN> Na;
  f.nhcModel(&h2, &Na, yaw);
  auto rel = [&](const Eigen::Matrix<double, kNc, 1>& d) {
    const NominalState x = inject(f.x(), d.head<kN>());
    const Matrix3d R1 = Rc * so3::exp(d.segment<3>(kThc));
    Vector6d y;
    y << R1.transpose() * (x.p - pc - d.segment<3>(kPc)), so3::log(dR0.transpose() * R1.transpose() * x.R());
    return y;
  };
  auto lateral = [&](const NominalState& x) {
    const Vector3d v = x.R().transpose() * x.v;
    return Eigen::Vector2d(-std::sin(yaw) * v.x() + std::cos(yaw) * v.y(), v.z());
  };
  EXPECT_LT((h2 - lateral(f.x())).norm(), 1e-12);
  for (int j = 0; j < kNc; ++j) {
    Eigen::Matrix<double, kNc, 1> d = Eigen::Matrix<double, kNc, 1>::Zero();
    d[j] = eps;
    EXPECT_LT((Ha.col(j) - (rel(d) - rel(-d)) / (2 * eps)).norm(), 1e-7) << j;
    if (j < kN) {
      const Eigen::Vector2d n = lateral(inject(f.x(), d.head<kN>())) - lateral(inject(f.x(), -d.head<kN>()));
      EXPECT_LT((Na.col(j) - n / (2 * eps)).norm(), 1e-7) << j;
    }
  }
}

TEST(Eskf, StationaryStaysPut) {
  NominalState x;
  Eskf f(x, Matrix15d::Identity() * 1e-4);
  const Vector3d w = Vector3d::Zero(), fs(0, 0, kG);
  for (int k = 0; k < 10000; ++k) f.predict(w, fs, w, fs, 0.01);
  EXPECT_LT(f.x().p.norm(), 1e-9);
  EXPECT_LT(f.x().v.norm(), 1e-9);
}
