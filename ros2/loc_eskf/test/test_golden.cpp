// Same inputs as the Python reference (scripts/tools/make_golden.py) -> same state and
// covariance. Tolerances are near double round-off: the two implementations do the same
// arithmetic in nearly the same order.
#include <gtest/gtest.h>

#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "loc_eskf/eskf.hpp"

using namespace loc_eskf;

namespace {
std::vector<double> parse(const std::string& line, std::string* kind) {
  std::stringstream ss(line);
  std::string tok;
  std::getline(ss, *kind, ',');
  std::vector<double> v;
  while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
  return v;
}

NominalState stateFrom(const double* s) {
  NominalState x;
  x.p = Vector3d(s[0], s[1], s[2]);
  x.v = Vector3d(s[3], s[4], s[5]);
  x.q = Vector4d(s[6], s[7], s[8], s[9]);
  x.ba = Vector3d(s[10], s[11], s[12]);
  x.bg = Vector3d(s[13], s[14], s[15]);
  return x;
}

Matrix15d matFrom(const double* s) {
  Matrix15d P;
  for (int i = 0; i < kN; ++i)
    for (int j = 0; j < kN; ++j) P(i, j) = s[i * kN + j];
  return P;
}
template <int R, int C>
Eigen::Matrix<double, R, C> rowMajor(const double* s) {
  Eigen::Matrix<double, R, C> M;
  for (int i = 0; i < R; ++i)
    for (int j = 0; j < C; ++j) M(i, j) = s[i * C + j];
  return M;
}

void replayGolden(const std::string& name, int min_checks) {
  std::ifstream in(std::string(LOC_ESKF_TEST_DATA) + "/" + name);
  ASSERT_TRUE(in.good()) << name << " missing: run scripts/tools/make_golden.py";
  std::unique_ptr<Eskf> f;
  std::string line, kind;
  int checks = 0, clone_checks = 0;
  double worst_x = 0, worst_P = 0, last_nis = 0;
  while (std::getline(in, line)) {
    const std::vector<double> v = parse(line, &kind);
    if (kind == "init") {
      NoiseParams n{v[241], v[242], v[243], v[244]};
      f = std::make_unique<Eskf>(stateFrom(&v[0]), matFrom(&v[16]), n, v[245],
                                 Vector3d(v[246], v[247], v[248]));
    } else if (kind == "predict") {
      f->predict(Vector3d(v[0], v[1], v[2]), Vector3d(v[3], v[4], v[5]),
                 Vector3d(v[6], v[7], v[8]), Vector3d(v[9], v[10], v[11]), v[12]);
    } else if (kind == "gnss") {
      last_nis = f->updateGnss(Vector3d(v[0], v[1], v[2]),
                               Vector3d(v[3], v[4], v[5]).asDiagonal()).nis;
    } else if (kind == "nhc") {
      last_nis = f->updateNhc(v[0], v.size() > 1 ? v[1] : 0.0).nis;
    } else if (kind == "zupt") {
      last_nis = f->updateZeroVelocity(v[0]).nis;
    } else if (kind == "zaru") {
      last_nis = f->updateZeroRate(Vector3d(v[0], v[1], v[2]), v[3]).nis;
    } else if (kind == "clone") {
      f->clonePose();
    } else if (kind == "inflate") {
      f->inflatePosition(Vector3d(v[0], v[1], v[2]));
    } else if (kind == "rel") {
      const Vector3d dp(v[0], v[1], v[2]);
      const Matrix3d dR = rowMajor<3, 3>(&v[3]);
      const Matrix6d Rm = rowMajor<6, 6>(&v[12]);
      const double nis = f->relativePoseNis(dp, dR, Rm);
      last_nis = f->updateRelativePose(dp, dR, Rm).nis;
      EXPECT_NEAR(nis, last_nis, 1e-9 * std::max(1.0, nis));
    } else if (kind == "ccheck") {
      const Matrix21d P = f->fullP();
      const auto Pxc = rowMajor<kN, 6>(&v[12]);
      const auto Pcc = rowMajor<6, 6>(&v[102]);
      ASSERT_LT((f->clonePosition() - Vector3d(v[0], v[1], v[2])).norm(), 1e-8);
      ASSERT_LT((f->cloneRotation() - rowMajor<3, 3>(&v[3])).norm(), 1e-8);
      const double scale = Pxc.cwiseAbs().maxCoeff();
      ASSERT_LT((P.topRightCorner<kN, 6>() - Pxc).cwiseAbs().maxCoeff() / scale, 1e-8);
      ASSERT_LT((P.bottomRightCorner<6, 6>() - Pcc).cwiseAbs().maxCoeff() / scale, 1e-8);
      ++clone_checks;
    } else if (kind == "check") {
      const NominalState xe = stateFrom(&v[0]);
      const Matrix15d Pe = matFrom(&v[16]);
      const double dxn = difference(xe, f->x()).norm();
      const double dP = (f->P() - Pe).cwiseAbs().maxCoeff() / Pe.cwiseAbs().maxCoeff();
      worst_x = std::max(worst_x, dxn);
      worst_P = std::max(worst_P, dP);
      if (v[241] != 0.0) {
        EXPECT_NEAR(last_nis, v[241], 1e-6 * std::max(1.0, v[241]));
      }
      ASSERT_LT(dxn, 1e-8) << "state diverged from Python at check " << checks;
      ASSERT_LT(dP, 1e-8) << "covariance diverged from Python at check " << checks;
      ++checks;
    }
  }
  EXPECT_GT(checks, min_checks);
  std::cout << "[" << name << "] " << checks << " checks, worst |dx| " << worst_x
            << ", worst rel dP " << worst_P << std::endl;
}

}  // namespace

TEST(Golden, MatchesPythonReference) { replayGolden("golden.csv", 100); }

// cloned pose, relative-pose updates, inflatePosition, NHC with a direction
TEST(Golden, CloneMatchesPythonReference) { replayGolden("golden_clone.csv", 30); }
