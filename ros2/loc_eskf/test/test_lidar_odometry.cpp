// LiDAR odometry against locpy.lidar.odometry on the same scans (make_golden.py), and its parts
// against brute force.
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "loc_eskf/lidar_odometry.hpp"
#include "loc_eskf/so3.hpp"

using namespace loc_eskf::lidar;
namespace so3 = loc_eskf::so3;

namespace {

Matrix3d mat3(const double* s) {
  Matrix3d M;
  for (int i = 0; i < 9; ++i) M(i / 3, i % 3) = s[i];
  return M;
}
Vector3d vec3(const double* s) { return Vector3d(s[0], s[1], s[2]); }

Points randomPoints(int n, unsigned seed) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> d(-20, 20);
  Points p(n);
  for (Vector3d& x : p) x = Vector3d(d(g), d(g), 0.1 * d(g));
  return p;
}

}  // namespace

TEST(KdTree, MatchesBruteForce) {
  const Points map = randomPoints(3000, 1), queries = randomPoints(500, 2);
  const KdTree tree(map);
  for (const Vector3d& q : queries) {
    std::vector<std::pair<double, int>> d;
    for (size_t i = 0; i < map.size(); ++i) d.push_back({(map[i] - q).norm(), static_cast<int>(i)});
    std::sort(d.begin(), d.end());
    for (double r : {0.3, 1.0, 5.0}) {
      EXPECT_EQ(tree.nearest(q, r), d[0].first < r ? d[0].second : -1);
      std::vector<int> nb;
      const bool ok = tree.knn(q, 8, r, &nb);
      ASSERT_EQ(ok, d[7].first < r);
      if (ok) {
        for (int i = 0; i < 8; ++i) EXPECT_EQ(nb[i], d[i].second);
      }
    }
  }
  EXPECT_EQ(KdTree(Points{}).nearest(Vector3d::Zero(), 1.0), -1);
}

TEST(Lidar, VoxelKeepsAMeasuredPointPerVoxel) {
  const Points in = randomPoints(5000, 3), out = voxelDownsample(in, 2.0);
  EXPECT_LT(out.size(), 1300u);   // 20 x 20 x 2..3 voxels
  EXPECT_GT(out.size(), 700u);
  for (size_t i = 0; i < out.size(); i += 50)
    EXPECT_NE(std::find(in.begin(), in.end(), out[i]), in.end());
}

TEST(Lidar, MatchesPythonOdometry) {
  const std::string dir = LOC_ESKF_TEST_DATA;
  std::ifstream in(dir + "/lidar_odom.csv"), bin(dir + "/lidar_scans.f32", std::ios::binary);
  ASSERT_TRUE(in.good() && bin.good()) << "run scripts/tools/make_golden.py";
  double rate = 0, elev = 0, worst = 0, worst_cov = 0;
  Matrix3d R_bs;
  Vector3d t_bs;
  Gyro gyro;
  std::optional<LidarOdometry> lo;
  int scans = 0, fallbacks = 0;
  std::string line, kind, tok;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::getline(ss, kind, ',');
    std::vector<double> v;
    while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
    if (kind == "cfg") {
      rate = v[0];
      elev = v[1];
      R_bs = mat3(&v[2]);
      t_bs = vec3(&v[11]);
    } else if (kind == "init") {
      lo.emplace(OdomOptions{}, mat3(&v[0]), vec3(&v[9]), vec3(&v[12]));
    } else if (kind == "gyro") {
      gyro.t.push_back(v[0]);
      gyro.w.push_back(vec3(&v[1]));
    } else if (kind == "scan") {
      std::vector<float> raw(3 * static_cast<size_t>(v[1]));
      bin.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float));
      ASSERT_TRUE(bin.good());
      Points xyz(raw.size() / 3);
      for (size_t i = 0; i < xyz.size(); ++i) xyz[i] = Vector3d(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]);
      std::vector<double> t = timesFromOrder(xyz, rate);
      const double last = t.back();
      for (double& x : t) x = v[0] + x - last;
      correctElevation(elev, &xyz);
      crop(R_bs, t_bs, &xyz, &t);
      const OdomStep s = lo->step(xyz, t, gyro);
      EXPECT_NEAR(s.t, v[2], 1e-12);
      const double d = std::max((s.p - vec3(&v[12])).norm(), so3::log(mat3(&v[3]).transpose() * s.R).norm());
      worst = std::max(worst, d);
      EXPECT_LT(d, 1e-8) << "scan " << scans;
      EXPECT_EQ(s.fallback, v[15] != 0);
      EXPECT_EQ(s.keyframe, v[16] != 0);
      if (s.icp && !s.fallback) {
        EXPECT_NEAR(s.icp->ratio(), v[17] / v[19], 1e-7);
        EXPECT_EQ(s.icp->n_inlier, static_cast<int>(v[20]));
        EXPECT_EQ(s.icp->iterations, static_cast<int>(v[21]));
        EXPECT_NEAR(s.icp->sigma2, v[22], 1e-9);
        double scale = 0, e = 0;
        for (int i = 0; i < 36; ++i) {
          scale = std::max(scale, std::abs(v[23 + i]));
          e = std::max(e, std::abs(s.icp->cov(i / 6, i % 6) - v[23 + i]));
        }
        worst_cov = std::max(worst_cov, e / scale);
        EXPECT_LT(e / scale, 1e-6);
      }
      fallbacks += s.fallback;
      ++scans;
    }
  }
  EXPECT_GT(scans, 10);
  EXPECT_EQ(fallbacks, 1);
  std::cout << "[lidar] " << scans << " scans, worst pose diff " << worst << ", rel cov diff " << worst_cov
            << std::endl;
}
