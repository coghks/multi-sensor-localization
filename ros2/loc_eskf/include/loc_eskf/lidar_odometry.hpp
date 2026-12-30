// Scan-to-local-map LiDAR odometry, a port of src/locpy/lidar/{cloud,timing,deskew,icp,odometry}.py.
// No ROS. Same algorithm, same defaults, same answers (test/test_lidar_odometry.cpp); reasons for
// the choices are in the Python files and docs/lidar.md.
//
// Per scan:  beam elevation correction, crop -> deskew to the last point's time with the gyro ->
//            voxel grid -> point-to-plane ICP against the last kf_max keyframes -> keyframe?
#pragma once

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Dense>

namespace loc_eskf::lidar {

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Points = std::vector<Vector3d>;

// ---- raw scan ---------------------------------------------------------------------------

// Adds `deg` to every point's elevation angle in the sensor frame (cloud.correct_elevation).
void correctElevation(double deg, Points* xyz);

// Range gate in the sensor frame and ego-vehicle box in base_link; the survivors are moved to
// base_link (cloud.crop). `t` holds one time per point and is filtered along.
void crop(const Matrix3d& R_bs, const Vector3d& t_bs, Points* xyz, std::vector<double>* t,
          double r_min = 2.0, double r_max = 80.0, double box_x = 2.5, double box_y = 1.2);

// Time since the first point for a cloud stored in firing order without a time field
// (timing.times_from_order). rate [rad/s], negative = clockwise.
std::vector<double> timesFromOrder(const Points& xyz, double rate);

// ---- deskew -----------------------------------------------------------------------------

struct Gyro {
  std::vector<double> t;
  Points w;   // base_link [rad/s]
};

// base_link motion relative to t_ref on a 2 ms grid (deskew.Motion): gyro + constant body velocity.
class Motion {
 public:
  Motion(double t_ref, double t0, double t1, const Gyro& gyro, const Vector3d& v_b, double dt = 0.002);
  void at(double t, Matrix3d* R, Vector3d* p) const;
  // Point measured at time t (base_link at t) -> base_link at t_ref.
  Vector3d apply(const Vector3d& x, double t) const;

 private:
  size_t node(double t, double* a) const;
  std::vector<double> grid_;
  std::vector<Matrix3d> R_;
  Points p_;
};

// ---- registration -----------------------------------------------------------------------

// One measured point per occupied voxel, the one closest to the voxel centroid.
Points voxelDownsample(const Points& xyz, double size);

class KdTree {
 public:
  explicit KdTree(const Points& xyz);
  // Nearest point closer than r_max: its index, or -1.
  int nearest(const Vector3d& q, double r_max) const;
  // The k nearest points closer than r_max; false if there are fewer.
  bool knn(const Vector3d& q, int k, double r_max, std::vector<int>* idx) const;

 private:
  struct Node {
    int begin, end;      // points [begin, end)
    int right = -1;      // left child = this + 1; -1: leaf
    int axis = 0;
    double split = 0;
  };
  int build(int begin, int end);
  template <class Visit>
  void search(int n, const Vector3d& q, Vector3d* off, double d2, double* r2, Visit&& v) const;
  std::vector<Node> nodes_;
  Points pts_;           // in tree order
  std::vector<int> id_;  // tree order -> input index
};

struct IcpOptions {   // the odometry's settings, not the stand-alone Python defaults
  int max_iter = 12;
  double gate_start = 1.0, gate_end = 0.5;       // correspondence distance [m]
  int k = 8;                                     // map neighbours per plane
  double nb_radius = 2.0;                        // all within this [m]
  double plane_tol = 0.1;                        // and within this of the plane [m]
  double min_spread = 0.05;                      // not on one line
  double kernel_c = 0.1, kernel_c_start = 0.5;   // Geman-McClure scale [m]
  double tol_dp = 1e-3, tol_dth = 1e-4;
};

struct IcpResult {
  Matrix3d R;
  Vector3d t;
  Matrix6d cov;            // s2 (J^T W J)^-1, order [dp (map), dtheta (body)]
  double sigma2 = 0;
  int n_inlier = 0;
  double inlier_ratio = 0;
  int iterations = 0;
  bool converged = false;
  Vector3d info_t_eig = Vector3d::Zero();   // translation information, rotation marginalised
  double ratio() const { return info_t_eig[2] > 0 ? info_t_eig[0] / info_t_eig[2] : 0.0; }
};

// Local map: points, tree, and one plane per point, fitted when first needed.
class Target {
 public:
  explicit Target(Points xyz) : xyz_(std::move(xyz)), tree_(xyz_), planes_(xyz_.size()) {}
  const Points& points() const { return xyz_; }
  struct Plane {
    Vector3d n, c;
    bool done = false, valid = false;
  };
  // Plane of the map point nearest to q (closer than gate), or nullptr.
  const Plane* plane(const Vector3d& q, double gate, const IcpOptions& o);

 private:
  Points xyz_;
  KdTree tree_;
  std::vector<Plane> planes_;
  std::vector<int> nb_;
};

IcpResult registerScan(Target* target, const Points& src, const Matrix3d& R0, const Vector3d& t0,
                       const IcpOptions& o);

// ---- odometry --------------------------------------------------------------------------

struct OdomOptions {
  double voxel = 0.5;
  double kf_dist = 1.0;                    // new keyframe after this translation [m] ...
  double kf_angle = 10.0 * M_PI / 180.0;   // ... or rotation
  int kf_max = 20;
  int min_inliers = 300;
  double max_corr_t = 1.0;                 // ICP further than this from the prior -> fallback
  double max_corr_r = 5.0 * M_PI / 180.0;
  IcpOptions icp;
};

struct OdomStep {
  double t = 0;
  Matrix3d R = Matrix3d::Identity();       // pose of base_link at t (last point of the scan)
  Vector3d p = Vector3d::Zero();
  bool fallback = false, keyframe = false;
  std::optional<IcpResult> icp;            // empty for the first scan
};

class LidarOdometry {
 public:
  explicit LidarOdometry(const OdomOptions& o = {}, const Matrix3d& R0 = Matrix3d::Identity(),
                         const Vector3d& p0 = Vector3d::Zero(), const Vector3d& v_b = Vector3d::Zero());
  // Cropped scan in base_link, each point at its own time; gyro must cover the previous scan's
  // last point to this one's (samples outside are ignored).
  OdomStep step(const Points& pts, const std::vector<double>& t, const Gyro& gyro);
  double time() const { return t_; }       // of the last scan
  bool started() const { return map_.has_value(); }

 private:
  void addKeyframe(const Points& src);
  OdomOptions o_;
  Matrix3d R_;
  Vector3d p_, v_b_;
  double t_ = -std::numeric_limits<double>::infinity();
  std::deque<Points> kfs_;
  Matrix3d kf_R_;
  Vector3d kf_p_;
  std::optional<Target> map_;
};

}  // namespace loc_eskf::lidar
