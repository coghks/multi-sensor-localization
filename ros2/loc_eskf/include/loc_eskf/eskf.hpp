// 15-state GNSS-IMU(-LiDAR) error-state Kalman filter, a port of src/locpy/eskf.py.
//
// Frames: world = local ENU (z up, gravity (0, 0, -g)), body = base_link (FLU at the IMU
// origin; IMU samples already rotated into base_link).
//
// Nominal state (16 numbers)          Error state (15, order fixed by the offsets below)
//   p   world position   (3)            dp      p = p_hat + dp
//   v   world velocity   (3)            dv      v = v_hat + dv
//   q   body->world (x,y,z,w)           dtheta  R = R_hat Exp(dtheta)  (local)
//   ba  accel bias, body (3)            dba
//   bg  gyro bias, body  (3)            dbg
//
// IMU model: f_m = R^T (a - g_w) + ba + n_a,  w_m = w + bg + n_g.
//
// Stochastic cloning: clonePose() keeps a copy of (p, R) at one instant together with its
// error (6 more error states: d_pc, d_thc), so that the motion since then, measured by LiDAR
// odometry, can be used as a measurement of both ends.
#pragma once

#include <Eigen/Dense>

namespace loc_eskf {

constexpr int kP = 0, kV = 3, kTh = 6, kBa = 9, kBg = 12, kN = 15;
constexpr int kPc = 15, kThc = 18, kNc = 21;   // with the cloned pose

using Vector15d = Eigen::Matrix<double, kN, 1>;
using Matrix15d = Eigen::Matrix<double, kN, kN>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix21d = Eigen::Matrix<double, kNc, kNc>;
using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::Vector4d;
using Eigen::VectorXd;

struct NominalState {
  Vector3d p = Vector3d::Zero();
  Vector3d v = Vector3d::Zero();
  Vector4d q = Vector4d(0, 0, 0, 1);   // (x, y, z, w)
  Vector3d ba = Vector3d::Zero();
  Vector3d bg = Vector3d::Zero();
  Matrix3d R() const;
};

// Continuous-time densities (datasheet units).
struct NoiseParams {
  double acc_n = 0.02;    // m/s^2/sqrt(Hz)
  double gyr_n = 1e-3;    // rad/s/sqrt(Hz)
  double acc_w = 1e-3;    // m/s^3/sqrt(Hz)  accel bias random walk
  double gyr_w = 1e-5;    // rad/s^2/sqrt(Hz) gyro bias random walk
};

enum class Scheme { Midpoint, Euler };

Vector3d gravity(double g);

// One IMU interval [t0, t1] with samples at both ends -> state at t1.
NominalState propagateNominal(const NominalState& x, const Vector3d& w0, const Vector3d& f0,
                              const Vector3d& w1, const Vector3d& f1, double dt, double g,
                              Scheme scheme = Scheme::Midpoint);

// Discrete F with dx1 = F dx0 for one propagateNominal() step (exact linearisation).
Matrix15d errorJacobian(const NominalState& x, const Vector3d& w0, const Vector3d& f0,
                        const Vector3d& w1, const Vector3d& f1, double dt,
                        Scheme scheme = Scheme::Midpoint);

Matrix15d processNoise(double dt, const NoiseParams& n);

NominalState inject(const NominalState& x, const Vector15d& dx);          // x (+) dx
Vector15d difference(const NominalState& x_true, const NominalState& x);  // x_true (-) x
Matrix15d resetJacobian(const Vector3d& dtheta);

struct UpdateInfo {
  VectorXd y;      // innovation
  MatrixXd S;      // innovation covariance
  Vector15d dx;    // injected correction
  double nis = 0;  // y^T S^-1 y
};

class Eskf {
 public:
  Eskf(const NominalState& x0, const Matrix15d& P0, const NoiseParams& noise = {},
       double g = 9.79, const Vector3d& lever_arm = Vector3d::Zero(),
       Scheme scheme = Scheme::Midpoint);

  void predict(const Vector3d& w0, const Vector3d& f0, const Vector3d& w1,
               const Vector3d& f1, double dt);

  // Generic update with innovation y = z - h(x_hat) and H = dh/d(dx); Joseph form,
  // then inject and reset. H has 15 columns, or 21 while a clone exists.
  UpdateInfo update(const MatrixXd& H, const VectorXd& y, const MatrixXd& R);

  // GNSS antenna position: h = p + R lever.
  void gnssModel(Vector3d* h, Eigen::Matrix<double, 3, kN>* H) const;
  UpdateInfo updateGnss(const Vector3d& z, const Matrix3d& R);
  // Non-holonomic constraint: lateral and vertical velocity of the car = 0. yaw [rad]: direction
  // of straight driving in base_link (the IMU is not mounted exactly along the car).
  void nhcModel(Eigen::Vector2d* h, Eigen::Matrix<double, 2, kN>* H, double yaw = 0.0) const;
  UpdateInfo updateNhc(double sigma, double yaw = 0.0);
  UpdateInfo updateZeroVelocity(double sigma);                         // ZUPT
  UpdateInfo updateZeroRate(const Vector3d& w_mean, double sigma);     // ZARU

  // Copy the current pose and its error; replaces an older clone.
  void clonePose();
  bool hasClone() const { return has_clone_; }
  // Position unknown by an extra variance per axis, shared by the clone: the motion since
  // clonePose() stays as well known as before.
  void inflatePosition(const Vector3d& var);
  // Motion since the clone, in clone axes: dp = Rc^T (p - pc), dR = Rc^T R. H (6 x 21) is for the
  // residual [dp_meas - dp, Log(dR^T dR_meas)].
  void relativePoseModel(Vector3d* dp, Matrix3d* dR, Eigen::Matrix<double, 6, kNc>* H) const;
  double relativePoseNis(const Vector3d& dp, const Matrix3d& dR, const Matrix6d& R) const;
  // R: translation in clone axes, rotation in current body axes.
  UpdateInfo updateRelativePose(const Vector3d& dp, const Matrix3d& dR, const Matrix6d& R);

  const NominalState& x() const { return x_; }
  const Matrix15d& P() const { return P_; }
  Matrix15d& P() { return P_; }
  const Vector3d& lever() const { return lever_; }
  const Vector3d& clonePosition() const { return pc_; }
  const Matrix3d& cloneRotation() const { return Rc_; }
  Matrix21d fullP() const;   // covariance of (dx, d_pc, d_thc)

 private:
  UpdateInfo updateWithClone(const MatrixXd& H, const VectorXd& y, const MatrixXd& R);

  NominalState x_;
  Matrix15d P_;
  NoiseParams noise_;
  double g_;
  Vector3d lever_;
  Scheme scheme_;
  bool has_clone_ = false;
  Vector3d pc_ = Vector3d::Zero();
  Matrix3d Rc_ = Matrix3d::Identity();
  Eigen::Matrix<double, kN, 6> Pxc_ = Eigen::Matrix<double, kN, 6>::Zero();
  Matrix6d Pcc_ = Matrix6d::Zero();
};

}  // namespace loc_eskf
