#include "loc_eskf/eskf.hpp"

#include <cmath>

#include "loc_eskf/so3.hpp"

namespace loc_eskf {

Matrix3d NominalState::R() const { return so3::quatToR(q); }

Vector3d gravity(double g) { return Vector3d(0.0, 0.0, -g); }

NominalState propagateNominal(const NominalState& x, const Vector3d& w0, const Vector3d& f0,
                              const Vector3d& w1_in, const Vector3d& f1_in, double dt,
                              double g, Scheme scheme) {
  const Vector3d gw = gravity(g);
  const Matrix3d R0 = x.R();
  const Vector3d w1 = scheme == Scheme::Euler ? w0 : w1_in;
  const Vector3d f1 = scheme == Scheme::Euler ? f0 : f1_in;
  const Vector3d w = 0.5 * (w0 + w1) - x.bg;
  Vector4d q1 = so3::quatMul(x.q, so3::quatExp(w * dt));
  q1 /= q1.norm();
  const Matrix3d R1 = so3::quatToR(q1);
  const Vector3d a0 = R0 * (f0 - x.ba) + gw;
  const Vector3d a1 = R1 * (f1 - x.ba) + gw;
  const Vector3d a = scheme == Scheme::Euler ? a0 : Vector3d(0.5 * (a0 + a1));
  NominalState out = x;
  out.p = x.p + x.v * dt + 0.5 * a * dt * dt;
  out.v = x.v + a * dt;
  out.q = q1;
  return out;
}

Matrix15d errorJacobian(const NominalState& x, const Vector3d& w0, const Vector3d& f0,
                        const Vector3d& w1_in, const Vector3d& f1_in, double dt,
                        Scheme scheme) {
  // dth1 = Exp(-w dt) dth0 - Jr(w dt) dt dbg ;  da_k = -R_k [f_k - ba]x dth_k - R_k dba
  const bool euler = scheme == Scheme::Euler;
  const Vector3d w1 = euler ? w0 : w1_in;
  const Vector3d f1 = euler ? f0 : f1_in;
  const Vector3d w = 0.5 * (w0 + w1) - x.bg;
  const Matrix3d R0 = x.R();
  const Matrix3d R1 = R0 * so3::exp(w * dt);
  const Matrix3d Th = so3::exp(-w * dt);
  const Matrix3d Bg = -so3::rightJacobian(w * dt) * dt;
  const Matrix3d A0 = -R0 * so3::skew(f0 - x.ba);
  const Matrix3d A1 = -R1 * so3::skew(f1 - x.ba);
  Matrix3d da_th, da_ba, da_bg;
  if (euler) {
    da_th = A0;
    da_ba = -R0;
    da_bg.setZero();
  } else {
    da_th = 0.5 * (A0 + A1 * Th);
    da_ba = -0.5 * (R0 + R1);
    da_bg = 0.5 * A1 * Bg;
  }
  Matrix15d F = Matrix15d::Identity();
  F.block<3, 3>(kP, kV) = Matrix3d::Identity() * dt;
  F.block<3, 3>(kP, kTh) = 0.5 * da_th * dt * dt;
  F.block<3, 3>(kP, kBa) = 0.5 * da_ba * dt * dt;
  F.block<3, 3>(kP, kBg) = 0.5 * da_bg * dt * dt;
  F.block<3, 3>(kV, kTh) = da_th * dt;
  F.block<3, 3>(kV, kBa) = da_ba * dt;
  F.block<3, 3>(kV, kBg) = da_bg * dt;
  F.block<3, 3>(kTh, kTh) = Th;
  F.block<3, 3>(kTh, kBg) = Bg;
  return F;
}

Matrix15d processNoise(double dt, const NoiseParams& n) {
  Matrix15d Q = Matrix15d::Zero();
  Q.block<3, 3>(kV, kV) = Matrix3d::Identity() * n.acc_n * n.acc_n * dt;
  Q.block<3, 3>(kTh, kTh) = Matrix3d::Identity() * n.gyr_n * n.gyr_n * dt;
  Q.block<3, 3>(kBa, kBa) = Matrix3d::Identity() * n.acc_w * n.acc_w * dt;
  Q.block<3, 3>(kBg, kBg) = Matrix3d::Identity() * n.gyr_w * n.gyr_w * dt;
  return Q;
}

NominalState inject(const NominalState& x, const Vector15d& dx) {
  NominalState out = x;
  out.p += dx.segment<3>(kP);
  out.v += dx.segment<3>(kV);
  Vector4d q = so3::quatMul(x.q, so3::quatExp(dx.segment<3>(kTh)));
  out.q = q / q.norm();
  out.ba += dx.segment<3>(kBa);
  out.bg += dx.segment<3>(kBg);
  return out;
}

Vector15d difference(const NominalState& xt, const NominalState& x) {
  Vector15d dx;
  dx.segment<3>(kP) = xt.p - x.p;
  dx.segment<3>(kV) = xt.v - x.v;
  dx.segment<3>(kTh) = so3::log(x.R().transpose() * xt.R());
  dx.segment<3>(kBa) = xt.ba - x.ba;
  dx.segment<3>(kBg) = xt.bg - x.bg;
  return dx;
}

Matrix15d resetJacobian(const Vector3d& dtheta) {
  Matrix15d G = Matrix15d::Identity();
  G.block<3, 3>(kTh, kTh) -= so3::skew(0.5 * dtheta);
  return G;
}

Eskf::Eskf(const NominalState& x0, const Matrix15d& P0, const NoiseParams& noise, double g,
           const Vector3d& lever_arm, Scheme scheme)
    : x_(x0), P_(P0), noise_(noise), g_(g), lever_(lever_arm), scheme_(scheme) {}

void Eskf::predict(const Vector3d& w0, const Vector3d& f0, const Vector3d& w1,
                   const Vector3d& f1, double dt) {
  const Matrix15d F = errorJacobian(x_, w0, f0, w1, f1, dt, scheme_);
  x_ = propagateNominal(x_, w0, f0, w1, f1, dt, g_, scheme_);
  P_ = F * P_ * F.transpose() + processNoise(dt, noise_);
  P_ = 0.5 * (P_ + P_.transpose()).eval();
  if (has_clone_) Pxc_ = (F * Pxc_).eval();   // the clone does not move: only the correlation
}

UpdateInfo Eskf::update(const MatrixXd& H, const VectorXd& y, const MatrixXd& R) {
  if (has_clone_) return updateWithClone(H, y, R);
  const MatrixXd S = H * P_ * H.transpose() + R;
  const auto ldlt = S.ldlt();
  const MatrixXd K = ldlt.solve(H * P_).transpose();     // P H^T S^-1
  const Vector15d dx = K * y;
  const Matrix15d IKH = Matrix15d::Identity() - K * H;
  const Matrix15d P = IKH * P_ * IKH.transpose() + K * R * K.transpose();   // Joseph
  x_ = inject(x_, dx);
  const Matrix15d G = resetJacobian(dx.segment<3>(kTh));
  P_ = G * P * G.transpose();
  P_ = 0.5 * (P_ + P_.transpose()).eval();
  UpdateInfo info;
  info.y = y;
  info.S = S;
  info.dx = dx;
  info.nis = y.dot(ldlt.solve(y));
  return info;
}

UpdateInfo Eskf::updateWithClone(const MatrixXd& H_in, const VectorXd& y, const MatrixXd& R) {
  // GNSS, NHC, ... see the current state only (15 columns); the clone is corrected through Pxc.
  MatrixXd H = MatrixXd::Zero(H_in.rows(), kNc);
  H.leftCols(H_in.cols()) = H_in;
  const Matrix21d P0 = fullP();
  const MatrixXd S = H * P0 * H.transpose() + R;
  const auto ldlt = S.ldlt();
  const MatrixXd K = ldlt.solve(H * P0).transpose();
  const Eigen::Matrix<double, kNc, 1> dx = K * y;
  const Matrix21d IKH = Matrix21d::Identity() - K * H;
  Matrix21d P = IKH * P0 * IKH.transpose() + K * R * K.transpose();
  x_ = inject(x_, dx.head<kN>());
  const Vector3d dthc = dx.segment<3>(kThc);
  pc_ += dx.segment<3>(kPc);
  Rc_ = (Rc_ * so3::exp(dthc)).eval();
  Matrix21d G = Matrix21d::Identity();
  G.topLeftCorner<kN, kN>() = resetJacobian(dx.segment<3>(kTh));
  G.block<3, 3>(kThc, kThc) -= so3::skew(0.5 * dthc);
  P = (G * P * G.transpose()).eval();
  P = 0.5 * (P + P.transpose()).eval();
  P_ = P.topLeftCorner<kN, kN>();
  Pxc_ = P.topRightCorner<kN, 6>();
  Pcc_ = P.bottomRightCorner<6, 6>();
  UpdateInfo info;
  info.y = y;
  info.S = S;
  info.dx = dx.head<kN>();
  info.nis = y.dot(ldlt.solve(y));
  return info;
}

Matrix21d Eskf::fullP() const {
  Matrix21d P;
  P << P_, Pxc_, Pxc_.transpose(), Pcc_;
  return P;
}

void Eskf::clonePose() {
  // d_c = J dx with J picking dp and dtheta: Pxc = P J^T, Pcc = J P J^T
  pc_ = x_.p;
  Rc_ = x_.R();
  Pxc_.leftCols<3>() = P_.middleCols<3>(kP);
  Pxc_.rightCols<3>() = P_.middleCols<3>(kTh);
  Pcc_.topRows<3>() = Pxc_.middleRows<3>(kP);
  Pcc_.bottomRows<3>() = Pxc_.middleRows<3>(kTh);
  has_clone_ = true;
}

void Eskf::inflatePosition(const Vector3d& var) {
  P_.block<3, 3>(kP, kP) += var.asDiagonal();
  if (has_clone_) {
    Pxc_.block<3, 3>(kP, 0) += var.asDiagonal();
    Pcc_.topLeftCorner<3, 3>() += var.asDiagonal();
  }
}

void Eskf::relativePoseModel(Vector3d* dp, Matrix3d* dR, Eigen::Matrix<double, 6, kNc>* H) const {
  //   dp  ~ dp + Rc^T (d_p - d_pc) + [dp]x d_thc
  //   Log ~ d_th - dR^T d_thc                       (first order in the residual)
  *dp = Rc_.transpose() * (x_.p - pc_);
  *dR = Rc_.transpose() * x_.R();
  H->setZero();
  H->block<3, 3>(0, kP) = Rc_.transpose();
  H->block<3, 3>(0, kPc) = -Rc_.transpose();
  H->block<3, 3>(0, kThc) = so3::skew(*dp);
  H->block<3, 3>(3, kTh) = Matrix3d::Identity();
  H->block<3, 3>(3, kThc) = -dR->transpose();
}

namespace {
Vector6d relativeResidual(const Vector3d& dp, const Matrix3d& dR, const Vector3d& dp_meas,
                          const Matrix3d& dR_meas) {
  Vector6d y;
  y << dp_meas - dp, so3::log(dR.transpose() * dR_meas);
  return y;
}
}  // namespace

double Eskf::relativePoseNis(const Vector3d& dp_meas, const Matrix3d& dR_meas,
                             const Matrix6d& R) const {
  Vector3d dp;
  Matrix3d dR;
  Eigen::Matrix<double, 6, kNc> H;
  relativePoseModel(&dp, &dR, &H);
  const Vector6d y = relativeResidual(dp, dR, dp_meas, dR_meas);
  const Matrix6d S = H * fullP() * H.transpose() + R;
  return y.dot(S.ldlt().solve(y));
}

UpdateInfo Eskf::updateRelativePose(const Vector3d& dp_meas, const Matrix3d& dR_meas,
                                    const Matrix6d& R) {
  Vector3d dp;
  Matrix3d dR;
  Eigen::Matrix<double, 6, kNc> H;
  relativePoseModel(&dp, &dR, &H);
  return update(H, relativeResidual(dp, dR, dp_meas, dR_meas), R);
}

void Eskf::gnssModel(Vector3d* h, Eigen::Matrix<double, 3, kN>* H) const {
  const Matrix3d R = x_.R();
  *h = x_.p + R * lever_;
  H->setZero();
  H->block<3, 3>(0, kP) = Matrix3d::Identity();
  H->block<3, 3>(0, kTh) = -R * so3::skew(lever_);
}

UpdateInfo Eskf::updateGnss(const Vector3d& z, const Matrix3d& R) {
  Vector3d h;
  Eigen::Matrix<double, 3, kN> H;
  gnssModel(&h, &H);
  return update(H, z - h, R);
}

void Eskf::nhcModel(Eigen::Vector2d* h, Eigen::Matrix<double, 2, kN>* H, double yaw) const {
  // v_b = R^T v ~ v_b_hat + R^T dv + [v_b_hat]x dth
  // rows: lateral = -sin(yaw) v_b,x + cos(yaw) v_b,y ; vertical = v_b,z
  const Matrix3d R = x_.R();
  const Vector3d vb = R.transpose() * x_.v;
  Eigen::Matrix<double, 2, 3> C;
  C << -std::sin(yaw), std::cos(yaw), 0, 0, 0, 1;
  *h = C * vb;
  H->setZero();
  H->block<2, 3>(0, kV) = C * R.transpose();
  H->block<2, 3>(0, kTh) = C * so3::skew(vb);
}

UpdateInfo Eskf::updateNhc(double sigma, double yaw) {
  Eigen::Vector2d h;
  Eigen::Matrix<double, 2, kN> H;
  nhcModel(&h, &H, yaw);
  return update(H, -h, Eigen::Matrix2d::Identity() * sigma * sigma);
}

UpdateInfo Eskf::updateZeroVelocity(double sigma) {
  Eigen::Matrix<double, 3, kN> H = Eigen::Matrix<double, 3, kN>::Zero();
  H.block<3, 3>(0, kV) = Matrix3d::Identity();
  return update(H, -x_.v, Matrix3d::Identity() * sigma * sigma);
}

UpdateInfo Eskf::updateZeroRate(const Vector3d& w_mean, double sigma) {
  Eigen::Matrix<double, 3, kN> H = Eigen::Matrix<double, 3, kN>::Zero();
  H.block<3, 3>(0, kBg) = Matrix3d::Identity();
  return update(H, w_mean - x_.bg, Matrix3d::Identity() * sigma * sigma);
}

}  // namespace loc_eskf
