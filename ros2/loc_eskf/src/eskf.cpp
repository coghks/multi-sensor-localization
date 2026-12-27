#include "loc_eskf/eskf.hpp"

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
}

UpdateInfo Eskf::update(const MatrixXd& H, const VectorXd& y, const MatrixXd& R) {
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

void Eskf::nhcModel(Eigen::Vector2d* h, Eigen::Matrix<double, 2, kN>* H) const {
  // v_b = R^T v ~ v_b_hat + R^T dv + [v_b_hat]x dth  -> rows y, z
  const Matrix3d R = x_.R();
  const Vector3d vb = R.transpose() * x_.v;
  *h = vb.tail<2>();
  H->setZero();
  H->block<2, 3>(0, kV) = R.transpose().bottomRows<2>();
  H->block<2, 3>(0, kTh) = so3::skew(vb).bottomRows<2>();
}

UpdateInfo Eskf::updateNhc(double sigma) {
  Eigen::Vector2d h;
  Eigen::Matrix<double, 2, kN> H;
  nhcModel(&h, &H);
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
