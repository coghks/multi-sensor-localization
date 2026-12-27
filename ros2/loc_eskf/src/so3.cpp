#include "loc_eskf/so3.hpp"

#include <algorithm>
#include <cmath>

namespace loc_eskf {
namespace so3 {

namespace {
constexpr double kEps = 1e-8;
}

Matrix3d skew(const Vector3d& v) {
  Matrix3d S;
  S << 0.0, -v.z(), v.y(),
       v.z(), 0.0, -v.x(),
       -v.y(), v.x(), 0.0;
  return S;
}

Vector3d vee(const Matrix3d& S) { return Vector3d(S(2, 1), S(0, 2), S(1, 0)); }

Matrix3d exp(const Vector3d& phi) {
  const double th = phi.norm();
  const Matrix3d K = skew(phi);
  if (th < kEps) return Matrix3d::Identity() + K + 0.5 * K * K;
  return Matrix3d::Identity() + std::sin(th) / th * K + (1.0 - std::cos(th)) / (th * th) * K * K;
}

Vector3d log(const Matrix3d& R) {
  const double c = std::clamp((R.trace() - 1.0) / 2.0, -1.0, 1.0);
  const double th = std::acos(c);
  if (th < 1e-6) return vee(R - R.transpose()) / 2.0;
  if (M_PI - th < 1e-4) {
    const Matrix3d B = (R + Matrix3d::Identity()) / 2.0;
    int i;
    B.diagonal().maxCoeff(&i);
    Vector3d a = B.col(i) / std::sqrt(B(i, i));
    a.normalize();
    if (vee(R - R.transpose()).dot(a) < 0) a = -a;
    return th * a;
  }
  return th / (2.0 * std::sin(th)) * vee(R - R.transpose());
}

Matrix3d rightJacobian(const Vector3d& phi) {
  const double th = phi.norm();
  const Matrix3d K = skew(phi);
  if (th < 1e-5) return Matrix3d::Identity() - 0.5 * K + K * K / 6.0;
  return Matrix3d::Identity() - (1.0 - std::cos(th)) / (th * th) * K +
         (th - std::sin(th)) / (th * th * th) * K * K;
}

Matrix3d rightJacobianInv(const Vector3d& phi) {
  const double th = phi.norm();
  const Matrix3d K = skew(phi);
  if (th < 1e-5) return Matrix3d::Identity() + 0.5 * K + K * K / 12.0;
  return Matrix3d::Identity() + 0.5 * K +
         (1.0 / (th * th) - (1.0 + std::cos(th)) / (2.0 * th * std::sin(th))) * K * K;
}

Vector4d quatMul(const Vector4d& a, const Vector4d& b) {
  const double ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const double bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return Vector4d(aw * bx + ax * bw + ay * bz - az * by,
                  aw * by - ax * bz + ay * bw + az * bx,
                  aw * bz + ax * by - ay * bx + az * bw,
                  aw * bw - ax * bx - ay * by - az * bz);
}

Vector4d quatExp(const Vector3d& phi) {
  const double th = phi.norm();
  if (th < kEps) {
    Vector4d q(0.5 * phi.x(), 0.5 * phi.y(), 0.5 * phi.z(), 1.0);
    return q / q.norm();
  }
  const double s = std::sin(th / 2.0) / th;
  return Vector4d(s * phi.x(), s * phi.y(), s * phi.z(), std::cos(th / 2.0));
}

Matrix3d quatToR(const Vector4d& qin) {
  const Vector4d q = qin / qin.norm();
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  Matrix3d R;
  R << 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
       2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
       2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y);
  return R;
}

Vector4d quatCanon(const Vector4d& qin) {
  const Vector4d q = qin / qin.norm();
  return q[3] < 0 ? Vector4d(-q) : q;
}

Vector4d RToQuat(const Matrix3d& R) { return quatCanon(quatExp(log(R))); }

}  // namespace so3
}  // namespace loc_eskf
