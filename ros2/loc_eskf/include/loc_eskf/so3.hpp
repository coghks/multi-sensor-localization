// SO(3) helpers, a line-by-line port of src/locpy/so3.py.
//
// Conventions (same as the Python reference):
//   * Quaternion stored as Eigen::Vector4d in (x, y, z, w) order, Hamilton product, as in
//     ROS messages. Eigen::Quaterniond is NOT used, to avoid its (w, x, y, z) constructor.
//   * q / R map body -> world: x_w = R x_b.
//   * Attitude error is local: R = R_hat Exp(dtheta).
#pragma once

#include <Eigen/Dense>

namespace loc_eskf {
namespace so3 {

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector4d;

Matrix3d skew(const Vector3d& v);
Vector3d vee(const Matrix3d& S);
Matrix3d exp(const Vector3d& phi);      // Rodrigues
Vector3d log(const Matrix3d& R);        // angle in [0, pi], stable near 0 and pi
Matrix3d rightJacobian(const Vector3d& phi);
Matrix3d rightJacobianInv(const Vector3d& phi);

Vector4d quatMul(const Vector4d& a, const Vector4d& b);
Vector4d quatExp(const Vector3d& phi);
Matrix3d quatToR(const Vector4d& q);
Vector4d RToQuat(const Matrix3d& R);    // positive-w representative
Vector4d quatCanon(const Vector4d& q);

}  // namespace so3
}  // namespace loc_eskf
