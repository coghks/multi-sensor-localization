// Message <-> Eigen helpers shared by the nodes.
#pragma once

#include <cmath>

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <geometry_msgs/msg/transform.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include "loc_eskf/eskf.hpp"
#include "loc_eskf/so3.hpp"

namespace loc_eskf {

inline double sec(const builtin_interfaces::msg::Time& t) { return t.sec + t.nanosec * 1e-9; }

inline builtin_interfaces::msg::Time stamp(double t) {
  builtin_interfaces::msg::Time m;
  m.sec = static_cast<int32_t>(std::floor(t));
  m.nanosec = static_cast<uint32_t>(std::llround((t - std::floor(t)) * 1e9));
  if (m.nanosec >= 1000000000u) {
    ++m.sec;
    m.nanosec -= 1000000000u;
  }
  return m;
}

inline Vector4d quat(const geometry_msgs::msg::Quaternion& q) { return Vector4d(q.x, q.y, q.z, q.w); }

inline geometry_msgs::msg::Quaternion quat(const Vector4d& q) {
  geometry_msgs::msg::Quaternion m;
  m.x = q[0];
  m.y = q[1];
  m.z = q[2];
  m.w = q[3];
  return m;
}

inline Matrix3d rotation(const geometry_msgs::msg::Transform& T) { return so3::quatToR(quat(T.rotation)); }

struct GtSample {
  double t;
  Vector3d p, v;
  Matrix3d R;   // R_enu_base
};

// /ground_truth/odom: map -> span_link, twist in span_link axes. R_sb = span_link <- base_link.
inline GtSample gtSample(const nav_msgs::msg::Odometry& m, const Matrix3d& R_sb) {
  const Matrix3d R_es = so3::quatToR(quat(m.pose.pose.orientation));
  const auto& pp = m.pose.pose.position;
  const auto& tv = m.twist.twist.linear;
  return {sec(m.header.stamp), Vector3d(pp.x, pp.y, pp.z), R_es * Vector3d(tv.x, tv.y, tv.z), R_es * R_sb};
}

// offline.gt_state_at: state between two epochs, lerp p and v, slerp R.
inline NominalState gtState(const GtSample& a, const GtSample& b, double t) {
  const double u = (t - a.t) / (b.t - a.t);
  NominalState x;
  x.p = a.p + u * (b.p - a.p);
  x.v = a.v + u * (b.v - a.v);
  x.q = so3::RToQuat(a.R * so3::exp(u * so3::log(a.R.transpose() * b.R)));
  return x;
}

}  // namespace loc_eskf
