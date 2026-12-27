// B0 input adapter for robot_localization (ekf_node), so that the baseline gets the
// same information as B1:
//   /gnss/fix  -> b0/gnss_pose  PoseWithCovarianceStamped in map = LocalENU at origin_*
//                 (same origin as B1), covariance = NavSatFix diagonal with the same
//                 floors (sigma_h_min / sigma_v_min). Orientation covariance huge (unused).
//   b0/nhc      TwistWithCovarianceStamped base_link, vy = vz = 0 (sigma nhc_sigma) at
//               nhc_hz on IMU stamps: B1's non-holonomic constraint for the "nhc" variant
//   b0/odom, b0/odom_plain (ekf_node outputs) -> csv_path, csv_path_plain (10 Hz,
//               eskf_offline.py --csv columns)
//   /imu/data  -> b0/imu        same message, covariances filled from the B1 noise
//                 densities (per-sample variance = density^2 * rate); orientation
//                 covariance stays -1, so ekf_node removes gravity with its own attitude.
// robot_localization cannot model the GNSS lever arm, gyro/accel biases, NHC or ZUPT;
// that is the point of the comparison.
#include <cmath>
#include <cstdio>
#include <deque>
#include <utility>
#include <memory>
#include <string>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>

#include "loc_eskf/geo.hpp"
#include "loc_eskf/so3.hpp"

class B0Adapter : public rclcpp::Node {
  struct Rec {
    std::FILE* f = nullptr;
    double next_log = 0;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub;
  };

 public:
  B0Adapter() : Node("b0_adapter") {
    const double lat0 = declare_parameter("origin_lat", std::nan(""));
    const double lon0 = declare_parameter("origin_lon", std::nan(""));
    const double alt0 = declare_parameter("origin_alt", std::nan(""));
    if (!std::isfinite(lat0) || !std::isfinite(lon0) || !std::isfinite(alt0))
      throw std::runtime_error("origin_lat/lon/alt are required");
    enu_ = std::make_unique<loc_eskf::LocalEnu>(lat0, lon0, alt0);
    sh_ = declare_parameter("sigma_h_min", 2.0);
    sv_ = declare_parameter("sigma_v_min", 50.0);
    const double rate = declare_parameter("imu_rate_hz", 100.0);
    const double acc_n = declare_parameter("acc_n", 0.05);
    const double gyr_n = declare_parameter("gyr_n", 3e-3);
    var_acc_ = acc_n * acc_n * rate;
    var_gyr_ = gyr_n * gyr_n * rate;
    map_frame_ = declare_parameter("map_frame", std::string("map"));
    nhc_sigma_ = declare_parameter("nhc_sigma", 0.2);
    nhc_dt_ = 1.0 / declare_parameter("nhc_hz", 10.0);
    nhc_pub_ = create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>("b0/nhc", 100);
    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("b0/gnss_pose", 100);
    imu_pub_ = create_publisher<sensor_msgs::msg::Imu>("b0/imu", rclcpp::QoS(4000).reliable());
    gnss_sub_ = create_subscription<sensor_msgs::msg::NavSatFix>(
        "/gnss/fix", rclcpp::QoS(100),
        [this](sensor_msgs::msg::NavSatFix::ConstSharedPtr m) { onGnss(*m); });
    const std::pair<const char*, const char*> outs[] = {{"csv_path", "b0/odom"},
                                                         {"csv_path_plain", "b0/odom_plain"}};
    for (const auto& [param, topic] : outs) {
      const std::string csv = declare_parameter(param, std::string(""));
      if (csv.empty()) continue;
      Rec& r = recs_.emplace_back();
      r.f = std::fopen(csv.c_str(), "w");
      if (!r.f) throw std::runtime_error("cannot open " + csv);
      std::fprintf(r.f, "t_host,e,n,u,ve,vn,vu,yaw_deg\n");
      Rec* rp = &r;   // deque: stable address
      r.sub = create_subscription<nav_msgs::msg::Odometry>(
          topic, rclcpp::QoS(100),
          [this, rp](nav_msgs::msg::Odometry::ConstSharedPtr m) { onOdom(*rp, *m); });
    }
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "/imu/data", rclcpp::QoS(4000).reliable(),
        [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { onImu(*m); });
  }

 ~B0Adapter() override {
    for (auto& r : recs_) std::fclose(r.f);
  }

 private:
  // 10 Hz like the B1 log: first message at or after each 0.1 s step

  void onOdom(Rec& r, const nav_msgs::msg::Odometry& m) {
    const double t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9;
    if (t < r.next_log) return;
    r.next_log = (r.next_log <= 0 ? t : r.next_log) + 0.1;
    const auto& q = m.pose.pose.orientation;
    const Eigen::Matrix3d R = loc_eskf::so3::quatToR(Eigen::Vector4d(q.x, q.y, q.z, q.w));
    const auto& tv = m.twist.twist.linear;   // child (base_link) frame
    const Eigen::Vector3d v = R * Eigen::Vector3d(tv.x, tv.y, tv.z);
    const auto& p = m.pose.pose.position;
    std::fprintf(r.f, "%.9f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", t, p.x, p.y, p.z, v.x(), v.y(),
                 v.z(), std::atan2(R(1, 0), R(0, 0)) * 180.0 / M_PI);
    std::fflush(r.f);
  }

  void onGnss(const sensor_msgs::msg::NavSatFix& m) {
    if (m.status.status < sensor_msgs::msg::NavSatStatus::STATUS_FIX) return;
    const Eigen::Vector3d p = enu_->toEnu(m.latitude, m.longitude, m.altitude);
    geometry_msgs::msg::PoseWithCovarianceStamped o;
    o.header.stamp = m.header.stamp;
    o.header.frame_id = map_frame_;
    o.pose.pose.position.x = p.x();
    o.pose.pose.position.y = p.y();
    o.pose.pose.position.z = p.z();
    o.pose.pose.orientation.w = 1.0;
    const bool known = m.position_covariance_type != sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN;
    o.pose.covariance[0] = std::max(known ? m.position_covariance[0] : 0.0, sh_ * sh_);
    o.pose.covariance[7] = std::max(known ? m.position_covariance[4] : 0.0, sh_ * sh_);
    o.pose.covariance[14] = std::max(known ? m.position_covariance[8] : 0.0, sv_ * sv_);
    o.pose.covariance[21] = o.pose.covariance[28] = o.pose.covariance[35] = 1e6;
    pose_pub_->publish(o);
  }

  void onImu(const sensor_msgs::msg::Imu& m) {
    sensor_msgs::msg::Imu o = m;
    for (int i = 0; i < 3; ++i) {
      o.angular_velocity_covariance[i * 4] = var_gyr_;
      o.linear_acceleration_covariance[i * 4] = var_acc_;
    }
    imu_pub_->publish(o);
    const double t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9;
    if (nhc_sigma_ > 0 && t >= next_nhc_) {
      next_nhc_ = (next_nhc_ <= 0 ? t : next_nhc_) + nhc_dt_;
      geometry_msgs::msg::TwistWithCovarianceStamped n;
      n.header.stamp = m.header.stamp;
      n.header.frame_id = "base_link";
      for (int i = 0; i < 6; ++i) n.twist.covariance[i * 7] = 1e6;
      n.twist.covariance[7] = n.twist.covariance[14] = nhc_sigma_ * nhc_sigma_;
      nhc_pub_->publish(n);
    }
  }

  std::unique_ptr<loc_eskf::LocalEnu> enu_;
  double sh_, sv_, var_acc_, var_gyr_;
  std::string map_frame_;
  std::deque<Rec> recs_;
  double nhc_sigma_ = 0, nhc_dt_ = 0.1, next_nhc_ = 0;
  rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr nhc_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gnss_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<B0Adapter>());
  rclcpp::shutdown();
  return 0;
}
