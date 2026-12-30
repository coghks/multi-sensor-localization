// ROS 2 wrapper around loc_eskf::Localizer (B1 = our GNSS-IMU ESKF).
//
// In:   imu_topic  sensor_msgs/Imu        imu_link, rotated into base_link with tf_static
//       gnss_topic sensor_msgs/NavSatFix  -> local ENU at origin_{lat,lon,alt}
//       gt_topic   nav_msgs/Odometry      map -> span_link, used ONCE to initialise
//                                         (same as the offline runner: GT at the first IMU
//                                          sample after the first GT epoch)
//       lidar_odom_topic nav_msgs/Odometry (use_lidar) pose of base_link in the LiDAR odometry's
//                                         own world. pose.covariance: position block = covariance
//                                         of the scan match, its eigenvalue ratio tells a lost
//                                         direction; covariance[0] < 0 = the match failed.
// Out:  odom (nav_msgs/Odometry, map -> base_link) at rate_hz: filter state propagated to
//       the newest IMU sample (low latency); odom_lagged: the filter itself (now - lag);
//       TF map -> base_link from the predicted state; optional csv_path = 10 Hz filter
//       trajectory in the eskf_offline.py --csv format.
// Timing: fixed-lag watermark on the node clock (bag clock with use_sim_time).
#include <cmath>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include "loc_eskf/geo.hpp"
#include "loc_eskf/localizer.hpp"
#include "loc_eskf/so3.hpp"

using namespace loc_eskf;

namespace {

double sec(const builtin_interfaces::msg::Time& t) { return t.sec + t.nanosec * 1e-9; }

builtin_interfaces::msg::Time stamp(double t) {
  builtin_interfaces::msg::Time m;
  m.sec = static_cast<int32_t>(std::floor(t));
  m.nanosec = static_cast<uint32_t>(std::llround((t - std::floor(t)) * 1e9));
  if (m.nanosec >= 1000000000u) {
    ++m.sec;
    m.nanosec -= 1000000000u;
  }
  return m;
}

Vector4d quat(const geometry_msgs::msg::Quaternion& q) { return Vector4d(q.x, q.y, q.z, q.w); }

Matrix3d rotation(const geometry_msgs::msg::Transform& T) { return so3::quatToR(quat(T.rotation)); }

struct GtSample {
  double t;
  Vector3d p, v;
  Matrix3d R;   // R_enu_base
};

}  // namespace

class EskfNode : public rclcpp::Node {
 public:
  EskfNode() : Node("loc_eskf") {
    LocalizerConfig c;
    c.lag = declare_parameter("lag_s", c.lag);
    c.sigma_h_min = declare_parameter("sigma_h_min", c.sigma_h_min);
    c.sigma_v_min = declare_parameter("sigma_v_min", c.sigma_v_min);
    c.gate = declare_parameter("gate", c.gate);
    c.max_reject = static_cast<int>(declare_parameter("max_reject", c.max_reject));
    c.noise.acc_n = declare_parameter("acc_n", c.noise.acc_n);
    c.noise.gyr_n = declare_parameter("gyr_n", c.noise.gyr_n);
    c.noise.acc_w = declare_parameter("acc_w", c.noise.acc_w);
    c.noise.gyr_w = declare_parameter("gyr_w", c.noise.gyr_w);
    const auto p0 = declare_parameter("P0_sigma", std::vector<double>(c.P0_sigma, c.P0_sigma + 6));
    for (size_t i = 0; i < 6 && i < p0.size(); ++i) c.P0_sigma[i] = p0[i];
    c.static_init = declare_parameter("static_init", c.static_init);
    c.nhc_sigma = declare_parameter("nhc_sigma", c.nhc_sigma);
    c.nhc_yaw = declare_parameter("nhc_yaw_deg", 0.0) * M_PI / 180.0;
    c.nhc_hz = declare_parameter("nhc_hz", c.nhc_hz);
    c.nhc_min_speed = declare_parameter("nhc_min_speed", c.nhc_min_speed);
    c.zupt_sigma = declare_parameter("zupt_sigma", c.zupt_sigma);
    c.zupt_max_speed = declare_parameter("zupt_max_speed", c.zupt_max_speed);
    c.zaru_sigma = declare_parameter("zaru_sigma", c.zaru_sigma);
    c.static_gyro_thr = declare_parameter("static_gyro_thr", c.static_gyro_thr);
    c.static_acc_std_thr = declare_parameter("static_acc_std_thr", c.static_acc_std_thr);
    c.static_window = static_cast<int>(declare_parameter("static_window", c.static_window));
    c.log_hz = declare_parameter("log_hz", c.log_hz);
    c.gnss_scale = declare_parameter("gnss_scale", c.gnss_scale);
    c.use_lidar = declare_parameter("use_lidar", c.use_lidar);
    c.lo_interval = declare_parameter("lo_interval", c.lo_interval);
    c.lo_sigma_p = declare_parameter("lo_sigma_p", c.lo_sigma_p);
    c.lo_sigma_p_rel = declare_parameter("lo_sigma_p_rel", c.lo_sigma_p_rel);
    c.lo_sigma_th = declare_parameter("lo_sigma_th_deg", c.lo_sigma_th);
    c.lo_gate = declare_parameter("lo_gate", c.lo_gate);
    c.lo_min_ratio = declare_parameter("lo_min_ratio", c.lo_min_ratio);
    c.lo_sigma_degenerate = declare_parameter("lo_sigma_degenerate", c.lo_sigma_degenerate);
    c.max_reject_lo = static_cast<int>(declare_parameter("max_reject_lo", c.max_reject_lo));
    c.lo_reject_inflate = declare_parameter("lo_reject_inflate", c.lo_reject_inflate);
    c.gnss_jump_gate = declare_parameter("gnss_jump_gate", c.gnss_jump_gate);
    const double lat0 = declare_parameter("origin_lat", std::nan(""));
    const double lon0 = declare_parameter("origin_lon", std::nan(""));
    const double alt0 = declare_parameter("origin_alt", std::nan(""));
    if (!std::isfinite(lat0) || !std::isfinite(lon0) || !std::isfinite(alt0))
      throw std::runtime_error("origin_lat/lon/alt are required (launch file reads ground_truth.csv)");
    enu_ = std::make_unique<LocalEnu>(lat0, lon0, alt0);
    const double g = declare_parameter("gravity", 0.0);
    c.gravity = g > 0 ? g : normalGravity(lat0, alt0);
    cfg_ = c;
    gt_t0_ = declare_parameter("gt_t0", 0.0);
    map_frame_ = declare_parameter("map_frame", std::string("map"));
    base_frame_ = declare_parameter("base_frame", std::string("base_link"));
    imu_frame_ = declare_parameter("imu_frame", std::string("imu_link"));
    gnss_frame_ = declare_parameter("gnss_frame", std::string("gnss_link"));
    span_frame_ = declare_parameter("span_frame", std::string("span_link"));
    const std::string csv = declare_parameter("csv_path", std::string(""));
    if (!csv.empty()) {
      csv_ = std::fopen(csv.c_str(), "w");
      if (!csv_) throw std::runtime_error("cannot open " + csv);
      std::fprintf(csv_, "t_host,e,n,u,ve,vn,vu,yaw_deg,sig_e,sig_n,sig_u,sig_ve,sig_vn,sig_vu,"
                         "sig_roll,sig_pitch,sig_yaw,sig_bax,sig_bay,sig_baz,sig_bgx,sig_bgy,sig_bgz\n");
    }

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_pub_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("odom", 10);
    lagged_pub_ = create_publisher<nav_msgs::msg::Odometry>("odom_lagged", 10);
    // reliable, deep queue: bag play offers reliable; best effort could drop 400 Hz IMU
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(4000)).reliable();
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        declare_parameter("imu_topic", std::string("/imu/data")), qos,
        [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { onImu(*m); });
    gnss_sub_ = create_subscription<sensor_msgs::msg::NavSatFix>(
        declare_parameter("gnss_topic", std::string("/gnss/fix")), rclcpp::QoS(100),
        [this](sensor_msgs::msg::NavSatFix::ConstSharedPtr m) { onGnss(*m); });
    if (c.use_lidar)
      lidar_sub_ = create_subscription<nav_msgs::msg::Odometry>(
          declare_parameter("lidar_odom_topic", std::string("/lidar/odom")), rclcpp::QoS(100),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { onLidar(*m); });
    gt_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        declare_parameter("gt_topic", std::string("/ground_truth/odom")), rclcpp::QoS(100),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { onGt(*m); });
    const double rate = declare_parameter("rate_hz", 50.0);
    timer_ = rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(1.0 / rate),
                                  [this] { onTimer(); });
    RCLCPP_INFO(get_logger(), "lag %.3f s, g %.5f, NHC %.2f, ZUPT %.2f (static acc std < %.3f), "
                "GNSS sigma floors %.1f / %.1f m", c.lag, c.gravity, c.nhc_sigma, c.zupt_sigma,
                c.static_acc_std_thr, c.sigma_h_min, c.sigma_v_min);
    if (c.use_lidar)
      RCLCPP_INFO(get_logger(), "LiDAR odometry every %.1f s, GNSS sigma x%.1f, NHC direction %.2f deg, "
                  "fault handling: weak ratio %.3f, max reject %d, inflate %d, jump gate %d",
                  c.lo_interval, c.gnss_scale, c.nhc_yaw * 180.0 / M_PI, c.lo_min_ratio,
                  c.max_reject_lo, c.lo_reject_inflate, c.gnss_jump_gate);
  }

  ~EskfNode() override {
    if (loc_) {
      const LocalizerStats& s = loc_->stats();
      RCLCPP_INFO(get_logger(), "IMU received %ld (out of order, ignored %ld), static detector "
                  "window %d samples", n_imu_rx_, n_imu_rejected_, loc_->staticWindow());
      RCLCPP_INFO(get_logger(), "GNSS used %d rejected %d re-acquired %d dropped-late %d, "
                  "NHC %d ZUPT %d", s.gnss_used, s.gnss_rejected, s.gnss_reacquired,
                  s.gnss_dropped_late, s.nhc, s.zupt);
      if (cfg_.use_lidar)
        RCLCPP_INFO(get_logger(), "LiDAR used %d rejected %d weak %d dropped-late %d, GNSS jumps %d",
                    s.lidar_used, s.lidar_rejected, s.lidar_weak, s.lidar_dropped_late, s.gnss_jump);
    }
    if (csv_) std::fclose(csv_);
  }

 private:
  bool extrinsics() {
    if (loc_) return true;
    try {
      const auto bi = tf_buffer_->lookupTransform(base_frame_, imu_frame_, tf2::TimePointZero);
      const auto bg = tf_buffer_->lookupTransform(base_frame_, gnss_frame_, tf2::TimePointZero);
      const auto sb = tf_buffer_->lookupTransform(span_frame_, base_frame_, tf2::TimePointZero);
      R_bi_ = rotation(bi.transform);
      R_sb_ = rotation(sb.transform);
      cfg_.lever = Vector3d(bg.transform.translation.x, bg.transform.translation.y,
                            bg.transform.translation.z);
    } catch (const tf2::TransformException& e) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "waiting for tf_static: %s", e.what());
      return false;
    }
    loc_ = std::make_unique<Localizer>(cfg_);
    loc_->on_log = [this](double t) { writeCsv(t); };
    RCLCPP_INFO(get_logger(), "extrinsics: lever [%.3f %.3f %.3f]", cfg_.lever.x(), cfg_.lever.y(),
                cfg_.lever.z());
    return true;
  }

  void onImu(const sensor_msgs::msg::Imu& m) {
    if (!extrinsics()) {   // tf_static not received yet: keep the samples (bag start)
      if (pre_imu_.size() < 10000) pre_imu_.push_back(m);
      return;
    }
    for (const auto& p : pre_imu_) pushImu(p);
    pre_imu_.clear();
    pushImu(m);
    tryInitialize();
  }

  void pushImu(const sensor_msgs::msg::Imu& m) {
    const Vector3d w(m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z);
    const Vector3d f(m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z);
    ++n_imu_rx_;
    if (!loc_->pushImu(sec(m.header.stamp), R_bi_ * w, R_bi_ * f)) ++n_imu_rejected_;
  }

  void onGnss(const sensor_msgs::msg::NavSatFix& m) {
    if (!extrinsics()) {
      if (pre_gnss_.size() < 1000) pre_gnss_.push_back(m);
      return;
    }
    for (const auto& p : pre_gnss_) pushGnss(p);
    pre_gnss_.clear();
    pushGnss(m);
  }

  void pushGnss(const sensor_msgs::msg::NavSatFix& m) {
    if (m.status.status < sensor_msgs::msg::NavSatStatus::STATUS_FIX) return;
    if (!std::isfinite(m.latitude) || !std::isfinite(m.longitude) || !std::isfinite(m.altitude)) return;
    Vector3d var = Vector3d::Zero();
    if (m.position_covariance_type != sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN)
      var = Vector3d(m.position_covariance[0], m.position_covariance[4], m.position_covariance[8]);
    loc_->pushGnss(sec(m.header.stamp), enu_->toEnu(m.latitude, m.longitude, m.altitude), var);
  }

  void onLidar(const nav_msgs::msg::Odometry& m) {
    if (!extrinsics()) {
      if (pre_lidar_.size() < 1000) pre_lidar_.push_back(m);
      return;
    }
    for (const auto& p : pre_lidar_) pushLidar(p);
    pre_lidar_.clear();
    pushLidar(m);
  }

  void pushLidar(const nav_msgs::msg::Odometry& m) {
    const auto& pp = m.pose.pose.position;
    const auto& c = m.pose.covariance;   // 6 x 6 row major
    const bool ok = c[0] >= 0;
    double ratio = 1.0;
    Matrix3d C;
    C << c[0], c[1], c[2], c[6], c[7], c[8], c[12], c[13], c[14];
    if (ok && C.trace() > 0) {   // information = C^-1: smallest / largest eigenvalue is the same ratio
      const Vector3d e = Eigen::SelfAdjointEigenSolver<Matrix3d>(C, Eigen::EigenvaluesOnly).eigenvalues();
      ratio = std::max(e[0], 0.0) / e[2];
    }
    loc_->pushLidar(sec(m.header.stamp), Vector3d(pp.x, pp.y, pp.z),
                    so3::quatToR(quat(m.pose.pose.orientation).normalized()), ok, ratio);
  }

  void onGt(const nav_msgs::msg::Odometry& m) {
    if (initialized_) return;
    gt_.push_back(m);   // converted in tryInitialize (needs span_link -> base_link)
    tryInitialize();
  }

  GtSample gtSample(const nav_msgs::msg::Odometry& m) const {
    const Matrix3d R_es = so3::quatToR(quat(m.pose.pose.orientation));
    const auto& pp = m.pose.pose.position;
    const auto& tv = m.twist.twist.linear;   // span_link axes
    return {sec(m.header.stamp), Vector3d(pp.x, pp.y, pp.z), R_es * Vector3d(tv.x, tv.y, tv.z),
            R_es * R_sb_};
  }

  // offline.gt_state_at: lerp p, v and slerp R between the GT epochs around the first
  // IMU sample at or after the first GT epoch.
  void tryInitialize() {
    if (initialized_ || !loc_ || gt_.empty()) return;
    const double t_gt0 = sec(gt_.front().header.stamp);
    const auto t0 = loc_->startTime(t_gt0);
    if (!t0) return;
    size_t k = 1;
    while (k < gt_.size() && sec(gt_[k].header.stamp) < *t0) ++k;
    if (k >= gt_.size()) return;   // wait for the epoch after t0
    const GtSample a = gtSample(gt_[k - 1]);
    const GtSample b = gtSample(gt_[k]);
    const double u = (*t0 - a.t) / (b.t - a.t);
    NominalState x;
    x.p = a.p + u * (b.p - a.p);
    x.v = a.v + u * (b.v - a.v);
    x.q = so3::RToQuat(a.R * so3::exp(u * so3::log(a.R.transpose() * b.R)));
    loc_->initialize(t_gt0, x);
    initialized_ = true;
    if (gt_t0_ > 0 && std::abs(t_gt0 - gt_t0_) > 1e-3)
      RCLCPP_WARN(get_logger(), "first GT message at %.3f but ground_truth.csv starts at %.3f: "
                  "messages were published before this node subscribed (bag play -d <s>); "
                  "the run will not match eskf_offline.py", t_gt0, gt_t0_);
    gt_.clear();
    RCLCPP_INFO(get_logger(), "initialised from ground truth at t = %.3f (p %.2f %.2f %.2f)", *t0,
                x.p.x(), x.p.y(), x.p.z());
  }

  void onTimer() {
    if (!loc_ || !initialized_) return;
    loc_->process(get_clock()->now().seconds());
    if (!loc_->initialized()) return;
    if (cfg_.use_lidar && loc_->mode() != mode_) {
      RCLCPP_INFO(get_logger(), "t = %.1f: %s -> %s", loc_->time(), modeName(mode_), modeName(loc_->mode()));
      mode_ = loc_->mode();
    }
    double t = 0;
    const NominalState xp = loc_->predicted(&t);
    publish(odom_pub_, xp, t, loc_->filter().P());
    publish(lagged_pub_, loc_->filter().x(), loc_->time(), loc_->filter().P());
    if (t > last_tf_) {
      geometry_msgs::msg::TransformStamped tf;
      tf.header.stamp = stamp(t);
      tf.header.frame_id = map_frame_;
      tf.child_frame_id = base_frame_;
      tf.transform.translation.x = xp.p.x();
      tf.transform.translation.y = xp.p.y();
      tf.transform.translation.z = xp.p.z();
      tf.transform.rotation.x = xp.q[0];
      tf.transform.rotation.y = xp.q[1];
      tf.transform.rotation.z = xp.q[2];
      tf.transform.rotation.w = xp.q[3];
      tf_pub_->sendTransform(tf);
      last_tf_ = t;
    }
  }

  void publish(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr& pub,
               const NominalState& x, double t, const Matrix15d& P) {
    nav_msgs::msg::Odometry o;
    o.header.stamp = stamp(t);
    o.header.frame_id = map_frame_;
    o.child_frame_id = base_frame_;
    o.pose.pose.position.x = x.p.x();
    o.pose.pose.position.y = x.p.y();
    o.pose.pose.position.z = x.p.z();
    o.pose.pose.orientation.x = x.q[0];
    o.pose.pose.orientation.y = x.q[1];
    o.pose.pose.orientation.z = x.q[2];
    o.pose.pose.orientation.w = x.q[3];
    // pose covariance (x y z, rot about x y z): position block and the attitude error
    // block (local dtheta ~ rotation about body axes; ROS states it in child frame for twist,
    // parent for pose - fine for visualisation, not for fusion)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        o.pose.covariance[i * 6 + j] = P(kP + i, kP + j);
        o.pose.covariance[(i + 3) * 6 + j + 3] = P(kTh + i, kTh + j);
      }
    const Vector3d vb = x.R().transpose() * x.v;   // twist in child frame (REP-105)
    o.twist.twist.linear.x = vb.x();
    o.twist.twist.linear.y = vb.y();
    o.twist.twist.linear.z = vb.z();
    pub->publish(o);
  }

  void writeCsv(double t) {
    if (!csv_) return;
    const NominalState& x = loc_->filter().x();
    const Matrix3d R = x.R();
    const Vector15d s = loc_->filter().P().diagonal().cwiseSqrt();
    std::fprintf(csv_, "%.9f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f", t, x.p.x(), x.p.y(), x.p.z(),
                 x.v.x(), x.v.y(), x.v.z(), std::atan2(R(1, 0), R(0, 0)) * 180.0 / M_PI);
    for (int i = 0; i < kN; ++i) std::fprintf(csv_, ",%.9g", s[i]);
    std::fprintf(csv_, "\n");
    std::fflush(csv_);
  }

  LocalizerConfig cfg_;
  std::unique_ptr<LocalEnu> enu_;
  std::unique_ptr<Localizer> loc_;
  Matrix3d R_bi_ = Matrix3d::Identity(), R_sb_ = Matrix3d::Identity();
  std::deque<nav_msgs::msg::Odometry> gt_;
  std::vector<sensor_msgs::msg::Imu> pre_imu_;
  std::vector<sensor_msgs::msg::NavSatFix> pre_gnss_;
  std::vector<nav_msgs::msg::Odometry> pre_lidar_;
  Mode mode_ = Mode::DeadReckoning;
  bool initialized_ = false;
  double gt_t0_ = 0;
  long n_imu_rx_ = 0, n_imu_rejected_ = 0;
  double last_tf_ = -1;
  std::FILE* csv_ = nullptr;
  std::string map_frame_, base_frame_, imu_frame_, gnss_frame_, span_frame_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_, lagged_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gnss_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gt_sub_, lidar_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<EskfNode>());
  rclcpp::shutdown();
  return 0;
}
