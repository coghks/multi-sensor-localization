// ROS 2 wrapper around loc_eskf::lidar::LidarOdometry (B2 online).
//
// In:   points_topic sensor_msgs/PointCloud2  spinning LiDAR; per-point `time` field (seconds from
//                                             the stamp) or points in firing order
//       imu_topic    sensor_msgs/Imu          gyro for deskew and the rotation prior
//       gt_topic     nav_msgs/Odometry        used ONCE: pose and velocity at the first scan, like
//                                             lidar_odom.py (init_from_gt:=false: start at the
//                                             identity, standing still)
// Out:  lidar/odom   nav_msgs/Odometry  lidar_odom -> base_link at the scan's last point.
//                    pose.covariance = ICP covariance, covariance[0] = -1: ICP failed, prior used
//       csv_path     the lidar_odom.py --csv format
// The published pose has the LiDAR mounting yaw (lidar_imu_yaw_deg) taken out, the CSV does not
// (locpy.offline.load_lidar_odom does it on loading).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "loc_eskf/lidar_odometry.hpp"
#include "ros_util.hpp"

using namespace loc_eskf;
using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

namespace {

struct Scan {
  double stamp;
  lidar::Points xyz;
  std::vector<double> t;   // absolute time per point
  double t_end = 0;
};

const PointField* field(const PointCloud2& m, const char* name) {
  for (const PointField& f : m.fields)
    if (f.name == name) return &f;
  return nullptr;
}

double read(const uint8_t* p, uint8_t datatype) {
  if (datatype == PointField::FLOAT64) {
    double v;
    std::memcpy(&v, p, 8);
    return v;
  }
  float v;
  std::memcpy(&v, p, 4);
  return v;
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(q * v.size()))];
}

}  // namespace

class LidarOdomNode : public rclcpp::Node {
 public:
  LidarOdomNode() : Node("lidar_odom") {
    const std::string pos = declare_parameter("lidar_stamp", std::string("end"));
    if (pos != "start" && pos != "end") throw std::runtime_error("lidar_stamp must be start or end");
    stamp_at_end_ = pos == "end";
    offset_ = declare_parameter("lidar_time_offset_s", 0.0);
    elev_ = declare_parameter("lidar_elev_correction_deg", 0.0);
    R_bl_ = so3::exp(Vector3d(0, 0, -declare_parameter("lidar_imu_yaw_deg", 0.0) * M_PI / 180.0));
    rate_ = declare_parameter("spin_rate_deg_s", -3603.0) * M_PI / 180.0;
    from_gt_ = declare_parameter("init_from_gt", true);
    gt_t0_ = declare_parameter("gt_t0", 0.0);
    max_queue_ = declare_parameter("max_queue", 10);
    base_frame_ = declare_parameter("base_frame", std::string("base_link"));
    imu_frame_ = declare_parameter("imu_frame", std::string("imu_link"));
    span_frame_ = declare_parameter("span_frame", std::string("span_link"));
    const std::string csv = declare_parameter("csv_path", std::string(""));
    if (!csv.empty()) {
      csv_ = std::fopen(csv.c_str(), "w");
      if (!csv_) throw std::runtime_error("cannot open " + csv);
      std::fprintf(csv_, "t_host,e,n,u,yaw_deg,eig_ratio,qx,qy,qz,qw,fallback\n");
    }
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    pub_ = create_publisher<nav_msgs::msg::Odometry>("/lidar/odom", 100);
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        declare_parameter("imu_topic", std::string("/imu/data")),
        rclcpp::QoS(rclcpp::KeepLast(4000)).reliable(), [this](sensor_msgs::msg::Imu::ConstSharedPtr m) {
          const double t = sec(m->header.stamp);
          if (!gyro_.t.empty() && t <= gyro_.t.back()) return;
          gyro_.t.push_back(t);   // imu_link axes until the extrinsics are known
          gyro_.w.push_back(R_bi_ * Vector3d(m->angular_velocity.x, m->angular_velocity.y,
                                             m->angular_velocity.z));
          drain();
        });
    cloud_sub_ = create_subscription<PointCloud2>(
        declare_parameter("points_topic", std::string("/lidar/points")),
        rclcpp::QoS(rclcpp::KeepLast(50)).reliable(), [this](PointCloud2::ConstSharedPtr m) {
          clouds_.push_back(m);
          drain();
        });
    if (from_gt_)
      gt_sub_ = create_subscription<nav_msgs::msg::Odometry>(
          declare_parameter("gt_topic", std::string("/ground_truth/odom")), rclcpp::QoS(100),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
            if (lo_) return;
            gt_.push_back(*m);
            drain();
          });
    RCLCPP_INFO(get_logger(), "stamp at scan %s, time offset %+.1f ms, elevation %+.2f deg",
                pos.c_str(), offset_ * 1e3, elev_);
  }

  ~LidarOdomNode() override {
    RCLCPP_INFO(get_logger(), "%zu scans, %d keyframes, %d fallback to prior, %d dropped (too slow), "
                "%d skipped", ms_.size(), keyframes_, fallbacks_, dropped_, skipped_);
    RCLCPP_INFO(get_logger(), "processing [ms/scan] median %.1f p99 %.1f max %.1f; pose published after "
                "the scan's end [ms] median %.1f p99 %.1f max %.1f", percentile(ms_, 0.5),
                percentile(ms_, 0.99), percentile(ms_, 1.0), percentile(late_, 0.5),
                percentile(late_, 0.99), percentile(late_, 1.0));
    if (csv_) std::fclose(csv_);
  }

 private:
  bool extrinsics() {
    if (ready_) return true;
    if (clouds_.empty()) return false;
    try {
      const auto bi = tf_buffer_->lookupTransform(base_frame_, imu_frame_, tf2::TimePointZero);
      const auto bv = tf_buffer_->lookupTransform(base_frame_, clouds_.front()->header.frame_id,
                                                  tf2::TimePointZero);
      if (from_gt_)
        R_sb_ = rotation(tf_buffer_->lookupTransform(span_frame_, base_frame_, tf2::TimePointZero).transform);
      R_bi_ = rotation(bi.transform);
      R_bv_ = rotation(bv.transform);
      t_bv_ = Vector3d(bv.transform.translation.x, bv.transform.translation.y, bv.transform.translation.z);
    } catch (const tf2::TransformException& e) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "waiting for tf_static: %s", e.what());
      return false;
    }
    for (Vector3d& w : gyro_.w) w = (R_bi_ * w).eval();
    ready_ = true;
    return true;
  }

  // Points in the sensor frame with absolute times; false: not usable.
  bool convert(const PointCloud2& m, Scan* s) {
    const PointField *fx = field(m, "x"), *fy = field(m, "y"), *fz = field(m, "z"), *ft = field(m, "time");
    if (!fx || !fy || !fz || m.is_bigendian) {
      RCLCPP_ERROR_ONCE(get_logger(), "cloud without x, y, z or big endian: ignored");
      return false;
    }
    s->stamp = sec(m.header.stamp);
    s->xyz.reserve(static_cast<size_t>(m.width) * m.height);
    for (uint32_t r = 0; r < m.height; ++r)
      for (uint32_t c = 0; c < m.width; ++c) {
        const uint8_t* d = &m.data[static_cast<size_t>(r) * m.row_step + static_cast<size_t>(c) * m.point_step];
        const Vector3d x(read(d + fx->offset, fx->datatype), read(d + fy->offset, fy->datatype),
                         read(d + fz->offset, fz->datatype));
        if (!x.allFinite() || x.isZero(0)) continue;
        s->xyz.push_back(x);
        if (ft) s->t.push_back(s->stamp + read(d + ft->offset, ft->datatype));
      }
    if (s->xyz.empty()) return false;
    if (!ft) {
      s->t = lidar::timesFromOrder(s->xyz, rate_);
      const double last = stamp_at_end_ ? s->t.back() : 0.0;
      for (double& t : s->t) t = s->stamp + t - last;
    }
    for (double& t : s->t) t += offset_;
    lidar::correctElevation(elev_, &s->xyz);
    lidar::crop(R_bv_, t_bv_, &s->xyz, &s->t);
    if (s->xyz.empty()) return false;
    s->t_end = *std::max_element(s->t.begin(), s->t.end());
    return true;
  }

  // Pose and velocity at the first scan. 1: done, 0: wait for more messages, -1: scan too early.
  int start(const Scan& s) {
    if (!from_gt_) {
      lo_.emplace();
      return 1;
    }
    if (gt_.empty()) return 0;
    if (s.stamp < sec(gt_.front().header.stamp) + 0.2) return -1;   // as lidar_odom.py
    if (sec(gt_.back().header.stamp) < s.t_end) return 0;
    size_t k = 1;
    while (sec(gt_[k].header.stamp) < s.t_end) ++k;
    const NominalState x = gtState(gtSample(gt_[k - 1], R_sb_), gtSample(gt_[k], R_sb_), s.t_end);
    lo_.emplace(lidar::OdomOptions{}, x.R(), x.p, x.R().transpose() * x.v);
    if (gt_t0_ > 0 && std::abs(sec(gt_.front().header.stamp) - gt_t0_) > 1e-3)
      RCLCPP_WARN(get_logger(), "missed the first ground truth messages: the run starts at another "
                  "scan than lidar_odom.py");
    gt_.clear();
    return 1;
  }

  void drain() {
    while (true) {
      if (!next_) {
        if (!extrinsics()) return;
        if (clouds_.empty()) return;
        // Cannot keep up: skip scans rather than fall behind. The scans that piled up while waiting
        // for the first ground truth are not that: work them off first.
        if (lo_ && clouds_.size() <= 1) caught_up_ = true;
        const size_t limit = caught_up_ ? static_cast<size_t>(max_queue_) : kStartQueue;
        for (; lo_ && clouds_.size() > limit; clouds_.pop_front()) ++dropped_;
        next_.emplace();
        const bool ok = convert(*clouds_.front(), &*next_);
        clouds_.pop_front();
        if (!ok || (lo_ && next_->t_end - lo_->time() < 0.02)) {   // duplicate / out-of-order stamp
          ++skipped_;
          next_.reset();
          continue;
        }
      }
      // two gyro samples after the last point, as offline
      const auto after = std::lower_bound(gyro_.t.begin(), gyro_.t.end(), next_->t_end);
      if (gyro_.t.end() - after < 2) return;
      if (!lo_) {
        const int st = start(*next_);
        if (st == 0) return;
        if (st < 0) {
          ++skipped_;
          next_.reset();
          continue;
        }
      }
      process(*next_);
      next_.reset();
    }
  }

  void process(const Scan& s) {
    const auto c0 = std::chrono::steady_clock::now();
    const lidar::OdomStep r = lo_->step(s.xyz, s.t, gyro_);
    ms_.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count());
    const size_t old = std::lower_bound(gyro_.t.begin(), gyro_.t.end(), r.t - 1.0) - gyro_.t.begin();
    gyro_.t.erase(gyro_.t.begin(), gyro_.t.begin() + old);
    gyro_.w.erase(gyro_.w.begin(), gyro_.w.begin() + old);
    keyframes_ += r.keyframe;
    fallbacks_ += r.fallback;

    nav_msgs::msg::Odometry o;
    o.header.stamp = stamp(r.t);
    o.header.frame_id = "lidar_odom";
    o.child_frame_id = base_frame_;
    o.pose.pose.position.x = r.p.x();
    o.pose.pose.position.y = r.p.y();
    o.pose.pose.position.z = r.p.z();
    o.pose.pose.orientation = quat(so3::RToQuat(r.R * R_bl_));
    if (r.icp)
      for (int i = 0; i < 36; ++i) o.pose.covariance[i] = r.icp->cov(i / 6, i % 6);
    if (r.fallback) o.pose.covariance[0] = -1.0;
    pub_->publish(o);
    late_.push_back((get_clock()->now().seconds() - r.t) * 1e3);
    if (csv_) {
      const Vector4d q = so3::RToQuat(r.R);
      std::fprintf(csv_, "%.9f,%.9f,%.9f,%.9f,%.6f,%.9g,%.15f,%.15f,%.15f,%.15f,%d\n", sec(o.header.stamp),
                   r.p.x(), r.p.y(), r.p.z(), std::atan2(r.R(1, 0), r.R(0, 0)) * 180.0 / M_PI,
                   r.icp ? r.icp->ratio() : std::nan(""), q[0], q[1], q[2], q[3], r.fallback ? 1 : 0);
      std::fflush(csv_);
    }
    if (ms_.size() % 500 == 0)
      RCLCPP_INFO(get_logger(), "%zu scans, %.1f ms/scan (max %.1f), dropped %d", ms_.size(),
                  percentile(ms_, 0.5), percentile(ms_, 1.0), dropped_);
  }

  bool stamp_at_end_ = true, from_gt_ = true, ready_ = false, caught_up_ = false;
  static constexpr size_t kStartQueue = 100;
  double offset_ = 0, elev_ = 0, rate_ = 0, gt_t0_ = 0;
  int64_t max_queue_ = 10;
  std::string base_frame_, imu_frame_, span_frame_;
  Matrix3d R_bi_ = Matrix3d::Identity(), R_bv_ = Matrix3d::Identity(), R_sb_ = Matrix3d::Identity();
  Matrix3d R_bl_ = Matrix3d::Identity();   // takes the LiDAR mounting yaw out
  Vector3d t_bv_ = Vector3d::Zero();
  lidar::Gyro gyro_;
  std::deque<PointCloud2::ConstSharedPtr> clouds_;
  std::deque<nav_msgs::msg::Odometry> gt_;
  std::optional<Scan> next_;
  std::optional<lidar::LidarOdometry> lo_;
  std::vector<double> ms_, late_;
  int keyframes_ = 0, fallbacks_ = 0, dropped_ = 0, skipped_ = 0;
  std::FILE* csv_ = nullptr;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gt_sub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LidarOdomNode>());
  rclcpp::shutdown();
  return 0;
}
