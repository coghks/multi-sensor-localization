// Online GNSS-IMU(-LiDAR odometry) pipeline around Eskf: the C++ counterpart of locpy.offline.run, fed
// message by message and driven by a fixed-lag watermark (locpy.sync policy).
//
//   pushImu / pushGnss / pushLidar  as messages arrive (any interleaving; IMU in stamp order)
//   process(now)        consumes every input with stamp <= now - lag in stamp order
//
// LiDAR odometry enters as the motion between two of its poses about lo_interval apart
// (stochastic cloning, eskf.hpp), so its slowly drifting world frame does not matter.
//
// When no GNSS fix or LiDAR pose arrives later than `lag`, the result is identical to offline.run on
// the same data (test/test_localizer.cpp checks this against Python). A message older
// than the filter time is dropped and counted. All times in seconds on one clock.
#pragma once

#include <deque>
#include <functional>
#include <optional>
#include <vector>

#include "loc_eskf/eskf.hpp"

namespace loc_eskf {

struct LocalizerConfig {
  double lag = 0.25;                // fixed lag [s]
  double sigma_h_min = 2.0;         // GNSS sigma floors [m]
  double sigma_v_min = 10.0;
  double gnss_scale = 1.0;          // multiplies the GNSS sigmas (time-correlated errors)
  double gate = 16.27;              // NIS gate (chi2 3 dof 99.9 %), 0 = off
  int max_reject = 5;               // consecutive rejections before ungated re-acquisition
  NoiseParams noise{0.05, 3e-3, 1e-3, 1e-4};
  // P0 sigmas: p [m], v [m/s], roll/pitch [deg], yaw [deg], ba [m/s^2], bg [rad/s]
  double P0_sigma[6] = {1.0, 0.3, 1.0, 5.0, 0.1, 0.01};
  double static_init = 0.0;         // s of standstill after t0 averaged into bg, 0 = off
  double nhc_sigma = 0.0;           // 0 = off
  double nhc_yaw = 0.0;             // direction of straight driving in base_link [rad]
  double nhc_hz = 10.0;
  double nhc_min_speed = 2.0;
  double zupt_sigma = 0.0;          // 0 = off
  double zupt_max_speed = 1.0;
  double zaru_sigma = 5e-3;
  double static_gyro_thr = 0.01;    // detector |mean w| [rad/s]
  double static_acc_std_thr = 0.08; // detector std|f| [m/s^2]
  int static_window = 0;            // detector trailing window [samples]; 0 = auto:
  double static_window_s = 1.0;     //   round(static_window_s / median dt of first 100 dt)
  double imu_max_gap = 0.5;         // larger IMU gap: restart the interval, no integration
  double log_hz = 10.0;
  double gravity = 9.79;
  Vector3d lever = Vector3d::Zero();   // GNSS antenna in base_link
  // LiDAR odometry (B3)
  bool use_lidar = false;
  double lo_interval = 1.0;         // one relative pose per this many seconds
  double lo_sigma_p = 0.02;         // its translation sigma [m] ...
  double lo_sigma_p_rel = 0.003;    // ... plus this share of the distance (root sum of squares)
  double lo_sigma_th = 0.05;        // its rotation sigma [deg]
  double lo_gate = 22.46;           // NIS gate (chi2 6 dof 99.9 %), 0 = off
  // fault handling (B4), all off by default; reasons in locpy.offline.Options
  double lo_min_ratio = 0.0;        // below this eigenvalue ratio the motion along the road is
                                    // not measured: its sigma becomes lo_sigma_degenerate
  double lo_sigma_degenerate = 10.0;   // [m] per interval
  int max_reject_lo = 0;            // replaces max_reject while nothing casts doubt on the filter
  bool lo_reject_inflate = false;   // rejected LiDAR motion: add the disagreement to P
  bool gnss_jump_gate = false;      // reject fixes whose innovation suddenly grows
  double imu_keep = 5.0;            // s of IMU kept while waiting for initialisation
};

struct LocalizerStats {
  int gnss_used = 0, gnss_rejected = 0, gnss_reacquired = 0, gnss_dropped_late = 0;
  int gnss_jump = 0;                // of the rejected ones: by the jump gate
  int lidar_used = 0, lidar_rejected = 0, lidar_weak = 0, lidar_dropped_late = 0;
  int nhc = 0, zupt = 0;
};

struct GnssRecord {
  double t;
  Vector3d y;
  double nis;
  bool used;
};

struct LidarRecord {
  double t;
  double nis;
  bool used, weak;
};

// Which sensors currently hold the position (offline.MODES)
enum class Mode { GnssLidar = 0, GnssOnly = 1, LidarOnly = 2, DeadReckoning = 3 };
const char* modeName(Mode m);

class Localizer {
 public:
  explicit Localizer(const LocalizerConfig& cfg);

  // IMU sample in base_link (gyro rad/s, specific force m/s^2). Out-of-order samples
  // (t <= newest) are ignored; returns false then.
  bool pushImu(double t, const Vector3d& w, const Vector3d& f);
  // GNSS antenna position in ENU and its ENU variances (NavSatFix diagonal, 0 = unknown).
  bool pushGnss(double t, const Vector3d& p, const Vector3d& var);

  // Pose of base_link in the LiDAR odometry's own world. ok = false: the scan matcher failed and
  // returned its prediction. ratio: smallest / largest eigenvalue of the matcher's translation
  // information (small = a direction it cannot see, e.g. along a tunnel).
  bool pushLidar(double t, const Vector3d& p, const Matrix3d& R, bool ok = true, double ratio = 1.0);

  // Start the filter at the first IMU sample with stamp >= t0 with state x0
  // (offline: ground truth interpolated at that sample). Ignored once initialised.
  void initialize(double t0, const NominalState& x0);
  // Stamp of the IMU sample the filter will start at (nullopt until that sample arrived).
  std::optional<double> startTime(double t0) const;

  // Consume inputs up to now - lag. Returns the number of IMU steps taken.
  int process(double now);

  bool initialized() const { return filter_.has_value(); }
  const Eskf& filter() const { return *filter_; }
  double time() const { return tl_; }         // filter (lagged) time
  // Filter state propagated through the buffered IMU to the newest sample.
  NominalState predicted(double* t) const;

  const LocalizerStats& stats() const { return stats_; }
  Mode mode() const;   // at the filter time
  int staticWindow() const { return n_win_; }
  // Called at the offline log instants (log_hz after t0) with the filter time.
  std::function<void(double t)> on_log;
  // Called for every GNSS fix the filter considered.
  std::function<void(const GnssRecord&)> on_gnss;
  // Called for every LiDAR motion the filter considered.
  std::function<void(const LidarRecord&)> on_lidar;

 private:
  struct Imu {
    double t;
    Vector3d w, f;
    bool still;
    Vector3d w_mean;
  };
  struct Gnss {
    double t;
    Vector3d p, var;
  };
  struct Lidar {
    double t;
    Vector3d p;
    Matrix3d R;
    bool ok;
    double ratio;
  };
  void step(const Imu& s);
  void predictTo(double t, const Imu& s);   // split the interval (tl_, s.t] at t
  void gnssUpdate(const Gnss& g);
  bool lidarEpoch(const Lidar& l);          // bookkeeping; true: this scan is used
  void lidarUpdate(const Lidar& l);
  bool start();

  LocalizerConfig cfg_;
  std::deque<Imu> imu_;          // not yet consumed by the filter (+ waiting for init)
  std::deque<Imu> win_;          // static detector window (last n_win_ samples)
  int n_win_ = 0;                // detector window [samples], fixed once known
  std::vector<double> dts_;      // first IMU intervals, for the auto window
  std::vector<Gnss> gnss_;       // min-heap on t
  std::vector<Lidar> lidar_;     // min-heap on t
  std::optional<Eskf> filter_;
  std::optional<std::pair<double, NominalState>> init_;
  double tl_ = 0;                // last consumed IMU stamp
  Vector3d wl_, fl_;
  double next_log_ = 0, next_nhc_ = 0;
  int n_reject_ = 0;
  // LiDAR: the scan at the clone, and all scans since then
  std::optional<Lidar> last_lo_;
  double next_lo_ = 0;           // earliest time of the next epoch
  bool lo_ok_ = true;
  double lo_ratio_ = 1.0;
  // fault handling (offline.run)
  double t_lo_ = 0, t_gn_ = 0;   // last accepted measurement of each kind
  double t_fix_ = 0;             // last fix received
  bool doubt_ = true;            // reason to doubt the filter rather than GNSS
  std::deque<Vector3d> recent_;  // innovations of the last accepted fixes
  LocalizerStats stats_;
};

}  // namespace loc_eskf
