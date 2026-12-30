#include "loc_eskf/localizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace loc_eskf {

namespace {
constexpr double kDeg = M_PI / 180.0;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kChi2_3_999 = 16.27;
constexpr size_t kRecent = 10;   // fixes the jump gate compares with

// min-heap on the stamp
template <class T>
bool later(const T& a, const T& b) { return a.t > b.t; }
template <class T>
void pushHeap(std::vector<T>* h, const T& x) {
  h->push_back(x);
  std::push_heap(h->begin(), h->end(), later<T>);
}
template <class T>
T popHeap(std::vector<T>* h) {
  std::pop_heap(h->begin(), h->end(), later<T>);
  const T x = h->back();
  h->pop_back();
  return x;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
}  // namespace

const char* modeName(Mode m) {
  switch (m) {
    case Mode::GnssLidar: return "GNSS + LiDAR";
    case Mode::GnssOnly: return "GNSS only";
    case Mode::LidarOnly: return "LiDAR only";
    default: return "dead reckoning";
  }
}

Localizer::Localizer(const LocalizerConfig& cfg) : cfg_(cfg), n_win_(cfg.static_window) {}

bool Localizer::pushImu(double t, const Vector3d& w, const Vector3d& f) {
  if (!win_.empty() && t <= win_.back().t) return false;
  // Static detector, trailing window of n samples (offline.detect_static, pandas rolling
  // with min_periods = n): |mean w| < thr and sample std (ddof 1) of |f| < thr.
  // Window length as offline: round(1 s / median dt) (MU1 IMU is 400 Hz, 20190428 100 Hz).
  if (n_win_ <= 0 && !win_.empty()) {
    dts_.push_back(t - win_.back().t);
    if (dts_.size() == 100) {
      std::nth_element(dts_.begin(), dts_.begin() + 50, dts_.end());
      const double hi = dts_[50];
      const double lo = *std::max_element(dts_.begin(), dts_.begin() + 50);
      n_win_ = std::max(2, static_cast<int>(std::lround(cfg_.static_window_s / (0.5 * (lo + hi)))));
    }
  }
  Imu s{t, w, f, false, Vector3d::Zero()};
  win_.push_back(s);
  const int n = n_win_ > 0 ? n_win_ : std::numeric_limits<int>::max();
  while (static_cast<int>(win_.size()) > n) win_.pop_front();
  if (static_cast<int>(win_.size()) == n) {
    Vector3d wm = Vector3d::Zero();
    double fm = 0;
    for (const Imu& x : win_) {
      wm += x.w;
      fm += x.f.norm();
    }
    wm /= n;
    fm /= n;
    double var = 0;
    for (const Imu& x : win_) var += std::pow(x.f.norm() - fm, 2);
    var /= (n - 1);
    s.w_mean = wm;
    s.still = wm.norm() < cfg_.static_gyro_thr && std::sqrt(var) < cfg_.static_acc_std_thr;
  }
  imu_.push_back(s);
  if (!filter_) {   // bound the buffer while waiting for initialisation
    const double keep = std::max(cfg_.imu_keep, cfg_.static_init + 1.0);
    while (imu_.size() > 1 && imu_.front().t < t - keep &&
           !(init_ && imu_.front().t >= init_->first))
      imu_.pop_front();
  }
  return true;
}

bool Localizer::pushGnss(double t, const Vector3d& p, const Vector3d& var) {
  if (filter_ && t < tl_) {
    ++stats_.gnss_dropped_late;
    return false;
  }
  pushHeap(&gnss_, Gnss{t, p, var});
  return true;
}

bool Localizer::pushLidar(double t, const Vector3d& p, const Matrix3d& R, bool ok, double ratio) {
  if (!cfg_.use_lidar) return false;
  if (std::isnan(ratio)) ratio = 1.0;
  if (filter_ && t < tl_) {
    ++stats_.lidar_dropped_late;
    lo_ok_ = lo_ok_ && ok;   // the poses are cumulative: a failure stays in the later ones
    lo_ratio_ = std::min(lo_ratio_, ratio);
    return false;
  }
  pushHeap(&lidar_, Lidar{t, p, R, ok, ratio});
  return true;
}

void Localizer::initialize(double t0, const NominalState& x0) {
  if (!filter_ && !init_) init_ = std::make_pair(t0, x0);
}

std::optional<double> Localizer::startTime(double t0) const {
  for (const Imu& s : imu_)
    if (s.t >= t0) return s.t;
  return std::nullopt;
}

bool Localizer::start() {
  // offline.run: k0 = first IMU >= t0; bg = mean w over [t0, t0 + static_init);
  // GNSS fixes with t <= t0 are not used.
  auto k0 = std::find_if(imu_.begin(), imu_.end(), [&](const Imu& s) { return s.t >= init_->first; });
  if (k0 == imu_.end()) return false;
  const double t0 = k0->t;
  NominalState x0 = init_->second;
  if (cfg_.static_init > 0) {
    if (imu_.back().t < t0 + cfg_.static_init) return false;   // wait for the whole window
    Vector3d sum = Vector3d::Zero();
    int n = 0;
    for (auto it = k0; it != imu_.end() && it->t < t0 + cfg_.static_init; ++it) {
      sum += it->w;
      ++n;
    }
    x0.bg = sum / n;
  }
  const double* s = cfg_.P0_sigma;
  Vector15d sig;
  sig << s[0], s[0], s[0], s[1], s[1], s[1], s[2] * kDeg, s[2] * kDeg, s[3] * kDeg, s[4], s[4],
      s[4], s[5], s[5], s[5];
  filter_.emplace(x0, Matrix15d(sig.array().square().matrix().asDiagonal()), cfg_.noise,
                  cfg_.gravity, cfg_.lever);
  tl_ = t0;
  wl_ = k0->w;
  fl_ = k0->f;
  next_log_ = next_nhc_ = t0;
  imu_.erase(imu_.begin(), k0 + 1);
  while (!gnss_.empty() && gnss_.front().t <= t0) popHeap(&gnss_);
  while (!lidar_.empty() && lidar_.front().t <= t0) popHeap(&lidar_);
  next_lo_ = t_fix_ = t0;
  t_lo_ = t_gn_ = -kInf;
  doubt_ = !cfg_.use_lidar;
  return true;
}

int Localizer::process(double now) {
  if (!filter_) {
    if (!init_ || !start()) return 0;
  }
  const double watermark = now - cfg_.lag;
  int n = 0;
  while (!imu_.empty() && imu_.front().t <= watermark) {
    const Imu s = imu_.front();
    imu_.pop_front();
    step(s);
    ++n;
  }
  return n;
}

void Localizer::gnssUpdate(const Gnss& g) {
  Eskf& f = *filter_;
  const double k2 = cfg_.gnss_scale * cfg_.gnss_scale;
  const Vector3d var(std::max(g.var[0], cfg_.sigma_h_min * cfg_.sigma_h_min),
                               std::max(g.var[1], cfg_.sigma_h_min * cfg_.sigma_h_min),
                               std::max(g.var[2], cfg_.sigma_v_min * cfg_.sigma_v_min));
  const Matrix3d Rm = (k2 * var).asDiagonal();
  Vector3d h;
  Eigen::Matrix<double, 3, kN> H;
  f.gnssModel(&h, &H);
  const Vector3d y = g.p - h;
  const Matrix3d S = H * f.P() * H.transpose() + Rm;
  const double nis = y.dot(S.ldlt().solve(y));
  bool used = cfg_.gate <= 0 || nis < cfg_.gate;
  doubt_ = doubt_ || g.t - t_fix_ > 3.0 || g.t - t_lo_ > 3 * cfg_.lo_interval;
  t_fix_ = g.t;
  const int limit = doubt_ || cfg_.max_reject_lo <= 0 ? cfg_.max_reject : cfg_.max_reject_lo;
  bool jump = false;
  if (doubt_) {
    recent_.clear();
  } else if (cfg_.gnss_jump_gate && used && recent_.size() == kRecent) {
    // horizontal size of the innovation in unscaled sigmas, against the last accepted ones
    auto size = [&](double e, double n) { return std::sqrt(e * e / var[0] + n * n / var[1]); };
    std::vector<double> e, n;
    for (const Vector3d& r : recent_) {
      e.push_back(r[0]);
      n.push_back(r[1]);
    }
    jump = size(y[0], y[1]) - size(median(e), median(n)) > std::sqrt(kChi2_3_999);
    if (jump && limit > 0 && limit <= n_reject_) {   // it stayed: a new slow error, not a glitch
      jump = false;
      recent_.clear();
    }
    used = !jump;
  }
  if (!used && !jump && limit > 0 && limit <= n_reject_) {
    // re-acquire: admit that the position is unknown by y, then take the fix
    f.inflatePosition(y.array().square());
    used = true;
    ++stats_.gnss_reacquired;
  }
  n_reject_ = used ? 0 : n_reject_ + 1;
  if (used) {
    f.update(H, y, Rm);
    t_gn_ = g.t;
    doubt_ = false;
    recent_.push_back(y);
    if (recent_.size() > kRecent) recent_.pop_front();
    ++stats_.gnss_used;
  } else {
    ++stats_.gnss_rejected;
    if (jump) ++stats_.gnss_jump;
  }
  if (on_gnss) on_gnss({g.t, y, nis, used});
}

bool Localizer::lidarEpoch(const Lidar& l) {
  lo_ok_ = lo_ok_ && l.ok;
  lo_ratio_ = std::min(lo_ratio_, l.ratio);
  if (l.t < next_lo_ - 0.02) return false;
  next_lo_ = l.t + cfg_.lo_interval;
  return true;
}

void Localizer::lidarUpdate(const Lidar& l) {
  if (l.t < tl_) return;   // inside an IMU gap: no state at that time
  Eskf& f = *filter_;
  if (last_lo_ && lo_ok_ && l.t - last_lo_->t < 2 * cfg_.lo_interval) {
    const Matrix3d Rl = last_lo_->R.transpose();
    const Vector3d dp = Rl * (l.p - last_lo_->p);
    const Matrix3d dR = Rl * l.R;
    const double sp2 = cfg_.lo_sigma_p * cfg_.lo_sigma_p +
                       std::pow(cfg_.lo_sigma_p_rel * dp.norm(), 2);
    const double sth = cfg_.lo_sigma_th * kDeg;
    Matrix6d Rm = Matrix6d::Zero();
    Rm.diagonal() << sp2, sp2, sp2, sth * sth, sth * sth, sth * sth;
    const bool weak = lo_ratio_ < cfg_.lo_min_ratio;
    if (weak) {   // the direction scan matching loses is along the road
      Vector3d u = f.x().R().transpose() * f.x().v;
      u = u.norm() > 0.5 ? Vector3d(u / u.norm()) : Vector3d::UnitX();
      u = f.cloneRotation().transpose() * f.x().R() * u;
      Rm.topLeftCorner<3, 3>() += cfg_.lo_sigma_degenerate * cfg_.lo_sigma_degenerate * u * u.transpose();
    }
    const double nis = f.relativePoseNis(dp, dR, Rm);
    const bool used = cfg_.lo_gate <= 0 || nis < cfg_.lo_gate;
    if (used) {
      f.updateRelativePose(dp, dR, Rm);
      t_lo_ = l.t;
      ++stats_.lidar_used;
    } else {
      if (cfg_.lo_reject_inflate) {   // one of the two is wrong by d: the position may be
        const Vector3d dp_f = f.cloneRotation().transpose() * (f.x().p - f.clonePosition());
        const Vector3d d = f.cloneRotation() * (dp - dp_f);
        f.inflatePosition(d.array().square());
      }
      ++stats_.lidar_rejected;
    }
    if (weak) ++stats_.lidar_weak;
    doubt_ = doubt_ || weak || !used;
    if (on_lidar) on_lidar({l.t, nis, used, weak});
  }
  f.clonePose();
  last_lo_ = l;
  lo_ok_ = l.ok;
  lo_ratio_ = kInf;
}

Mode Localizer::mode() const {
  const bool gnss = tl_ - t_gn_ <= 3.0;
  const bool lidar = !cfg_.use_lidar || tl_ - t_lo_ <= 3 * cfg_.lo_interval;
  return static_cast<Mode>(2 * !gnss + !lidar);
}

void Localizer::predictTo(double t, const Imu& s) {
  if (t <= tl_) return;
  const double a = (t - tl_) / (s.t - tl_);
  const Vector3d wg = wl_ + a * (s.w - wl_), fg = fl_ + a * (s.f - fl_);
  filter_->predict(wl_, fl_, wg, fg, t - tl_);
  tl_ = t;
  wl_ = wg;
  fl_ = fg;
}

void Localizer::step(const Imu& s) {
  Eskf& f = *filter_;
  const double tk = s.t;
  if (tk - tl_ > cfg_.imu_max_gap) {   // IMU gap: restart the interval
    tl_ = tk;
    wl_ = s.w;
    fl_ = s.f;
    last_lo_.reset();   // the clone would span the gap
    return;
  }
  while (true) {   // measurements up to tk in stamp order, GNSS first on a tie
    const double tg = gnss_.empty() ? kInf : gnss_.front().t;
    const double tc = lidar_.empty() ? kInf : lidar_.front().t;
    if (std::min(tg, tc) > tk) break;
    if (tg <= tc) {
      const Gnss g = popHeap(&gnss_);
      predictTo(g.t, s);
      gnssUpdate(g);
    } else {
      const Lidar l = popHeap(&lidar_);
      if (!lidarEpoch(l)) continue;
      predictTo(l.t, s);
      lidarUpdate(l);
    }
  }
  if (tk > tl_) f.predict(wl_, fl_, s.w, s.f, tk - tl_);
  tl_ = tk;
  wl_ = s.w;
  fl_ = s.f;
  if (tk >= next_nhc_) {
    const double speed = f.x().v.norm();
    if (cfg_.zupt_sigma > 0 && s.still && speed < cfg_.zupt_max_speed) {
      f.updateZeroVelocity(cfg_.zupt_sigma);
      if (cfg_.zaru_sigma > 0) f.updateZeroRate(s.w_mean, cfg_.zaru_sigma);
      ++stats_.zupt;
    } else if (cfg_.nhc_sigma > 0 && speed >= cfg_.nhc_min_speed) {
      f.updateNhc(cfg_.nhc_sigma, cfg_.nhc_yaw);
      ++stats_.nhc;
    }
    next_nhc_ += 1.0 / cfg_.nhc_hz;
  }
  if (tk >= next_log_) {
    if (on_log) on_log(tk);
    next_log_ += 1.0 / cfg_.log_hz;
  }
}

NominalState Localizer::predicted(double* t) const {
  Eskf f = *filter_;
  double tl = tl_;
  Vector3d wl = wl_, fl = fl_;
  for (const Imu& s : imu_) {
    if (s.t - tl > cfg_.imu_max_gap) {
      tl = s.t;
      wl = s.w;
      fl = s.f;
      continue;
    }
    f.predict(wl, fl, s.w, s.f, s.t - tl);
    tl = s.t;
    wl = s.w;
    fl = s.f;
  }
  if (t) *t = tl;
  return f.x();
}

}  // namespace loc_eskf
