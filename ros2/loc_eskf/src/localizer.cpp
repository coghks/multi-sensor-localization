#include "loc_eskf/localizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace loc_eskf {

namespace {
constexpr double kDeg = M_PI / 180.0;
}  // namespace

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
  gnss_.push_back({t, p, var});
  std::push_heap(gnss_.begin(), gnss_.end(), [](const Gnss& a, const Gnss& b) { return a.t > b.t; });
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
  auto cmp = [](const Gnss& a, const Gnss& b) { return a.t > b.t; };   // min-heap
  while (!gnss_.empty() && gnss_.front().t <= t0) {
    std::pop_heap(gnss_.begin(), gnss_.end(), cmp);
    gnss_.pop_back();
  }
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
  const Matrix3d Rm = Vector3d(std::max(g.var[0], cfg_.sigma_h_min * cfg_.sigma_h_min),
                               std::max(g.var[1], cfg_.sigma_h_min * cfg_.sigma_h_min),
                               std::max(g.var[2], cfg_.sigma_v_min * cfg_.sigma_v_min))
                          .asDiagonal();
  Vector3d h;
  Eigen::Matrix<double, 3, kN> H;
  f.gnssModel(&h, &H);
  const Vector3d y = g.p - h;
  const Matrix3d S = H * f.P() * H.transpose() + Rm;
  const double nis = y.dot(S.ldlt().solve(y));
  bool used = cfg_.gate <= 0 || nis < cfg_.gate;
  if (!used && cfg_.max_reject > 0 && cfg_.max_reject <= n_reject_) {
    f.P().block<3, 3>(kP, kP) += y.array().square().matrix().asDiagonal();
    used = true;
    ++stats_.gnss_reacquired;
  }
  n_reject_ = used ? 0 : n_reject_ + 1;
  if (used) {
    f.update(H, y, Rm);
    ++stats_.gnss_used;
  } else {
    ++stats_.gnss_rejected;
  }
  if (on_gnss) on_gnss({g.t, y, nis, used});
}

void Localizer::step(const Imu& s) {
  Eskf& f = *filter_;
  const double tk = s.t;
  if (tk - tl_ > cfg_.imu_max_gap) {   // IMU gap: restart the interval
    tl_ = tk;
    wl_ = s.w;
    fl_ = s.f;
    return;
  }
  auto cmp = [](const Gnss& a, const Gnss& b) { return a.t > b.t; };   // min-heap
  while (!gnss_.empty() && gnss_.front().t <= tk) {
    std::pop_heap(gnss_.begin(), gnss_.end(), cmp);
    const Gnss g = gnss_.back();
    gnss_.pop_back();
    if (g.t > tl_) {   // split the interval at the fix
      const double a = (g.t - tl_) / (tk - tl_);
      const Vector3d wg = wl_ + a * (s.w - wl_), fg = fl_ + a * (s.f - fl_);
      f.predict(wl_, fl_, wg, fg, g.t - tl_);
      tl_ = g.t;
      wl_ = wg;
      fl_ = fg;
    }
    gnssUpdate(g);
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
      f.updateNhc(cfg_.nhc_sigma);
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
