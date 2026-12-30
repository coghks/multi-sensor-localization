#include "loc_eskf/lidar_odometry.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "loc_eskf/so3.hpp"

namespace loc_eskf::lidar {

// ------------------------------------------------------------------ raw scan

void correctElevation(double deg, Points* xyz) {
  if (deg == 0) return;
  const double a = deg * M_PI / 180.0, c = std::cos(a), s = std::sin(a);
  for (Vector3d& x : *xyz) {
    const double h = std::max(std::hypot(x.x(), x.y()), 1e-9);
    const double k = (h * c - x.z() * s) / h;
    x = Vector3d(x.x() * k, x.y() * k, h * s + x.z() * c);
  }
}

void crop(const Matrix3d& R_bs, const Vector3d& t_bs, Points* xyz, std::vector<double>* t,
          double r_min, double r_max, double box_x, double box_y) {
  size_t n = 0;
  for (size_t i = 0; i < xyz->size(); ++i) {
    const double r = (*xyz)[i].norm();
    if (!(r > r_min && r < r_max)) continue;
    const Vector3d b = R_bs * (*xyz)[i] + t_bs;
    if (std::abs(b.x()) < box_x && std::abs(b.y()) < box_y) continue;
    (*xyz)[n] = b;
    (*t)[n++] = (*t)[i];
  }
  xyz->resize(n);
  t->resize(n);
}

std::vector<double> timesFromOrder(const Points& xyz, double rate) {
  std::vector<double> out(xyz.size());
  if (xyz.empty()) return out;
  const double az0 = std::atan2(xyz[0].y(), xyz[0].x());
  double prev = az0, turns = 0, ext = az0;
  for (size_t i = 1; i < xyz.size(); ++i) {
    const double az = std::atan2(xyz[i].y(), xyz[i].x());
    const double d = az - prev;
    if (d > M_PI) turns -= 2 * M_PI;
    if (d < -M_PI) turns += 2 * M_PI;
    prev = az;
    // the running extremum removes the back-steps between lasers of one firing
    ext = rate < 0 ? std::min(ext, az + turns) : std::max(ext, az + turns);
    out[i] = (ext - az0) / rate;
  }
  return out;
}

// ------------------------------------------------------------------ deskew

Motion::Motion(double t_ref, double t0, double t1, const Gyro& gyro, const Vector3d& v_b, double dt) {
  const double lo = std::min(t0, t_ref), hi = std::max(t1, t_ref);
  const int k0 = static_cast<int>(std::floor((lo - t_ref) / dt)) - 1;
  const int k1 = static_cast<int>(std::ceil((hi - t_ref) / dt)) + 1;
  const int n = k1 - k0 + 1, i0 = -k0;
  grid_.resize(n);
  R_.resize(n);
  p_.resize(n);
  Points w(n);
  size_t j = 0;
  for (int i = 0; i < n; ++i) {
    const double t = grid_[i] = t_ref + dt * (k0 + i);
    while (j < gyro.t.size() && gyro.t[j] < t) ++j;       // gyro.t[j-1] < t <= gyro.t[j]
    if (j == 0) {
      w[i] = gyro.w.front();
    } else if (j == gyro.t.size()) {
      w[i] = gyro.w.back();
    } else {
      const double a = (t - gyro.t[j - 1]) / (gyro.t[j] - gyro.t[j - 1]);
      w[i] = gyro.w[j - 1] + a * (gyro.w[j] - gyro.w[j - 1]);
    }
  }
  R_[i0].setIdentity();
  p_[i0].setZero();
  for (int i = i0 + 1; i < n; ++i) {
    const double h = grid_[i] - grid_[i - 1];
    const Matrix3d Rm = R_[i - 1] * so3::exp(0.5 * h * w[i - 1]);
    R_[i] = R_[i - 1] * so3::exp(h * 0.5 * (w[i - 1] + w[i]));
    p_[i] = p_[i - 1] + h * (Rm * v_b);
  }
  for (int i = i0 - 1; i >= 0; --i) {
    const double h = grid_[i + 1] - grid_[i];
    const Matrix3d Rm = R_[i + 1] * so3::exp(-0.5 * h * w[i + 1]);
    R_[i] = R_[i + 1] * so3::exp(-h * 0.5 * (w[i] + w[i + 1]));
    p_[i] = p_[i + 1] - h * (Rm * v_b);
  }
}

size_t Motion::node(double t, double* a) const {
  const auto it = std::lower_bound(grid_.begin(), grid_.end(), t);
  const long k = static_cast<long>(it - grid_.begin()) - 1;
  const size_t i = std::clamp<long>(k, 0, static_cast<long>(grid_.size()) - 2);
  *a = (t - grid_[i]) / (grid_[i + 1] - grid_[i]);
  return i;
}

void Motion::at(double t, Matrix3d* R, Vector3d* p) const {
  double a;
  const size_t i = node(t, &a);
  *p = (1 - a) * p_[i] + a * p_[i + 1];
  *R = R_[i] * so3::exp(a * so3::log(R_[i].transpose() * R_[i + 1]));
}

Vector3d Motion::apply(const Vector3d& x, double t) const {
  double a;
  const size_t i = node(t, &a);
  return (1 - a) * (R_[i] * x + p_[i]) + a * (R_[i + 1] * x + p_[i + 1]);
}

// ------------------------------------------------------------------ voxel grid, KD-tree

Points voxelDownsample(const Points& xyz, double size) {
  if (size <= 0 || xyz.empty()) return xyz;
  using Key = Eigen::Matrix<int64_t, 3, 1>;
  std::vector<Key> k(xyz.size());
  Key lo = Key::Constant(std::numeric_limits<int64_t>::max()), hi = -lo;
  for (size_t i = 0; i < xyz.size(); ++i) {
    k[i] = (xyz[i] / size).array().floor().cast<int64_t>();
    lo = lo.cwiseMin(k[i]);
    hi = hi.cwiseMax(k[i]);
  }
  const int64_t nx = hi.x() - lo.x() + 1, ny = hi.y() - lo.y() + 1;
  std::vector<std::pair<int64_t, int>> order(xyz.size());
  for (size_t i = 0; i < xyz.size(); ++i) {
    const Key c = k[i] - lo;
    order[i] = {c.x() + nx * (c.y() + ny * c.z()), static_cast<int>(i)};
  }
  std::sort(order.begin(), order.end());
  Points out;
  for (size_t a = 0, b; a < order.size(); a = b) {
    Vector3d cen = Vector3d::Zero();
    for (b = a; b < order.size() && order[b].first == order[a].first; ++b) cen += xyz[order[b].second];
    cen /= static_cast<double>(b - a);
    double best = std::numeric_limits<double>::infinity();
    for (size_t i = a; i < b; ++i) best = std::min(best, (xyz[order[i].second] - cen).squaredNorm());
    // two points in a voxel are equally far from their mean: take the first in the file, not the
    // one that rounding favours
    size_t i = a;
    while ((xyz[order[i].second] - cen).squaredNorm() > best + 1e-9) ++i;
    out.push_back(xyz[order[i].second]);
  }
  return out;
}

KdTree::KdTree(const Points& xyz) : pts_(xyz), id_(xyz.size()) {
  std::iota(id_.begin(), id_.end(), 0);
  if (xyz.empty()) return;
  nodes_.reserve(xyz.size() / 4 + 1);
  build(0, static_cast<int>(xyz.size()));   // reorders id_ (pts_ still in input order)
  for (size_t i = 0; i < id_.size(); ++i) pts_[i] = xyz[id_[i]];
}

int KdTree::build(int begin, int end) {
  const int n = static_cast<int>(nodes_.size());
  nodes_.push_back({begin, end});
  if (end - begin <= 8) return n;
  Vector3d lo = pts_[id_[begin]], hi = lo;
  for (int i = begin + 1; i < end; ++i) {
    lo = lo.cwiseMin(pts_[id_[i]]);
    hi = hi.cwiseMax(pts_[id_[i]]);
  }
  int axis;
  (hi - lo).maxCoeff(&axis);
  const int mid = (begin + end) / 2;
  std::nth_element(id_.begin() + begin, id_.begin() + mid, id_.begin() + end,
                   [&](int a, int b) { return pts_[a][axis] < pts_[b][axis]; });
  nodes_[n].axis = axis;
  nodes_[n].split = pts_[id_[mid]][axis];
  build(begin, mid);
  const int right = build(mid, end);
  nodes_[n].right = right;
  return n;
}

// d2: squared distance from q to the node's cell, off: its per-axis parts. v(i, d2) sees every
// point closer than *r2 and may shrink *r2.
template <class Visit>
void KdTree::search(int n, const Vector3d& q, Vector3d* off, double d2, double* r2, Visit&& v) const {
  const Node& nd = nodes_[n];
  if (nd.right < 0) {
    for (int i = nd.begin; i < nd.end; ++i) {
      const double d = (pts_[i] - q).squaredNorm();
      if (d < *r2) v(i, d);
    }
    return;
  }
  const double s = q[nd.axis] - nd.split;
  search(s < 0 ? n + 1 : nd.right, q, off, d2, r2, v);
  const double old = (*off)[nd.axis], far = d2 - old * old + s * s;
  if (far < *r2) {
    (*off)[nd.axis] = s;
    search(s < 0 ? nd.right : n + 1, q, off, far, r2, v);
    (*off)[nd.axis] = old;
  }
}

int KdTree::nearest(const Vector3d& q, double r_max) const {
  if (nodes_.empty()) return -1;
  double r2 = r_max * r_max;
  int best = -1;
  Vector3d off = Vector3d::Zero();
  search(0, q, &off, 0.0, &r2, [&](int i, double d) {
    r2 = d;
    best = i;
  });
  return best < 0 ? -1 : id_[best];
}

bool KdTree::knn(const Vector3d& q, int k, double r_max, std::vector<int>* idx) const {
  if (nodes_.empty()) return false;
  double r2 = r_max * r_max;
  std::pair<double, int> h[32];   // sorted, nearest first
  k = std::min(k, 32);
  int n = 0;
  Vector3d off = Vector3d::Zero();
  search(0, q, &off, 0.0, &r2, [&](int i, double d) {
    int j = n < k ? n++ : k - 1;
    for (; j > 0 && h[j - 1].first > d; --j) h[j] = h[j - 1];
    h[j] = {d, i};
    if (n == k) r2 = h[k - 1].first;
  });
  if (n < k) return false;
  idx->resize(k);
  for (int i = 0; i < k; ++i) (*idx)[i] = id_[h[i].second];
  return true;
}

// ------------------------------------------------------------------ ICP

const Target::Plane* Target::plane(const Vector3d& q, double gate, const IcpOptions& o) {
  const int j = tree_.nearest(q, gate);
  if (j < 0) return nullptr;
  Plane& pl = planes_[j];
  if (!pl.done) {
    pl.done = true;
    if (tree_.knn(xyz_[j], o.k, o.nb_radius, &nb_)) {
      pl.c.setZero();
      for (int i : nb_) pl.c += xyz_[i];
      pl.c /= o.k;
      Matrix3d C = Matrix3d::Zero();
      for (int i : nb_) C += (xyz_[i] - pl.c) * (xyz_[i] - pl.c).transpose();
      C /= o.k;
      const Eigen::SelfAdjointEigenSolver<Matrix3d> es(C);
      pl.n = es.eigenvectors().col(0);
      double off = 0;
      for (int i : nb_) off = std::max(off, std::abs(pl.n.dot(xyz_[i] - pl.c)));
      pl.valid = off < o.plane_tol && es.eigenvalues()[1] > o.min_spread * es.eigenvalues()[2];
    }
  }
  return pl.valid ? &pl : nullptr;
}

namespace {

struct Normal {   // normal equations of the weighted point-to-plane residuals
  Matrix6d H = Matrix6d::Zero();
  Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
  double wrr = 0;
  int n = 0;
};

Normal linearize(Target* target, const Points& src, const Matrix3d& R, const Vector3d& t, double gate,
                 double c, const IcpOptions& o) {
  Normal s;
  for (const Vector3d& p : src) {
    const Vector3d q = R * p + t;
    const Target::Plane* pl = target->plane(q, gate, o);
    if (!pl) continue;
    const double r = pl->n.dot(q - pl->c);
    Eigen::Matrix<double, 6, 1> J;   // dr/dtheta = -n^T R [p]x = (p x R^T n)^T
    J << pl->n, p.cross(R.transpose() * pl->n);
    const double k = c * c / (c * c + r * r), w = k * k;   // Geman-McClure
    s.H.selfadjointView<Eigen::Lower>().rankUpdate(J, w);
    s.g += J * (w * r);
    s.wrr += w * r * r;
    ++s.n;
  }
  s.H = Matrix6d(s.H.selfadjointView<Eigen::Lower>());
  return s;
}

template <int N>
Eigen::Matrix<double, N, N> pinv(const Eigen::Matrix<double, N, N>& A) {   // symmetric
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> es(0.5 * (A + A.transpose()));
  Eigen::Matrix<double, N, 1> e = es.eigenvalues();
  const double tol = 1e-15 * e.cwiseAbs().maxCoeff();
  for (int i = 0; i < N; ++i) e[i] = std::abs(e[i]) > tol ? 1.0 / e[i] : 0.0;
  return es.eigenvectors() * e.asDiagonal() * es.eigenvectors().transpose();
}

}  // namespace

IcpResult registerScan(Target* target, const Points& src, const Matrix3d& R0, const Vector3d& t0,
                       const IcpOptions& o) {
  IcpResult res;
  res.R = R0;
  res.t = t0;
  for (int it = 1; it <= o.max_iter; ++it) {
    res.iterations = it;
    const double a = std::min(1.0, static_cast<double>(it - 1) / std::max(1, o.max_iter / 2));
    const double gate = o.gate_start + a * (o.gate_end - o.gate_start);
    const double c = o.kernel_c_start * std::pow(o.kernel_c / o.kernel_c_start, a);
    const Normal s = linearize(target, src, res.R, res.t, gate, c, o);
    if (s.n < 6) break;
    const Eigen::Matrix<double, 6, 1> dx = -(s.H + 1e-9 * Matrix6d::Identity()).ldlt().solve(s.g);
    res.t += dx.head<3>();
    res.R = (res.R * so3::exp(dx.tail<3>())).eval();
    if (a >= 1 && dx.head<3>().norm() < o.tol_dp && dx.tail<3>().norm() < o.tol_dth) {
      res.converged = true;
      break;
    }
  }
  const Normal s = linearize(target, src, res.R, res.t, o.gate_end, o.kernel_c, o);
  res.n_inlier = s.n;
  res.inlier_ratio = s.n / std::max(1.0, static_cast<double>(src.size()));
  res.sigma2 = s.wrr / std::max(s.n - 6, 1);
  const Matrix6d Hinv = pinv<6>(s.H);
  res.cov = res.sigma2 * Hinv;
  const Matrix3d It = pinv<3>(Hinv.topLeftCorner<3, 3>());
  res.info_t_eig = Eigen::SelfAdjointEigenSolver<Matrix3d>(It, Eigen::EigenvaluesOnly).eigenvalues();
  return res;
}

// ------------------------------------------------------------------ odometry

LidarOdometry::LidarOdometry(const OdomOptions& o, const Matrix3d& R0, const Vector3d& p0,
                             const Vector3d& v_b)
    : o_(o), R_(R0), p_(p0), v_b_(v_b), kf_R_(R0), kf_p_(p0) {}

namespace {
// The samples around [a, b] that locpy uses: two before a to two after b.
Gyro slice(const Gyro& g, double a, double b) {
  const auto at = [&](double t) { return std::lower_bound(g.t.begin(), g.t.end(), t) - g.t.begin(); };
  const long n = static_cast<long>(g.t.size());
  const long i = std::max<long>(at(a) - 2, 0), j = std::min<long>(at(b) + 2, n);
  return {{g.t.begin() + i, g.t.begin() + j}, {g.w.begin() + i, g.w.begin() + j}};
}
}  // namespace

OdomStep LidarOdometry::step(const Points& pts, const std::vector<double>& t, const Gyro& gyro) {
  OdomStep out;
  const auto [mn, mx] = std::minmax_element(t.begin(), t.end());
  const double t0 = *mn, t1 = *mx;
  Points src(pts.size());
  {
    const Motion m(t1, t0, t1, slice(gyro, t0, t1), v_b_);
    for (size_t i = 0; i < pts.size(); ++i) src[i] = m.apply(pts[i], t[i]);
  }
  src = voxelDownsample(src, o_.voxel);
  out.t = t1;
  if (!map_) {
    t_ = t1;
    addKeyframe(src);
    out.R = R_;
    out.p = p_;
    out.keyframe = true;
    return out;
  }

  const double dt = t1 - t_;
  Matrix3d Rm;
  Vector3d pm;
  Motion(t_, t_, t1, slice(gyro, t_, t1), v_b_).at(t1, &Rm, &pm);
  const Matrix3d Rp = R_ * Rm;
  const Vector3d pp = p_ + R_ * pm;
  const IcpResult res = registerScan(&*map_, src, Rp, pp, o_.icp);
  out.fallback = res.n_inlier < o_.min_inliers || (res.t - pp).norm() > o_.max_corr_t ||
                 so3::log(Rp.transpose() * res.R).norm() > o_.max_corr_r;
  out.R = out.fallback ? Rp : res.R;
  out.p = out.fallback ? pp : res.t;
  const Vector3d phi = so3::log(R_.transpose() * out.R);
  v_b_ = so3::exp(-0.5 * phi) * (R_.transpose() * (out.p - p_)) / dt;   // heading at mid-interval
  R_ = out.R;
  p_ = out.p;
  t_ = t1;
  out.keyframe = !out.fallback && ((p_ - kf_p_).norm() > o_.kf_dist ||
                                   so3::log(kf_R_.transpose() * R_).norm() > o_.kf_angle);
  if (out.keyframe) addKeyframe(src);
  out.icp = res;
  return out;
}

void LidarOdometry::addKeyframe(const Points& src) {
  Points w(src.size());
  for (size_t i = 0; i < src.size(); ++i) w[i] = R_ * src[i] + p_;
  kfs_.push_back(std::move(w));
  if (static_cast<int>(kfs_.size()) > o_.kf_max) kfs_.pop_front();
  kf_R_ = R_;
  kf_p_ = p_;
  Points all;
  for (const Points& k : kfs_) all.insert(all.end(), k.begin(), k.end());
  map_.emplace(voxelDownsample(all, o_.voxel));
}

}  // namespace loc_eskf::lidar
