#include "loc_eskf/geo.hpp"

#include <cmath>

namespace loc_eskf {

namespace {
constexpr double kA = 6378137.0;
constexpr double kE2 = 6.69437999014e-3;
constexpr double kDeg = M_PI / 180.0;
}  // namespace

double normalGravity(double lat_deg, double h) {
  const double s2 = std::pow(std::sin(lat_deg * kDeg), 2);
  const double g0 = 9.7803253359 * (1 + 0.00193185265241 * s2) / std::sqrt(1 - 0.00669437999013 * s2);
  return g0 - 3.086e-6 * h;
}

Eigen::Vector3d geodeticToEcef(double lat_deg, double lon_deg, double h) {
  const double lat = lat_deg * kDeg, lon = lon_deg * kDeg;
  const double N = kA / std::sqrt(1 - kE2 * std::sin(lat) * std::sin(lat));
  return {(N + h) * std::cos(lat) * std::cos(lon), (N + h) * std::cos(lat) * std::sin(lon),
          (N * (1 - kE2) + h) * std::sin(lat)};
}

LocalEnu::LocalEnu(double lat0, double lon0, double h0) : o_(geodeticToEcef(lat0, lon0, h0)) {
  const double la = lat0 * kDeg, lo = lon0 * kDeg;
  R_enu_ecef_ << -std::sin(lo), std::cos(lo), 0,
      -std::sin(la) * std::cos(lo), -std::sin(la) * std::sin(lo), std::cos(la),
      std::cos(la) * std::cos(lo), std::cos(la) * std::sin(lo), std::sin(la);
}

Eigen::Vector3d LocalEnu::toEnu(double lat, double lon, double h) const {
  return R_enu_ecef_ * (geodeticToEcef(lat, lon, h) - o_);
}

}  // namespace loc_eskf
