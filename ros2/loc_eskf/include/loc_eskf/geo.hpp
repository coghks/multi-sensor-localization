// Geodetic helpers, port of locpy.preprocess.LocalENU and offline.normal_gravity.
#pragma once

#include <Eigen/Dense>

namespace loc_eskf {

// WGS84 Somigliana gravity with free-air correction [m/s^2].
double normalGravity(double lat_deg, double h = 0.0);

Eigen::Vector3d geodeticToEcef(double lat_deg, double lon_deg, double h);

// East-North-Up tangent frame at (lat0, lon0, ellipsoidal h0).
class LocalEnu {
 public:
  LocalEnu(double lat0_deg, double lon0_deg, double h0);
  Eigen::Vector3d toEnu(double lat_deg, double lon_deg, double h) const;

 private:
  Eigen::Vector3d o_;
  Eigen::Matrix3d R_enu_ecef_;
};

}  // namespace loc_eskf
