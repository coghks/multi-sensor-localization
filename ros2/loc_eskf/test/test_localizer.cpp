// Localizer (online pipeline) against Python offline.run on the same synthetic drive
// (scripts/tools/make_golden.py -> test/golden/localizer.csv).
#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "loc_eskf/geo.hpp"
#include "loc_eskf/localizer.hpp"
#include "loc_eskf/so3.hpp"

using namespace loc_eskf;

namespace {

struct Row {
  std::string kind;
  std::vector<double> v;
  std::vector<std::string> kv;
};

struct Golden {
  LocalizerConfig cfg;
  double t0 = 0;
  NominalState x0;
  std::vector<Row> imu, gnss, lidar, log, gres, lres;
};

Golden load(const std::string& name = "localizer.csv") {
  std::ifstream in(std::string(LOC_ESKF_TEST_DATA) + "/" + name);
  EXPECT_TRUE(in.good()) << name << " missing: run scripts/tools/make_golden.py";
  Golden g;
  std::string line;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    Row r;
    std::getline(ss, r.kind, ',');
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (r.kind == "cfg")
        r.kv.push_back(tok);
      else
        r.v.push_back(std::stod(tok));
    }
    if (r.kind == "cfg") {
      std::map<std::string, double> m;
      for (const auto& s : r.kv) m[s.substr(0, s.find('='))] = std::stod(s.substr(s.find('=') + 1));
      LocalizerConfig& c = g.cfg;
      c.lag = m.at("lag");
      c.gate = m.at("gate");
      c.noise = {m.at("acc_n"), m.at("gyr_n"), m.at("acc_w"), m.at("gyr_w")};
      c.static_init = m.at("static_init");
      c.sigma_h_min = m.at("sigma_h_min");
      c.sigma_v_min = m.at("sigma_v_min");
      c.max_reject = static_cast<int>(m.at("max_reject"));
      c.nhc_sigma = m.at("nhc_sigma");
      c.nhc_min_speed = m.at("nhc_min_speed");
      c.nhc_hz = m.at("nhc_hz");
      c.zupt_sigma = m.at("zupt_sigma");
      c.zupt_max_speed = m.at("zupt_max_speed");
      c.zaru_sigma = m.at("zaru_sigma");
      c.static_gyro_thr = m.at("static_gyro_thr");
      c.static_acc_std_thr = m.at("static_acc_std_thr");
      c.static_window = static_cast<int>(m.at("static_window"));
      c.log_hz = m.at("log_hz");
      c.gravity = m.at("gravity");
      if (m.count("lo_interval")) {   // localizer_lidar.csv
        c.use_lidar = true;
        c.gnss_scale = m.at("gnss_scale");
        c.nhc_yaw = m.at("nhc_yaw");
        c.lo_interval = m.at("lo_interval");
        c.lo_sigma_p = m.at("lo_sigma_p");
        c.lo_sigma_p_rel = m.at("lo_sigma_p_rel");
        c.lo_sigma_th = m.at("lo_sigma_th");
        c.lo_gate = m.at("lo_gate");
        c.lo_min_ratio = m.at("lo_min_ratio");
        c.lo_sigma_degenerate = m.at("lo_sigma_degenerate");
        c.max_reject_lo = static_cast<int>(m.at("max_reject_lo"));
        c.lo_reject_inflate = m.at("lo_reject_inflate") != 0;
        c.gnss_jump_gate = m.at("gnss_jump_gate") != 0;
      }
    } else if (r.kind == "lever") {
      g.cfg.lever = Vector3d(r.v[0], r.v[1], r.v[2]);
    } else if (r.kind == "P0") {
      for (int i = 0; i < 6; ++i) g.cfg.P0_sigma[i] = r.v[i];
    } else if (r.kind == "init") {
      g.t0 = r.v[0];
      const double* s = &r.v[1];
      g.x0.p = Vector3d(s[0], s[1], s[2]);
      g.x0.v = Vector3d(s[3], s[4], s[5]);
      g.x0.q = Vector4d(s[6], s[7], s[8], s[9]);
      g.x0.ba = Vector3d(s[10], s[11], s[12]);
      g.x0.bg = Vector3d(s[13], s[14], s[15]);
    } else if (r.kind == "imu") {
      g.imu.push_back(r);
    } else if (r.kind == "gnss") {
      g.gnss.push_back(r);
    } else if (r.kind == "log") {
      g.log.push_back(r);
    } else if (r.kind == "lidar") {
      g.lidar.push_back(r);
    } else if (r.kind == "lres") {
      g.lres.push_back(r);
    } else if (r.kind == "gres") {
      g.gres.push_back(r);
    }
  }
  return g;
}

struct Snapshot {
  double t;
  NominalState x;
  Vector15d sig;
  Mode mode;
};

struct Result {
  std::vector<Snapshot> log;
  std::vector<GnssRecord> gnss;
  std::vector<LidarRecord> lidar;
  LocalizerStats stats;
};

Vector3d v3(const std::vector<double>& v, int i) { return Vector3d(v[i], v[i + 1], v[i + 2]); }

// Feed messages in arrival order: IMU arrives on time, GNSS `gnss_delay` s late; the node's
// timer calls process(now) every `tick` s. LiDAR poses `lidar_delay` s late.
Result replay(const Golden& g, double gnss_delay, double tick, double lidar_delay = 0.0) {
  Localizer loc(g.cfg);
  Result res;
  loc.on_log = [&](double t) {
    res.log.push_back({t, loc.filter().x(), loc.filter().P().diagonal().cwiseSqrt(), loc.mode()});
  };
  loc.on_gnss = [&](const GnssRecord& r) { res.gnss.push_back(r); };
  loc.on_lidar = [&](const LidarRecord& r) { res.lidar.push_back(r); };
  loc.initialize(g.t0, g.x0);
  size_t gi = 0, li = 0;
  auto pushLidar = [&](const std::vector<double>& v) {
    Matrix3d R;
    for (int i = 0; i < 9; ++i) R(i / 3, i % 3) = v[4 + i];
    loc.pushLidar(v[0], v3(v, 1), R, v[13] != 0, v[14]);
  };
  double next_tick = g.imu.front().v[0];
  for (const Row& s : g.imu) {
    const double now = s.v[0];
    while (gi < g.gnss.size() && g.gnss[gi].v[0] + gnss_delay <= now) {
      loc.pushGnss(g.gnss[gi].v[0], v3(g.gnss[gi].v, 1), v3(g.gnss[gi].v, 4));
      ++gi;
    }
    for (; li < g.lidar.size() && g.lidar[li].v[0] + lidar_delay <= now; ++li) pushLidar(g.lidar[li].v);
    loc.pushImu(now, v3(s.v, 1), v3(s.v, 4));
    if (now >= next_tick) {
      loc.process(now);
      next_tick += tick;
    }
  }
  for (; gi < g.gnss.size(); ++gi)
    loc.pushGnss(g.gnss[gi].v[0], v3(g.gnss[gi].v, 1), v3(g.gnss[gi].v, 4));
  for (; li < g.lidar.size(); ++li) pushLidar(g.lidar[li].v);
  loc.process(1e300);
  res.stats = loc.stats();
  return res;
}

void expectMatchesPython(const Golden& g, const Result& r, double tol) {
  ASSERT_EQ(r.log.size(), g.log.size());
  double worst = 0;
  for (size_t k = 0; k < g.log.size(); ++k) {
    const std::vector<double>& e = g.log[k].v;
    ASSERT_EQ(r.log[k].t, e[0]) << "log instant " << k;
    Matrix3d Re;
    for (int i = 0; i < 9; ++i) Re(i / 3, i % 3) = e[7 + i];
    const NominalState& x = r.log[k].x;
    Vector15d sig;
    for (int i = 0; i < 15; ++i) sig[i] = e[16 + i];
    const double d = std::max({(x.p - v3(e, 1)).norm(), (x.v - v3(e, 4)).norm(),
                               so3::log(Re.transpose() * x.R()).norm(),
                               (x.ba - v3(e, 31)).norm(), (x.bg - v3(e, 34)).norm(),
                               ((r.log[k].sig - sig).array() / sig.array()).abs().maxCoeff()});
    worst = std::max(worst, d);
    if (e.size() > 37) {
      EXPECT_EQ(static_cast<int>(r.log[k].mode), static_cast<int>(e[37])) << "at t = " << e[0] - g.t0;
    }
    ASSERT_LT(d, tol) << "diverged from Python at t = " << e[0] - g.t0 << " s after start";
  }
  ASSERT_EQ(r.gnss.size(), g.gres.size());
  for (size_t k = 0; k < g.gres.size(); ++k) {
    EXPECT_EQ(r.gnss[k].t, g.gres[k].v[0]);
    EXPECT_NEAR(r.gnss[k].nis, g.gres[k].v[1], 1e-6 * std::max(1.0, g.gres[k].v[1]));
    EXPECT_EQ(r.gnss[k].used, g.gres[k].v[2] != 0.0);
  }
  ASSERT_EQ(r.lidar.size(), g.lres.size());
  for (size_t k = 0; k < g.lres.size(); ++k) {
    const std::vector<double>& e = g.lres[k].v;
    EXPECT_EQ(r.lidar[k].t, e[0]);
    EXPECT_NEAR(r.lidar[k].nis, e[1], 1e-6 * std::max(1.0, e[1]));
    EXPECT_EQ(r.lidar[k].used, e[2] != 0.0);
    EXPECT_EQ(r.lidar[k].weak, e[3] != 0.0);
  }
  std::cout << "[localizer] " << g.log.size() << " log rows, worst diff " << worst << ", fixes used "
            << r.stats.gnss_used << " rejected " << r.stats.gnss_rejected << " re-acquired "
            << r.stats.gnss_reacquired << ", zupt " << r.stats.zupt << " nhc " << r.stats.nhc
            << ", lidar used " << r.stats.lidar_used << " rejected " << r.stats.lidar_rejected
            << " weak " << r.stats.lidar_weak << ", gnss jumps " << r.stats.gnss_jump
            << std::endl;
}

}  // namespace

TEST(Localizer, BatchMatchesOfflineRun) {
  const Golden g = load();
  const Result r = replay(g, 0.0, 1e9);   // everything first, one process() at the end
  expectMatchesPython(g, r, 1e-8);
  EXPECT_GT(r.stats.gnss_reacquired, 0);
  EXPECT_GT(r.stats.gnss_rejected, r.stats.gnss_reacquired);
  EXPECT_GT(r.stats.zupt, 0);
  EXPECT_GT(r.stats.nhc, 0);
}

TEST(Localizer, StreamingWithinLagIsIdentical) {
  // GNSS 0.2 s late (< lag 0.25 s), 50 Hz timer: same answer as offline.
  const Golden g = load();
  const Result r = replay(g, 0.2, 0.02);
  expectMatchesPython(g, r, 1e-8);
  EXPECT_EQ(r.stats.gnss_dropped_late, 0);
}

TEST(Localizer, FixesLaterThanLagAreDropped) {
  const Golden g = load();
  const Result r = replay(g, 0.4, 0.02);
  // every fix is used, rejected or dropped, except the last one: it arrives after the
  // last IMU sample and is still queued at the end
  EXPECT_EQ(r.stats.gnss_dropped_late, static_cast<int>(g.gnss.size()) - 1 - r.stats.gnss_used -
                                           r.stats.gnss_rejected);
  EXPECT_GT(r.stats.gnss_dropped_late, 30);
}

TEST(Localizer, LidarAndFaultHandlingMatchOfflineRun) {
  const Golden g = load("localizer_lidar.csv");
  ASSERT_TRUE(g.cfg.use_lidar);
  Result r = replay(g, 0.0, 1e9);
  expectMatchesPython(g, r, 1e-8);
  EXPECT_GT(r.stats.gnss_jump, 0);
  EXPECT_GT(r.stats.gnss_reacquired, 0);
  EXPECT_GT(r.stats.lidar_weak, 0);
  EXPECT_GT(r.stats.lidar_rejected, 0);
  r = replay(g, 0.15, 0.02, 0.2);   // streaming, both later than the IMU but within the lag
  expectMatchesPython(g, r, 1e-8);
  EXPECT_EQ(r.stats.lidar_dropped_late, 0);
}

TEST(Localizer, LateLidarIsDroppedNotFatal) {
  const Golden g = load("localizer_lidar.csv");
  const Result r = replay(g, 0.0, 0.02, 0.4);
  EXPECT_EQ(r.stats.lidar_used, 0);
  EXPECT_GT(r.stats.lidar_dropped_late, 900);
  for (const Snapshot& s : r.log) ASSERT_TRUE(s.x.p.allFinite());
}

TEST(Localizer, PredictedReachesNewestImu) {
  const Golden g = load();
  Localizer loc(g.cfg);
  loc.initialize(g.t0, g.x0);
  double now = 0;
  for (const Row& s : g.imu) {
    now = s.v[0];
    loc.pushImu(now, v3(s.v, 1), v3(s.v, 4));
    if (now > g.t0 + 6.0) break;
  }
  loc.process(now);
  double t = 0;
  loc.predicted(&t);
  EXPECT_EQ(t, now);
  EXPECT_NEAR(now - loc.time(), g.cfg.lag, 0.011);
}

TEST(Localizer, AutoStaticWindowFromImuRate) {
  for (double hz : {100.0, 400.0}) {
    LocalizerConfig c;   // static_window = 0 -> auto
    Localizer loc(c);
    for (int k = 0; k < 300; ++k)
      loc.pushImu(1e5 + k / hz + (k % 3 - 1) * 1e-6, Vector3d::Zero(), Vector3d(0, 0, 9.8));
    EXPECT_EQ(loc.staticWindow(), static_cast<int>(hz));
  }
}

TEST(Geo, GravityAndEnu) {
  EXPECT_NEAR(normalGravity(22.3), 9.7876, 1e-3);
  const LocalEnu enu(22.3, 114.18, 10.0);
  EXPECT_LT(enu.toEnu(22.3, 114.18, 10.0).norm(), 1e-9);
  const Vector3d p = enu.toEnu(22.3 + 1e-4, 114.18 + 1e-4, 12.0);
  EXPECT_NEAR(p.y(), 11.07, 0.05);   // 1e-4 deg latitude ~ 11.07 m
  EXPECT_NEAR(p.x(), 10.30, 0.05);   // times cos(22.3 deg)
  EXPECT_NEAR(p.z(), 2.0, 0.01);
}
