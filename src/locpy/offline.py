"""Run the 15-state ESKF offline on a converted UrbanNav bag and compare with ground truth.

Inputs (converter output, scripts/convert/urbannav_to_rosbag2.py):
  /imu/data   imu_link (RFU), host clock      -> base_link (FLU) by preprocess.imu_to_base
  /gnss/fix   NavSatFix, host clock           -> LocalENU at the ground-truth map origin
  ground_truth.csv  t_host, e n u, ve vn vu (ENU), roll/pitch/azimuth of span_link (RFU)

Offline = every message is available, so they are processed in stamp order (what the
fixed-lag synchronizer, sync.py, produces online when no message is later than L).
A GNSS fix between two IMU samples splits that interval: IMU is interpolated at the fix.

The data part (load_bag) needs rosbags; the rest is plain numpy so it is tested on
synthetic inputs (tests/test_eskf_offline.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import eskf, so3
from .frames import FrameGraph
from .preprocess import LocalENU, imu_to_base

CHI2_3_999 = 16.27          # 99.9 % of chi2 with 3 dof (GNSS position NIS gate)
CHI2_6_999 = 22.46          # same with 6 dof (LiDAR relative pose)


def normal_gravity(lat_deg: float, h: float = 0.0) -> float:
    """WGS84 Somigliana gravity with free-air correction [m/s^2]."""
    s2 = np.sin(np.radians(lat_deg)) ** 2
    g0 = 9.7803253359 * (1 + 0.00193185265241 * s2) / np.sqrt(1 - 0.00669437999013 * s2)
    return float(g0 - 3.086e-6 * h)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def span_attitude(roll_deg, pitch_deg, azimuth_deg) -> np.ndarray:
    """R_enu_span for the SPAN RFU body, same formula as the converter (NovAtel Z-X-Y)."""
    return rot_z(-np.radians(azimuth_deg)) @ rot_x(np.radians(pitch_deg)) @ rot_y(np.radians(roll_deg))


def yaw_of(R) -> float:
    """Heading of base_link x (forward) in ENU, CCW from east [rad]."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Inputs:
    """Everything in base_link / ENU, times in seconds (host clock)."""
    imu_t: np.ndarray          # (N,)
    w: np.ndarray              # (N, 3) gyro, base_link
    f: np.ndarray              # (N, 3) specific force, base_link
    gnss_t: np.ndarray         # (M,)
    gnss_p: np.ndarray         # (M, 3) antenna position, ENU
    gnss_cov: np.ndarray       # (M, 3) ENU variances from NavSatFix (0 = unknown)
    gt_t: np.ndarray           # (K,)
    gt_p: np.ndarray           # (K, 3) ENU
    gt_v: np.ndarray           # (K, 3)
    gt_R: np.ndarray           # (K, 3, 3) R_enu_base
    lever: np.ndarray = field(default_factory=lambda: np.zeros(3))   # antenna in base_link
    g: float = 9.79
    origin: tuple = (0.0, 0.0, 0.0)


@dataclass
class LidarOdom:
    """LiDAR odometry poses of base_link in its own world, host clock."""
    t: np.ndarray              # (N,)
    p: np.ndarray              # (N, 3)
    R: np.ndarray              # (N, 3, 3)
    ok: np.ndarray             # (N,) False: ICP fell back to its prior
    ratio: np.ndarray | None = None   # (N,) smallest / largest eigenvalue of the ICP translation info


def load_lidar_odom(csv, config) -> LidarOdom:
    """CSV of lidar_odom.py. Its poses use the nominal LiDAR extrinsic, so its body axes are turned
    by the mounting yaw R_imu_lidar = Rz(lidar_imu_yaw_deg) (S4): R_base = R_csv Rz(yaw)^T."""
    d = np.genfromtxt(csv, delimiter=",", names=True)
    if "qx" not in d.dtype.names:
        raise ValueError(f"{csv} has no qx..qw: rerun lidar_odom.py --csv with the current code")
    X = rot_z(np.radians(float(config.get("lidar_imu_yaw_deg", 0.0))))
    q = np.stack([d[c] for c in ("qx", "qy", "qz", "qw")], 1)
    return LidarOdom(t=d["t_host"], p=np.stack([d[c] for c in "enu"], 1),
                     R=np.array([so3.quat_to_R(a) @ X.T for a in q]), ok=d["fallback"] == 0,
                     ratio=np.nan_to_num(d["eig_ratio"], nan=1.0))


def gt_to_base(gt, R_span_base: np.ndarray):
    """ground_truth.csv rows (pandas DataFrame or dict of arrays) -> t, p, v, R_enu_base."""
    t = np.asarray(gt["t_host"], float)
    p = np.stack([np.asarray(gt[c], float) for c in ("e", "n", "u")], 1)
    v = np.stack([np.asarray(gt[c], float) for c in ("ve", "vn", "vu")], 1)
    R = np.array([span_attitude(r, pi, az) @ R_span_base for r, pi, az in
                  zip(np.asarray(gt["roll_deg"], float), np.asarray(gt["pitch_deg"], float),
                      np.asarray(gt["azimuth_deg"], float))])
    return t, p, v, R


def load_bag(bag_dir, config) -> Inputs:
    """Read a converted bag directory (+ ground_truth.csv) into Inputs."""
    import pandas as pd
    from rosbags.highlevel import AnyReader

    bag = Path(bag_dir).expanduser()
    fg = FrameGraph.from_config(config)
    R_bi = fg.lookup("base_link", "imu_link")[:3, :3]
    lever = fg.lookup("base_link", "gnss_link")[:3, 3]
    R_span_base = fg.lookup("span_link", "base_link")[:3, :3]
    gt = pd.read_csv(bag / "ground_truth.csv")

    def sec(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    it, gy, ac, fx = [], [], [], []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic in ("/imu/data", "/gnss/fix")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/imu/data":
                it.append(sec(m.header))
                gy.append((m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
                ac.append((m.linear_acceleration.x, m.linear_acceleration.y,
                           m.linear_acceleration.z))
            else:
                cv = np.asarray(m.position_covariance, float)
                fx.append((sec(m.header), m.latitude, m.longitude, m.altitude,
                           cv[0], cv[4], cv[8]))
    it = np.array(it)
    order = np.argsort(it, kind="stable")
    w, f = imu_to_base(R_bi, np.array(gy)[order], np.array(ac)[order])
    fx = np.array(fx)
    fx = fx[np.argsort(fx[:, 0], kind="stable")]
    origin = (float(gt["lat"].iloc[0]), float(gt["lon"].iloc[0]), float(gt["alt_ell"].iloc[0]))
    enu = LocalENU(*origin)
    gt_t, gt_p, gt_v, gt_R = gt_to_base(gt, R_span_base)
    return Inputs(imu_t=it[order], w=w, f=f, gnss_t=fx[:, 0],
                  gnss_p=enu.to_enu(fx[:, 1], fx[:, 2], fx[:, 3]), gnss_cov=fx[:, 4:7],
                  gt_t=gt_t, gt_p=gt_p, gt_v=gt_v, gt_R=gt_R, lever=lever,
                  g=normal_gravity(origin[0], origin[2]), origin=origin)


@dataclass
class Options:
    start: float = 0.0              # seconds after the first GT epoch
    duration: float = 0.0           # 0 = to the end
    static_init: float = 0.0        # seconds of standstill at start used for the gyro bias
    sigma_h_min: float = 2.0        # floor on GNSS horizontal sigma [m]
    sigma_v_min: float = 10.0       # floor on GNSS vertical sigma [m] (u-blox height is poor)
    gnss_scale: float = 1.0         # multiplies the GNSS sigmas: errors that stay the same for
                                    # n epochs carry the information of one, not of n
    gate: float = CHI2_3_999        # NIS gate, 0 = off
    max_reject: int = 5             # after this many consecutive rejections, accept the next
                                    # fix ungated (the filter, not GNSS, is probably wrong)
    noise: eskf.NoiseParams = field(default_factory=lambda: eskf.NoiseParams(
        acc_n=0.05, gyr_n=3e-3, acc_w=1e-3, gyr_w=1e-4))
    P0_sigma: tuple = (1.0, 0.3, 1.0, 5.0, 0.1, 0.01)   # p, v, roll/pitch deg, yaw deg, ba, bg
    log_hz: float = 10.0
    nhc_sigma: float = 0.0          # NHC pseudo-measurement sigma [m/s], 0 = off
    nhc_yaw: float = 0.0            # direction of straight driving in base_link [rad]
    nhc_hz: float = 10.0
    nhc_min_speed: float = 2.0      # NHC only above this speed: at low speed the velocity
                                    # direction is noise and NHC would yank yaw toward it
    outage: tuple | None = None     # (a, b) s after first GT: drop GNSS there (drift test)
    zupt_sigma: float = 0.0         # ZUPT sigma [m/s] while detect_static() says still, 0 = off
    zupt_max_speed: float = 1.0     # and only if the filter itself thinks it is slow:
                                    # smooth cruising can look still to the IMU detector
    zaru_sigma: float = 5e-3        # with ZUPT: gyro bias = mean gyro while still (0 = off)
    lo_interval: float = 1.0        # LiDAR odometry: one relative pose per this many seconds
    lo_sigma_p: float = 0.02        # its translation sigma: this [m] ...
    lo_sigma_p_rel: float = 0.003   # ... plus this share of the distance (root sum of squares)
    lo_sigma_th: float = 0.05       # its rotation sigma [deg]
    lo_gate: float = CHI2_6_999     # NIS gate, 0 = off
    # fault handling (B4), all off by default
    lo_min_ratio: float = 0.0       # below this eigenvalue ratio the motion along the road is not
                                    # measured: its sigma becomes lo_sigma_degenerate
    lo_sigma_degenerate: float = 10.0        # [m] per interval
    max_reject_lo: int = 0          # replaces max_reject as long as nothing but GNSS itself changed
                                    # since the last accepted fix: fixes kept coming and every LiDAR
                                    # update was accepted and well conditioned. Then the fixes are
                                    # wrong, not the filter (0 = off)
    lo_reject_inflate: bool = False # a rejected LiDAR motion disagrees with the filter by d [m]: one of
                                    # them is wrong by that much, so the position gets d^2 added
    gnss_jump_gate: bool = False    # under the same condition: reject a fix whose innovation is
                                    # suddenly larger than the median of the last 10, by 4 unscaled
                                    # sigmas. A large gnss_scale widens the NIS gate to tens of
                                    # metres; the slow part of the GNSS error does not jump.
                                    # Larger, not just different: GNSS that jumps back from a slow
                                    # error also changes, and those fixes are the good ones.
    static_gyro_thr: float = 0.01
    static_acc_std_thr: float = 0.08


def detect_static(t, w, f, win: float = 1.0, gyro_thr: float = 0.01,
                  acc_std_thr: float = 0.08, return_mean: bool = False):
    """Standstill from IMU alone (causal, trailing window of `win` s):
    |mean w| < gyro_thr [rad/s] (no turning; gyro bias ~1-3 mrad/s stays below) and
    std(|f|) < acc_std_thr [m/s^2] (no road vibration / speed change).
    Thresholds depend on the IMU and car: check the printed intervals against GT stops."""
    import pandas as pd
    n = max(2, int(round(win / np.median(np.diff(t)))))
    wm = pd.DataFrame(w).rolling(n, min_periods=n).mean().to_numpy()
    fs = pd.Series(np.linalg.norm(f, axis=1)).rolling(n, min_periods=n).std().to_numpy()
    still = (np.linalg.norm(wm, axis=1) < gyro_thr) & (fs < acc_std_thr)
    return (still, wm) if return_mean else still


def static_features(t, w, f, win: float = 1.0):
    """The two detector features per IMU sample: |mean w| [rad/s], std|f| [m/s^2]."""
    import pandas as pd
    n = max(2, int(round(win / np.median(np.diff(t)))))
    wm = pd.DataFrame(w).rolling(n, min_periods=n).mean().to_numpy()
    fs = pd.Series(np.linalg.norm(f, axis=1)).rolling(n, min_periods=n).std().to_numpy()
    return np.linalg.norm(wm, axis=1), fs


def intervals(t, mask, min_len: float = 2.0):
    """[(t_start, t_end)] of True runs at least min_len s long."""
    m = np.r_[False, mask, False].astype(int)
    e = np.flatnonzero(np.diff(m))
    out = [(t[a], t[b - 1]) for a, b in zip(e[::2], e[1::2])]
    return [(a, b) for a, b in out if b - a >= min_len]


def interp_rows(t, ts, ys):
    return np.stack([np.interp(t, ts, ys[:, j]) for j in range(ys.shape[1])], -1)


def gt_state_at(inp: Inputs, t: float) -> eskf.NominalState:
    k = int(np.clip(np.searchsorted(inp.gt_t, t), 1, len(inp.gt_t) - 1))
    a = (t - inp.gt_t[k - 1]) / (inp.gt_t[k] - inp.gt_t[k - 1])
    R = inp.gt_R[k - 1] @ so3.exp(a * so3.log(inp.gt_R[k - 1].T @ inp.gt_R[k]))
    return eskf.NominalState(p=interp_rows(t, inp.gt_t, inp.gt_p),
                             v=interp_rows(t, inp.gt_t, inp.gt_v), q=so3.R_to_quat(R))


def gnss_R(cov, o: Options) -> np.ndarray:
    return o.gnss_scale ** 2 * np.diag([max(cov[0], o.sigma_h_min ** 2), max(cov[1], o.sigma_h_min ** 2),
                                        max(cov[2], o.sigma_v_min ** 2)])


MODES = ("GNSS + LiDAR", "GNSS only", "LiDAR only", "dead reckoning")     # out["mode"] of run()


def smooth_output(t, p, v, rate: float = 1.0, tau: float = 10.0) -> np.ndarray:
    """Position without steps (causal): what a controller should follow. The filter may correct
    itself by metres in one update; here that correction is hidden in an offset, which then goes to
    zero at `rate` [m/s], or offset / tau when it is large. The filter itself is not touched.
    (ROS: the same split as the continuous odom frame and the correcting map frame.)"""
    out, off = np.empty_like(p), np.zeros(3)
    out[0] = p[0]
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        off = off - (p[k] - p[k - 1] - 0.5 * (v[k] + v[k - 1]) * dt)
        n = np.linalg.norm(off)
        if n > 0:
            off = off * max(0.0, 1.0 - max(rate, n / tau) * dt / n)
        out[k] = p[k] + off
    return out


def lo_epochs(lo: LidarOdom, t0: float, interval: float) -> np.ndarray:
    """Scan indices about `interval` seconds apart, first one after t0."""
    out, nxt = [], t0
    for i, t in enumerate(lo.t):
        if t > t0 and t >= nxt - 0.02:
            out.append(i)
            nxt = t + interval
    return np.array(out, int)


def run(inp: Inputs, o: Options | None = None, lo: LidarOdom | None = None) -> dict:
    """Initialise from ground truth at start, then predict / update to the end: GNSS, NHC / ZUPT
    as set in the options, and with `lo` the motion between LiDAR odometry poses (B3)."""
    o = o or Options()
    t0 = inp.gt_t[0] + o.start
    t_end = inp.imu_t[-1] if o.duration <= 0 else t0 + o.duration
    k0 = int(np.searchsorted(inp.imu_t, t0))
    t0 = inp.imu_t[k0]
    x0 = gt_state_at(inp, t0)
    if o.static_init > 0:
        m = (inp.imu_t >= t0) & (inp.imu_t < t0 + o.static_init)
        x0.bg = inp.w[m].mean(0)
    sp, sv, srp, sy, sba, sbg = o.P0_sigma
    s = np.r_[[sp] * 3, [sv] * 3, np.radians([srp, srp, sy]), [sba] * 3, [sbg] * 3]
    f = eskf.ESKF(x0, np.diag(s ** 2), o.noise, g=inp.g, lever_arm=inp.lever)

    gi = int(np.searchsorted(inp.gnss_t, t0, side="right"))
    ls = lo_epochs(lo, t0, o.lo_interval) if lo is not None else np.zeros(0, int)
    # measurements in time order: (time, 0 = GNSS / 1 = LiDAR, index)
    ev = sorted([(inp.gnss_t[i], 0, i) for i in range(gi, len(inp.gnss_t))]
                + [(lo.t[i], 1, i) for i in ls])
    ei, last_lo = 0, -1
    log_dt = 1.0 / o.log_hz
    next_log = t0
    next_nhc = t0
    if o.zupt_sigma > 0:
        static, w_mean = detect_static(inp.imu_t, inp.w, inp.f, gyro_thr=o.static_gyro_thr,
                                       acc_std_thr=o.static_acc_std_thr, return_mean=True)
    else:
        static, w_mean = np.zeros(len(inp.imu_t), bool), None
    n_reject = 0
    n_reacq = 0
    L = dict(t=[], p=[], v=[], yaw=[], R=[], sig=[], ba=[], bg=[], Ph=[], mode=[])
    G = dict(t=[], y=[], nis=[], used=[])
    O = dict(t=[], nis=[], used=[], weak=[])
    t_lo = t_gn = -np.inf                       # last accepted measurement of each kind
    t_fix, doubt = t0, lo is None               # last fix received; reason to doubt the filter
    recent, n_jump = deque(maxlen=10), 0        # innovations of accepted fixes
    tl, wl, fl = t0, inp.w[k0], inp.f[k0]

    def log(t):
        L["t"].append(t); L["p"].append(f.x.p.copy()); L["v"].append(f.x.v.copy())
        L["R"].append(f.x.R); L["yaw"].append(yaw_of(f.x.R))
        L["sig"].append(np.sqrt(np.diag(f.P))); L["ba"].append(f.x.ba.copy())
        L["mode"].append(2 * (t - t_gn > 3.0) + (lo is not None and t - t_lo > 3 * o.lo_interval))
        L["bg"].append(f.x.bg.copy()); L["Ph"].append(f.P[:2, :2].copy())

    for k in range(k0 + 1, len(inp.imu_t)):
        tk = inp.imu_t[k]
        if tk > t_end:
            break
        if tk - tl > 0.5:                       # IMU gap: restart the interval, no integration
            tl, wl, fl = tk, inp.w[k], inp.f[k]
            last_lo = -1                        # the clone would span the gap
            continue
        while ei < len(ev) and ev[ei][0] <= tk:
            tg, kind, gi = ev[ei]
            ei += 1
            if tg > tl:
                a = (tg - tl) / (tk - tl)
                wg, fg = wl + a * (inp.w[k] - wl), fl + a * (inp.f[k] - fl)
                f.predict(wl, fl, wg, fg, tg - tl)
                tl, wl, fl = tg, wg, fg
            if kind == 1:
                if tg < tl:                     # inside an IMU gap: no state at that time
                    continue
                if last_lo >= 0 and lo.ok[last_lo:gi + 1].all() and lo.t[gi] - lo.t[last_lo] < 2 * o.lo_interval:
                    dp = lo.R[last_lo].T @ (lo.p[gi] - lo.p[last_lo])
                    dR = lo.R[last_lo].T @ lo.R[gi]
                    sp2 = o.lo_sigma_p ** 2 + (o.lo_sigma_p_rel * np.linalg.norm(dp)) ** 2
                    Rm = np.diag([sp2] * 3 + [np.radians(o.lo_sigma_th) ** 2] * 3)
                    weak = lo.ratio is not None and lo.ratio[last_lo + 1:gi + 1].min() < o.lo_min_ratio
                    if weak:                    # 91 % of the weakest directions are along the road (S3)
                        u = f.x.R.T @ f.x.v
                        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 0.5 else np.array([1.0, 0, 0])
                        u = f.clone[1].T @ f.x.R @ u
                        Rm[:3, :3] += o.lo_sigma_degenerate ** 2 * np.outer(u, u)
                    nis = f.relative_pose_nis(dp, dR, Rm)
                    used = o.lo_gate <= 0 or nis < o.lo_gate
                    if used:
                        f.update_relative_pose(dp, dR, Rm)
                    elif o.lo_reject_inflate:
                        f.inflate_position((f.clone[1] @ (dp - f.relative_pose_model()[0])) ** 2)
                    O["t"].append(tg); O["nis"].append(nis); O["used"].append(used)
                    O["weak"].append(weak)
                    doubt |= weak or not used
                    if used:
                        t_lo = tg
                f.clone_pose()
                last_lo = gi
                continue
            if o.outage is not None and \
                    o.outage[0] < tg - inp.gt_t[0] < o.outage[1]:
                continue
            Rm = gnss_R(inp.gnss_cov[gi], o)
            h, H = f.gnss_model()
            y = inp.gnss_p[gi] - h
            S = H @ f.P @ H.T + Rm
            nis = float(y @ np.linalg.solve(S, y))
            used = o.gate <= 0 or nis < o.gate
            doubt |= tg - t_fix > 3.0 or tg - t_lo > 3 * o.lo_interval
            t_fix = tg
            limit = o.max_reject if doubt or o.max_reject_lo <= 0 else o.max_reject_lo
            jump = False
            if doubt:
                recent.clear()
            elif o.gnss_jump_gate and used and len(recent) == 10:
                W = np.linalg.inv(Rm[:2, :2] / o.gnss_scale ** 2)
                size = lambda x: np.sqrt(x[:2] @ W @ x[:2])                                   # noqa: E731,B023
                jump = size(y) - size(np.median(recent, axis=0)) > np.sqrt(CHI2_3_999)
                if jump and 0 < limit <= n_reject:      # it stayed: a new slow error, not a glitch
                    jump = False
                    recent.clear()
                used = not jump
            if not used and not jump and 0 < limit <= n_reject:
                # re-acquire: admit that the position is unknown by y, then take the fix
                f.inflate_position(y ** 2)
                S = H @ f.P @ H.T + Rm
                used = True
                n_reacq += 1
            n_reject = 0 if used else n_reject + 1
            if used:
                f.update(H, y, Rm)
                t_gn, doubt = tg, False
                recent.append(y)
            n_jump += jump
            G["t"].append(tg); G["y"].append(y); G["nis"].append(nis); G["used"].append(used)
        if tk > tl:
            f.predict(wl, fl, inp.w[k], inp.f[k], tk - tl)
        tl, wl, fl = tk, inp.w[k], inp.f[k]
        if tk >= next_nhc:
            if o.zupt_sigma > 0 and static[k] and np.linalg.norm(f.x.v) < o.zupt_max_speed:
                f.update_zero_velocity(o.zupt_sigma)
                if o.zaru_sigma > 0:
                    f.update_zero_rate(w_mean[k], o.zaru_sigma)
            elif o.nhc_sigma > 0 and np.linalg.norm(f.x.v) >= o.nhc_min_speed:
                f.update_nhc(o.nhc_sigma, o.nhc_yaw)
            next_nhc += 1.0 / o.nhc_hz
        if tk >= next_log:
            log(tk)
            next_log += log_dt
    out = {k: np.array(v) for k, v in L.items()}
    out.update({"gnss_" + k: np.array(v) for k, v in G.items()})
    out.update({"lo_" + k: np.array(v) for k, v in O.items()})
    out["t0"] = t0
    out["n_reacquire"] = n_reacq
    out["n_jump"] = n_jump
    out["static"] = static
    out["x0"] = x0
    return out


def evaluate(inp: Inputs, r: dict, window=None) -> dict:
    """Errors vs ground truth at the log times (and raw GNSS vs GT at fix times).
    window: (a, b) seconds after the first GT epoch, or None for all."""
    t = r["t"]
    m = (t >= inp.gt_t[0]) & (t <= inp.gt_t[-1])
    if window is not None:
        m &= (t >= inp.gt_t[0] + window[0]) & (t <= inp.gt_t[0] + window[1])
    t = t[m]
    gp = interp_rows(t, inp.gt_t, inp.gt_p)
    d = r["p"][m] - gp
    gyaw = np.array([yaw_of(gt_state_at(inp, ti).R) for ti in t])
    dyaw = wrap(r["yaw"][m] - gyaw)
    h = np.hypot(d[:, 0], d[:, 1])
    tg = inp.gnss_t
    mg = (tg >= max(r["t0"], inp.gt_t[0])) & (tg <= min(t[-1] if len(t) else 0, inp.gt_t[-1]))
    if window is not None:
        mg &= (tg >= inp.gt_t[0] + window[0]) & (tg <= inp.gt_t[0] + window[1])
    gd = inp.gnss_p[mg] - interp_rows(tg[mg], inp.gt_t, inp.gt_p) \
        - np.array([gt_state_at(inp, ti).R @ inp.lever for ti in tg[mg]]).reshape(-1, 3)
    gh = np.hypot(gd[:, 0], gd[:, 1])

    def st(x):
        x = np.abs(x)
        return (np.median(x), np.percentile(x, 90), x.max()) if len(x) else (np.nan,) * 3
    inside = np.mean(h < 3 * np.hypot(r["sig"][m, 0], r["sig"][m, 1])) if len(h) else np.nan
    yaw_inside = np.mean(np.abs(dyaw) < 3 * r["sig"][m, 8]) if len(h) else np.nan
    nees_h = np.einsum("ni,ni->n", d[:, :2], np.linalg.solve(r["Ph"][m], d[:, :2, None])[..., 0])
    nees_yaw = (dyaw / r["sig"][m, 8]) ** 2
    return dict(n=len(t), nees_h=nees_h, nees_yaw=nees_yaw, h=st(h), v=st(d[:, 2]), yaw_deg=st(np.degrees(dyaw)),
                gnss_h=st(gh), gnss_n=int(mg.sum()), h_in3sig=inside, yaw_in3sig=yaw_inside,
                t=t, d=d, dyaw=dyaw, gnss_t=tg[mg], gnss_d=gd)
