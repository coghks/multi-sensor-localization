#!/usr/bin/env python3
"""Lecture figures from a converted ROS 2 bag (real data, run on the PC that has the bags).

    python scripts/figures/data_figs.py ~/data/bags/urbannav_20190428 config/urbannav_20190428.yaml
    python scripts/figures/data_figs.py ~/data/bags/urbannav_mu1      config/urbannav_mu1.yaml
    # options: --out DIR (default docs/figures/lecture), --only d1,d3

Reads /imu/data, /gnss/fix, /lidar/points (header only) and ground_truth.csv next to the bag.
Writes <seq>_d*.png and <seq>_numbers.txt (every number a figure shows, for the slides).

  d1 trajectory      GT path coloured by GT quality, GNSS fixes, GNSS outage
  d2 gnss_error      GNSS - GT horizontal / vertical over time (audit 3.7 / 4.9 numbers)
  d3 yawrate_xcorr   IMU yaw rate vs GT yaw rate: how Delta (host clock - UTC) was measured (audit 3.6 / 4.3)
  d4 latency         bag receive time - header stamp per sensor (time_sync 2)
  d5 imu_dt          IMU sample interval histogram (time_sync 2.1)
  d6 stops           tilt and gyro bias at every stop (time_sync 5)
  d7 oosm            arrival order vs measurement time: why a fixed lag L (time_sync 4)
  d8 timeline        speed, stops, GT quality, GNSS availability on one time axis
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from _style import BAD, C1, C2, C3, C7, GRID, INK, INK2, MUTED, OUT, SEQ, WARN, plt, save  # noqa: E402
from locpy.frames import FrameGraph  # noqa: E402
from locpy.preprocess import LocalENU, imu_to_base  # noqa: E402

TOPICS = {"imu": "/imu/data", "lidar": "/lidar/points", "fix": "/gnss/fix", "gt": "/ground_truth/odom"}


def header_ns(raw: bytes) -> int:
    little = raw[1] == 1
    sec, nsec = struct.unpack("<iI" if little else ">iI", raw[4:12])
    return sec * 1_000_000_000 + nsec


# ------------------------------------------------------------------------------ loading
def load(bag: Path, cfg_path: Path):
    from rosbags.highlevel import AnyReader
    cfg = yaml.safe_load(open(cfg_path))
    R_bi = FrameGraph.from_config(cfg_path).lookup("base_link", "imu_link")[:3, :3]
    lat = {k: [] for k in TOPICS}          # (stamp_ns, bag_ns)
    imu_t, gyro, acc, fix = [], [], [], []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic in TOPICS.values()]
        inv = {v: k for k, v in TOPICS.items()}
        for c, t_bag, raw in r.messages(connections=conns):
            key = inv[c.topic]
            s = header_ns(raw)
            lat[key].append((s, t_bag))
            if key == "imu":
                m = r.deserialize(raw, c.msgtype)
                imu_t.append(s)
                gyro.append((m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
                acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
            elif key == "fix":
                m = r.deserialize(raw, c.msgtype)
                fix.append((s, m.latitude, m.longitude, m.altitude))
    w_b, f_b = imu_to_base(R_bi, np.array(gyro), np.array(acc))
    gt = pd.read_csv(bag / "ground_truth.csv")
    lat = {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in lat.items()}
    return dict(cfg=cfg, imu_t=np.array(imu_t, dtype=np.int64), w=w_b, f=f_b,
                fix=np.array(fix, dtype=float).reshape(-1, 4), fix_ns=np.array([x[0] for x in fix], dtype=np.int64),
                gt=gt, lat=lat)


def quality(d):
    """GT quality -> 4 levels (0 best .. 3 worst) + labels, per sequence convention."""
    gt, cfg = d["gt"], d["cfg"]
    pt = gt["position_type"].to_numpy()
    if cfg.get("gt_fields", {}).get("position_type") == "ie_q":
        lvl = np.clip(pt.astype(int) - 1, 0, 3)
        labels = ["Q1 fixed", "Q2", "Q3", "Q4"]
    else:  # NovAtel enum (audit 3.5)
        lvl = np.full(len(pt), 3)
        lvl[pt == 56] = 0                      # INS + RTK fixed
        lvl[np.isin(pt, [54, 55, 50])] = 1     # pseudorange diff / float
        lvl[np.isin(pt, [53, 16])] = 2         # single point
        labels = ["RTK fixed", "PSR diff / float", "single", "INS만 (GNSS 없음)"]
    return lvl, labels


QCOL = [SEQ[4], SEQ[2], SEQ[1], "#d9d9d9"]


def stops(d, min_s=3.0):
    gt = d["gt"]
    t = gt["t_host"].to_numpy()
    still = np.hypot(gt["ve"], gt["vn"]).to_numpy() < 0.05
    e = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(int), [0]])))
    return [(t[a], t[b - 1]) for a, b in zip(e[::2], e[1::2]) if t[b - 1] - t[a] >= min_s]


def gnss_vs_gt(d):
    gt = d["gt"]
    enu = LocalENU(gt["lat"].iloc[0], gt["lon"].iloc[0], gt["alt_ell"].iloc[0])
    fx = d["fix"]
    p = enu.to_enu(fx[:, 1], fx[:, 2], fx[:, 3])
    tf = d["fix_ns"] / 1e9
    tg = gt["t_host"].to_numpy()
    ok = (tf >= tg[0]) & (tf <= tg[-1])
    ref = np.stack([np.interp(tf[ok], tg, gt[c].to_numpy()) for c in ("e", "n", "u")], 1)
    dd = p[ok] - ref
    return tf[ok], p[ok], np.hypot(dd[:, 0], dd[:, 1]), dd[:, 2]


# ------------------------------------------------------------------------------ figures
def d1_trajectory(d, seq, N):
    gt = d["gt"]
    lvl, labels = quality(d)
    _, p, _, _ = gnss_vs_gt(d)
    f, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.scatter(p[:, 0], p[:, 1], s=7, color=MUTED, label="GNSS fix (입력)", zorder=1, linewidths=0)
    for k in range(4):
        m = lvl == k
        if m.any():
            ax.scatter(gt["e"][m], gt["n"][m], s=10, color=QCOL[k], zorder=2, linewidths=0,
                       label=f"정답: {labels[k]} ({100 * m.mean():.0f}%)")
    ax.plot([gt["e"].iloc[0]], [gt["n"].iloc[0]], "o", ms=10, mfc="white", mec=INK, zorder=3)
    ax.annotate("시작", (gt["e"].iloc[0], gt["n"].iloc[0]), xytext=(8, 8), textcoords="offset points",
                fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), markerscale=2.2)
    ax.set_title(f"{seq}: 정답 궤적 (색 = 정답 품질)과 GNSS 입력", loc="left")
    N["d1"] = {"gt_epochs": len(gt), "quality_pct": {labels[k]: round(100 * float((lvl == k).mean()), 1) for k in range(4)},
               "path_len_m": round(float(np.sum(np.hypot(np.diff(gt["e"]), np.diff(gt["n"])))), 1)}
    return f


def d2_gnss_error(d, seq, N):
    t, _, h, v = gnss_vs_gt(d)
    t0 = d["gt"]["t_host"].iloc[0]
    f, axs = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True)
    axs[0].plot(t - t0, h, ".", ms=3, color=C1)
    axs[0].axhline(np.median(h), color=INK2, lw=1.2, ls="--")
    axs[0].text(1.0, np.median(h), f" 중앙 {np.median(h):.2f} m", transform=axs[0].get_yaxis_transform(),
                va="center", fontsize=10, color=INK)
    axs[0].set_ylabel("수평 오차 [m]")
    axs[0].set_ylim(0, np.percentile(h, 99) * 1.15)
    axs[1].plot(t - t0, v, ".", ms=3, color=C2)
    axs[1].axhline(np.median(v), color=INK2, lw=1.2, ls="--")
    axs[1].axhline(0, color=MUTED, lw=1)
    axs[1].text(1.0, np.median(v), f" 중앙 {np.median(v):+.2f} m", transform=axs[1].get_yaxis_transform(),
                va="center", fontsize=10, color=INK)
    axs[1].set_ylabel("수직 오차 [m]\n(GNSS − 정답)")
    lo, hi = np.percentile(v, [1, 99])
    axs[1].set_ylim(min(lo, -1) * 1.15, hi * 1.15)
    axs[1].set_xlabel("시간 [s] (시작부터)")
    gaps = np.flatnonzero(np.diff(t) > 5)
    for g in gaps:
        for ax in axs:
            ax.axvspan(t[g] - t0, t[g + 1] - t0, color=BAD, alpha=0.08, lw=0)
        axs[0].text((t[g] + t[g + 1]) / 2 - t0, 0.97, f"GNSS 공백\n{t[g + 1] - t[g]:.0f} s", ha="center", va="top",
                    fontsize=9.5, color=BAD, transform=axs[0].get_xaxis_transform())
    axs[0].set_title(f"{seq}: GNSS 입력은 얼마나 틀리나 (정답 대비)", loc="left")
    N["d2"] = {"n_fix": int(len(h)), "h_median": round(float(np.median(h)), 2), "h_p90": round(float(np.percentile(h, 90)), 2),
               "v_median": round(float(np.median(v)), 2), "gaps_s": [round(float(t[g + 1] - t[g]), 1) for g in gaps]}
    return f


def yawrate(d):
    gt = d["gt"]
    tu = gt["t_utc"].to_numpy()
    az = np.unwrap(np.radians(gt["azimuth_deg"].to_numpy()))
    r_gt = np.full(len(az), np.nan)
    r_gt[1:-1] = -(az[2:] - az[:-2]) / (tu[2:] - tu[:-2])     # azimuth CW -> yaw rate CCW
    ti = d["imu_t"] / 1e9
    wz = d["w"][:, 2]
    I = np.concatenate([[0], np.cumsum(0.5 * (wz[1:] + wz[:-1]) * np.diff(ti))])

    def imu_at(t_host):  # mean IMU yaw rate over [t-1, t+1] (= GT central difference window)
        a, b = np.interp(t_host - 1, ti, I), np.interp(t_host + 1, ti, I)
        return (b - a) / 2.0

    ok = np.isfinite(r_gt) & (tu - 1 > ti[0] + 5) & (tu + 1 < ti[-1] - 5)
    return tu[ok], r_gt[ok], imu_at


def d3_yawrate_xcorr(d, seq, N):
    tu, r_gt, imu_at = yawrate(d)
    shifts = np.arange(-4.0, 4.0001, 0.01)
    corr = np.array([np.corrcoef(r_gt, imu_at(tu + s))[0, 1] for s in shifts])
    k = int(np.nanargmax(corr))
    best = shifts[k]
    cfgD = float(d["cfg"].get("host_minus_utc_s", 0.0))
    f = plt.figure(figsize=(11.5, 7.2))
    gs = f.add_gridspec(2, 2, height_ratios=[1, 1])
    # window with the most turning
    act = np.convolve(np.abs(r_gt), np.ones(60), "same")
    c = tu[int(np.argmax(act))]
    w = (tu > c - 40) & (tu < c + 40)
    for j, (s, title) in enumerate([(0.0, "(a) 시각을 그대로 비교 (IMU = PC 시계, 정답 = UTC)"),
                                     (best, f"(c) IMU를 {best:+.2f} s 옮기면 겹친다")]):
        ax = f.add_subplot(gs[0, j])
        ax.plot(tu[w] - c, np.degrees(r_gt[w]), color=C1, label="정답 yaw rate")
        ax.plot(tu[w] - c, np.degrees(imu_at(tu[w] + s)), color=C2, ls="--", label="IMU gyro z")
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_xlabel("UTC 시간 [s]")
        ax.set_ylabel("yaw rate [°/s]")
        if j == 0:
            hs, ls = ax.get_legend_handles_labels()
    ax = f.add_subplot(gs[1, :])
    ax.plot(shifts, corr, color=C7)
    ax.axvline(best, color=INK2, lw=1, ls="--")
    ax.plot([best], [corr[k]], "o", color=C7, ms=8)
    ax.annotate(f"최대 r = {corr[k]:.3f} @ {best:+.2f} s\n(config Δ = {cfgD:.2f} s)", (best, corr[k]),
                xytext=(14, -38), textcoords="offset points", fontsize=10.5)
    ax.set_xlabel("s [s]: 정답 시각 t_UTC 에 IMU의 (t_UTC + s) 를 맞대어 비교")
    ax.set_ylabel("상관계수 r")
    ax.set_title("(b) 옮겨 가며 상관계수를 계산: 가장 잘 맞는 s = Δ (PC 시계 − UTC)", loc="left", fontsize=11.5)
    f.legend(hs, ls, loc="upper right", ncol=2, bbox_to_anchor=(0.98, 0.995))
    f.subplots_adjust(hspace=0.45, wspace=0.25)
    f.suptitle(f"{seq}: 회전할 때 IMU와 정답의 yaw rate 모양을 맞춰 시계 차 Δ를 잰다", x=0.02, ha="left",
               fontsize=12.5, weight="bold")
    N["d3"] = {"best_shift_s": round(float(best), 3), "r_max": round(float(corr[k]), 4), "config_delta_s": cfgD,
               "r_at_0": round(float(corr[np.argmin(abs(shifts))]), 3)}
    return f


def d4_latency(d, seq, N):
    L = float(d["cfg"].get("sync", {}).get("lag_s", 0.25)) * 1e3
    names = [("imu", "IMU"), ("lidar", "LiDAR"), ("fix", "GNSS"), ("gt", "정답 (평가용)")]
    f, axs = plt.subplots(1, 4, figsize=(12.5, 3.8), sharey=False)
    N["d4"] = {}
    for ax, (k, lab) in zip(axs, names):
        a = d["lat"][k]
        if len(a) == 0:
            ax.set_axis_off()
            continue
        ms = (a[:, 1] - a[:, 0]) / 1e6
        lo, hi = np.percentile(ms, [0.5, 99.5])
        span = max(hi - lo, 1.0)
        ax.hist(ms, bins=np.linspace(lo - 0.05 * span, hi + 0.05 * span, 40), color=C1, edgecolor="white", lw=0.5)
        ax.set_title(lab, fontsize=11.5)
        ax.set_xlabel("도착 − stamp [ms]")
        ax.axvline(np.median(ms), color=INK, lw=1.2, ls="--")
        ax.text(0.97, 0.95, f"중앙 {np.median(ms):.1f}\n최소 {ms.min():.1f}\n최대 {ms.max():.1f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9.5, bbox=dict(fc="white", ec="none"), zorder=5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        N["d4"][k] = {"p50_ms": round(float(np.median(ms)), 1), "min_ms": round(float(ms.min()), 1),
                      "max_ms": round(float(ms.max()), 1), "n": int(len(ms))}
    f.suptitle(f"{seq}: 측정 시각(stamp) 뒤 몇 ms 만에 PC에 도착했나  (L = {L:.0f} ms 보다 늦으면 동기화에서 손해)",
               x=0.02, ha="left", fontsize=12, weight="bold")
    f.subplots_adjust(top=0.78, wspace=0.25)
    return f


def d5_imu_dt(d, seq, N):
    dt = np.diff(d["imu_t"]) / 1e6
    T = np.median(dt)
    f, ax = plt.subplots(figsize=(10, 4.2))
    edges = np.linspace(0, 4.2 * T, 85)
    ax.hist(np.clip(dt, 0, 4.2 * T - 1e-9), bins=edges, color=C1, edgecolor="white", lw=0.4)
    ax.set_yscale("log")
    ax.axvline(T, color=INK2, lw=1, ls="--")
    inside = np.mean(np.abs(dt / T - 1) < 0.1)
    gaps = int(np.sum(dt > 1.5 * T))
    ax.text(0.98, 0.95, f"공칭 주기 T = {T:.3f} ms\n±10% 안: {100 * inside:.2f}%\n1.5T 초과(누락 의심): {gaps}개\n"
            f"최대 간격: {dt.max():.1f} ms", transform=ax.transAxes, ha="right", va="top", fontsize=10.5,
            bbox=dict(fc="white", ec="none"))
    ax.set_xlabel("연속한 IMU 샘플 간격 dt [ms]")
    ax.set_ylabel("개수 (log)")
    ax.set_title(f"{seq}: IMU 샘플 간격 — 대부분 T, 드물게 누락", loc="left")
    N["d5"] = {"T_ms": round(float(T), 4), "within10pct": round(float(100 * inside), 2), "gt_1p5T": gaps,
               "max_dt_ms": round(float(dt.max()), 2), "neg_dt": int(np.sum(dt <= 0))}
    return f


def d6_stops(d, seq, N):
    ti = d["imu_t"] / 1e9
    t0 = d["gt"]["t_host"].iloc[0]
    rows = []
    for a, b in stops(d):
        k = (ti >= a) & (ti <= b)
        if k.sum() < 10:
            continue
        fm, wm = d["f"][k].mean(0), d["w"][k].mean(0)
        g = np.linalg.norm(fm)
        rows.append((a - t0, b - a, np.degrees(np.arctan2(fm[1], fm[2])), np.degrees(np.arcsin(-fm[0] / g)), g,
                     wm[2], wm[1]))
    r = np.array(rows).reshape(-1, 7)
    f, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(r))
    axs[0].axhline(0, color=MUTED, lw=1)
    axs[0].plot(x - 0.1, r[:, 2], "o", color=C1, ms=8, label="roll (+ = 왼쪽이 올라감)")
    axs[0].plot(x + 0.1, r[:, 3], "s", color=C2, ms=8, label="pitch (+ = 앞이 숙임)")
    axs[0].set_xticks(x, [f"{t:.0f}s" for t in r[:, 0]], rotation=45)
    axs[0].set_ylabel("[°]")
    axs[0].set_xlabel("정지 시작 시각")

    axs[0].set_title("정지할 때마다 잰 기울기", loc="left", fontsize=11.5)
    axs[1].axhline(0, color=MUTED, lw=1)
    axs[1].plot(x, r[:, 5] * 1e3, "o", color=C7, ms=8, label="w_z (yaw)")
    axs[1].plot(x, r[:, 6] * 1e3, "^", color=C3, ms=8, label="w_y (pitch)")
    axs[1].set_xticks(x, [f"{t:.0f}s" for t in r[:, 0]], rotation=45)
    axs[1].set_ylabel("정지 중 평균 gyro [mrad/s]")
    axs[1].set_xlabel("정지 시작 시각")
    hs = sum((a.get_legend_handles_labels()[0] for a in axs), [])
    ls = sum((a.get_legend_handles_labels()[1] for a in axs), [])
    f.legend(hs, ls, loc="upper right", ncol=4, fontsize=9.5, bbox_to_anchor=(0.99, 0.94))
    axs[1].set_title("정지 중 gyro 평균 = bias", loc="left", fontsize=11.5)
    f.suptitle(f"{seq}: 정지 구간 {len(r)}개 (정답 속도 < 0.05 m/s, 3 s 이상)", x=0.02, ha="left", fontsize=12.5,
               weight="bold")
    f.subplots_adjust(top=0.78, wspace=0.28, bottom=0.22)
    N["d6"] = {"n_stops": int(len(r)), "roll_deg": [round(float(v), 2) for v in r[:, 2]],
               "pitch_deg": [round(float(v), 2) for v in r[:, 3]], "|f|": [round(float(v), 3) for v in r[:, 4]],
               "wz_mrad_s": [round(float(v * 1e3), 2) for v in r[:, 5]], "wy_mrad_s": [round(float(v * 1e3), 2) for v in r[:, 6]]}
    return f


def d7_oosm(d, seq, N):
    cfg = d["cfg"]
    per = float(cfg.get("lidar_period_s", 0.1)) * 1e9
    lid = d["lat"]["lidar"].copy()
    if cfg.get("lidar_stamp", "end") == "start":
        lid[:, 0] = lid[:, 0] + int(per)  # reference = scan end (deskew target)
    ev = [(lid, "lidar"), (d["lat"]["fix"], "gnss")]
    allv = np.concatenate([np.column_stack([a[:, 0], a[:, 1], np.full(len(a), i)]) for i, (a, _) in enumerate(ev)])
    allv = allv[np.argsort(allv[:, 1], kind="stable")]       # arrival order
    newest = np.maximum.accumulate(allv[:, 0])
    prev = np.concatenate([[np.iinfo(np.int64).min], newest[:-1]])
    oosm = allv[:, 0] < prev
    late = (allv[:, 1] - allv[:, 0]) / 1e6
    back = (prev - allv[:, 0]) / 1e6
    L = float(cfg.get("sync", {}).get("lag_s", 0.25)) * 1e3
    t0 = allv[:, 1].min()
    f, ax = plt.subplots(figsize=(11.5, 4.6))
    N["d7"] = {"L_ms": L}
    for i, (_, name) in enumerate(ev):
        m = allv[:, 2] == i
        col = C3 if name == "lidar" else C2
        lab = "LiDAR (기준 = 스캔 끝)" if name == "lidar" else "GNSS"
        ax.plot((allv[m, 1] - t0) / 1e9, late[m], ".", ms=3 if name == "lidar" else 5, color=col, label=lab)
        N["d7"][name] = {"oosm_pct": round(float(100 * oosm[m].mean()), 1),
                         "max_back_ms": round(float(back[m & oosm].max()) if (m & oosm).any() else 0.0, 1),
                         "max_late_ms": round(float(late[m].max()), 1)}
    ax.axhline(L, color=C7, lw=2)
    ax.text(0.995, L, f"L = {L:.0f} ms", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=C7,
            fontsize=10.5)
    ax.set_ylim(min(0, late.min()) - 10, max(L, late.max()) * 1.25)
    ax.set_xlabel("도착 시각 [s]")
    ax.set_ylabel("도착 − 기준 시각 [ms]")
    ax.legend(loc="upper left", markerscale=3, ncol=2)
    g = N["d7"]["gnss"]
    ax.set_title(f"{seq}: 도착 순서대로 처리하면 GNSS의 {g['oosm_pct']:.1f}%가 '이미 지나간 시각'의 측정 (OOSM)",
                 loc="left", fontsize=12)
    N["d7"]["required_L_ms"] = round(float(late.max()), 1)
    return f


def d8_timeline(d, seq, N):
    gt = d["gt"]
    t = gt["t_host"].to_numpy()
    t0 = t[0]
    sp = np.hypot(gt["ve"], gt["vn"]).to_numpy()
    lvl, labels = quality(d)
    f, axs = plt.subplots(3, 1, figsize=(12, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 0.8, 0.8]))
    axs[0].plot(t - t0, sp * 3.6, color=C1, lw=1.5)
    for a, b in stops(d):
        axs[0].axvspan(a - t0, b - t0, color=MUTED, alpha=0.35, lw=0)
    axs[0].set_ylabel("속도 [km/h]")
    axs[0].text(0.01, 0.92, "회색 = 정지 구간 (IMU bias·기울기를 볼 수 있는 곳)", transform=axs[0].transAxes, fontsize=10,
                color=INK2, va="top", bbox=dict(fc="white", ec="none"))
    for k in range(4):
        m = lvl == k
        axs[1].bar(t[m] - t0, 1, width=1.0, color=QCOL[k], label=labels[k], lw=0)
    axs[1].set_yticks([0.5], ["정답 품질"])
    axs[1].set_ylim(0, 1)
    axs[1].grid(False)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=9.5, frameon=False,
                  handlelength=1.2)
    tf = d["fix_ns"] / 1e9
    axs[2].vlines(tf - t0, 0, 1, color=C2, lw=0.6)
    axs[2].set_yticks([0.5], ["GNSS fix"])
    axs[2].set_ylim(0, 1)
    axs[2].grid(False)
    axs[2].set_xlabel("시간 [s]")
    axs[1].tick_params(axis="x", labelbottom=False)
    axs[0].set_title(f"{seq}: 시퀀스 한눈에 보기 ({t[-1] - t0:.0f} s)", loc="left")
    f.subplots_adjust(hspace=0.55)
    N["d8"] = {"duration_s": round(float(t[-1] - t0), 1), "max_speed_kmh": round(float(sp.max() * 3.6), 1),
               "n_stops": len(stops(d))}
    return f


FIGS = {"d1": ("trajectory", d1_trajectory), "d2": ("gnss_error", d2_gnss_error),
        "d3": ("yawrate_xcorr", d3_yawrate_xcorr), "d4": ("latency", d4_latency), "d5": ("imu_dt", d5_imu_dt),
        "d6": ("stops", d6_stops), "d7": ("oosm", d7_oosm), "d8": ("timeline", d8_timeline)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seq", help="name prefix (default: from config file name)")
    ap.add_argument("--only", help="comma list, e.g. d1,d3")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    seq = a.seq or cfg.stem.replace("urbannav_", "")
    label = {"20190428": "UrbanNav 20190428", "mu1": "Medium-Urban-1"}.get(seq, seq)
    print(f"loading {a.bag} ...")
    d = load(Path(a.bag).expanduser(), cfg)
    print(f"  imu {len(d['imu_t'])}, fix {len(d['fix'])}, lidar {len(d['lat']['lidar'])}, gt {len(d['gt'])}")
    N = {}
    want = set(a.only.split(",")) if a.only else set(FIGS)
    for key, (name, fn) in FIGS.items():
        if key not in want:
            continue
        try:
            fg = fn(d, label, N)
        except Exception as e:  # noqa: BLE001  (one bad figure must not stop the rest)
            print(f"  {key} FAILED: {type(e).__name__}: {e}")
            continue
        print("  wrote", save(fg, f"{seq}_{key}_{name}", Path(a.out)))
    out = Path(a.out) / f"{seq}_numbers.txt"
    out.write_text(yaml.safe_dump(N, allow_unicode=True, sort_keys=False))
    print("  wrote", out)
    print(open(out).read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
