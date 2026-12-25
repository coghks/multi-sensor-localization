#!/usr/bin/env python3
"""Final-exam figures: a made-up dataset "X" with planted faults (all data synthetic).

    python scripts/figures/quiz_figs.py      # -> docs/figures/lecture/q*.png

Planted faults (answers; the lecture appendix explains them):
  q1 inventory   : /gps/fix header - record = +17.6 s (receiver GPS time used as the stamp -> 18 s leap
                   seconds, + ~0.4 s delay); /nav/fix looks like a GNSS topic but is 50 Hz and
                   smooth (ground-truth device output = leak); IMU doc 400 Hz but measured 200 Hz;
                   imu "back" 12 (out-of-order stamps).
  q2 imu_static  : acc z = -9.81 at rest (z axis points DOWN, FRD), gyro in deg/s (slope 57.3).
  q3 gnss_error  : along-track error = 0.20 s x speed (time offset), vertical +31.5 m constant
                   (orthometric vs ellipsoid, N = -31.5 m region).
  q4 xcorr       : IMU vs GT yaw rate peak at -18.00 s (GPS-UTC leap seconds, not a clock drift).
  q5 lidar       : latency 112-131 ms with 100 ms scans -> stamp = scan START; vehicle moves
                   along LiDAR +y -> LiDAR x points to vehicle right (yaw -90 deg mount).
  q6 imu_stamps  : sawtooth = 4-sample block re-sent (values identical) -> duplicates, not jitter.
  q7 latency_sync: GNSS latency up to 380 ms, LiDAR 30 ms -> L must exceed 380 ms or accept drops.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import BAD, C1, C2, C3, C7, GRID, INK, INK2, MUTED, arrow, blank, plt, save  # noqa: E402

RNG = np.random.default_rng(7)
TAG = "가상 데이터셋 X (시험용으로 만든 데이터)"
FIGS = {}


def fig(name):
    def deco(f):
        FIGS[name] = f
        return f
    return deco


def tag(f):
    f.text(0.995, -0.06, TAG, ha="right", va="top", fontsize=8.5, color=INK2)


@fig("q1_inventory")
def inventory():
    rows = [("/imu/data", "sensor_msgs/Imu", "200.0", "120,004", "−0.4", "12"),
            ("/lidar/points", "sensor_msgs/PointCloud2", "10.0", "6,001", "−121.8", "0"),
            ("/gps/fix", "sensor_msgs/NavSatFix", "5.0", "3,000", "+17,600.2", "0"),
            ("/nav/fix", "sensor_msgs/NavSatFix", "50.0", "30,002", "−0.6", "0"),
            ("/camera/image", "sensor_msgs/Image", "20.0", "12,000", "−48.0", "0")]
    head = ["토픽", "타입", "실측 Hz", "개수", "header − 기록\n중앙값 [ms]", "stamp 역순"]
    f, ax = plt.subplots(figsize=(11.5, 4.3))
    blank(ax)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, len(rows) + 1.9)
    xs = [0.1, 2.2, 5.5, 6.9, 8.2, 10.3]
    y = len(rows) + 0.4
    for x, h in zip(xs, head):
        ax.text(x, y, h, fontsize=10.5, weight="bold", va="center")
    ax.plot([0.05, 11.45], [y - 0.55, y - 0.55], color=INK2, lw=1)
    for i, r in enumerate(rows):
        yy = len(rows) - 0.5 - i
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.05, yy - 0.45), 11.4, 0.9, fc="#f5f7fa", ec="none"))
        for x, v in zip(xs, r):
            ax.text(x, yy, v, fontsize=10.5, va="center", family="monospace" if x < 2 else None)
    ax.text(0.1, len(rows) + 1.45, "문서(README): IMU 400 Hz, GNSS 5 Hz u-blox, 정답 궤적은 별도 txt 파일로 제공",
            fontsize=10.5, color=INK2)
    tag(f)
    return f


@fig("q2_imu_static")
def imu_static():
    t = np.arange(0, 30, 0.005)
    move = t > 15
    acc = np.stack([RNG.normal(0, 0.05, t.size), RNG.normal(0, 0.05, t.size), -9.81 + RNG.normal(0, 0.05, t.size)], 1)
    yr = np.where(move, 0.35 * np.sin(2 * np.pi * (t - 15) / 12), 0.0)  # rad/s truth
    gyro_z = np.degrees(yr) + RNG.normal(0, 0.3, t.size)
    gt_t = np.arange(0, 30, 1.0)
    gt_yr = 0.35 * np.sin(2 * np.pi * (gt_t - 15) / 12) * (gt_t > 15)
    f, axs = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for k, (c, lab) in enumerate(zip([C1, C2, C3], ["acc x", "acc y", "acc z"])):
        axs[0].plot(t[~move], acc[~move, k], color=c, lw=1, label=lab)
    axs[0].set_title("(a) 정지 0~15 s, 가속도 [m/s²]", loc="left", fontsize=11)
    axs[0].legend(loc="center right", ncol=1)
    axs[0].set_xlabel("시간 [s]")
    axs[1].plot(t, gyro_z, color=C1, lw=0.8)
    axs[1].set_title("(b) gyro z 원값", loc="left", fontsize=11)
    axs[1].set_xlabel("시간 [s]")
    axs[2].scatter(gt_yr, np.interp(gt_t, t, gyro_z), color=C7, s=25)
    sl = np.polyfit(gt_yr[gt_t > 15], np.interp(gt_t[gt_t > 15], t, gyro_z), 1)[0]
    xx = np.linspace(-0.4, 0.4, 2)
    axs[2].plot(xx, sl * xx, color=INK2, lw=1, ls="--")
    axs[2].text(0.05, 0.92, f"기울기 = {sl:.1f}", transform=axs[2].transAxes, fontsize=10.5,
                bbox=dict(fc="white", ec="none"))
    axs[2].set_xlabel("정답 yaw rate [rad/s]")
    axs[2].set_ylabel("IMU gyro z 원값")
    axs[2].set_title("(c) 정답과 비교", loc="left", fontsize=11)
    f.subplots_adjust(wspace=0.32)
    tag(f)
    return f


@fig("q3_gnss_error")
def gnss_error():
    t = np.arange(0, 600, 0.2)
    sp = np.clip(8 + 6 * np.sin(2 * np.pi * t / 240) + RNG.normal(0, 0.3, t.size), 0, None)
    sp[(t > 200) & (t < 230)] = 0
    along = 0.20 * sp + RNG.normal(0, 0.6, t.size)
    cross = RNG.normal(0, 0.6, t.size)
    up = 31.5 + RNG.normal(0, 1.5, t.size)
    f, axs = plt.subplots(1, 3, figsize=(12.5, 4.0))
    axs[0].scatter(sp, along, s=3, color=C1, alpha=0.6, lw=0)
    axs[0].set_xlabel("속도 [m/s]")
    axs[0].set_ylabel("진행 방향 오차 [m]")
    axs[0].set_title("(a) 진행 방향 오차 vs 속도", loc="left", fontsize=11)
    axs[1].scatter(sp, cross, s=3, color=C3, alpha=0.6, lw=0)
    axs[1].set_xlabel("속도 [m/s]")
    axs[1].set_ylabel("횡방향 오차 [m]")
    axs[1].set_ylim(axs[0].get_ylim())
    axs[1].set_title("(b) 횡방향 오차 vs 속도", loc="left", fontsize=11)
    axs[2].plot(t, up, ".", ms=2, color=C2)
    axs[2].set_ylim(0, 40)
    axs[2].set_xlabel("시간 [s]")
    axs[2].set_ylabel("수직 오차 GNSS − 정답 [m]")
    axs[2].set_title("(c) 수직 오차", loc="left", fontsize=11)
    f.subplots_adjust(wspace=0.38)
    tag(f)
    return f


@fig("q4_xcorr")
def xcorr():
    s = np.arange(-25, 25.001, 0.05)
    r = 0.15 * np.cos(s / 3.0) * np.exp(-((s / 12) ** 2)) + 0.84 * np.exp(-(((s + 18.0) / 0.9) ** 2)) + 0.01 * RNG.normal(size=s.size)
    f, ax = plt.subplots(figsize=(11, 3.9))
    ax.plot(s, r, color=C7)
    k = int(np.argmax(r))
    ax.plot([s[k]], [r[k]], "o", color=C7, ms=8)
    ax.annotate(f"최대 r = {r[k]:.2f} @ {s[k]:+.2f} s", (s[k], r[k]), xytext=(14, -10), textcoords="offset points",
                fontsize=10.5)
    ax.set_xlabel("s [s]: 정답 시각 t 에 IMU의 (t + s) 를 맞대어 비교")
    ax.set_ylabel("상관계수 r")
    ax.set_title("IMU gyro z vs 정답 yaw rate 교차상관 (IMU header 그대로, 정답 = txt의 GPS 시각)", loc="left",
                 fontsize=11.5)
    tag(f)
    return f


@fig("q5_lidar")
def lidar():
    lat = np.concatenate([RNG.normal(121, 3, 5800), RNG.uniform(112, 131, 200)])
    f, axs = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
    axs[0].hist(lat, bins=50, color=C1, edgecolor="white", lw=0.4)
    axs[0].set_xlabel("bag 기록 − header [ms]")
    axs[0].set_yticks([])
    axs[0].spines["left"].set_visible(False)
    axs[0].set_title("(a) /lidar/points 도착 지연 (회전 주기 100 ms)", loc="left", fontsize=11)
    ax = axs[1]
    blank(ax)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.4, 2.4)
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), 0.35, fc="white", ec=INK, lw=1.5))
    arrow(ax, 0, 0, 1.4, 0, color=BAD, lw=2.5)
    ax.text(1.55, 0, "LiDAR +x", color=BAD, fontsize=10, va="center")
    arrow(ax, 0, 0, 0, 1.4, color=C3, lw=2.5)
    ax.text(0, 1.6, "LiDAR +y", color=C3, fontsize=10, ha="center")
    arrow(ax, -1.8, -1.6, -1.8, -0.2, color=C1, lw=3)
    ax.text(-1.8, -1.95, "연속 스캔 정합으로 구한\n차량 이동 방향", ha="center", fontsize=9.5, color=C1)
    ax.set_title("(b) LiDAR 좌표에서 본 차량 이동 방향 (직진 구간)", loc="left", fontsize=11)
    f.subplots_adjust(wspace=0.15)
    tag(f)
    return f


@fig("q6_imu_stamps")
def imu_stamps():
    st = list(range(0, 30))
    seq = []
    for i in st:
        seq.append(i)
        if i in (9, 21):
            seq += [i - 3, i - 2, i - 1, i]
    seq = np.array(seq, float)
    jit = RNG.normal(0, 0.03, seq.size)
    f, axs = plt.subplots(1, 2, figsize=(12, 4.0))
    axs[0].plot(np.arange(seq.size), (seq + jit) * 5.0, "-o", ms=4, color=C1, lw=1.2)
    axs[0].set_xlabel("파일 안 순서 (인덱스)")
    axs[0].set_ylabel("stamp [ms] (첫 샘플 = 0)")
    axs[0].set_title("(a) IMU stamp, 파일 순서대로", loc="left", fontsize=11)
    vals = np.sin(seq / 4.0) + 0.002 * seq
    axs[1].plot(np.arange(seq.size), vals, "-o", ms=4, color=C2, lw=1.2)
    axs[1].set_xlabel("파일 안 순서 (인덱스)")
    axs[1].set_ylabel("gyro z [rad/s]")
    axs[1].set_title("(b) 같은 구간의 값", loc="left", fontsize=11)
    f.subplots_adjust(wspace=0.3)
    tag(f)
    return f


@fig("q7_latency_sync")
def latency_sync():
    f, ax = plt.subplots(figsize=(11, 3.8))
    data = [("IMU", 0.4, 0.9), ("LiDAR (스캔 끝 기준)", 22, 31), ("GNSS", 95, 380), ("휠 오도메트리", 8, 12)]
    for i, (n, lo, hi) in enumerate(data[::-1]):
        ax.plot([lo, hi], [i, i], color=C1, lw=8, solid_capstyle="round")
        ax.text(hi + 8, i, f"{lo} ~ {hi} ms", va="center", fontsize=10.5)
    ax.set_yticks(range(len(data)), [d[0] for d in data[::-1]])
    ax.set_xlim(0, 470)
    ax.set_ylim(-0.6, len(data) - 0.4)
    ax.set_xlabel("도착 − 측정 시각 [ms] (최소 ~ 최대)")
    ax.grid(axis="y", visible=False)
    ax.set_title("센서별 도착 지연. 필터 출력은 20 ms 안에 나가야 한다 (제어기 요구)", loc="left", fontsize=11.5)
    tag(f)
    return f


def main(argv):
    want = set(argv)
    for name, fn in FIGS.items():
        if want and not any(name.startswith(w) for w in want):
            continue
        print("wrote", save(fn(), name))


if __name__ == "__main__":
    main(sys.argv[1:])
