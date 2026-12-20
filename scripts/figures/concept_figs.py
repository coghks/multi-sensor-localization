#!/usr/bin/env python3
"""Lecture figures that need no data: concept diagrams and charts of numbers already
recorded in docs/audit_report.md and docs/time_sync.md (section in each docstring).

    python scripts/figures/concept_figs.py            # all -> docs/figures/lecture/c*.png
    python scripts/figures/concept_figs.py c09 c12    # only these

Every number here is copied from the docs; if a doc value changes, change it here too.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (BAD, C1, C2, C3, C4, C5, C6, C7, GOOD, GRID, INK, INK2, MUTED, OUT,  # noqa: E402
                    ROOT, SEQ, WARN, arrow, blank, box, plt, save)

FIGS = {}


def fig(name):
    def deco(f):
        FIGS[name] = f
        return f
    return deco


# --------------------------------------------------------------------------- 0. overview
@fig("c01_roadmap")
def roadmap():
    """README roadmap: where weeks 1-4 sit."""
    rows = [("1~2", "센서 데이터 검증 (G0)", "done"), ("3~4", "TF · 시간 버퍼 · 동기화 · 전처리", "now"),
            ("5~6", "Python ESKF, 합성 데이터 검증", "next"), ("7~8", "C++ ESKF, GNSS-IMU 통합", "next"),
            ("9~10", "LiDAR odometry, deskew", "next"), ("11~12", "LiDAR-IMU-GNSS 융합, 장애 대응", "next"),
            ("13~14", "Genesis 장애 주입 (보행 로봇)", "next"), ("15~16", "회귀 테스트, 문서, 시연", "next")]
    f, ax = plt.subplots(figsize=(11, 5.2))
    blank(ax)
    ax.set_xlim(-6.2, 16.2)
    ax.set_ylim(-0.6, len(rows) + 0.3)
    for k in range(0, 17, 2):
        ax.plot([k, k], [-0.05, len(rows)], color=GRID, lw=0.8, zorder=0)
    for i, (wk, name, st) in enumerate(rows):
        y = len(rows) - 1 - i
        a, b = (int(x) for x in wk.split("~"))
        col = {"done": C1, "now": C1, "next": "#dcdcdc"}[st]
        ax.add_patch(Rectangle((a - 1 + 0.05, y + 0.12), b - a + 1 - 0.1, 0.76, fc=col, ec="none",
                               alpha=1.0 if st != "now" else 0.55))
        ax.text(-0.3, y + 0.5, name, ha="right", va="center", fontsize=11,
                color=INK if st != "next" else INK2, weight="bold" if st != "next" else "normal")
        ax.text(a - 1 + (b - a + 1) / 2, y + 0.5, f"{wk}주", ha="center", va="center", fontsize=10,
                color="white" if st != "next" else INK2)
    ax.add_patch(Rectangle((-6.1, 5.95), 10.2, 2.2, fc="none", ec=C2, lw=2, ls="--"))
    ax.text(4.3, 7.05, "← 이번 복습 범위 (1~4주차)", ha="left", va="center", fontsize=11, color=C2,
            weight="bold")
    ax.set_title("16주 로드맵에서 지금 위치: 필터를 만들기 전에 '입력'을 믿을 수 있게 만드는 단계", loc="left")
    return f


@fig("c02_pipeline")
def pipeline():
    """README goal + time_sync.md: where each week-1..4 piece sits in the pipeline."""
    f, ax = plt.subplots(figsize=(12, 4.6))
    blank(ax)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.6)
    sensors = [("IMU\n100/400 Hz", 3.5), ("LiDAR\n10 Hz", 2.3), ("GNSS\n1 Hz", 1.1)]
    for s, y in sensors:
        box(ax, 0.1, y - 0.42, 1.6, 0.84, s, ec=INK2, fs=10)
        arrow(ax, 1.75, y, 2.35, y)
    stages = [("데이터 감사\n+ 변환", 2.4, "1~2주", C1), ("TF\n좌표 정렬", 4.3, "3~4주", C1),
              ("시간 버퍼\n+ 동기화", 6.2, "3~4주", C1), ("전처리\nIMU→base\nGNSS→ENU", 8.1, "3~4주", C1),
              ("ESKF\n상태추정", 10.3, "5주~", MUTED)]
    for name, x, wk, ec in stages:
        fc = "#eaf2fc" if ec == C1 else "#f3f3f3"
        box(ax, x, 1.0, 1.65, 2.9, name, fc=fc, ec=ec, fs=11, weight="bold")
        ax.text(x + 0.825, 0.62, wk, ha="center", fontsize=10, color=ec if ec == C1 else INK2)
    for x0, x1 in [(4.05, 4.3), (5.95, 6.2), (7.85, 8.1), (9.75, 10.3)]:
        arrow(ax, x0, 2.45, x1, 2.45, lw=2)
    ax.text(10.3 + 0.825, 4.15, "위치·자세·속도", ha="center", fontsize=10, color=INK2)
    ax.add_patch(Rectangle((2.3, 0.35), 7.55, 3.85, fc="none", ec=C2, lw=1.5, ls="--"))
    ax.text(6.07, 4.3, "1~4주차: 필터에 들어갈 '측정값'을 믿을 수 있게 만든다", ha="center", fontsize=11,
            color=C2, weight="bold")
    return f


# --------------------------------------------------------------------------- 1. concepts
@fig("c03_two_clocks")
def two_clocks():
    """Measurement time vs arrival time, two clocks (audit 3.2, 3.2.1)."""
    f, ax = plt.subplots(figsize=(11.5, 4.8))
    blank(ax)
    ax.set_xlim(-0.5, 11)
    ax.set_ylim(-0.4, 4.6)
    # UTC axis
    ax.plot([0, 10.5], [3.6, 3.6], color=INK, lw=1.5)
    ax.text(-0.4, 3.6, "UTC\n(진짜 시각)", ha="right", va="center", fontsize=10)
    ax.plot([0, 10.5], [1.2, 1.2], color=INK, lw=1.5)
    ax.text(-0.4, 1.2, "기록 PC\n시계", ha="right", va="center", fontsize=10)
    # event
    te, ta = 2.0, 3.0
    ax.plot([te], [3.6], "o", color=C1, ms=11)
    ax.text(te, 4.05, "① GNSS가 위치를 잰 순간\n(stamp = 측정 시각)", ha="center", fontsize=10, color=INK)
    ax.plot([ta], [3.6], "o", color=C2, ms=11)
    ax.text(ta + 0.15, 3.05, "② PC에 도착\n(전송 지연)", ha="left", fontsize=10)
    arrow(ax, te + 0.15, 3.6, ta - 0.15, 3.6, color=C2, lw=2)
    # PC clock reading
    D = 5.0
    ax.plot([ta + D], [1.2], "s", color=C2, ms=11)
    ax.text(ta + D, 0.55, "③ PC 시계로 찍힌 기록 시각\n= UTC + 지연 + Δ", ha="center", fontsize=10)
    ax.plot([ta, ta], [3.45, 1.2], color=MUTED, ls=":", lw=1.2)
    arrow(ax, ta, 1.55, ta + D - 0.2, 1.55, color=C7, lw=2)
    ax.text(ta + D / 2, 1.75, "Δ = PC 시계 − UTC  (20190428: 2.29 s,  MU1: 0)", ha="center", fontsize=10.5,
            color=C7, weight="bold")
    ax.text(5.25, -0.3, "기록 시각 − 측정 시각 = 지연 + Δ   →   지연 ≥ 0 이므로  Δ ≤ (기록 − 측정)의 최솟값",
            ha="center", fontsize=11, weight="bold", color=INK)
    return f


@fig("c04_frames")
def frames():
    """RFU (Xsens) vs FLU (REP-103 base_link); A_T_B convention (audit 3.3, 3.6; time_sync 1)."""
    f = plt.figure(figsize=(11.5, 6.2))
    gs = f.add_gridspec(2, 3, height_ratios=[3.2, 1.6], width_ratios=[1, 1, 1.25])

    def car(ax, title, xdir, ydir):
        blank(ax)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.1, 2.3)
        ax.set_aspect("equal")
        ax.add_patch(Polygon([(-0.8, -1.6), (0.8, -1.6), (0.8, 1.1), (0, 1.7), (-0.8, 1.1)],
                             fc="#f2f2f2", ec=INK2, lw=1.5))
        for d, c, lab in [(xdir, BAD, "x"), (ydir, GOOD, "y")]:
            d = np.array(d, float)
            arrow(ax, 0, 0, *(1.25 * d), color=c, lw=2.5)
            perp = np.array([d[1], -d[0]]) if d[0] == 0 else np.array([-d[1], d[0]]) + np.array([0, -0.0])
            pos = 0.95 * d + 0.32 * (np.array([1, 0]) if d[0] == 0 else np.array([0, -1]))
            ax.text(*pos, lab, color=c,
                    fontsize=14, weight="bold", ha="center", va="center")
        ax.plot([0], [0], "o", color=C1, ms=9)
        ax.text(0, -1.95, "z = 위 (화면 밖으로)", ha="center", fontsize=9.5, color=C1)
        ax.set_title(title, fontsize=11.5)

    car(f.add_subplot(gs[0, 0]), "IMU (Xsens) = RFU\nx 오른쪽 · y 앞 · z 위", (1, 0), (0, 1))
    car(f.add_subplot(gs[0, 1]), "base_link (ROS REP-103) = FLU\nx 앞 · y 왼쪽 · z 위", (0, 1), (-1, 0))
    ax = f.add_subplot(gs[0, 2])
    blank(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.text(0, 9.2, "RFU → FLU: z축으로 90° 회전", fontsize=11.5, weight="bold")
    ax.text(0, 7.6, "base_link_T_imu_link", fontsize=11, family="monospace")
    ax.text(0, 6.4, "R = [[ 0, 1, 0],", fontsize=11, family="monospace")
    ax.text(0, 5.4, "     [-1, 0, 0],", fontsize=11, family="monospace")
    ax.text(0, 4.4, "     [ 0, 0, 1]]", fontsize=11, family="monospace")
    ax.text(0, 2.8, "x_b = y_i  (앞 = IMU의 y)", fontsize=10.5, color=INK2)
    ax.text(0, 1.8, "y_b = −x_i (왼쪽 = IMU의 −x)", fontsize=10.5, color=INK2)
    ax = f.add_subplot(gs[1, :])
    blank(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    box(ax, 0.05, 0.1, 9.9, 2.8, "", fc="#fff6ef", ec=C2)
    ax.text(0.3, 2.3, "A_T_B = 'B 좌표로 표현된 점을 A 좌표로 옮기는 변환':  x_A = R · x_B + t   (tf2와 같은 규약)",
            fontsize=11, weight="bold", va="center")
    ax.text(0.3, 1.45, "프로젝트 config 이름 규칙: <부모>_T_<자식>   예) base_link_T_imu_link, imu_link_T_velo_link",
            fontsize=10.5, va="center")
    ax.text(0.3, 0.65, "주의: 이름만 믿으면 안 된다. UrbanNav 2019 yaml의 body_T_LiDAR는 실제로 반대 방향이었다 (3장)",
            fontsize=10.5, va="center", color=BAD)
    return f


@fig("c05_heights")
def heights():
    """Ellipsoid height vs MSL height (audit 3.7.1, 4.7): h = H + N."""
    f, ax = plt.subplots(figsize=(10.5, 5.2))
    blank(ax)
    x = np.linspace(0, 10, 300)
    ell = np.full_like(x, 0.8)
    geoid = 1.9 + 0.25 * np.sin(x * 0.7)
    terr = geoid + 0.7 + 0.45 * np.exp(-((x - 6.0) / 1.2) ** 2) + 0.08 * np.sin(3 * x)
    ax.fill_between(x, 0, terr, color="#f3eee6", zorder=0)
    ax.plot(x, ell, color=C1, lw=2.2)
    ax.plot(x, geoid, color=C3, lw=2.2, ls="--")
    ax.plot(x, terr, color=INK2, lw=1.5)
    bb = dict(fc="white", ec="none", pad=1.5)
    ax.text(0.15, 0.45, "타원체 (WGS84, 수학적 모양)", color=C1, fontsize=10.5, bbox=bb)
    ax.text(0.15, 1.35, "지오이드 ≈ 평균 해수면 (중력 기준)", color=C3, fontsize=10.5, bbox=bb)
    ax.text(0.15, 3.05, "지표", color=INK2, fontsize=10.5)
    xp = 6.0
    i = np.argmin(abs(x - xp))
    yp = terr[i] + 0.75
    ax.plot([xp], [yp], "v", color=C2, ms=14)
    ax.text(xp, yp + 0.3, "GNSS 안테나", fontsize=10.5, color=C2, ha="center", va="bottom")
    for x0, y0, y1, lab, c in [(xp - 0.9, ell[i], yp, "h 타원체고", C1), (xp + 0.9, geoid[i], yp, "H 해수면고", C3),
                               (xp + 2.6, ell[i], geoid[i], "N 지오이드고", C7)]:
        ax.annotate("", xy=(x0, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<->", color=c, lw=1.8))
        ax.text(x0 + 0.1, (y0 + y1) / 2, lab, color=c, fontsize=10.5, va="center", bbox=bb)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.text(0.1, 5.25, "h = H + N", fontsize=15, weight="bold")
    ax.text(0.1, 4.8, "홍콩: N ≈ −1.6 ~ −2.2 m  →  같은 점이라도 기준면이 다르면 높이가 2 m 다르게 나온다",
            fontsize=10.5)
    ax.text(0.1, 4.4, "u-blox fix = h,  2019 정답(INSPVAX) = H,  MU1 정답 = h,  NMEA GGA = H 와 N 따로",
            fontsize=10.5, color=INK2)
    return f


@fig("c06_imu_specific_force")
def imu_force():
    """What an accelerometer measures at rest (audit 2.6, 3.6; time_sync 5)."""
    f, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axs[0]
    blank(ax)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.5, 2.6)
    ax.set_aspect("equal")
    th = np.radians(12)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = np.array([(-1.2, -0.3), (1.2, -0.3), (1.2, 0.3), (-1.2, 0.3)]) @ R.T
    ax.add_patch(Polygon(pts, fc="#f2f2f2", ec=INK2, lw=1.5))
    ax.plot([-2.2, 2.2], [-2.2 * np.tan(th) - 0.32, 2.2 * np.tan(th) - 0.32], color=INK2, lw=1)
    arrow(ax, 0, 0, 0, 2.0, color=C1, lw=2.5)
    ax.text(0.12, 1.95, "측정값 f = +g 위쪽\n(중력의 반작용)", color=C1, fontsize=10.5, va="top")
    fx = np.array([1, 0]) @ R.T * (9.8 * np.sin(th)) / 9.8 * 2.0
    arrow(ax, 0, 0, *(R @ np.array([1.6 * np.sin(th) * 2, 0])), color=C2, lw=2)
    ax.text(0.9, -0.15, "앞 축 성분\n= g·sin(pitch)", color=C2, fontsize=10, va="top")
    ax.set_title("정지해 있어도 가속도계는 ≈ 9.79 m/s²를 잰다", fontsize=12)
    ax.text(0, -1.35, "기울면 그 성분이 앞/옆 축에 새어 나온다 → 정지 구간으로 roll·pitch 추정", ha="center",
            fontsize=9.5, color=INK2)
    del fx
    ax = axs[1]
    blank(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_title("그래서 실데이터에서 확인한 것", fontsize=12)
    rows = [("중력 포함?", "KITTI az +9.795, UrbanNav 정지 |a| 9.79", GOOD),
            ("단위", "gyro 정답 yaw rate 대비 기울기 1.00 → rad/s", GOOD),
            ("축", "전방 가속 → +y, yaw → +z, 구심 → −x ⇒ RFU", GOOD),
            ("gyro bias", "MU1 z −0.0025 rad/s → 785 s에 yaw ≈ 110° 누적", WARN),
            ("기울기 vs bias", "MU1 pitch 정지 10번 모두 ≈ −0.65° → 장착? acc bias?", WARN)]
    for k, (a, b, c) in enumerate(rows):
        y = 5.0 - k * 1.05
        ax.add_patch(Circle((0.35, y), 0.14, color=c))
        ax.text(0.7, y + 0.18, a, fontsize=10.5, weight="bold", va="center")
        ax.text(0.7, y - 0.27, b, fontsize=10, color=INK2, va="center")
    return f


@fig("c18_imu_noise_sqrtfs")
def noise():
    """Discrete std vs sample rate (audit 3.6, 4.4): std per sample = density x sqrt(fs)."""
    f, ax = plt.subplots(figsize=(9.5, 4.6))
    groups = ["20190428\n(100 Hz)", "MU1\n(400 Hz)"]
    lo = [0.0051, 0.0099]
    hi = [0.0061, 0.0113]
    yml = [0.0074, 0.0103]
    xs = np.array([0, 1])
    for x, l, h in zip(xs, lo, hi):
        ax.add_patch(Rectangle((x - 0.18, l), 0.36, h - l, fc=C1, ec="none", alpha=0.85))
    ax.scatter(xs + 0.32, yml, marker="D", s=60, color=C2, zorder=3)
    ax.text(0 + 0.42, yml[0], "yaml _n 0.0074", va="center", fontsize=10, color=INK)
    ax.text(1 + 0.42, yml[1], "yaml _n 0.0103", va="center", fontsize=10, color=INK)
    ax.text(0, hi[0] + 0.0004, "정지 구간 std\n0.0051~0.0061", ha="center", fontsize=10)
    ax.text(1, hi[1] + 0.0004, "정지 구간 std\n0.0099~0.0113", ha="center", fontsize=10)
    ax.set_xticks(xs, groups)
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(0, 0.016)
    ax.set_ylabel("gyro 샘플당 std [rad/s]")
    ax.set_title("같은 IMU인데 400 Hz가 2배 시끄럽다 = √(400/100)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.text(1.88, 0.0012, "연속 밀도 σc [rad/s/√Hz] = 샘플 std / √fs ≈ 5.1e-4 (둘 다 같음)\n"
            "→ yaml _n 은 '샘플당 std'. 연속 밀도로 쓰면 Q가 √fs배(10배·20배) 틀린다",
            ha="right", fontsize=10, color=INK2, bbox=dict(fc="white", ec="none"))
    return f


# --------------------------------------------------------------------------- 2. KITTI
@fig("c07_kitti_oxts")
def kitti_oxts():
    """Re-render the report 2.2.1 figure (snapshot values) into the lecture folder."""
    out = OUT / "c07_kitti_oxts.png"
    subprocess.run([sys.executable, str(ROOT / "scripts/audit/plot_oxts_anomaly.py"), "--snapshot", str(out)],
                   check=True)
    return None


@fig("c08_sync_vs_extract")
def sync_vs_extract():
    """KITTI sync vs extract (audit 2.3)."""
    f, ax = plt.subplots(figsize=(11.5, 3.9))
    t_l = np.arange(0, 0.35, 0.10327) + 0.0213
    t_i = np.arange(0, 0.42, 0.01)
    ax.vlines(t_i, 1.6, 2.0, color=C1, lw=1.5)
    ax.vlines(t_l, 0.6, 1.0, color=C2, lw=3)
    pick = [t_i[np.argmin(abs(t_i - t))] for t in t_l]
    ax.vlines(pick, 1.55, 2.05, color=C2, lw=3)
    for t, p in zip(t_l, pick):
        ax.plot([t, p], [1.0, 1.55], color=C2, lw=1, ls=":")
    ax.text(-0.01, 1.8, "extract: OXTS 100 Hz\n(1648개)", ha="right", va="center", fontsize=10.5)
    ax.text(-0.01, 0.8, "LiDAR 9.684 Hz", ha="right", va="center", fontsize=10.5)
    ax.text(0.425, 1.8, "sync = LiDAR마다 가장 가까운 OXTS\n1개만 남김 (154개, 10 Hz)", va="center",
            fontsize=10.5, color=C2)
    ax.set_xlim(-0.18, 0.62)
    ax.set_ylim(0.3, 2.4)
    ax.set_yticks([])
    ax.set_xlabel("시간 [s]")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.spines["left"].set_visible(False)
    ax.set_title("sync 폴더는 IMU의 90%를 버리고, 역순·gap 문제를 '가린다' → ESKF 입력은 extract", loc="left")
    return f


# --------------------------------------------------------------------------- 3. UrbanNav 2019
@fig("c09_delta_bound")
def delta_bound():
    """Record time - body UTC per message (audit 3.2.1) + xcorr Delta (3.6)."""
    msgs = ["ublox NavPVT", "novatel BESTPOS", "novatel CORRIMUDATA", "novatel INSCOV", "novatel INSPVAX"]
    mn = [2352.6, 2396.6, 2386.1, 2657.0, 2821.5]
    md = [2390, 2400, 2495, 2766, 2930]
    f, ax = plt.subplots(figsize=(11, 4.8))
    y = np.arange(len(msgs))[::-1]
    for yi, a, b in zip(y, mn, md):
        ax.plot([a, b], [yi, yi], color=MUTED, lw=6, solid_capstyle="round")
        ax.plot([a], [yi], "o", color=C1, ms=9, zorder=3)
        ax.plot([b], [yi], "o", color=MUTED, ms=7, zorder=3)
        ax.text(b + 12, yi, f"최소 {a:.1f} / 중앙 {b}", va="center", fontsize=10)
    ax.axvline(2293, color=C2, lw=2)
    ax.text(2288, -0.75, "Δ = 2293 ms (IMU 교차상관)", ha="right", va="center", fontsize=10, color=C2)
    ax.axvline(2352.6, color=C1, lw=1.2, ls="--")
    ax.text(2357, -0.75, "상한 2352.6 ms", fontsize=10, color=C1, va="center")
    ax.set_yticks(y, msgs)
    ax.set_xlim(2080, 3080)
    ax.set_ylim(-1.0, len(msgs) - 0.1)
    ax.set_xlabel("기록 시각 − 메시지 본문 UTC 시각 [ms]  (= 지연 + Δ)")
    ax.set_title("지연 ≥ 0 이므로 가장 작은 값이 Δ의 상한, 교차상관이 그 아래에서 Δ를 찾았다", loc="left")
    ax.grid(axis="y", visible=False)
    return f


@fig("c10_delta_drift")
def delta_drift():
    """Segment-wise Delta (audit 3.6, urbannav_delta_drift.py --segments 4)."""
    seg = np.arange(4)
    A = [2371.7, 2352.6, 2362.7, 2361.3]
    B = [2295, 2294, 2301, 2289]
    f, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(seg, A, "o-", color=C1, ms=8)
    ax.plot(seg, B, "o-", color=C2, ms=8)
    ax.text(3.12, A[-1], "A: ublox (기록 − UTC) 최소\n= Δ 상한", va="center", fontsize=10)
    ax.text(3.12, B[-1], "B: yaw-rate 교차상관 Δ", va="center", fontsize=10)
    for s, a, b in zip(seg, A, B):
        ax.annotate("", xy=(s, b + 3), xytext=(s, a - 3), arrowprops=dict(arrowstyle="<->", color=MUTED))
        ax.text(s + 0.06, (a + b) / 2, f"{a - b:.0f} ms", fontsize=9.5, color=INK2, va="center")
    ax.set_xticks(seg, [f"구간 {i}\n(~122 s)" for i in seg])
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(2270, 2390)
    ax.set_ylabel("[ms]")
    ax.set_title("8분 동안 Δ 변화 ≤ 8 ms (5 m/s에서 4 cm) → 상수 Δ = 2.29 s", loc="left")
    return f


@fig("c11_gt_quality")
def gt_quality():
    """Ground truth quality mix (audit 3.5, 4.6)."""
    f, ax = plt.subplots(figsize=(11, 3.6))
    data = [("20190428\n실시간 SPAN", [("RTK fixed", 90), ("PSR diff", 286), ("single", 62), ("INS만", 49)]),
            ("MU1\nIE 후처리", [("Q1 fixed", 56), ("Q2", 590), ("Q3", 125), ("Q4", 16)])]
    cols = [SEQ[4], SEQ[2], SEQ[1], SEQ[0]]
    for row, (lab, parts) in enumerate(data):
        y = 1 - row
        tot = sum(n for _, n in parts)
        x = 0
        for k, ((name, n), c) in enumerate(zip(parts, cols)):
            w = 100 * n / tot
            ax.barh(y, w - 0.4, left=x + 0.2, color=c, height=0.62, edgecolor="none")
            if w > 9:
                ax.text(x + w / 2, y, f"{name}\n{w:.0f}%", ha="center", va="center", fontsize=9.5,
                        color="white" if k < 2 else INK)
            else:
                ax.text(x + w / 2, y + 0.42, f"{name} {w:.0f}%", ha="center", va="bottom", fontsize=9,
                        color=INK)
            x += w
    ax.set_yticks([1, 0], [d[0] for d in data])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlabel("epoch 비율 [%]")
    ax.grid(False)
    ax.set_title("'정답'도 cm급은 일부뿐 → 정확도 비교는 품질별로 나눠서", loc="left")
    return f


@fig("c12_lidar_extrinsic")
def lidar_extrinsic():
    """yaml body_T_LiDAR read as named vs inverted (audit 3.3.1).
    Fact from data: the vehicle moves along LiDAR -x (BEV phase correlation, 43 straight pairs)."""
    f, axs = plt.subplots(1, 2, figsize=(11.5, 5.6))

    def car(ax, title, lx, ok, verdict):
        blank(ax)
        ax.set_xlim(-2.8, 2.8)
        ax.set_ylim(-3.1, 2.6)
        ax.set_aspect("equal")
        ax.add_patch(Polygon([(-0.8, -1.6), (0.8, -1.6), (0.8, 1.1), (0, 1.7), (-0.8, 1.1)],
                             fc="#f2f2f2", ec=INK2, lw=1.5))
        ax.text(0, 1.95, "차량 앞 (IMU +y)", ha="center", fontsize=9.5, color=INK2)
        ax.add_patch(Circle((0, 0), 0.3, fc="white", ec=INK, lw=1.5, zorder=3))
        wb = dict(fc="white", ec="none", pad=1.0)
        ax.text(0.4, 0.0, "LiDAR", fontsize=9.5, va="center", color=INK, bbox=wb, zorder=4)
        arrow(ax, 0, -0.32 * lx, 0, 1.25 * lx, color=BAD, lw=2.5)
        ax.text(-0.25, 1.0 * lx, "LiDAR +x", color=BAD, fontsize=10, ha="right", va="center", bbox=wb,
                zorder=4)
        mv = -lx  # vehicle motion = LiDAR -x
        arrow(ax, 1.9, -0.9 * mv, 1.9, 1.0 * mv, color=C1, lw=3)
        ax.text(2.05, 1.0 * mv + (0.25 if mv > 0 else -0.25), "이동", color=C1, fontsize=10,
                va="center")
        ax.text(0, -2.3, "데이터: 차는 LiDAR −x 방향으로 움직였다", ha="center", fontsize=10, color=INK)
        ax.text(0, -2.85, verdict, ha="center", fontsize=10.5, color=GOOD if ok else BAD, weight="bold")
        ax.set_title(title, fontsize=11.5)

    car(axs[0], "① yaml 이름대로: body_T_LiDAR = Rz(+90°)", +1, False,
        "✗ 차가 후진한 셈 + LiDAR가 IMU보다 아래")
    car(axs[1], "② 반대로 읽기: 실제 Rz(−90°), t_z +0.28", -1, True,
        "✓ 전진 + LiDAR가 IMU보다 0.28 m 위 (지면 높이 2.00 m)")
    return f


@fig("c13_altitude_sign")
def altitude_sign():
    """Vertical error vs datum explanation (audit 3.7, 3.7.1)."""
    f, ax = plt.subplots(figsize=(9.5, 4.4))
    labs = ["기준면 차이만으로\n예상되는 값 (N)", "관측: u-blox − 정답\n(전체 중앙값)"]
    v = [-2.2, 8.08]
    cols = [C7, C1]
    ax.bar([0, 1], v, color=cols, width=0.5)
    for x, val in zip([0, 1], v):
        ax.text(x, val + (0.5 if val > 0 else -0.5), f"{val:+.2f} m", ha="center",
                va="bottom" if val > 0 else "top", fontsize=11, weight="bold")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks([0, 1], labs)
    ax.set_ylim(-5, 11)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("수직 차이 [m]")
    ax.text(1.45, 6.5, "부호가 반대\n→ 기준면은 원인이 아니다\n→ 원인: u-blox 수직 오차\n   (도심 다중경로)",
            fontsize=10.5, va="top", bbox=dict(fc="white", ec="none"))
    ax.grid(axis="x", visible=False)
    ax.text(1.45, -1.0, "그래도 기준면 차이는 실재\n→ 변환기에서 전부\n   타원체고로 통일", fontsize=10.5,
            va="top", color=INK2, bbox=dict(fc="white", ec="none"))
    ax.set_title("예상과 '크기'만 비교하지 말고 '부호'도 대조한다", loc="left")
    return f


# --------------------------------------------------------------------------- 4. MU1
@fig("c14_gnss_receivers")
def gnss_receivers():
    """MU1 NMEA receivers vs IE ground truth (audit 4.7)."""
    rec = ["u-blox F9P", "F9P splitter", "u-blox M8T"]
    med = [2.41, 3.44, 36]
    p90 = [4.32, 5.51, 220]
    f, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(3)[::-1]
    for yi, a, b in zip(y, med, p90):
        ax.plot([a, b], [yi, yi], color=MUTED, lw=6, solid_capstyle="round")
        ax.plot([a], [yi], "o", color=C1, ms=10, zorder=3)
        ax.plot([b], [yi], "o", color=C2, ms=8, zorder=3)
        ax.text(b * 1.15, yi, f"중앙 {a} / p90 {b} m", va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_yticks(y, rec)
    ax.set_ylim(-0.6, 2.9)
    ax.set_xlabel("수평 오차 [m] (log)")
    ax.plot([], [], "o", color=C1, label="중앙값")
    ax.plot([], [], "o", color=C2, label="p90")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="y", visible=False)
    ax.set_title("입력 GNSS = F9P만 (GST σ가 정직, 단 131 s 공백은 'GNSS 단절 실험'으로 유지)", loc="left",
                 fontsize=12)
    return f


# --------------------------------------------------------------------------- 5. weeks 3-4
@fig("c15_tf_trees")
def tf_trees():
    """TF trees of both sequences (time_sync 1, config extrinsics)."""
    f, axs = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, title, yaw, gnss in [(axs[0], "20190428", 180, "gnss_link  t = 0\n(레버암 미제공)"),
                                 (axs[1], "Medium-Urban-1", 90, "gnss_link\n(0.86, 0, −0.31) m")]:
        blank(ax)
        ax.set_xlim(-0.4, 10.4)
        ax.set_ylim(0, 6)
        ax.set_title(title, fontsize=12)
        box(ax, 3.5, 4.6, 3.0, 0.9, "base_link (FLU)", fc="#eaf2fc", weight="bold")
        kids = [(-0.2, "imu_link\nRFU, 원점 같음"), (3.4, "velo_link\nt z +0.28"), (7.0, gnss)]
        for x, lab in kids:
            box(ax, x, 2.6, 3.2, 1.1, lab, fs=9.5)
            arrow(ax, 5.0, 4.6, x + 1.6, 3.7)
        # lidar heading sketch
        cx, cy = 5.0, 0.95
        ax.add_patch(Polygon([(cx - 0.35, cy - 0.7), (cx + 0.35, cy - 0.7), (cx + 0.35, cy + 0.45),
                              (cx, cy + 0.75), (cx - 0.35, cy + 0.45)], fc="#f2f2f2", ec=INK2))
        d = {180: (0, -1), 90: (1, 0)}[yaw]
        arrow(ax, cx, cy, cx + 1.0 * d[0], cy + 0.75 * d[1] * 1.0, color=BAD, lw=2.2)
        txt = {180: "LiDAR x = 차량 뒤\n(yaw 180°)", 90: "LiDAR x = 차량 오른쪽\n(yaw −90°)"}[yaw]
        ax.text(cx + 1.6, cy, txt, fontsize=9.5, va="center", color=BAD)
    f.subplots_adjust(top=0.82)
    f.suptitle("같은 HDL-32E인데 장착 방향이 다르다 → TF를 빼먹으면 2019에서 전진이 후진으로", fontsize=12.5,
               weight="bold", x=0.02, ha="left")
    return f


@fig("c16_time_buffer")
def time_buffer():
    """TimeBuffer query states (time_sync 3)."""
    f, ax = plt.subplots(figsize=(11.5, 3.9))
    blank(ax)
    ax.set_xlim(-0.5, 12)
    ax.set_ylim(-1.6, 2.6)
    ts = list(np.arange(1.5, 5.0, 0.5)) + list(np.arange(6.5, 10.0, 0.5))
    ax.plot([0, 11], [1, 1], color=INK2, lw=1)
    ax.vlines(ts, 0.8, 1.2, color=C1, lw=2)
    ax.text(-0.4, 1, "IMU\n버퍼", ha="right", va="center", fontsize=10)
    ax.add_patch(Rectangle((4.5, 0.7), 2.0, 0.6, fc="none", ec=BAD, ls="--", lw=1.5))
    ax.text(5.5, 1.5, "구멍 > max_gap(20 ms)", ha="center", fontsize=9.5, color=BAD)
    ax.add_patch(Rectangle((0, 0.7), 1.5, 0.6, fc="#eeeeee", ec="none"))
    ax.text(0.75, 1.5, "horizon 밖\n(지워짐)", ha="center", fontsize=9.5, color=INK2)
    q = [(0.6, "TOO_OLD", INK2), (2.75, "OK (보간)", GOOD), (5.5, "GAP", BAD), (10.6, "NOT_YET", WARN)]
    for x, lab, c in q:
        arrow(ax, x, -0.35, x, 0.65, color=c, lw=2)
        ax.text(x, -0.65, lab, ha="center", fontsize=10, color=c, weight="bold")
    ax.text(9.5, 1.5, "최신 IMU", ha="center", fontsize=9.5, color=INK2)
    ax.text(5.5, -1.35, "측정이 도착하면 그 stamp에서 IMU를 보간한다. 시각은 int ns (float64는 1.5e18 ns에서 ~256 ns 해상도)",
            ha="center", fontsize=10, color=INK2)
    ax.text(5.5, 2.3, "MU1 IMU 구멍 최대 10.2 ms → max_gap을 3T(7.5 ms) 대신 절대 20 ms로", ha="center",
            fontsize=10.5, weight="bold")
    return f


@fig("c17_fixed_lag_sync")
def fixed_lag():
    """Fixed-lag synchronizer (time_sync 4)."""
    f, ax = plt.subplots(figsize=(11.5, 4.8))
    blank(ax)
    ax.set_xlim(-0.6, 12)
    ax.set_ylim(-1.2, 4.2)
    now, L = 10.0, 2.5
    wm = now - L
    for y, lab in [(3, "IMU"), (2, "LiDAR"), (1, "GNSS")]:
        ax.plot([0, 11], [y, y], color=GRID, lw=1)
        ax.text(-0.3, y, lab, ha="right", va="center", fontsize=10.5)
    ax.vlines(np.arange(0.3, 10.0, 0.25), 2.85, 3.15, color=C1, lw=1.2)
    for t in [1.0, 3.5, 6.0, 8.5]:
        ax.plot([t], [2], "s", color=C3, ms=9)
    for t, lat in [(2.2, 1.7), (5.2, 1.0), (8.2, 1.1)]:
        ax.plot([t], [1], "o", color=C2, ms=9)
        ax.annotate("", xy=(t + lat, 0.55), xytext=(t, 0.9),
                    arrowprops=dict(arrowstyle="-|>", color=C2, lw=1.2, ls=":"))
        ax.text(t + lat, 0.35, "도착", ha="center", fontsize=9, color=C2)
    ax.plot([now, now], [0.1, 3.55], color=INK, lw=1.5)
    ax.text(now, 3.75, "now", ha="center", fontsize=10.5)
    ax.plot([wm, wm], [0.1, 3.55], color=C7, lw=2)
    ax.text(wm, 3.75, "watermark = now − L", ha="center", fontsize=10.5, color=C7)
    ax.add_patch(Rectangle((0, 0.6), wm, 2.75, fc=C7, alpha=0.06, ec="none"))
    ax.text(wm / 2, -0.25, "확정 구간: stamp 순서대로 필터에 투입", ha="center", fontsize=10.5, color=C7,
            weight="bold")
    ax.text(wm + L / 2, -0.25, "예측만 (IMU 적분)", ha="center", fontsize=10.5, color=INK2)
    ax.text(5.6, -0.9, "도착 순서대로 처리하면 2019 GNSS의 75.8%가 과거 측정(OOSM, 최대 115 ms)."
            "  필요 L: 2019 172 ms, MU1 35 ms  →  L = 250 ms",
            ha="center", fontsize=10, color=INK)
    return f


@fig("c19_four_steps")
def four_steps():
    """walkthrough 0: the method used in every step."""
    f, ax = plt.subplots(figsize=(11.5, 3.2))
    blank(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    steps = [("① 질문", "이 출력이 답하려는\n질문은?"), ("② 예상", "숫자 보기 전에\n'정상이면 이렇다'"),
             ("③ 비교", "다르면 거기가 발견.\n왜 다른지 설명"), ("④ 교차 확인", "독립된 다른 경로로\n같은 사실 재확인")]
    for i, (a, b) in enumerate(steps):
        x = 0.2 + i * 3.0
        box(ax, x, 0.4, 2.5, 2.3, "", fc="#eaf2fc")
        ax.text(x + 1.25, 2.15, a, ha="center", fontsize=13, weight="bold", color=C1)
        ax.text(x + 1.25, 1.15, b, ha="center", va="center", fontsize=10.5)
        if i < 3:
            arrow(ax, x + 2.55, 1.55, x + 2.95, 1.55, lw=2)
    return f


def main(argv):
    want = set(argv)
    for name, fn in FIGS.items():
        if want and not any(name.startswith(w) for w in want):
            continue
        fg = fn()
        if fg is not None:
            print("wrote", save(fg, name))
        else:
            print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
