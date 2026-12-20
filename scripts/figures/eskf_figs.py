#!/usr/bin/env python3
"""Figures for the ESKF lecture (docs/lecture/eskf.html). Synthetic data only, fixed seeds.

    python scripts/figures/eskf_figs.py            # all -> docs/figures/lecture/e*.png
    python scripts/figures/eskf_figs.py e04 e10    # only these

Numbers that also appear in the slides (worked examples) are computed here and printed,
so the slide text and the figure cannot disagree silently.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (BAD, C1, C2, C3, C4, C7, GOOD, INK, INK2, MUTED, OUT,  # noqa: E402
                    arrow, blank, box, plt, save)

FIGS = {}
G = 9.79


def fig(name):
    def deco(f):
        FIGS[name] = f
        return f
    return deco


def gauss(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def ellipse(ax, mean, P, k=2.0, **kw):
    """k-sigma ellipse of a 2x2 covariance."""
    w, V = np.linalg.eigh(P)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    e = Ellipse(mean, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fill=False, **kw)
    ax.add_patch(e)
    return e


# ------------------------------------------------------------------ 1D simulation used by e02/e06/e07

def sim_1d(T=60.0, dt=0.01, gnss_dt=1.0, sig_gnss=3.0, acc_bias=0.05, acc_noise=0.05,
           outage=None, seed=1):
    """Car on a straight road. True accel: speed up, cruise, brake. IMU accel has bias+noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, T + 1e-9, dt)
    a = np.where(t < 10, 1.0, 0.0) + np.where((t > 40) & (t < 46), -1.0, 0.0)
    v = np.cumsum(a) * dt
    p = np.cumsum(v) * dt
    am = a + acc_bias + rng.normal(0, acc_noise / np.sqrt(dt) * np.sqrt(0.01), len(t))
    k = int(round(gnss_dt / dt))
    gi = np.arange(0, len(t), k)
    if outage:
        gi = gi[(t[gi] < outage[0]) | (t[gi] > outage[1])]
    z = p[gi] + rng.normal(0, sig_gnss, len(gi))
    return dict(t=t, a=a, v=v, p=p, am=am, gi=gi, z=z, dt=dt, sig=sig_gnss)


def dead_reckon(d):
    v = np.cumsum(d["am"]) * d["dt"]
    return np.cumsum(v) * d["dt"]


def kf_1d(d, q_acc=0.1, sig=None):
    """KF on [p, v] with measured accel as input; GNSS position updates. Returns p, v, P."""
    dt = d["dt"]
    sig = d["sig"] if sig is None else sig
    F = np.array([[1, dt], [0, 1]])
    B = np.array([0.5 * dt * dt, dt])
    Q = q_acc ** 2 * np.outer(B, B) / dt * 1.0  # white accel noise, PSD q_acc^2
    H = np.array([[1.0, 0.0]])
    R = np.array([[sig ** 2]])
    x = np.array([d["z"][0], 0.0])
    P = np.diag([sig ** 2, 1.0])
    gset = dict(zip(d["gi"], d["z"]))
    n = len(d["t"])
    X, PP = np.zeros((n, 2)), np.zeros((n, 2, 2))
    for i in range(n):
        if i > 0:
            x = F @ x + B * d["am"][i - 1]
            P = F @ P @ F.T + Q
        if i in gset:
            y = gset[i] - H @ x
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + (K @ y).ravel()
            P = (np.eye(2) - K @ H) @ P
        X[i], PP[i] = x, P
    return X, PP


# ------------------------------------------------------------------ 0. motivation

@fig("e01_imu_drift")
def imu_drift():
    """deadreckon_demo [C], [D] as curves (step 1 results)."""
    t = np.linspace(0.5, 60, 600)
    ba, bg = 0.1, 0.0017
    f, ax = plt.subplots(figsize=(8, 6.4))
    ax.plot(t, 0.5 * ba * t ** 2, color=C2, label="acc bias 0.1 m/s²  →  ½·b·t²")
    ax.plot(t, G * bg * t ** 3 / 6, color=BAD, label="gyro bias 0.0017 rad/s  →  g·b·t³/6")
    ax.axhspan(1, 6, color=C1, alpha=0.12, lw=0)
    ax.text(31, 1.6, "GNSS 오차 범위\n(수 m, 시간이 가도 안 커짐)", color=C1, fontsize=10.5)
    tc = 3 * ba / (G * bg)
    ax.axvline(tc, color=INK2, lw=1, ls=":")
    ax.text(tc + 0.6, 0.02, f"{tc:.0f} s: 역전", color=INK2, fontsize=10)
    for s_ in (10, 30, 60):
        ya, yg = 0.5 * ba * s_ * s_, G * bg * s_ ** 3 / 6
        ax.plot(s_, ya, "o", color=C2, ms=5)
        ax.plot(s_, yg, "o", color=BAD, ms=5)
        up, dn = (ya, yg) if ya > yg else (yg, ya)
        ax.text(s_ - 0.8, ya * (1.7 if ya > yg else 0.55), f"{ya:.3g} m", color=C2, fontsize=10,
                ha="right", va="center")
        ax.text(s_ + (-0.8 if yg > ya else 0.8), yg * (1.7 if yg > ya else 0.6), f"{yg:.3g} m",
                color=BAD, fontsize=10, ha="right" if yg > ya else "left", va="center")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 3000)
    ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlim(0, 64)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("위치 오차 (m, 로그 축)")
    ax.legend(loc="upper left")
    ax.set_title("IMU만 적분: bias가 t²·t³으로 커진다", loc="left")
    return f


# ------------------------------------------------------------------ 1. intuition

@fig("e02_tunnel_1d")
def tunnel():
    d = sim_1d(outage=(25, 40))
    dr = dead_reckon(d)
    X, P = kf_1d(d, q_acc=0.3)
    t = d["t"]
    f, axs = plt.subplots(2, 1, figsize=(8.5, 7.4), sharex=True,
                          gridspec_kw=dict(height_ratios=[1, 1]))
    ax = axs[0]
    ax.axvspan(25, 40, color=MUTED, alpha=0.25, lw=0)
    ax.text(32.5, 40, "터널\n(GNSS 없음)", ha="center", fontsize=10, color=INK2)
    ax.plot(t, dr - d["p"], color=C2, label="IMU만 (적분)")
    ax.plot(t[d["gi"]], d["z"] - d["p"][d["gi"]], ".", color=C1, ms=6, label="GNSS만 (측정)")
    ax.plot(t, X[:, 0] - d["p"], color=C3, lw=2.4, label="둘을 섞은 필터")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("위치 오차 (m)")
    ax.set_ylim(-12, 95)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("직선 도로 위 차 한 대: 각자 쓰면 문제, 섞으면 좋아진다", loc="left")
    ax = axs[1]
    ax.axvspan(25, 40, color=MUTED, alpha=0.25, lw=0)
    s = np.sqrt(P[:, 0, 0])
    ax.fill_between(t, -2 * s, 2 * s, color=C3, alpha=0.2, lw=0, label="필터가 말하는 ±2σ")
    ax.plot(t, X[:, 0] - d["p"], color=C3, lw=2)
    ax.plot(t[d["gi"]], d["z"] - d["p"][d["gi"]], ".", color=C1, ms=6)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-30, 30)
    ax.set_ylabel("위치 오차 (m)")
    ax.set_xlabel("시간 (s)")
    ax.legend(loc="upper left")
    ax.text(42, 18, "터널 안에서는 σ가 커지고,\n나오면 다시 줄어든다", fontsize=10, color=INK2)
    return f


@fig("e03_gauss")
def gauss_fig():
    x = np.linspace(-4, 4, 400)
    f, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(x, gauss(x, 0, 1), color=C1)
    ax.fill_between(x, gauss(x, 0, 1), where=np.abs(x) <= 2, color=C1, alpha=0.12, lw=0)
    ax.fill_between(x, gauss(x, 0, 1), where=np.abs(x) <= 1, color=C1, alpha=0.25, lw=0)
    ax.annotate("", xy=(1, 0.08), xytext=(-1, 0.08),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
    ax.text(0, 0.1, "±1σ 안: 68%", ha="center", fontsize=11)
    ax.annotate("", xy=(2, 0.015), xytext=(-2, 0.015),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2))
    ax.text(2.4, 0.06, "±2σ 안: 95%", fontsize=11, color=INK2)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels(["−3σ", "−2σ", "−σ", "평균 μ", "+σ", "+2σ", "+3σ"])
    ax.set_yticks([])
    ax.set_title("정규분포: '아마 μ 근처, 대략 ±σ 정도 틀릴 수 있음'", loc="left")
    return f


FUSE = dict(m1=100.0, s1=4.0, m2=106.0, s2=3.0)


def fuse(m1, s1, m2, s2):
    K = s1 ** 2 / (s1 ** 2 + s2 ** 2)
    return m1 + K * (m2 - m1), np.sqrt((1 - K) * s1 ** 2), K


@fig("e04_fuse")
def fuse_fig():
    m1, s1, m2, s2 = FUSE.values()
    m, s, K = fuse(m1, s1, m2, s2)
    print(f"  e04: K = {K:.2f}, fused = {m:.2f} ± {s:.2f}")
    x = np.linspace(85, 120, 500)
    f, ax = plt.subplots(figsize=(7.8, 6))
    ax.plot(x, gauss(x, m1, s1), color=C2, label=f"내 추측 (IMU 적분): {m1:.0f} ± {s1:.0f} m")
    ax.plot(x, gauss(x, m2, s2), color=C1, label=f"GNSS 측정: {m2:.0f} ± {s2:.0f} m")
    ax.plot(x, gauss(x, m, s), color=C3, lw=3, label=f"합친 결과: {m:.2f} ± {s:.1f} m")
    for mm, c in ((m1, C2), (m2, C1), (m, C3)):
        ax.axvline(mm, color=c, lw=1, ls="--")
    ax.set_yticks([])
    ax.set_xlabel("위치 (m)")
    ax.legend(loc="upper left")
    ax.set_title("σ가 작은 쪽으로 더 끌려가고, 결과는 둘보다 좁다",
                 loc="left", fontsize=12)
    return f


# ------------------------------------------------------------------ 2. 1D KF cycle

@fig("e05_cycle")
def cycle():
    x = np.linspace(85, 135, 500)
    f, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    m0, s0 = 100.0, 2.0
    v, dt, sq = 10.0, 1.0, 3.0
    m1, s1 = m0 + v * dt, np.sqrt(s0 ** 2 + sq ** 2)
    mz, sz = 113.0, 3.0
    m2, s2, K = fuse(m1, s1, mz, sz)
    print(f"  e05: predict {m1:.0f} ± {s1:.2f}; K = {K:.2f}; update {m2:.2f} ± {s2:.2f}")
    ax = axs[0]
    ax.plot(x, gauss(x, m0, s0), color=C3, lw=2.5)
    ax.set_title(f"① 지금: {m0:.0f} ± {s0:.0f} m", fontsize=12)
    ax = axs[1]
    ax.plot(x, gauss(x, m0, s0), color=MUTED, lw=1.5, ls="--")
    ax.plot(x, gauss(x, m1, s1), color=C2, lw=2.5)
    ax.annotate("", xy=(m1, 0.215), xytext=(m0, 0.215),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))
    ax.text((m0 + m1) / 2, 0.222, "v·dt = 10 m 이동", ha="center", fontsize=10, color=INK2)
    ax.set_title(f"② 예측: {m1:.0f} ± {s1:.1f} m (넓어짐)", fontsize=12)
    ax = axs[2]
    ax.plot(x, gauss(x, m1, s1), color=C2, lw=1.5, ls="--", label="예측")
    ax.plot(x, gauss(x, mz, sz), color=C1, lw=1.5, ls="--", label="GNSS 113 ± 3")
    ax.plot(x, gauss(x, m2, s2), color=C3, lw=2.5, label="갱신 결과")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"③ 갱신: {m2:.1f} ± {s2:.1f} m (좁아짐)", fontsize=12)
    for a in axs:
        a.set_yticks([])
        a.set_xlabel("위치 (m)")
    axs[0].set_ylim(0, 0.24)
    return f


@fig("e06_sawtooth")
def sawtooth():
    d = sim_1d(T=20.0)
    X, P = kf_1d(d)
    t = d["t"]
    s = np.sqrt(P[:, 0, 0])
    f, ax = plt.subplots(figsize=(8, 6))
    ax.plot(t, s, color=C3)
    for i in d["gi"][1:8]:
        ax.annotate("", xy=(t[i], s[i]), xytext=(t[i], s[i - 1]),
                    arrowprops=dict(arrowstyle="-|>", color=C1, lw=1.2))
    ax.text(3.2, s[int(3.0 / d["dt"]) - 1] + 0.25, "GNSS가 오면 뚝 떨어짐 (갱신)", color=C1,
            fontsize=10.5)
    ax.text(6, 3.0, "그 사이엔 예측만 하니까 조금씩 커짐 (Q 때문)", color=C3, fontsize=10.5)
    ax.set_ylim(0, 3.6)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("위치 σ (m)")
    ax.set_title("필터의 위치 σ: 톱니 모양 → 몇 초 뒤 정상 상태",
                 loc="left", fontsize=12)
    return f


@fig("e07_qr_tuning")
def qr_tuning():
    d = sim_1d(T=60.0, acc_bias=0.0, seed=4, gnss_dt=0.2)
    # pretend the filter has no accelerometer: constant-velocity model, so Q must cover maneuvers
    d0 = dict(d, am=np.zeros_like(d["am"]))
    t = d["t"]
    f, ax = plt.subplots(figsize=(8.5, 7))
    ax.plot(t[d["gi"]], d["z"] - d["p"][d["gi"]], ".", color=MUTED, ms=6, label="GNSS 측정")
    for q, c, lab in ((0.03, C2, "Q 너무 작음: 모델만 믿음 → 늦게 따라감"),
                      (1.0, C3, "Q 적당"),
                      (100.0, C7, "Q 너무 큼: 측정만 믿음 → GNSS처럼 튐")):
        X, _ = kf_1d(d0, q_acc=q)
        e = X[:, 0] - d["p"]
        print(f"  e07: q={q}: rms {np.sqrt(np.mean(e ** 2)):.2f} m")
        ax.plot(t, e, color=c, lw=2 if q == 1.0 else 1.6, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvspan(0, 10, color=C4, alpha=0.1, lw=0)
    ax.axvspan(40, 46, color=C4, alpha=0.1, lw=0)
    ax.text(0.5, -18, "가속 구간", fontsize=10, color=INK2)
    ax.text(40.3, -18, "감속", fontsize=10, color=INK2)
    ax.set_ylim(-20, 20)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("위치 오차 (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, fontsize=10)
    ax.set_title("등속 모델 + 5 Hz GNSS(σ 3 m): Q에 따라 지연 vs 떨림", loc="left")
    return f


# ------------------------------------------------------------------ 3. matrix KF

@fig("e08_ellipse")
def ellipse_fig():
    rng = np.random.default_rng(2)
    f, axs = plt.subplots(2, 1, figsize=(7.2, 7.6), layout="constrained")
    Ps = [np.diag([4.0, 1.0]), np.array([[4.0, 1.6], [1.6, 1.0]])]
    titles = ["상관 없음: P = [[4, 0], [0, 1]]", "상관 있음: P = [[4, 1.6], [1.6, 1]]"]
    for ax, P, ti in zip(axs, Ps, titles):
        s = rng.multivariate_normal([0, 0], P, 400)
        ax.plot(s[:, 0], s[:, 1], ".", color=C1, alpha=0.35, ms=4)
        ellipse(ax, (0, 0), P, 1, color=C3, lw=2)
        ellipse(ax, (0, 0), P, 2, color=C3, lw=1.5, ls="--")
        ax.set_xlim(-7, 7)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_xlabel("위치 오차 δp (m)")
        ax.set_ylabel("속도 오차 δv (m/s)")
        ax.set_title(ti, fontsize=12)
    axs[1].text(6.6, -3.2, "위치가 +로 틀렸으면\n속도도 +로 틀렸을 가능성 큼", fontsize=10, color=INK2, ha="right")
    axs[0].text(-6.6, 2.7, "실선 1σ, 점선 2σ", fontsize=10, color=INK2)
    return f


@fig("e09_predict_tilt")
def predict_tilt():
    f, ax = plt.subplots(figsize=(10, 4.4))
    P = np.diag([1.0, 1.0])
    F = np.array([[1, 1.0], [0, 1]])
    cols = [C3, C1, C7, C2]
    for k in range(4):
        ellipse(ax, (0, 0), P, 1, color=cols[k], lw=2.2, label=f"{k}초 후")
        P = F @ P @ F.T
    ax.set_xlim(-6, 6)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.set_xlabel("위치 오차 δp (m)")
    ax.set_ylabel("속도 오차 δv (m/s)")
    ax.legend(loc="upper left", ncol=4)
    ax.text(-5.8, -1.9, "속도가 +1 m/s 틀리면 1초 뒤 위치가 +1 m 틀림 → 타원이 기울어짐", fontsize=10,
            color=INK2)
    ax.set_title("예측 P⁻ = F P Fᵀ (Q = 0으로 그림): 처음엔 상관 없던 두 오차가 엮인다",
                 loc="left", fontsize=12)
    return f


@fig("e10_vel_from_pos")
def vel_from_pos():
    """Constant-velocity KF, position-only measurements: velocity is still estimated."""
    rng = np.random.default_rng(7)
    dt, T, vt, sig = 1.0, 30, 5.0, 3.0
    n = int(T / dt) + 1
    t = np.arange(n) * dt
    p = vt * t
    z = p + rng.normal(0, sig, n)
    F = np.array([[1, dt], [0, 1]])
    Q = 0.01 * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    H = np.array([[1.0, 0]])
    x = np.array([z[0], 0.0])
    P = np.diag([sig ** 2, 10.0 ** 2])
    V, Sv, Kv = [x[1]], [np.sqrt(P[1, 1])], [np.nan]
    for i in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + sig ** 2
        K = (P @ H.T / S).ravel()
        x = x + K * (z[i] - x[0])
        P = (np.eye(2) - np.outer(K, H)) @ P
        V.append(x[1]); Sv.append(np.sqrt(P[1, 1])); Kv.append(K[1])
    V, Sv = np.array(V), np.array(Sv)
    f, axs = plt.subplots(2, 1, figsize=(8, 7.4), gridspec_kw=dict(height_ratios=[1.5, 1]),
                          layout="constrained")
    ax = axs[0]
    ax.fill_between(t, V - 2 * Sv, V + 2 * Sv, color=C3, alpha=0.2, lw=0, label="±2σ")
    ax.plot(t, V, color=C3, lw=2, label="추정 속도")
    ax.axhline(vt, color=INK, lw=1, ls="--", label="참 속도 5 m/s")
    ax.set_ylim(-15, 20)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("속도 (m/s)")
    ax.legend(loc="lower right")
    ax.set_title("위치만 재는데 속도가 맞춰진다", loc="left", fontsize=12)
    ax = axs[1]
    ax.plot(t, Kv, "o-", color=C1, ms=4)
    ax.set_xlabel("시간 (s)")
    ax.set_title("칼만 게인의 속도 성분 K_v", loc="left", fontsize=12)
    ax.text(7, 0.45, "0이 아님 = 위치 차이(innovation)의\n일부가 속도 보정에 쓰임", fontsize=10,
            color=INK2)
    ax.set_ylim(0, max(Kv[1:]) * 1.08)
    return f


@fig("e11_four_points")
def four_points():
    """Quiz 3-1 as 4 equally likely error cases moved by F (follow-up explanation)."""
    pts = np.array([(2, 1), (2, -1), (-2, 1), (-2, -1)], float)
    cases = [("① 등속 차: F = [[1, 1], [0, 1]]", np.array([[1, 1], [0, 1.0]]),
              "위 점(δv=+1)은 오른쪽으로, 아래 점(δv=−1)은 왼쪽으로\n→ 위아래로 엇갈리며 기울어짐 = 비대각 +1\nF 왼쪽 아래 = 0 → 점이 위아래로는 안 움직임 (속도 그대로)"),
             ("② 용수철: F = [[1, 1], [−0.5, 1]]", np.array([[1, 1], [-0.5, 1.0]]),
              "F 왼쪽 아래 ≠ 0 → 위치에 따라 속도도 바뀜\n→ 점이 위아래로도 움직임 (오른쪽 점은 아래로)\n→ 이번엔 비대각이 −1: F 오른쪽 위가 +여도 음수가 될 수 있음")]
    f, axs = plt.subplots(1, 2, figsize=(12, 5.6))
    cols = [C1, C2, C3, C7]
    for ax, (ti, F, note) in zip(axs, cases):
        new = pts @ F.T
        for k, (a, b) in enumerate(zip(pts, new)):
            ax.plot(*a, "o", color=cols[k], ms=11, mfc="white", mew=2)
            ax.plot(*b, "o", color=cols[k], ms=11)
            arrow(ax, a[0], a[1], b[0], b[1], color=cols[k], lw=1.6)
            ax.text(b[0] + (0.25 if b[0] >= 0 else -0.25), b[1] + 0.28,
                    f"({b[0]:+.0f}, {b[1]:+.1f})".replace(".0)", ")"), color=cols[k], fontsize=10,
                    ha="left" if b[0] >= 0 else "right")
        Pn = new.T @ new / 4
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-5, 5)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_xlabel("위치 오차 δp (m)")
        ax.set_ylabel("속도 오차 δv (m/s)")
        ax.set_title(ti, loc="left", fontsize=12)
        ax.text(0.0, -0.2, note, fontsize=10, color=INK2, va="top", transform=ax.transAxes)
        ax.text(4.8, 2.95, f"평균 내면 P⁻ = [[{Pn[0,0]:g}, {Pn[0,1]:g}], [{Pn[1,0]:g}, {Pn[1,1]:g}]]",
                fontsize=10.5, ha="right", va="top", weight="bold")
        print(f"  e11 {ti}: P- = {Pn.tolist()}")
    axs[0].plot([], [], "o", color=INK2, mfc="white", mew=2, label="예측 전 (P = [[4,0],[0,1]])")
    axs[0].plot([], [], "o", color=INK2, label="1초 예측 후")
    axs[0].legend(loc="upper left", fontsize=9.5)
    return f


@fig("e12_cov_sign")
def cov_sign():
    """Covariance = average of (error a x error b): sign from where the points sit."""
    rng = np.random.default_rng(3)
    f, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, rho, ti in zip(axs, (0.8, 0.0, -0.8), ("같이 틀림: Cov > 0", "상관없음: Cov ≈ 0",
                                                    "반대로 틀림: Cov < 0")):
        P = np.array([[1, rho], [rho, 1]])
        x = rng.multivariate_normal([0, 0], P, 300)
        pos = x[:, 0] * x[:, 1] > 0
        ax.axvspan(0, 3, ymin=0.5, ymax=1, color=C3, alpha=0.08, lw=0)
        ax.axvspan(-3, 0, ymin=0, ymax=0.5, color=C3, alpha=0.08, lw=0)
        ax.axvspan(-3, 0, ymin=0.5, ymax=1, color=C2, alpha=0.08, lw=0)
        ax.axvspan(0, 3, ymin=0, ymax=0.5, color=C2, alpha=0.08, lw=0)
        ax.plot(x[pos, 0], x[pos, 1], ".", color=C3, ms=5)
        ax.plot(x[~pos, 0], x[~pos, 1], ".", color=C2, ms=5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        c = np.mean(x[:, 0] * x[:, 1])
        ax.set_title(f"{ti}  (평균 a×b = {c:+.2f})", fontsize=12)
        ax.set_xlabel("오차 a")
        ax.set_ylabel("오차 b")
        ax.text(1.5, 2.6, "a×b > 0", ha="center", fontsize=9.5, color=C3)
        ax.text(-1.5, 2.6, "a×b < 0", ha="center", fontsize=9.5, color=C2)
    return f


# ------------------------------------------------------------------ session 2: nonlinear, rotation

@fig("e13_heading_fan")
def heading_fan():
    """Heading error -> lateral error grows with distance (2D car, v = 10 m/s)."""
    f, axs = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw=dict(width_ratios=[1.4, 1]))
    ax = axs[0]
    v, T = 10.0, 10.0
    t = np.linspace(0, T, 50)
    for dpsi, c in ((0.0, INK), (np.radians(1), C1), (np.radians(-1), C1), (np.radians(3), C2),
                    (np.radians(-3), C2)):
        ax.plot(v * t * np.cos(dpsi), v * t * np.sin(dpsi), color=c, lw=2 if dpsi == 0 else 1.6)
    ax.text(101, 0, "참 경로", va="center", fontsize=10)
    ax.text(101, 100 * np.sin(np.radians(1)), "헤딩 1° 틀림: 10 s 뒤 1.7 m", va="center",
            fontsize=10, color=C1)
    ax.text(101, 100 * np.sin(np.radians(3)), "헤딩 3° 틀림: 5.2 m", va="center", fontsize=10,
            color=C2)
    ax.set_xlim(-2, 150)
    ax.set_ylim(-7, 7)
    ax.set_xlabel("x (m, 앞)")
    ax.set_ylabel("y (m, 왼쪽)")
    ax.set_title("헤딩(ψ)이 조금 틀리면 옆으로 샌다", loc="left", fontsize=12)
    ax = axs[1]
    psi = np.linspace(-np.pi, np.pi, 300)
    ax.plot(np.degrees(psi), np.sin(psi), color=C1, label="sin ψ (옆으로 가는 비율)")
    ax.plot(np.degrees(psi), np.cos(psi), color=C2, label="cos ψ (앞으로 가는 비율)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("헤딩 ψ (°)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=9.5)
    ax.set_title("ψ가 들어가는 방식이 곡선 = 비선형", loc="left", fontsize=12)
    return f


@fig("e14_tangent")
def tangent():
    """Linearization: tangent line at the current estimate; good near, bad far."""
    f, ax = plt.subplots(figsize=(8, 5.4))
    x = np.linspace(-np.pi, np.pi, 400)
    ax.plot(np.degrees(x), np.sin(x), color=C1, lw=2.4, label="실제 식: y = sin ψ")
    x0 = np.radians(30)
    ax.plot(np.degrees(x), np.sin(x0) + np.cos(x0) * (x - x0), color=C3, lw=2, ls="--",
            label="접선 (선형 근사): 기울기 cos 30° = 0.87")
    ax.plot(np.degrees(x0), np.sin(x0), "o", color=INK, ms=7)
    ax.text(np.degrees(x0) + 4, np.sin(x0) - 0.12, "지금 추정 ψ̂ = 30°", fontsize=10)
    ax.axvspan(20, 40, color=GOOD, alpha=0.12, lw=0)
    ax.text(30, -1.05, "±10° 안: 거의 같음", ha="center", fontsize=10, color=GOOD)
    ax.annotate("", xy=(120, np.sin(np.radians(120))),
                xytext=(120, np.sin(x0) + np.cos(x0) * (np.radians(120) - x0)),
                arrowprops=dict(arrowstyle="<->", color=BAD, lw=1.4))
    ax.text(124, 1.2, "멀리 가면\n크게 틀림", fontsize=10, color=BAD)
    ax.set_ylim(-1.3, 2.4)
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 30, 90, 180])
    ax.set_xlabel("ψ (°)")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("EKF의 선형화: 지금 추정 근처에서 곡선을 직선으로", loc="left", fontsize=12)
    return f


@fig("e15_banana")
def banana():
    """Large heading uncertainty: true spread is an arc, EKF ellipse is not."""
    rng = np.random.default_rng(5)
    f, axs = plt.subplots(1, 2, figsize=(12.5, 5))
    d = 100.0
    for ax, sd, ti in ((axs[0], 2.0, "헤딩 σ = 2°: 타원으로 충분"), (axs[1], 30.0, "헤딩 σ = 30°: 바나나 모양")):
        psi = np.radians(rng.normal(0, sd, 1500))
        dd = d + rng.normal(0, 2, 1500)
        x, y = dd * np.cos(psi), dd * np.sin(psi)
        ax.plot(x, y, ".", color=C1, alpha=0.3, ms=3, label="실제로 가능한 위치 (표본)")
        sp = np.radians(sd)
        P = np.diag([2.0 ** 2, (d * sp) ** 2])
        ellipse(ax, (d, 0), P, 2, color=C2, lw=2.2, label="EKF가 그리는 2σ 타원")
        ax.plot(0, 0, "^", color=INK, ms=9)
        ax.set_aspect("equal")
        ax.set_title(ti, loc="left", fontsize=12)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    axs[0].set_xlim(80, 112)
    axs[0].set_ylim(-14, 14)
    axs[1].set_xlim(-10, 125)
    axs[1].set_ylim(-110, 110)
    axs[0].legend(loc="upper left", fontsize=9)
    return f


# ------------------------------------------------------------------ session 3: ESKF

@fig("e16_eskf_cycle")
def eskf_cycle():
    f, ax = plt.subplots(figsize=(12.5, 5.2))
    blank(ax)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.0)
    box(ax, 0.2, 3.3, 3.2, 1.4, "① IMU 샘플마다 (100 Hz)\n공칭 상태 적분\nx̂ ← 적분(x̂, ω, f)", fc="#eaf2fc", ec=C1, fs=11)
    box(ax, 0.2, 0.6, 3.2, 1.4, "① 같은 때\n오차 공분산만 전파\nP ← F P Fᵀ + Q", fc="#eaf2fc", ec=C1, fs=11)
    box(ax, 4.6, 1.9, 3.0, 1.6, "② GNSS가 오면\n오차 추정\nδx̂ = K · y", fc="#eef8f1", ec=GOOD, fs=11)
    box(ax, 8.8, 3.3, 3.4, 1.4, "③ 주입\n공칭 ← 공칭 ⊕ δx̂\n(자세는 곱하기)", fc="#fff6ef", ec=C2, fs=11)
    box(ax, 8.8, 0.6, 3.4, 1.4, "④ 리셋\nδx̂ ← 0\nP ← (I − K H) P", fc="#fff6ef", ec=C2, fs=11)
    arrow(ax, 3.4, 4.0, 4.6, 3.0)
    arrow(ax, 3.4, 1.3, 4.6, 2.4)
    arrow(ax, 7.6, 3.0, 8.8, 4.0)
    arrow(ax, 10.5, 3.3, 10.5, 2.0)
    ax.annotate("", xy=(1.8, 4.7), xytext=(10.5, 4.7), arrowprops=dict(
        arrowstyle="-|>", color=INK2, lw=1.4, connectionstyle="arc3,rad=0.12"))
    ax.text(6.2, 5.6, "다시 ①로 (GNSS 없는 스텝은 ②~④ 건너뜀)", ha="center", fontsize=10.5, color=INK2)
    return f


def eskf_1d(T=120.0, dt=0.01, ba=0.05, sig_a=0.05, sig_g=2.0, gnss_dt=1.0, seed=3,
            outage=None):
    """1D ESKF with accelerometer bias. Nominal [p, v, b]; error [dp, dv, db]."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, T + 1e-9, dt)
    a = 0.8 * np.sin(2 * np.pi * t / 30)
    v = np.cumsum(a) * dt
    p = np.cumsum(v) * dt
    am = a + ba + rng.normal(0, sig_a, len(t))
    F = np.array([[1, dt, 0], [0, 1, -dt], [0, 0, 1]])
    Q = np.diag([0, (sig_a * dt) ** 2, (1e-4) ** 2 * dt])
    H = np.array([[1.0, 0, 0]])
    xn = np.array([0.0, 0.0, 0.0])
    P = np.diag([1.0, 0.1 ** 2, 0.1 ** 2])
    k = int(round(gnss_dt / dt))
    out = np.zeros((len(t), 3)); sd = np.zeros((len(t), 3)); nom_pre = np.full(len(t), np.nan)
    for i in range(len(t)):
        if i > 0:
            acc = am[i - 1] - xn[2]
            xn = np.array([xn[0] + xn[1] * dt + 0.5 * acc * dt * dt, xn[1] + acc * dt, xn[2]])
            P = F @ P @ F.T + Q
        if i % k == 0 and i > 0 and not (outage and outage[0] < t[i] < outage[1]):
            nom_pre[i] = xn[0]
            z = p[i] + rng.normal(0, sig_g)
            S = (H @ P @ H.T)[0, 0] + sig_g ** 2
            K = (P @ H.T).ravel() / S
            dx = K * (z - xn[0])
            xn = xn + dx                      # inject (1D: all additive)
            P = (np.eye(3) - np.outer(K, H)) @ P   # reset: dx <- 0
        out[i] = xn; sd[i] = np.sqrt(np.diag(P))
    return dict(t=t, p=p, v=v, ba=ba, x=out, sd=sd)


@fig("e17_eskf_1d")
def eskf_1d_fig():
    r = eskf_1d()
    t = r["t"]
    f, axs = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    ax = axs[0]
    e = r["x"][:, 0] - r["p"]
    ax.fill_between(t, -2 * r["sd"][:, 0], 2 * r["sd"][:, 0], color=C3, alpha=0.2, lw=0,
                    label="±2σ (P에서)")
    ax.plot(t, e, color=C3, lw=1.4, label="공칭 위치 − 참 위치")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-4, 4)
    ax.set_ylabel("위치 오차 (m)")
    ax.legend(loc="upper right", ncol=2, fontsize=9.5)
    ax.set_title("1차원 ESKF: 위치는 GNSS마다 주입으로 당겨지고, acc bias는 천천히 추정된다",
                 loc="left", fontsize=12)
    ax = axs[1]
    b, sb = r["x"][:, 2], r["sd"][:, 2]
    ax.fill_between(t, b - 2 * sb, b + 2 * sb, color=C2, alpha=0.2, lw=0, label="±2σ")
    ax.plot(t, b, color=C2, lw=2, label="추정 acc bias")
    ax.axhline(r["ba"], color=INK, lw=1, ls="--", label="참 bias 0.05")
    ax.set_ylim(-0.2, 0.25)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("bias (m/s²)")
    ax.legend(loc="upper right", ncol=3, fontsize=9.5)
    i30 = int(30 / 0.01)
    print(f"  e17: bias at 30 s {b[i30]:.3f} ± {sb[i30]:.3f}, at end {b[-1]:.3f} ± {sb[-1]:.3f}")
    return f


def main(argv):
    want = set(argv)
    for name, fn in FIGS.items():
        if want and not any(name.startswith(w) for w in want):
            continue
        print("wrote", save(fn(), name))


if __name__ == "__main__":
    main(sys.argv[1:])
