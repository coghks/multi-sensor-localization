# 5~6주차: Python ESKF와 합성 데이터 검증

완료 기준(계획서 p.6): 정지·직진·회전 합성 테스트 통과 → `tests/test_eskf_synthetic.py`.

## 코드

| 파일 | 내용 |
|---|---|
| `src/locpy/so3.py` | Exp/Log, skew, Jr, 쿼터니언 (x,y,z,w) |
| `src/locpy/eskf1d.py` | 강의 3회차의 1D ESKF (p, v, acc bias), ZUPT |
| `src/locpy/eskf.py` | 15상태 ESKF: 공칭 적분(midpoint), `error_jacobians` F, `process_noise` Q, `inject`/`difference`/`reset_jacobian`, `ESKF.predict`/`update_gnss` (lever arm 포함, Joseph form) |
| `src/locpy/synth.py` | 해석적 truth(정지/직진/원) → IMU·GNSS 합성, 필터 실행, NEES/NIS |
| `scripts/tools/eskf1d_demo.py`, `eskf_synth_demo.py` | 결과 표 출력 (`--plot`) |

오차 정의: p = p̂ + δp, v = v̂ + δv, R = R̂ Exp(δθ) (local), b = b̂ + δb.
F는 midpoint 적분식을 그대로 선형화한 이산 행렬이라 수치 미분과 1e-7 수준으로 일치한다
(`tests/test_eskf_jacobians.py`, dt = 1 s에서도).

## 합성 결과 (120 s, IMU 100 Hz, GNSS 1 Hz σ 1 m)

시작 σ: yaw 10°, roll/pitch 2°, ba 0.05 m/s², bg 0.005 rad/s. 끝 σ:

| 시나리오 | yaw | ba_x, ba_y | ba_z | bg_z | NEES (15) | NIS (3) |
|---|---|---|---|---|---|---|
| 정지 | 23° (커짐) | 0.049 (못 찾음) | 0.0055 | 0.0037 (못 찾음) | 15.6 | 2.6 |
| 직진 (가감속) | 1.7° | 0.047~0.050 | 0.0054 | 0.0004 | 14.3 | 2.6 |
| 원 (등속 선회) | 4.8° | 0.048~0.050 | 0.0082 | 0.0003 | 15.4 | 2.7 |

관측성 메모:
- 정지 + GNSS 위치만: yaw와 bg_z는 관측 불가. yaw σ는 bg_z 불확실성만큼 계속 커진다. 실차는 ZUPT/자력계/이동 시작 후 해결.
- ba_x, ba_y는 roll/pitch와 묶여 있다 (g·δpitch ≈ ba_x). 세 시나리오 모두 roll/pitch 회전이 없어 분리 안 됨. MU1 정지 구간 pitch −0.65° 문제와 같은 구조.
- 등속 원운동: yaw 오차와 body-x acc bias가 둘 다 "일정한 진행 방향 가속도 오차"로 보여 yaw가 일부만 풀린다. 가감속(직진 시나리오)이 있어야 yaw가 잘 잡힌다.
- GNSS 30 s 단절: 위치 σ 0.6 → 26 m.
- lever arm 1.5 m를 무시하면 NIS는 정상(2.7)인데 NEES는 89. 위치가 안테나 쪽으로 흡수돼 innovation으로는 안 보인다 → 실데이터에서는 GT 비교로만 잡힌다.

## 남은 것 (다음 단계 후보)
- Python ESKF를 UrbanNav 실데이터(사용자 PC)에 오프라인으로 돌려 GT 비교.
- 7~8주차 C++ ESKF: 이 Python 구현과 테스트를 기준(reference)으로 포팅.
