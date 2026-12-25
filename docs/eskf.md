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

## 실데이터 오프라인 실행 (`src/locpy/offline.py`, `scripts/tools/eskf_offline.py`)

변환 bag(IMU + GNSS + ground_truth.csv) → stamp 순으로 predict / GNSS update → GT 비교.
- 초기값: GT 자세·속도·위치 (`--start`), bias 0. `--static-init S`면 처음 S초 gyro 평균을 bg로.
- GNSS R: NavSatFix 공분산, 바닥값 수평 2 m / 수직 10 m. NIS > 16.27(χ² 3자유도 99.9%)은 거부.
- 프레임: IMU RFU → base_link FLU, GT span(RFU, NovAtel Z-X-Y) → R_enu_base, lever arm = base_link_T_gnss_link.
  합성 데이터로 왕복 검증(`tests/test_eskf_offline.py`, 변환기 테스트 bag으로 end-to-end 포함).
- 오프라인이라 동기화기(sync.py)를 거치지 않는다. 지연이 L보다 작으면 결과가 같다.

## 남은 것 (다음 단계 후보)
- NHC(`--nhc σ`): body 횡·수직 속도 = 0 의사측정. 합성: 선회 중 단절 드리프트 크게 감소, 직선 진행 방향 드리프트는 그대로(휠 오도메트리 필요).
- ZUPT+ZARU(`--zupt σ`, IMU 정지 검출기), NHC는 2 m/s 이상만, gate 연속 5회 거부 시 재획득.
- 실데이터 (2026-12-25, `--sigma-v-min 50 --nhc 0.2 --zupt 0.02`): 20190428 수평 중앙/p90/max 4.76/11.6/25.0 m (GNSS 5.58/14.0/26.1), yaw 중앙 1.7°.
  MU1 131 s 단절 최대 1347 m(IMU만) → 112 m(NHC) → 91 m(+ZUPT). NHC 없이 20190428은 출발 전 정지 중 GNSS 20 m 튐 → NHC가 yaw를 끌고 감 → bg_z −44 mrad/s로 발산.
- 140 s 스파이크(20190428) = GNSS 다중경로 15 m 북쪽 편향을 필터가 일부 따라감(NIS < 5).
- 정지 검출: IMU std|f|로 정지와 서행(0.05~1 m/s)은 분포가 겹쳐 구분 불가(`--static-report`). 넉넉한 임계값(0.20)은 서행을 잡아 ZUPT가 위치를 끌고 감 → 스파이크.
  결론: 임계값 ≈ 정지 중앙값(2019 0.12, MU1 0.08, config `eskf.static_acc_std`) + 부드러운 ZUPT σ 0.2 m/s. 2019 결과 4.70/11.1/23.0 m, yaw 중앙 1.8°.
- 권장 실행: `--sigma-v-min 50 --nhc 0.2 --zupt 0.2` (MU1은 `--sigma-h-min 0.5 --sigma-v-min 5`).
- MU1 최종: 전체 수평 중앙 3.12 m, yaw 중앙 1.1°; 131 s 단절 최대 오차 1347 m(IMU만) → 112(NHC) → 91(+ZUPT σ 0.02) → **53 m**(+ZUPT σ 0.2, thr 0.08), 단절 중 3σ 안 92%.
- 남은 것: 3σ 안 비율 55~75%(과신: 상관된 GNSS 오차를 white로 가정), Q/R 튜닝, 수직 채널(다른 높이 정보 필요).
- 7~8주차 C++ ESKF: 이 Python 구현과 테스트를 기준(reference)으로 포팅.
