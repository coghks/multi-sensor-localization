# C++ ESKF (7~8주차) — `ros2/loc_eskf`

`src/locpy/eskf.py`를 한 줄씩 옮긴 C++17 / Eigen 구현. 코어 라이브러리 `loc_eskf_core`는 ROS 의존이 없다.

| 파일 | 내용 |
|---|---|
| `include/loc_eskf/so3.hpp`, `src/so3.cpp` | skew/vee, Exp/Log(0·π 근처 분기), Jr/Jr⁻¹, 쿼터니언 (x,y,z,w) |
| `include/loc_eskf/eskf.hpp`, `src/eskf.cpp` | 공칭 적분(중점/오일러), F, Q, inject/difference/reset, `Eskf` (predict, Joseph update, GNSS·NHC·ZUPT·ZARU) |
| `test/test_so3.cpp` | Exp/Log 왕복, 쿼터니언=행렬, Jr 정의 확인 |
| `test/test_eskf.cpp` | F·GNSS H·NHC H 수치 미분 비교 (dt 0.005/0.1/1, 두 방식) |
| `test/test_golden.cpp` | Python과 같은 입력 → 같은 상태·P (`test/golden/golden.csv`) |
| `include/loc_eskf/geo.hpp`, `src/geo.cpp` | LocalENU, 정규 중력 (`preprocess.LocalENU`, `offline.normal_gravity`) |
| `include/loc_eskf/localizer.hpp`, `src/localizer.cpp` | 온라인 파이프라인 = `offline.run`을 메시지 단위 + 고정 지연 워터마크로 |
| `test/test_localizer.cpp` | `offline.run`과 일치(배치, GNSS 0.2 s 지연 스트리밍), L 초과 지연은 버림 |
| `src/eskf_node.cpp`, `launch/eskf.launch.py`, `config/eskf.yaml` | ROS 2 노드 (B1) |

LiDAR odometry 노드와 융합(B2~B4)은 [lidar.md S8](lidar.md)에 기록.

## 골든 테스트

`scripts/tools/make_golden.py`가 합성 원 궤적(기울어진 초기 자세, bias, 레버암)에서 Python ESKF를 돌리며
입력 이벤트(predict 100 Hz, GNSS 1 Hz, 0~4 s ZUPT+ZARU, 이후 NHC 10 Hz)와 기대 상태 16개 + P 225개를
`repr` 정밀도로 기록한다. C++가 같은 순서로 재생해 비교한다.

- 기준: 상태 오차 ‖x_py ⊖ x_cpp‖ < 1e-8, P 상대 오차 < 1e-8, NIS 상대 1e-6
- 결과(클라우드, g++ 13 -O3): 131회 비교, 최대 ‖dx‖ 5.5e-14, P 상대 7.3e-15 → 반올림 수준에서 같다.
- Python ESKF를 바꾸면 `tests/test_golden_fresh.py`가 실패한다 → `make_golden.py` 다시 돌리고 CSV 커밋.

## Localizer: 온라인 파이프라인

`offline.run`의 루프(IMU 표본마다: 그 사이 GNSS는 보간해서 구간 분할 → 게이트/재획득 → predict →
10 Hz NHC 또는 ZUPT+ZARU → 10 Hz 로그)를 그대로 두고, 입력만 메시지 단위로 받는다.

- `pushImu/pushGnss`는 도착 즉시, `process(now)`는 스탬프 ≤ now − L 인 IMU 표본까지 소비.
  GNSS는 L 안에만 도착하면 오프라인과 같은 순서로 들어가므로 결과가 같다 (L = 250 ms, 3~4주차 결정).
- 필터 시각보다 오래된 GNSS는 버리고 `gnss_dropped_late`로 센다.
- 정지 검출기: 최근 100표본(1 s)의 |평균 ω|, std|f| (pandas rolling, ddof 1과 같은 식). 푸시 시점에 계산하므로 인과적.
- 출력: `filter()` = 지연된 필터 상태, `predicted()` = 버퍼의 IMU로 최신 표본까지 전파한 상태(저지연).
- 골든(`localizer.csv`): 정지 15 s(GNSS ±20 m 점프) → 선회, 이상값 1개, IMU 0.7 s 끊김, 표본 사이 GNSS.
  450행 비교 최대 차 5.4e-14, GNSS 35 사용/9 거부/3 재획득, ZUPT 150, NHC 288 — 모두 Python과 같음.

## ROS 2 노드 (B1)

| 입력 | 처리 |
|---|---|
| `/imu/data` | tf_static `base_link←imu_link` 회전 적용 |
| `/gnss/fix` | `origin_*`의 LocalENU, 공분산 대각(E,N,U), STATUS_NO_FIX 버림 |
| `/ground_truth/odom` | 초기화에 한 번만: 첫 GT 이후 첫 IMU 표본에서 GT 보간(`gt_state_at`과 같은 식) |
| `/tf_static` | 레버암 = `base_link←gnss_link` 이동, `span_link←base_link` 회전 |

출력: `/eskf/odom`(최신 IMU까지 예측, 50 Hz), `/eskf/odom_lagged`(필터 자체), TF `map→base_link`,
`csv_path`에 10 Hz 궤적(`eskf_offline.py --csv`와 같은 열). 시각은 노드 시계(`use_sim_time` + `bag play --clock`).
tf_static보다 먼저 온 IMU/GNSS는 버퍼에 두었다가 넣는다(bag 시작 시 첫 표본을 잃으면 초기화 시각이 달라짐).

재생은 `bag play --clock -p`(일시정지로 시작) → 2 s 뒤 SPACE. 바로 재생하면 DDS 발견 전 ~1 s 분량이
사라져 초기화 시각이 달라진다(`-d`는 효과 없었음). 첫 GT를 놓치면 노드가 경고한다(`gt_t0`).

검증 (클라우드, robostack ROS 2 Humble): `scripts/tools/make_synth_bag.py`로 변환기 형식의 합성 bag
(레버암, GT 지연 0.6 s, GNSS 지연 0.15 s)을 만들고 노드를 `bag play --clock -r 2`, `-r 5`로 돌려
`eskf_offline.py --csv`와 비교 → 451개 시각 전부, |dp| 최대 7.9e-7 m(CSV 소수 6자리 반올림), GNSS 통계 동일.

```bash
python scripts/tools/traj_compare.py BAG CONFIG py.csv b1.csv     # 서로 비교 + 각각 GT 비교
```

### 실데이터 (사용자 PC, Humble, `bag play -r 1`, 2026-12-27)

| | 노드 vs Python |dp| 최대 | GT 수평 중앙/p90/최대 | yaw 중앙 | 비고 |
|---|---|---|---|---|
| 20190428 | 8.4e-7 m | 4.70 / 11.14 / 22.98 m | 1.9° | dropped-late 0 |
| MU1 | 8.4e-7 m | 3.12 / 12.61 / 54.43 m | 1.1° | IMU 314194개 전부 수신 |

→ B1(C++ 노드)은 Python 오프라인과 같은 필터다. 마지막 ~250 ms는 지연 때문에 처리되지 않고 끝난다(로그 2~3행).

MU1에서 처음엔 |dp| 최대 5 m가 났다: 정지 검출 창을 처음 IMU 간격 100개의 중앙값으로 정했더니
401(지터), Python은 전체 중앙값 400. 창 1개 차이로 std|f| 경계 판정이 가끔 바뀌어 ZUPT/ZARU가 엇갈림
→ 데이터셋 config `eskf.imu_rate_hz`(100 / 400)로 명시. 노드 로그의 `static detector window`로 확인.

## B0: robot_localization 기준선

`launch/b0.launch.py` = `b0_adapter` + `robot_localization/ekf_node` (`config/b0_ekf.yaml`).

- 입력은 B1과 같게: 같은 ENU 원점의 GNSS 위치(PoseWithCovarianceStamped, 같은 σ 하한),
  같은 IMU 잡음(표본당 분산 = 밀도² × rate), GT 첫 행으로 초기 상태, NIS 게이트 √16.27 (Mahalanobis 4.03),
  GNSS 지연은 `smooth_lagged_data` + `history_length 1 s`로 처리.
- B1에만 있는 것: bias 상태(ba, bg), 레버암, NHC, ZUPT/ZARU, 재획득.
- `two_d_mode: true`. 3D로 두면 합성 bag에서 원시 가속도 적분 + bias 없음 + 수직 σ 50 m 때문에 km 단위로 발산했다.
- 게이트 없음: 20190428에서 게이트(4.03)를 켜니 재획득이 없어 GNSS를 계속 거부하고 발산(p90 592 m, 최대 1.5 km, yaw 중앙 42°).
- 두 변형을 같은 재생에서 동시에: `b0_ekf` = GNSS + IMU + NHC 의사측정(몸체 vy = vz = 0, σ 0.2, 10 Hz → `twist0`),
  `b0_ekf_plain` = GNSS + IMU. robot_localization 상태는 몸체 속도(vx, vy)라서 NHC 없이 GNSS 위치만으로는
  yaw와 vy를 구분하지 못한다. 합성 bag: B0 수평 중앙/최대 2.3/29.6 m, plain 6.7/46.3 m (B1 1.9/11.7 m).

### 결과 20190428 (사용자 PC, 2026-12-27)

| | 수평 중앙 / p90 / 최대 [m] | yaw 중앙 / p90 / 최대 [°] | 수직 중앙 [m] |
|---|---|---|---|
| B1 (eskf_node) | 4.70 / 11.14 / 22.98 | 1.8 / 3.7 / 10.0 | 15.7 |
| B0 (r_l + NHC) | 5.13 / 15.64 / 33.18 | 8.3 / 48.3 / 120.5 | 1.0 (2D: z = 0) |
| B0-plain (r_l) | 5.87 / 19.22 / 38.41 | 36.8 / 85.2 / 179.9 | 1.0 (2D: z = 0) |
| GNSS 원시 | 5.58 / 14.02 / 26.10 | – | – |

- 수평: B1만 GNSS 원시보다 낫다(p90 −20 %). B0는 GNSS를 따라가되 꼬리(p90, 최대)가 더 나쁘다.
- yaw: bias 상태·ZUPT/ZARU가 없는 B0는 정지·저속 구간에서 yaw를 잃는다(p90 48°). NHC 없으면 사실상 모름.
- 수직: B1(15.7 m)이 "z = 0 고정"(B0 2D, 1.0 m)보다 나쁘다 → B1 수직 채널이 GNSS 높이의 ~15 m
  편향을 따라간다는 뜻. 남은 숙제(높이 기준/u-blox 높이 편향 확인, 수직 σ, 기압계 없음).

### 결과 MU1 (사용자 PC, 2026-12-27, σ 하한 0.5 / 5 m)

| | 전체 수평 중앙 / p90 / 최대 [m] | 전체 yaw 중앙 [°] | 131 s 단절(557~688 s) 수평 중앙 / 최대 [m] | 단절 yaw 중앙 [°] |
|---|---|---|---|---|
| B1 | 3.12 / 12.6 / 54.4 | 1.1 | 18.4 / 54.4 | 1.7 |
| B0 (r_l + NHC) | 3.35 / 180 / 904 | 4.0 | 217 / 904 | 8.6 |
| B0-plain | 5.01 / 252 / 451 | 28.5 | 289 / 451 | 20.1 |

- GNSS가 있으면 중앙값은 셋 다 비슷(3~5 m)하다. 차이는 GNSS가 없을 때: 단절 최대 오차 B1 54 m vs B0 904 m(17배).
  bias 추정(특히 ba), ZUPT/ZARU가 단절 중 드리프트를 막는 핵심.
- B0-plain 최대가 B0보다 작은 건 NHC 없이 yaw와 vy가 엉켜 진행 방향 적분이 오히려 덜 퍼진 우연에 가깝다(중앙값은 plain이 더 나쁨).

## 빌드

```bash
# ROS 없이
cmake -S ros2/loc_eskf -B /tmp/build_eskf && cmake --build /tmp/build_eskf -j && /tmp/build_eskf/loc_eskf_test
# colcon (ROS 2 Humble)
cd ~/loc_ws && colcon build --packages-select loc_eskf && colcon test --packages-select loc_eskf \
  && colcon test-result --verbose
```
