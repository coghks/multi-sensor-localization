# 3~4주차: TF · 시간 버퍼 · 동기화 · 전처리 (2026-12-15)

> 코드는 `src/locpy/` (ROS 비의존 순수 Python, pytest로 검증). ROS 2 노드는 이 위에 얇게 감싼다.
> 모든 설계값은 실데이터 측정에서 나왔다. 측정 도구는 `scripts/tools/`.
> 대상: 변환 bag `urbannav_20190428`, `urbannav_mu1`.

## 1. TF 트리 (`locpy/frames.py`, `tools/check_tf_static.py`)

`FrameGraph.from_config()`가 config `extrinsics`(`<parent>_T_<child>`, `x_parent = R x_child + t`)로 트리를 만든다. `lookup(target, source)`의 의미와 인자 순서는 tf2 `lookupTransform` / `tf2_echo`와 같다. 부모가 둘이거나 순환이 있거나 반사 행렬(det −1)이면 거부한다.

| base_link ← | 20190428 | MU1 | 확인 |
|---|---|---|---|
| velo_link | t (0, 0, 0.28), **yaw −180°** → LiDAR x = 차량 **뒤** | t (0, 0, 0.28), yaw −90° → LiDAR x = 차량 **오른쪽** | tf2_echo, bag `/tf_static` vs config 4e-16 |
| gnss_link | t 0 (레버암 미제공 → 오차 요인) | t **(0.86, 0, −0.31)** | 〃 |

- 같은 HDL-32E인데 장착 방향이 시퀀스마다 다르다. LiDAR odometry 결과를 base_link로 올릴 때 TF를 빠뜨리면 20190428에서는 전진이 후진으로 나온다.
- 안테나 프레임의 회전은 의미가 없다(점 센서). 측정 모델에는 t만 쓴다.
- tf2_echo를 띄운 직후 `frame does not exist`가 한 번 나오는 건 `/tf_static`(TRANSIENT_LOCAL)을 받기 전 조회라서다. 노드에서는 canTransform 후 대기한다.

## 2. 시간 특성 측정 (`tools/stamp_stats.py`)

latency = bag 수신 시각 − header.stamp. header 12바이트만 읽는다.

| 토픽 | 20190428 | MU1 | 해석 |
|---|---|---|---|
| imu | 100 Hz, lat p50 0.5 ms | 400 Hz, lat p50 0.3 ms | 호스트 stamp, 수신 직후 |
| lidar | lat **p50 25.5** (min 14) ms | lat **p50 122.6** ms | 2019 stamp ≈ 스캔 **끝**, MU1 = 스캔 **시작** (+100 ms). 처리 지연은 둘 다 ~23 ms |
| gnss | lat 63~172 ms | 0 (변환기가 만든 값) | 2019: 도착 지연 + Δ 오차. min 62.6 ms → 2.29 + 0.063 = **2.353 s** = 감사 3.2.1의 Δ 상한과 같은 제약 |
| ground truth | 531~643 ms | 0 | 평가용이라 동기화에 넣지 않음 |

- 토픽 안에서는 역순·중복이 **0** → 버퍼는 토픽별 append-only.
- config에 `lidar_stamp: end | start`, `lidar_period_s` 추가. 2019의 "end"는 감사 부등식(header ≥ 스캔 끝 − 52 ms)과 지연 분포에서 고른 **모델**이다. 확정은 deskew(9~10주차)에서 한다.

### 2.1 IMU stamp 지터 (`--jitter`)

| | 20190428 | MU1 |
|---|---|---|
| dt ±10% 안 | 99.75% | 92.8% (짧은 쪽 3.49% / 긴 쪽 3.64%, 대칭) |
| 누락 슬롯 | 0 | ~124 (400 Hz는 슬롯 판정 오차가 있어 상한) |
| 10 s 창 국소 잔차 std | 0.32 ms | 0.95 ms |
| 전역 직선 잔차 | 0.33 ms (7 ppm) | 11.4 ms, max 37 ms (호스트 시계가 UTC로 당겨지는 것으로 추정) |

- **결정: stamp를 그대로 쓴다.** 격자로 다시 stamp하면 MU1에서 UTC(GNSS)와의 정렬이 10 ms 단위로 깨진다. stamp 오차는 "한 stamp만 밀린 쌍"이라 앞뒤 dt가 상쇄되고, 적분에 누적되지 않는다.
- 도구 버그 기록: 처음에는 슬롯을 `round((t − t0)/T)`로 전역에서 정했다. 시계 드리프트가 T/2를 넘자 잔차가 ±T/2 균일분포(std = T/√12)로 접혔다. 숫자가 T/√12와 정확히 같았던 게 단서였다. 지금은 `round(dt/T)` 누적으로 정한다.

## 3. 시간 버퍼 (`locpy/time_buffer.py`, `tools/buffer_replay.py`)

`TimeBuffer(horizon, max_gap, interp)`: append-only(역순 push는 거부하고 카운트), `query(t)`(선형 보간, 자세는 `slerp`), `window(t0, t1)`(보간한 양 끝 + 내부 샘플 = IMU 적분 입력). 상태는 `OK / NOT_YET / TOO_OLD / GAP`. 시각은 int ns다. float64는 1.5e18 ns에서 해상도가 ~256 ns다.

측정이 도착한 순간 IMU가 이미 그 시각을 덮고 있나:

| | 20190428 | MU1 |
|---|---|---|
| GNSS | 100% OK | **100% NOT_YET**, 최대 4.5 ms 대기 (지연 0이라 IMU가 아직 못 미침) |
| LiDAR | OK (첫 스캔 2개 TOO_OLD = 시작) | OK. max_gap 3T(7.5 ms)일 때 GAP 4개 → 10.2 ms IMU 구멍. max_gap을 **절대 20 ms**로 바꿈 |

## 4. 동기화 (`locpy/sync.py`, `tools/sync_replay.py`)

센서 사이에서는 순서가 역전된다. 도착 순서대로 처리하면 2019 GNSS의 **75.8%가 OOSM**(최대 115 ms 과거)이다. OOSM을 모두 없애는 L은 2019에서 172 ms, MU1에서 35 ms(GNSS 지연 0이 인위적이라서)다.

**정책 (사용자 결정): 고정 지연 L = 250 ms + 예측 출력.**
- watermark = now − L. `t_ref ≤ watermark`이고 IMU가 덮은 측정을 min-heap에서 stamp 순으로 내보낸다. 이미 처리한 시각보다 과거인 측정은 버리고 카운트한다.
- 기준 시각은 GNSS stamp, LiDAR **스캔 끝**(deskew 기준).
- 측정이 없으면 ≤100 ms마다 IMU-only `propagate` 이벤트를 낸다. 1 Hz GNSS만 있을 때 창이 1 s가 되어 horizon을 넘는 문제를 테스트에서 발견했다. MU1의 131 s GNSS 단절에도 필요하다.
- 출력은 `predict_window()`(필터 시각 → 최신 IMU)로 now까지 예측한다.

| 실행 | 순서 위반 | dropped | prediction span |
|---|---|---|---|
| 2019 | 0 | 0 | p50 254 ms |
| MU1 + GNSS 지연 150 ms | 0 | 0 | p50 251 ms |
| MU1 + 300 ms (> L) | 0 | GNSS 299/656 | max 300 ms |

- 300 ms에서 절반만 버려지는 이유: 규칙이 "L보다 늦으면 버림"이 아니라 "이미 처리한 시각보다 과거면 버림"이기 때문이다. 순서가 지켜지는 한 늦은 측정도 정확하게 받는다.
- 이상치(release − ref 354.6 ms)는 bag 끝의 LiDAR였다. replay가 메시지 도착 때만 `poll()`해서 생긴 아티팩트다. **ROS 노드에서는 `poll()`을 타이머로 부른다.**
- 남은 다듬기: IMU-only 전파가 스캔 끝 바로 앞에서 실행되면 0.1 ms 창이 생긴다(무해, dt≈0).

## 5. 전처리 (`locpy/preprocess.py`, `tools/preprocess_check.py`)

- IMU → base_link: ω_b = R_bi ω_i, f_b = R_bi f_i (원점 공유라 레버암 항 없음). R_bi 행 읽기: x_b = y_i, y_b = −x_i, z_b = z_i.
- GNSS → `LocalENU`(원점 고정, 타원체고). NavSatFix 공분산은 이미 ENU. 레버암은 측정 모델 h(x) = p + R_wb t_bg에서 다룬다(5~6주차).
- 정지 시 기울기: f = R_wbᵀ (0, 0, g)에서 roll = atan2(f_y, f_z), pitch = asin(−f_x/g). REP-103 기준 roll +는 왼쪽이 올라간 것, pitch +는 앞이 숙여진 것.

| 정지 구간 (GT 속도 < 0.05 m/s) | 20190428 (6개) | MU1 (10개) |
|---|---|---|
| \|f\| | 9.791~9.792 | 9.790~9.792 |
| roll | −1.27 ~ +0.26° | −1.71 ~ **+2.37°** (부호가 바뀜 → 도로 횡경사) |
| pitch | −0.44 ~ +0.62° | **−0.42 ~ −1.05° (전부 음수, 평균 ≈ −0.65°)** |
| gyro (base) | w_z −0.0005~−0.0011 | w_z −0.0021~−0.0028, **w_y +0.0011~+0.0022** |

- MU1 pitch가 모든 정지에서 같은 부호다 → 장착 pitch(≈ −0.65°, 앞이 들림) 또는 acc x_b bias(≈ +0.11 m/s²). **정지 데이터만으로는 둘을 구분할 수 없다**(둘 다 상수). ESKF에서 acc bias 초기값/사전분포를 정할 때 반영한다.
- MU1 gyro y_b bias(= IMU x −0.0017 rad/s)도 상수 → 초기 bias 추정에 쓴다.
- GNSS ENU vs GT: 2019 수평 중앙 5.60 m(p90 14.1), 수직 +10.27 m. MU1 2.40 m(p90 4.29), 수직 +4.62 m. **감사 4.9 / 3.7 체크리스트 값과 일치한다**(변환기와 독립인 새 `LocalENU` 경로 → 교차 확인).

## 6. 다음

- ROS 2 래퍼(`time_sync` 노드): 타이머 poll, `/tf_static` 대기, 파라미터는 config `sync`.
- 5~6주차 Python ESKF: `Event.imu`로 전파, GNSS 업데이트(레버암, 수평 위주·수직 σ 크게), 정지 구간 bias 초기화.
