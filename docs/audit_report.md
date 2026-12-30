# Sensor Data Validation Report (G0)

> G0은 이 프로젝트 로드맵의 내부 단계 라벨(1~2주차). 내용은 센서 데이터 검증(timestamp audit, 단위·좌표계·extrinsic·중력 확인)이다.

> 상태: **진행 중**. 아래 항목은 문서·README 확인 단계의 결과이며, 실제 파일에서 검증되지 않은 항목은 `미검증`으로 표시한다.

## 0. 감사 기준 (계획서 2쪽)

- 다운로드 URL, 라이선스, 시퀀스 ID, 용량, 해시, 센서 모델, 실제 토픽/필드
- 센서별 단위, 좌표계, 측정 시각 vs 수신 시각, 클럭 도메인, 중복·역순·누락·주기·jitter
- IMU 중력 포함 여부, bias, covariance, 정지 구간, 포화
- LiDAR ring/point time, 회전 방향, extrinsic 방향과 단위
- 기준 궤적의 독립성, 좌표계, 시간 정렬, 품질 플래그

---

## 1. 시퀀스 선정 경과

| 결정 | 근거 |
|---|---|
| 1~8주 개발용으로 **UrbanNav-HK-Data20190428** 사용 | bag에 `/ublox_node/fix`가 포함되어 GNSS 입력을 바로 사용 가능. extrinsic·IMU noise 파일이 GitHub 폴더에 존재 |
| 최종 평가용으로 **UrbanNav-HK-Medium-Urban-1** 예정 | IE 후처리 정답 궤적, 하드웨어 시간 동기화, 2 loop. 단 bag에 GNSS fix 토픽이 없어 NMEA 정렬 필요 |
| 바이두 대신 Dropbox 링크 사용 | 국내에서 바이두 다운로드 제약 |

초기에 Data Info PDF만 보고 20190428에 extrinsic이 없다고 판단했으나, GitHub의 `UrbanNav-HK-Data20190428/` 폴더에서 별도 제공됨을 확인해 정정함.

---

## 2. KITTI Raw `2011_09_26_drive_0005`

| 항목 | 결과 |
|---|---|
| 해시 | 완료 — `data_manifest.yaml` (sync 617M, extract 933M, calib 4.0K) |
| 센서별 시간 통계 | 완료 — extract 2.1, sync 비교 2.3 |
| OXTS 주기·누락 (unsync) | 100.007 Hz. idx 1030~1068 구간에 **6샘플 블록 재전송 3회(15행)·늦은 도착 3개·누락 15개** — 2.2 |
| OXTS 가속도 중력 | **포함** (`az` 평균 +9.795). pitch 양수 = 앞 숙임. 정지 구간 없음 — 2.6 |
| velodyne scan 시간 (end − start) | 중앙값 103.27 ms (102.26~104.15) |
| velodyne 프레임 시각 기준 | `timestamps.txt` = start와 end의 **정중앙** (±51.66 ms) → deskew 기준 시각은 스캔 중앙 |
| 점별 시간 | 없음 → deskew는 start/end 선형 보간 **근사**로 명시 |
| calib 파일 방향·단위 | 완료 — 2.4. `T_velo_imu`, `T_cam0_velo` |

### 2.1 시간 통계 (`2011_09_26_drive_0005_extract`, `scripts/audit/kitti_ts_audit.py`)

| 스트림 | n | 주기 | dt 중앙값 | dt p01~p99 | jitter σ | 역순 | gap | 최대 gap |
|---|---|---|---|---|---|---|---|---|
| image_00 / 01 (gray) | 160 | 9.684 Hz | 103.26 ms | 100.0~106.3 ms | 0.91~1.00 ms | 0 | 0 | 106.6 ms |
| image_02 / 03 (color) | 160 | 9.685 Hz | 103.26 ms | 103.0~103.5 ms | 0.11 ms | 0 | 0 | 103.6 ms |
| **oxts** | 1648 | 100.007 Hz | 9.999 ms | 9.82~10.20 ms | **4.18 ms** | **3** | **2** | **129.8 ms** |
| velodyne (stamp/start/end) | 158 | 9.684 Hz | 103.27 ms | 103.0~103.5 ms | 0.12~0.16 ms | 0 | 0 | 104.2 ms |

- LiDAR·카메라 주기는 10 Hz가 아니라 **9.684 Hz** (Velodyne 회전 주기). 합성 데이터에서 10 Hz 가정 금지.
- OXTS 구간(31.880~48.350 s)이 LiDAR 구간(31.974~48.290 s)을 완전히 포함 → 첫 스캔부터 IMU 예측 가능.
- 카메라 160 프레임 vs LiDAR 158 프레임: 시작·끝 프레임 차이, 범위 밖.

### 2.2 OXTS 비단조 타임스탬프 분석

이상 dt가 idx 1030~1063(약 0.33 s)에 집중됨.

| idx | dt | dyaw (정상 ≈ −0.14°/step) | 해석 |
|---|---|---|---|
| 1030→1031 | +129.8 ms | −1.825° (≈ +13 step) | 실제 누락 |
| 1040→1041 | −50.0 ms | +0.714° (≈ −5 step) | 재기록 시작 |
| 1047→1048 | −49.8 ms | +0.709° (≈ −5 step) | 재기록 |
| 1059→1060 | +70.0 ms | −1.002° (≈ +7 step) | 누락 + 순서 뒤바뀜 (2.2.1에서 정정: 실제 누락 3개) |
| 1062→1063 | −50.2 ms | +0.709° (≈ −5 step) | 늦게 도착한 샘플 1063~1065 (중복 아님) |

- **데이터와 타임스탬프가 함께 점프** → 스탬프 오류가 아니라 기록 자체의 중복·누락.
- 값 비교: 1035≡1041, 1036≡1042, 1042≡1048 **완전 일치** (이미 기록한 샘플을 원래 스탬프로 재기록, 로거 버퍼 재전송으로 추정). 1057 vs 1063은 불일치 → 1063은 1059~1060 누락 구간을 일부 메우는 **늦게 도착한 유효 샘플**로 추정.
- 연속 기록이 아니라서 `dup`(dt == 0) 검사에는 걸리지 않음 → 감사 스크립트에 "비인접 중복" 검사 추가 (2.2.1).

#### 2.2.1 비인접 중복 검사 결과 (`kitti_ts_audit.py`, 스탬프 정렬 후 1 ms 이내 + 원래 인덱스 비인접)

결과: `dup` 0, `nonadj_dup` **20쌍**, 값 비교 `same` 20 / `diff` 0. 수작업(3쌍)보다 훨씬 큼.

![OXTS idx 1028~1070 타임스탬프 이상](figures/oxts_anomaly.png)

*(a) 파일 순서대로 보면 스탬프가 톱니 모양으로 되감김. (b) 스탬프로 정렬하면 같은 시각에 여러 행이 쌓임 — 이것이 탐지 원리. (c) 중복 제거 후 남는 구멍: 오프라인 정책은 늦게 온 3개를 살려 40 ms, 실시간 정책은 버려 70 ms. 생성: `scripts/audit/plot_oxts_anomaly.py`*

1035의 스탬프를 0, 10 ms를 1 step으로 둔 재구성 (스탬프 직접 출력으로 확인):

| idx | 1035–1040 | 1041–1046 | 1047 | 1048–1053 | 1054–1059 | 1060–1062 | 1063–1065 | 1066–1068 | 1069… |
|---|---|---|---|---|---|---|---|---|---|
| stamp (step) | 0–5 | **0–5** | 6 | **1–6** | 7–12 | 19–21 | 16–18 | **19–21** | 22… |
| 판정 | 원본 | 재전송 | 새 샘플 | 재전송 | 원본 | 원본 | 늦게 도착 | 재전송 | |

- 재전송 행: 1041–1046, 1048–1053, 1066–1068 = **15행** (k번 기록 → 쌍 k(k−1)/2, 제거 행 k−1: 1036–1040은 3번 기록 → 15쌍·10행). 정리 후 1648 → **1633**.
- 재전송 블록은 스탬프 미세 jitter(예: 1036의 +1.02 step, dt +10.16/+9.85 ms)까지 동일 → 새로 찍은 스탬프가 아니라 **저장된 기록을 그대로 재출력**.
- 세 번 모두 "다음 기대 샘플보다 6개 앞"으로 되감김(5→0, 6→1, 21→16) → **고정 크기(6샘플, 60 ms) 버퍼 재전송**으로 추정 (KITTI 문서로 확인한 사실은 아님).
- 1063–1065는 중복 스탬프 없음 → 13~15 step 구멍 일부를 메우는 유효 샘플. 정렬 후 남는 실제 누락은 **13~15 step 3개(40 ms)**. 기존 "1059→1060 6개 누락" 판단 정정.
- 파일 전체 `reverse` 3은 위 −50 ms 세 개로 모두 설명됨 → 1030→1031(129.8 ms, 12개)을 늦게 메운 샘플은 없음, **진짜 누락**.

**정책별 결과 (이 구간):**

| 정책 | 재전송 15행 | 늦은 샘플 1063–1065 | 남는 gap |
|---|---|---|---|
| 오프라인 | 제거 | 보존 | 129.8 ms, 40 ms |
| 실시간 | 제거 | **폐기** (16 < 21 step) | 129.8 ms, 70 ms |

**경과 기록:** 처음에는 구간 합계가 정상 경과 시간과 같다는 점에서 "데이터는 정상, 스탬프만 흔들림"으로 가정하고 인덱스 기준 재부여를 검토했으나, 값 연속성 검사에서 데이터도 함께 점프함을 확인하고 기각함.

**처리 정책 (sensor_io):**

| 모드 | 규칙 | 비고 |
|---|---|---|
| 오프라인 (reader) | 타임스탬프 안정 정렬 → \|Δt\| < 1 ms이고 값이 같은 기록 제거 → 남은 gap 플래그 | 늦게 도착한 유효 샘플(1063–1065)도 보존. 이 시퀀스에서 15행 제거, `diff` 0으로 유효 샘플 손실 없음 확인 |
| 실시간 (스트림) | `t <= t_last_processed`인 샘플 폐기, 폐기 수를 진단 토픽에 기록 | 중복은 자동 제거. 늦게 도착한 유효 샘플은 손실 감수 (이 시퀀스 3개, gap 40 → 70 ms) |
| 공통 | IMU gap > 2 × 공칭 주기면 예측을 한 스텝으로 이어 가고 진단 경고 | 이 시퀀스 최대 129.8 ms |

### 2.3 sync vs extract

| | extract | sync |
|---|---|---|
| OXTS 개수 / 주기 | 1648 / 100.007 Hz | **154 / 9.995 Hz** |
| OXTS dt 중앙값 / p99 | 9.999 / 10.195 ms | 100.049 / 110.158 ms |
| OXTS 역순 / gap | 3 / 2 | 0 / 0 |
| velodyne 개수 / 주기 | 158 / 9.684 Hz | 154 / 9.684 Hz |

- sync는 velodyne 프레임마다 **시각이 가장 가까운 OXTS 샘플 하나**를 골라 붙인 것. OXTS 시각이 10 ms 격자 위에 있어 간격이 100 또는 110 ms로 나오며, LiDAR와 최대 약 ±5 ms 차이가 남음.
- sync에서 역순·gap이 사라진 것은 해결이 아니라 **다운샘플링에 가려진 것**.
- 결론: sync는 프레임 단위 비전 과제(LiDAR→이미지 투영, 라벨)용 가공본. **ESKF 입력은 extract(100 Hz)** 를 사용. sync는 IMU 정보의 약 90%를 버리고 시간 차이가 남으며 원본 문제를 숨김.

### 2.4 Calibration

| 파일 | 프로젝트 표기 | 회전 | 이동 (m) | 물리적 검증 |
|---|---|---|---|---|
| `calib_imu_to_velo.txt` | `T_velo_imu` (`x_velo = R·x_imu + T`) | ≈ I, 장착 기울기 약 0.85° | (−0.809, +0.320, −0.800) | IMU가 Velodyne보다 0.80 m 아래·0.81 m 뒤 → 차 안 IMU, 지붕 LiDAR와 일치. 반대 방향 해석은 LiDAR가 IMU보다 아래가 되어 기각 |
| `calib_velo_to_cam.txt` | `T_cam0_velo` | LiDAR FLU → 카메라 RDF 축 변환 | (−0.004, −0.076, −0.272) | Velodyne이 cam0보다 0.27 m 뒤, 0.08 m 위 → 지붕 앞 카메라, 뒤쪽 LiDAR와 일치 |
| `calib_cam_to_cam.txt` | 카메라 내부·rectification | — | — | 범위 밖 (S, K, D, R_rect, P_rect) |

- 판단 근거: 파일명만 신뢰하지 않고 **두 방향 해석을 물리적 배치와 대조**해서 결정 (devkit 설명과도 일치).
- ⚠️ **캘리브레이션 시각이 주행보다 늦음**: imu_to_velo 2012-05-25, velo_to_cam 2012-03-15, 주행 2011-09-26. 그사이 장착 변화가 없다고 **가정**함 → extrinsic 오차 실험에서 기준 extrinsic도 완벽하지 않을 수 있다는 근거.
- OXTS 출력 가속도·각속도는 장비 내부 처리(bias 보정 등)를 거쳤을 가능성 → 실제 저가 IMU보다 깨끗할 수 있음. IMU 입력·GNSS·정답이 모두 같은 장비에서 나오므로 KITTI는 **파이프라인 검증용**, 성능 평가는 UrbanNav에서 수행.

### 2.5 LiDAR 점별 시간 가정 검증 시도 (미완)

변환기는 점별 시간을 방위각으로 계산하며 **시계 방향 회전, 180°(뒤쪽) 시작**을 가정함 (`--rotation cw`). 근거: KITTI는 레이저가 정면을 볼 때 카메라를 트리거하고 스캔 중앙에 스탬프를 찍음 → 중앙 = 정면, 시작 = 뒤쪽으로 추정.

| 검증 시도 | 결과 | 판정 |
|---|---|---|
| 스캔 길이 vs 주기 | end − start 103.27 ms = 스캔 간격 103.27 ms | ✅ start~end가 **한 바퀴 전체**이고 빈틈 없음 |
| RViz `time` 채널 색 | 뒤쪽에서 이음매, 시계 방향으로 연속 | ⚠️ 변환기가 공식대로 계산했다는 확인일 뿐, 가정 자체의 검증 아님 |
| 파일 내 점 순서 (frame 50) | 고도각이 +2.2° → −24.5°로 단조 감소, ring 안에서는 0°부터 방위각 오름차순 | ❌ 파일이 **ring 순서로 재정렬**됨 (측정 순서라면 64개 레이저가 세로줄 단위로 섞여야 함) → 회전 방향·시작 각도 판단 불가 |
| 지면 ring 거리 점프 위치 (frame 30/50/90/130) | +88°, +87°, −97°, −127° (프레임마다 다름) | ❌ 옆쪽 구조물을 잡음. **평평한 지면은 평행이동에 불변**이라 이음매가 드러나지 않음 → 검사 설계 오류 |

**남은 방법:** 정답 궤적 기반 가설 비교. 시작 각도 {0, 90, 180, 270°} × 회전 방향 {cw, ccw} 각각으로 OXTS 속도를 써서 deskew → 스캔 k를 정답 상대 자세로 k+1에 옮겨 Chamfer distance 비교 → 최소인 가설 채택. LiDAR odometry(9~10주차) 첫 실험으로 수행.

**현재 상태:** 미검증 가정. LiDAR odometry 결과가 이상하면 우선 의심 대상. 가정이 바뀌면 변환기 옵션만 바꿔 bag 재생성.

### 2.6 OXTS 가속도 중력 포함 여부 (`scripts/audit/kitti_oxts_audit.py`)

2.2 오프라인 정책으로 정리한 1633 샘플 기준.

| 검사 | 결과 | 판정 |
|---|---|---|
| [1] 정지 구간 (\|v\| < 0.05 m/s, \|ω\| < 0.01 rad/s) | 0 샘플. 속도 3.07~6.46 m/s | 차가 한 번도 서지 않음 → 판단 불가 |
| [2] 주행 전체 평균 | `az` +9.795, `au` +9.807, \|a\| 중앙값 9.858 m/s² | **중력 포함** |
| [3] `ax − dvf/dt` = slope·sin(pitch) + c | slope −8.97, r −0.90, c +0.014 | `ax`에도 중력 성분 → **pitch 양수 = 앞 숙임(nose-down)** |

- slope가 −9.81이 아닌 이유: pitch 범위가 −0.79~+1.37°로 좁아 중력 신호가 ±0.3 m/s² 수준 → `dvf/dt` 미분 노이즈와 비슷한 크기. 설명변수(pitch)의 노이즈는 기울기를 0 쪽으로 깎음(errors-in-variables). r −0.90이라 판정에는 영향 없음.
- **ESKF 입력:** 바디 프레임 `ax/ay/az`(비력)를 그대로 쓰고 항법 프레임 중력 (0, 0, −g) 적용. `af/al/au`는 heading 기준 수평 프레임 값이라 IMU 입력으로 쓰지 않음.
- **초기화:** 정지 구간이 없어 정지 정렬·정지 bias 추정 불가 → 이 시퀀스는 주행 중 초기화 필요 (파이프라인 검증 시 OXTS 자세로 초기화 허용 여부 결정).

---

## 3. UrbanNav-HK-Data20190428

### 3.1 bag 인벤토리 (`scripts/audit/rosbag1_inventory.py`)

`2019-04-28-20-58-02.bag`, 40.48 GiB, 487.5 s, 19 토픽.

| 센서 | 모델 | 토픽 | 실측 | 비고 |
|---|---|---|---|---|
| IMU | Xsens MTi-10 | `/imu/data` | **100.0 Hz**, 48754개, jitter 0.23 ms, 최대 gap 14.3 ms | Medium-Urban-1 README의 400 Hz와 다름. frame_id `/imu` (앞 `/`는 ROS 2 TF2가 거부 → 변환기에서 제거). 단위·축·중력은 다음 단계 |
| LiDAR | Velodyne HDL-32E | `/velodyne_points` | 9.97 Hz, 4871개 | 필드 `x y z intensity ring`, **`time` 없음** (point_step 32, width ≈ 65.5k) → deskew는 방위각 근사 |
| Camera | 단안 | `/camera/image_color` | 10.0 Hz | 범위 밖 |
| GNSS | u-blox | `/ublox_node/fix` | 1 Hz, dt 정확히 1000.000 ms (jitter 0) | 수신기 epoch 시각 스탬프 → 3.2 |
| 기준 궤적 | NovAtel SPAN-CPT | `/novatel_data/inspvax` | **1 Hz**, 487개 | 토픽명 확인 (PDF `/novate_data`는 오타). 1 Hz → ATE 보간 방식 명시 |
| 정답 파생 | NovAtel 드라이버 | `/navsat/fix`, `/navsat/odom`, `/navsat/origin` | 1 Hz, frame `odom` | **BESTPOS/INSPVAX를 ROS 표준 메시지로 변환한 것** (3.5). 이름은 일반 GNSS 같지만 **입력 사용 금지** |
| 기타 | | `/novatel_data/{bestpos,corrimudata,inscov}`, `/ublox_node/{navpvt,navclock,rxmraw,...}` | 1~4 Hz | 커스텀 메시지, 시각은 본문(GPS week/sec 등) |

- header가 있는 토픽 전부 역순·중복·비인접 중복 0 → KITTI OXTS 같은 기록 이상 없음. `/navsat/fix`에 1.53 s gap 1건.

### 3.2 클럭 도메인과 시간 정렬

header.stamp − 기록 시각 (중앙값):

| 그룹 | 오프셋 | 해석 |
|---|---|---|
| imu −0.5 ms, navsat −0.3 ms, camera −5.6 ms, velodyne −25.5 ms | 작고 안정 | **호스트 ROS 시계** (드라이버 수신 시각). velodyne은 큰 메시지 처리 지연 |
| `/ublox_node/fix` | **−2390 ms** (−2462 ~ −2353), drift −1.1 ms / 8 min | 다른 도메인. 정수 초 + 18 s 차이 아님 → **UTC epoch** 추정 → **호스트 시계 ≈ UTC + 2.4 s** (지연 포함 상한) |

- README의 "하드웨어 동기화 없음"이 수치로 확인됨: 호스트 PC 시계가 NTP 미동기.
- velodyne header는 ROS1 드라이버 관례상 스캔 **마지막 패킷** 시각일 가능성 → KITTI(스캔 중앙)와 deskew 기준이 다름. 3.7에서 **"스캔 시작은 아님"**까지 확인 (기록 − header ≤ 52 ms < 스캔 주기 100 ms). 끝인지는 미확정.
#### 3.2.1 본문 시각 기준 재측정 (`scripts/audit/rosbag1_body_time.py`)

기록 시각 − 본문 시각(UTC) [ms]:

| 메시지 | 중앙값 | 최소 | 해석 |
|---|---|---|---|
| ublox navpvt / navclock / navstatus | 2390 ~ 2393 | **2352.6** | 인벤토리 header 결과(−2390)와 부호만 반대로 일치 |
| novatel bestpos | 2400 | 2396.6 | |
| novatel corrimudata | 2495 | 2386.1 | |
| novatel inscov | 2766 | 2657.0 | |
| novatel inspvax | 2930 | 2821.5 | bestpos보다 **0.53 s 늦게 도착** |

- novatel 4개 로그는 `gps_week_seconds`가 같은 epoch(46699000)인데 오프셋이 다름 → **같은 순간의 데이터가 PC에 다른 시각에 도착**. 기록 시각 = 실제 시각 + PC 시계 오차(공통) + 전송 지연(메시지별). INSPVAX가 큰 로그라 직렬 출력 순서상 늦는 것으로 추정.
- 지연 ≥ 0 → **PC 시계 − UTC ≤ 2.353 s** (관측 최솟값이 상한). 정밀값은 IMU 교차상관(3.6)으로.
- **정답 궤적 시각은 본문 시각(GPS week/sec)을 사용**. 기록 시각을 쓰면 INSPVAX에 0.53 s 추가 지연이 섞임.
- `/ublox_node/fix` header `nanosec 495037` = navpvt `nano 495037` → ublox fix header는 수신기 UTC를 그대로 옮긴 것.
- 윤초: NavPVT iTOW − UTC 필드 = **18.000 s**, RxmRAWX `leapS 18` → `utc = gps − 18` 확인.
- drift: ublox ~1 ms, novatel ~3.5 ms / 8 min → 시퀀스 내 상수 오프셋으로 처리 가능.

**적용 방법 (갱신):**
  1. GNSS·정답: 본문 시각 → `utc = 315964800 + week*604800 + sec − 18`
  2. 호스트 시계 토픽(IMU, LiDAR): `utc = header − Δ`, Δ ≤ 2.353 s
  3. Δ는 회전 구간 gyro z와 정답 yaw rate 교차상관으로 추정 (`scripts/audit/urbannav_imu_audit.py` [5])
  4. 시작·중간·끝 구간별 추정으로 drift 확인
- 관련 이슈 [#55](https://github.com/IPNL-POLYU/UrbanNavDataset/issues/55)(20200314 시퀀스): 보고된 17~18 s 차이는 대부분 GPS–UTC 윤초로 설명 가능. 미해결 스레드.

### 3.3 Extrinsic (`extrinsic.yaml`, body = IMU)

| 항목 | 값 | 판정 |
|---|---|---|
| `body_T_cam` | 캘리브레이션 값 (비자명 소수) | 카메라 광축 z → body **+y**, x → **+x**, y(아래) → **−z** ⇒ **IMU 축 = x 오른쪽, y 앞, z 위 (RFU)**. 반대 방향 해석은 카메라가 뒤를 봐서 기각. 카메라는 IMU 기준 17 cm 앞, 4.5 cm 아래 |
| `body_T_LiDAR` | R = Rz(+90°) (`2.67949e-08` = cos 90°), t = (0, 0, −0.28) | **설계값, 실제로는 역방향(`LiDAR_T_body`)** — 3.3.1. 올바른 `body_T_LiDAR`: **R = Rz(−90°), t = (0, 0, +0.28)** |
| `body_T_SPAN` | 단위행렬 | 별개 장비라 실제 값일 수 없음 → **미제공으로 간주**. ATE는 SE(3) 정렬 위주, lever arm 미지 명시 |
| GNSS 안테나 lever arm | 없음 | 0으로 두고 오차 요인 명시 |

- IMU 축 RFU는 데이터로 확인됨 (3.6).
- `body_T_LiDAR` 데이터 검증 (`scripts/audit/urbannav_lidar_extrinsic_check.py`): 회전 R의 기울기(정지 구간 지면 법선 vs body up)와 yaw 90°(직진 구간 BEV 위상상관 이동 방향 → body +y), LiDAR 지면 높이. **t_z는 주행 데이터로 관측 불가** (z 방향 lever arm은 yaw 회전에서 ω × r = 0, roll·pitch는 너무 작음) → 지면 높이 + 센서 배치 사진으로 판정.

#### 3.3.1 `body_T_LiDAR` 방향 판정

| 근거 | 결과 | yaml 그대로 (x_b = R x_L + t) | 역방향 (yaml = `LiDAR_T_body`) |
|---|---|---|---|
| 직진 43쌍 BEV 위상상관 | 차량 이동 = LiDAR **−x** (+176.8°), 스케일 1.01 | body −93° (후진) ❌ | body +90° (전진) ✅ |
| 정지 18스캔 지면 | LiDAR 높이 **2.00 m** (1.92~2.03) | IMU 2.28 m: HDL-32 상단(≈2.07 m)보다 위 ❌ | IMU 1.72 m: 지붕(≈1.5 m) 위 플랫폼 ✅ |
| 센서 배치 도면 (UrbanNav, 2021 플랫폼) | IMU가 HDL-32 아래, SPAN 위 | ❌ | ✅ |

- ⇒ **yaml `body_T_LiDAR`는 실제로 body → LiDAR 변환**. 사용값: `body_T_LiDAR = [Rz(−90°) | (0, 0, +0.28)]` (LiDAR +x = 차량 후방, LiDAR가 IMU보다 0.28 m 위).
- 같은 파일의 `body_T_cam`은 이름대로(cam → body)여야 카메라가 전방을 봄 → **한 파일 안에 규약 혼재** (카메라는 캘리브레이션 도구 출력, LiDAR는 수기 설계값으로 추정).
- 도면의 IMU 축(전면도에서 x 왼쪽 = 차량 오른쪽, y 지면 밖 = 전방, z 위) = RFU, 3.6과 일치. 도면은 Medium-Urban-1(ZED2, VLP-16, LS C16) 플랫폼이라 2019 판정의 주 근거는 데이터, 도면은 보조.
- 지면 법선 vs body up 0.6~2.9°, 방향이 정지 위치마다 다름 → 도로 횡단경사 영향이 지배, 장착 기울기 ≲ 1°.
- 확인 ✅: `--R "0,1,0;-1,0,0;0,0,1"` 재실행 → body **+86.8°** (전진). 판정 확정.
- 잔여 yaw: 칸 단위(≈3.8°)로는 구분 불가였음 → sub-cell 보간 추가 (합성 3° 주입 → gap 5: 3.55°, gap 10: 3.23°). `--gap 10` 실측: 진행 방향 = body **87.8°** (IQR 87.6~88.0, 20쌍) → **LiDAR가 차량 진행 방향 대비 ≈ 2° yaw 회전** (합성 과대추정 0.2° 감안 2.0~2.2°). IMU 데이터는 이 계산에 쓰이지 않음 — LiDAR-vs-차체 값.
- IMU-차체 yaw (`urbannav_imu_audit.py` [6], 직진 144 epoch, 합성 +3° → +3.07° 검증): **+1.26°** (같은 규약: 진행 방향이 IMU +x 쪽).
- ⇒ **LiDAR–IMU yaw ≈ +0.8 ~ 1.0°** (불확실성 ≈ ±0.5°). 20 m에서 ≈ 0.35 m 횡방향.

#### 3.3.2 20190428 extrinsic 최종값

| 항목 | 사용값 | 비고 |
|---|---|---|
| IMU 축 | RFU (x 오른쪽, y 앞, z 위) | 3.6, 도면 |
| `body_T_LiDAR` R | **Rz(−90°)** | yaml(Rz(+90°))은 역방향. 추정 잔여 yaw ≈ +0.9° (Rz(−89.1°)), 불확실성과 같은 크기라 기본값에는 미반영 → LiDAR-IMU 캘리브레이션(9~10주차)에서 재추정 |
| `body_T_LiDAR` t | **(0, 0, +0.28) m** | LiDAR가 IMU보다 위 |
| LiDAR roll/pitch | 0 | ≲ 1°, 도로 형상과 분리 불가 |
| `body_T_cam` | yaml 그대로 (cam → body) | 범위 밖 |
| 호스트 − UTC (Δ) | **2.29 s** (±0.1, ≤ 2.353) | 3.6 |

- extrinsic 오차 실험의 "실측 수준" 기준: yaw ≈ 1°, roll/pitch ≲ 1°.
- 지면 기울기: 대부분 정지에서 body +x(오른쪽) 방향 1~3° → LiDAR 롤 장착 ≈1°와 도로 crown 형상이 섞임, 이 방법으로 분리 불가 → LiDAR-IMU 캘리브레이션 단계 항목.
- Medium-Urban-1 `CENTER_LiDAR_T_IMU`(4.2)에도 같은 검사 적용 예정.

### 3.4 IMU 노이즈 (`xsens_imu_param.yaml`, imu_utils Allan variance 형식)

| | n (white) | w (random walk) |
|---|---|---|
| gyro | 7.43e-3 rad/s | 8.66e-5 |
| accel | 8.13e-3 m/s² | 1.21e-4 |

- 기억 기준 MTi-10 데이터시트(gyro ≈ 5.2e-4 rad/s/√Hz, accel ≈ 7.8e-4 m/s²/√Hz, **데이터시트 대조 필요**)보다 약 14배, 10배 큼. 10 ≈ √100 Hz → **샘플당 이산 표준편차**이거나 진동 포함 가능성. ESKF Q 구성 시 연속 밀도/이산 해석에 따라 10배 차이 → 단위 해석 결정 필요.

### 3.5 정답 궤적 품질과 `/navsat/*` 출처

INSPVAX 상태 (487 epoch, `rosbag1_body_time.py` [4]):

| position_type | 의미 | 개수 | 정확도 수준 |
|---|---|---|---|
| 56 | INS + RTK fixed | 90 (18%) | cm |
| 54 | INS + pseudorange differential | 286 (59%) | 수십 cm ~ 1 m |
| 53 | INS + single point | 62 (13%) | 수 m |
| 19 | PROPAGATED (GNSS 없이 INS만) | 49 (10%) | 시간에 따라 누적 |

- `ins_status`: GOOD 455, **FREE 32**. `receiver_status` 524288(POSITION_SOLUTION_INVALID) 29회. 첫 epoch `latitude_std` 0.25 m.
- ⚠️ **실시간 SPAN 출력이라 m급 정답**. 이 시퀀스에서 sub-meter 성능 주장은 정답 오차에 묻힘 → 20190428은 **개발용**, 성능 평가는 IE 후처리 Medium-Urban-1 (계획 유지 근거).
- `extended_status` 68 = CONVERGED(64) + **ZUPT(4)** → 시작 시점 정지 (속도 ≈ 0) → IMU bias 추정 가능 구간 (KITTI에는 없음). 구간 위치는 `--timeline`으로 확인.
- `/navsat/fix`: 위·경도가 BESTPOS와 소수점 끝자리까지 동일, 위치 비교 shift **+2.40 s / 0.01 m** → NovAtel 출력을 **호스트 시계로 재스탬프**한 것. `/navsat/odom` twist = INSPVAX (east, north) 속도, `/navsat/origin` = UTM 원점(추정). ⇒ 정답 파생, 입력 금지.
- ublox: 정답 대비 수평 오차 중앙값 5.35 m, p95 22 m (도심 단독 측위 수준). 위치 비교 shift +0.25 s는 진행 방향 위치 편향과 구분 불가 → 본문 시각이 UTC로 확인됐으므로 shift 0으로 간주.

#### 3.5.1 정답 품질 타임라인 (`rosbag1_body_time.py --timeline`, t=0: 12:58:01 UTC)

- **RTK fixed는 282~371 s 한 구간뿐** (h_std 0.06~0.3 m). 나머지는 PSRDIFF/PSRSP, h_std 0.3~**1.8 m** (최악 152~187 s).
- PROPAGATED/FREE(GNSS 단절) 1~6 s 구간이 전 시퀀스에 산재 (최장 112~117 s).
- 정지(ZUPT) **6회**: 0~27, 66~86, 218~225, 280~320, 357~365, 414~459 s (신호대기로 추정).
- ⇒ 이 시퀀스에서 정량 정확도 비교는 **RTK 구간(282~371 s)에서만** 의미. 그 외 구간 결과에는 정답 오차(h_std) 병기.

### 3.6 IMU 감사 (`scripts/audit/urbannav_imu_audit.py --offset 2.35`)

| 항목 | 결과 | 판정 |
|---|---|---|
| 단위 | gyro 최대 0.54 rad/s, 정답 yaw rate 대비 slope 1.00 | **rad/s** (PDF "m/s"는 오타) |
| 포화 | acc 최대 23 m/s² (요철 충격), 축별 극값 샘플 1개씩 | 포화 없음 |
| 축 | 전방 가속 → **+y** (r 0.98), yaw rate → **+z** (r 1.00), 구심(+왼쪽) → **−x** (r −0.91) | **RFU (x 오른쪽, y 앞, z 위) 확정** — 3.3 카메라 extrinsic 추정과 일치. REP-103(FLU)과 다름 → TF에서 z축 90° 회전 |
| 중력 | 정지 6구간 모두 +z ≈ 9.79, \|a\| 9.791 | 포함 |
| gyro bias | −0.0005 ~ −0.0011 rad/s, 450 s 동안 안정 | 정지 구간마다 재추정 가능 |
| acc x 평균 | 정지마다 −0.04 ~ 0.22 m/s² | 정차 위치의 도로 기울기(≈1.2°)로 추정 — 정지 데이터만으로 bias와 분리 불가 |
| orientation | Xsens 자체 쿼터니언 있음. yaw가 정답 heading과 약 10° 차이 | 자기 센서 기반 → **입력·정답 모두 사용 안 함** |
| covariance | 0.0004 (=0.02²) 등 고정값 | 드라이버 기본값 → 무시 |

**노이즈 (3.4 해석 확정):**

| | 정지 std (100 Hz) | yaml `_n` | 데이터시트 밀도 × √100 (기억 기준, 대조 필요) |
|---|---|---|---|
| gyro | 0.0051 ~ 0.0061 rad/s | 0.0074 | ≈ 0.0052 |
| acc | x 0.21, y 0.05, z 0.10~0.14 m/s² | 0.0081 | ≈ 0.0078 |

- gyro: 정지 std ≈ yaml ≈ 데이터시트 × √fs → yaml `_n`은 **100 Hz 샘플당 이산 std**로 해석 (연속 밀도로 쓰면 Q가 10배 과대).
- acc: 정지 std가 yaml의 6~26배 → **엔진 진동 지배**(특히 좌우 x). yaml 값 그대로면 필터가 IMU 가속도를 과신 → 차량 환경 Q는 실측 기반으로 키움.

**시간 오프셋 (호스트 − UTC):** yaw-rate 교차상관 **Δ = 2.293 s** (|r| 0.976 @ ±0.5 s, 0.996 @ ±0.2 s, 0.999 @ ±0.1 s → 분해능 약 ±0.1 s, 1 Hz 정답이 한계).
- 상한 2.353 s(3.2.1)와 모순 없음 → ublox 최소 전송 지연 ≈ 60 ms.
- ⇒ **Δ ∈ [≈2.19, 2.353] s, 중심 2.29 s**. IMU·LiDAR header → UTC: `utc = header − 2.29`. 오차 0.1 s ≈ 5 m/s에서 0.5 m (이 시퀀스 정답 오차 이하).
- LiDAR header 지연은 별도 (velodyne 기록 오프셋 −25 ms, 3.7).

**구간별 drift (`scripts/audit/urbannav_delta_drift.py --segments 4`, 각 약 122 s):**

| 구간 | 회전 epoch | A: ublox `기록 − UTC` 최소 (Δ 상한) | B: yaw-rate 교차상관 Δ | A − B (ublox 최소 지연) |
|---|---|---|---|---|
| 0 | 15 | 2.3717 | 2.295 | 77 ms |
| 1 | 15 | 2.3526 | 2.294 | 59 ms |
| 2 | 8 | 2.3627 | 2.301 | 62 ms |
| 3 | 23 | 2.3613 | 2.289 | 72 ms |

- A 기울기 −1.04 ms/min (전 epoch 직선 −0.45)은 비단조, 0구간이 만든 것 → 지연 바닥의 변동이지 drift 아님. B 기울기 −0.52 ms/min, 폭 11 ms.
- 최악 1.04 ms/min × 8.1분 ≈ 8 ms ≈ 5 m/s에서 4 cm → **상수 Δ = 2.29 s 유지**.
- B의 구간 간 재현성 ±6 ms ≠ 정확도. 공통 편향은 구간 비교로 안 보이므로 정확도는 ±0.1 s 유지.
- 도구 검증: 합성 drift 12 ms/min → A +11.9, B +12.4 복원. drift 0 → ±0.3 ms/min 이내.

### 3.7 변환 bag 검증 — 첫 60 s (`scripts/audit/rosbag2_converted_check.py`)

`urbannav_to_rosbag2.py --max-sec 60` → Humble `ros2 bag info`: 6781 msgs, 59.99 s, 1.1 GiB, sqlite3. imu 6000 / lidar 600 / fix 60 / tref 60 / gt 60 / tf_static 1. `/navsat/*`·NovAtel 원 로그 없음 (입력 분리 의도대로).

| 검사 | 관측 | 판정 |
|---|---|---|
| header − bag time: imu | −0.1 ~ −2.8, 중앙 −0.5 ms | 원 header 유지 ✅ |
| 〃 lidar | −14.4 ~ −52.0, 중앙 −23.7 ms | 3.2의 −25.5 ms와 일치 ✅ |
| 〃 fix (UTC + Δ로 재스탬프) | −81.7 ~ −135.9, 중앙 −96.8 ms, **#>0 = 0** | 2.29 − (2.353~2.462) 예상 범위 안. Δ가 과대가 아님 ✅ |
| 〃 ground truth | −637.9 ~ −640.7, 중앙 −639.0 ms, #>0 = 0 | INSPVAX 도착 지연 ≈ 0.64 s (3.2.1) ✅ |
| `/tf_static` | base→velo_link +x = (−1, 0, 0), z +0.28 | 3.3.1 수정값 반영 ✅ |
| header − time_ref | 2.290000 (전부) | config Δ ✅ |
| IMU (base_link), 첫 5 s | acc (+0.06, −0.18, +9.791), gyro ≈ 0 (std 0.005 rad/s) | 정지, 중력 +z ✅. y −0.18 = 약 1.05° 기울기 → 도로 횡경사 vs 장착 roll 미판정 |
| u-blox vs 정답 (ENU) | 수평 중앙 7.8 m (p90 22.7), along/speed +0.036 s (이동 30 epoch), **수직 중앙 +11.57 m** | 수평은 도심 single/float 수준. 수직은 한쪽 부호 → **고도 기준면 의심** (3.7.1) |

**LiDAR header 시점 (부등식):** 스캔이 다 모여야 publish되므로 기록 ≥ 스캔 끝 = 스캔 시작 + ~100 ms. 관측 기록 − header ≤ 52 ms → header가 스캔 시작이면 모순 ⇒ **header ≥ 스캔 끝 − 52 ms** (스캔 후반부 이후). ROS1 velodyne 드라이버 기본값(마지막 패킷 시각)과 부합하나, "끝"의 확정은 아님.

**검사 스크립트 검증:** 합성 ROS1 bag(정답 심음) → 변환기 → 검사. 심은 값 정확히 복원. Δ +0.2 s 오류 → `/gnss/fix #>0` 전부, [5] 불변 (fix·정답이 같은 Δ로 재스탬프되므로 [5]는 Δ를 못 봄). 윤초 17 → [5] along/speed +1.000 s.

#### 3.7.1 고도 기준면 (`rosbag1_body_time.py --height`)

| 항목 | 값 | 판정 |
|---|---|---|
| BESTPOS | altitude 6.43, undulation −2.20, datum_id 61 (WGS84) | NovAtel altitude = 해수면 기준, N = −2.2 m |
| INSPVAX | altitude 6.61, undulation −2.20 | 〃 |
| fix.altitude − NavPVT.height | 0.000 (n 488) | **u-blox fix = 타원체고** |
| NavPVT height − hMSL | −1.61 m (−1.62 ~ −1.61) | u-blox N. NovAtel과 0.6 m 차 = 지오이드 모델 차 |
| INSPVAX alt − BESTPOS alt | 중앙 0.000, p90 +0.53, max +4.67 | 대부분 일치, 일부 epoch에서 INS/GNSS 해 분리 |
| u-blox height − INSPVAX alt, 전체 (n 487) | 중앙 +8.08, p10 −8.9, p90 +46.2, max +87.7 m | u-blox 수직 오차 지배 |
| 〃 RTK fixed (n 90) | 중앙 −6.52, p10 −11.2, p90 +2.24 m | 정답 cm급에서도 폭 13 m |

- 기준면 불일치는 **실재** (u-blox 타원체고 vs 정답 해수면, 기대 차 ≈ N = −2.2 m). 그러나 3.7의 수직 +11.6 m와 **부호가 반대** → 원인 아님. 원인은 u-blox 수직 오차(도심 다중경로).
- 조치: 변환기가 정답을 `alt_ell = altitude + undulation`(epoch별)으로 **WGS84 타원체고**에 통일 (`NavSatFix.altitude` 정의와 일치). CSV에 `alt_ell, alt_msl, undulation` 보존, config `gt_altitude_datum: msl`. 합성 테스트: 수정 전 수직 −2.50 m(심은 N) → 수정 후 0.00.
- 재변환 예상: 3.7 [5] 수직 중앙 +11.6 → ≈ +13.8 m, map 원점 높이 6.61 → ≈ 4.41 m.
- 설계 함의: u-blox 높이는 이 시퀀스에서 수십 m 이상치 → GNSS 측정은 수평 위주, 수직 공분산 크게.

---

## 4. UrbanNav-HK-Medium-Urban-1 (2026-12-15 감사)

TST, 2021-05-17 02:32:55~02:46:01 UTC (785.5 s), 2 loop. 원 데이터 `~/data/urbannav/2`. 결론 요약:

| 항목 | 20190428 | Medium-Urban-1 |
|---|---|---|
| 호스트 − UTC (Δ) | 2.29 s | **0** (+0.008 ± 0.1) |
| IMU | 100 Hz, RFU | **400 Hz**, RFU (같은 장착) |
| LiDAR extrinsic | yaml 역방향, Rz(−90°) | yaml R = I **맞음**, LiDAR 0.28 m 위 |
| 정답 | 실시간 SPAN, RTK 18 %, MSL | **IE 후처리**, Q1 7 % / Q2 75 %, **타원체고**, std 없음 |
| GNSS 입력 | `/ublox_node/fix` | bag에 없음 → **F9P NMEA**, 131 s 고장 구간 |

### 4.1 파일 (sha256)

| 파일 | sha256 |
|---|---|
| `UrbanNav-HK_TST-20210517_sensors.bag` (32.82 GiB) | `612f6239e6d5a2cc59aa7d01be86d1c0a35f401f22eede4a9fe75eeb67425ffa` |
| `UrbanNav_TST_GT_raw.txt` | `9d48bb497878aafbd17290789560394c72ecafec20c9e0eaff448418695d92bf` |
| `1_UrbanNav-HK-Medium-Urban-1.zip` (RINEX + NMEA 20개) | `b265d9983533b2c038ba2ec46c90a4c078bef5119fef128e6b843af3a1bc5fe2` |
| `extrinsic.yaml` | `ab740437b6ede69f41196ca2e89eb99239714b8d1aec57463cfb0e7c9657c916` |
| `xsens_imu_param.yaml` | `55da278a30572015d2ab4024ae1dfc11abb1fb54f252498ce318152c6d39ecd5` |

### 4.2 bag 인벤토리 (`rosbag1_inventory.py`)

| 토픽 | n | 주기 | `header − 기록` 중앙 | 비고 |
|---|---|---|---|---|
| `/imu/data` | 314194 | 400.3 Hz (dt 2.498 ms, jitter 0.15) | −0.3 ms | gap 112개(최대 10.2 ms ≈ 3샘플), 비인접 중복 3행. frame_id `/imu` |
| `/velodyne_points` | 7848 | 9.99 Hz | **−122.6 ms** | 필드 x y z intensity ring **time** (2019엔 time 없음). −100 ms(1회전) − 전송 → header ≈ 스캔 시작으로 추정 |
| `/right/velodyne_points` | 7788 | 9.91 Hz | −106.7 ms | slant, time 있음 |
| `/left/lslidar_point_cloud` | 7856 | 9.64 Hz | −0.9 ms | slant, 수신 시각 스탬프, time 없음 |
| `/novatel_data/inspvax` | 786 | 1 Hz | (header 없음) | 시각은 본문 GPS week/sec |
| `/time_reference` | 785 | 1 Hz (jitter 19 ms) | −0.3 ms | `time_ref` = NMEA 시각 |
| ZED2 left/right | 11763 | 15 Hz | −67 ms | 범위 밖 |

- **GNSS fix 토픽 없음.** header가 있는 토픽은 전부 호스트 시계 → 이 표만으로는 호스트 − UTC를 판정할 수 없음(PC − PC).

### 4.3 시간 (`rosbag1_body_time.py`, `urbannav_imu_audit.py`)

| 경로 | 값 | 의미 |
|---|---|---|
| `/time_reference` 기록 − `time_ref` | 중앙 +306, **최소 +197**, 최대 +453 ms, drift 1.3 ms / 13 min | 지연 ≥ 0 → **Δ ≤ 0.197 s** |
| INSPVAX 기록 − (GPS 본문 − 18 s) | **0.0 / 0.0 / 0.0 ms** | 후처리 정답을 UTC 기록 시각으로 삽입. 수신 지연 개념 없음 |
| IMU gyro z vs 정답 yaw rate 교차상관 | **+0.008 s** (\|r\| 0.999 @ ±0.1 s) | Δ 직접 측정, 분해능 ±0.1 s |

- ⇒ **Δ = 0** (호스트 = UTC, 하드웨어 동기화 README와 일치). NMEA 도착 지연 ≈ 0.2~0.45 s → GNSS는 header가 아니라 GGA의 UTC 시각으로 스탬프.

### 4.4 IMU (`urbannav_imu_audit.py --offset 0`)

| 항목 | 결과 | 판정 |
|---|---|---|
| 단위·포화 | gyro 최대 0.675 rad/s, acc 최대 20.1 m/s² | rad/s, 포화 없음 |
| 축 | 전방 → +y (r 0.98, slope 1.03), yaw → +z (r 1.00), 왼쪽 → −x (r −0.93) | **RFU**, 2019와 같은 장착 |
| 중력 | 정지 10구간 \|a\| 9.790~9.792 | 포함 |
| gyro bias | x −0.0012~−0.0022, **z −0.0022~−0.0029 rad/s** | 미보정 시 785 s에 yaw ≈ 110° |
| acc x 평균 | 정지마다 −0.40 ~ +0.29 m/s² | 정차 위치 횡경사(±2.4°) |
| IMU-진행방향 yaw | +0.45° (직진 262 epoch) | 2019 +1.26° |
| orientation / covariance | Xsens 쿼터니언, 고정 covariance | 사용 안 함 |

**노이즈:**

| | 정지 std (400 Hz) | yaml `_n` (400 Hz) | 2019 정지 std (100 Hz) × 2 |
|---|---|---|---|
| gyro y, z | **0.0099~0.0113** | 0.0103 | 0.0102~0.0122 |
| gyro x | **0.020~0.030** | 0.0102 | — |
| acc x / y / z | 0.39~0.44 / 0.10~0.12 / 0.06~0.10 | 0.011 | — |

- gyro y·z: 정지 std ≈ yaml ≈ 2019 × √(400/100) → **백색잡음, yaml `_n` = 400 Hz 샘플당 이산 std** (3.4 해석 유지). 연속 밀도 0.0103/√400 = 5.1e-4 rad/s/√Hz (MTi-10 데이터시트 0.03 °/s/√Hz ≈ 5.2e-4와 대조 필요).
- yaml 비 1.38(400 Hz / 100 Hz): 이번 yaml은 실측과 일치, 2019 yaml이 2019 실측보다 1.2~1.4배 컸던 것.
- gyro x(차량 좌우 = pitch rate)와 acc x가 진동으로 커짐 → **Q는 축별 실측값**.

### 4.5 Extrinsic (`extrinsic.yaml`, `urbannav_lidar_extrinsic_check.py --delta 0 --R I --gap 10`)

| 근거 | 결과 |
|---|---|
| 직진 15쌍 BEV 위상상관 | 진행 방향 LiDAR **+87.8°** (IQR 87.7~87.9), 스케일 1.00 → **R = I 맞음** (body +y 전방) |
| 정지 30스캔 지면 | LiDAR 높이 **1.993 m** (2019 2.00 m), 법선 vs up 0.5~3.9° |
| 지면 법선 − IMU 중력 방향 (정지별) | 앞뒤 성분 +0.002~+0.008 rad 일정 → **LiDAR–IMU pitch ≈ 0.26°**. 좌우 성분은 두 무리(−0.004 / +0.03~0.04): IMU는 차선 하나, LiDAR는 4~20 m 도로 crown → roll은 이 방법으로 불가 |

- **규약:** 이 파일은 `X_T_IMU` = **X → IMU** (주석 "Left camera to IMU", "from Center Lidar to IMU"와 일치)를 파일 전체에서 일관되게 씀. 일반 `A_T_B`(B → A)와 반대. 근거: 카메라 R은 cam → IMU로 읽어야 광축이 +y(전방), LiDAR는 이렇게 읽으면 IMU 1.71 m(2019 1.72 m, 도면상 IMU가 HDL-32 아래).
- `CENTER_LiDAR_T_IMU` ⇒ `imu_link_T_velo_link = [I | (0, 0, +0.28)]`.
- **잔여 yaw:** LiDAR 87.8° vs IMU 89.55° → **LiDAR–IMU ≈ 1.75°** (±0.5, 도구 과대 0.2° 감안 1.5~1.8°). 단 LiDAR-차체 87.8°가 장착이 다른 2019와 **0.1°까지 같음** → 도구 계통 편향(deskew 안 함, BEV) 가능성. 기본값 미반영, 점별 time으로 deskew 후 재측정 / 9~10주차 캘리브레이션.
- `ANTENNA_T_IMU` (0, 0.86, −0.31): 같은 규약 → 안테나 IMU 앞 0.86, 아래 0.31 m(지상 ≈ 1.40 m, 지붕 안테나로 타당). 수기 측정 ±0.1, 수직 방향은 데이터 미검증.
- `body_T_SPAN` t_z 0.14: 이름 패턴이 다르고 도면(SPAN이 IMU 아래)과 이름대로 읽기가 상충 → **미결**, identity + SE(3) 정렬 ATE.
- `*_CAMERA_T_IMU` t_z ≈ −3.0 m: R은 cam → IMU로 타당, 이동은 여전히 비현실적 (범위 밖).

### 4.6 정답 (`urbannav_gt_txt_audit.py --bag`)

- txt: IE 내보내기, 787 epoch(1 Hz, gap 0), 열 `UTCTime Week GPSTime Latitude Longitude(D M S) H-Ell VelBdyX/Y/Z AccBdyX/Y/Z Roll Pitch Heading Q`. **SD 열 없음.** GPS − UTC = 18.000.
- **bag INSPVAX = txt 그대로** (786 epoch 매칭, 수평 0.00 mm, 고도·자세 차 0, 기록 시각 = UTCTime ±0.0 ms). txt 첫 epoch는 bag 시작 전.
- INSPVAX 필드는 NovAtel 의미가 **아님**:

| bag 필드 | 실제 내용 |
|---|---|
| `position_type` | **IE Q** (786/786 일치). NovAtel enum 아님 |
| `altitude` / `undulation` | **H-Ell (타원체고)** / 0. 2019(해수면 + undulation)와 반대 |
| `north_velocity` / `east_velocity` / `up_velocity` | **VelBdyY(전방) / VelBdyX(우측) / VelBdyZ** (r 1.00). ENU와 r ≈ 0 |
| `azimuth` | Heading, 북 기준 시계방향, **±180** |
| `ins_status`, `extended_status`, 모든 std | 0 (정보 없음) |

- 품질 Q: **Q1 fixed 56 (7.1 %)**, Q2 590 (75.0 %), Q3 125 (15.9 %), Q4 16 (2.0 %). Q1은 632~656, 721~735 s. Q3·Q4 연속 구간: 163~185, 473~540 s.
- ⚠️ std가 없어 **정답 오차를 이 데이터로 정량화 불가**. IE 양방향 스무딩이라 float도 실시간보다 좋음(통상 dm급, 미검증). 평가: ATE를 Q별로 분리 보고, Q3·Q4 구간 표시.
- H-Ell 2.12~5.87 m.

### 4.7 GNSS (NMEA, `nmea_gga_audit.py --gt`)

| 파일 | GGA | 공백 | fix | 수평 중앙 / p90 | 수직 (MSL+N) 중앙 | GST | \|오차\|/σ |
|---|---|---|---|---|---|---|---|
| **ublox.f9p** | 658 | **131 s 1개** (t 557~688, 02:42:12~02:44:23) | 2: 97 % | **2.41 / 4.32 m** | +4.61 (Q1 +3.42, p10~p90 2.9~4.2) | 있음 (alt σ 5.4) | **수평 0.72, 수직 0.94** |
| ublox.f9p.splitter | 778 | 2 s × 10 | 2: 100 % | 3.44 / 5.51 (**Q1 0.65**) | +8.77 | 없음 | — |
| ublox.m8t.GC | 776 | 2 s × 12 | 1: 95 %, 0: 5 % | 36 / 220 m | — | 있음 | — |

- 지오이드고 N = **−1.6 m** (전 epoch, 2019 u-blox −1.61과 같음), DTM W84. `MSL` 그대로 쓰면 모든 행이 +1.6 m 더 나빠짐 → **NavSatFix.altitude = MSL + N**.
- 수직 bias가 수신기마다 다름(F9P +3.4, splitter +8.0 @ Q1) → 기준면이 아니라 **수신기 수직 오차**. GNSS factor는 수평 위주 / 수직 σ 크게(GST alt σ가 이미 5 m대).
- F9P GST σ는 정직 → covariance에 그대로 사용 (4.1 계획의 HDOP × σ₀ 근사 대신).
- splitter는 정답 Q1에서 수평 0.65 m → 정답 장비 안테나를 분배받은 것으로 추정. 입력 미사용.
- **결정 (2026-12-15):** GNSS 입력 = **F9P만**, 131 s 공백은 GNSS 단절 구간으로 유지.
- `/time_reference`(785개)와 GGA 개수가 맞는 파일이 없음 → 출처 **미결**. 호스트 = UTC라 사용할 필요 없음.
- 로그에 UBX 바이너리가 섞여 있음(F9P 37줄, splitter 614줄) → 체크섬 검증 필수.

### 4.8 변환기에 필요한 변경 (`config/urbannav_mu1.yaml`)

- `host_minus_utc_s: 0`, `gt_altitude_datum: ellipsoid` 지원 (현재 `msl` 아니면 종료).
- GNSS 입력을 NMEA(GGA + GST)에서 생성: 스탬프 = GGA UTC, 고도 = MSL + N, covariance = GST σ².
- 정답 CSV: `north/east_velocity`를 `v_fwd / v_right`로 이름 변경(ENU 아님), `position_type` → `ie_q`, std 0 → 정답 covariance 없음 표기.
- extrinsic: `imu_link_T_velo_link = [I | 0,0,0.28]`, `imu_link_T_gnss_link` t = (0, 0.86, −0.31).

### 4.9 변환 결과 (`urbannav_to_rosbag2.py --config config/urbannav_mu1.yaml --nmea ...`, `rosbag2_converted_check.py`)

- 합성 bag 테스트(`tests/test_urbannav_convert_mu1.py`): heading −135°, 5 m/s, N −1.6, GST σ, 3 s 공백 → fix 수·고도·covariance·ENU 속도·twist 전부 복원.
- 기존 코드의 twist(`R.T @ [ve, vn, vu]`)는 MU1 필드(body 속도)를 ENU로 보고 한 번 더 회전했을 것 → 필드 의미를 config로 받아 수정.
- **전체 변환:** imu 314194, lidar 7848, gt 786, fix 656 (GGA 658 중 bag 구간 밖 2개 제외).

| 항목 | 예상 | 관측 |
|---|---|---|
| [1] `header − bag` | imu −0.3, lidar −122.6, fix·gt 0, `#>0` 0 | ✅ 전부 일치 |
| [2] LiDAR +x | base_link −y(오른쪽), +0.28 m | ✅ |
| [3] `header − time_ref` | 0 | 0.000000 ✅ |
| [4] IMU (base_link, 정지 5 s) | (+0.09, −0.27, 9.79) | (+0.090, −0.265, +9.787) ✅ |
| [5] 수평 / 수직 | 2.41 / +4.61 (4.7, txt GT 경로) | **2.40 / +4.62** ✅ 서로 다른 두 경로 일치 → 변환기 검증 |
| [5] along-track | ≈ 0 | 60 s 시험: −3.51 m (−0.42 s) ❌ → 전체: 중앙 −0.62 m, `along = −0.06 m + (−0.048 s)·speed`, 속도 3구간 −0.32 / −0.07 / −1.75 m (비단조) |

- along-track: 60 s 시험의 −3.5 m는 **표본 문제**(이동 25 epoch). 전체에서 절편 ≈ 0, 기울기 −0.05 s(분해능 ±0.1 s 이하, 비단조) → **시간 보정 불필요**. 0.05 s × 10 m/s = 0.5 m ≪ F9P 수평 오차 2.4 m.
- 안테나 lever arm(앞 0.86 m)은 F9P 오차에 묻혀 이 비교로는 관측 불가.

---

## 5. 미결 사항

- [x] KITTI 해시, sync 폴더 시간 통계, calib 방향·단위
- [x] KITTI extract 시간 통계 및 OXTS 비단조 분석
- [x] 감사 스크립트에 비인접 중복 검사 추가 — 2.2.1
- [ ] Velodyne 회전 방향·스캔 시작 각도 검증 — 2.5 참고. 파일 순서·지면 검사로는 불가, 정답 궤적 기반 가설 비교로 9~10주차에 수행
- [ ] KITTI 타임스탬프 시간대 확인 (변환기는 UTC로 해석, 현지 시각이면 bag 절대 시각만 2 h 이동, 상대 시각 영향 없음)
- [x] OXTS 가속도에 중력 포함 여부 — 2.6 (포함, 정지 구간 없음)
- [x] 변환 bag을 Humble `ros2 bag info`로 열리는지 확인 (rosbags writer metadata v8) — 5103 msgs, 16.47 s, 367.9 MiB
- [x] `ros2 bag play` + RViz2로 점군·TF 확인 (velo_link가 imu_link 위, 점별 time 채널 표시)
- [x] 20190428 bag 토픽·자료형·개수·공통 시간 구간 — 3.1
- [x] 20190428 IMU 단위, 축 방향, 중력 포함 여부 — 3.6 (rad/s, RFU, 중력 포함)
- [x] 20190428 LiDAR PointCloud2 필드 — ring 있음, time 없음 (3.1)
- [x] 20190428 extrinsic 파일 내용 — 3.3 (LiDAR z 부호 검증은 남음)
- [x] 20190428 bag ↔ GPS 시간 오프셋 추정 — Δ = 2.29 s (±0.1), 상한 2.353 s (3.2.1, 3.6)
- [x] Δ 구간별 drift 확인 — 3.6 참고. 상수 Δ 유지
- [x] `/navsat/*` 토픽 출처, INSPVAX 상태 플래그, 윤초 확인 — 3.2.1, 3.5
- [x] `body_T_LiDAR` 방향 — yaml은 역방향, 실제 Rz(−90°), t_z +0.28, 잔여 yaw ≈ 1° (3.3.1, 3.3.2)
- [x] ROS1 bag → ROS2 변환 후 메시지 수·시각 보존 대조 — 첫 60 s (3.7). 전체 변환은 RViz2 확인 후
- [x] 변환 bag RViz2 확인 — Grid z −1.72 m 평면이 지면 링과 일치
- [x] 전체 변환 (imu 48754, lidar 4871, fix 488, gt 487) — `#>0` 전부 0, gt h−b 최대 −531.5 ms, [5] 수평 중앙 5.60 m (p90 14.1), 수직 +10.27 m = 3.7.1 H4 +8.08 + 2.2 (N) → 변환 전후 일치
- [x] 고도 기준면: u-blox 타원체고 vs INSPVAX 해수면, 변환기에서 타원체고로 통일 (3.7.1)
- [x] 수정된 변환기로 재변환 → [5] 수직 +13.77 m, map 원점 높이 4.4137 m (예상 +13.8 / 4.41)
- [ ] 정지 구간 acc y ≈ −0.18 m/s² (≈1°): 도로 횡경사 vs IMU 장착 roll — 정지 6구간 비교
- [x] velodyne header = 스캔 끝 — LiDAR–IMU yaw 비교로 오프셋 +14 ms (2026-12-29, docs/lidar.md S2)
- [x] Medium-Urban-1 감사 — 4장 (Δ 0, IMU 400 Hz RFU, LiDAR R = I, 정답 IE 필드 의미, F9P NMEA)
- [ ] MU1 LiDAR–IMU 잔여 yaw 1.75°: 2019와 같은 87.8° → 도구 편향인지 deskew 후 재측정 (4.5)
- [x] MU1 `/velodyne_points` header = 스캔 시작 — 점별 `time` 범위 [0, 100] ms (2026-12-29, docs/lidar.md S2)
- [ ] MU1 `body_T_SPAN` 방향, `/time_reference` 출처 (4.5, 4.7)
- [x] 변환기 MU1 지원 + 전체 변환 검증 (4.8, 4.9)
- [ ] MU1 변환 bag RViz2 확인 (선택)
