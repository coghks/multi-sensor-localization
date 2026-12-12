# G0 Data Audit Report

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
| OXTS 주기·누락 (unsync) | 100.007 Hz. idx 1030~1063 구간에 **중복 재기록과 누락** 존재 — 2.2 |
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
| 1059→1060 | +70.0 ms | −1.002° (≈ +7 step) | 실제 누락 |
| 1062→1063 | −50.2 ms | +0.709° (≈ −5 step) | 늦게 도착한 샘플 (중복 아님) |

- **데이터와 타임스탬프가 함께 점프** → 스탬프 오류가 아니라 기록 자체의 중복·누락.
- 값 비교: 1035≡1041, 1036≡1042, 1042≡1048 **완전 일치** (이미 기록한 샘플을 원래 스탬프로 재기록, 로거 버퍼 재전송으로 추정). 1057 vs 1063은 불일치 → 1063은 1059~1060 누락 구간을 일부 메우는 **늦게 도착한 유효 샘플**로 추정.
- 연속 기록이 아니라서 `dup`(dt == 0) 검사에는 걸리지 않음 → 감사 스크립트에 "비인접 중복" 검사 추가 필요.

**경과 기록:** 처음에는 구간 합계가 정상 경과 시간과 같다는 점에서 "데이터는 정상, 스탬프만 흔들림"으로 가정하고 인덱스 기준 재부여를 검토했으나, 값 연속성 검사에서 데이터도 함께 점프함을 확인하고 기각함.

**처리 정책 (sensor_io):**

| 모드 | 규칙 | 비고 |
|---|---|---|
| 오프라인 (reader) | 타임스탬프 안정 정렬 → \|Δt\| < 1 ms이고 값이 같은 기록 제거 → 남은 gap 플래그 | 늦게 도착한 유효 샘플(1063)도 보존 |
| 실시간 (스트림) | `t <= t_last_processed`인 샘플 폐기, 폐기 수를 진단 토픽에 기록 | 중복은 자동 제거. 늦게 도착한 유효 샘플은 손실 감수 |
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

---

## 3. UrbanNav-HK-Data20190428

### 3.1 센서 (Info PDF 기준)

| 센서 | 모델 | 토픽 | 비고 |
|---|---|---|---|
| IMU | Xsens MTi-10 | `/imu/data` | 각속도 단위가 PDF에 m/s로 표기됨(오타 추정) → **rad/s인지 bag에서 확인**. 자체 orientation 쿼터니언 포함 → ESKF 입력·정답으로 사용하지 않음 |
| LiDAR | Velodyne HDL-32E | `/velodyne_points` | ring / point time 필드 **미검증** |
| Camera | 단안 | `/camera/image_color` | 범위 밖 |
| GNSS | u-blox | `/ublox_node/fix` | 수신기 자체 위치 해 |
| 기준 궤적 | NovAtel SPAN-CPT | `/novatel_data/inspvax` | GPS time 기록. PDF에는 `/novate_data/inspvax`로 표기 → **실제 토픽명 확인** |

### 3.2 시간 정렬

- README: 파일럿 데이터라 하드웨어 시간 동기화 없음, bag 시각과 GPS 시각 사이에 차이 존재.
- 관련 이슈 [#55](https://github.com/IPNL-POLYU/UrbanNavDataset/issues/55)는 20200314 시퀀스에 관한 것. 보고된 차이 17~18 s는 대부분 **GPS–UTC 윤초(18 s)** 로 설명되며, 실제 비동기 오차는 1 s 안팎일 가능성. 스레드는 미해결.
- 적용 방법:
  1. `utc = 315964800 + week*604800 + sec − 18`
  2. bag header stamp와 비교해 잔여 오프셋 산출
  3. 회전 구간에서 IMU gyro z와 inspvax heading 미분의 교차상관으로 정밀 추정
  4. 시작·중간·끝 구간별 추정으로 drift 여부 확인
- `/ublox_node/fix` header stamp의 클럭 도메인(ROS 수신 시각 vs GPS 시각) **미검증**.

### 3.3 Extrinsic

TODO — `UrbanNav-HK-Data20190428/` 폴더의 파일 내용 확인 후 작성. Medium-Urban-1 항목(4.2)의 확인 사항을 동일하게 적용.

---

## 4. UrbanNav-HK-Medium-Urban-1 (예정)

### 4.1 구성 (README 기준)

- bag 토픽: `/velodyne_points`, slant LiDAR 2개, ZED2 stereo, `/imu/data` (Xsens MTi-10, 400 Hz), `/novatel_data/inspvax`(SPAN-CPT + IE), `/time_reference`
- **GNSS fix 토픽 없음** → `ublox.f9p.nmea`의 GGA를 NavSatFix로 변환, `/time_reference`로 ROS 시각 정렬. covariance는 HDOP × σ₀ 근사
- F9P 고장 구간 존재 (issue#11) → GNSS 단절 실험 사례로 활용
- Ground truth CSV 1 Hz → ATE 계산 시 보간 방식 명시

### 4.2 `extrinsic.yaml` 확인 사항

| 항목 | 내용 | 판정 |
|---|---|---|
| `CENTER_LiDAR_T_IMU` | 회전 identity, 이동 z = 0.28 m | 설계(nominal)값으로 추정. 행렬 이름(`A_T_B`)과 주석("from Center Lidar to IMU")의 방향이 상충 → **0.28 부호 검증 필요** |
| IMU 축 정의 | 카메라 행렬 분석상 IMU는 x=오른쪽, y=앞, z=위로 추정 | REP-103과 다를 수 있음 → 정지 구간 가속도 +z ≈ 9.8, 직진 가속 축 확인 |
| `*_CAMERA_T_IMU` 이동량 | z ≈ −3.0 m | 물리적으로 비현실적 → **의심 값** (카메라는 범위 밖) |
| GNSS 안테나 lever arm | 파일 하단(48~81행) 미확인 | 없으면 0으로 두고 오차 요인 명시 |
| SPAN 기준점 ↔ IMU | 미확인 | 없으면 SE(3) 정렬 ATE 위주, 절대 오차는 "기준점 불일치 포함" 표기 |

---

## 5. 미결 사항

- [x] KITTI 해시, sync 폴더 시간 통계, calib 방향·단위
- [x] KITTI extract 시간 통계 및 OXTS 비단조 분석
- [ ] 감사 스크립트에 비인접 중복 검사 추가
- [ ] Velodyne 회전 방향·스캔 시작 각도 검증 — 2.5 참고. 파일 순서·지면 검사로는 불가, 정답 궤적 기반 가설 비교로 9~10주차에 수행
- [ ] KITTI 타임스탬프 시간대 확인 (변환기는 UTC로 해석, 현지 시각이면 bag 절대 시각만 2 h 이동, 상대 시각 영향 없음)
- [ ] OXTS 가속도에 중력 포함 여부 (정지 구간 az ≈ +9.8?)
- [x] 변환 bag을 Humble `ros2 bag info`로 열리는지 확인 (rosbags writer metadata v8) — 5103 msgs, 16.47 s, 367.9 MiB
- [x] `ros2 bag play` + RViz2로 점군·TF 확인 (velo_link가 imu_link 위, 점별 time 채널 표시)
- [ ] 20190428 bag 토픽·자료형·개수·공통 시간 구간 (`rosbags`)
- [ ] 20190428 IMU 단위, 축 방향, 중력 포함 여부
- [ ] 20190428 LiDAR PointCloud2 필드 (ring, time)
- [ ] 20190428 extrinsic 파일 내용
- [ ] 20190428 bag ↔ GPS 시간 오프셋 추정
- [ ] ROS1 bag → ROS2 변환 후 메시지 수·시각 보존 대조
