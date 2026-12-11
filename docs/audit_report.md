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
| 해시 | TODO |
| 센서별 시간 통계 | TODO — `scripts/audit/kitti_ts_audit.py` |
| OXTS 주기·누락 (unsync) | TODO |
| velodyne scan 시간 (end − start) | TODO |
| 점별 시간 | 없음 → deskew는 start/end 선형 보간 **근사**로 명시 |
| calib 파일 방향·단위 | TODO (`calib_imu_to_velo`, `calib_velo_to_cam`, `calib_cam_to_cam`) |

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

- [ ] KITTI 해시 및 시간 통계
- [ ] 20190428 bag 토픽·자료형·개수·공통 시간 구간 (`rosbags`)
- [ ] 20190428 IMU 단위, 축 방향, 중력 포함 여부
- [ ] 20190428 LiDAR PointCloud2 필드 (ring, time)
- [ ] 20190428 extrinsic 파일 내용
- [ ] 20190428 bag ↔ GPS 시간 오프셋 추정
- [ ] ROS1 bag → ROS2 변환 후 메시지 수·시각 보존 대조
