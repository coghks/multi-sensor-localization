# Multi-Sensor Real-Time Localization

GNSS · IMU · LiDAR를 비동기로 융합하는 실시간 위치추정 시스템 개인 R&D 프로젝트.
데이터 감사 → 시간·공간 정렬 → ESKF 상태추정 → LiDAR 융합 → 장애 주입 검증까지를 하나의 재현 가능한 시스템으로 구축한다.

> **Status: WIP — TF·시간 버퍼·동기화 (3~4주차)** (2026.12 시작)

## 목표

- GNSS-IMU **ESKF** (15차원 오차 상태, SO(3) 자세 오차) 직접 구현: Python 수치 검증 → C++/Eigen 이식
- **LiDAR odometry** (point-to-plane ICP/GICP, deskew, 퇴화 검출)와 비동기 융합
- GNSS 단절, 시간 오차, IMU·LiDAR·extrinsic 오류를 **반복 가능하게 주입**하고 정량 평가
- 차량 데이터(KITTI, UrbanNav)로 만든 상태추정기를 **보행 로봇(4족 → 2족)** 시뮬레이션(Genesis)으로 확장

전체 계획: [`docs/project_plan_v1.1.pdf`](docs/project_plan_v1.1.pdf)

## 로드맵

| 주차 | 단계 | 내용 | 상태 |
|---|---|---|---|
| 1~2 | G0 | Sensor data validation (데이터 감사), 환경 구축, reader 및 ROS2 replay | ✅ |
| 3~4 | — | TF, 시간 버퍼, 동기화, IMU/GNSS 처리 ([기록](docs/time_sync.md)) | 🔄 Python 코어 완료, ROS 2 래퍼 남음 |
| 5~6 | — | Python EKF/ESKF, 합성 데이터 검증 ([기록](docs/eskf.md)) | ✅ 합성 테스트 통과 |
| 7~8 | B0/B1 | C++ ESKF, GNSS-IMU 통합 ([기록](docs/eskf_cpp.md)) | ✅ B1 = Python, B0 비교 완료 |
| 9~10 | B2 | LiDAR odometry, local map, deskew ([기록](docs/lidar.md)) | ✅ 100 m drift MU1 0.16 %, 2019 0.48 % |
| 11~12 | B3/B4 | LiDAR-IMU-GNSS 융합, 장애 대응 ([기록](docs/lidar.md)) | 🔄 Python 완료: MU1 131 s 단절 최대 48 → 8 m, 장애 주입 발산 없음. C++ 노드 = Python (합성 bag), 실데이터 실시간 확인 남음 |
| 13~14 | — | Genesis 장애 주입 (Go2 → G1/H1), profiling | ⬜ |
| 15~16 | — | 회귀 테스트, 문서, 시연 영상 | ⬜ |
| 17~24 | 선택 | factor graph, 다리 기구학 측정 모델, InEKF 비교 | ⬜ |

## 데이터

원본 데이터는 라이선스상 이 저장소에 포함하지 않는다. 출처·시퀀스·해시는 [`datasets/data_manifest.yaml`](datasets/data_manifest.yaml)에 기록한다.

| 데이터셋 | 용도 |
|---|---|
| KITTI Raw `2011_09_26_drive_0005` | reader, 시간 감사, 기초 검증 |
| UrbanNav-HK-Data20190428 | 1~8주 개발용 (GNSS fix가 bag에 포함, 시간 동기화 없음) |
| UrbanNav-HK-Medium-Urban-1 | 최종 평가용 (IE 후처리 정답 궤적) |
| Genesis (시뮬레이션) | 통제된 장애 주입, 보행 로봇 조건 |

감사 결과: [`docs/audit_report.md`](docs/audit_report.md)

## 저장소 구조

```
src/          ROS2 패키지 (sensor_io, time_sync, preprocessing, eskf, lidar_odometry, fusion, diagnostics)
config/       파라미터, QoS, 노이즈 설정
scripts/      감사·변환·평가 스크립트
datasets/     data_manifest.yaml (원본 데이터 없음)
experiments/  실험 설정과 결과
tests/        pytest, GoogleTest
docs/         계획서, 감사 보고서, 환경 구축 기록
```

## 환경

Ubuntu 22.04 · ROS 2 Humble · C++17 · Python 3.10 · Eigen. 구축 과정은 [`docs/environment.md`](docs/environment.md) 참고.

```bash
# 감사 스크립트 예시
source ~/venvs/loc/bin/activate
python scripts/audit/kitti_ts_audit.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_extract
```

## 참고

KITTI Raw · UrbanNav · FAST-LIO · LIO-SAM · GTSAM · Kalibr · evo · Genesis
