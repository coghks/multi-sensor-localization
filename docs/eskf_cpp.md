# C++ ESKF (7~8주차) — `ros2/loc_eskf`

`src/locpy/eskf.py`를 한 줄씩 옮긴 C++17 / Eigen 구현. 코어 라이브러리 `loc_eskf_core`는 ROS 의존이 없다.

| 파일 | 내용 |
|---|---|
| `include/loc_eskf/so3.hpp`, `src/so3.cpp` | skew/vee, Exp/Log(0·π 근처 분기), Jr/Jr⁻¹, 쿼터니언 (x,y,z,w) |
| `include/loc_eskf/eskf.hpp`, `src/eskf.cpp` | 공칭 적분(중점/오일러), F, Q, inject/difference/reset, `Eskf` (predict, Joseph update, GNSS·NHC·ZUPT·ZARU) |
| `test/test_so3.cpp` | Exp/Log 왕복, 쿼터니언=행렬, Jr 정의 확인 |
| `test/test_eskf.cpp` | F·GNSS H·NHC H 수치 미분 비교 (dt 0.005/0.1/1, 두 방식) |
| `test/test_golden.cpp` | Python과 같은 입력 → 같은 상태·P (`test/golden/golden.csv`) |

## 골든 테스트

`scripts/tools/make_golden.py`가 합성 원 궤적(기울어진 초기 자세, bias, 레버암)에서 Python ESKF를 돌리며
입력 이벤트(predict 100 Hz, GNSS 1 Hz, 0~4 s ZUPT+ZARU, 이후 NHC 10 Hz)와 기대 상태 16개 + P 225개를
`repr` 정밀도로 기록한다. C++가 같은 순서로 재생해 비교한다.

- 기준: 상태 오차 ‖x_py ⊖ x_cpp‖ < 1e-8, P 상대 오차 < 1e-8, NIS 상대 1e-6
- 결과(클라우드, g++ 13 -O3): 131회 비교, 최대 ‖dx‖ 5.5e-14, P 상대 7.3e-15 → 반올림 수준에서 같다.
- Python ESKF를 바꾸면 `tests/test_golden_fresh.py`가 실패한다 → `make_golden.py` 다시 돌리고 CSV 커밋.

## 빌드

```bash
# ROS 없이
cmake -S ros2/loc_eskf -B /tmp/build_eskf && cmake --build /tmp/build_eskf -j && /tmp/build_eskf/loc_eskf_test
# colcon (ROS 2 Humble)
cd ~/loc_ws && colcon build --packages-select loc_eskf && colcon test --packages-select loc_eskf \
  && colcon test-result --verbose
```
