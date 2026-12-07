# MyCobot320pi — 트레이 인계 (TurtleBot3 Burger ↔ 책상)

myCobot 320 Pi에 2D 카메라(eye-in-hand)를 달고 **카메라 캘리브레이션**과 **핸드아이 캘리브레이션**을 한 뒤,
TurtleBot3 Burger와 책상 사이에서 트레이를 **떨어뜨리지 않고** 주고받는 ROS 2 + MoveIt 2 프로젝트입니다.

## 시연 영상

[![시연 영상](https://img.youtube.com/vi/VbatJwZDxFo/hqdefault.jpg)](https://www.youtube.com/watch?v=VbatJwZDxFo)

▶ https://www.youtube.com/watch?v=VbatJwZDxFo

## 구성

| 패키지 | 역할 |
|---|---|
| `src/mycobot_bridge` | myCobot 320 드라이버 (pymycobot socket / serial / fake). MoveIt 2용 `FollowJointTrajectory`, `GripperCommand` 제공 |
| `src/mycobot_description` | URDF, 핸드아이 결과(`config/hand_eye.yaml`) |
| `src/mycobot_moveit_config` | MoveIt 2 설정, `bringup.launch.py` |
| `src/mycobot_calibration` | 카메라 노드, 내부 파라미터(intrinsics) 자동 캘리브레이션, 핸드아이 캘리브레이션 |
| `src/mycobot_tasks` | 트레이 검출(ArUco), 장면 구성, 트레이 인계 작업 `tray_handle_pick` |
| `calibration/` | ChArUco 보드, 트레이 ArUco 마커 출력물(PDF)과 생성 스크립트 |
| `layouts/` | 책상·버거·선반 배치 파일 |
| `notes/` | 테스트 명령 모음, 실험 기록 |

## 작업 흐름

1. **카메라 캘리브레이션** — 책상 위 ChArUco 보드(`calibration/charuco_board.pdf`) 위로 팔이 카메라를 자동으로 움직이며 촬영해 내부 파라미터를 구합니다.
2. **핸드아이 캘리브레이션** — MoveIt 2로 보드 주변 시점을 생성·이동·촬영해 `link6 → camera` 변환을 구합니다.
3. **트레이 인계** — 트레이 손잡이 양쪽의 ArUco 마커(DICT_4X4_50)로 손잡이 위치를 재고, 손잡이를 위에서 잡아 책상 ↔ TurtleBot3 Burger 사이를 옮깁니다.

## 설치

```bash
pip install pymycobot
mkdir -p ~/final_project_ws && cd ~/final_project_ws
git clone https://github.com/smohworld/MyCobot320pi.git .
rosdep install --from-paths src --ignore-src -y
colcon build && source install/setup.bash
```

## 실행

### 1. 카메라 캘리브레이션 (intrinsics)

```bash
# 시뮬레이션
ros2 launch mycobot_calibration intrinsics_auto.launch.py sim:=true auto_start:=true

# 실물: 먼저 카메라를 보드 위로
ros2 run mycobot_calibration goto_lookdown 0.31 0.0 --go --real
ros2 launch mycobot_calibration intrinsics_auto.launch.py connection:=serial \
    serial_port:=/dev/ttyUSB0 board_xyz:=0.22,0.0,-0.007
ros2 service call /intrinsics_auto/run std_srvs/srv/Trigger
```
결과 `camera.yaml`을 `src/mycobot_calibration/config/camera.yaml`로 복사합니다.

### 2. 핸드아이 캘리브레이션

```bash
# 시뮬레이션
ros2 launch mycobot_calibration handeye.launch.py sim:=true auto_start:=true

# 실물
ros2 launch mycobot_calibration handeye.launch.py connection:=socket ip:=<Pi IP> camera_device:=0
ros2 service call /handeye_calibrator/plan std_srvs/srv/Trigger   # RViz에서 미리보기
ros2 service call /handeye_calibrator/run  std_srvs/srv/Trigger   # 이동 + 촬영 + 계산
```
결과 `hand_eye.yaml`은 `bringup.launch.py calibration_file:=...`로 사용합니다.

### 3. 트레이 인계

```bash
ros2 launch mycobot_calibration handeye.launch.py connection:=socket ip:=<Pi IP> camera_device:=2
ros2 run mycobot_tasks tray_handle_pick                  # 계획만 (dry run)
ros2 run mycobot_tasks tray_handle_pick --go --real      # 실제 로봇 동작
```

자세한 옵션과 테스트 명령은 [`notes/test_commands.md`](notes/test_commands.md)를 참고하세요.
