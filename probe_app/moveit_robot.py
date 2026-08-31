# -*- coding: utf-8 -*-

import math
import time

from typing import Optional, Tuple, List

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration as RclpyDuration

import tf2_ros

from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from builtin_interfaces.msg import Duration as DurationMsg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.action import ExecuteTrajectory
from controller_manager_msgs.srv import SwitchController

from probe_app.config import ProbeConfig
from probe_app.quaternion_utils import QuaternionUtils
from probe_app.trajectory_retimer import TrajectoryRetimer


class MoveItRobot(Node):
    """
    MoveIt과 통신해서 로봇 이동을 수행하는 클래스.

    담당:
        - TF에서 현재 pose 읽기
        - linear waypoint 생성
        - TCP tip 기준 rotation waypoint 생성
        - Cartesian path 계산
        - trajectory 실행 시작
        - 빈 JointTrajectory publish로 빠른 정지 요청
        - MoveIt trajectory cancel 요청
        - /joint_states 기준 실제 정지 시간 측정
    """

    def __init__(self, config: ProbeConfig):
        super().__init__("scenario_based_robot_probe")

        self.config = config

        # ----------------------------------------------------
        # TF listener
        # ----------------------------------------------------
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ----------------------------------------------------
        # MoveIt Cartesian path service
        # ----------------------------------------------------
        self.path_client = self.create_client(
            GetCartesianPath,
            "/compute_cartesian_path"
        )

        # ----------------------------------------------------
        # MoveIt trajectory execution action
        # ----------------------------------------------------
        self.exec_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory"
        )

        # ----------------------------------------------------
        # Controller switch service
        # ----------------------------------------------------
        self.switch_client = self.create_client(
            SwitchController,
            "/controller_manager/switch_controller"
        )

        # ----------------------------------------------------
        # 빠른 정지용 publisher
        #
        # 현재 코드에서는 scaled_joint_trajectory_controller를
        # 활성 controller로 쓰는 구조이므로 이 topic으로 보냄.
        # ----------------------------------------------------
        self.stop_pub = self.create_publisher(
            JointTrajectory,
            "/scaled_joint_trajectory_controller/joint_trajectory",
            10
        )

        # ----------------------------------------------------
        # 실제 로봇 정지 시간 측정용 /joint_states subscriber
        #
        # /joint_states의 velocity 값을 보고
        # max joint velocity가 threshold 이하가 되는 시점을
        # 실제 정지 시점으로 판단함.
        # ----------------------------------------------------
        self.latest_max_joint_velocity = None
        self.latest_joint_state_time = None

        self.joint_state_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self._joint_state_callback,
            10
        )

        self.latest_max_joint_velocity = None
        self.latest_joint_state_time = None

        # 현재 joint 상태 저장용
        self.latest_joint_positions = {}
        self.latest_joint_velocities = {}

        # 현재 실행 중인 trajectory의 joint 이름 순서
        self.active_joint_names = []

        self.get_logger().info("MoveItRobot node started")

    # ========================================================
    # 기본 준비 함수
    # ========================================================

    def spin_for_tf_init(self, seconds: float = 3.0):
        """
        TF buffer가 채워질 시간을 줌.
        """

        self.get_logger().info("TF 초기화 대기 중...")

        start = time.time()

        while time.time() - start < seconds and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

    def switch_controllers(self) -> bool:
        """
        trajectory 실행용 controller 활성화.

        scaled_joint_trajectory_controller를 켜고,
        forward_velocity_controller는 끄는 구조.
        """

        self.get_logger().info("제어기 스위칭 시도 중...")

        if not self.switch_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("/controller_manager/switch_controller 서비스 없음")
            return False

        req = SwitchController.Request()
        req.activate_controllers = ["scaled_joint_trajectory_controller"]
        req.deactivate_controllers = ["forward_velocity_controller"]
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True

        future = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        result = future.result()

        if result is None:
            self.get_logger().error("제어기 스위칭 응답 없음")
            return False

        if result.ok:
            self.get_logger().info("제어기 스위칭 성공")
            return True

        self.get_logger().warning("제어기 스위칭 실패. 이미 설정되어 있을 수 있습니다.")
        return False

    def wait_for_moveit(self) -> bool:
        """
        MoveIt service/action server 준비 확인.
        """

        self.get_logger().info("MoveIt 서비스 대기 중...")

        if not self.path_client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error("/compute_cartesian_path 서비스 없음")
            return False

        if not self.exec_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("/execute_trajectory 액션 서버 없음")
            return False

        self.get_logger().info("MoveIt 통신 준비 완료")
        return True

    # ========================================================
    # joint state callback / 실제 정지 시간 측정
    # ========================================================

    def _joint_state_callback(self, msg):
        """
        /joint_states에서 현재 joint position / velocity를 저장.
        실제 정지 시간 측정과 hold trajectory 생성에 사용.
        """

        names = list(msg.name)
        positions = list(msg.position)
        velocities = list(msg.velocity)

        if len(names) == 0:
            return

        now = time.perf_counter()

        # joint position 저장
        for i, name in enumerate(names):
            if i < len(positions):
                self.latest_joint_positions[name] = positions[i]

            if i < len(velocities):
                self.latest_joint_velocities[name] = velocities[i]

        if len(velocities) > 0:
            self.latest_max_joint_velocity = max(abs(v) for v in velocities)
            self.latest_joint_state_time = now

    def wait_until_actual_stop(
        self,
        trigger_time: float,
        velocity_threshold: float = 0.005,
        hold_time: float = 0.05,
        timeout: float = 2.0
    ) -> bool:
        """
        실제 로봇이 멈춘 시간을 측정.

        정지 판단 기준:
            /joint_states에서 읽은 joint velocity의 최대 절댓값이
            velocity_threshold 이하인 상태가 hold_time 이상 유지되면 정지로 판단.

        Args:
            trigger_time:
                힘 조건이 감지된 기준 시각. time.perf_counter() 값.

            velocity_threshold:
                정지 판단 속도 기준 [rad/s].
                처음에는 0.005 추천.

            hold_time:
                속도 threshold 이하 상태가 유지되어야 하는 시간 [s].

            timeout:
                실제 정지 확인 최대 대기 시간 [s].

        Returns:
            정지 확인 성공 True, timeout False
        """

        start_time = time.perf_counter()
        below_since = None
        last_velocity = None

        while rclpy.ok() and time.perf_counter() - start_time < timeout:
            rclpy.spin_once(self, timeout_sec=0.001)

            current_velocity = self.latest_max_joint_velocity

            if current_velocity is None:
                continue

            last_velocity = current_velocity
            now = time.perf_counter()

            if current_velocity <= velocity_threshold:
                if below_since is None:
                    below_since = now

                if now - below_since >= hold_time:
                    stop_time = now

                    self.get_logger().warning(
                        f"[STOP_TIMING] trigger → actual_robot_stop: "
                        f"{stop_time - trigger_time:.6f} s "
                        f"(max_joint_velocity={current_velocity:.6f} rad/s)"
                    )

                    return True

            else:
                below_since = None

        self.get_logger().warning(
            f"[STOP_TIMING] actual_robot_stop timeout({timeout:.3f}s). "
            f"last_max_joint_velocity={last_velocity}"
        )

        return False

    # ========================================================
    # 현재 pose 읽기
    # ========================================================

    def get_current_pose(self) -> Optional[Pose]:
        """
        base_frame 기준 ee_link의 현재 pose를 읽는다.
        """

        try:
            trans = self.tf_buffer.lookup_transform(
                self.config.base_frame,
                self.config.ee_link,
                rclpy.time.Time(),
                timeout=RclpyDuration(seconds=1.0)
            )

            pose = Pose()
            pose.position.x = trans.transform.translation.x
            pose.position.y = trans.transform.translation.y
            pose.position.z = trans.transform.translation.z
            pose.orientation = trans.transform.rotation

            self.get_logger().info(
                f"Current pose: "
                f"x={pose.position.x:.4f}, "
                f"y={pose.position.y:.4f}, "
                f"z={pose.position.z:.4f}"
            )

            return pose

        except Exception as e:
            self.get_logger().error(f"좌표 읽기 실패: {e}")
            return None

    # ========================================================
    # pose / quaternion 유틸
    # ========================================================

    def _get_pose_quaternion(self, pose: Pose) -> Tuple[float, float, float, float]:
        return (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w
        )

    def _set_pose_quaternion(
        self,
        pose: Pose,
        q: Tuple[float, float, float, float]
    ):
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]


    # ========================================================
    # vector utilities for arc-tangent path
    # ========================================================

    @staticmethod
    def _dot(a, b) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @staticmethod
    def _cross(a, b) -> Tuple[float, float, float]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @staticmethod
    def _norm(v) -> float:
        return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    @staticmethod
    def _normalize(v, fallback=(1.0, 0.0, 0.0)) -> Tuple[float, float, float]:
        n = MoveItRobot._norm(v)
        if n <= 1e-12:
            return fallback
        return (v[0] / n, v[1] / n, v[2] / n)

    @staticmethod
    def _scale(v, k: float) -> Tuple[float, float, float]:
        return (v[0] * k, v[1] * k, v[2] * k)

    @staticmethod
    def _add(a, b) -> Tuple[float, float, float]:
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    @staticmethod
    def _sub(a, b) -> Tuple[float, float, float]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    # ========================================================
    # linear target pose 생성
    # ========================================================

    def create_linear_target_pose(
        self,
        current_pose: Pose,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0
    ) -> Pose:
        """
        현재 pose에서 dx, dy, dz만큼 이동한 target pose 생성.
        자세는 유지한다.
        """

        target_pose = Pose()

        target_pose.position.x = current_pose.position.x + dx
        target_pose.position.y = current_pose.position.y + dy
        target_pose.position.z = current_pose.position.z + dz
        target_pose.orientation = current_pose.orientation

        return target_pose

    # ========================================================
    # TCP tip 기준 회전 pose 생성
    # ========================================================

    def create_rotation_pose_about_tcp_tip(
        self,
        initial_pose: Pose,
        axis_name: str,
        angle_deg: float,
        reference: str
    ) -> Pose:
        """
        TCP tip 기준 회전 pose 생성.

        핵심 수식:
            현재 tip 위치 = 현재 tool0 위치 + R_current * offset
            목표 tool0 위치 = 현재 tip 위치 - R_target * offset

        이렇게 하면 실제 누르는 팁 위치가 유지되도록 tool0 위치가 보정된다.
        """

        target_pose = Pose()

        q_current = self._get_pose_quaternion(initial_pose)

        axis_vec = QuaternionUtils.axis_to_vector(axis_name)
        angle_rad = math.radians(angle_deg)
        q_delta = QuaternionUtils.from_axis_angle(axis_vec, angle_rad)

        if reference.lower() == "tool":
            q_target = QuaternionUtils.multiply(q_current, q_delta)

        elif reference.lower() == "base":
            q_target = QuaternionUtils.multiply(q_delta, q_current)

        else:
            raise ValueError("reference는 tool 또는 base여야 합니다.")

        # 방식 1: tool0 위치 고정, orientation만 회전
        if not self.config.rotate_about_tcp_tip:
            target_pose.position.x = initial_pose.position.x
            target_pose.position.y = initial_pose.position.y
            target_pose.position.z = initial_pose.position.z

        # 방식 2: 실제 TCP tip 위치를 기준점으로 고정
        else:
            offset_tool = (
                self.config.tcp_offset_x,
                self.config.tcp_offset_y,
                self.config.tcp_offset_z
            )

            offset_current_base = QuaternionUtils.rotate_vector(
                q_current,
                offset_tool
            )

            pivot_x = initial_pose.position.x + offset_current_base[0]
            pivot_y = initial_pose.position.y + offset_current_base[1]
            pivot_z = initial_pose.position.z + offset_current_base[2]

            offset_target_base = QuaternionUtils.rotate_vector(
                q_target,
                offset_tool
            )

            target_pose.position.x = pivot_x - offset_target_base[0]
            target_pose.position.y = pivot_y - offset_target_base[1]
            target_pose.position.z = pivot_z - offset_target_base[2]

        self._set_pose_quaternion(target_pose, q_target)
        return target_pose

    def create_rotation_waypoints(
        self,
        initial_pose: Pose,
        axis_name: str,
        total_angle_deg: float,
        reference: str,
        waypoint_count: int
    ) -> List[Pose]:
        """
        회전 경로를 여러 waypoint로 나눠 생성한다.
        TCP tip 기준 회전 궤적을 더 자연스럽게 만들기 위함.
        """

        waypoints = []

        for i in range(1, waypoint_count + 1):
            ratio = i / waypoint_count
            angle = total_angle_deg * ratio

            pose_i = self.create_rotation_pose_about_tcp_tip(
                initial_pose=initial_pose,
                axis_name=axis_name,
                angle_deg=angle,
                reference=reference
            )

            waypoints.append(pose_i)

        return waypoints

    # ========================================================
    # Cartesian path 계산
    # ========================================================

    def compute_cartesian_path(self, waypoints: List[Pose]):
        """
        waypoints를 따라 Cartesian path 계산.
        """

        req = GetCartesianPath.Request()

        req.header.frame_id = self.config.base_frame
        req.group_name = self.config.move_group
        req.link_name = self.config.ee_link
        req.waypoints = waypoints

        req.max_step = self.config.max_step
        req.jump_threshold = 0.0
        req.avoid_collisions = True

        req.max_velocity_scaling_factor = self.config.vel_scale
        req.max_acceleration_scaling_factor = self.config.acc_scale

        future = self.path_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        res = future.result()

        if res is None:
            self.get_logger().error("Cartesian path 응답 없음")
            return None

        self.get_logger().info(f"Cartesian path fraction = {res.fraction:.3f}")

        if res.fraction < self.config.min_fraction:
            self.get_logger().error(
                f"경로 계산 실패: fraction={res.fraction:.3f}, "
                f"required={self.config.min_fraction:.3f}"
            )
            return None

        return res.solution

    # ========================================================
    # trajectory 실행
    # ========================================================

    def start_waypoint_motion(
        self,
        waypoints: List[Pose],
        duration_sec: float,
        motion_name: str
    ):
        """
        waypoint 경로를 계산하고 trajectory 실행 시작.
        trajectory 완료까지 기다리지 않고 goal_handle, result_future를 반환한다.
        """

        if len(waypoints) == 0:
            self.get_logger().error(f"{motion_name}: waypoint가 없습니다.")
            return None, None

        trajectory = self.compute_cartesian_path(waypoints)

        if trajectory is None:
            return None, None

        self.active_joint_names = list(trajectory.joint_trajectory.joint_names)

        ok = TrajectoryRetimer.retime_to_duration(
            trajectory=trajectory,
            target_duration_sec=duration_sec,
            logger=self.get_logger()
        )

        if not ok:
            self.get_logger().error(f"{motion_name}: trajectory 시간 재설정 실패")
            return None, None

        goal_msg = ExecuteTrajectory.Goal()
        goal_msg.trajectory = trajectory

        self.get_logger().info(f"{motion_name}: ExecuteTrajectory goal 전송")

        send_goal_future = self.exec_client.send_goal_async(goal_msg)

        start_time = time.time()
        while rclpy.ok() and not send_goal_future.done():
            rclpy.spin_once(self, timeout_sec=0.01)

            if time.time() - start_time > 5.0:
                self.get_logger().error(
                    f"{motion_name}: ExecuteTrajectory goal response timeout"
                )
                return None, None

        goal_handle = send_goal_future.result()

        if goal_handle is None:
            self.get_logger().error(f"{motion_name}: goal handle 없음")
            return None, None

        if not goal_handle.accepted:
            self.get_logger().error(f"{motion_name}: trajectory goal rejected")
            return None, None

        self.get_logger().info(f"{motion_name}: trajectory 시작")

        result_future = goal_handle.get_result_async()

        return goal_handle, result_future

    def start_linear_motion(
        self,
        dx: float,
        dy: float,
        dz: float,
        duration_sec: float,
        motion_name: str
    ):
        """
        현재 위치에서 dx, dy, dz만큼 이동.
        """

        current_pose = self.get_current_pose()

        if current_pose is None:
            return None, None

        target_pose = self.create_linear_target_pose(
            current_pose=current_pose,
            dx=dx,
            dy=dy,
            dz=dz
        )

        self.get_logger().info(
            f"{motion_name} target pose: "
            f"x={target_pose.position.x:.4f}, "
            f"y={target_pose.position.y:.4f}, "
            f"z={target_pose.position.z:.4f}"
        )

        return self.start_waypoint_motion(
            waypoints=[target_pose],
            duration_sec=duration_sec,
            motion_name=motion_name
        )

    def create_arc_tangent_waypoints(
        self,
        initial_pose: Pose,
        axis_name: str,
        total_angle_deg: float,
        reference: str,
        waypoint_count: int,
        radius_m: float,
        tangent_tool_axis: str = "z",
    ) -> List[Pose]:
        """
        v36: TCP가 반지름 r인 원호를 따라 움직이고, tool의 지정 축이
        원호 접선과 평행하도록 orientation도 함께 바뀌는 waypoint 생성.

        정의:
            - 현재 TCP tip 위치를 원호 시작점 p0로 둔다.
            - 원호 평면의 법선은 axis_name/reference로 정한다.
            - tangent_tool_axis로 지정한 tool 축이 현재 원호 접선이 되도록
              그 축을 원호 평면에 투영해서 시작 접선 t0를 만든다.
            - 중심 C = p0 - r * radial0, radial0 = t0 x normal.
            - 각 waypoint에서 TCP 위치는 C + Rot(normal, theta) * (p0-C).
            - orientation도 Rot(normal, theta) * q_current로 같이 회전한다.
            - MoveIt에는 tool0 pose를 보내야 하므로,
              p_tool0 = p_tcp - R_target * tcp_offset을 사용한다.
        """
        if waypoint_count < 1:
            waypoint_count = 1
        radius_m = abs(float(radius_m))
        if radius_m <= 1e-9:
            raise ValueError("arc_tangent radius_m은 0보다 커야 합니다.")

        q_current = self._get_pose_quaternion(initial_pose)

        axis_vec = QuaternionUtils.axis_to_vector(axis_name)
        if reference.lower() == "tool":
            normal = QuaternionUtils.rotate_vector(q_current, axis_vec)
        elif reference.lower() == "base":
            normal = axis_vec
        else:
            raise ValueError("reference는 tool 또는 base여야 합니다.")
        normal = self._normalize(normal, fallback=(0.0, 0.0, 1.0))

        tool_axis_vec = QuaternionUtils.axis_to_vector(tangent_tool_axis)
        tangent0 = QuaternionUtils.rotate_vector(q_current, tool_axis_vec)
        dot_nt = self._dot(tangent0, normal)
        tangent0 = self._sub(tangent0, self._scale(normal, dot_nt))

        if self._norm(tangent0) <= 1e-9:
            for candidate in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
                cand = self._sub(candidate, self._scale(normal, self._dot(candidate, normal)))
                if self._norm(cand) > 1e-9:
                    tangent0 = cand
                    break

        tangent0 = self._normalize(tangent0, fallback=(1.0, 0.0, 0.0))
        radial0 = self._cross(tangent0, normal)
        radial0 = self._normalize(radial0, fallback=(0.0, 1.0, 0.0))

        p_tool0_0 = (
            initial_pose.position.x,
            initial_pose.position.y,
            initial_pose.position.z,
        )
        offset_tool = (
            self.config.tcp_offset_x,
            self.config.tcp_offset_y,
            self.config.tcp_offset_z,
        )
        offset0_base = QuaternionUtils.rotate_vector(q_current, offset_tool)
        p_tcp0 = self._add(p_tool0_0, offset0_base)

        radius_vec0 = self._scale(radial0, radius_m)
        center = self._sub(p_tcp0, radius_vec0)

        waypoints = []
        total_angle_rad = math.radians(total_angle_deg)
        for i in range(1, waypoint_count + 1):
            ratio = i / waypoint_count
            theta = total_angle_rad * ratio
            q_delta = QuaternionUtils.from_axis_angle(normal, theta)
            q_target = QuaternionUtils.multiply(q_delta, q_current)

            radius_vec_i = QuaternionUtils.rotate_vector(q_delta, radius_vec0)
            p_tcp_i = self._add(center, radius_vec_i)
            offset_i_base = QuaternionUtils.rotate_vector(q_target, offset_tool)
            p_tool0_i = self._sub(p_tcp_i, offset_i_base)

            pose_i = Pose()
            pose_i.position.x = p_tool0_i[0]
            pose_i.position.y = p_tool0_i[1]
            pose_i.position.z = p_tool0_i[2]
            self._set_pose_quaternion(pose_i, q_target)
            waypoints.append(pose_i)

        return waypoints


    def create_edge_hinge_waypoints(
        self,
        initial_pose: Pose,
        axis_name: str,
        total_angle_deg: float,
        reference: str,
        waypoint_count: int,
        hinge_distance_m: float,
        surface_normal_axis: str = "z",
        edge_sign: float = 1.0,
    ) -> List[Pose]:
        """
        Gen2 v0.3: opposite-edge hinge arc for Mx/My.

        Definition:
            - The current TCP tip is the moving contact edge.
            - The rotation axis is the opposite edge on the same cell top plane.
            - axis_name defines the hinge axis direction.
            - surface_normal_axis defines the cell top normal, usually base +Z.
            - hinge_distance_m is the distance from opposite edge axis to current contact edge.

        Geometry:
            p_tip0 = p_tool0 + R_tool0 * tcp_offset
            hinge_axis = axis_name in base/tool reference
            surface_normal = surface_normal_axis in base/tool reference
            radial0 = edge_sign * normalize(cross(surface_normal, hinge_axis))
            p_hinge = p_tip0 - radial0 * hinge_distance_m
            p_tip(theta) = p_hinge + Rot(hinge_axis, theta) * (radial0 * hinge_distance_m)
            q_tool(theta) = Rot(hinge_axis, theta) * q_tool0
            p_tool0(theta) = p_tip(theta) - R_tool(theta) * tcp_offset
        """
        if waypoint_count < 1:
            waypoint_count = 1

        hinge_distance_m = abs(float(hinge_distance_m))
        if hinge_distance_m <= 1e-9:
            raise ValueError("edge_hinge hinge_distance_m은 0보다 커야 합니다.")

        q_current = self._get_pose_quaternion(initial_pose)

        axis_vec = QuaternionUtils.axis_to_vector(axis_name)
        normal_axis_vec = QuaternionUtils.axis_to_vector(surface_normal_axis)

        if reference.lower() == "tool":
            hinge_axis = QuaternionUtils.rotate_vector(q_current, axis_vec)
            surface_normal = QuaternionUtils.rotate_vector(q_current, normal_axis_vec)
        elif reference.lower() == "base":
            hinge_axis = axis_vec
            surface_normal = normal_axis_vec
        else:
            raise ValueError("reference는 tool 또는 base여야 합니다.")

        hinge_axis = self._normalize(hinge_axis, fallback=(0.0, 1.0, 0.0))
        surface_normal = self._normalize(surface_normal, fallback=(0.0, 0.0, 1.0))

        # In-plane vector from opposite hinge edge toward the current contact edge.
        radial0 = self._cross(surface_normal, hinge_axis)
        if self._norm(radial0) <= 1e-9:
            # Fallback if surface normal and hinge axis are accidentally parallel.
            radial0 = self._cross(hinge_axis, (0.0, 0.0, 1.0))
        radial0 = self._normalize(radial0, fallback=(1.0, 0.0, 0.0))
        radial0 = self._scale(radial0, float(edge_sign))

        p_tool0_0 = (
            initial_pose.position.x,
            initial_pose.position.y,
            initial_pose.position.z,
        )
        offset_tool = (
            self.config.tcp_offset_x,
            self.config.tcp_offset_y,
            self.config.tcp_offset_z,
        )
        offset0_base = QuaternionUtils.rotate_vector(q_current, offset_tool)
        p_tip0 = self._add(p_tool0_0, offset0_base)

        radius_vec0 = self._scale(radial0, hinge_distance_m)
        hinge_point = self._sub(p_tip0, radius_vec0)

        waypoints = []
        total_angle_rad = math.radians(total_angle_deg)
        for i in range(1, waypoint_count + 1):
            ratio = i / waypoint_count
            theta = total_angle_rad * ratio
            q_delta = QuaternionUtils.from_axis_angle(hinge_axis, theta)
            q_target = QuaternionUtils.multiply(q_delta, q_current)

            radius_vec_i = QuaternionUtils.rotate_vector(q_delta, radius_vec0)
            p_tip_i = self._add(hinge_point, radius_vec_i)
            offset_i_base = QuaternionUtils.rotate_vector(q_target, offset_tool)
            p_tool0_i = self._sub(p_tip_i, offset_i_base)

            pose_i = Pose()
            pose_i.position.x = p_tool0_i[0]
            pose_i.position.y = p_tool0_i[1]
            pose_i.position.z = p_tool0_i[2]
            self._set_pose_quaternion(pose_i, q_target)
            waypoints.append(pose_i)

        return waypoints

    def start_edge_hinge_motion(
        self,
        axis_name: str,
        angle_deg: float,
        hinge_distance_m: float,
        duration_sec: float,
        reference: str,
        waypoint_count: int,
        surface_normal_axis: str = "z",
        edge_sign: float = 1.0,
    ):
        """
        Gen2 v0.3: move current contact edge around the opposite edge hinge axis.
        """
        current_pose = self.get_current_pose()
        if current_pose is None:
            return None, None

        waypoints = self.create_edge_hinge_waypoints(
            initial_pose=current_pose,
            axis_name=axis_name,
            total_angle_deg=angle_deg,
            reference=reference,
            waypoint_count=waypoint_count,
            hinge_distance_m=hinge_distance_m,
            surface_normal_axis=surface_normal_axis,
            edge_sign=edge_sign,
        )

        self.get_logger().info(
            f"EDGE_HINGE target: axis={axis_name}, angle={angle_deg:.3f} deg, "
            f"hinge_distance={hinge_distance_m*1000:.3f} mm, reference={reference}, "
            f"surface_normal={surface_normal_axis}, edge_sign={edge_sign}, "
            f"waypoints={len(waypoints)}"
        )
        self.get_logger().info(
            f"TCP offset from tool0: "
            f"x={self.config.tcp_offset_x:.4f}, "
            f"y={self.config.tcp_offset_y:.4f}, "
            f"z={self.config.tcp_offset_z:.4f} [m]"
        )

        return self.start_waypoint_motion(
            waypoints=waypoints,
            duration_sec=duration_sec,
            motion_name="EDGE_HINGE"
        )

    def start_arc_tangent_motion(
        self,
        axis_name: str,
        angle_deg: float,
        radius_m: float,
        duration_sec: float,
        reference: str,
        waypoint_count: int,
        tangent_tool_axis: str = "z",
    ):
        """
        v36: TCP가 반지름 r 원호를 따라가고, tool 축이 접선과 평행하도록 움직인다.
        """
        current_pose = self.get_current_pose()
        if current_pose is None:
            return None, None

        waypoints = self.create_arc_tangent_waypoints(
            initial_pose=current_pose,
            axis_name=axis_name,
            total_angle_deg=angle_deg,
            reference=reference,
            waypoint_count=waypoint_count,
            radius_m=radius_m,
            tangent_tool_axis=tangent_tool_axis,
        )

        self.get_logger().info(
            f"ARC_TANGENT target: axis={axis_name}, angle={angle_deg:.3f} deg, "
            f"radius={radius_m*1000:.3f} mm, reference={reference}, "
            f"tangent_tool_axis={tangent_tool_axis}, waypoints={len(waypoints)}"
        )
        self.get_logger().info(
            f"TCP offset from tool0: "
            f"x={self.config.tcp_offset_x:.4f}, "
            f"y={self.config.tcp_offset_y:.4f}, "
            f"z={self.config.tcp_offset_z:.4f} [m]"
        )

        return self.start_waypoint_motion(
            waypoints=waypoints,
            duration_sec=duration_sec,
            motion_name="ARC_TANGENT"
        )

    def start_rotation_motion(
        self,
        axis_name: str,
        angle_deg: float,
        duration_sec: float,
        reference: str,
        waypoint_count: int
    ):
        """
        현재 위치에서 회전 trajectory 시작.
        rotate_about_tcp_tip=True이면 실제 접촉 팁 기준 회전.
        """

        current_pose = self.get_current_pose()

        if current_pose is None:
            return None, None

        waypoints = self.create_rotation_waypoints(
            initial_pose=current_pose,
            axis_name=axis_name,
            total_angle_deg=angle_deg,
            reference=reference,
            waypoint_count=waypoint_count
        )

        self.get_logger().info(
            f"ROTATION target: axis={axis_name}, "
            f"angle={angle_deg:.3f} deg, "
            f"reference={reference}, "
            f"tcp_tip_mode={self.config.rotate_about_tcp_tip}, "
            f"waypoints={len(waypoints)}"
        )

        if self.config.rotate_about_tcp_tip:
            self.get_logger().info(
                f"TCP offset from tool0: "
                f"x={self.config.tcp_offset_x:.4f}, "
                f"y={self.config.tcp_offset_y:.4f}, "
                f"z={self.config.tcp_offset_z:.4f} [m]"
            )

        return self.start_waypoint_motion(
            waypoints=waypoints,
            duration_sec=duration_sec,
            motion_name="ROTATION"
        )

    # ========================================================
    # 빠른 정지 / cancel
    # ========================================================

    def publish_stop_trajectory(self):
        """
        현재 joint 위치를 목표로 하는 hold trajectory를 publish.

        빈 JointTrajectory보다 더 명확하게
        '현재 위치에서 멈춰라'라는 목표를 controller에 전달한다.
        """

        # active joint 이름이 없으면 기존처럼 빈 trajectory라도 publish
        if not self.active_joint_names:
            msg = JointTrajectory()
            self.stop_pub.publish(msg)

            self.get_logger().warning(
                "active_joint_names 없음 → 빈 JointTrajectory publish"
            )
            return

        positions = []

        for joint_name in self.active_joint_names:
            if joint_name not in self.latest_joint_positions:
                self.get_logger().warning(
                    f"joint position 없음: {joint_name} → 빈 JointTrajectory publish"
                )

                msg = JointTrajectory()
                self.stop_pub.publish(msg)
                return

            positions.append(self.latest_joint_positions[joint_name])

        msg = JointTrajectory()
        msg.joint_names = list(self.active_joint_names)

        point = JointTrajectoryPoint()
        point.positions = positions
        point.velocities = [0.0 for _ in positions]
        point.accelerations = [0.0 for _ in positions]

        # v19: 빠른 정지용 hold trajectory.
        # 기존 50ms보다 짧게 보내고, controller가 놓치지 않도록 몇 번 publish한다.
        # 이 경로가 MoveIt ExecuteTrajectory cancel보다 먼저 실행된다.
        point.time_from_start = DurationMsg(sec=0, nanosec=20_000_000)

        msg.points.append(point)

        for _ in range(3):
            self.stop_pub.publish(msg)
            time.sleep(0.002)

        self.get_logger().warning(
            "현재 joint 위치 hold trajectory publish 완료(v19 fast stop): "
            "/scaled_joint_trajectory_controller/joint_trajectory, time_from_start=0.020s"
        )

    def cancel_motion(
        self,
        goal_handle,
        result_future=None,
        wait_timeout: float = 0.05,
        trigger_time: float = None
    ) -> bool:
        """
        실행 중인 trajectory cancel.

        순서:
            1. 빈 JointTrajectory publish
            2. MoveIt action cancel 요청
            3. /joint_states 기준 실제 정지 시간 측정

        측정 로그:
            trigger → stop_publish
            trigger → cancel_request
            trigger → actual_robot_stop
            trigger → cancel_motion_return
        """

        if goal_handle is None:
            return False

        if trigger_time is None:
            trigger_time = time.perf_counter()

        # ----------------------------------------------------
        # 1. controller에 직접 빈 trajectory publish
        # ----------------------------------------------------
        self.publish_stop_trajectory()

        t_stop_pub = time.perf_counter()
        self.get_logger().warning(
            f"[STOP_TIMING] trigger → stop_publish: "
            f"{t_stop_pub - trigger_time:.6f} s"
        )

        # ----------------------------------------------------
        # 2. MoveIt action goal cancel 요청
        # ----------------------------------------------------
        self.get_logger().warning("trajectory cancel 요청")

        cancel_future = goal_handle.cancel_goal_async()

        t_cancel_request = time.perf_counter()
        self.get_logger().warning(
            f"[STOP_TIMING] trigger → cancel_request: "
            f"{t_cancel_request - trigger_time:.6f} s"
        )

        # cancel 응답을 오래 기다리지 않음
        start_time = time.perf_counter()

        while rclpy.ok() and not cancel_future.done():
            rclpy.spin_once(self, timeout_sec=0.001)

            if time.perf_counter() - start_time > wait_timeout:
                self.get_logger().warning(
                    f"cancel 응답 대기 timeout({wait_timeout:.3f}s). "
                    "cancel 요청은 보낸 상태로 간주합니다."
                )
                break

        if cancel_future.done():
            cancel_result = cancel_future.result()

            if cancel_result is None:
                self.get_logger().warning("cancel 응답 없음. 요청은 보낸 상태로 간주합니다.")
            else:
                self.get_logger().warning("trajectory cancel 요청 완료")

        # ----------------------------------------------------
        # 3. 실제 joint velocity가 거의 0이 되는 시점 측정
        # ----------------------------------------------------
        self.wait_until_actual_stop(
            trigger_time=trigger_time,
            velocity_threshold=0.03,
            hold_time=0.10,
            timeout=0.5
        )

        # result_future.done()까지는 아주 짧게만 확인
        if result_future is not None:
            start_time = time.perf_counter()

            while (
                not result_future.done()
                and rclpy.ok()
                and time.perf_counter() - start_time < wait_timeout
            ):
                rclpy.spin_once(self, timeout_sec=0.001)

        t_return = time.perf_counter()
        self.get_logger().warning(
            f"[STOP_TIMING] trigger → cancel_motion_return: "
            f"{t_return - trigger_time:.6f} s"
        )

        return True