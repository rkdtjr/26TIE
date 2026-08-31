# -*- coding: utf-8 -*-

from builtin_interfaces.msg import Duration as DurationMsg


class TrajectoryRetimer:
    """
    MoveIt이 계산한 trajectory의 전체 실행 시간을 원하는 시간으로 조정.
    """

    @staticmethod
    def _duration_msg_to_sec(duration_msg: DurationMsg) -> float:
        return duration_msg.sec + duration_msg.nanosec * 1e-9

    @staticmethod
    def _sec_to_duration_msg(sec_float: float) -> DurationMsg:
        msg = DurationMsg()

        sec_float = max(0.0, sec_float)

        msg.sec = int(sec_float)
        msg.nanosec = int((sec_float - msg.sec) * 1e9)

        return msg

    @staticmethod
    def retime_to_duration(trajectory, target_duration_sec: float, logger=None) -> bool:
        if target_duration_sec <= 0.0:
            if logger:
                logger.error("target_duration_sec는 0보다 커야 합니다.")
            return False

        joint_traj = trajectory.joint_trajectory
        points = joint_traj.points

        if len(points) == 0:
            if logger:
                logger.error("trajectory point가 없습니다.")
            return False

        if len(points) == 1:
            points[0].time_from_start = TrajectoryRetimer._sec_to_duration_msg(
                target_duration_sec
            )
            return True

        old_final_time = TrajectoryRetimer._duration_msg_to_sec(
            points[-1].time_from_start
        )

        # MoveIt 결과에 time 정보가 거의 없으면 point 개수 기준으로 균등 분배
        if old_final_time <= 0.0:
            if logger:
                logger.warning(
                    "기존 trajectory time이 0입니다. point 개수 기준으로 시간을 재분배합니다."
                )

            n = len(points)

            for i, point in enumerate(points):
                new_t = target_duration_sec * i / (n - 1)
                point.time_from_start = TrajectoryRetimer._sec_to_duration_msg(new_t)

            return True

        scale = target_duration_sec / old_final_time

        for point in points:
            old_t = TrajectoryRetimer._duration_msg_to_sec(point.time_from_start)
            new_t = old_t * scale

            point.time_from_start = TrajectoryRetimer._sec_to_duration_msg(new_t)

            # 시간이 길어지면 속도는 작아져야 한다.
            if len(point.velocities) > 0:
                point.velocities = [v / scale for v in point.velocities]

            # 가속도는 시간 제곱에 반비례한다.
            if len(point.accelerations) > 0:
                point.accelerations = [a / (scale * scale) for a in point.accelerations]

        if logger:
            logger.info(
                f"trajectory duration retimed: "
                f"{old_final_time:.3f}s -> {target_duration_sec:.3f}s"
            )

        return True