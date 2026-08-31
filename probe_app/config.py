# -*- coding: utf-8 -*-

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class ProbeConfig:
    """
    MRE-Skin EXP2 Clean Runner 공통 설정.

    설계 방향:
        - 로봇은 작은 step 이동으로 힘을 맞춘다.
        - 센서는 기존과 동일하게 usb0(loadcell), usb1(12ch Hall)을 계속 읽는다.
        - CSV 저장은 collection_mode에 따라 전체 저장 또는 검증 구간만 저장한다.
    """

    # 반복/대기
    repeat_count: int = 1
    inter_trial_wait: float = 2.0

    # Trial 시작 시 저장된 home pose로 먼저 이동할지 여부
    # True이면 실험자가 현재 로봇 위치를 어디에 두었든,
    # baseline(PRE_WAIT) 전에 config/home_poses의 pose로 복귀한다.
    move_home_at_trial_start: bool = True
    move_home_before_first_trial: bool = True

    # home pose
    use_home_pose_file: bool = True
    home_pose_file: str = "home_pose.json"
    save_home_pose_if_missing: bool = True
    overwrite_home_pose_on_start: bool = False

    # 시리얼 센서
    serial_sensors: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "usb0": {
            "port": "/dev/ttyUSB0",
            "baud": 115200,
            "parse_mode": "loadcell",
            "columns": ["force"],
        },
        "usb1": {
            "port": "/dev/ttyUSB1",
            "baud": 460800,
            "parse_mode": "csv_all",
            "columns": [
                "ch0", "ch1", "ch2", "ch3",
                "ch4", "ch5", "ch6", "ch7",
                "ch8", "ch9", "ch10", "ch11",
            ],
        },
    })

    # MoveIt / UR
    base_frame: str = "base"
    ee_link: str = "tool0"
    move_group: str = "ur_manipulator"

    # Cartesian path
    max_step: float = 0.001
    min_fraction: float = 0.9
    vel_scale: float = 0.1
    acc_scale: float = 0.1

    # TCP tip 기준 회전 관련 기존 호환 설정
    rotate_about_tcp_tip: bool = True
    tcp_offset_x: float = 0.0
    tcp_offset_y: float = 0.0
    tcp_offset_z: float = 0.080

    # 센서/CSV 주기
    csv_log_dt: float = 0.01
    spin_dt: float = 0.002
    print_dt: float = 0.2

    # 로그 폴더
    log_dir: str = "logs"

    # 기존 moveit_robot cancel 함수 호환용
    force_check_dt: float = 0.002
    post_cancel_pause: float = 0.05
    cancel_wait_timeout: float = 0.05

    # 기존 안전 설정 호환용. 실제 safety는 scenario safety를 우선 사용.
    safety_stop_enabled: bool = True
    safety_force_limit: float = 12.0
    safety_trigger_sensor: str = "usb0"
    safety_trigger_index: int = 0
    safety_use_abs_force: bool = True
    default_trigger_sensor: str = "usb0"
    default_trigger_index: int = 0
    use_abs_force: bool = True

    def validate(self):
        if self.repeat_count < 1:
            raise ValueError("repeat_count는 1 이상이어야 합니다.")
        if self.inter_trial_wait < 0:
            raise ValueError("inter_trial_wait는 0 이상이어야 합니다.")
        if self.csv_log_dt <= 0:
            raise ValueError("csv_log_dt는 0보다 커야 합니다.")
        if self.spin_dt <= 0:
            raise ValueError("spin_dt는 0보다 커야 합니다.")
        if self.max_step <= 0:
            raise ValueError("max_step은 0보다 커야 합니다.")
        if not (0.0 < self.min_fraction <= 1.0):
            raise ValueError("min_fraction은 0보다 크고 1.0 이하여야 합니다.")
        if not self.serial_sensors:
            raise ValueError("serial_sensors가 비어 있습니다.")
        for name, cfg in self.serial_sensors.items():
            for key in ["port", "baud", "parse_mode", "columns"]:
                if key not in cfg:
                    raise ValueError(f"serial_sensors[{name}]에 {key}가 없습니다.")
