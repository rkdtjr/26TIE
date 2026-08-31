#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRE-Skin Demo GUI v0.2
---------------------
기능:
1) 기존 MultiSensorReader로 로드셀 1채널 + Hall 12채널 실시간 표시
2) GUI에서 목표 힘/토크 값 입력
3) Fx/Fy/Fz/Mx/My/Mz 버튼 클릭 시 범위 검사
4) 기존 MoveItRobot + StepForceExperiment 구조를 재사용하여 해당 축/방향으로 로봇 동작

중요:
- 이 파일은 MRE-Skin_Demo 프로젝트 루트에서 실행하세요.
- 로봇/ROS2/MoveIt 환경이 준비되어 있어야 로봇 동작이 됩니다.
- 센서 Connect 후 축 버튼을 누르는 것을 권장합니다.

실행:
    cd ~/Desktop/MRE-Skin_Demo
    source .venv/bin/activate
    python3 run_demo_gui.py
"""

import sys
import time
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox
from typing import Dict, Any, List, Optional, Tuple

try:
    import rclpy
except ImportError:
    rclpy = None

try:
    from probe_app.loadcell_reader import MultiSensorReader
except ImportError as e:
    print("[ERROR] probe_app.loadcell_reader import 실패")
    print("이 파일을 MRE-Skin_Demo 프로젝트 루트에서 실행하세요.")
    print("예: cd ~/Desktop/MRE-Skin_Demo && python3 run_demo_gui.py")
    print(f"원인: {e}")
    sys.exit(1)

# 로봇 제어에 필요한 기존 프로젝트 모듈
try:
    from probe_app.moveit_robot import MoveItRobot
    from probe_app.step_experiment import StepForceExperiment
    from probe_app.verified_csv_logger import VerifiedCsvLogger
    from run_probe_exp2_csv import (
        read_and_validate_csv,
        build_scenario_from_csv,
        build_config_from_scenario,
        safe_filename,
    )
except ImportError as e:
    MoveItRobot = None
    StepForceExperiment = None
    VerifiedCsvLogger = None
    read_and_validate_csv = None
    build_scenario_from_csv = None
    build_config_from_scenario = None
    safe_filename = None
    ROBOT_IMPORT_ERROR = e
else:
    ROBOT_IMPORT_ERROR = None


HALL_CHANNEL_NAMES = [
    "LH_x", "LH_y", "LH_z",
    "DH_x", "DH_y", "DH_z",
    "RH_x", "RH_y", "RH_z",
    "UH_x", "UH_y", "UH_z",
]


# ----------------------------------------------------------------------
# 축별 입력 범위와 로드셀 목표값 변환 규칙
# ----------------------------------------------------------------------
AXIS_LIMITS = {
    "Fx": {"min": -3.0, "max": 3.0, "unit": "N", "r_mm": None},
    "Fy": {"min": -3.0, "max": 3.0, "unit": "N", "r_mm": None},
    "Fz": {"min": 0.0, "max": 30.0, "unit": "N", "r_mm": None},
    "Mx": {"min": -17.0, "max": 17.0, "unit": "Nmm", "r_mm": 5.0},
    "My": {"min": -17.0, "max": 17.0, "unit": "Nmm", "r_mm": 5.0},
    "Mz": {"min": -6.4, "max": 6.4, "unit": "Nmm", "r_mm": 16.0},
}


class DemoGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MRE-Skin Demo GUI v0.2 - Sensor + Robot Control")
        self.root.geometry("1120x720")
        self.root.minsize(1020, 650)

        self.sensors: Optional[MultiSensorReader] = None
        self.robot = None
        self.is_connected = False
        self.robot_busy = False
        self.robot_initialized = False
        self.update_interval_ms = 100  # 10 Hz GUI update

        self.project_root = Path(__file__).resolve().parent

        self.loadcell_port_var = tk.StringVar(value="/dev/ttyUSB0")
        self.hall_port_var = tk.StringVar(value="/dev/ttyUSB2")
        self.loadcell_baud_var = tk.StringVar(value="115200")
        self.hall_baud_var = tk.StringVar(value="460800")

        self.target_value_var = tk.StringVar(value="1.0")
        self.selected_cmd_var = tk.StringVar(value="No command")
        self.robot_status_var = tk.StringVar(value="Robot: idle")

        self.status_var = tk.StringVar(value="Disconnected")
        self.loadcell_value_var = tk.StringVar(value="--")
        self.loadcell_count_var = tk.StringVar(value="0")
        self.hall_count_var = tk.StringVar(value="0")
        self.hall_received_var = tk.StringVar(value="0 / 12")
        self.hall_rejected_var = tk.StringVar(value="0")
        self.last_update_var = tk.StringVar(value="--")
        self.loadcell_raw_var = tk.StringVar(value="")
        self.hall_raw_var = tk.StringVar(value="")
        self.reject_reason_var = tk.StringVar(value="")

        self.hall_value_vars: List[tk.StringVar] = [tk.StringVar(value="--") for _ in range(12)]

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._schedule_update()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        title = ttk.Label(
            outer,
            text="MRE-Skin Real-Time Demo GUI",
            font=("Arial", 18, "bold"),
        )
        title.pack(anchor="w", pady=(0, 10))

        # ------------------------------------------------------------
        # Connection settings
        # ------------------------------------------------------------
        conn = ttk.LabelFrame(outer, text="Serial Connection", padding=10)
        conn.pack(fill="x", pady=(0, 10))

        ttk.Label(conn, text="Loadcell Port").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.loadcell_port_var, width=16).grid(row=0, column=1, sticky="w", padx=(0, 14), pady=4)

        ttk.Label(conn, text="Loadcell Baud").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.loadcell_baud_var, width=10).grid(row=0, column=3, sticky="w", padx=(0, 14), pady=4)

        ttk.Label(conn, text="Hall Port").grid(row=0, column=4, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.hall_port_var, width=16).grid(row=0, column=5, sticky="w", padx=(0, 14), pady=4)

        ttk.Label(conn, text="Hall Baud").grid(row=0, column=6, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.hall_baud_var, width=10).grid(row=0, column=7, sticky="w", padx=(0, 14), pady=4)

        self.connect_btn = ttk.Button(conn, text="Connect Sensors", command=self.connect_sensors)
        self.connect_btn.grid(row=0, column=8, padx=(0, 6), pady=4)

        self.disconnect_btn = ttk.Button(conn, text="Disconnect", command=self.disconnect_sensors, state="disabled")
        self.disconnect_btn.grid(row=0, column=9, padx=(0, 0), pady=4)

        ttk.Label(conn, text="Status:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=(8, 0))
        ttk.Label(conn, textvariable=self.status_var, foreground="blue").grid(row=1, column=1, columnspan=9, sticky="w", pady=(8, 0))

        # ------------------------------------------------------------
        # Main panels
        # ------------------------------------------------------------
        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        # Loadcell panel
        load_frame = ttk.LabelFrame(left, text="Loadcell / usb0", padding=12)
        load_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(load_frame, text="Current Value", font=("Arial", 11)).grid(row=0, column=0, sticky="w")
        ttk.Label(load_frame, textvariable=self.loadcell_value_var, font=("Arial", 26, "bold")).grid(row=1, column=0, sticky="w", pady=(4, 8))
        ttk.Label(load_frame, text="Count").grid(row=2, column=0, sticky="w")
        ttk.Label(load_frame, textvariable=self.loadcell_count_var).grid(row=2, column=1, sticky="w")
        ttk.Label(load_frame, text="Raw").grid(row=3, column=0, sticky="nw", pady=(8, 0))
        ttk.Label(load_frame, textvariable=self.loadcell_raw_var, wraplength=330).grid(row=3, column=1, sticky="w", pady=(8, 0))

        # Hall status panel
        hall_status = ttk.LabelFrame(left, text="Hall Status / usb1", padding=12)
        hall_status.pack(fill="x", pady=(0, 10))

        ttk.Label(hall_status, text="Count").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_count_var).grid(row=0, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Received Ch").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_received_var).grid(row=1, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Rejected").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_rejected_var).grid(row=2, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Reason").grid(row=3, column=0, sticky="nw", pady=3)
        ttk.Label(hall_status, textvariable=self.reject_reason_var, wraplength=330).grid(row=3, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Updated").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.last_update_var).grid(row=4, column=1, sticky="w", pady=3)

        # Robot command panel
        cmd_frame = ttk.LabelFrame(left, text="Robot Force/Torque Command", padding=12)
        cmd_frame.pack(fill="both", expand=True)

        ttk.Label(cmd_frame, text="Target value").grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Entry(cmd_frame, textvariable=self.target_value_var, width=12, font=("Arial", 13)).grid(row=0, column=1, sticky="w", pady=(0, 6))
        ttk.Label(cmd_frame, text="Fx/Fy/Fz: N,  Mx/My/Mz: Nmm").grid(row=0, column=2, sticky="w", padx=(8, 0), pady=(0, 6))

        btn_frame = ttk.Frame(cmd_frame)
        btn_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 8))

        axes = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
        for i, axis in enumerate(axes):
            btn = ttk.Button(btn_frame, text=axis, width=8, command=lambda a=axis: self.on_axis_button(a))
            btn.grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky="ew")

        ttk.Separator(cmd_frame).grid(row=2, column=0, columnspan=3, sticky="ew", pady=8)

        ttk.Label(cmd_frame, text="Selected").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Label(cmd_frame, textvariable=self.selected_cmd_var, foreground="purple", wraplength=350).grid(row=3, column=1, columnspan=2, sticky="w", pady=3)

        ttk.Label(cmd_frame, text="Robot Status").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Label(cmd_frame, textvariable=self.robot_status_var, foreground="blue", wraplength=350).grid(row=4, column=1, columnspan=2, sticky="w", pady=3)

        info_text = (
            "Range:\n"
            "Fx, Fy: -3~3 N\n"
            "Fz: 0~30 N\n"
            "Mx, My: -17~17 Nmm → loadcell -3.4~3.4 N (r=5mm)\n"
            "Mz: -6.4~6.4 Nmm → loadcell -0.4~0.4 N (r=16mm)\n\n"
            "예: -2 입력 후 Fx 클릭 → -Fx 방향 외력 인가"
        )
        ttk.Label(cmd_frame, text=info_text, justify="left").grid(row=5, column=0, columnspan=3, sticky="w", pady=(10, 0))

        # Hall 12ch panel
        hall_frame = ttk.LabelFrame(right, text="Hall Sensor 12 Channels", padding=12)
        hall_frame.pack(fill="both", expand=True)

        for col in range(3):
            hall_frame.columnconfigure(col * 2 + 1, weight=1)

        for i, name in enumerate(HALL_CHANNEL_NAMES):
            row = i // 3
            col_group = i % 3
            c0 = col_group * 2
            c1 = c0 + 1
            ttk.Label(hall_frame, text=name, font=("Arial", 11, "bold")).grid(row=row, column=c0, sticky="e", padx=(6, 4), pady=10)
            ttk.Label(
                hall_frame,
                textvariable=self.hall_value_vars[i],
                font=("Arial", 13),
                width=12,
                anchor="e",
                relief="sunken",
                padding=4,
            ).grid(row=row, column=c1, sticky="ew", padx=(0, 12), pady=10)

        raw_frame = ttk.LabelFrame(right, text="Raw Hall Line", padding=10)
        raw_frame.pack(fill="x", pady=(10, 0))
        ttk.Label(raw_frame, textvariable=self.hall_raw_var, wraplength=650).pack(anchor="w")

    # ------------------------------------------------------------------
    # Sensor
    # ------------------------------------------------------------------
    def _build_sensor_configs(self) -> Dict[str, Dict[str, Any]]:
        return {
            "usb0": {
                "port": self.loadcell_port_var.get().strip(),
                "baud": int(self.loadcell_baud_var.get().strip()),
                "parse_mode": "loadcell",
                "buffer_size": 5000,
                "max_abs_value": 100.0,
                "max_jump": 50.0,
            },
            "usb1": {
                "port": self.hall_port_var.get().strip(),
                "baud": int(self.hall_baud_var.get().strip()),
                "parse_mode": "csv_all",
                "buffer_size": 5000,
            },
        }

    def connect_sensors(self):
        if self.is_connected:
            return

        try:
            sensor_configs = self._build_sensor_configs()
        except ValueError:
            messagebox.showerror("Baudrate Error", "baudrate는 숫자로 입력해야 합니다.")
            return

        try:
            self.status_var.set("Connecting...")
            self.root.update_idletasks()
            self.sensors = MultiSensorReader(sensor_configs=sensor_configs)
            self.is_connected = True
            self.status_var.set("Connected")
            self.connect_btn.configure(state="disabled")
            self.disconnect_btn.configure(state="normal")
        except SystemExit:
            self.sensors = None
            self.is_connected = False
            self.status_var.set("Connection failed")
            messagebox.showerror(
                "Connection failed",
                "센서 연결에 실패했습니다. 포트 번호와 권한을 확인하세요.\n\n"
                "예: ls /dev/ttyUSB*\n"
                "권한 문제: sudo chmod 666 /dev/ttyUSB0 /dev/ttyUSB2",
            )
        except Exception as e:
            self.sensors = None
            self.is_connected = False
            self.status_var.set("Connection failed")
            messagebox.showerror("Connection failed", str(e))

    def disconnect_sensors(self):
        if self.robot_busy:
            messagebox.showwarning("Robot Running", "로봇 동작 중에는 센서 연결을 해제하지 마세요.")
            return

        if self.sensors is not None:
            try:
                self.sensors.stop()
            except Exception:
                pass
        self.sensors = None
        self.is_connected = False
        self.status_var.set("Disconnected")
        self.connect_btn.configure(state="normal")
        self.disconnect_btn.configure(state="disabled")

    def _schedule_update(self):
        self.update_values()
        self.root.after(self.update_interval_ms, self._schedule_update)

    def update_values(self):
        if not self.is_connected or self.sensors is None:
            return

        try:
            snapshot = self.sensors.get_snapshot()
            load_sample = snapshot.get("usb0")
            hall_sample = snapshot.get("usb1")

            if load_sample is not None:
                self.loadcell_value_var.set(f"{load_sample.value:.2f} N")
                self.loadcell_count_var.set(str(load_sample.count))
                self.loadcell_raw_var.set(load_sample.raw)

            hall_values: List[float] = []
            if hall_sample is not None:
                hall_values = list(hall_sample.values)
                self.hall_count_var.set(str(hall_sample.count))
                self.hall_received_var.set(f"{len(hall_values)} / 12")
                self.hall_raw_var.set(hall_sample.raw)

            for i in range(12):
                if i < len(hall_values):
                    self.hall_value_vars[i].set(f"{hall_values[i]:.4f}")
                else:
                    self.hall_value_vars[i].set("--")

            if self.sensors is not None and "usb1" in self.sensors.readers:
                reader = self.sensors.readers["usb1"]
                self.hall_rejected_var.set(str(reader.rejected_count))
                self.reject_reason_var.set(reader.last_rejected_reason)

            self.last_update_var.set(time.strftime("%H:%M:%S"))

        except Exception as e:
            self.status_var.set(f"Update error: {e}")

    # ------------------------------------------------------------------
    # Axis command validation/conversion
    # ------------------------------------------------------------------
    def parse_target_value(self) -> float:
        text = self.target_value_var.get().strip()
        if not text:
            raise ValueError("목표값을 입력하세요.")
        return float(text)

    def validate_and_convert_command(self, axis: str, value: float) -> Dict[str, Any]:
        if axis not in AXIS_LIMITS:
            raise ValueError(f"알 수 없는 축: {axis}")

        limit = AXIS_LIMITS[axis]
        min_v = float(limit["min"])
        max_v = float(limit["max"])

        if value < min_v or value > max_v:
            raise ValueError(
                f"{axis} 입력 범위를 벗어났습니다.\n\n"
                f"입력값: {value:g} {limit['unit']}\n"
                f"허용범위: {min_v:g} ~ {max_v:g} {limit['unit']}"
            )

        if abs(value) < 1e-9:
            raise ValueError("0은 로봇으로 인가할 외력이 없습니다. 0이 아닌 값을 입력하세요.")

        if axis == "Fz" and value < 0:
            raise ValueError("Fz는 0~30 N 범위만 허용합니다. 음수 입력은 사용할 수 없습니다.")

        direction = "+" if value > 0 else "-"
        signed_axis_label = axis if axis == "Fz" else f"{direction}{axis}"

        if axis in ["Fx", "Fy", "Fz"]:
            loadcell_target_n = abs(value)
            display_unit = "N"
        else:
            r_mm = float(limit["r_mm"])
            loadcell_target_n = abs(value) / r_mm
            display_unit = "Nmm"

        # 기존 CSV는 대부분 0.1/0.2 단위지만, build_scenario_from_csv의 기본 검증은
        # 0.01 N 단위까지 허용하므로 데모 입력도 0.01 N 단위로 반올림한다.
        loadcell_target_n = round(float(loadcell_target_n), 2)

        if loadcell_target_n <= 0:
            raise ValueError("변환된 로드셀 목표값이 0 N입니다.")

        return {
            "axis": axis,
            "input_value": value,
            "input_unit": display_unit,
            "direction": direction,
            "signed_axis_label": signed_axis_label,
            "loadcell_target_n": loadcell_target_n,
        }

    def scenario_path_for_command(self, cmd: Dict[str, Any]) -> Path:
        axis = cmd["axis"]
        direction = cmd["direction"]

        if axis == "Fz":
            filename = "Fz.csv"
        else:
            suffix = "pos" if direction == "+" else "neg"
            filename = f"{axis}_{suffix}.csv"

        path = self.project_root / "scenarios" / "exp2" / filename
        if not path.exists():
            raise FileNotFoundError(f"시나리오 파일을 찾을 수 없습니다: {path}")
        return path

    # ------------------------------------------------------------------
    # Robot command
    # ------------------------------------------------------------------
    def on_axis_button(self, axis: str):
        if self.robot_busy:
            messagebox.showwarning("Robot Busy", "로봇이 이미 동작 중입니다. 현재 동작이 끝난 후 다시 실행하세요.")
            return

        try:
            value = self.parse_target_value()
            cmd = self.validate_and_convert_command(axis, value)
            scenario_path = self.scenario_path_for_command(cmd)
        except ValueError as e:
            messagebox.showwarning("입력 범위 오류", str(e))
            return
        except Exception as e:
            messagebox.showerror("Command Error", str(e))
            return

        msg = (
            f"{cmd['signed_axis_label']} command | "
            f"input={cmd['input_value']:g} {cmd['input_unit']} | "
            f"robot/loadcell target={cmd['loadcell_target_n']:g} N | "
            f"scenario={scenario_path.name}"
        )
        self.selected_cmd_var.set(msg)

        confirm = messagebox.askyesno(
            "Robot Command 확인",
            "아래 명령으로 로봇을 동작시킬까요?\n\n"
            f"{msg}\n\n"
            "로봇 주변 안전을 확인한 후 Yes를 누르세요."
        )
        if not confirm:
            return

        # 센서가 아직 연결되지 않았다면 자동 연결 시도
        if not self.is_connected:
            self.connect_sensors()
            if not self.is_connected:
                return

        thread = threading.Thread(
            target=self._robot_worker,
            args=(cmd, scenario_path),
            daemon=True,
        )
        thread.start()

    def _set_robot_status_threadsafe(self, text: str):
        self.root.after(0, lambda: self.robot_status_var.set(text))

    def _show_error_threadsafe(self, title: str, text: str):
        self.root.after(0, lambda: messagebox.showerror(title, text))

    def _robot_worker(self, cmd: Dict[str, Any], scenario_path: Path):
        self.robot_busy = True
        self._set_robot_status_threadsafe("Robot: running...")

        try:
            if ROBOT_IMPORT_ERROR is not None:
                raise RuntimeError(f"로봇 제어 모듈 import 실패: {ROBOT_IMPORT_ERROR}")
            if rclpy is None:
                raise RuntimeError("rclpy import 실패. ROS2 환경이 source 되었는지 확인하세요.")

            # rclpy는 한 번만 초기화
            if not rclpy.ok():
                rclpy.init()

            # 기존 CSV를 읽어 motion/control/safety/home_pose 설정을 재사용
            rows = read_and_validate_csv(scenario_path)
            scenario_cfg = build_scenario_from_csv(
                scenario_path,
                rows,
                repeat_count=1,
                collection_mode="verified",
            )

            # 데모에서는 사용자가 입력한 목표값 하나만 실행
            scenario_cfg["name"] = f"demo_{cmd['signed_axis_label']}_{cmd['loadcell_target_n']:g}N"
            scenario_cfg["s_name"] = "demo_gui"
            scenario_cfg["repeat_count"] = 1
            scenario_cfg["force_steps"] = {
                "enabled": True,
                "targets_n": [float(cmd["loadcell_target_n"])],
            }

            # 기존 home pose 파일명 규칙 유지
            # build_scenario_from_csv에서 home_pose_file은 pose_name 기반으로 만들어진다.
            # 여기서는 원래 시나리오의 home_pose_file을 그대로 둔다.
            scenario_cfg.setdefault("logging", {})["save_experiment_csv"] = True
            scenario_cfg.setdefault("logging", {})["dataset_csv_segments"] = ["VALID_HOLD"]
            scenario_cfg.setdefault("logging", {})["analysis_csv_segments"] = [
                "BASELINE", "CONTROL", "VALID_HOLD", "RETURN", "RECOVERY", "PRE_CONTACT"
            ]
            scenario_cfg.setdefault("logging", {})["buffer_unique_by_usb1_count"] = True

            config = build_config_from_scenario(
                scenario_cfg,
                loadcell_port=self.loadcell_port_var.get().strip(),
                mre_port=self.hall_port_var.get().strip(),
                loadcell_baud=int(self.loadcell_baud_var.get().strip()),
                mre_baud=int(self.hall_baud_var.get().strip()),
            )
            config.validate()

            # GUI에서 이미 열어둔 센서 리더를 그대로 StepForceExperiment에 전달한다.
            # 그러면 같은 포트를 중복 open하지 않는다.
            if self.sensors is None:
                raise RuntimeError("센서 리더가 없습니다. Connect Sensors를 먼저 실행하세요.")

            if self.robot is None:
                self._set_robot_status_threadsafe("Robot: initializing MoveItRobot...")
                self.robot = MoveItRobot(config)

            logger = VerifiedCsvLogger(config=config, scenario_cfg=scenario_cfg)
            experiment = StepForceExperiment(
                config=config,
                robot=self.robot,
                sensors=self.sensors,
                logger=logger,
                scenario_cfg=scenario_cfg,
            )

            self._set_robot_status_threadsafe("Robot: preparing experiment...")
            if not experiment.prepare():
                raise RuntimeError("StepForceExperiment prepare() 실패")

            # EXP3 job 형태를 만들어 기존 run_exp3_job() 하나만 실행
            job = {
                "repeat": 1,
                "source_csv": str(scenario_path),
                "source_step_index": 1,
                "pose_name": scenario_cfg.get("pose_name", ""),
                "home_pose_file": scenario_cfg.get("home_pose_file", ""),
                "axis": scenario_cfg.get("axis", cmd["axis"]),
                "target_force_n": float(cmd["loadcell_target_n"]),
                "step_label": f"{cmd['signed_axis_label']}_{cmd['loadcell_target_n']:g}N",
                "motion": scenario_cfg.get("motion", {}),
                "control": scenario_cfg.get("control", {}),
                "safety": scenario_cfg.get("safety", {}),
                "baseline": scenario_cfg.get("baseline", {"duration_s": 5.0}),
            }

            self._set_robot_status_threadsafe(
                f"Robot: applying {cmd['signed_axis_label']} / target {cmd['loadcell_target_n']:g} N"
            )

            ok = experiment.run_exp3_job(job, job_index=1, total_jobs=1, continue_on_fail=False)

            if ok:
                self._set_robot_status_threadsafe("Robot: command finished")
            else:
                reason = getattr(experiment, "abort_reason", "")
                self._set_robot_status_threadsafe(f"Robot: failed - {reason}")

        except Exception as e:
            self._set_robot_status_threadsafe(f"Robot: error - {e}")
            self._show_error_threadsafe("Robot Control Error", str(e))
        finally:
            self.robot_busy = False

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------
    def on_close(self):
        if self.robot_busy:
            ok = messagebox.askyesno(
                "Robot Running",
                "로봇 동작 중입니다. 그래도 GUI를 종료할까요?\n"
                "가능하면 로봇 동작 종료 후 닫는 것을 권장합니다."
            )
            if not ok:
                return

        try:
            self.disconnect_sensors()
        except Exception:
            pass

        try:
            if self.robot is not None:
                self.robot.destroy_node()
        except Exception:
            pass

        try:
            if rclpy is not None and rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

        self.root.destroy()


def main():
    root = tk.Tk()
    app = DemoGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
