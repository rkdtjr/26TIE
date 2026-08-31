#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRE-Skin Demo GUI v0.8
---------------------
기능:
1) 기존 MultiSensorReader로 로드셀 1채널 + Hall 12채널 실시간 표시
2) 목표 힘/토크 값 입력 + Fx/Fy/Fz/Mx/My/Mz 버튼
3) 축별 범위 검사
4) 축/부호에 맞는 기존 scenario CSV 선택
5) 로봇 동작 시퀀스:
   HOME 복귀
   → 5초 Hall baseline 수집
   → GUI Hall 12채널 표시를 baseline 기준 변화율(%)로 전환
   → 선택한 축/방향으로 목표 힘/토크 인가
   → 약 5초간 안정/유지 관찰
   → HOME 복귀

실행:
    cd ~/Desktop/MRE-Skin_Demo
    source .venv/bin/activate
    python3 run_demo_gui.py
"""

import sys
import time
import threading
import types
import copy
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox
from typing import Dict, Any, List, Optional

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

try:
    from probe_app.moveit_robot import MoveItRobot
    from probe_app.step_experiment import StepForceExperiment
    from probe_app.verified_csv_logger import VerifiedCsvLogger
    from run_probe_exp2_csv import (
        read_and_validate_csv,
        build_scenario_from_csv,
        build_config_from_scenario,
    )
except ImportError as e:
    MoveItRobot = None
    StepForceExperiment = None
    VerifiedCsvLogger = None
    read_and_validate_csv = None
    build_scenario_from_csv = None
    build_config_from_scenario = None
    ROBOT_IMPORT_ERROR = e
else:
    ROBOT_IMPORT_ERROR = None


HALL_CHANNEL_NAMES = [
    "LH_x", "LH_y", "LH_z",
    "DH_x", "DH_y", "DH_z",
    "RH_x", "RH_y", "RH_z",
    "UH_x", "UH_y", "UH_z",
]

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
        self.root.title("MRE-Skin Demo GUI v0.8 - Baseline % + Robot Control")
        self.root.geometry("1140x740")
        self.root.minsize(1040, 680)

        self.project_root = Path(__file__).resolve().parent

        self.sensors: Optional[MultiSensorReader] = None
        self.robot = None
        self.is_connected = False
        self.robot_busy = False

        # Hall baseline / display mode
        self.hall_baseline: Optional[List[float]] = None
        self.display_percent_mode = False
        self.baseline_collecting = False

        self.update_interval_ms = 100  # 10 Hz

        # Serial vars
        self.loadcell_port_var = tk.StringVar(value="/dev/ttyUSB0")
        self.hall_port_var = tk.StringVar(value="/dev/ttyUSB2")
        self.loadcell_baud_var = tk.StringVar(value="115200")
        self.hall_baud_var = tk.StringVar(value="460800")

        # Command vars
        self.target_value_var = tk.StringVar(value="1.0")
        self.selected_cmd_var = tk.StringVar(value="No command")
        self.robot_status_var = tk.StringVar(value="Robot: idle")
        self.display_mode_var = tk.StringVar(value="Hall display: raw mT")

        # Sensor display vars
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

        ttk.Label(
            outer,
            text="MRE-Skin Real-Time Demo GUI",
            font=("Arial", 18, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        conn = ttk.LabelFrame(outer, text="Serial Connection", padding=10)
        conn.pack(fill="x", pady=(0, 10))

        ttk.Label(conn, text="Loadcell Port").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.loadcell_port_var, width=15).grid(row=0, column=1, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(conn, text="Loadcell Baud").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.loadcell_baud_var, width=10).grid(row=0, column=3, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(conn, text="Hall Port").grid(row=0, column=4, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.hall_port_var, width=15).grid(row=0, column=5, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(conn, text="Hall Baud").grid(row=0, column=6, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(conn, textvariable=self.hall_baud_var, width=10).grid(row=0, column=7, sticky="w", padx=(0, 12), pady=4)

        self.connect_btn = ttk.Button(conn, text="Connect Sensors", command=self.connect_sensors)
        self.connect_btn.grid(row=0, column=8, padx=(0, 6), pady=4)
        self.disconnect_btn = ttk.Button(conn, text="Disconnect", command=self.disconnect_sensors, state="disabled")
        self.disconnect_btn.grid(row=0, column=9, padx=(0, 0), pady=4)

        ttk.Label(conn, text="Status:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=(8, 0))
        ttk.Label(conn, textvariable=self.status_var, foreground="blue").grid(row=1, column=1, columnspan=9, sticky="w", pady=(8, 0))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        # Loadcell
        load_frame = ttk.LabelFrame(left, text="Loadcell / usb0", padding=12)
        load_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(load_frame, text="Current Value", font=("Arial", 11)).grid(row=0, column=0, sticky="w")
        ttk.Label(load_frame, textvariable=self.loadcell_value_var, font=("Arial", 26, "bold")).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 8))
        ttk.Label(load_frame, text="Count").grid(row=2, column=0, sticky="w")
        ttk.Label(load_frame, textvariable=self.loadcell_count_var).grid(row=2, column=1, sticky="w")
        ttk.Label(load_frame, text="Raw").grid(row=3, column=0, sticky="nw", pady=(8, 0))
        ttk.Label(load_frame, textvariable=self.loadcell_raw_var, wraplength=350).grid(row=3, column=1, sticky="w", pady=(8, 0))

        # Hall status
        hall_status = ttk.LabelFrame(left, text="Hall Status / usb1", padding=12)
        hall_status.pack(fill="x", pady=(0, 10))
        ttk.Label(hall_status, text="Display Mode").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.display_mode_var, foreground="purple").grid(row=0, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Count").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_count_var).grid(row=1, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Received Ch").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_received_var).grid(row=2, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Rejected").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_rejected_var).grid(row=3, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Reason").grid(row=4, column=0, sticky="nw", pady=3)
        ttk.Label(hall_status, textvariable=self.reject_reason_var, wraplength=350).grid(row=4, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Updated").grid(row=5, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.last_update_var).grid(row=5, column=1, sticky="w", pady=3)

        # Robot command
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
        ttk.Label(cmd_frame, textvariable=self.selected_cmd_var, foreground="purple", wraplength=380).grid(row=3, column=1, columnspan=2, sticky="w", pady=3)
        ttk.Label(cmd_frame, text="Robot Status").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Label(cmd_frame, textvariable=self.robot_status_var, foreground="blue", wraplength=380).grid(row=4, column=1, columnspan=2, sticky="w", pady=3)

        info_text = (
            "Sequence:\n"
            "HOME → Hall baseline 5s → force/torque apply → hold/observe ~5s → HOME\n\n"
            "Range:\n"
            "Fx, Fy: -3~3 N\n"
            "Fz: 0~30 N\n"
            "Mx, My: -17~17 Nmm → loadcell -3.4~3.4 N (r=5mm)\n"
            "Mz: -6.4~6.4 Nmm → loadcell -0.4~0.4 N (r=16mm)\n\n"
            "예: -2 입력 후 Fx 클릭 → -Fx 방향 외력 인가"
        )
        ttk.Label(cmd_frame, text=info_text, justify="left").grid(row=5, column=0, columnspan=3, sticky="w", pady=(10, 0))

        # Hall values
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
                width=13,
                anchor="e",
                relief="sunken",
                padding=4,
            ).grid(row=row, column=c1, sticky="ew", padx=(0, 12), pady=10)

        raw_frame = ttk.LabelFrame(right, text="Raw Hall Line", padding=10)
        raw_frame.pack(fill="x", pady=(10, 0))
        ttk.Label(raw_frame, textvariable=self.hall_raw_var, wraplength=680).pack(anchor="w")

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

    def _get_latest_hall_values(self) -> Optional[List[float]]:
        if not self.sensors:
            return None
        snapshot = self.sensors.get_snapshot()
        hall_sample = snapshot.get("usb1")
        if hall_sample is None:
            return None
        values = list(hall_sample.values)
        if len(values) != 12:
            return None
        return values

    def _to_percent_change(self, raw_values: List[float]) -> List[float]:
        if self.hall_baseline is None or len(self.hall_baseline) != 12:
            return raw_values
        out = []
        for raw, base in zip(raw_values, self.hall_baseline):
            denom = abs(base)
            if denom < 1e-9:
                out.append(0.0)
            else:
                out.append((raw - base) / denom * 100.0)
        return out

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

            display_values = hall_values
            if len(hall_values) == 12 and self.display_percent_mode and self.hall_baseline is not None:
                display_values = self._to_percent_change(hall_values)
                self.display_mode_var.set("Hall display: baseline change rate (%)")
            elif self.baseline_collecting:
                self.display_mode_var.set("Hall display: collecting baseline...")
            else:
                self.display_mode_var.set("Hall display: raw mT")

            for i in range(12):
                if i < len(display_values):
                    if self.display_percent_mode and self.hall_baseline is not None:
                        self.hall_value_vars[i].set(f"{display_values[i]:.3f} %")
                    else:
                        self.hall_value_vars[i].set(f"{display_values[i]:.4f}")
                else:
                    self.hall_value_vars[i].set("--")

            if "usb1" in self.sensors.readers:
                reader = self.sensors.readers["usb1"]
                self.hall_rejected_var.set(str(reader.rejected_count))
                self.reject_reason_var.set(reader.last_rejected_reason)

            self.last_update_var.set(time.strftime("%H:%M:%S"))

        except Exception as e:
            self.status_var.set(f"Update error: {e}")

    # ------------------------------------------------------------------
    # Baseline
    # ------------------------------------------------------------------
    def collect_hall_baseline_for_display(self, duration_s: float = 5.0) -> bool:
        if self.sensors is None:
            raise RuntimeError("센서가 연결되어 있지 않습니다.")

        print(f"[GUI_BASELINE] Hall 12ch baseline 수집 시작: {duration_s:.1f}s")
        self.baseline_collecting = True
        self.display_percent_mode = False
        self.hall_baseline = None

        sums = [0.0] * 12
        count = 0
        last_count = -1
        start = time.time()

        while time.time() - start < duration_s:
            if not self.robot_busy:
                # 종료 요청 등으로 중단된 경우
                return False

            snapshot = self.sensors.get_snapshot()
            hall_sample = snapshot.get("usb1")
            if hall_sample is not None and len(hall_sample.values) == 12:
                # 같은 샘플을 여러 번 평균에 넣지 않도록 count가 바뀔 때만 사용
                if hall_sample.count != last_count:
                    vals = list(hall_sample.values)
                    for i in range(12):
                        sums[i] += vals[i]
                    count += 1
                    last_count = hall_sample.count

            remain = max(0.0, duration_s - (time.time() - start))
            self._set_robot_status_threadsafe(f"Robot: collecting Hall baseline... {remain:.1f}s")
            time.sleep(0.01)

        if count <= 0:
            self.baseline_collecting = False
            raise RuntimeError("Hall baseline 수집 실패: 12채널 샘플이 들어오지 않았습니다.")

        self.hall_baseline = [s / count for s in sums]
        self.display_percent_mode = True
        self.baseline_collecting = False
        print(f"[GUI_BASELINE] Hall 12ch baseline 수집 완료: samples={count}")
        self._set_robot_status_threadsafe(f"Robot: Hall baseline done ({count} samples)")
        return True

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
    # Demo fixed-time force feedback hold
    # ------------------------------------------------------------------
    def install_fixed_time_observe_stable(self, experiment, hold_s: float = 5.0):
        """
        목표 힘 도달 후 현재 자세만 hold하면 접촉 힘이 바로 풀릴 수 있다.
        따라서 데모에서는 observe_stable()을 실행 중에 교체해서,
        목표 힘 도달 후 hold_s초 동안 로드셀 피드백 기반 미세 press/release를 수행한다.

        기본 동작:
        - stable OK 확인
        - 5초 타이머 시작
        - 현재 force < target - tol 이면 micro press
        - 현재 force > target + tol 이면 micro release
        - band 안이면 hold
        - 5초 종료 후 buffer commit
        """
        gui = self

        def _wait_motion_or_band(exp_self, goal, result_future, target, tol, max_wait_s, phase_name):
            start = time.time()
            while rclpy.ok():
                now = time.time()
                force = exp_self.smoothed_display_force()

                # 목표 band에 들어오면 즉시 멈춰서 overshoot 줄이기
                if force is not None and abs(float(force) - float(target)) <= float(tol):
                    try:
                        exp_self.robot.cancel_motion(goal, result_future, wait_timeout=0.03)
                    except Exception:
                        pass
                    return True

                if result_future is not None and result_future.done():
                    return True

                if now - start > max_wait_s:
                    try:
                        exp_self.robot.cancel_motion(goal, result_future, wait_timeout=0.03)
                    except Exception:
                        pass
                    return False

                rclpy.spin_once(exp_self.robot, timeout_sec=exp_self.config.spin_dt)
                time.sleep(min(0.005, exp_self.config.spin_dt))

        def _micro_adjust(exp_self, direction, target, tol, step_label):
            ctrl = exp_self.control_cfg()
            phase = f"DEMO_HOLD_{direction.upper()}"
            micro_duration = float(ctrl.get("demo_feedback_micro_duration_s", 0.25))
            micro_wait = float(ctrl.get("demo_feedback_micro_wait_s", 0.35))

            # 기존 start_motion_async는 control cfg의 command length를 사용한다.
            # 데모 피드백 중에는 command length를 임시로 작게 줄인다.
            old_linear = ctrl.get("linear_command_distance_m", None)
            old_pre = ctrl.get("pre_contact_command_distance_m", None)
            old_arc = ctrl.get("arc_command_length_m", None)

            micro_linear = float(ctrl.get("demo_feedback_linear_step_m", 0.00008))
            micro_arc_len = float(ctrl.get("demo_feedback_arc_step_m", 0.00008))

            ctrl["linear_command_distance_m"] = micro_linear
            ctrl["pre_contact_command_distance_m"] = micro_linear
            ctrl["arc_command_length_m"] = micro_arc_len

            print(
                f"[DEMO_FEEDBACK] {step_label}: micro {direction}, "
                f"linear_step={micro_linear*1000:.3f}mm, arc_len={micro_arc_len*1000:.3f}mm, "
                f"duration={micro_duration:.2f}s"
            )

            try:
                goal, result_future = exp_self.start_motion_async(
                    direction=direction,
                    duration_s=micro_duration,
                    phase=phase,
                    force_linear=False,
                )
                if goal is None or result_future is None:
                    print(f"[DEMO_FEEDBACK] {step_label}: micro {direction} launch failed")
                    return False

                _wait_motion_or_band(
                    exp_self,
                    goal,
                    result_future,
                    target=target,
                    tol=tol,
                    max_wait_s=micro_wait,
                    phase_name=phase,
                )
                return True
            finally:
                # 원래 설정 복원
                if old_linear is None:
                    ctrl.pop("linear_command_distance_m", None)
                else:
                    ctrl["linear_command_distance_m"] = old_linear

                if old_pre is None:
                    ctrl.pop("pre_contact_command_distance_m", None)
                else:
                    ctrl["pre_contact_command_distance_m"] = old_pre

                if old_arc is None:
                    ctrl.pop("arc_command_length_m", None)
                else:
                    ctrl["arc_command_length_m"] = old_arc

        def fixed_observe_stable(exp_self, original_target, step_label, observe_s, preserve_existing_buffer=False):
            ctrl = exp_self.control_cfg()

            target = float(original_target)
            tol = float(ctrl.get("demo_feedback_tolerance_n", 0.05))
            progress_dt = float(ctrl.get("valid_hold_progress_print_s", 0.5))

            # Mz 0.2N처럼 목표가 작은 경우 tolerance를 너무 크게 잡으면 제어 의미가 없어져서
            # target의 25%와 0.03N 중 큰 값을 기본 하한으로 사용
            tol = max(tol, min(0.08, abs(target) * 0.25))
            tol = min(tol, 0.10)

            if preserve_existing_buffer:
                pass
            else:
                exp_self.logger.clear_buffer()

            exp_self.logger.set_context(
                capture_mode="buffer",
                segment="VALID_HOLD",
                phase="DEMO_FORCE_FEEDBACK_5S_HOLD",
                action="OBSERVE",
                step_label=step_label,
                target_force_n=target,
                display_force_n=None,
            )

            print(
                f"[DEMO_HOLD] {step_label}: force feedback hold 준비, "
                f"target={target:.3f}N, tol=±{tol:.3f}N, hold={hold_s:.1f}s"
            )
            gui._set_robot_status_threadsafe(
                f"Robot: force feedback hold ready, target={target:.3f}N"
            )

            # 1) stable OK를 너무 오래 기다리지 않고, 현재 값이 band 근처면 바로 hold 시작
            latch_timeout_s = float(ctrl.get("valid_hold_latch_timeout_s", 8.0))
            wait_start = time.time()
            last_print = 0.0
            stable_result = exp_self.compute_stable_result(target)

            while rclpy.ok():
                now = time.time()
                force = exp_self.smoothed_display_force()
                result = exp_self.compute_stable_result(target)
                stable_result = result

                in_band = force is not None and abs(float(force) - target) <= tol
                if result.ok or in_band:
                    exp_self.logger.clear_buffer()
                    hold_start = time.time()
                    print(
                        f"[DEMO_HOLD_LATCH] {step_label}: start 5s feedback hold, "
                        f"force={force if force is not None else 0.0:.3f}N, "
                        f"stable_ok={result.ok}, mean={result.mean:.3f}, span={result.span:.3f}"
                    )
                    gui._set_robot_status_threadsafe(
                        f"Robot: feedback holding exactly {hold_s:.1f}s"
                    )
                    break

                if now - wait_start > latch_timeout_s:
                    # 그래도 데모에서는 현재 위치에서 feedback hold를 시작한다.
                    exp_self.logger.clear_buffer()
                    hold_start = time.time()
                    print(
                        f"[DEMO_HOLD_LATCH_TIMEOUT] {step_label}: stable latch timeout, "
                        f"start feedback hold anyway"
                    )
                    gui._set_robot_status_threadsafe(
                        f"Robot: stable timeout → feedback holding {hold_s:.1f}s"
                    )
                    break

                if now - last_print > progress_dt:
                    print(
                        f"[DEMO_HOLD_WAIT] {step_label}: force={force if force is not None else 0.0:.3f}N, "
                        f"target={target:.3f}N, mean={result.mean:.3f}, span={result.span:.3f}, ok={result.ok}"
                    )
                    last_print = now

                rclpy.spin_once(exp_self.robot, timeout_sec=exp_self.config.spin_dt)
                time.sleep(min(0.01, exp_self.config.spin_dt))

            # 2) 정확히 hold_s초 동안 force feedback 유지
            last_print = 0.0
            adjust_cooldown_s = float(ctrl.get("demo_feedback_adjust_cooldown_s", 0.08))
            last_adjust_time = 0.0

            while rclpy.ok():
                elapsed = time.time() - hold_start
                if elapsed >= hold_s:
                    break

                rclpy.spin_once(exp_self.robot, timeout_sec=exp_self.config.spin_dt)

                if not exp_self.check_safety(phase="DEMO_FORCE_FEEDBACK_5S_HOLD"):
                    rows = exp_self.logger.discard_buffer()
                    reason = f"safety during feedback hold, rows={rows}"
                    print(f"[DEMO_HOLD] {step_label}: FAIL, {reason}")
                    exp_self.logger.set_off(phase="DEMO_HOLD_SAFETY", action="IDLE")
                    stable_result.ok = False
                    stable_result.reason = reason
                    return stable_result

                force = exp_self.smoothed_display_force()
                now = time.time()

                if force is not None and (now - last_adjust_time) >= adjust_cooldown_s:
                    force_f = float(force)
                    if force_f < target - tol:
                        _micro_adjust(exp_self, "press", target, tol, step_label)
                        last_adjust_time = time.time()
                    elif force_f > target + tol:
                        _micro_adjust(exp_self, "release", target, tol, step_label)
                        last_adjust_time = time.time()

                if now - last_print > progress_dt:
                    current_force = exp_self.latest_display_force()
                    rows = exp_self.logger.buffer_len()
                    remain = max(0.0, hold_s - elapsed)
                    print(
                        f"[DEMO_HOLD] {step_label}: feedback holding, "
                        f"force={current_force if current_force is not None else 0.0:.3f}N, "
                        f"target={target:.3f}N, tol=±{tol:.3f}N, "
                        f"remain={remain:.1f}s, rows={rows}"
                    )
                    gui._set_robot_status_threadsafe(
                        f"Robot: feedback hold {remain:.1f}s | force={current_force if current_force is not None else 0.0:.3f}N"
                    )
                    last_print = now

                time.sleep(min(0.01, exp_self.config.spin_dt))

            rows = exp_self.logger.commit_buffer()
            final_result = exp_self.compute_stable_result(target)
            final_force = exp_self.latest_display_force()
            final_result.ok = True
            final_result.reason = f"demo feedback exact {hold_s:.1f}s hold done"
            print(
                f"[DEMO_HOLD_DONE] {step_label}: feedback hold {hold_s:.1f}s complete, "
                f"rows={rows}, final_force={final_force if final_force is not None else 0.0:.3f}N, "
                f"last_mean={final_result.mean:.3f}"
            )
            exp_self.logger.set_off(phase="DEMO_HOLD_DONE", action="IDLE")
            gui._set_robot_status_threadsafe("Robot: feedback 5s hold complete")
            return final_result

        experiment.observe_stable = types.MethodType(fixed_observe_stable, experiment)


    # ------------------------------------------------------------------
    # Robot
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
            "시퀀스:\n"
            "HOME → 5초 baseline → 힘/토크 인가 → 약 5초 유지 → HOME\n\n"
            "로봇 주변 안전을 확인한 후 Yes를 누르세요."
        )
        if not confirm:
            return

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


    def safe_return_home(self, experiment, timeout_s: float = 12.0, continue_on_timeout: bool = False) -> bool:
        """
        StepForceExperiment.return_home()이 MoveIt result_future를 무한 대기하는 경우를 막기 위한
        데모용 HOME 복귀 함수.

        - home_pose가 없으면 실패
        - trajectory goal을 보내고 timeout_s 안에 완료되지 않으면 cancel 요청
        - continue_on_timeout=True이면 timeout 후에도 다음 단계로 넘어간다.
          데모 중 HOME에 실제로 도착했지만 MoveIt result가 반환되지 않는 경우를 위한 옵션.
        """
        if experiment.home_pose is None:
            experiment.abort_reason = "home_pose가 없습니다."
            return False

        duration = float(experiment.motion_cfg().get("return_home_duration_s", 5.0))
        self._set_robot_status_threadsafe(f"Robot: returning HOME... timeout {timeout_s:.1f}s")
        print(f"[DEMO_RETURN] HOME 복귀 시작, duration={duration:.1f}s, timeout={timeout_s:.1f}s")

        goal = None
        result_future = None

        try:
            experiment.logger.discard_buffer()
            experiment.set_phase_context("RETURN", "RETURN_HOME", "RETURN_HOME", capture_mode="commit")

            goal, result_future = experiment.robot.start_waypoint_motion(
                waypoints=[copy.deepcopy(experiment.home_pose)],
                duration_sec=duration,
                motion_name="DEMO_RETURN_HOME",
            )

            if goal is None or result_future is None:
                experiment.logger.set_off(phase="RETURN_HOME_FAILED", action="IDLE")
                experiment.abort_reason = "return_home motion 시작 실패"
                return False

            start = time.time()
            while rclpy.ok() and not result_future.done():
                rclpy.spin_once(experiment.robot, timeout_sec=experiment.config.spin_dt)
                time.sleep(min(0.002, experiment.config.spin_dt))

                elapsed = time.time() - start
                self._set_robot_status_threadsafe(
                    f"Robot: returning HOME... {elapsed:.1f}/{timeout_s:.1f}s"
                )

                if elapsed > timeout_s:
                    print("[DEMO_RETURN_TIMEOUT] HOME 복귀 완료 응답 timeout → trajectory cancel")
                    try:
                        experiment.robot.cancel_motion(goal, result_future, wait_timeout=0.1)
                    except Exception as cancel_error:
                        print(f"[DEMO_RETURN_TIMEOUT] cancel 중 예외: {cancel_error}")

                    experiment.logger.set_off(phase="RETURN_HOME_TIMEOUT", action="IDLE")
                    experiment.abort_reason = (
                        "HOME 복귀 완료 응답 timeout. "
                        "로봇이 실제 HOME에 도착했는지 확인하세요."
                    )
                    if continue_on_timeout:
                        print("[DEMO_RETURN_TIMEOUT] timeout이지만 데모 흐름을 계속 진행합니다.")
                        self._set_robot_status_threadsafe(
                            "Robot: HOME timeout, but continue to baseline..."
                        )
                        time.sleep(0.5)
                        return True
                    return False

            experiment.logger.set_off(phase="RETURN_HOME_DONE", action="IDLE")
            print("[DEMO_RETURN] HOME 복귀 완료")
            return True

        except Exception as e:
            experiment.abort_reason = f"safe_return_home exception: {e}"
            return False

    def _robot_worker(self, cmd: Dict[str, Any], scenario_path: Path):
        self.robot_busy = True
        self._set_robot_status_threadsafe("Robot: starting...")

        try:
            if ROBOT_IMPORT_ERROR is not None:
                raise RuntimeError(f"로봇 제어 모듈 import 실패: {ROBOT_IMPORT_ERROR}")
            if rclpy is None:
                raise RuntimeError("rclpy import 실패. ROS2 환경이 source 되었는지 확인하세요.")

            if not rclpy.ok():
                rclpy.init()

            if self.sensors is None:
                raise RuntimeError("센서 리더가 없습니다. Connect Sensors를 먼저 실행하세요.")

            # 1) 기존 축별 scenario CSV 읽기
            rows = read_and_validate_csv(scenario_path)
            scenario_cfg = build_scenario_from_csv(
                scenario_path,
                rows,
                repeat_count=1,
                collection_mode="verified",
            )

            # 2) 데모용 단일 목표값으로 교체
            scenario_cfg["name"] = f"demo_{cmd['signed_axis_label']}_{cmd['loadcell_target_n']:g}N"
            scenario_cfg["s_name"] = "demo_gui"
            scenario_cfg["repeat_count"] = 1
            scenario_cfg["force_steps"] = {
                "enabled": True,
                "targets_n": [float(cmd["loadcell_target_n"])],
            }

            # 3) baseline 5초, 힘 유지/관찰 5초가 되도록 control 값 덮어쓰기
            scenario_cfg["baseline"] = {"duration_s": 5.0}
            ctrl = scenario_cfg.setdefault("control", {})
            ctrl["stable_observe_time_s"] = 5.0
            ctrl["valid_hold_time_s"] = 5.0

            # 데모에서는 목표 힘에 "순간 도달"만 보고 끝내면 안 된다.
            # 기존 v0.8에서는 valid_hold_min_dataset_rows=1이라 TARGET_HIT 직후
            # 샘플 1개만 저장하고 바로 HOME으로 복귀했다.
            #
            # 여기서는 목표 힘 도달 후 약 5초 동안 힘을 유지/관찰하도록
            # VALID_HOLD 최소 row 수를 충분히 크게 둔다.
            # usb1 Hall sensor가 약 30~40 Hz라면 5초 동안 150~200개 정도가 들어온다.
            # 너무 빡세면 데모가 실패할 수 있으므로 기본값은 150 rows로 둔다.
            demo_hold_rows = int(ctrl.get("demo_valid_hold_min_dataset_rows", 150))
            ctrl["valid_hold_min_dataset_rows"] = demo_hold_rows
            ctrl["valid_hold_min_rows"] = demo_hold_rows

            # latch 이후 최대 수집 시간. 5초 유지 + 약간의 여유.
            ctrl["valid_hold_max_collect_s"] = 5.5
            ctrl["valid_hold_latch_timeout_s"] = 8.0

            # 데모에서는 재시도 루프를 길게 돌지 않고, 목표 도달 후 유지에 집중한다.
            ctrl["valid_hold_resume_on_timeout"] = False
            ctrl["valid_hold_max_resume_count"] = 0
            ctrl["valid_hold_progress_print_s"] = 0.5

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

            # 4) 선택 축/홈포즈/제어 설정 적용
            if not experiment.apply_exp3_job(job):
                raise RuntimeError(f"apply_exp3_job 실패: {experiment.abort_reason}")

            # 5) HOME 이동
            # MoveIt result가 가끔 반환되지 않아도 실제 로봇은 HOME에 도착하는 경우가 있어,
            # baseline 전 HOME은 timeout 후에도 baseline 단계로 넘어갈 수 있게 한다.
            self._set_robot_status_threadsafe("Robot: returning HOME before baseline...")
            home_ok = self.safe_return_home(experiment, timeout_s=12.0, continue_on_timeout=True)
            if not home_ok:
                raise RuntimeError(f"baseline 전 HOME 복귀 실패: {experiment.abort_reason}")

            # HOME 도착 직후 진동/잔류 접촉 안정화 대기
            self._set_robot_status_threadsafe("Robot: HOME done. settling before baseline... 1.0s")
            time.sleep(1.0)

            # 6) GUI용 Hall baseline 5초 수집
            self._set_robot_status_threadsafe("Robot: start Hall baseline 5s")
            self.collect_hall_baseline_for_display(duration_s=5.0)

            # 7) 기존 실험 logger에도 BASELINE 구간을 짧게 남김
            #    실제 5초 baseline은 위에서 수행했으므로 여기서는 중복 대기 최소화.
            #    필요하면 아래 0.1을 5.0으로 바꿔도 됨.
            experiment.scenario_cfg["baseline"] = {"duration_s": 0.1}
            experiment.collect_baseline()

            # 8) pre-contact 후 목표 힘/토크 인가
            self._set_robot_status_threadsafe(
                f"Robot: applying {cmd['signed_axis_label']} / target {cmd['loadcell_target_n']:g} N"
            )
            if not experiment.run_pre_contact():
                raise RuntimeError(f"pre-contact 실패: {experiment.abort_reason}")

            # 목표 힘 도달 후 5초 동안 로드셀 피드백 유지하도록 observe_stable()을 데모용으로 교체
            self.install_fixed_time_observe_stable(
                experiment,
                hold_s=float(ctrl.get("demo_exact_force_hold_s", 5.0)),
            )

            self._set_robot_status_threadsafe(
                "Robot: moving until target force/torque is reached, then feedback hold 5s"
            )

            ok = experiment.controlled_force_step_gen2(
                float(cmd["loadcell_target_n"]),
                int(job.get("source_step_index", 1)),
            )

            if not ok:
                raise RuntimeError(f"force/torque command 실패: {experiment.abort_reason}")

            # 9) HOME 복귀
            self._set_robot_status_threadsafe("Robot: returning HOME after command...")
            if not self.safe_return_home(experiment, timeout_s=12.0, continue_on_timeout=False):
                raise RuntimeError(f"명령 후 HOME 복귀 실패: {experiment.abort_reason}")

            self._set_robot_status_threadsafe("Robot: command finished")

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
    DemoGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
