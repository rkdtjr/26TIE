#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRE-Skin Manual Demo GUI v1.5-zscore
----------------------------
목적:
- 로봇 힘 제어 없음
- 축별 HOME 위치 이동 기능 포함
- z-score 모델 추론 포함
- CSV 저장 없음
- 로드셀 값과 Hall 12채널 값을 GUI에 실시간 표시
- 로드셀 힘이 0N인 무하중 상태에서 Hall 12채널 baseline 저장
- 힘이 인가될 때 Hall 12채널 z-score 표시

z-score:
    z = (raw - baseline_mean) / baseline_std

실행:
    cd ~/Desktop/MRE-Skin_Demo
    source .venv/bin/activate
    python3 run_demo_gui_zscore.py
"""

import sys
import time
import threading
from pathlib import Path
import types
import argparse
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Dict, Any, List, Optional

from inference_ai_class_zscore import AIInference

try:
    from probe_app.loadcell_reader import MultiSensorReader
except ImportError as e:
    print("[ERROR] probe_app.loadcell_reader import 실패")
    print("이 파일을 MRE-Skin_Demo 프로젝트 루트에서 실행하세요.")
    print("예: cd ~/Desktop/MRE-Skin_Demo && python3 run_demo_gui_zscore.py")
    print(f"원인: {e}")
    sys.exit(1)

try:
    import rclpy
except ImportError:
    rclpy = None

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


class DummySensorReader:
    """Generated sensor source implementing the GUI's reader API."""

    def __init__(self):
        from probe_app.loadcell_reader import SensorSample
        self.SensorSample = SensorSample
        self.readers = {
            "usb0": types.SimpleNamespace(rejected_count=0, last_rejected_reason=""),
            "usb1": types.SimpleNamespace(rejected_count=0, last_rejected_reason=""),
        }
        self._lock = threading.Lock()
        self._running = True
        self._started_at = time.time()
        self._load_count = self._hall_count = 0
        self._load_sample = SensorSample()
        self._hall_sample = SensorSample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        rng = np.random.default_rng(260831)
        base = np.array([12., -8., 25., 9., -14., 18., -6., 21., 4., 16., -11., 7.])
        response = np.array([.8, -1.1, 2., .5, -.7, 1.4, -.4, 1., .6, 1.2, -.9, .3])
        while self._running:
            elapsed = time.time() - self._started_at
            active = max(0.0, np.sin((elapsed - 6.0) * .7)) if elapsed >= 6.0 else 0.0
            force = 8.0 * active + rng.normal(0.0, .015)
            hall = base + rng.normal(0.0, .025, 12) + active * response
            now = time.time()
            with self._lock:
                self._load_count += 1
                self._hall_count += 1
                self._load_sample = self.SensorSample(
                    values=[float(force)], timestamp=now,
                    raw=f"DUMMY,{force:.4f}", count=self._load_count,
                )
                self._hall_sample = self.SensorSample(
                    values=hall.tolist(), timestamp=now,
                    raw=",".join(f"{v:.4f}" for v in hall), count=self._hall_count,
                )
            time.sleep(.02)

    def get_snapshot(self):
        with self._lock:
            return {"usb0": self._load_sample.copy(), "usb1": self._hall_sample.copy()}

    def stop(self):
        self._running = False
        self._thread.join(timeout=.5)


class ManualDemoGUI:
    def __init__(self, root: tk.Tk, dummy_sensors: bool = False):
        self.root = root
        self.root.title("MRE-Skin Manual Demo GUI - Axis HOME + Hall Z-score")
        self.root.geometry("1080x680")
        self.root.minsize(980, 620)

        self.sensors: Optional[MultiSensorReader] = None
        self.is_connected = False
        self.update_interval_ms = 100  # 10 Hz GUI update

        self.project_root = Path(__file__).resolve().parent
        self.robot = None
        self.robot_busy = False

        self.hall_baseline: Optional[List[float]] = None
        self.hall_baseline_std: Optional[List[float]] = None
        self.display_percent_mode = False
        self.baseline_collecting = False

        self.loadcell_port_var = tk.StringVar(value="/dev/ttyUSB0")
        self.hall_port_var = tk.StringVar(value="/dev/ttyUSB2")
        self.loadcell_baud_var = tk.StringVar(value="115200")
        self.hall_baud_var = tk.StringVar(value="460800")
        self.baseline_duration_var = tk.StringVar(value="5.0")
        self.dummy_sensor_var = tk.BooleanVar(value=dummy_sensors)

        self.status_var = tk.StringVar(value="Disconnected")
        self.loadcell_value_var = tk.StringVar(value="--")
        self.loadcell_count_var = tk.StringVar(value="0")
        self.loadcell_raw_var = tk.StringVar(value="")
        self.hall_count_var = tk.StringVar(value="0")
        self.hall_received_var = tk.StringVar(value="0 / 12")
        self.hall_rejected_var = tk.StringVar(value="0")
        self.reject_reason_var = tk.StringVar(value="")
        self.last_update_var = tk.StringVar(value="--")
        self.display_mode_var = tk.StringVar(value="Hall display: raw mT")
        self.baseline_status_var = tk.StringVar(value="Baseline: not set")
        self.robot_status_var = tk.StringVar(value="Robot: idle")
        self.hall_raw_var = tk.StringVar(value="")

        self.hall_value_vars: List[tk.StringVar] = [tk.StringVar(value="--") for _ in range(12)]
        self.baseline_value_vars: List[tk.StringVar] = [tk.StringVar(value="--") for _ in range(12)]
        
        self.ai = AIInference(
            classifier_path="./models/mlp_classifier_zscore.joblib",
            regressor_path="./models/mlp_regressor_zscore.joblib"
        )

        self.ai_class_var = tk.StringVar(value="--")
        self.ai_value_var = tk.StringVar(value="--")
        self.ai_status_var = tk.StringVar(value="AI: waiting for baseline")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._schedule_update()

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="MRE-Skin Manual Demo GUI",
            font=("Arial", 18, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        ttk.Label(
            outer,
            text="0N baseline 기준 Hall 12채널 z-score 실시간 표시",
            font=("Arial", 11),
        ).pack(anchor="w", pady=(0, 10))

        # Serial settings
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

        ttk.Checkbutton(conn, text="Use dummy sensors", variable=self.dummy_sensor_var).grid(
            row=1, column=8, columnspan=2, sticky="w", pady=(8, 0)
        )

        ttk.Label(conn, text="Status:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=(8, 0))
        ttk.Label(conn, textvariable=self.status_var, foreground="blue").grid(row=1, column=1, columnspan=9, sticky="w", pady=(8, 0))

        # Baseline controls
        base_frame = ttk.LabelFrame(outer, text="Baseline Control", padding=10)
        base_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(base_frame, text="Baseline duration (s)").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(base_frame, textvariable=self.baseline_duration_var, width=8).grid(row=0, column=1, sticky="w", padx=(0, 12), pady=4)

        self.baseline_btn = ttk.Button(base_frame, text="Set 0N Baseline", command=self.start_baseline_collection)
        self.baseline_btn.grid(row=0, column=2, padx=(0, 6), pady=4)

        self.raw_btn = ttk.Button(base_frame, text="Show Raw mT", command=self.show_raw)
        self.raw_btn.grid(row=0, column=3, padx=(0, 6), pady=4)

        self.percent_btn = ttk.Button(base_frame, text="Show Z-score", command=self.show_percent)
        self.percent_btn.grid(row=0, column=4, padx=(0, 6), pady=4)

        ttk.Label(base_frame, textvariable=self.baseline_status_var, foreground="purple").grid(row=1, column=0, columnspan=5, sticky="w", pady=(8, 0))
        ttk.Label(base_frame, textvariable=self.display_mode_var, foreground="blue").grid(row=2, column=0, columnspan=5, sticky="w", pady=(4, 0))

        # Axis HOME movement
        robot_frame = ttk.LabelFrame(outer, text="Move Robot to Axis HOME Position", padding=10)
        robot_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(
            robot_frame,
            text="선택한 축/방향의 수동 힘/토크 인가 시작 위치(HOME)로만 이동합니다. 힘 제어는 수행하지 않습니다.",
        ).grid(row=0, column=0, columnspan=11, sticky="w", pady=(0, 6))

        signed_axes = [
            ("+Fx", "Fx", "+"), ("-Fx", "Fx", "-"),
            ("+Fy", "Fy", "+"), ("-Fy", "Fy", "-"),
            ("Fz", "Fz", "+"),
            ("+Mx", "Mx", "+"), ("-Mx", "Mx", "-"),
            ("+My", "My", "+"), ("-My", "My", "-"),
            ("+Mz", "Mz", "+"), ("-Mz", "Mz", "-"),
        ]

        for i, (label, axis, direction) in enumerate(signed_axes):
            btn = ttk.Button(
                robot_frame,
                text=label,
                width=7,
                command=lambda a=axis, d=direction: self.move_to_axis_home(a, d),
            )
            btn.grid(row=1, column=i, padx=3, pady=3, sticky="ew")

        ttk.Label(robot_frame, textvariable=self.robot_status_var, foreground="blue").grid(
            row=2, column=0, columnspan=11, sticky="w", pady=(8, 0)
        )

        # Body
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
        ttk.Label(load_frame, textvariable=self.loadcell_value_var, font=("Arial", 30, "bold")).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 8))
        ttk.Label(load_frame, text="Count").grid(row=2, column=0, sticky="w")
        ttk.Label(load_frame, textvariable=self.loadcell_count_var).grid(row=2, column=1, sticky="w")
        ttk.Label(load_frame, text="Raw").grid(row=3, column=0, sticky="nw", pady=(8, 0))
        ttk.Label(load_frame, textvariable=self.loadcell_raw_var, wraplength=340).grid(row=3, column=1, sticky="w", pady=(8, 0))

        # Hall status
        hall_status = ttk.LabelFrame(left, text="Hall Status / usb1", padding=12)
        hall_status.pack(fill="x", pady=(0, 10))

        ttk.Label(hall_status, text="Count").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_count_var).grid(row=0, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Received Ch").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_received_var).grid(row=1, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Rejected").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.hall_rejected_var).grid(row=2, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Reason").grid(row=3, column=0, sticky="nw", pady=3)
        ttk.Label(hall_status, textvariable=self.reject_reason_var, wraplength=340).grid(row=3, column=1, sticky="w", pady=3)
        ttk.Label(hall_status, text="Updated").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Label(hall_status, textvariable=self.last_update_var).grid(row=4, column=1, sticky="w", pady=3)

        # AI prediction panel
        ai_frame = ttk.LabelFrame(left, text="AI Prediction", padding=12)
        ai_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(ai_frame, text="Predicted Axis").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Label(ai_frame, textvariable=self.ai_class_var, font=("Arial", 18, "bold"), foreground="purple").grid(row=0, column=1, sticky="w", pady=4)

        ttk.Label(ai_frame, text="Estimated Value").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Label(ai_frame, textvariable=self.ai_value_var, font=("Arial", 18, "bold"), foreground="blue").grid(row=1, column=1, sticky="w", pady=4)

        ttk.Label(ai_frame, text="Status").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Label(ai_frame, textvariable=self.ai_status_var, wraplength=330).grid(row=2, column=1, sticky="w", pady=4)

        info = (
            "Demo flow:\n"
            "1. 축 버튼으로 해당 축 HOME 위치 이동\n"
            "2. 로드셀 0N 상태 확인\n"
            "3. Set 0N Baseline 클릭\n"
            "4. 5초 동안 Hall 12채널 평균 저장\n"
            "5. 수동으로 힘/토크 인가\n"
            "6. Hall 12채널 z-score 및 AI 추정값 확인"
        )
        ttk.Label(left, text=info, justify="left").pack(anchor="w", pady=(10, 0))

        # Hall values table
        hall_frame = ttk.LabelFrame(right, text="Hall Sensor 12 Channels", padding=12)
        hall_frame.pack(fill="both", expand=True)

        for c in range(3):
            hall_frame.columnconfigure(c * 3 + 2, weight=1)

        # Header
        for group in range(3):
            c0 = group * 3
            ttk.Label(hall_frame, text="Channel", font=("Arial", 10, "bold")).grid(row=0, column=c0, sticky="w", padx=(4, 4), pady=(0, 6))
            ttk.Label(hall_frame, text="Current", font=("Arial", 10, "bold")).grid(row=0, column=c0 + 1, sticky="e", padx=(4, 4), pady=(0, 6))
            ttk.Label(hall_frame, text="Baseline", font=("Arial", 10, "bold")).grid(row=0, column=c0 + 2, sticky="e", padx=(4, 10), pady=(0, 6))

        for i, name in enumerate(HALL_CHANNEL_NAMES):
            row = i // 3 + 1
            group = i % 3
            c0 = group * 3

            ttk.Label(hall_frame, text=name, font=("Arial", 11, "bold")).grid(row=row, column=c0, sticky="w", padx=(4, 4), pady=10)
            ttk.Label(
                hall_frame,
                textvariable=self.hall_value_vars[i],
                font=("Arial", 13),
                width=13,
                anchor="e",
                relief="sunken",
                padding=4,
            ).grid(row=row, column=c0 + 1, sticky="ew", padx=(4, 4), pady=10)
            ttk.Label(
                hall_frame,
                textvariable=self.baseline_value_vars[i],
                font=("Arial", 10),
                width=11,
                anchor="e",
                relief="ridge",
                padding=4,
            ).grid(row=row, column=c0 + 2, sticky="ew", padx=(4, 10), pady=10)

        raw_frame = ttk.LabelFrame(right, text="Raw Hall Line", padding=10)
        raw_frame.pack(fill="x", pady=(10, 0))
        ttk.Label(raw_frame, textvariable=self.hall_raw_var, wraplength=700).pack(anchor="w")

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

        sensor_configs = None
        if not self.dummy_sensor_var.get():
            try:
                sensor_configs = self._build_sensor_configs()
            except ValueError:
                messagebox.showerror("Baudrate Error", "baudrate는 숫자로 입력해야 합니다.")
                return

        try:
            self.status_var.set("Connecting...")
            self.root.update_idletasks()
            if self.dummy_sensor_var.get():
                self.sensors = DummySensorReader()
                connected_label = "Connected (dummy sensors)"
            else:
                assert sensor_configs is not None
                self.sensors = MultiSensorReader(sensor_configs=sensor_configs)
                connected_label = "Connected"
            self.is_connected = True
            self.status_var.set(connected_label)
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
        if self.baseline_collecting:
            messagebox.showwarning("Baseline", "baseline 수집 중에는 연결을 해제하지 마세요.")
            return

        if self.robot_busy:
            messagebox.showwarning("Robot", "로봇 이동 중에는 연결을 해제하지 마세요.")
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

    def _get_snapshot_values(self):
        if not self.sensors:
            return None, None
        snapshot = self.sensors.get_snapshot()
        return snapshot.get("usb0"), snapshot.get("usb1")

    def _to_zscore(self, raw_values: List[float]) -> List[float]:
        """
        0N baseline 구간에서 계산한 평균/표준편차를 기준으로
        현재 Hall raw 값을 z-score로 변환한다.

        z = (raw - baseline_mean) / baseline_std
        """
        if (
            self.hall_baseline is None
            or self.hall_baseline_std is None
            or len(self.hall_baseline) != 12
            or len(self.hall_baseline_std) != 12
        ):
            return raw_values

        out = []
        for raw, mean, std in zip(raw_values, self.hall_baseline, self.hall_baseline_std):
            if abs(std) < 1e-9:
                out.append(0.0)
            else:
                out.append((raw - mean) / std)
        return out

    def update_values(self):
        if not self.is_connected or self.sensors is None:
            return

        try:
            load_sample, hall_sample = self._get_snapshot_values()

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

            if len(hall_values) == 12:
                if (
                    self.display_percent_mode
                    and self.hall_baseline is not None
                    and self.hall_baseline_std is not None
                ):
                    display_values = self._to_zscore(hall_values)
                    self.display_mode_var.set("Hall display: baseline z-score")

                    for i, value in enumerate(display_values):
                        self.hall_value_vars[i].set(f"{value:.3f}")

                    zscore_values = display_values
                    model1_class, model1_prob, model2_output = self.ai.predict(zscore_values)
                    print(f"model1_prob: {model1_prob}")

                    self.ai_class_var.set(str(model1_class))
                    try:
                        if isinstance(model2_output, (list, tuple)):
                            estimated = float(model2_output[0])
                        elif hasattr(model2_output, "ravel"):
                            estimated = float(model2_output.ravel()[0])
                        else:
                            estimated = float(model2_output)
                        self.ai_value_var.set(f"{estimated:.3f}")
                    except Exception:
                        self.ai_value_var.set(str(model2_output))

                    self.ai_status_var.set("AI: using baseline z-score")
                elif self.baseline_collecting:
                    self.display_mode_var.set("Hall display: collecting 0N baseline...")
                    for i, value in enumerate(hall_values):
                        self.hall_value_vars[i].set(f"{value:.4f}")
                else:
                    self.display_mode_var.set("Hall display: raw mT")
                    for i, value in enumerate(hall_values):
                        self.hall_value_vars[i].set(f"{value:.4f}")
            else:
                for i in range(12):
                    self.hall_value_vars[i].set("--")

            if self.sensors is not None and "usb1" in self.sensors.readers:
                reader = self.sensors.readers["usb1"]
                self.hall_rejected_var.set(str(reader.rejected_count))
                self.reject_reason_var.set(reader.last_rejected_reason)

            self.last_update_var.set(time.strftime("%H:%M:%S"))

        except Exception as e:
            self.status_var.set(f"Update error: {e}")

    def start_baseline_collection(self):
        if not self.is_connected or self.sensors is None:
            messagebox.showwarning("Sensor", "먼저 Connect Sensors를 눌러 센서를 연결하세요.")
            return

        if self.baseline_collecting:
            return

        try:
            duration_s = float(self.baseline_duration_var.get().strip())
        except ValueError:
            messagebox.showerror("Baseline Error", "baseline duration은 숫자로 입력하세요.")
            return

        if duration_s <= 0:
            messagebox.showerror("Baseline Error", "baseline duration은 0보다 커야 합니다.")
            return

        ok = messagebox.askyesno(
            "0N Baseline 확인",
            f"현재 로드셀 힘이 0N 상태인지 확인하세요.\n\n"
            f"{duration_s:.1f}초 동안 Hall 12채널 baseline을 수집할까요?"
        )
        if not ok:
            return

        thread = threading.Thread(target=self._collect_baseline_worker, args=(duration_s,), daemon=True)
        thread.start()

    def _collect_baseline_worker(self, duration_s: float):
        self.baseline_collecting = True
        self.display_percent_mode = False
        self.hall_baseline = None
        self.hall_baseline_std = None
        self.root.after(0, lambda: self.baseline_btn.configure(state="disabled"))
        self.root.after(0, lambda: self.baseline_status_var.set(f"Baseline: collecting... {duration_s:.1f}s"))

        print(f"[GUI_BASELINE] 0N Hall baseline 수집 시작: {duration_s:.1f}s")

        samples = []
        count = 0
        last_count = -1
        start = time.time()

        try:
            while time.time() - start < duration_s:
                if self.sensors is None:
                    raise RuntimeError("센서 연결이 해제되었습니다.")

                _, hall_sample = self._get_snapshot_values()
                if hall_sample is not None and len(hall_sample.values) == 12:
                    if hall_sample.count != last_count:
                        values = list(hall_sample.values)
                        samples.append(values)
                        count += 1
                        last_count = hall_sample.count

                remain = max(0.0, duration_s - (time.time() - start))
                self.root.after(0, lambda r=remain: self.baseline_status_var.set(f"Baseline: collecting... {r:.1f}s"))
                time.sleep(0.01)

            if count <= 0:
                raise RuntimeError("Hall 12채널 샘플을 수집하지 못했습니다.")

            arr = np.array(samples, dtype=float)
            baseline = arr.mean(axis=0).tolist()
            baseline_std = arr.std(axis=0, ddof=0).tolist()

            # 표준편차가 0에 가까우면 z-score 계산 시 분모가 0이 되므로 최소값으로 보정
            baseline_std = [std if abs(std) >= 1e-9 else 1e-9 for std in baseline_std]

            self.hall_baseline = baseline
            self.hall_baseline_std = baseline_std
            self.display_percent_mode = True

            for i, value in enumerate(baseline):
                self.baseline_value_vars[i].set(f"{value:.4f}")

            print(f"[GUI_BASELINE] 0N Hall baseline 수집 완료: samples={count}")
            print(f"[GUI_BASELINE] baseline mean={baseline}")
            print(f"[GUI_BASELINE] baseline std={baseline_std}")
            self.root.after(0, lambda: self.baseline_status_var.set(f"Baseline: z-score set at 0N ({count} samples)"))
            self.root.after(0, lambda: self.display_mode_var.set("Hall display: baseline z-score"))

        except Exception as e:
            print(f"[GUI_BASELINE] ERROR: {e}")
            self.root.after(0, lambda err=str(e): messagebox.showerror("Baseline Error", err))
            self.root.after(0, lambda: self.baseline_status_var.set("Baseline: failed"))

        finally:
            self.baseline_collecting = False
            self.root.after(0, lambda: self.baseline_btn.configure(state="normal"))

    def show_raw(self):
        self.display_percent_mode = False
        self.display_mode_var.set("Hall display: raw mT")

    def show_percent(self):
        if self.hall_baseline is None:
            messagebox.showwarning("Baseline", "먼저 Set 0N Baseline을 수행하세요.")
            return
        self.display_percent_mode = True
        self.display_mode_var.set("Hall display: baseline z-score")


    # ------------------------------------------------------------------
    # Axis HOME movement only
    # ------------------------------------------------------------------
    def scenario_path_for_axis_home(self, axis: str, direction: str) -> Path:
        if axis == "Fz":
            filename = "Fz.csv"
        else:
            suffix = "pos" if direction == "+" else "neg"
            filename = f"{axis}_{suffix}.csv"

        path = self.project_root / "scenarios" / "exp2" / filename
        if not path.exists():
            raise FileNotFoundError(f"시나리오 파일을 찾을 수 없습니다: {path}")
        return path

    def move_to_axis_home(self, axis: str, direction: str):
        if self.robot_busy:
            messagebox.showwarning("Robot Busy", "로봇이 이미 이동 중입니다.")
            return

        signed_label = axis if axis == "Fz" else f"{direction}{axis}"

        try:
            scenario_path = self.scenario_path_for_axis_home(axis, direction)
        except Exception as e:
            messagebox.showerror("Scenario Error", str(e))
            return

        ok = messagebox.askyesno(
            "Axis HOME 이동 확인",
            f"{signed_label} 수동 힘/토크 인가 위치로 이동할까요?\n\n"
            f"사용 시나리오: {scenario_path.name}\n\n"
            "로봇 주변 안전을 확인한 후 Yes를 누르세요."
        )
        if not ok:
            return

        thread = threading.Thread(
            target=self._move_axis_home_worker,
            args=(signed_label, scenario_path),
            daemon=True,
        )
        thread.start()

    def _set_robot_status_threadsafe(self, text: str):
        self.root.after(0, lambda: self.robot_status_var.set(text))

    def _show_robot_error_threadsafe(self, text: str):
        self.root.after(0, lambda: messagebox.showerror("Robot HOME Move Error", text))

    def _patch_home_only_exp3_job(self, experiment):
        """
        v0.2에서 실제로 로봇이 움직이던 흐름은 experiment.run_exp3_job()이었다.
        이 함수는 내부에서 apply_exp3_job() → return_home()을 수행한다.

        HOME 이동만 필요하므로 run_exp3_job()의 나머지 단계가 바로 성공하도록
        collect_baseline / run_pre_contact / controlled_force_step_gen2 를 임시 no-op으로 바꾼다.
        그러면 기존 v0.2의 실행 경로를 그대로 타면서 HOME 이동만 수행된다.
        """
        def fake_wait_for_fresh_sensor_snapshot(exp_self, reason=""):
            return True

        def fake_collect_baseline(exp_self):
            print("[HOME_ONLY] collect_baseline 생략")
            return True

        def fake_run_pre_contact(exp_self):
            print("[HOME_ONLY] run_pre_contact 생략")
            return True

        def fake_controlled_force_step_gen2(exp_self, target, source_step_index):
            print("[HOME_ONLY] controlled_force_step_gen2 생략")
            return True

        experiment.wait_for_fresh_sensor_snapshot = types.MethodType(fake_wait_for_fresh_sensor_snapshot, experiment)
        experiment.collect_baseline = types.MethodType(fake_collect_baseline, experiment)
        experiment.run_pre_contact = types.MethodType(fake_run_pre_contact, experiment)
        experiment.controlled_force_step_gen2 = types.MethodType(fake_controlled_force_step_gen2, experiment)

    def _move_axis_home_worker(self, signed_label: str, scenario_path: Path):
        self.robot_busy = True
        self._set_robot_status_threadsafe(f"Robot: preparing {signed_label} HOME move...")

        try:
            if ROBOT_IMPORT_ERROR is not None:
                raise RuntimeError(f"로봇 모듈 import 실패: {ROBOT_IMPORT_ERROR}")
            if rclpy is None:
                raise RuntimeError("rclpy import 실패. ROS2 환경이 source 되었는지 확인하세요.")

            if not rclpy.ok():
                rclpy.init()

            # v0.2 코드와 동일하게 센서 리더를 먼저 확보한다.
            if not self.is_connected:
                self.root.after(0, self.connect_sensors)
                time.sleep(1.0)

            if self.sensors is None:
                raise RuntimeError("센서가 연결되어 있지 않습니다. Connect Sensors 후 다시 시도하세요.")

            rows = read_and_validate_csv(scenario_path)
            scenario_cfg = build_scenario_from_csv(
                scenario_path,
                rows,
                repeat_count=1,
                collection_mode="verified",
            )

            scenario_cfg["name"] = f"manual_home_{signed_label.replace('+','pos').replace('-','neg')}"
            scenario_cfg["s_name"] = "manual_demo_home"
            scenario_cfg["repeat_count"] = 1
            scenario_cfg["force_steps"] = {
                "enabled": True,
                "targets_n": [0.01],
            }
            scenario_cfg.setdefault("logging", {})["save_experiment_csv"] = False
            scenario_cfg.setdefault("logging", {})["require_complete_snapshot"] = False

            config = build_config_from_scenario(
                scenario_cfg,
                loadcell_port=self.loadcell_port_var.get().strip(),
                mre_port=self.hall_port_var.get().strip(),
                loadcell_baud=int(self.loadcell_baud_var.get().strip()),
                mre_baud=int(self.hall_baud_var.get().strip()),
            )
            config.validate()

            # v0.2와 같은 구조: MoveItRobot → VerifiedCsvLogger → StepForceExperiment
            if self.robot is None:
                self._set_robot_status_threadsafe("Robot: initializing MoveItRobot...")
                self.robot = MoveItRobot(config)
            else:
                self.robot.config = config

            logger = VerifiedCsvLogger(config=config, scenario_cfg=scenario_cfg)
            experiment = StepForceExperiment(
                config=config,
                robot=self.robot,
                sensors=self.sensors,
                logger=logger,
                scenario_cfg=scenario_cfg,
            )

            self._set_robot_status_threadsafe("Robot: preparing experiment...")
            print(f"[MANUAL_HOME] {signed_label}: prepare 시작, scenario={scenario_path.name}")
            if not experiment.prepare():
                raise RuntimeError("StepForceExperiment prepare() 실패")

            # HOME 이동만 하도록 run_exp3_job 내부의 baseline/force 단계는 no-op
            self._patch_home_only_exp3_job(experiment)

            job = {
                "repeat": 1,
                "source_csv": str(scenario_path),
                "source_step_index": 1,
                "pose_name": scenario_cfg.get("pose_name", ""),
                "home_pose_file": scenario_cfg.get("home_pose_file", ""),
                "axis": scenario_cfg.get("axis", signed_label.replace("+", "").replace("-", "")),
                "target_force_n": 0.01,
                "step_label": f"{signed_label}_HOME_ONLY",
                "motion": scenario_cfg.get("motion", {}),
                "control": scenario_cfg.get("control", {}),
                "safety": scenario_cfg.get("safety", {}),
                "baseline": scenario_cfg.get("baseline", {"duration_s": 5.0}),
            }

            self._set_robot_status_threadsafe(f"Robot: moving to {signed_label} HOME...")
            print(f"[MANUAL_HOME] {signed_label}: run_exp3_job HOME-only 시작")

            ok = experiment.run_exp3_job(
                job,
                job_index=1,
                total_jobs=1,
                continue_on_fail=False,
            )

            if not ok:
                raise RuntimeError(f"{signed_label} HOME 이동 실패: {getattr(experiment, 'abort_reason', '')}")

            print(f"[MANUAL_HOME] {signed_label}: HOME 이동 완료")
            self._set_robot_status_threadsafe(
                f"Robot: {signed_label} HOME reached. Set 0N baseline, then apply force manually."
            )

        except Exception as e:
            print(f"[MANUAL_HOME] ERROR: {e}")
            self._set_robot_status_threadsafe(f"Robot: error - {e}")
            self._show_robot_error_threadsafe(str(e))

        finally:
            self.robot_busy = False


    def on_close(self):
        if self.baseline_collecting:
            ok = messagebox.askyesno(
                "Baseline",
                "baseline 수집 중입니다. 그래도 종료할까요?"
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
    parser = argparse.ArgumentParser(description="MRE-Skin z-score demo GUI")
    parser.add_argument("--dummy", action="store_true", help="use generated sensor values")
    args = parser.parse_args()
    root = tk.Tk()
    ManualDemoGUI(root, dummy_sensors=args.dummy)
    root.mainloop()


if __name__ == "__main__":
    main()
