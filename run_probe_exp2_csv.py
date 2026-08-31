#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRE-Skin EXP2 Gen2 v0.3 Runner

CSV 시나리오 형식과 CSV 저장 구조는 기존 EXP2 Clean 계열과 동일하게 유지한다.
제어만 Gen2 구조로 변경한다.

Gen2 핵심:
- Launch & Catch: 큰 endpoint를 느리게 비동기로 보내고 force hit에서 lock/cancel
- Sensor ring buffer: stable은 CSV row가 아니라 unique sensor sample 기준
- Mx/My: opposite-edge hinge arc by default, arc-tangent kept as fallback
- Adaptive: control_target만 보정, 성공 판정은 original CSV target 기준
- Gravity LUT: 초기 구현에서는 없음/OFF
"""

import argparse
import csv
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Dict, Any, List

import rclpy

from probe_app.config import ProbeConfig
from probe_app.loadcell_reader import MultiSensorReader
from probe_app.moveit_robot import MoveItRobot
from probe_app.step_experiment import StepForceExperiment
from probe_app.verified_csv_logger import VerifiedCsvLogger


REQUIRED_COLUMNS = [
    "step_id",
    "pose_name",
    "axis",
    "direction",
    "motion_type",
    "motion_axis",
    "motion_sign",
    "target_loadcell_n",
    "hold_time_s",
    "pre_wait_s",
]

COMMON_LOGGING = {
    "csv_log_dt_s": 0.01,
    "require_complete_snapshot": False,
    "snapshot_sync_max_dt_s": 0.08,
    "save_experiment_csv": True,
    "commit_control_rows": True,
    "experiment_csv_segments": ["BASELINE", "CONTROL", "VALID_HOLD", "RETURN", "RECOVERY", "PRE_CONTACT"],
    "analysis_csv_segments": ["BASELINE", "CONTROL", "VALID_HOLD", "RETURN", "RECOVERY", "PRE_CONTACT"],
    "dataset_csv_segments": ["VALID_HOLD"],
    # Unique-Hall dataset mode: buffer rows are counted only when usb1_count changes.
    # Therefore valid_hold_min_dataset_rows=500 means 500 different Hall samples.
    "buffer_unique_by_usb1_count": True,
}

COMMON_SAFETY = {
    "hard_force_limit_n": 40.0,
    "sensor_timeout_s": 1.0,
    "use_abs_force": True,
    "require_usb1_fresh": True,
    "snapshot_sync_max_dt_s": 0.08,
    "enforce_snapshot_sync_safety": False,
}



EDGE_HINGE_EDGE_SIGN_BY_AXIS_LABEL = {
    # Contact-edge selection confirmed in lab.  Do not confuse this with rotation_sign.
    "+Mx": 1.0,
    "-Mx": -1.0,
    "+My": -1.0,
    "-My": 1.0,
}

COMMON_CONTROL = {
    # display / sensor
    # Loadcell display/CSV force is handled at 0.01 N resolution.
    "display_resolution_n": 0.01,
    "use_abs_force": True,
    "trigger_sensor": "usb0",
    "trigger_index": 0,
    "fresh_sample_timeout_s": 1.0,
    "control_smoothing_samples": 1,

    # Gen2 v0.6.2 stable validator. Stable uses unique loadcell samples, not CSV rows.
    # Practical deadline mode:
    # - Axes that previously used exact-display stable can accept target±0.1N.
    # - CSV target label remains the original target; analysis.csv still records actual mean/span.
    # - Fz above 10N still uses relaxed avg/span/slope rules.
    "valid_hold_avg_enabled": True,
    "stable_use_unique_samples": True,
    "valid_hold_keep_only_final_stable_window": True,
    # v0.6.5: latch-based min-row collection.
    # Stable check still uses 30 unique loadcell samples as the entry condition.
    # Once stable is latched, collect at least 500 VALID_HOLD rows without clearing
    # the buffer on small relaxation.
    "valid_hold_min_dataset_rows": 500,
    "valid_hold_max_collect_s": 30.0,
    "valid_hold_resume_on_instability_after_latch": True,
    # EXP3 regate fix: after latch, do not resume on one transient ok=False.
    # Regate is based on mean leaving the stable target band, not brief span/slope failures.
    "valid_hold_regate_bad_windows_required": 3,
    "valid_hold_regate_mean_band_only_after_latch": True,
    "valid_hold_latch_timeout_s": 30.0,
    "valid_hold_progress_print_s": 0.5,
    # EXP3 resume collection: if 500 unique Hall samples are not collected
    # before timeout, keep the buffer and reacquire the same target/stable
    # with the same baseline instead of failing the step.
    "valid_hold_resume_on_timeout": True,
    "valid_hold_max_resume_count": 10,
    "valid_hold_abort_after_latch_enabled": False,
    "valid_hold_abort_margin_n": 999.0,
    "stable_window_samples": 30,
    "valid_hold_avg_samples": 30,
    "exact_display_window_samples": 30,
    "exact_display_required_ratio": 0.90,
    "fz_exact_display_upto_n": 10.0,

    # v0.6.2: allow one display tick of error for stable validation.
    # For a 0.1N-resolution loadcell, this accepts e.g. 3.3/3.4/3.5 for target 3.4N.
    # Fz > fz_exact_display_upto_n ignores this and uses avg/span/slope below.
    "display_tolerance_stable_enabled": True,
    "display_tolerance_n": 0.1,
    "display_tolerance_window_samples": 30,
    "display_tolerance_required_ratio": 0.90,

    # Mx/My-specific override. Kept True for clarity; values currently match general tolerance.
    "mxmy_display_tolerance_stable_enabled": True,
    "mxmy_display_tolerance_n": 0.1,
    "mxmy_display_window_samples": 30,
    "mxmy_display_required_ratio": 0.90,

    # Fz high-load relaxed rules. Fz > 10N uses these avg/span/slope rules.
    "target_tolerance_n": 0.2,
    "stable_tolerance_rules_by_force": [
        {"min_force_n": 10.0, "tolerance_n": 0.2},
        {"min_force_n": 20.0, "tolerance_n": 1.0},
        {"min_force_n": 21.0, "tolerance_n": 1.0},
        {"min_force_n": 25.0, "tolerance_n": 1.0},
        {"min_force_n": 30.0, "tolerance_n": 1.0},
    ],
    "stable_span_limit_n": 0.3,
    "valid_hold_span_tolerance_n": 0.3,
    "stable_span_rules_by_force": [
        {"min_force_n": 10.0, "span_limit_n": 0.4},
        {"min_force_n": 20.0, "span_limit_n": 1.2},
    ],
    "stable_slope_limit_nps": 999.0,
    "stable_slope_rules_by_force": [
        {"min_force_n": 10.0, "slope_limit_nps": 0.15},
        {"min_force_n": 20.0, "slope_limit_nps": 1.0},
    ],
    "stable_observe_time_s": 2.0,
    "stable_observe_rules_by_force": [
        {"min_force_n": 10.0, "observe_s": 3.0},
        {"min_force_n": 20.0, "observe_s": 4.0},
        {"min_force_n": 30.0, "observe_s": 5.0},
    ],

    # Launch & Catch linear motion.
    "launch_and_catch_enabled": True,
    "linear_command_distance_m": 0.00050,
    "linear_base_duration_s": 5.0,
    "linear_slow_duration_s": 10.0,
    "linear_max_duration_s": 20.0,
    "stop_lead_n": 0.1,
    "stop_lead_disable_below_n": 0.3,
    "stop_lead_max_fraction": 0.5,

    # Mx/My motion. Gen2 v0.3 defaults to opposite-edge hinge arc.
    # The current contact edge moves around the opposite edge on the same top plane.
    # TCP offset is still tool0 -> indenter tip and is fixed to z=0.038 m by default.
    "mxmy_motion_mode": "edge_hinge",   # edge_hinge or arc_tangent
    "edge_hinge_distance_m": 0.010,      # opposite edge axis -> current contact edge distance
    "edge_hinge_command_length_m": 0.00030,
    "edge_hinge_reference": "base",
    "edge_hinge_surface_normal_axis": "z",
    "edge_hinge_edge_sign": 1.0,
    "edge_hinge_waypoint_count": 12,

    # Old arc-tangent mode is kept as a fallback/debug option.
    "arc_tangent_enabled": True,
    "arc_radius_m": 0.010,
    "arc_command_length_m": 0.00030,
    "arc_base_duration_s": 8.0,
    "arc_slow_duration_s": 12.0,
    "arc_max_duration_s": 20.0,
    "arc_reference": "base",
    "arc_waypoint_count": 12,
    "arc_tangent_tool_axis": "z",

    # Pre-contact. Used especially for Mx/My and optionally Fx/Fy.
    "pre_contact_enabled": True,
    "pre_contact_force_n": 0.2,
    "pre_contact_duration_s": 5.0,
    "pre_contact_command_distance_m": 0.00050,
    "pre_contact_press_vector": {"dx": 0.0, "dy": 0.0, "dz": -1.0},
    "pre_contact_settle_s": 0.3,
    "pre_contact_max_iterations": 8,

    # Fz/contact coupling guard. With one loadcell, this is a contact-force guard.
    "fz_coupling_guard_enabled": False,
    "fz_coupling_upper_margin_n": 0.3,
    "fz_coupling_abort_margin_n": 1.5,
    "z_correction_step_m": 0.00003,
    "z_correction_max_total_m": 0.00050,

    # Adaptive control_target. Success is always judged against the original CSV target.
    "adaptive_enabled": True,
    "adaptive_max_iterations": 999,
    "adaptive_deadband_n": 0.2,
    "adaptive_gain_default": 1.0,
    "adaptive_gain_after_reverse": 0.5,
    "adaptive_gain_slow_duration": 0.5,
    "adaptive_gain_relaxation": 0.5,
    "adaptive_relaxation_slope_threshold_nps": 0.05,
    "adaptive_max_adjust_n": 0.5,
    "adaptive_max_total_comp_n": 1.0,
    "adaptive_extra_offset_n": 0.1,

    # EXP3 resume adaptive.
    # If VALID_HOLD collection is interrupted because the force drifted out of
    # target range, keep the existing dataset buffer/baseline and re-enter the
    # target with an adjusted control_target.  Example: original=2.1N, stable
    # drifts to 1.9N -> next control target becomes 2.2N.
    "valid_hold_resume_adaptive_enabled": True,
    "adaptive_stop_compensation_enabled": True,
    "adaptive_stop_deadband_n": 0.1,
    "adaptive_stop_extra_offset_n": 0.1,
    "adaptive_stop_min_adjust_n": 0.1,
    "adaptive_stop_max_adjust_n": 0.5,
    "adaptive_stop_max_total_comp_n": 0.5,

    # High-side recovery.  This is separate from normal Mx/My release so
    # mxmy_release_enabled=False is preserved.  If force overshoots above the
    # stable band, wait briefly; if still high, apply a very small micro-release
    # and re-acquire target/stable with the same baseline/buffer.
    "valid_hold_high_recovery_enabled": True,
    "adaptive_high_enabled": True,
    "adaptive_high_adjust_n": 0.1,
    "adaptive_high_min_adjust_n": 0.1,
    "adaptive_high_max_adjust_n": 0.5,
    "adaptive_high_max_total_comp_n": 0.5,
    "valid_hold_high_wait_s": 0.5,
    "high_recovery_micro_release_enabled": True,
    # Continuous high-side release: launch a release trajectory large enough for
    # MoveIt/controller resolution, monitor force, and cancel when force returns
    # inside the stable band.  Do not use tiny single-shot 0.02mm moves here.
    "high_recovery_release_duration_s": 1.5,
    "high_recovery_release_timeout_s": 5.0,
    "high_recovery_edge_hinge_command_length_m": 0.00030,
    "high_recovery_linear_distance_m": 0.00050,
    "high_recovery_waypoint_count": 12,
    "high_recovery_stop_eps_n": 0.0,
    "high_recovery_settle_s": 0.2,
    "high_recovery_micro_release_max_count": 5,

    # Recovery / baseline.
    "sensor_recovery_enabled": True,
    "sensor_recovery_min_wait_s": 5.0,
    "sensor_recovery_use_hall_stability": False,

    # Gravity compensation is intentionally optional/OFF for Gen2 initial build.
    "gravity_compensation_enabled": False,
}

def safe_filename(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in text)


def is_0p01_increment(value: Decimal) -> bool:
    return (value * Decimal("100")) == (value * Decimal("100")).to_integral_value()


def linear_motion(dx=0.0, dy=0.0, dz=1.0, return_home_duration_s=5.0) -> Dict[str, Any]:
    return {
        "motion_mode": "linear",
        "press_vector": {"dx": dx, "dy": dy, "dz": dz},
        "return_home_duration_s": return_home_duration_s,
    }


def rotation_motion(axis: str, sign: float, reference="base", waypoint_count=12, return_home_duration_s=5.0) -> Dict[str, Any]:
    return {
        "motion_mode": "rotation",
        "rotation_axis": axis,
        "rotation_sign": sign,
        "rotation_reference": reference,
        "rotation_waypoint_count": waypoint_count,
        "return_home_duration_s": return_home_duration_s,
    }


def make_base_scenario(
    name: str,
    axis: str,
    repeat_count: int,
    collection_mode: str,
    s_name: str,
    motion: Dict[str, Any],
    targets_n: List[float],
    hard_force_limit_n: float,
    baseline_s: float,
    inter_trial_wait_s: float = 2.0,
    control_overrides: Dict[str, Any] | None = None,
    logging_overrides: Dict[str, Any] | None = None,
    safety_overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    control = deepcopy(COMMON_CONTROL)
    if control_overrides:
        control.update(control_overrides)

    safety = deepcopy(COMMON_SAFETY)
    safety["hard_force_limit_n"] = hard_force_limit_n
    if safety_overrides:
        safety.update(safety_overrides)

    logging_cfg = deepcopy(COMMON_LOGGING)
    if logging_overrides:
        logging_cfg.update(logging_overrides)

    return {
        "name": name,
        "axis": axis,
        "repeat_count": repeat_count,
        "inter_trial_wait_s": inter_trial_wait_s,
        "collection_mode": collection_mode,
        "s_name": s_name,
        "home_pose_file": f"home_pose_{safe_filename(name)}.json",
        "baseline": {"duration_s": baseline_s},
        "force_steps": {"enabled": bool(targets_n), "targets_n": list(targets_n)},
        "motion": deepcopy(motion),
        "control": control,
        "safety": safety,
        "logging": logging_cfg,
    }


def build_config_from_scenario(
    scenario_cfg: Dict[str, Any],
    loadcell_port: str,
    mre_port: str,
    loadcell_baud: int,
    mre_baud: int,
) -> ProbeConfig:
    logging_cfg = scenario_cfg.get("logging", {})
    safety_cfg = scenario_cfg.get("safety", {})
    control_cfg = scenario_cfg.get("control", {})
    motion_cfg = scenario_cfg.get("motion", {})

    return ProbeConfig(
        repeat_count=int(scenario_cfg.get("repeat_count", 1)),
        inter_trial_wait=float(scenario_cfg.get("inter_trial_wait_s", 2.0)),
        move_home_at_trial_start=bool(scenario_cfg.get("move_home_at_trial_start", True)),
        move_home_before_first_trial=bool(scenario_cfg.get("move_home_before_first_trial", True)),
        use_home_pose_file=True,
        home_pose_file=scenario_cfg.get("home_pose_file", f"home_pose_{safe_filename(str(scenario_cfg.get('name', 'scenario')))}.json"),
        save_home_pose_if_missing=True,
        overwrite_home_pose_on_start=False,
        serial_sensors={
            "usb0": {
                "port": loadcell_port,
                "baud": loadcell_baud,
                "parse_mode": "loadcell",
                "columns": ["force"],
                "buffer_size": int(control_cfg.get("sensor_ring_buffer_size", 5000)),
                # Keep this loose enough for high-force tests but reject obvious glitches.
                "max_abs_value": float(control_cfg.get("loadcell_max_abs_value_n", 100.0)),
                "max_jump": float(control_cfg.get("loadcell_max_jump_n", 50.0)),
            },
            "usb1": {
                "port": mre_port,
                "baud": mre_baud,
                "parse_mode": "csv_all",
                "columns": [
                    "ch0", "ch1", "ch2", "ch3",
                    "ch4", "ch5", "ch6", "ch7",
                    "ch8", "ch9", "ch10", "ch11",
                ],
                "buffer_size": int(control_cfg.get("sensor_ring_buffer_size", 5000)),
            },
        },
        base_frame="base",
        ee_link="tool0",
        move_group="ur_manipulator",
        max_step=0.001,
        min_fraction=0.9,
        vel_scale=0.1,
        acc_scale=0.1,
        csv_log_dt=float(logging_cfg.get("csv_log_dt_s", 0.01)),
        spin_dt=0.002,
        print_dt=0.2,
        safety_stop_enabled=True,
        safety_force_limit=float(safety_cfg.get("hard_force_limit_n", 35.0)),
        safety_trigger_sensor=str(control_cfg.get("trigger_sensor", "usb0")),
        safety_trigger_index=int(control_cfg.get("trigger_index", 0)),
        safety_use_abs_force=bool(safety_cfg.get("use_abs_force", True)),
        default_trigger_sensor=str(control_cfg.get("trigger_sensor", "usb0")),
        default_trigger_index=int(control_cfg.get("trigger_index", 0)),
        use_abs_force=bool(control_cfg.get("use_abs_force", True)),
        rotate_about_tcp_tip=bool(motion_cfg.get("rotate_about_tcp_tip", True)),
        tcp_offset_x=float(motion_cfg.get("tcp_offset_x", 0.000)),
        tcp_offset_y=float(motion_cfg.get("tcp_offset_y", 0.000)),
        tcp_offset_z=float(motion_cfg.get("tcp_offset_z", 0.038)),
        log_dir="logs",
    )


def read_and_validate_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Scenario CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError("Scenario CSV has no rows")

    first = rows[0]
    fixed_cols = ["pose_name", "axis", "direction", "motion_type", "motion_axis", "motion_sign"]
    for i, row in enumerate(rows, start=1):
        for col in REQUIRED_COLUMNS:
            if row.get(col, "").strip() == "":
                raise ValueError(f"row {i}: empty column: {col}")
        step_id = int(row["step_id"])
        if step_id != i:
            raise ValueError(f"row {i}: step_id must be sequential from 1, got {step_id}")
        for col in fixed_cols:
            if row[col].strip() != first[col].strip():
                raise ValueError(f"row {i}: {col} must be same within one scenario CSV")
        axis = row["axis"].strip()
        if axis not in ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]:
            raise ValueError(f"row {i}: invalid axis: {axis}")
        direction = row["direction"].strip()
        if direction not in ["+", "-", "0"]:
            raise ValueError(f"row {i}: invalid direction: {direction}")
        motion_type = row["motion_type"].strip().lower()
        motion_axis = row["motion_axis"].strip().upper()
        motion_sign = row["motion_sign"].strip()
        if motion_type not in ["linear", "rotation"]:
            raise ValueError(f"row {i}: invalid motion_type: {motion_type}")
        if motion_type == "linear" and motion_axis not in ["X", "Y", "Z"]:
            raise ValueError(f"row {i}: linear motion_axis must be X/Y/Z")
        if motion_type == "rotation" and motion_axis not in ["RX", "RY", "RZ"]:
            raise ValueError(f"row {i}: rotation motion_axis must be RX/RY/RZ")
        if motion_sign not in ["+", "-"]:
            raise ValueError(f"row {i}: motion_sign must be + or -")
        target = Decimal(row["target_loadcell_n"].strip())
        if not is_0p01_increment(target):
            raise ValueError(f"row {i}: target_loadcell_n must be 0.01 N increments, got {target}")
        if target <= 0:
            raise ValueError(f"row {i}: target_loadcell_n must be positive")
        if target > Decimal("30.0"):
            raise ValueError(f"row {i}: target_loadcell_n must be <= 30.0 N")
        if float(row["hold_time_s"]) <= 0 or float(row["pre_wait_s"]) <= 0:
            raise ValueError(f"row {i}: hold_time_s and pre_wait_s must be positive")
    return rows


def build_scenario_from_csv(csv_path: Path, rows: List[Dict[str, str]], repeat_count: int, collection_mode: str) -> Dict[str, Any]:
    first = rows[0]
    scenario_name = csv_path.stem
    pose_name = first["pose_name"].strip()
    axis = first["axis"].strip()
    direction = first["direction"].strip()
    axis_label = axis if direction in ["0", ""] else f"{direction}{axis}"
    targets = [float(row["target_loadcell_n"]) for row in rows]
    pre_wait_s = float(first["pre_wait_s"])
    hold_time_s = float(first["hold_time_s"])

    motion_type = first["motion_type"].strip().lower()
    motion_axis = first["motion_axis"].strip().upper()
    motion_sign = 1.0 if first["motion_sign"].strip() == "+" else -1.0

    if motion_type == "linear":
        vec = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[motion_axis]
        motion = linear_motion(vec[0] * motion_sign, vec[1] * motion_sign, vec[2] * motion_sign)
    else:
        rot_axis = motion_axis[-1].lower()
        motion = rotation_motion(rot_axis, motion_sign, reference="base")

    control = deepcopy(COMMON_CONTROL)

    control["valid_hold_time_s"] = hold_time_s
    control["stable_observe_time_s"] = hold_time_s

    # Control profile imported from full_project12:
    # - Fz/Fx/Fy/Mz start directly from their home/setup pose.
    # - Mx/My keep pre-contact before edge-hinge arc control.
    if axis == "Fz":
        control["pre_contact_enabled"] = False

        # Fz는 exact/display ratio 안 쓰고 relaxed avg/span/slope로만 판단
        control["fz_exact_display_upto_n"] = 0.0
        control["display_tolerance_stable_enabled"] = False
        control["mxmy_display_tolerance_stable_enabled"] = False
        control["exact_display_required_ratio"] = 0.0
        control["mxmy_exact_display_required_ratio"] = 0.0

        # Fz 전 구간 target ±1N 허용
        control["target_tolerance_n"] = 1.0
        control["stable_tolerance_rules_by_force"] = [
            {"min_force_n": 0.0, "tolerance_n": 1.0},
        ]

        # span/slope도 같이 완화해야 함
        control["stable_span_limit_n"] = 2.0
        control["valid_hold_span_tolerance_n"] = 2.0
        control["stable_span_rules_by_force"] = [
            {"min_force_n": 0.0, "span_limit_n": 2.0},
        ]

        # slope 때문에 계속 실패하면 그냥 Fz에서는 거의 무시
        control["stable_slope_limit_nps"] = 999.0
        control["stable_slope_rules_by_force"] = [
            {"min_force_n": 0.0, "slope_limit_nps": 999.0},
        ]

        # Fz에서는 recovery/release/adaptive high 끄기
        control["valid_hold_high_recovery_enabled"] = False
        control["adaptive_high_enabled"] = False
        control["high_recovery_micro_release_enabled"] = False

        # Fz release 금지 쪽 수정은 유지

        # Fz에서는 recovery/release/adaptive high 끄기
        control["valid_hold_high_recovery_enabled"] = False
        control["adaptive_high_enabled"] = False
        control["high_recovery_micro_release_enabled"] = False


    if axis in ["Fx", "Fy"]:
        control["pre_contact_enabled"] = False
    if axis in ["Mx", "My"]:
        control["pre_contact_enabled"] = True
        control["adaptive_extra_offset_n"] = 0.0
        if axis_label in EDGE_HINGE_EDGE_SIGN_BY_AXIS_LABEL:
            control["edge_hinge_edge_sign"] = EDGE_HINGE_EDGE_SIGN_BY_AXIS_LABEL[axis_label]
    if axis == "Mz":
        control["pre_contact_enabled"] = False

        # Mz는 로드셀 값이 작아서 넓게 허용
        control["display_tolerance_stable_enabled"] = True
        control["display_tolerance_n"] = 0.1

        control["mxmy_display_tolerance_stable_enabled"] = True
        control["mxmy_display_tolerance_n"] = 0.1

        # window/ratio 완화
        control["stable_window_samples"] = 30
        control["valid_hold_avg_samples"] = 30
        control["display_tolerance_window_samples"] = 30
        control["mxmy_display_window_samples"] = 30

        control["display_tolerance_required_ratio"] = 0.90
        control["mxmy_display_required_ratio"] = 0.90

        # exact 사용 안 함
        control["exact_display_required_ratio"] = 0.0
        control["mxmy_exact_display_required_ratio"] = 0.0

        # Mz는 adaptive/recovery 끄기
        control["adaptive_enabled"] = False
        control["adaptive_stop_compensation_enabled"] = False
        control["valid_hold_resume_adaptive_enabled"] = False

        control["valid_hold_high_recovery_enabled"] = False
        control["adaptive_high_enabled"] = False
        control["high_recovery_micro_release_enabled"] = False

        # 저하중이라 stop lead 끔
        control["stop_lead_n"] = 0.0
        control["stop_lead_disable_below_n"] = 999.0

        # 수집 여유
        control["valid_hold_latch_timeout_s"] = 60.0
        control["valid_hold_max_collect_s"] = 60.0
        control["valid_hold_max_resume_count"] = 50

    safety = deepcopy(COMMON_SAFETY)
    safety["hard_force_limit_n"] = min(40.0, max(targets) + 5.0)

    cfg = make_base_scenario(
        name=f"exp2_gen2_{safe_filename(scenario_name)}",
        axis=axis_label,
        repeat_count=repeat_count,
        collection_mode=collection_mode,
        s_name=scenario_name,
        motion=motion,
        targets_n=targets,
        hard_force_limit_n=safety["hard_force_limit_n"],
        baseline_s=pre_wait_s,
        inter_trial_wait_s=2.0,
        control_overrides=control,
        logging_overrides=deepcopy(COMMON_LOGGING),
        safety_overrides=safety,
    )
    cfg["pose_name"] = pose_name
    cfg["home_pose_file"] = f"config/home_poses/home_pose_{safe_filename(pose_name)}.json"
    cfg["move_home_at_trial_start"] = True
    cfg["move_home_before_first_trial"] = True
    return cfg


def print_banner(scenario_cfg: Dict[str, Any], csv_path: Path):
    print("\n[MRE-Skin EXP2 Gen2 v0.3 Runner]")
    print(f"Scenario CSV     : {csv_path}")
    print(f"Scenario name    : {scenario_cfg.get('name')}")
    print(f"Pose name        : {scenario_cfg.get('pose_name')}")
    print(f"Home pose file   : {scenario_cfg.get('home_pose_file')}")
    print(f"Axis             : {scenario_cfg.get('axis')}")
    print(f"Motion           : {scenario_cfg.get('motion')}")
    print(f"Targets          : {scenario_cfg.get('force_steps', {}).get('targets_n')}")
    print(f"Repeat count     : {scenario_cfg.get('repeat_count')}")
    print(f"Collection mode  : {scenario_cfg.get('collection_mode')}")
    print("Gravity LUT      : OFF by design in Gen2 initial build")
    print("")


def main():
    parser = argparse.ArgumentParser(description="Run one EXP2 Gen2 scenario CSV")
    parser.add_argument("--scenario", required=True, help="e.g. scenarios/test/Fz_once_0p1N.csv")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--collection-mode", default="verified", choices=["verified", "all"])
    parser.add_argument("--loadcell-port", default="/dev/ttyUSB0")
    parser.add_argument("--mre-port", default="/dev/ttyUSB2")
    parser.add_argument("--loadcell-baud", type=int, default=115200)
    parser.add_argument("--mre-baud", type=int, default=460800)
    parser.add_argument("--no-confirm", action="store_true")
    parser.add_argument("--no-mre", action="store_true", help="USB1/MRE 없이 로드셀+로봇 동작만 테스트합니다. Hall 컬럼은 빈칸으로 저장됩니다.")
    args = parser.parse_args()

    csv_path = Path(args.scenario)
    rows = read_and_validate_csv(csv_path)
    scenario_cfg = build_scenario_from_csv(csv_path, rows, repeat_count=args.repeat, collection_mode=args.collection_mode)

    if args.no_mre:
        print("[WARN] --no-mre enabled: USB1/MRE 센서를 열지 않습니다.")
        scenario_cfg.setdefault("safety", {})["require_usb1_fresh"] = False
        scenario_cfg.setdefault("safety", {})["enforce_snapshot_sync_safety"] = False
        scenario_cfg.setdefault("logging", {})["require_complete_snapshot"] = False
        scenario_cfg.setdefault("logging", {})["snapshot_sync_max_dt_s"] = 0.0

    print_banner(scenario_cfg, csv_path)

    if not args.no_confirm:
        input("Preview 확인 후 Enter를 누르면 초기화/실행을 시작합니다. Ctrl+C로 취소: ")

    config = build_config_from_scenario(
        scenario_cfg,
        loadcell_port=args.loadcell_port,
        mre_port=args.mre_port,
        loadcell_baud=args.loadcell_baud,
        mre_baud=args.mre_baud,
    )
    if args.no_mre:
        config.serial_sensors.pop("usb1", None)
    config.validate()

    rclpy.init()
    robot = None
    sensors = None
    try:
        robot = MoveItRobot(config)
        sensors = MultiSensorReader(sensor_configs=config.serial_sensors)
        logger = VerifiedCsvLogger(config=config, scenario_cfg=scenario_cfg)
        experiment = StepForceExperiment(
            config=config,
            robot=robot,
            sensors=sensors,
            logger=logger,
            scenario_cfg=scenario_cfg,
        )
        if experiment.prepare():
            experiment.run()
        else:
            print("[ERROR] 실험 준비 실패")
    finally:
        if sensors is not None:
            sensors.stop()
        if robot is not None:
            robot.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
