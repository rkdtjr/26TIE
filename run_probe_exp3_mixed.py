#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRE-Skin EXP3 Mixed Schedule Runner based on v0.6.5.

Purpose:
- Keep v0.6.5 stable/tolerance/window/min500-latched behavior.
- Mix axis/target steps from multiple scenario CSV files.
- For every mixed step:
    HOME -> BASELINE 5s -> target force -> VALID_HOLD 500 rows -> HOME
- Repeat the whole mixed schedule N times.

Example:
    python3 run_probe_exp3_mixed.py \
      --scenario-dir scenarios/exp2 \
      --repeat 3 \
      --seed 42 \
      --no-confirm

Specific scenario files:
    python3 run_probe_exp3_mixed.py \
      --scenarios scenarios/exp2/Fz.csv scenarios/exp2/Mx_pos.csv scenarios/exp2/My_neg.csv \
      --repeat 2 --seed 7
"""

import argparse
import csv
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import rclpy

from probe_app.config import ProbeConfig
from probe_app.loadcell_reader import MultiSensorReader
from probe_app.moveit_robot import MoveItRobot
from probe_app.step_experiment import StepForceExperiment
from probe_app.verified_csv_logger import VerifiedCsvLogger

from run_probe_exp2_csv import (
    read_and_validate_csv,
    build_scenario_from_csv,
    build_config_from_scenario,
    safe_filename,
)


EXP3_SCENARIO_GROUPS = {
    # Individual scenarios
    "fz": ["Fz.csv"],
    "fx_pos": ["Fx_pos.csv"],
    "fx_neg": ["Fx_neg.csv"],
    "fy_pos": ["Fy_pos.csv"],
    "fy_neg": ["Fy_neg.csv"],
    "mx_pos": ["Mx_pos.csv"],
    "mx_neg": ["Mx_neg.csv"],
    "my_pos": ["My_pos.csv"],
    "my_neg": ["My_neg.csv"],
    "mz_pos": ["Mz_pos.csv"],
    "mz_neg": ["Mz_neg.csv"],

    # Same physical setup: run together, but output dataset is split by Axis/Step.
    "fz_mx_my": [
        "Fz.csv",
        "Mx_pos.csv",
        "Mx_neg.csv",
        "My_pos.csv",
        "My_neg.csv",
    ],

    # Different physical setups: run separately.
    "fx": ["Fx_pos.csv", "Fx_neg.csv"],
    "fy": ["Fy_pos.csv", "Fy_neg.csv"],
    "mx": ["Mx_pos.csv", "Mx_neg.csv"],
    "my": ["My_pos.csv", "My_neg.csv"],
    "mz": ["Mz_pos.csv", "Mz_neg.csv"],

    # Convenience only; use with care because physical setups differ.
    "all": [
        "Fz.csv",
        "Fx_pos.csv", "Fx_neg.csv",
        "Fy_pos.csv", "Fy_neg.csv",
        "Mx_pos.csv", "Mx_neg.csv",
        "My_pos.csv", "My_neg.csv",
        "Mz_pos.csv", "Mz_neg.csv",
    ],
}


def collect_scenario_paths(args) -> List[Path]:
    paths: List[Path] = []
    scenario_dir = Path(args.scenario_dir) if args.scenario_dir else Path("scenarios/exp2")

    if args.group:
        for group_name in args.group:
            if group_name not in EXP3_SCENARIO_GROUPS:
                valid = ", ".join(sorted(EXP3_SCENARIO_GROUPS))
                raise ValueError(f"Unknown --group {group_name!r}. Valid groups: {valid}")
            paths.extend(scenario_dir / filename for filename in EXP3_SCENARIO_GROUPS[group_name])

    if args.scenarios:
        paths.extend(Path(p) for p in args.scenarios)

    if args.include_dir_glob and args.scenario_dir:
        paths.extend(sorted(scenario_dir.glob(args.glob)))

    # Default: Fz+Mx+My because these share the same physical setup.
    if not paths:
        paths.extend(scenario_dir / filename for filename in EXP3_SCENARIO_GROUPS["fz_mx_my"])

    # Remove README or non-csv just in case, keep unique order.
    seen = set()
    unique: List[Path] = []
    for p in paths:
        p = p.resolve() if p.exists() else p
        if p.suffix.lower() != ".csv":
            continue
        key = str(p)
        if key not in seen:
            unique.append(p)
            seen.add(key)

    if not unique:
        raise FileNotFoundError("No scenario CSV files found for EXP3 mixed schedule.")
    return unique


def scenario_to_jobs(
    csv_path: Path,
    scenario_cfg: Dict[str, Any],
    repeat_index: int,
    baseline_s: float,
) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    axis = scenario_cfg.get("axis", "")
    targets = scenario_cfg.get("force_steps", {}).get("targets_n", []) or []

    for step_i, target in enumerate(targets, start=1):
        step_label = f"{axis}_{float(target):g}N"
        job = {
            "repeat": repeat_index,
            "source_csv": str(csv_path),
            "source_step_index": step_i,
            "pose_name": scenario_cfg.get("pose_name", ""),
            "home_pose_file": scenario_cfg.get("home_pose_file", ""),
            "axis": axis,
            "target_force_n": float(target),
            "step_label": step_label,
            "motion": deepcopy(scenario_cfg.get("motion", {})),
            "control": deepcopy(scenario_cfg.get("control", {})),
            "safety": deepcopy(scenario_cfg.get("safety", {})),
            "baseline": {"duration_s": float(baseline_s)},
        }
        jobs.append(job)

    return jobs


def build_mixed_jobs(
    scenario_paths: List[Path],
    repeat: int,
    seed: int,
    collection_mode: str,
    baseline_s: float,
) -> List[Dict[str, Any]]:
    all_jobs: List[Dict[str, Any]] = []
    loaded_scenarios: List[tuple[Path, Dict[str, Any]]] = []

    for csv_path in scenario_paths:
        rows = read_and_validate_csv(csv_path)
        scenario_cfg = build_scenario_from_csv(csv_path, rows, repeat_count=1, collection_mode=collection_mode)
        # EXP3: baseline must be 5s for every independent step.
        scenario_cfg["baseline"] = {"duration_s": float(baseline_s)}
        loaded_scenarios.append((csv_path, scenario_cfg))

    for rep in range(1, int(repeat) + 1):
        round_jobs: List[Dict[str, Any]] = []
        for csv_path, scenario_cfg in loaded_scenarios:
            round_jobs.extend(scenario_to_jobs(csv_path, scenario_cfg, repeat_index=rep, baseline_s=baseline_s))
        rng = random.Random(int(seed) + rep - 1)
        rng.shuffle(round_jobs)
        all_jobs.extend(round_jobs)

    return all_jobs


def write_schedule_csv(path: Path, jobs: List[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "JobIndex", "Repeat", "Axis", "TargetForce_N", "Step", "PoseName",
        "HomePoseFile", "SourceCSV", "SourceStepIndex",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, job in enumerate(jobs, start=1):
            writer.writerow([
                i,
                job.get("repeat", ""),
                job.get("axis", ""),
                job.get("target_force_n", ""),
                job.get("step_label", ""),
                job.get("pose_name", ""),
                job.get("home_pose_file", ""),
                job.get("source_csv", ""),
                job.get("source_step_index", ""),
            ])


def make_base_scenario_for_exp3(
    first_scenario: Dict[str, Any],
    jobs: List[Dict[str, Any]],
    baseline_s: float,
    require_complete_snapshot: bool,
) -> Dict[str, Any]:
    cfg = deepcopy(first_scenario)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cfg["name"] = f"exp3_mixed_v065_{stamp}"
    cfg["s_name"] = "exp3_mixed"
    cfg["repeat_count"] = 1
    cfg["baseline"] = {"duration_s": float(baseline_s)}
    cfg["force_steps"] = {"enabled": False, "targets_n": []}
    cfg["exp3_total_jobs"] = len(jobs)

    # Keep v0.6.5 stable/tolerance/window values.  Only logging sync is relaxed
    # because usb0/usb1 have different rates and every step must collect rows.
    cfg.setdefault("logging", {})["require_complete_snapshot"] = bool(require_complete_snapshot)
    cfg.setdefault("logging", {})["save_experiment_csv"] = True
    cfg.setdefault("logging", {})["dataset_csv_segments"] = ["VALID_HOLD"]
    cfg.setdefault("logging", {})["analysis_csv_segments"] = ["BASELINE", "CONTROL", "VALID_HOLD", "RETURN", "RECOVERY", "PRE_CONTACT"]
    # EXP3 learning data: additionally export per-Axis and per-Step dataset files.
    cfg.setdefault("logging", {})["exp3_split_dataset_by_axis"] = True
    # EXP3 unique-Hall mode: VALID_HOLD buffer counts only rows with a new usb1_count.
    # Therefore valid_hold_min_dataset_rows=500 means 500 different Hall samples.
    cfg.setdefault("logging", {})["buffer_unique_by_usb1_count"] = True

    # The v0.6.5 stable window/tolerance rules are kept unchanged.  Only the
    # collection timeout is extended because usb1 was measured around 36~38 Hz,
    # so 500 unique usb1 samples require about 13 s plus margin.
    ctrl = cfg.setdefault("control", {})
    ctrl["valid_hold_max_collect_s"] = max(float(ctrl.get("valid_hold_max_collect_s", 0.0)), 30.0)
    ctrl["valid_hold_latch_timeout_s"] = max(float(ctrl.get("valid_hold_latch_timeout_s", 0.0)), 30.0)
    ctrl["valid_hold_resume_on_timeout"] = bool(ctrl.get("valid_hold_resume_on_timeout", True))
    ctrl["valid_hold_resume_on_instability_after_latch"] = bool(ctrl.get("valid_hold_resume_on_instability_after_latch", True))
    ctrl["valid_hold_regate_bad_windows_required"] = max(int(ctrl.get("valid_hold_regate_bad_windows_required", 3)), 3)
    ctrl["valid_hold_regate_mean_band_only_after_latch"] = bool(ctrl.get("valid_hold_regate_mean_band_only_after_latch", True))
    ctrl["valid_hold_max_resume_count"] = max(int(ctrl.get("valid_hold_max_resume_count", 0)), 10)
    # EXP3 adaptive-on-resume safety net.  Source scenario controls are still
    # v0.6.5, but mixed jobs must compensate control_target when a collect
    # segment drifts out of range and resumes.
    ctrl["valid_hold_resume_adaptive_enabled"] = bool(ctrl.get("valid_hold_resume_adaptive_enabled", True))
    ctrl["adaptive_stop_compensation_enabled"] = bool(ctrl.get("adaptive_stop_compensation_enabled", True))
    ctrl["adaptive_stop_deadband_n"] = float(ctrl.get("adaptive_stop_deadband_n", 0.1))
    ctrl["adaptive_stop_extra_offset_n"] = float(ctrl.get("adaptive_stop_extra_offset_n", 0.1))
    ctrl["adaptive_stop_min_adjust_n"] = float(ctrl.get("adaptive_stop_min_adjust_n", 0.1))
    ctrl["adaptive_stop_max_adjust_n"] = float(ctrl.get("adaptive_stop_max_adjust_n", 0.5))
    ctrl["adaptive_stop_max_total_comp_n"] = float(ctrl.get("adaptive_stop_max_total_comp_n", 0.5))

    # High-side recovery defaults.  This is deliberately separate from the
    # normal Mx/My release path: full reverse edge-arc remains disabled unless
    # the scenario explicitly enables it.
    ctrl["valid_hold_high_recovery_enabled"] = bool(ctrl.get("valid_hold_high_recovery_enabled", True))
    ctrl["adaptive_high_enabled"] = bool(ctrl.get("adaptive_high_enabled", True))
    ctrl["adaptive_high_adjust_n"] = float(ctrl.get("adaptive_high_adjust_n", 0.1))
    ctrl["adaptive_high_min_adjust_n"] = float(ctrl.get("adaptive_high_min_adjust_n", 0.1))
    ctrl["adaptive_high_max_adjust_n"] = float(ctrl.get("adaptive_high_max_adjust_n", 0.5))
    ctrl["adaptive_high_max_total_comp_n"] = float(ctrl.get("adaptive_high_max_total_comp_n", 0.5))
    ctrl["valid_hold_high_wait_s"] = float(ctrl.get("valid_hold_high_wait_s", 0.5))
    ctrl["high_recovery_micro_release_enabled"] = bool(ctrl.get("high_recovery_micro_release_enabled", True))
    ctrl["high_recovery_micro_release_m"] = float(ctrl.get("high_recovery_micro_release_m", 0.00002))
    ctrl["high_recovery_mxmy_z_float_enabled"] = bool(ctrl.get("high_recovery_mxmy_z_float_enabled", True))
    ctrl["high_recovery_z_release_m"] = float(ctrl.get("high_recovery_z_release_m", 0.00002))
    ctrl["high_recovery_micro_release_duration_s"] = float(ctrl.get("high_recovery_micro_release_duration_s", 0.5))
    ctrl["high_recovery_micro_release_timeout_s"] = float(ctrl.get("high_recovery_micro_release_timeout_s", 3.0))
    ctrl["high_recovery_settle_s"] = float(ctrl.get("high_recovery_settle_s", 0.2))
    ctrl["high_recovery_micro_release_max_count"] = max(int(ctrl.get("high_recovery_micro_release_max_count", 5)), 1)

    # Runner-side flag used if a job-specific home pose file is missing.
    cfg.setdefault("control", {})["exp3_allow_capture_missing_home"] = False
    return cfg


def print_preview(jobs: List[Dict[str, Any]], scenario_paths: List[Path], args):
    print("\n[MRE-Skin EXP3 Mixed Runner - based on v0.6.5]")
    print(f"Scenario files : {len(scenario_paths)}")
    for p in scenario_paths:
        print(f"  - {p}")
    print(f"Repeat         : {args.repeat}")
    print(f"Seed           : {args.seed}")
    print(f"Baseline/job   : {args.baseline_s:.1f}s")
    print(f"Total jobs     : {len(jobs)}")
    print(f"Complete snap  : {args.require_complete_snapshot}")
    print("Unique usb1    : ON for VALID_HOLD buffer")
    print("Sequence       : HOME -> BASELINE -> TARGET -> 500 unique usb1 rows -> HOME")
    print("\nFirst 20 jobs:")
    for i, job in enumerate(jobs[:20], start=1):
        print(f"  {i:03d}. rep={job['repeat']} axis={job['axis']} target={job['target_force_n']:g}N pose={job.get('pose_name','')}")
    if len(jobs) > 20:
        print(f"  ... ({len(jobs)-20} more)")
    print("")


def main():
    parser = argparse.ArgumentParser(description="Run EXP3 mixed schedule using v0.6.5 control/stable policy")
    parser.add_argument("--scenarios", nargs="*", help="Scenario CSV files to mix")
    parser.add_argument("--group", nargs="*", choices=sorted(EXP3_SCENARIO_GROUPS.keys()),
                        help="Predefined scenario group(s), e.g. fz_mx_my, mx_pos, my_neg, fx, fy, mz, all")
    parser.add_argument("--scenario-dir", default="scenarios/exp2", help="Directory containing scenario CSVs")
    parser.add_argument("--glob", default="*.csv", help="Glob pattern for --scenario-dir")
    parser.add_argument("--include-dir-glob", action="store_true",
                        help="Also include --glob files from --scenario-dir. Default is not to include every file.")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat whole mixed schedule N times")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument("--baseline-s", type=float, default=5.0, help="Baseline duration before every job")
    parser.add_argument("--collection-mode", default="verified", choices=["verified", "all"])
    parser.add_argument("--loadcell-port", default="/dev/ttyUSB0")
    parser.add_argument("--mre-port", default="/dev/ttyUSB2")
    parser.add_argument("--loadcell-baud", type=int, default=115200)
    parser.add_argument("--mre-baud", type=int, default=460800)
    parser.add_argument("--no-confirm", action="store_true")
    parser.add_argument("--continue-on-fail", action="store_true", help="Continue mixed schedule when one job fails")
    parser.add_argument("--allow-capture-missing-home", action="store_true", help="Allow current pose capture if job home file is missing")
    parser.add_argument("--require-complete-snapshot", action="store_true", help="Keep strict complete snapshot logging. Default is False for EXP3.")
    parser.add_argument("--no-mre", action="store_true", help="USB1/MRE 없이 로드셀+로봇만 테스트")
    args = parser.parse_args()

    scenario_paths = collect_scenario_paths(args)
    jobs = build_mixed_jobs(
        scenario_paths=scenario_paths,
        repeat=args.repeat,
        seed=args.seed,
        collection_mode=args.collection_mode,
        baseline_s=args.baseline_s,
    )

    if not jobs:
        raise RuntimeError("EXP3 job list is empty")

    # Load first scenario as a base for config/logger construction.
    first_rows = read_and_validate_csv(scenario_paths[0])
    first_scenario = build_scenario_from_csv(scenario_paths[0], first_rows, repeat_count=1, collection_mode=args.collection_mode)
    base_scenario = make_base_scenario_for_exp3(
        first_scenario=first_scenario,
        jobs=jobs,
        baseline_s=args.baseline_s,
        require_complete_snapshot=args.require_complete_snapshot,
    )
    if args.allow_capture_missing_home:
        base_scenario.setdefault("control", {})["exp3_allow_capture_missing_home"] = True

    if args.no_mre:
        print("[WARN] --no-mre enabled: USB1/MRE 센서를 열지 않습니다.")
        base_scenario.setdefault("safety", {})["require_usb1_fresh"] = False
        base_scenario.setdefault("safety", {})["enforce_snapshot_sync_safety"] = False
        base_scenario.setdefault("logging", {})["require_complete_snapshot"] = False
        base_scenario.setdefault("logging", {})["snapshot_sync_max_dt_s"] = 0.0

    print_preview(jobs, scenario_paths, args)
    if not args.no_confirm:
        input("Preview 확인 후 Enter를 누르면 EXP3 mixed schedule을 시작합니다. Ctrl+C로 취소: ")

    config = build_config_from_scenario(
        base_scenario,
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
        logger = VerifiedCsvLogger(config=config, scenario_cfg=base_scenario)
        experiment = StepForceExperiment(
            config=config,
            robot=robot,
            sensors=sensors,
            logger=logger,
            scenario_cfg=base_scenario,
        )
        if experiment.prepare():
            schedule_path = Path(config.log_dir) / f"EXP3_schedule_{safe_filename(base_scenario['name'])}.csv"
            write_schedule_csv(schedule_path, jobs)
            print(f"[EXP3] mixed schedule saved: {schedule_path}")
            experiment.run_exp3_mixed_jobs(jobs, continue_on_fail=args.continue_on_fail)
        else:
            print("[ERROR] EXP3 준비 실패")
    finally:
        if sensors is not None:
            sensors.stop()
        if robot is not None:
            robot.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
