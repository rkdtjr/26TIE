# -*- coding: utf-8 -*-
"""
MRE-Skin EXP2 Gen2 Step Experiment v0.4
--------------------------------------
Core design:
- Launch & Catch: send a sufficiently large, slow async trajectory; stop in the middle
  by publishing current joint hold + MoveIt cancel when force condition is reached.
- Sensor ring buffer: stable windows use unique loadcell samples, not CSV rows.
- Mx/My: arc-tangent motion, reverse arc for release/overshoot.
- Adaptive: updates only the temporary control_target; success is always original CSV target.
- v0.5: Mx/My automatic release can be disabled; optional display-tolerance stable policy.
- Gravity LUT is intentionally not included in Gen2 initial implementation.
"""

import os
import json
import time
import copy
import math
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Pose

from probe_app.config import ProbeConfig
from probe_app.loadcell_reader import MultiSensorReader, SensorSample
from probe_app.moveit_robot import MoveItRobot
from probe_app.verified_csv_logger import VerifiedCsvLogger


@dataclass
class StableResult:
    ok: bool
    mean: float
    span: float
    slope: float
    sample_count: int
    reason: str = ""


class StepForceExperiment:
    """Gen2 experiment state machine."""

    def __init__(
        self,
        config: ProbeConfig,
        robot: MoveItRobot,
        sensors: MultiSensorReader,
        logger: VerifiedCsvLogger,
        scenario_cfg: Dict[str, Any],
    ):
        self.config = config
        self.robot = robot
        self.sensors = sensors
        self.logger = logger
        self.scenario_cfg = scenario_cfg

        self.scenario_name = scenario_cfg.get("name", "scenario")
        self.axis = scenario_cfg.get("axis", "")
        self.collection_mode = scenario_cfg.get("collection_mode", "verified").lower()
        if self.collection_mode not in ["all", "verified"]:
            raise ValueError("collection_mode은 'all' 또는 'verified'여야 합니다.")

        self.home_pose: Optional[Pose] = None
        self.current_trial = 0
        self.trial_start_time: Optional[float] = None
        self.abort_requested = False
        self.abort_reason = ""
        self.return_home_in_progress = False
        self.return_home_interrupted = False

        self.pre_contact_force: Optional[float] = None
        self.z_correction_offset_m = 0.0
        self.current_control_target: Optional[float] = None
        self.current_duration_s = 0.0
        self.last_motion_direction = "none"  # press/release
        self.last_stable_result: Optional[StableResult] = None

    # ========================================================
    # config helpers
    # ========================================================

    def trial_time(self) -> float:
        if self.trial_start_time is None:
            return 0.0
        return time.time() - self.trial_start_time

    def control_cfg(self) -> Dict[str, Any]:
        return self.scenario_cfg.get("control", {})

    def cfg_bool(self, key: str, default: bool = False) -> bool:
        """Read a boolean-like value from scenario_cfg["control"].

        This avoids the common Python pitfall where bool("False") is True.
        Accepted true strings: 1/true/yes/on/y.
        Accepted false strings: 0/false/no/off/n/none/empty.
        """
        value = self.control_cfg().get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ["1", "true", "yes", "on", "y"]:
                return True
            if normalized in ["0", "false", "no", "off", "n", "none", ""]:
                return False
        return bool(value)

    def safety_cfg(self) -> Dict[str, Any]:
        return self.scenario_cfg.get("safety", {})

    def logging_cfg(self) -> Dict[str, Any]:
        return self.scenario_cfg.get("logging", {})

    def motion_cfg(self) -> Dict[str, Any]:
        return self.scenario_cfg.get("motion", {})

    def baseline_cfg(self) -> Dict[str, Any]:
        return self.scenario_cfg.get("baseline", {})

    def capture_mode_for_control(self) -> str:
        if self.collection_mode == "all":
            return "commit"
        if bool(self.logging_cfg().get("commit_control_rows", True)):
            return "commit"
        return "off"

    def set_phase_context(
        self,
        segment: str,
        phase: str,
        action: str,
        step_label: str = "",
        target_force_n: Optional[float] = None,
        display_force_n: Optional[float] = None,
        capture_mode: Optional[str] = None,
    ):
        if capture_mode is None:
            capture_mode = self.capture_mode_for_control()
        self.logger.set_context(
            capture_mode=capture_mode,
            segment=segment,
            phase=phase,
            action=action,
            step_label=step_label,
            target_force_n=target_force_n,
            display_force_n=display_force_n,
        )

    # ========================================================
    # home pose
    # ========================================================

    def pose_to_dict(self, pose: Pose) -> Dict[str, Any]:
        return {
            "frame_id": self.config.base_frame,
            "ee_link": self.config.ee_link,
            "position": {
                "x": pose.position.x,
                "y": pose.position.y,
                "z": pose.position.z,
            },
            "orientation": {
                "x": pose.orientation.x,
                "y": pose.orientation.y,
                "z": pose.orientation.z,
                "w": pose.orientation.w,
            },
        }

    def dict_to_pose(self, data: Dict[str, Any]) -> Pose:
        pose = Pose()
        pose.position.x = float(data["position"]["x"])
        pose.position.y = float(data["position"]["y"])
        pose.position.z = float(data["position"]["z"])
        pose.orientation.x = float(data["orientation"]["x"])
        pose.orientation.y = float(data["orientation"]["y"])
        pose.orientation.z = float(data["orientation"]["z"])
        pose.orientation.w = float(data["orientation"]["w"])
        return pose

    def load_scenario_home_pose(self) -> bool:
        data = self.scenario_cfg.get("home_pose")
        if not data:
            return False
        try:
            self.home_pose = copy.deepcopy(self.dict_to_pose(data))
            print("[HOME] scenario home_pose 사용")
            return True
        except Exception as e:
            print(f"[WARN] scenario home_pose 파싱 실패: {e}")
            return False

    def load_home_pose_from_file(self) -> bool:
        path = self.config.home_pose_file
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.home_pose = copy.deepcopy(self.dict_to_pose(data))
            print(f"[HOME] home pose 파일 로드: {path}")
            return True
        except Exception as e:
            print(f"[WARN] home pose 로드 실패: {e}")
            return False

    def save_home_pose_to_file(self) -> bool:
        if self.home_pose is None:
            return False
        path = self.config.home_pose_file
        try:
            dirname = os.path.dirname(path)
            if dirname:
                os.makedirs(dirname, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.pose_to_dict(self.home_pose), f, indent=2)
            print(f"[HOME] home pose 파일 저장: {path}")
            return True
        except Exception as e:
            print(f"[WARN] home pose 저장 실패: {e}")
            return False

    def capture_home_pose(self) -> bool:
        if self.home_pose is not None:
            return True
        if self.load_scenario_home_pose():
            return True
        if self.config.use_home_pose_file and not self.config.overwrite_home_pose_on_start:
            if self.load_home_pose_from_file():
                return True
        print("[HOME] 현재 로봇 pose를 home pose로 저장합니다.")
        pose = self.robot.get_current_pose()
        if pose is None:
            print("[ERROR] home pose 읽기 실패")
            return False
        self.home_pose = copy.deepcopy(pose)
        if self.config.use_home_pose_file:
            if (
                self.config.save_home_pose_if_missing
                or self.config.overwrite_home_pose_on_start
                or not os.path.exists(self.config.home_pose_file)
            ):
                self.save_home_pose_to_file()
        return True

    # ========================================================
    # preview / prepare
    # ========================================================

    def print_preview(self):
        ctrl = self.control_cfg()
        safety = self.safety_cfg()
        print("\n[MRE-Skin EXP2 Gen2 Preview]")
        print(f"Scenario        : {self.scenario_name}")
        print(f"Axis            : {self.axis}")
        print(f"Collection mode : {self.collection_mode}")
        print(f"Baseline        : {self.baseline_cfg().get('duration_s', 5.0)} s")
        print(f"Targets         : {self.scenario_cfg.get('force_steps', {}).get('targets_n')}")
        print(f"Motion mode     : {self.motion_cfg().get('motion_mode', 'linear')}")
        print(f"Gen2 mode       : launch_and_catch={ctrl.get('launch_and_catch_enabled', True)}")
        print(
            f"Stable tolerance: display_tol_enabled={self.cfg_bool('display_tolerance_stable_enabled', False)}, "
            f"tol={float(ctrl.get('display_tolerance_n', 0.1)):.3f}N, "
            f"ratio={float(ctrl.get('display_tolerance_required_ratio', ctrl.get('exact_display_required_ratio', 0.90))):.2f}"
        )
        if self.is_mx_my():
            print(
                f"Mx/My release   : enabled={self.cfg_bool('mxmy_release_enabled', False)}, "
                f"if_too_high={self.cfg_bool('mxmy_release_if_too_high_enabled', False)}, "
                f"margin={float(ctrl.get('mxmy_release_allow_above_margin_n', 0.5)):.3f}N"
            )
            print(
                f"Mx/My stable    : display_tol_enabled={self.cfg_bool('mxmy_display_tolerance_stable_enabled', False)}, "
                f"tol={float(ctrl.get('mxmy_display_tolerance_n', 0.1)):.3f}N, "
                f"ratio={float(ctrl.get('mxmy_display_required_ratio', ctrl.get('exact_display_required_ratio', 0.90))):.2f}"
            )
        print(f"v0.4 catch      : hit_eps={ctrl.get('target_hit_eps_n', 0.0)}N, "
              f"smooth_N={ctrl.get('control_smoothing_samples', 5)}, "
              f"fz_guard={ctrl.get('fz_coupling_guard_enabled', True)}")
        span_rules = ctrl.get('stable_span_rules_by_force')
        if span_rules:
            span_text = ", ".join(
                f">={float(r.get('min_force_n', 0.0)):g}N:{float(r.get('span_limit_n', ctrl.get('stable_span_limit_n', 0.3))):.1f}N"
                for r in span_rules
            )
        else:
            span_text = f"{ctrl.get('stable_span_limit_n', 0.4)}N"
        print(f"Stable          : unique N={ctrl.get('stable_window_samples', 30)}, "
              f"tol=±{ctrl.get('target_tolerance_n', 0.2)}N, "
              f"span≤{span_text}")
        print(f"Hard limit      : {safety.get('hard_force_limit_n')} N")
        if self.is_mx_my():
            print(f"Arc radius      : {ctrl.get('arc_radius_m', 0.005)*1000:.2f} mm")
            print(f"TCP offset      : x={self.config.tcp_offset_x:.4f}, y={self.config.tcp_offset_y:.4f}, z={self.config.tcp_offset_z:.4f} m")
        print("")

    def prepare(self) -> bool:
        self.print_preview()
        self.robot.spin_for_tf_init(seconds=3.0)
        self.robot.switch_controllers()
        if not self.robot.wait_for_moveit():
            return False
        if not self.capture_home_pose():
            return False
        self.logger.start_background(
            sensors=self.sensors,
            trial_time_fn=self.trial_time,
            current_trial_fn=lambda: self.current_trial,
        )
        return True

    # ========================================================
    # sensor helpers
    # ========================================================

    def trigger_sensor(self) -> str:
        return str(self.control_cfg().get("trigger_sensor", "usb0"))

    def trigger_index(self) -> int:
        return int(self.control_cfg().get("trigger_index", 0))

    def display_force_from_value(self, raw: float) -> float:
        return self.logger.to_display_force(raw)

    def recent_force_samples(self, n: int) -> List[SensorSample]:
        return self.sensors.get_recent_unique(self.trigger_sensor(), int(n))

    def latest_snapshot(self) -> Dict[str, SensorSample]:
        return self.sensors.get_snapshot()

    def latest_display_force(self) -> Optional[float]:
        snapshot = self.latest_snapshot()
        return self.logger.display_force_from_snapshot(snapshot)

    def smoothed_display_force(self, n: Optional[int] = None) -> Optional[float]:
        ctrl = self.control_cfg()
        if n is None:
            n = int(ctrl.get("control_smoothing_samples", 5))
        samples = self.recent_force_samples(n)
        values = [s.value for s in samples if s.values]
        if not values:
            return self.latest_display_force()
        avg = sum(values) / len(values)
        return self.display_force_from_value(avg)

    def wait_for_fresh_sensor_snapshot(self, reason: str = "") -> Optional[Dict[str, SensorSample]]:
        timeout = float(self.control_cfg().get("fresh_sample_timeout_s", 1.0))
        start = time.time()
        initial = self.latest_snapshot()
        prev_counts = {name: sample.count for name, sample in initial.items()}
        while rclpy.ok() and time.time() - start <= timeout:
            rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
            snapshot = self.latest_snapshot()
            if not snapshot:
                time.sleep(0.002)
                continue
            fresh = False
            for name, sample in snapshot.items():
                if sample.count > prev_counts.get(name, -1):
                    fresh = True
                    break
            if fresh:
                return snapshot
            time.sleep(0.002)
        self.abort_reason = f"fresh sensor timeout: {reason}"
        return None

    # ========================================================
    # safety / stable / adaptive
    # ========================================================

    def check_safety(self, phase: str = "") -> bool:
        force = self.latest_display_force()
        if force is None:
            return True
        hard = float(self.safety_cfg().get("hard_force_limit_n", self.config.safety_force_limit))
        if abs(force) >= hard:
            self.abort_reason = f"hard force limit exceeded: {force:.3f}N >= {hard:.3f}N"
            print(f"[SAFETY] {self.abort_reason}")
            try:
                self.robot.publish_stop_trajectory()
            except Exception:
                pass
            return False
        return True

    def force_level_rule_value(self, rules_key: str, value_key: str, default: float, target_force: float) -> float:
        """Return force-level dependent rule value.

        Rules are selected by the largest min_force_n not exceeding abs(target_force).
        Example:
            stable_span_rules_by_force = [
                {"min_force_n": 0.0, "span_limit_n": 0.3},
                {"min_force_n": 10.0, "span_limit_n": 0.4},
                {"min_force_n": 20.0, "span_limit_n": 0.5},
            ]
        """
        ctrl = self.control_cfg()
        rules = ctrl.get(rules_key, []) or []
        selected = float(default)
        force_abs = abs(float(target_force))
        for rule in sorted(rules, key=lambda r: float(r.get("min_force_n", 0.0))):
            if force_abs + 1e-12 >= float(rule.get("min_force_n", 0.0)):
                selected = float(rule.get(value_key, selected))
        return selected

    def normalized_axis(self) -> str:
        return str(self.axis).replace("+", "").replace("-", "")

    def is_fz_axis(self) -> bool:
        return self.normalized_axis() == "Fz"

    def stable_policy(self, original_target: float) -> Dict[str, Any]:
        """Return axis/force dependent stable policy.

        Gen2 v0.2 policy:
        - Non-Fz axes are <=4N experiments, so use exact display ratio.
        - Fz up to 10N also uses exact display ratio.
        - Fz above 10N uses avg/span/slope with force-level relaxation.
        """
        ctrl = self.control_cfg()
        target_abs = abs(float(original_target))

        exact_ratio = float(ctrl.get("exact_display_required_ratio", 0.90))
        exact_window = int(ctrl.get("exact_display_window_samples", ctrl.get("stable_window_samples", 30)))
        fz_exact_upto = float(ctrl.get("fz_exact_display_upto_n", 10.0))

        # v0.6.2: Any axis that would otherwise use exact-display stable can
        # optionally use display-tolerance ratio. This is a practical mode for a
        # 0.1N-resolution loadcell: target±0.1N can be accepted while preserving
        # the original target label in CSV. Fz high-load still uses avg/span/slope.
        tolerance_enabled = self.cfg_bool("display_tolerance_stable_enabled", False)
        if self.is_mx_my() and self.cfg_bool("mxmy_display_tolerance_stable_enabled", False):
            tolerance_enabled = True

        if (not self.is_fz_axis()) or target_abs <= fz_exact_upto + 1e-12:
            if tolerance_enabled:
                if self.is_mx_my() and self.cfg_bool("mxmy_display_tolerance_stable_enabled", False):
                    return {
                        "mode": "display_tolerance_ratio",
                        "window_samples": int(ctrl.get("mxmy_display_window_samples", ctrl.get("display_tolerance_window_samples", exact_window))),
                        "required_ratio": float(ctrl.get("mxmy_display_required_ratio", ctrl.get("display_tolerance_required_ratio", exact_ratio))),
                        "display_tolerance_n": float(ctrl.get("mxmy_display_tolerance_n", ctrl.get("display_tolerance_n", 0.1))),
                        "observe_s": float(ctrl.get("stable_observe_time_s", 2.0)),
                    }
                return {
                    "mode": "display_tolerance_ratio",
                    "window_samples": int(ctrl.get("display_tolerance_window_samples", exact_window)),
                    "required_ratio": float(ctrl.get("display_tolerance_required_ratio", exact_ratio)),
                    "display_tolerance_n": float(ctrl.get("display_tolerance_n", 0.1)),
                    "observe_s": float(ctrl.get("stable_observe_time_s", 2.0)),
                }

            return {
                "mode": "exact_display_ratio",
                "window_samples": exact_window,
                "required_ratio": exact_ratio,
                "observe_s": float(ctrl.get("stable_observe_time_s", 2.0)),
            }

        tol_default = float(ctrl.get("target_tolerance_n", 0.2))
        tol = self.force_level_rule_value(
            rules_key="stable_tolerance_rules_by_force",
            value_key="tolerance_n",
            default=tol_default,
            target_force=original_target,
        )
        span_default = float(ctrl.get("stable_span_limit_n", ctrl.get("valid_hold_span_tolerance_n", 0.4)))
        span_limit = self.force_level_rule_value(
            rules_key="stable_span_rules_by_force",
            value_key="span_limit_n",
            default=span_default,
            target_force=original_target,
        )
        slope_default = float(ctrl.get("stable_slope_limit_nps", 999.0))
        slope_limit = self.force_level_rule_value(
            rules_key="stable_slope_rules_by_force",
            value_key="slope_limit_nps",
            default=slope_default,
            target_force=original_target,
        )
        observe_s = self.force_level_rule_value(
            rules_key="stable_observe_rules_by_force",
            value_key="observe_s",
            default=float(ctrl.get("stable_observe_time_s", 2.0)),
            target_force=original_target,
        )
        return {
            "mode": "avg_span_slope",
            "window_samples": int(ctrl.get("stable_window_samples", ctrl.get("valid_hold_avg_samples", 30))),
            "tolerance_n": tol,
            "span_limit_n": span_limit,
            "slope_limit_nps": slope_limit,
            "observe_s": observe_s,
        }

    def compute_stable_result(self, original_target: float) -> StableResult:
        policy = self.stable_policy(original_target)
        n = int(policy.get("window_samples", 30))

        samples = self.recent_force_samples(n)
        values = [self.display_force_from_value(s.value) for s in samples if s.values]
        if len(values) < n:
            return StableResult(False, 0.0, 999.0, 999.0, len(values), f"samples {len(values)}/{n}")

        mean = sum(values) / len(values)
        span = max(values) - min(values)
        t0 = samples[0].timestamp
        t1 = samples[-1].timestamp
        slope = 0.0
        if t1 > t0:
            slope = (values[-1] - values[0]) / (t1 - t0)

        mode = str(policy.get("mode", "avg_span_slope"))
        if mode == "exact_display_ratio":
            target_display = self.display_force_from_value(original_target)
            exact_count = sum(1 for v in values if abs(v - target_display) <= 1e-12)
            ratio = exact_count / len(values) if values else 0.0
            required_ratio = float(policy.get("required_ratio", 0.90))
            ok = ratio + 1e-12 >= required_ratio
            reason = (
                "OK" if ok else
                f"exact_display {exact_count}/{len(values)}={ratio:.2f} < {required_ratio:.2f}, "
                f"target_display={target_display:.3f}, mean={mean:.3f}, span={span:.3f}"
            )
            return StableResult(ok, mean, span, slope, len(values), reason)

        if mode == "display_tolerance_ratio":
            target_display = self.display_force_from_value(original_target)
            display_tol = float(policy.get("display_tolerance_n", 0.1))
            hit_count = sum(1 for v in values if abs(v - target_display) <= display_tol + 1e-12)
            ratio = hit_count / len(values) if values else 0.0
            required_ratio = float(policy.get("required_ratio", 0.90))
            ok = ratio + 1e-12 >= required_ratio
            reason = (
                "OK" if ok else
                f"display_tol {hit_count}/{len(values)}={ratio:.2f} < {required_ratio:.2f}, "
                f"target_display={target_display:.3f}±{display_tol:.3f}, mean={mean:.3f}, span={span:.3f}"
            )
            return StableResult(ok, mean, span, slope, len(values), reason)

        tol = float(policy.get("tolerance_n", self.control_cfg().get("target_tolerance_n", 0.2)))
        span_limit = float(policy.get("span_limit_n", self.control_cfg().get("stable_span_limit_n", 0.3)))
        slope_limit = float(policy.get("slope_limit_nps", self.control_cfg().get("stable_slope_limit_nps", 999.0)))

        ok = (
            abs(mean - float(original_target)) <= tol + 1e-12
            and span <= span_limit + 1e-12
            and abs(slope) <= slope_limit + 1e-12
        )
        reason = (
            "OK" if ok else
            f"mean={mean:.3f}/{float(original_target):.3f}±{tol:.3f}, "
            f"span={span:.3f}/{span_limit:.3f}, slope={slope:.3f}/{slope_limit:.3f}"
        )
        return StableResult(ok, mean, span, slope, len(values), reason)


    def stable_target_band(self, original_target: float) -> Tuple[float, float, float]:
        """Return the force band used to classify low/in-range/high for EXP3 recovery.

        This is intentionally aligned with the current stable policy so the
        recovery gate does not fight the v0.6.5 tolerance/window rules.
        """
        policy = self.stable_policy(float(original_target))
        mode = str(policy.get("mode", ""))
        ctrl = self.control_cfg()

        if mode == "display_tolerance_ratio":
            center = self.display_force_from_value(float(original_target))
            tol = float(policy.get("display_tolerance_n", ctrl.get("display_tolerance_n", 0.1)))
            return center - tol, center + tol, tol

        if mode == "exact_display_ratio":
            center = self.display_force_from_value(float(original_target))
            # Exact mode means only the displayed target tick is accepted.  For
            # recovery classification, use half a display tick so floating point
            # noise does not misclassify the display value itself.
            resolution = float(ctrl.get("display_resolution_n", 0.1))
            tol = max(resolution * 0.5, 1e-12)
            return center - tol, center + tol, tol

        tol = float(policy.get("tolerance_n", ctrl.get("target_tolerance_n", 0.2)))
        center = float(original_target)
        return center - tol, center + tol, tol

    def stable_side(self, original_target: float, stable: StableResult) -> str:
        """Classify a stable window as low / high / in_range / unknown."""
        if stable.sample_count <= 0:
            return "unknown"
        lower, upper, _ = self.stable_target_band(original_target)
        if stable.mean < lower - 1e-12:
            return "low"
        if stable.mean > upper + 1e-12:
            return "high"
        return "in_range"

    def high_recovery_next_target(
        self,
        original_target: float,
        current_control_target: float,
    ) -> float:
        """Lower the next control target after high-side overshoot.

        This does not change the dataset label.  TargetForce_N always remains
        original_target; only the temporary control target is reduced to avoid
        re-entering the same high-force state.
        """
        ctrl = self.control_cfg()
        if not self.cfg_bool("adaptive_high_enabled", True):
            return self.display_force_from_value(original_target)

        adjust = abs(float(ctrl.get("adaptive_high_adjust_n", ctrl.get("adaptive_stop_min_adjust_n", 0.1))))
        min_adjust = abs(float(ctrl.get("adaptive_high_min_adjust_n", adjust)))
        max_adjust = abs(float(ctrl.get("adaptive_high_max_adjust_n", ctrl.get("adaptive_stop_max_adjust_n", 0.5))))
        adjust = max(adjust, min_adjust)
        adjust = min(adjust, max_adjust)

        max_total = abs(float(ctrl.get("adaptive_high_max_total_comp_n", ctrl.get("adaptive_stop_max_total_comp_n", 0.5))))
        next_target = min(float(original_target), float(current_control_target) - adjust)
        next_target = max(float(original_target) - max_total, next_target)
        return self.display_force_from_value(next_target)

    def wait_motion_done(self, result_future, timeout_s: float, phase: str) -> bool:
        start = time.time()
        while rclpy.ok() and result_future is not None and not result_future.done():
            rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
            if not self.check_safety(phase=phase):
                return False
            if time.time() - start > float(timeout_s):
                return False
            time.sleep(min(0.002, self.config.spin_dt))
        return True

    def run_high_force_recovery(
        self,
        original_target: float,
        stable: StableResult,
        step_label: str,
    ) -> bool:
        """Recover from high-side overshoot using a continuous release trajectory.

        Important design note:
        - This is NOT the normal Mx/My release path.
        - mxmy_release_enabled=False remains intact.
        - The recovery trajectory is a separate continuous motion with a large
          enough endpoint to actually move in MoveIt, and it is cancelled as soon
          as the measured force re-enters the allowed band.

        Why:
        Very tiny one-shot moves such as 0.02 mm can be ignored by planning/
        controller resolution.  For high-side recovery we therefore launch a
        short continuous reverse trajectory and monitor force while it moves.
        """
        ctrl = self.control_cfg()
        if not self.cfg_bool("valid_hold_high_recovery_enabled", True):
            return False

        if self.stable_side(original_target, stable) != "high":
            return False

        lower, upper, tol = self.stable_target_band(original_target)
        print(
            f"[HIGH_RECOVERY] {step_label}: high-side overshoot detected, "
            f"mean={stable.mean:.3f}N > upper={upper:.3f}N "
            f"(target={float(original_target):.3f}±{tol:.3f})"
        )

        # First try passive relaxation.  This costs little and avoids moving the
        # contact if the material naturally relaxes back into the band.
        wait_s = float(ctrl.get("valid_hold_high_wait_s", 0.5))
        if wait_s > 0:
            self.active_wait(wait_s, "CONTROL", "HIGH_RECOVERY_WAIT", "WAIT_RELAX")
            recheck = self.compute_stable_result(original_target)
            side = self.stable_side(original_target, recheck)
            if side != "high":
                print(
                    f"[HIGH_RECOVERY] {step_label}: recovered by wait, "
                    f"mean={recheck.mean:.3f}N, side={side}"
                )
                return True
            stable = recheck

        if not self.cfg_bool("high_recovery_micro_release_enabled", True):
            print(f"[HIGH_RECOVERY] {step_label}: continuous release disabled")
            return False

        if not hasattr(self, "_high_recovery_counts"):
            self._high_recovery_counts = {}
        max_count = int(ctrl.get("high_recovery_micro_release_max_count", 5))
        used = int(self._high_recovery_counts.get(step_label, 0))
        if used >= max_count:
            print(
                f"[HIGH_RECOVERY] {step_label}: continuous release limit reached "
                f"({used}/{max_count})"
            )
            return False
        self._high_recovery_counts[step_label] = used + 1

        duration_s = float(ctrl.get("high_recovery_release_duration_s", ctrl.get("high_recovery_micro_release_duration_s", 1.5)))
        timeout_s = max(duration_s + 2.0, float(ctrl.get("high_recovery_release_timeout_s", ctrl.get("high_recovery_micro_release_timeout_s", 5.0))))
        stop_eps = float(ctrl.get("high_recovery_stop_eps_n", 0.0))
        stop_force = upper + stop_eps

        self.set_phase_context(
            segment="CONTROL",
            phase="HIGH_RECOVERY_CONTINUOUS_RELEASE",
            action="CONTINUOUS_RELEASE_UNTIL_BAND",
            step_label=step_label,
            target_force_n=original_target,
            capture_mode=self.capture_mode_for_control(),
        )

        # Launch a continuous release endpoint large enough to be planned/executed.
        # It will be cancelled early once force returns inside the band.
        if self.is_mx_my():
            motion = self.motion_cfg()
            axis_name = str(motion.get("rotation_axis", "y"))
            sign = float(motion.get("rotation_sign", 1.0)) * -1.0  # release direction
            hinge_distance = float(ctrl.get("edge_hinge_distance_m", 0.010))
            command_length = float(ctrl.get(
                "high_recovery_edge_hinge_command_length_m",
                ctrl.get("edge_hinge_command_length_m", 0.00030),
            ))
            angle_rad = abs(command_length) / max(abs(hinge_distance), 1e-9)
            angle_deg = math.degrees(angle_rad) * sign
            reference = str(ctrl.get("edge_hinge_reference", motion.get("rotation_reference", "base")))
            waypoint_count = int(ctrl.get("high_recovery_waypoint_count", ctrl.get("edge_hinge_waypoint_count", 12)))
            surface_normal = str(ctrl.get("edge_hinge_surface_normal_axis", "z"))
            edge_sign = float(ctrl.get("edge_hinge_edge_sign", 1.0))
            motion_desc = (
                f"EDGE_HINGE continuous release, angle={angle_deg:.3f}deg, "
                f"arc_len={abs(command_length)*1000.0:.3f}mm"
            )
            goal, result_future = self.robot.start_edge_hinge_motion(
                axis_name=axis_name,
                angle_deg=angle_deg,
                hinge_distance_m=hinge_distance,
                duration_sec=duration_s,
                reference=reference,
                waypoint_count=waypoint_count,
                surface_normal_axis=surface_normal,
                edge_sign=edge_sign,
            )
        else:
            px, py, pz = self.press_vector()
            distance = float(ctrl.get("high_recovery_linear_distance_m", ctrl.get("linear_command_distance_m", 0.00050)))
            dx = -px * abs(distance)
            dy = -py * abs(distance)
            dz = -pz * abs(distance)
            motion_desc = (
                f"LINEAR continuous release, "
                f"d=({dx*1000.0:.3f},{dy*1000.0:.3f},{dz*1000.0:.3f})mm"
            )
            goal, result_future = self.robot.start_linear_motion(
                dx=dx,
                dy=dy,
                dz=dz,
                duration_sec=duration_s,
                motion_name="HIGH_RECOVERY_LINEAR_RELEASE",
            )

        print(
            f"[HIGH_RECOVERY] {step_label}: continuous release {used+1}/{max_count}, "
            f"{motion_desc}, stop_force≤{stop_force:.3f}N, duration={duration_s:.2f}s"
        )

        if goal is None or result_future is None:
            print(f"[HIGH_RECOVERY] {step_label}: continuous release launch failed")
            return False

        start_t = time.time()
        last_print = 0.0
        while rclpy.ok() and result_future is not None and not result_future.done():
            rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
            if not self.check_safety(phase="HIGH_RECOVERY_CONTINUOUS_RELEASE"):
                try:
                    self.robot.cancel_motion(goal, result_future, wait_timeout=0.05)
                except Exception:
                    pass
                print(f"[HIGH_RECOVERY] {step_label}: safety during continuous release")
                return False

            force = self.smoothed_display_force()
            now = time.time()
            if force is not None:
                if now - last_print > float(self.config.print_dt):
                    print(
                        f"[HIGH_RECOVERY_MONITOR] {step_label}: "
                        f"force={force:.3f}N, stop≤{stop_force:.3f}N"
                    )
                    last_print = now

                if float(force) <= stop_force + 1e-12:
                    trigger_time = time.perf_counter()
                    print(
                        f"[HIGH_RECOVERY_HIT] {step_label}: force={force:.3f}N "
                        f"≤ {stop_force:.3f}N → lock/cancel continuous release"
                    )
                    self.robot.cancel_motion(
                        goal,
                        result_future,
                        wait_timeout=0.05,
                        trigger_time=trigger_time,
                    )
                    settle_s = float(ctrl.get("high_recovery_settle_s", 0.2))
                    if settle_s > 0:
                        self.active_wait(settle_s, "CONTROL", "HIGH_RECOVERY_SETTLE", "SETTLE")
                    return True

            if now - start_t > timeout_s:
                try:
                    self.robot.cancel_motion(goal, result_future, wait_timeout=0.05)
                except Exception:
                    pass
                print(f"[HIGH_RECOVERY] {step_label}: continuous release timeout")
                return False

            time.sleep(min(0.002, self.config.spin_dt))

        # Endpoint finished before force re-entered the target band.  This is not
        # fatal by itself; caller will lower control_target and reacquire.
        force = self.smoothed_display_force()
        print(
            f"[HIGH_RECOVERY] {step_label}: release trajectory finished, "
            f"force={force}, stop_force={stop_force:.3f}N"
        )
        settle_s = float(ctrl.get("high_recovery_settle_s", 0.2))
        if settle_s > 0:
            self.active_wait(settle_s, "CONTROL", "HIGH_RECOVERY_SETTLE", "SETTLE")
        return force is not None and float(force) <= stop_force + 1e-12

    def adaptive_next_target(
        self,
        original_target: float,
        current_control_target: float,
        stable: StableResult,
        last_motion_direction: str,
        current_duration_s: float,
    ) -> float:
        ctrl = self.control_cfg()
        original_target = float(original_target)
        current_control_target = float(current_control_target)
        error = original_target - float(stable.mean)

        # v0.4: explicit stop-compensation mode.
        # Use this for low-load Mx/My where the robot hits the target, then the
        # force relaxes by one or two display ticks after lock/cancel.
        if self.cfg_bool("adaptive_stop_compensation_enabled", False) and stable.sample_count > 0:
            deadband = float(ctrl.get("adaptive_stop_deadband_n", ctrl.get("adaptive_deadband_n", 0.0)))

            if error > deadband:
                extra = float(ctrl.get("adaptive_stop_extra_offset_n", 0.1))
                min_adjust = float(ctrl.get("adaptive_stop_min_adjust_n", 0.1))
                max_adjust = float(ctrl.get("adaptive_stop_max_adjust_n", ctrl.get("adaptive_max_adjust_n", 0.5)))
                max_total = float(ctrl.get("adaptive_stop_max_total_comp_n", ctrl.get("adaptive_max_total_comp_n", 0.5)))

                adjust = max(abs(extra), abs(min_adjust))
                adjust = min(adjust, abs(max_adjust))
                next_target = current_control_target + adjust
                next_target = max(original_target - max_total, min(original_target + max_total, next_target))
                return self.display_force_from_value(next_target)

            if error < -deadband:
                # If stable force is already higher than desired, return toward the original target.
                return self.display_force_from_value(original_target)

            return self.display_force_from_value(current_control_target)

        # Legacy proportional adaptive mode. Default deadband changed to 0.0 in v0.4
        # so one display tick of error still triggers correction unless overridden.
        deadband = float(ctrl.get("adaptive_deadband_n", 0.0))
        if abs(error) <= deadband:
            return self.display_force_from_value(original_target)

        gain = float(ctrl.get("adaptive_gain_default", 1.0))
        base_duration = self.base_duration_for_current_motion()
        if current_duration_s > base_duration + 1e-9:
            gain *= float(ctrl.get("adaptive_gain_slow_duration", 0.5))
        if last_motion_direction in ["release", "reverse"]:
            gain *= float(ctrl.get("adaptive_gain_after_reverse", 0.5))
        if stable.slope < -abs(float(ctrl.get("adaptive_relaxation_slope_threshold_nps", 0.05))):
            gain *= float(ctrl.get("adaptive_gain_relaxation", 0.5))

        adjust = error * gain
        max_adjust = float(ctrl.get("adaptive_max_adjust_n", 0.5))
        adjust = max(-max_adjust, min(max_adjust, adjust))

        next_target = current_control_target + adjust
        max_total = float(ctrl.get("adaptive_max_total_comp_n", 1.0))
        next_target = max(original_target - max_total, min(original_target + max_total, next_target))
        return self.display_force_from_value(next_target)

    def resume_control_target_after_collect_interrupt(
        self,
        original_target: float,
        current_control_target: float,
        stable: StableResult,
        step_label: str,
        duration_s: float,
    ) -> float:
        """Choose the next control target after EXP3 VALID_HOLD resume.

        If VALID_HOLD collection times out but the stable condition is still OK,
        keep the current control target.  If collection is interrupted because
        the force drifted out of range, apply the v0.6.5 adaptive compensation
        to the temporary control_target while keeping the original target label.
        """
        if not self.cfg_bool("valid_hold_resume_adaptive_enabled", True):
            next_target = self.display_force_from_value(original_target)
            print(
                f"[RESUME_ADAPTIVE] {step_label}: disabled → "
                f"control_target={next_target:.3f}N"
            )
            return next_target

        if stable.ok:
            next_target = self.display_force_from_value(current_control_target)
            print(
                f"[RESUME_ADAPTIVE] {step_label}: stable still OK; "
                f"keep control_target={next_target:.3f}N"
            )
            return next_target

        if stable.sample_count <= 0:
            next_target = self.display_force_from_value(original_target)
            print(
                f"[RESUME_ADAPTIVE] {step_label}: no stable samples → "
                f"control_target={next_target:.3f}N"
            )
            return next_target

        side = self.stable_side(original_target, stable)
        if side == "high":
            next_target = self.high_recovery_next_target(
                original_target=original_target,
                current_control_target=current_control_target,
            )
            print(
                f"[RESUME_ADAPTIVE_HIGH] {step_label}: stable_mean={stable.mean:.3f}N is high, "
                f"original={float(original_target):.3f}N, "
                f"control_target {float(current_control_target):.3f} → {float(next_target):.3f}N"
            )
            return next_target

        next_target = self.adaptive_next_target(
            original_target=original_target,
            current_control_target=current_control_target,
            stable=stable,
            last_motion_direction=self.last_motion_direction,
            current_duration_s=duration_s,
        )
        print(
            f"[RESUME_ADAPTIVE] {step_label}: stable_mean={stable.mean:.3f}N, "
            f"side={side}, original={float(original_target):.3f}N, "
            f"control_target {float(current_control_target):.3f} → {float(next_target):.3f}N"
        )
        return next_target

    # ========================================================
    # phase helpers
    # ========================================================

    def active_wait(self, duration_s: float, segment: str, phase: str, action: str) -> bool:
        self.set_phase_context(segment=segment, phase=phase, action=action, capture_mode="commit")
        start = time.time()
        while rclpy.ok() and time.time() - start < duration_s:
            rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
            if not self.check_safety(phase=phase):
                return False
            time.sleep(min(0.01, self.config.spin_dt))
        return True

    def sensor_recovery_wait(self) -> bool:
        ctrl = self.control_cfg()
        if not bool(ctrl.get("sensor_recovery_enabled", True)):
            return True
        wait_s = float(ctrl.get("sensor_recovery_min_wait_s", 5.0))
        print(f"[RECOVERY] sensor recovery wait {wait_s:.1f}s")
        return self.active_wait(wait_s, "RECOVERY", "SENSOR_RECOVERY", "WAIT")

    def collect_baseline(self) -> bool:
        duration = float(self.baseline_cfg().get("duration_s", 5.0))
        print(f"[BASELINE] 0N baseline 수집 {duration:.1f}s")
        return self.active_wait(duration, "BASELINE", "BASELINE", "ZERO_BASELINE")

    # ========================================================
    # motion helpers
    # ========================================================

    def is_mx_my(self) -> bool:
        axis = str(self.axis).replace("+", "").replace("-", "")
        return axis in ["Mx", "My"] or self.motion_cfg().get("motion_mode", "").lower() == "rotation"

    def press_vector(self) -> Tuple[float, float, float]:
        v = self.motion_cfg().get("press_vector", {"dx": 0.0, "dy": 0.0, "dz": -1.0})
        return float(v.get("dx", 0.0)), float(v.get("dy", 0.0)), float(v.get("dz", -1.0))

    def base_duration_for_current_motion(self) -> float:
        ctrl = self.control_cfg()
        if self.is_mx_my():
            return float(ctrl.get("arc_base_duration_s", 8.0))
        return float(ctrl.get("linear_base_duration_s", 5.0))

    def slow_duration_for_current_motion(self) -> float:
        ctrl = self.control_cfg()
        if self.is_mx_my():
            return float(ctrl.get("arc_slow_duration_s", 12.0))
        return float(ctrl.get("linear_slow_duration_s", 10.0))

    def start_motion_async(self, direction: str, duration_s: float, phase: str, force_linear: bool = False):
        """Launch a sufficiently large endpoint trajectory. direction=press/release.

        force_linear=True is used for pre-contact: even Mx/My scenarios should
        approach the surface by a straight base-Z motion before arc control starts.
        """
        ctrl = self.control_cfg()
        if self.is_mx_my() and not force_linear:
            motion = self.motion_cfg()
            sign = float(motion.get("rotation_sign", 1.0))
            if direction == "release":
                sign *= -1.0

            axis_name = str(motion.get("rotation_axis", "y"))
            mode = str(ctrl.get("mxmy_motion_mode", "edge_hinge")).lower()

            if mode == "edge_hinge":
                hinge_distance = float(ctrl.get("edge_hinge_distance_m", 0.010))
                command_length = float(ctrl.get("edge_hinge_command_length_m", ctrl.get("arc_command_length_m", 0.00030)))
                angle_rad = command_length / max(abs(hinge_distance), 1e-9)
                angle_deg = math.degrees(angle_rad) * sign
                reference = str(ctrl.get("edge_hinge_reference", motion.get("rotation_reference", "base")))
                waypoint_count = int(ctrl.get("edge_hinge_waypoint_count", ctrl.get("arc_waypoint_count", 12)))
                surface_normal = str(ctrl.get("edge_hinge_surface_normal_axis", "z"))
                edge_sign = float(ctrl.get("edge_hinge_edge_sign", 1.0))
                print(
                    f"[LAUNCH] {phase}: EDGE_HINGE {direction}, axis={axis_name}, "
                    f"angle={angle_deg:.3f}deg, hinge_d={hinge_distance*1000:.2f}mm, "
                    f"duration={duration_s:.2f}s"
                )
                return self.robot.start_edge_hinge_motion(
                    axis_name=axis_name,
                    angle_deg=angle_deg,
                    hinge_distance_m=hinge_distance,
                    duration_sec=duration_s,
                    reference=reference,
                    waypoint_count=waypoint_count,
                    surface_normal_axis=surface_normal,
                    edge_sign=edge_sign,
                )

            radius = float(ctrl.get("arc_radius_m", 0.005))
            command_length = float(ctrl.get("arc_command_length_m", 0.00030))
            angle_rad = command_length / max(radius, 1e-9)
            angle_deg = math.degrees(angle_rad) * sign
            reference = str(ctrl.get("arc_reference", motion.get("rotation_reference", "base")))
            waypoint_count = int(ctrl.get("arc_waypoint_count", 12))
            tangent_axis = str(ctrl.get("arc_tangent_tool_axis", "z"))
            print(
                f"[LAUNCH] {phase}: ARC_TANGENT {direction}, axis={axis_name}, "
                f"angle={angle_deg:.3f}deg, r={radius*1000:.2f}mm, duration={duration_s:.2f}s"
            )
            return self.robot.start_arc_tangent_motion(
                axis_name=axis_name,
                angle_deg=angle_deg,
                radius_m=radius,
                duration_sec=duration_s,
                reference=reference,
                waypoint_count=waypoint_count,
                tangent_tool_axis=tangent_axis,
            )

        if force_linear:
            pcv = ctrl.get("pre_contact_press_vector", {"dx": 0.0, "dy": 0.0, "dz": -1.0})
            dx, dy, dz = float(pcv.get("dx", 0.0)), float(pcv.get("dy", 0.0)), float(pcv.get("dz", -1.0))
            distance = float(ctrl.get("pre_contact_command_distance_m", ctrl.get("linear_command_distance_m", 0.0005)))
        else:
            dx, dy, dz = self.press_vector()
            distance = float(ctrl.get("linear_command_distance_m", 0.0005))
        if direction == "release":
            distance *= -1.0
        print(
            f"[LAUNCH] {phase}: LINEAR {direction}, "
            f"d=({dx*distance:.6f},{dy*distance:.6f},{dz*distance:.6f})m, "
            f"duration={duration_s:.2f}s"
        )
        return self.robot.start_linear_motion(
            dx=dx * distance,
            dy=dy * distance,
            dz=dz * distance,
            duration_sec=duration_s,
            motion_name="GEN2_LINEAR",
        )

    def stop_lead_for_target(self, control_target: float) -> float:
        """Stop-lead is disabled for display-based stable policies.

        v0.6.3 fix:
        display_tolerance_ratio is a *stable validation* relaxation only.
        It must not make the robot stop 0.1N early. Otherwise targets like
        0.4/0.6/1.2N are caught at 0.3/0.5/1.1N and never reach the intended
        load. Only high-load relaxed avg/span/slope mode may use stop-lead.
        """
        mode = str(self.stable_policy(control_target).get("mode", ""))
        if mode in ["exact_display_ratio", "display_tolerance_ratio"]:
            return 0.0

        ctrl = self.control_cfg()
        target_abs = abs(float(control_target))
        disable_below = float(ctrl.get("stop_lead_disable_below_n", 0.3))
        if target_abs <= disable_below:
            return 0.0

        lead = float(ctrl.get("stop_lead_n", 0.1))
        max_fraction = float(ctrl.get("stop_lead_max_fraction", 0.5))
        lead = min(lead, target_abs * max_fraction)
        return max(0.0, lead)

    def motion_hit_condition(self, force: float, control_target: float, direction: str) -> bool:
        direction_norm = str(direction).strip().lower()
        lead = self.stop_lead_for_target(control_target)
        hit_eps = abs(float(self.control_cfg().get("target_hit_eps_n", 0.0)))

        if direction_norm == "press":
            return force >= float(control_target) - lead - hit_eps - 1e-12
        if direction_norm == "release":
            return force <= float(control_target) + lead + hit_eps + 1e-12

        print(f"[WARN] unknown direction for hit condition: {repr(direction)}")
        return False

    def launch_and_catch(self, control_target: float, direction: str, duration_s: float, step_label: str, force_linear: bool = False) -> Tuple[bool, str, Optional[float]]:
        phase = f"GEN2_{direction.upper()}"
        self.last_motion_direction = "reverse" if (self.is_mx_my() and direction == "release") else direction
        self.set_phase_context(
            segment="CONTROL",
            phase=phase,
            action="LAUNCH_AND_CATCH",
            step_label=step_label,
            target_force_n=control_target,
            capture_mode=self.capture_mode_for_control(),
        )
        goal, result_future = self.start_motion_async(direction, duration_s, phase, force_linear=force_linear)
        if goal is None or result_future is None:
            self.abort_reason = "trajectory launch failed"
            return False, "launch_failed", None

        trigger_time = None
        last_print = 0.0
        while rclpy.ok() and not result_future.done():
            rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
            if not self.check_safety(phase=phase):
                try:
                    self.robot.cancel_motion(goal, result_future, wait_timeout=0.05)
                except Exception:
                    pass
                return False, "safety_abort", None

            force = self.smoothed_display_force()
            if force is None:
                continue

            now = time.time()
            if now - last_print > float(self.config.print_dt):
                print(
                    f"[MONITOR] {step_label}: force={force:.3f}N, "
                    f"control_target={control_target:.3f}N, dir={direction}, duration={duration_s:.2f}s"
                )
                last_print = now

            direction_norm = str(direction).strip().lower()

            # Fz/contact coupling guard for Mx/My. Since this system has one loadcell,
            # this is a reference-force guard, not true 6-axis Fz.
            # In v0.4 it is gated by fz_coupling_guard_enabled and applied only while pressing.
            if direction_norm == "press" and self.is_mx_my() and self.pre_contact_force is not None:
                fz_guard_enabled = self.cfg_bool("fz_coupling_guard_enabled", True)

                if fz_guard_enabled:
                    margin = float(self.control_cfg().get("fz_coupling_abort_margin_n", 1.5))

                    if force > self.pre_contact_force + margin:
                        print(
                            f"[FZ_GUARD] contact force too high: {force:.3f}N "
                            f"> pre_contact {self.pre_contact_force:.3f}N + {margin:.3f}N"
                        )
                        trigger_time = time.perf_counter()
                        self.robot.cancel_motion(
                            goal,
                            result_future,
                            wait_timeout=0.05,
                            trigger_time=trigger_time
                        )
                        return False, "fz_coupling_abort", force

            # v0.4 fix: target hit catch was accidentally missing in the loop.
            # Without this, the robot reaches the target force but keeps following
            # the endpoint trajectory until trajectory_done.
            if self.motion_hit_condition(force, control_target, direction_norm):
                trigger_time = time.perf_counter()
                print(
                    f"[TARGET_HIT] {step_label}: force={force:.3f}N, "
                    f"control_target={control_target:.3f}N, dir={direction_norm} → lock/cancel"
                )
                self.robot.cancel_motion(
                    goal,
                    result_future,
                    wait_timeout=0.05,
                    trigger_time=trigger_time
                )
                return True, "target_hit", force

            time.sleep(min(0.002, self.config.spin_dt))

        force = self.smoothed_display_force()
        print(f"[MOTION_DONE] {step_label}: trajectory finished before target hit, force={force}")
        return True, "trajectory_done", force

    # ========================================================
    # experiment phases
    # ========================================================

    def run_pre_contact(self) -> bool:
        ctrl = self.control_cfg()
        enabled = bool(ctrl.get("pre_contact_enabled", self.is_mx_my()))
        if not enabled:
            return True
        target = float(ctrl.get("pre_contact_force_n", 0.2))
        duration = float(ctrl.get("pre_contact_duration_s", 5.0))
        max_iter = int(ctrl.get("pre_contact_max_iterations", 8))
        print(f"[PRE_CONTACT] target={target:.3f}N")
        for i in range(max_iter):
            force = self.smoothed_display_force() or 0.0
            if force >= target:
                self.pre_contact_force = force
                print(f"[PRE_CONTACT] 완료: force={force:.3f}N")
                return True
            ok, reason, hit_force = self.launch_and_catch(
                control_target=target,
                direction="press",
                duration_s=duration,
                step_label="PRE_CONTACT",
                force_linear=True,
            )
            if not ok:
                self.abort_reason = f"pre_contact failed: {reason}"
                return False
            settle = float(ctrl.get("pre_contact_settle_s", 0.3))
            self.active_wait(settle, "PRE_CONTACT", "PRE_CONTACT_SETTLE", "SETTLE")
        self.abort_reason = "pre_contact max iterations exceeded"
        return False

    def observe_stable(
        self,
        original_target: float,
        step_label: str,
        observe_s: float,
        preserve_existing_buffer: bool = False,
    ) -> StableResult:
        """Observe VALID_HOLD and commit a sufficiently large stable dataset block.

        v0.6.5 change: latched min-row collection.
        - Stable validation still uses recent unique loadcell samples, e.g. 30 samples.
        - Before stable OK, transitional rows are cleared so dataset.csv stays clean.
        - Once stable OK is observed, VALID_HOLD collection is latched.
        - After latch, the buffer is NOT cleared on small instability; it keeps collecting
          until valid_hold_min_dataset_rows is reached.
        - Optional abort-after-latch guard can be enabled, but default is OFF because
          high-load Fz and soft MRE relaxation make continuous 500-row stability too strict.
        - EXP3 resume mode: if collection times out before min rows, keep the
          already collected buffer and let the caller re-acquire target/stable
          using the same baseline.
        """
        ctrl = self.control_cfg()
        min_dataset_rows = int(ctrl.get("valid_hold_min_dataset_rows", ctrl.get("valid_hold_min_rows", 0)))
        if min_dataset_rows < 0:
            min_dataset_rows = 0

        log_dt = float(self.logging_cfg().get("csv_log_dt_s", getattr(self.config, "csv_log_dt", 0.01)))
        estimated_collect_s = (min_dataset_rows * log_dt * 1.5) + 1.0 if min_dataset_rows > 0 else observe_s
        max_collect_s = float(ctrl.get(
            "valid_hold_max_collect_s",
            max(float(observe_s), estimated_collect_s),
        ))
        progress_dt = float(ctrl.get("valid_hold_progress_print_s", 0.5))
        keep_only_final = self.cfg_bool("valid_hold_keep_only_final_stable_window", True)

        # v0.6.5: do not clear the buffer after stable is latched unless a severe
        # abort guard is explicitly enabled.
        abort_after_latch = self.cfg_bool("valid_hold_abort_after_latch_enabled", False)
        abort_margin_default = float(ctrl.get("valid_hold_abort_margin_n", 999.0))

        if preserve_existing_buffer:
            preserved_rows = self.logger.buffer_len()
        else:
            self.logger.clear_buffer()
            preserved_rows = 0
        self.logger.set_context(
            capture_mode="buffer",
            segment="VALID_HOLD",
            phase="STABLE_OBSERVE",
            action="OBSERVE",
            step_label=step_label,
            target_force_n=original_target,
            display_force_n=None,
        )

        start = time.time()
        last_print = 0.0
        result = StableResult(False, 0.0, 999.0, 999.0, 0, "not observed")
        latched = False
        latched_result: Optional[StableResult] = None
        latch_time: Optional[float] = None
        # EXP3 regate mode:
        # After VALID_HOLD_LATCH, rows are accumulated only while the stable
        # condition remains valid. If the force drifts out of the target window
        # (for example target 2.1N but stable window becomes 1.9N), rollback to
        # the last OK buffer length and return a resume reason so the caller
        # re-acquires the target/stable condition with the same baseline/buffer.
        last_ok_buffer_rows = preserved_rows
        # EXP3 regate debounce:
        # - Do not resume on a single transient bad window.
        # - For post-latch collection, the primary gate is the target force band.
        #   This prevents Fz high-load cases such as mean=19.987N for target=20N
        #   from being treated as broken only because span/slope briefly fails.
        regate_bad_windows = 0
        regate_bad_windows_required = max(1, int(ctrl.get("valid_hold_regate_bad_windows_required", 3)))
        regate_mean_band_only = self.cfg_bool("valid_hold_regate_mean_band_only_after_latch", True)

        # v0.6.5-exp3-timeoutfix:
        # max_collect_s is now counted AFTER VALID_HOLD_LATCH.
        # Before this fix, time spent waiting for stable OK consumed the same timeout,
        # so 500 unique usb1 samples could time out even after latch.
        latch_timeout_s = float(ctrl.get(
            "valid_hold_latch_timeout_s",
            max(float(observe_s), float(ctrl.get("stable_latch_timeout_s", 20.0))),
        ))

        while rclpy.ok():
            now_loop = time.time()
            if not latched and now_loop - start >= latch_timeout_s:
                break
            if latched and latch_time is not None and now_loop - latch_time >= max_collect_s:
                break
            rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
            if not self.check_safety(phase="STABLE_OBSERVE"):
                self.logger.discard_buffer()
                return StableResult(False, 0.0, 999.0, 999.0, 0, "safety")

            result = self.compute_stable_result(original_target)

            if not latched:
                if result.ok:
                    # Stable has been reached. Start a fresh dataset block from here.
                    latched = True
                    latched_result = result
                    latch_time = time.time()
                    # Reset the post-latch collection timer here.
                    # valid_hold_max_collect_s should measure only the dataset collection phase.
                    if keep_only_final:
                        if preserve_existing_buffer:
                            self.logger.truncate_buffer(preserved_rows)
                        else:
                            self.logger.clear_buffer()
                    current_rows = self.logger.buffer_len()
                    last_ok_buffer_rows = current_rows
                    print(
                        f"[VALID_HOLD_LATCH] {step_label}: stable OK → collect dataset rows "
                        f"{current_rows}/{min_dataset_rows}, mean={result.mean:.3f}, span={result.span:.3f}"
                    )
                else:
                    # Before latch, remove only transitional rows from this attempt.
                    # In resume mode, already collected rows from previous segments stay.
                    if keep_only_final:
                        if preserve_existing_buffer:
                            self.logger.truncate_buffer(preserved_rows)
                        else:
                            self.logger.clear_buffer()
            else:
                # After latch, dataset rows must still belong to the requested target window.
                # IMPORTANT: do not treat every result.ok=False as an immediate resume.
                # For Fz high-load, span/slope can briefly fail even when the mean is still
                # inside the target band (example: target=20N, mean=19.987N).  In that case
                # keep collecting.  Only low/high mean-band violations trigger regate.
                side = self.stable_side(original_target, result)
                if result.ok or (regate_mean_band_only and side == "in_range"):
                    last_ok_buffer_rows = self.logger.buffer_len()
                    regate_bad_windows = 0
                elif self.cfg_bool("valid_hold_resume_on_instability_after_latch", True):
                    before_rows = self.logger.buffer_len()
                    removed = self.logger.truncate_buffer(last_ok_buffer_rows)
                    after_rows = self.logger.buffer_len()
                    regate_bad_windows += 1
                    lower, upper, _ = self.stable_target_band(original_target)
                    if regate_bad_windows < regate_bad_windows_required:
                        print(
                            f"[VALID_HOLD_REGATE_SOFT] {step_label}: side={side}, "
                            f"bad_window={regate_bad_windows}/{regate_bad_windows_required}, "
                            f"target={float(original_target):.3f}N, band=[{lower:.3f},{upper:.3f}], "
                            f"mean={result.mean:.3f}N, span={result.span:.3f}N, "
                            f"rows {before_rows}->{after_rows}, removed={removed}; keep collecting"
                        )
                    else:
                        reason = (
                            f"collect_timeout_resume: stable broke after latch; "
                            f"side={side}, bad_windows={regate_bad_windows}/{regate_bad_windows_required}, "
                            f"target={float(original_target):.3f}N, band=[{lower:.3f},{upper:.3f}], "
                            f"mean={result.mean:.3f}N, span={result.span:.3f}N, slope={result.slope:.3f}N/s, "
                            f"rows {before_rows}->{after_rows}, removed={removed}"
                        )
                        print(f"[VALID_HOLD_REGATE] {step_label}: {reason}")
                        self.logger.set_off(phase="STABLE_INSTABILITY_RESUME", action="IDLE")
                        return StableResult(False, result.mean, result.span, result.slope, result.sample_count, reason)

                if abort_after_latch:
                    current_force = self.latest_display_force()
                    margin = self.force_level_rule_value(
                        rules_key="valid_hold_abort_margin_rules_by_force",
                        value_key="margin_n",
                        default=abort_margin_default,
                        target_force=original_target,
                    )
                    if current_force is not None and abs(float(current_force) - float(original_target)) > margin + 1e-12:
                        rows = self.logger.discard_buffer()
                        reason = (
                            f"valid hold abort after latch: force={current_force:.3f}N, "
                            f"target={float(original_target):.3f}N, margin={margin:.3f}N, rows={rows}"
                        )
                        print(f"[VALID_HOLD_ABORT] {step_label}: {reason}")
                        self.logger.set_off(phase="STABLE_DONE", action="IDLE")
                        return StableResult(False, result.mean, result.span, result.slope, result.sample_count, reason)

            buffer_rows = self.logger.buffer_len()

            # Success condition: stable was latched at least once and enough dataset rows were collected.
            if latched and (min_dataset_rows <= 0 or buffer_rows >= min_dataset_rows):
                break

            now = time.time()
            if now - last_print > progress_dt:
                if min_dataset_rows > 0:
                    latch_text = "latched" if latched else "pre-latch"
                    print(
                        f"[STABLE] {step_label}: target={original_target:.3f}N, "
                        f"mean={result.mean:.3f}, span={result.span:.3f}, "
                        f"slope={result.slope:.3f}, samples={result.sample_count}, "
                        f"ok={result.ok}, {latch_text}, rows={buffer_rows}/{min_dataset_rows}"
                    )
                else:
                    print(
                        f"[STABLE] {step_label}: target={original_target:.3f}N, "
                        f"mean={result.mean:.3f}, span={result.span:.3f}, "
                        f"slope={result.slope:.3f}, samples={result.sample_count}, ok={result.ok}"
                    )
                last_print = now
            time.sleep(min(0.01, self.config.spin_dt))

        final_rows = self.logger.buffer_len()
        if latched and (min_dataset_rows <= 0 or final_rows >= min_dataset_rows):
            rows = self.logger.commit_buffer()
            final_result = latched_result if latched_result is not None else result
            print(
                f"[VALID_HOLD] {step_label}: OK, rows={rows}, "
                f"latched_mean={final_result.mean:.3f}, last_mean={result.mean:.3f}, {final_result.reason}"
            )
            self.logger.set_off(phase="STABLE_DONE", action="IDLE")
            return final_result

        if latched and min_dataset_rows > 0 and final_rows < min_dataset_rows:
            reason = (
                f"collect_timeout_resume: stable latched but dataset rows {final_rows}/{min_dataset_rows} "
                f"before post-latch timeout {max_collect_s:.1f}s"
            )
            fail_result = StableResult(False, result.mean, result.span, result.slope, result.sample_count, reason)
            if self.cfg_bool("valid_hold_resume_on_timeout", True):
                # Keep the already collected rows. The caller will re-acquire target/stable
                # using the same baseline and continue appending to the same buffer.
                print(f"[VALID_HOLD_RESUME] {step_label}: keep rows={final_rows}, {reason}")
                self.logger.set_off(phase="STABLE_TIMEOUT_RESUME", action="IDLE")
                return fail_result
        else:
            fail_result = result

        # Normal failure: discard only rows collected for this VALID_HOLD block.
        rows = self.logger.discard_buffer()
        print(f"[VALID_HOLD] {step_label}: FAIL, discard rows={rows}, {fail_result.reason}")
        self.logger.set_off(phase="STABLE_DONE", action="IDLE")
        return fail_result

    def controlled_force_step_gen2(self, original_target: float, step_index: int) -> bool:
        ctrl = self.control_cfg()
        max_iter = int(ctrl.get("adaptive_max_iterations", 8))
        max_resume = int(ctrl.get("valid_hold_max_resume_count", 10))
        effective_max_iter = max_iter + max(0, max_resume)
        resume_count = 0
        original_target = float(original_target)
        observe_s = float(self.stable_policy(original_target).get(
            "observe_s",
            ctrl.get("stable_observe_time_s", ctrl.get("valid_hold_time_s", 2.0)),
        ))
        control_target = self.display_force_from_value(original_target)
        base_duration = self.base_duration_for_current_motion()
        slow_duration = self.slow_duration_for_current_motion()
        duration = base_duration
        step_label = f"{self.axis}_{original_target:g}N"

        for it in range(1, effective_max_iter + 1):
            current = self.smoothed_display_force()
            if current is None:
                self.abort_reason = "force unavailable"
                return False
            # Fz는 release로 복구하지 않고 press/adaptive/stable 흐름만 사용
            if self.is_fz_axis():
                direction = "press"
            else:
                direction = "press" if current <= control_target else "release"

            # v0.5: for Mx/My, automatic reverse-arc release can disturb the contact
            # state and make force drop faster than expected. By default, skip release
            # and observe stability in-place. Optionally allow release only when the
            # current force is far above the original target.
            if self.is_mx_my() and direction == "release" and not self.cfg_bool("mxmy_release_enabled", False):
                allow_too_high_release = self.cfg_bool("mxmy_release_if_too_high_enabled", False)
                too_high_margin = float(ctrl.get("mxmy_release_allow_above_margin_n", 0.5))
                if allow_too_high_release and current > original_target + too_high_margin:
                    print(
                        f"[MXMY_RELEASE_ALLOW] {step_label}: current={current:.3f}N > "
                        f"original {original_target:.3f}N + margin {too_high_margin:.3f}N → release"
                    )
                else:
                    print(
                        f"[MXMY_RELEASE_SKIP] {step_label}: current={current:.3f}N, "
                        f"control={control_target:.3f}N → skip reverse arc, observe stable in-place"
                    )
                    stable = self.observe_stable(
                        original_target,
                        step_label,
                        observe_s,
                        preserve_existing_buffer=(resume_count > 0),
                    )
                    self.last_stable_result = stable
                    if stable.ok:
                        self.current_duration_s = base_duration
                        return True
                    if "collect_timeout_resume" in stable.reason:
                        resume_count += 1
                        if resume_count > max_resume:
                            self.abort_reason = f"{step_label}: valid hold resume limit exceeded ({resume_count}/{max_resume})"
                            self.logger.discard_buffer()
                            return False
                        side = self.stable_side(original_target, stable)
                        if side == "high":
                            self.run_high_force_recovery(original_target, stable, step_label)
                        control_target = self.resume_control_target_after_collect_interrupt(
                            original_target=original_target,
                            current_control_target=control_target,
                            stable=stable,
                            step_label=step_label,
                            duration_s=duration,
                        )
                        duration = base_duration
                        print(
                            f"[VALID_HOLD_RESUME] {step_label}: resume {resume_count}/{max_resume}, "
                            f"side={side}, keep rows={self.logger.buffer_len()}, "
                            f"reacquire target/stable with same baseline, "
                            f"next_control_target={control_target:.3f}N"
                        )
                        continue

                    # High-side overshoot while Mx/My full release is disabled:
                    # do a separate high-recovery path instead of enabling the normal
                    # reverse arc.  This keeps mxmy_release_enabled=False semantics intact.
                    if stable.sample_count > 0 and self.stable_side(original_target, stable) == "high":
                        self.run_high_force_recovery(original_target, stable, step_label)
                        control_target = self.high_recovery_next_target(original_target, control_target)
                        duration = base_duration
                        print(
                            f"[MXMY_HIGH_RECOVERY] {step_label}: stable_mean={stable.mean:.3f}N remains high; "
                            f"next_control_target={control_target:.3f}N"
                        )
                        continue

                    next_target = self.adaptive_next_target(
                        original_target=original_target,
                        current_control_target=control_target,
                        stable=stable,
                        last_motion_direction=self.last_motion_direction,
                        current_duration_s=duration,
                    )
                    duration = base_duration if abs(next_target - control_target) >= 1e-12 else slow_duration
                    print(
                        f"[ADAPTIVE] {step_label}: stable_mean={stable.mean:.3f}, "
                        f"control_target {control_target:.3f} → {next_target:.3f}, duration={duration:.2f}s"
                    )
                    control_target = next_target
                    continue

            self.current_control_target = control_target
            self.current_duration_s = duration
            print(
                f"[STEP] {step_label} iter={it}/{effective_max_iter}: "
                f"original={original_target:.3f}N, control={control_target:.3f}N, "
                f"current={current:.3f}N, dir={direction}, duration={duration:.2f}s"
            )
            ok, reason, hit_force = self.launch_and_catch(
                control_target=control_target,
                direction=direction,
                duration_s=duration,
                step_label=step_label,
            )
            if not ok:
                self.abort_reason = f"{step_label} failed: {reason}"
                return False

            if reason == "trajectory_done":
                # The endpoint was reached but the force target was not hit.
                # This usually means we have not contacted the cell yet, or the endpoint
                # was not far enough. Do not run stable/adaptive on a non-hit.
                print(
                    f"[CONTINUE] {step_label}: trajectory ended before target hit; "
                    f"continue same control_target={control_target:.3f}N"
                )
                duration = base_duration
                continue

            stable = self.observe_stable(
                original_target,
                step_label,
                observe_s,
                preserve_existing_buffer=(resume_count > 0),
            )
            self.last_stable_result = stable
            if stable.ok:
                # Target succeeded; reset speed for the next target.
                self.current_duration_s = base_duration
                return True
            if "collect_timeout_resume" in stable.reason:
                resume_count += 1
                if resume_count > max_resume:
                    self.abort_reason = f"{step_label}: valid hold resume limit exceeded ({resume_count}/{max_resume})"
                    self.logger.discard_buffer()
                    return False
                side = self.stable_side(original_target, stable)
                if side == "high":
                    self.run_high_force_recovery(original_target, stable, step_label)
                control_target = self.resume_control_target_after_collect_interrupt(
                    original_target=original_target,
                    current_control_target=control_target,
                    stable=stable,
                    step_label=step_label,
                    duration_s=duration,
                )
                duration = base_duration
                print(
                    f"[VALID_HOLD_RESUME] {step_label}: resume {resume_count}/{max_resume}, "
                    f"side={side}, keep rows={self.logger.buffer_len()}, "
                    f"reacquire target/stable with same baseline, "
                    f"next_control_target={control_target:.3f}N"
                )
                continue

            # High-side overshoot recovery.  This is separated from the normal
            # Mx/My release path so it does not fight mxmy_release_enabled=False.
            if stable.sample_count > 0 and self.stable_side(original_target, stable) == "high":
                self.run_high_force_recovery(original_target, stable, step_label)
                control_target = self.high_recovery_next_target(original_target, control_target)
                duration = base_duration
                print(
                    f"[HIGH_RECOVERY] {step_label}: high stable_mean={stable.mean:.3f}N; "
                    f"next_control_target={control_target:.3f}N, duration={duration:.2f}s"
                )
                continue

            next_target = self.adaptive_next_target(
                original_target=original_target,
                current_control_target=control_target,
                stable=stable,
                last_motion_direction=self.last_motion_direction,
                current_duration_s=duration,
            )
            if abs(next_target - control_target) < 1e-12 and stable.sample_count > 0:
                # No adaptive movement possible; try original with slow duration once.
                duration = slow_duration
            else:
                duration = base_duration
            print(
                f"[ADAPTIVE] {step_label}: stable_mean={stable.mean:.3f}, "
                f"control_target {control_target:.3f} → {next_target:.3f}, duration={duration:.2f}s"
            )
            control_target = next_target

        self.abort_reason = f"{step_label}: adaptive/resume max iterations exceeded"
        self.logger.discard_buffer()
        return False

    # ========================================================
    # target generation / return / run
    # ========================================================

    def generate_force_targets(self) -> List[float]:
        fc = self.scenario_cfg.get("force_steps", {})
        if not fc.get("enabled", True):
            return []
        if fc.get("targets_n"):
            return [float(x) for x in fc.get("targets_n")]
        start = float(fc.get("start_force_n", 0.1))
        end = float(fc.get("end_force_n", start))
        step = float(fc.get("step_force_n", 0.1))
        out = []
        x = start
        while x <= end + 1e-12:
            out.append(round(x, 6))
            x += step
        return out

    def return_home(self) -> bool:
        if self.home_pose is None:
            print("[WARN] home_pose가 없어 return_home 생략")
            return False
        if self.return_home_in_progress:
            print("[RETURN] 이미 home 복귀 중 → 중복 return_home 생략")
            return False
        duration = float(self.motion_cfg().get("return_home_duration_s", 5.0))
        print(f"[RETURN] home pose 복귀, duration={duration:.1f}s")
        self.return_home_in_progress = True
        goal = None
        result_future = None
        try:
            self.logger.discard_buffer()
            self.set_phase_context("RETURN", "RETURN_HOME", "RETURN_HOME", capture_mode="commit")
            goal, result_future = self.robot.start_waypoint_motion(
                waypoints=[copy.deepcopy(self.home_pose)],
                duration_sec=duration,
                motion_name="RETURN_HOME",
            )
            if goal is None or result_future is None:
                print("[WARN] return_home motion 시작 실패")
                self.logger.set_off(phase="RETURN_HOME_FAILED", action="IDLE")
                return False
            while rclpy.ok() and not result_future.done():
                rclpy.spin_once(self.robot, timeout_sec=self.config.spin_dt)
                time.sleep(min(0.002, self.config.spin_dt))
            self.logger.set_off(phase="RETURN_HOME_DONE", action="IDLE")
            return True
        except KeyboardInterrupt:
            self.return_home_interrupted = True
            try:
                if goal is not None:
                    self.robot.cancel_motion(goal, result_future, wait_timeout=0.05)
            except Exception:
                pass
            raise
        finally:
            self.return_home_in_progress = False


    # ========================================================
    # EXP3 mixed schedule helpers
    # ========================================================

    def apply_exp3_job(self, job: Dict[str, Any]) -> bool:
        """Apply one mixed EXP3 job without changing the v0.6.5 control policy.

        A job represents one target step, for example +Mx 2.0N.  The runner can
        mix jobs from different axis scenario CSVs.  This method updates only the
        per-job axis/motion/home/safety/control context while keeping the stable
        tolerance/window values supplied by v0.6.5 config.
        """
        axis = str(job.get("axis", self.axis))
        self.axis = axis
        self.scenario_cfg["axis"] = axis
        self.logger.axis = axis

        if job.get("motion") is not None:
            self.scenario_cfg["motion"] = copy.deepcopy(job["motion"])

        if job.get("control") is not None:
            # Keep full v0.6.5 control dictionary from the source scenario.
            self.scenario_cfg["control"] = copy.deepcopy(job["control"])

        if job.get("safety") is not None:
            self.scenario_cfg["safety"] = copy.deepcopy(job["safety"])
            self.config.safety_force_limit = float(self.scenario_cfg["safety"].get(
                "hard_force_limit_n", self.config.safety_force_limit
            ))

        if job.get("baseline") is not None:
            self.scenario_cfg["baseline"] = copy.deepcopy(job["baseline"])

        home_pose_file = job.get("home_pose_file")
        if home_pose_file:
            self.scenario_cfg["home_pose_file"] = str(home_pose_file)
            self.config.home_pose_file = str(home_pose_file)
            self.home_pose = None
            if not self.load_home_pose_from_file():
                if self.cfg_bool("exp3_allow_capture_missing_home", False):
                    print(f"[EXP3_HOME] missing home file → current pose capture allowed: {home_pose_file}")
                    if not self.capture_home_pose():
                        self.abort_reason = f"EXP3 home pose load/capture failed: {home_pose_file}"
                        return False
                else:
                    self.abort_reason = f"EXP3 home pose file not found or invalid: {home_pose_file}"
                    print(f"[EXP3_ABORT] {self.abort_reason}")
                    return False

        return True

    def run_exp3_job(self, job: Dict[str, Any], job_index: int, total_jobs: int, continue_on_fail: bool = False) -> bool:
        """Run one EXP3 mixed job.

        Required sequence:
            HOME → BASELINE 5s → target force → VALID_HOLD 500 rows → HOME
        """
        self.current_trial = job_index
        self.trial_start_time = time.time()
        self.logger.discard_buffer()
        self.logger.set_off(phase="EXP3_JOB_START", action="IDLE")
        self.pre_contact_force = None
        self.z_correction_offset_m = 0.0
        self.current_control_target = None
        self.last_stable_result = None
        self.last_motion_direction = "none"

        target = float(job["target_force_n"])
        print(
            f"\n========== EXP3 Job {job_index}/{total_jobs} 시작 =========="
            f"\n[EXP3] repeat={job.get('repeat', '')}, axis={job.get('axis')}, "
            f"target={target:g}N, source={job.get('source_csv', '')}, "
            f"pose={job.get('pose_name', '')}"
        )

        if not self.apply_exp3_job(job):
            return False

        # HOME first: baseline must be no-contact for every mixed step.
        if not self.return_home():
            self.abort_reason = f"EXP3 job {job_index}: return_home before baseline failed"
            if not continue_on_fail:
                return False

        if self.wait_for_fresh_sensor_snapshot(reason=f"exp3 job {job_index} start") is None:
            print(f"[ABORT] exp3 sensor not ready: {self.abort_reason}")
            return False

        if not self.collect_baseline():
            self.abort_reason = f"EXP3 job {job_index}: baseline failed"
            return False

        if not self.run_pre_contact():
            self.abort_reason = f"EXP3 job {job_index}: pre-contact failed"
            return False

        if not self.controlled_force_step_gen2(target, int(job.get("source_step_index", 1))):
            print(f"[EXP3_FAIL] job={job_index}, axis={self.axis}, target={target:g}N: {self.abort_reason}")
            self.return_home()
            return False if not continue_on_fail else True

        self.return_home()
        print(f"========== EXP3 Job {job_index}/{total_jobs} 종료 ==========")
        return True

    def run_exp3_mixed_jobs(self, jobs: List[Dict[str, Any]], continue_on_fail: bool = False):
        """Run an already shuffled EXP3 job list."""
        try:
            total = len(jobs)
            for i, job in enumerate(jobs, start=1):
                ok = self.run_exp3_job(job, i, total, continue_on_fail=continue_on_fail)
                if not ok:
                    print(f"[ABORT] EXP3 Job {i} 실패: {self.abort_reason}")
                    self.return_home()
                    break
        except KeyboardInterrupt:
            committed = self.logger.commit_buffer()
            if committed:
                print(f"\n[KEYBOARD] Ctrl+C 감지 → partial buffer 저장 rows={committed}")
            print("\n[KEYBOARD] Ctrl+C 감지 → CSV 저장 후 종료")
        finally:
            self.cleanup()

    def run_trial(self, trial_index: int) -> bool:
        self.current_trial = trial_index
        self.trial_start_time = time.time()
        self.logger.discard_buffer()
        self.logger.set_off(phase="TRIAL_START", action="IDLE")
        self.pre_contact_force = None
        self.z_correction_offset_m = 0.0
        print(f"\n========== Gen2 Trial {trial_index} 시작 ==========")

        if bool(getattr(self.config, "move_home_at_trial_start", True)):
            if trial_index > 1 or bool(getattr(self.config, "move_home_before_first_trial", True)):
                print("[HOME] trial 시작 전 저장된 home pose로 이동")
                if not self.return_home():
                    return False

        if not self.sensor_recovery_wait():
            return False
        if self.wait_for_fresh_sensor_snapshot(reason="trial start") is None:
            print(f"[ABORT] trial start sensor not ready: {self.abort_reason}")
            return False
        if not self.collect_baseline():
            return False
        if not self.run_pre_contact():
            return False

        targets = self.generate_force_targets()
        for idx, target in enumerate(targets, start=1):
            if not self.controlled_force_step_gen2(target, idx):
                return False

        self.return_home()
        print(f"========== Gen2 Trial {trial_index} 종료 ==========")
        return True

    def run(self):
        repeat_count = int(self.scenario_cfg.get("repeat_count", self.config.repeat_count))
        inter_wait = float(self.scenario_cfg.get("inter_trial_wait_s", self.config.inter_trial_wait))
        try:
            for trial in range(1, repeat_count + 1):
                ok = self.run_trial(trial)
                if not ok:
                    print(f"[ABORT] Trial {trial} 실패: {self.abort_reason}")
                    self.return_home()
                    break
                if trial < repeat_count and inter_wait > 0:
                    print(f"[WAIT] inter trial wait {inter_wait:.1f}s")
                    self.active_wait(inter_wait, "INTER_TRIAL_WAIT", "INTER_TRIAL_WAIT", "WAIT")
        except KeyboardInterrupt:
            committed = self.logger.commit_buffer()
            if committed:
                print(f"\n[KEYBOARD] Ctrl+C 감지 → partial buffer 저장 rows={committed}")
            print("\n[KEYBOARD] Ctrl+C 감지 → 추가 home 복귀 생략, CSV 저장 후 종료")
        finally:
            self.cleanup()

    def cleanup(self):
        self.logger.set_off(phase="CLEANUP", action="IDLE")
        self.logger.save()
