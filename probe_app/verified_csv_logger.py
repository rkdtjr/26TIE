# -*- coding: utf-8 -*-

import os
import csv
import time
import threading
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable

from probe_app.config import ProbeConfig
from probe_app.loadcell_reader import SensorSample, MultiSensorReader


HALL_COLUMNS = [
    "LH_x", "LH_y", "LH_z",
    "DH_x", "DH_y", "DH_z",
    "RH_x", "RH_y", "RH_z",
    "UH_x", "UH_y", "UH_z",
]


def _safe_path_part(text: Any) -> str:
    s = str(text) if text is not None else ""
    s = s.strip() or "unknown"
    out = []
    for ch in s:
        if ch.isalnum() or ch in "._-+":
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "unknown"


class VerifiedCsvLogger:
    """
    MRE-Skin_step_ver0.3 CSV logger.

    CSV 저장은 별도 스레드에서 지정 주기(csv_log_dt_s)로 수행한다.

    capture_mode:
        - "off"    : 저장하지 않음
        - "commit" : 최종 CSV rows에 바로 저장
        - "buffer" : 임시 buffer에 저장. 성공 시 commit_buffer(), 실패 시 discard_buffer()

    collection_mode='all':
        - experiment가 각 phase마다 capture_mode='commit'으로 context를 바꿔주면
          시작~끝 데이터를 원하는 주기로 저장한다.

    collection_mode='verified':
        - BASELINE은 capture_mode='commit'
        - 목표 힘 후보 구간은 capture_mode='buffer'
        - 목표 표시값이 M초 연속 유지되면 buffer를 CSV에 commit한다.
        - 중간에 실패하면 buffer를 discard한다.
    """

    HEADER = [
        "Scenario",
        "Axis",
        "Trial",
        "Segment",
        "Step",
        "Target Force_N",
        "Display Force_N",
        "Time(s)",
        "S_name",
        *HALL_COLUMNS,
        "usb0_force",
        "usb0_timestamp",
        "usb1_timestamp",
        "SensorDt(ms)",
        "usb0_count",
        "usb1_count",
        "usb0_raw",
        "usb1_raw",
        "Phase",
        "Action",
    ]

    def __init__(self, config: ProbeConfig, scenario_cfg: Dict[str, Any]):
        self.config = config
        self.scenario_cfg = scenario_cfg
        self.scenario_name = scenario_cfg.get("name", "scenario")
        self.axis = scenario_cfg.get("axis", "")
        self.s_name = scenario_cfg.get("s_name", "S01")

        self.rows: List[List[Any]] = [list(self.HEADER)]
        self.buffer_rows: List[List[Any]] = []

        self.rows_lock = threading.Lock()
        self.context_lock = threading.Lock()
        self.buffer_mismatch_seen = False
        # EXP3 unique-Hall mode: when enabled, buffer rows are saved only
        # when usb1_count changes. This makes valid_hold_min_dataset_rows
        # mean unique Hall samples instead of generic logger rows.
        self.last_buffer_usb1_count = None
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

        self.sensors: Optional[MultiSensorReader] = None
        self.trial_time_fn: Optional[Callable[[], float]] = None
        self.current_trial_fn: Optional[Callable[[], int]] = None

        self.context: Dict[str, Any] = {
            "capture_mode": "off",
            "segment": "",
            "phase": "IDLE",
            "action": "IDLE",
            "step_label": "",
            "target_force_n": None,
            "display_force_n": None,
        }

        os.makedirs(self.config.log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = self.scenario_name.replace("/", "_").replace(" ", "_")
        self.output_path = os.path.join(
            self.config.log_dir,
            f"Result_{safe_name}_{stamp}.csv"
        )

    # ========================================================
    # display force / row helpers
    # ========================================================

    def _get_sample(self, snapshot: Dict[str, SensorSample], name: str) -> SensorSample:
        return snapshot.get(name, SensorSample())

    def _hall_values(self, usb1: SensorSample) -> List[Any]:
        values = list(usb1.values)
        out = []
        for i in range(12):
            out.append(values[i] if i < len(values) else "")
        return out

    def _display_decimal_places(self) -> int:
        ctrl = self.scenario_cfg.get("control", {})
        resolution = float(ctrl.get("display_resolution_n", 0.1))
        text = f"{resolution:.10f}".rstrip("0")
        if "." not in text:
            return 0
        return len(text.split(".")[-1])

    def to_display_force(self, raw_force: float) -> float:
        ctrl = self.scenario_cfg.get("control", {})
        resolution = float(ctrl.get("display_resolution_n", 0.1))
        use_abs = bool(ctrl.get("use_abs_force", True))
        value = abs(raw_force) if use_abs else raw_force

        if resolution <= 0:
            return value

        q = int(value / resolution + 0.5) * resolution
        return round(q, self._display_decimal_places())

    def display_force_from_snapshot(self, snapshot: Dict[str, SensorSample]) -> Optional[float]:
        ctrl = self.scenario_cfg.get("control", {})
        sensor_name = ctrl.get("trigger_sensor", "usb0")
        index = int(ctrl.get("trigger_index", 0))
        sample = snapshot.get(sensor_name)
        if sample is None or index >= len(sample.values):
            return None
        return self.to_display_force(float(sample.values[index]))

    def snapshot_complete(self, snapshot: Dict[str, SensorSample]) -> bool:
        logging_cfg = self.scenario_cfg.get("logging", {})
        if not bool(logging_cfg.get("require_complete_snapshot", True)):
            return True

        usb0 = snapshot.get("usb0")
        usb1 = snapshot.get("usb1")
        if usb0 is None or usb1 is None:
            return False
        if usb0.timestamp <= 0 or usb1.timestamp <= 0:
            return False
        if len(usb1.values) < 12:
            return False

        sync_max = float(logging_cfg.get("snapshot_sync_max_dt_s", 0.08))
        if sync_max > 0 and abs(usb1.timestamp - usb0.timestamp) > sync_max:
            return False
        return True

    def build_row(
        self,
        snapshot: Dict[str, SensorSample],
        trial: int,
        trial_time_s: float,
        segment: str,
        phase: str,
        action: str,
        step_label: str = "",
        target_force_n: Optional[float] = None,
        display_force_n: Optional[float] = None,
    ) -> List[Any]:
        usb0 = self._get_sample(snapshot, "usb0")
        usb1 = self._get_sample(snapshot, "usb1")

        usb0_force = usb0.value if usb0.values else ""
        usb0_ts = usb0.timestamp if usb0.timestamp else ""
        usb1_ts = usb1.timestamp if usb1.timestamp else ""

        sensor_dt_ms = ""
        if usb0.timestamp and usb1.timestamp:
            sensor_dt_ms = round((usb1.timestamp - usb0.timestamp) * 1000.0, 3)

        return [
            self.scenario_name,
            self.axis,
            trial,
            segment,
            step_label,
            "" if target_force_n is None else target_force_n,
            "" if display_force_n is None else display_force_n,
            round(trial_time_s, 4),
            self.s_name,
            *self._hall_values(usb1),
            usb0_force,
            usb0_ts,
            usb1_ts,
            sensor_dt_ms,
            usb0.count,
            usb1.count,
            usb0.raw,
            usb1.raw,
            phase,
            action,
        ]

    # ========================================================
    # threaded capture API
    # ========================================================

    def start_background(
        self,
        sensors: MultiSensorReader,
        trial_time_fn: Callable[[], float],
        current_trial_fn: Callable[[], int],
    ):
        if self.thread is not None and self.thread.is_alive():
            return
        self.sensors = sensors
        self.trial_time_fn = trial_time_fn
        self.current_trial_fn = current_trial_fn
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        print(f"[CSV] background logger 시작: dt={self.log_dt():.4f}s")

    def stop_background(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def log_dt(self) -> float:
        return float(self.scenario_cfg.get("logging", {}).get("csv_log_dt_s", self.config.csv_log_dt))

    def set_context(
        self,
        capture_mode: str,
        segment: str,
        phase: str,
        action: str,
        step_label: str = "",
        target_force_n: Optional[float] = None,
        display_force_n: Optional[float] = None,
    ):
        if capture_mode not in ["off", "commit", "buffer"]:
            raise ValueError("capture_mode은 off/commit/buffer 중 하나여야 합니다.")
        with self.context_lock:
            self.context = {
                "capture_mode": capture_mode,
                "segment": segment,
                "phase": phase,
                "action": action,
                "step_label": step_label,
                "target_force_n": target_force_n,
                "display_force_n": display_force_n,
            }

    def set_off(self, phase: str = "IDLE", action: str = "IDLE"):
        self.set_context(
            capture_mode="off",
            segment="",
            phase=phase,
            action=action,
        )

    def _capture_loop(self):
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(0.002, next_t - now))
                continue
            next_t += self.log_dt()

            if self.sensors is None or self.trial_time_fn is None or self.current_trial_fn is None:
                continue

            with self.context_lock:
                ctx = dict(self.context)

            mode = ctx.get("capture_mode", "off")
            if mode == "off":
                continue

            snapshot = self.sensors.get_snapshot()
            if not self.snapshot_complete(snapshot):
                continue

            actual_display_force = self.display_force_from_snapshot(snapshot)
            display_force = ctx.get("display_force_n")
            if display_force is None:
                display_force = actual_display_force

            # buffer 모드에서는 현재 로드셀 표시값이 목표 표시값에서 벗어나면
            # 해당 행은 저장하지 않고 mismatch flag를 세운다.
            # experiment loop가 이 flag를 확인해 valid-hold timer/buffer를 리셋한다.
            if mode == "buffer":
                target = ctx.get("target_force_n")
                if target is not None and actual_display_force is not None:
                    control_cfg = self.scenario_cfg.get("control", {})
                    resolution = float(control_cfg.get("display_resolution_n", 0.1))
                    # v17: VALID_HOLD를 최근 N개 평균으로 판정하는 경우에는
                    # 개별 row가 target±tolerance 밖으로 잠깐 나가도 평균/흔들림 폭이
                    # 조건을 만족할 수 있으므로 logger thread가 자체적으로 buffer를
                    # discard하지 않는다. 최종 commit/discard는 experiment loop가 결정한다.
                    if not bool(control_cfg.get("valid_hold_avg_enabled", True)):
                        tolerance = float(control_cfg.get("target_tolerance_n", resolution * 0.25))
                        if abs(float(actual_display_force) - float(target)) > tolerance + 1e-12:
                            with self.rows_lock:
                                self.buffer_mismatch_seen = True
                            continue
                    display_force = actual_display_force

            row = self.build_row(
                snapshot=snapshot,
                trial=int(self.current_trial_fn()),
                trial_time_s=float(self.trial_time_fn()),
                segment=ctx.get("segment", ""),
                phase=ctx.get("phase", ""),
                action=ctx.get("action", ""),
                step_label=ctx.get("step_label", ""),
                target_force_n=ctx.get("target_force_n"),
                display_force_n=display_force,
            )

            with self.rows_lock:
                if mode == "commit":
                    self.rows.append(row)
                elif mode == "buffer":
                    logging_cfg = self.scenario_cfg.get("logging", {})
                    if bool(logging_cfg.get("buffer_unique_by_usb1_count", False)):
                        usb1_sample = self._get_sample(snapshot, "usb1")
                        usb1_count = getattr(usb1_sample, "count", 0)
                        if not usb1_count:
                            # In unique-Hall mode, a row without a valid Hall sample
                            # must not count toward the 500-sample dataset.
                            continue
                        if self.last_buffer_usb1_count == usb1_count:
                            continue
                        self.last_buffer_usb1_count = usb1_count
                    self.buffer_rows.append(row)

    def _recompute_last_buffer_usb1_count_locked(self):
        """Refresh the duplicate filter state after trimming/preserving buffer rows."""
        self.last_buffer_usb1_count = None
        if not self.buffer_rows:
            return
        idx = self._header_index()
        try:
            value = self.buffer_rows[-1][idx["usb1_count"]]
        except Exception:
            value = None
        if value not in (None, ""):
            self.last_buffer_usb1_count = value

    def truncate_buffer(self, keep_rows: int) -> int:
        """Keep only the first keep_rows buffered rows and discard the newer rows.

        Used by EXP3 resume collection: previously collected VALID_HOLD samples
        must survive a re-stabilization attempt, while transitional rows collected
        before the new latch should be removed.
        """
        keep_rows = max(0, int(keep_rows))
        with self.rows_lock:
            before = len(self.buffer_rows)
            if before > keep_rows:
                del self.buffer_rows[keep_rows:]
            self.buffer_mismatch_seen = False
            self._recompute_last_buffer_usb1_count_locked()
            return before - len(self.buffer_rows)

    def clear_buffer(self):
        with self.rows_lock:
            self.buffer_rows.clear()
            self.buffer_mismatch_seen = False
            self.last_buffer_usb1_count = None

    def pop_buffer_mismatch_seen(self) -> bool:
        with self.rows_lock:
            flag = self.buffer_mismatch_seen
            self.buffer_mismatch_seen = False
            return flag

    def commit_buffer(self) -> int:
        with self.rows_lock:
            n = len(self.buffer_rows)
            if n:
                self.rows.extend(self.buffer_rows)
                self.buffer_rows.clear()
            self.buffer_mismatch_seen = False
            self.last_buffer_usb1_count = None
            return n

    def discard_buffer(self) -> int:
        with self.rows_lock:
            n = len(self.buffer_rows)
            self.buffer_rows.clear()
            self.buffer_mismatch_seen = False
            self.last_buffer_usb1_count = None
            return n

    def buffer_len(self) -> int:
        with self.rows_lock:
            return len(self.buffer_rows)


    # ========================================================
    # experiment-format exports
    # ========================================================

    def _header_index(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(self.HEADER)}

    def _as_float_or_none(self, value):
        try:
            if value == "" or value is None:
                return None
            return float(value)
        except Exception:
            return None

    def _selected_segments_for_export(self) -> List[str]:
        logging_cfg = self.scenario_cfg.get("logging", {})
        return list(logging_cfg.get("experiment_csv_segments", ["VALID_HOLD"]))

    def _dataset_segments_for_export(self) -> List[str]:
        logging_cfg = self.scenario_cfg.get("logging", {})
        return list(logging_cfg.get("dataset_csv_segments", ["VALID_HOLD"]))

    def _analysis_segments_for_export(self) -> List[str]:
        logging_cfg = self.scenario_cfg.get("logging", {})
        default = self._selected_segments_for_export()
        return list(logging_cfg.get("analysis_csv_segments", default))

    def _compute_baseline_by_trial(self, rows_copy: List[List[Any]]) -> Dict[int, List[float]]:
        idx = self._header_index()
        sums: Dict[int, List[float]] = {}
        counts: Dict[int, List[int]] = {}

        for row in rows_copy[1:]:
            if row[idx["Segment"]] != "BASELINE":
                continue
            try:
                trial = int(row[idx["Trial"]])
            except Exception:
                trial = 0
            if trial not in sums:
                sums[trial] = [0.0 for _ in HALL_COLUMNS]
                counts[trial] = [0 for _ in HALL_COLUMNS]
            for i, col in enumerate(HALL_COLUMNS):
                v = self._as_float_or_none(row[idx[col]])
                if v is None:
                    continue
                sums[trial][i] += v
                counts[trial][i] += 1

        baseline: Dict[int, List[float]] = {}
        for trial, values in sums.items():
            baseline[trial] = [
                values[i] / counts[trial][i] if counts[trial][i] > 0 else 0.0
                for i in range(len(HALL_COLUMNS))
            ]
        return baseline

    def _change_rate(self, raw_value, base_value):
        raw = self._as_float_or_none(raw_value)
        base = self._as_float_or_none(base_value)
        if raw is None or base is None or abs(base) < 1e-12:
            return ""
        return (raw - base) / abs(base) * 100.0

    def save_experiment_csvs(self, rows_copy: List[List[Any]]):
        """
        사용자가 정리한 실험용 CSV 형태를 추가 저장한다.

        생성 파일:
            *_raw.csv
                S_name, Timestamp, Axis, Trial, Step, Loadcell, 12ch raw
            *_dataset.csv
                Axis, Loadcell, 12ch 변화율
            *_analysis.csv
                실험 2/4용: raw + baseline 평균 + 변화율을 한 행에 포함
        """
        logging_cfg = self.scenario_cfg.get("logging", {})
        if not bool(logging_cfg.get("save_experiment_csv", False)):
            return

        idx = self._header_index()
        baseline_by_trial = self._compute_baseline_by_trial(rows_copy)
        selected_segments = set(self._selected_segments_for_export())
        dataset_segments = set(self._dataset_segments_for_export())
        analysis_segments = set(self._analysis_segments_for_export())

        raw_header = [
            "S_name", "Timestamp", "Axis", "Trial", "Step", "TargetForce_N", "Loadcell",
            "usb0_count", "usb1_count", "usb0_timestamp", "usb1_timestamp",
            *HALL_COLUMNS,
        ]
        # v0.6.5-exp3: mixed schedule에서는 target step이 섞이므로
        # dataset에도 원래 목표값(TargetForce_N)과 Step을 남긴다.
        # Loadcell은 target이 아니라 실제 로드셀 표시값이다.
        dataset_header = [
            "Axis", "Trial", "Step", "TargetForce_N", "Loadcell",
            "usb0_count", "usb1_count", "usb0_timestamp", "usb1_timestamp",
            *[f"{c} 변화율" for c in HALL_COLUMNS],
        ]
        analysis_header = [
            "S_name", "Timestamp", "Axis", "Trial", "Step", "TargetForce_N", "Loadcell",
            "usb0_count", "usb1_count", "usb0_timestamp", "usb1_timestamp",
            *HALL_COLUMNS,
            *[f"{c} Base 평균" for c in HALL_COLUMNS],
            *[f"{c} 변화율" for c in HALL_COLUMNS],
        ]

        raw_rows = [raw_header]
        dataset_rows = [dataset_header]
        analysis_rows = [analysis_header]

        for row in rows_copy[1:]:
            segment = row[idx["Segment"]]
            include_raw = segment in selected_segments
            include_dataset = segment in dataset_segments
            include_analysis = segment in analysis_segments
            if not (include_raw or include_dataset or include_analysis):
                continue

            try:
                trial = int(row[idx["Trial"]])
            except Exception:
                trial = 0

            base_values = baseline_by_trial.get(trial)
            if base_values is None:
                # trial별 baseline이 없으면 전체 baseline 중 첫 번째를 fallback으로 사용
                base_values = next(iter(baseline_by_trial.values()), [0.0 for _ in HALL_COLUMNS])

            hall_raw = [row[idx[col]] for col in HALL_COLUMNS]
            change_values = [
                self._change_rate(hall_raw[i], base_values[i])
                for i in range(len(HALL_COLUMNS))
            ]

            axis = row[idx["Axis"]]
            step = row[idx["Step"]]
            target_force = row[idx["Target Force_N"]]
            loadcell = row[idx["Display Force_N"]] if row[idx["Display Force_N"]] != "" else row[idx["usb0_force"]]
            usb0_count = row[idx["usb0_count"]]
            usb1_count = row[idx["usb1_count"]]
            usb0_timestamp = row[idx["usb0_timestamp"]]
            usb1_timestamp = row[idx["usb1_timestamp"]]
            common = [
                row[idx["S_name"]],
                row[idx["Time(s)"]],
                axis,
                trial,
                step,
                target_force,
                loadcell,
                usb0_count,
                usb1_count,
                usb0_timestamp,
                usb1_timestamp,
            ]

            if include_raw:
                raw_rows.append([*common, *hall_raw])
            if include_dataset:
                dataset_rows.append([axis, trial, step, target_force, loadcell, usb0_count, usb1_count, usb0_timestamp, usb1_timestamp, *change_values])
            if include_analysis:
                analysis_rows.append([*common, *hall_raw, *base_values, *change_values])

        root, ext = os.path.splitext(self.output_path)
        paths_rows = [
            (f"{root}_raw.csv", raw_rows),
            (f"{root}_dataset.csv", dataset_rows),
            (f"{root}_analysis.csv", analysis_rows),
        ]
        for path, rows in paths_rows:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerows(rows)
            print(f"[CSV] 실험용 추가 저장: {path} rows={max(0, len(rows)-1)}")

        if bool(logging_cfg.get("exp3_split_dataset_by_axis", False)):
            self._save_exp3_split_dataset_files(root, dataset_rows)


    def _save_exp3_split_dataset_files(self, root: str, dataset_rows: List[List[Any]]):
        """Save EXP3 learning datasets split by Axis and Step.

        Output structure:
            <ResultRoot>_exp3_dataset/
              +Mx/+Mx_ALL_dataset.csv
              +Mx/+Mx_0.2N_dataset.csv
              ...

        The normal *_dataset.csv is still saved unchanged.
        """
        if len(dataset_rows) <= 1:
            return

        header = dataset_rows[0]
        try:
            axis_i = header.index("Axis")
            step_i = header.index("Step")
        except ValueError:
            print("[CSV] EXP3 split skip: dataset header has no Axis/Step")
            return

        out_root = f"{root}_exp3_dataset"
        os.makedirs(out_root, exist_ok=True)

        axis_groups: Dict[str, List[List[Any]]] = {}
        step_groups: Dict[tuple, List[List[Any]]] = {}

        for row in dataset_rows[1:]:
            axis = str(row[axis_i]) if axis_i < len(row) else "unknown"
            step = str(row[step_i]) if step_i < len(row) else "unknown"
            axis_groups.setdefault(axis, []).append(row)
            step_groups.setdefault((axis, step), []).append(row)

        def write_csv(path: str, rows: List[List[Any]]):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)

        for axis, rows in sorted(axis_groups.items()):
            axis_dir = os.path.join(out_root, _safe_path_part(axis))
            all_path = os.path.join(axis_dir, f"{_safe_path_part(axis)}_ALL_dataset.csv")
            write_csv(all_path, rows)
            print(f"[CSV] EXP3 axis dataset: {all_path} rows={len(rows)}")

        for (axis, step), rows in sorted(step_groups.items()):
            axis_dir = os.path.join(out_root, _safe_path_part(axis))
            step_path = os.path.join(axis_dir, f"{_safe_path_part(step)}_dataset.csv")
            write_csv(step_path, rows)
            print(f"[CSV] EXP3 step dataset: {step_path} rows={len(rows)}")

    # Compatibility helpers for old call sites
    def add_row(self, row: List[Any]):
        with self.rows_lock:
            self.rows.append(row)

    def add_sample(self, *args, **kwargs):
        self.add_row(self.build_row(*args, **kwargs))

    def commit_rows(self, buffered_rows: List[List[Any]]):
        with self.rows_lock:
            self.rows.extend(buffered_rows)

    def discard_rows(self, buffered_rows: List[List[Any]]):
        buffered_rows.clear()

    def save(self):
        self.stop_background()
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with self.rows_lock:
            rows_copy = list(self.rows)
        with open(self.output_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(rows_copy)
        print(f"[CSV] 저장 완료: {self.output_path}")
        print(f"[CSV] 저장 행 수(헤더 제외): {max(0, len(rows_copy) - 1)}")
        self.save_experiment_csvs(rows_copy)
