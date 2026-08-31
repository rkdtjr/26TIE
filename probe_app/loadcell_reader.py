# -*- coding: utf-8 -*-
"""
Gen2 sensor reader
------------------
- Each serial sensor runs in its own read thread.
- Every accepted sample is stored in a timestamped ring buffer.
- Stable validation should use *unique sensor samples*, not CSV rows.
- Latest snapshot API is kept compatible with the previous project.

Patch notes
-----------
- CR/LF robust serial line reader added.
- Partial lines are NOT returned on timeout, preventing usb1 partial CSV rejects.
- Last rejected raw/reason are stored for check_ring_buffer diagnostics.
"""

import re
import time
import serial
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List


@dataclass
class SensorSample:
    """One sensor sample."""
    values: List[float] = field(default_factory=list)
    timestamp: float = 0.0
    raw: str = ""
    count: int = 0
    valid: bool = True
    reject_reason: str = ""

    @property
    def value(self) -> float:
        if not self.values:
            return 0.0
        return self.values[0]

    def copy(self) -> "SensorSample":
        return SensorSample(
            values=list(self.values),
            timestamp=float(self.timestamp),
            raw=str(self.raw),
            count=int(self.count),
            valid=bool(self.valid),
            reject_reason=str(self.reject_reason),
        )


class SerialSensorReader:
    """
    Threaded serial reader with ring buffer.

    parse_mode:
        loadcell : strict-ish AI-850 style parsing, with guarded fallback.
        csv_all  : comma-separated values, used for 12ch Hall stream.
        first/last/all : compatibility modes.
    """

    def __init__(
        self,
        name: str,
        port_name: str,
        baud_rate: int = 115200,
        parse_mode: str = "last",
        buffer_size: int = 5000,
        max_abs_value: Optional[float] = None,
        max_jump: Optional[float] = None,
    ):
        self.name = name
        self.port_name = port_name
        self.baud_rate = baud_rate
        self.parse_mode = parse_mode
        self.buffer_size = int(buffer_size)
        self.max_abs_value = max_abs_value
        self.max_jump = max_jump

        self.sample = SensorSample()
        self.buffer = deque(maxlen=self.buffer_size)
        self.rejected_count = 0
        self.last_rejected_raw = ""
        self.last_rejected_reason = ""
        self._line_buffer = bytearray()
        self.is_running = True
        self.lock = threading.Lock()

        try:
            self.ser = serial.Serial(
                self.port_name,
                baudrate=self.baud_rate,
                timeout=0.02,
            )
            self.ser.reset_input_buffer()
        except Exception as e:
            print(f"[에러] {self.name} 연결 실패: {self.port_name}, {e}")
            print(f"[힌트] 권한 문제면 실행: sudo chmod 666 {self.port_name}")
            raise SystemExit

        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    @staticmethod
    def _trunc_001(value: float) -> float:
        # Keep loadcell values at 0.01 N resolution.
        # This preserves two decimal places from the serial line instead of
        # truncating to 0.1 N.
        return round(float(value), 2)

    def _parse_loadcell(self, line: str) -> Optional[List[float]]:
        """
        AI-850/loadcell parser.
        Prefer the expected format. Fallback is intentionally guarded so that
        a 12-channel Hall CSV line is not silently interpreted as force.
        """
        line = line.strip()

        # Common AI-850 style: ST,GS,+000.123kg or ST,GS,-    0.105.
        if len(line) >= 14 and len(line) > 6 and line[6] in ["+", "-"]:
            sign = line[6]
            number_text = line[7:14].strip()
            if number_text:
                try:
                    return [self._trunc_001(float(sign + number_text))]
                except ValueError:
                    pass

        # Guard: a Hall stream line usually has many comma-separated numbers.
        # Do not accept that as a loadcell line.
        comma_parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(comma_parts) >= 3:
            return None

        nums = re.findall(r"[-+]?\d*\.?\d+", line)
        if len(nums) == 1:
            return [self._trunc_001(float(nums[0]))]
        if len(nums) == 2 and any(token in line.upper() for token in ["ST", "GS", "KG", "N"]):
            return [self._trunc_001(float(nums[-1]))]
        return None

    def _parse_values(self, line: str) -> Optional[List[float]]:
        line = line.strip()
        try:
            if self.parse_mode == "csv_all":
                parts = line.split(",")
                values = []
                for p in parts:
                    p = p.strip()
                    if p:
                        values.append(float(p))
                return values if values else None

            if self.parse_mode == "loadcell":
                return self._parse_loadcell(line)

            nums = re.findall(r"[-+]?\d*\.?\d+", line)
            if not nums:
                return None
            if self.parse_mode == "first":
                return [float(nums[0])]
            if self.parse_mode == "last":
                return [float(nums[-1])]
            if self.parse_mode == "all":
                return [float(x) for x in nums]
            return [float(nums[-1])]
        except ValueError:
            return None

    def _accept_values(self, values: Optional[List[float]]) -> bool:
        if values is None:
            return False
        if self.name == "usb1" and len(values) != 12:
            return False
        if self.max_abs_value is not None:
            if any(abs(v) > float(self.max_abs_value) for v in values):
                return False
        if self.max_jump is not None and self.sample.values and values:
            if abs(values[0] - self.sample.values[0]) > float(self.max_jump):
                return False
        return True

    def _reject(self, raw: str, reason: str):
        with self.lock:
            self.rejected_count += 1
            self.last_rejected_raw = raw
            self.last_rejected_reason = reason

    def _read_line_robust(self) -> bytes:
        """
        CR/LF both supported.

        Important:
        - Timeout must NOT return a partial line.
        - The partial bytes stay in _line_buffer until CR/LF arrives.
        This prevents usb1 12-channel CSV lines from being parsed as 1~8 value fragments.
        """
        while self.is_running:
            b = self.ser.read(1)

            if not b:
                # timeout: keep partial buffer and wait for the rest of the line
                return b""

            if b in (b"\r", b"\n"):
                if self._line_buffer:
                    raw = bytes(self._line_buffer)
                    self._line_buffer.clear()
                    return raw
                continue

            self._line_buffer.extend(b)

            # abnormal long-line guard
            if len(self._line_buffer) >= 256:
                raw = bytes(self._line_buffer)
                self._line_buffer.clear()
                return raw

        return b""

    def _read_loop(self):
        while self.is_running:
            try:
                raw_line = self._read_line_robust()
                if not raw_line:
                    continue

                decoded = raw_line.decode("ascii", errors="ignore").rstrip("\r\n")
                if not decoded:
                    continue

                values = self._parse_values(decoded)
                if not self._accept_values(values):
                    if values is None:
                        self._reject(decoded, "parse_failed")
                    else:
                        self._reject(decoded, f"accept_failed values={values}")
                    continue

                now = time.time()
                with self.lock:
                    new_count = self.sample.count + 1
                    sample = SensorSample(
                        values=list(values),
                        timestamp=now,
                        raw=decoded,
                        count=new_count,
                        valid=True,
                    )
                    self.sample = sample
                    self.buffer.append(sample.copy())
            except Exception as e:
                self._reject("", f"exception: {e}")
                continue

    def get_latest(self) -> SensorSample:
        with self.lock:
            return self.sample.copy()

    def get_recent(self, n: int) -> List[SensorSample]:
        with self.lock:
            if n <= 0:
                return []
            return [s.copy() for s in list(self.buffer)[-int(n):]]

    def get_window_by_time(self, start_time: float, end_time: float) -> List[SensorSample]:
        with self.lock:
            return [
                s.copy() for s in self.buffer
                if float(start_time) <= s.timestamp <= float(end_time)
            ]

    def stop(self):
        self.is_running = False
        try:
            self.thread.join(timeout=0.5)
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass


class MultiSensorReader:
    """Multi-port threaded reader with latest snapshot and ring-buffer APIs."""

    def __init__(self, sensor_configs: Dict[str, Dict[str, Any]]):
        self.readers: Dict[str, SerialSensorReader] = {}
        for name, cfg in sensor_configs.items():
            self.readers[name] = SerialSensorReader(
                name=name,
                port_name=cfg["port"],
                baud_rate=cfg.get("baud", 115200),
                parse_mode=cfg.get("parse_mode", "last"),
                buffer_size=int(cfg.get("buffer_size", 5000)),
                max_abs_value=cfg.get("max_abs_value"),
                max_jump=cfg.get("max_jump"),
            )

    def get_snapshot(self) -> Dict[str, SensorSample]:
        return {name: reader.get_latest() for name, reader in self.readers.items()}

    def get_value(self, sensor_name: str, index: int = 0) -> float:
        if sensor_name not in self.readers:
            raise KeyError(f"알 수 없는 센서 이름: {sensor_name}")
        sample = self.readers[sensor_name].get_latest()
        if index >= len(sample.values):
            return 0.0
        return sample.values[index]

    def get_recent_unique(self, sensor_name: str, n: int) -> List[SensorSample]:
        if sensor_name not in self.readers:
            return []
        # Reader stores accepted serial samples only; each accepted sample has a unique count.
        return self.readers[sensor_name].get_recent(n)

    def get_window_by_time(self, sensor_name: str, start_time: float, end_time: float) -> List[SensorSample]:
        if sensor_name not in self.readers:
            return []
        return self.readers[sensor_name].get_window_by_time(start_time, end_time)

    def stop(self):
        for reader in self.readers.values():
            reader.stop()
