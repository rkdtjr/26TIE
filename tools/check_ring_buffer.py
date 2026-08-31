#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick check for Gen2 sensor ring buffer and sample_id/count updates."""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from probe_app.loadcell_reader import MultiSensorReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loadcell-port", default="/dev/ttyUSB0")
    parser.add_argument("--mre-port", default="/dev/ttyUSB1")
    parser.add_argument("--loadcell-baud", type=int, default=115200)
    parser.add_argument("--mre-baud", type=int, default=460800)
    parser.add_argument("--no-mre", action="store_true")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--print-interval", type=float, default=0.5)
    args = parser.parse_args()

    configs = {
        "usb0": {
            "port": args.loadcell_port,
            "baud": args.loadcell_baud,
            "parse_mode": "loadcell",
            "columns": ["force"],
            "buffer_size": 5000,
            "max_abs_value": 100.0,
            "max_jump": 50.0,
        }
    }
    if not args.no_mre:
        configs["usb1"] = {
            "port": args.mre_port,
            "baud": args.mre_baud,
            "parse_mode": "csv_all",
            "columns": [f"ch{i}" for i in range(12)],
            "buffer_size": 5000,
        }

    sensors = MultiSensorReader(configs)
    try:
        print(f"[CHECK] collecting for {args.duration:.1f}s ...")
        start = time.time()
        last_counts = {}
        last_rejected = {}

        while time.time() - start < args.duration:
            snap = sensors.get_snapshot()
            line = []

            for name, sample in snap.items():
                reader = sensors.readers[name]

                prev_count = last_counts.get(name, sample.count)
                delta_count = sample.count - prev_count
                last_counts[name] = sample.count

                prev_rej = last_rejected.get(name, reader.rejected_count)
                delta_rej = reader.rejected_count - prev_rej
                last_rejected[name] = reader.rejected_count

                line.append(
                    f"{name}: count={sample.count}, d={delta_count}, "
                    f"value={sample.value}, raw={sample.raw[:50]!r}, "
                    f"rejected={reader.rejected_count}, rd={delta_rej}, "
                    f"last_rej={getattr(reader, 'last_rejected_raw', '')[:50]!r}, "
                    f"reason={getattr(reader, 'last_rejected_reason', '')}"
                )

            print(" | ".join(line))
            time.sleep(max(0.05, args.print_interval))

        for name in configs:
            recent = sensors.get_recent_unique(name, 20)
            counts = [s.count for s in recent]
            values = [s.value for s in recent]
            timestamps = [round(s.timestamp, 3) for s in recent]
            print(f"\n[{name}] recent unique samples={len(recent)}")
            print(f"counts={counts}")
            print(f"values={values}")
            print(f"timestamps={timestamps}")
    finally:
        sensors.stop()


if __name__ == "__main__":
    main()
