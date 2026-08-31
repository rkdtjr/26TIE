#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
import time
import serial


def trunc_01(value: float) -> float:
    sign = -1.0 if value < 0 else 1.0
    return sign * (int(abs(value) * 10.0) / 10.0)


def parse_loadcell_line(line: str):
    line = line.strip()

    if len(line) >= 14 and len(line) > 6 and line[6] in ["+", "-"]:
        sign = line[6]
        number_text = line[7:14].strip()
        try:
            return trunc_01(float(sign + number_text))
        except ValueError:
            pass

    nums = re.findall(r"[-+]?\d*\.?\d+", line)
    if nums:
        try:
            return trunc_01(float(nums[-1]))
        except ValueError:
            return None
    return None


def main():
    parser = argparse.ArgumentParser(description="Check USB0 loadcell stream")
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--timeout", type=float, default=0.02)
    parser.add_argument("--print-all", action="store_true")
    args = parser.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=args.timeout)
    ser.reset_input_buffer()

    print(f"[LOADCELL CHECK] port={args.port}, baud={args.baud}, timeout={args.timeout}")
    print("Ctrl+C 종료")
    print("-" * 60)

    last_val = None
    count = 0
    bad_count = 0
    last_rate_time = time.time()

    try:
        while True:
            raw = ser.read_until(b"\r", size=64)
            if not raw:
                raw = ser.read_until(b"\n", size=64)
            if not raw:
                continue

            line = raw.decode("ascii", errors="ignore").strip()
            if not line:
                continue

            val = parse_loadcell_line(line)
            if val is None:
                bad_count += 1
                continue

            count += 1
            if args.print_all or val != last_val:
                print(f"force={val:.1f} N | raw={line!r}")
                last_val = val

            now = time.time()
            if now - last_rate_time >= 1.0:
                hz = count / (now - last_rate_time)
                print(f"[rate] {hz:.1f} Hz | bad={bad_count} | latest={val:.1f} N")
                count = 0
                bad_count = 0
                last_rate_time = now

    except KeyboardInterrupt:
        print("\n종료")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
