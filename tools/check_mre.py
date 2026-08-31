#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
import serial


def main():
    parser = argparse.ArgumentParser(description="Check USB1 MRE 12-channel stream")
    parser.add_argument("--port", default="/dev/ttyUSB1")
    parser.add_argument("--baud", type=int, default=460800)
    parser.add_argument("--timeout", type=float, default=0.02)
    args = parser.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=args.timeout)
    ser.reset_input_buffer()

    count = 0
    bad = 0
    latest = None
    last = time.time()

    print(f"[MRE CHECK] port={args.port}, baud={args.baud}, timeout={args.timeout}")
    print("Ctrl+C 종료")
    print("-" * 60)

    try:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 12:
                bad += 1
                continue
            try:
                vals = [float(x.strip()) for x in parts]
            except ValueError:
                bad += 1
                continue
            count += 1
            latest = vals
            now = time.time()
            if now - last >= 1.0:
                hz = count / (now - last)
                print(f"rate={hz:.1f} Hz | bad={bad} | first3={latest[:3]}")
                count = 0
                bad = 0
                last = now
    except KeyboardInterrupt:
        print("\n종료")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
