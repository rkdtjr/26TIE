#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Print Gen2 v0.3 stable policy by axis/target without ROS."""

import argparse


def policy(axis: str, target: float):
    axis_norm = axis.replace("+", "").replace("-", "")
    target_abs = abs(float(target))
    if axis_norm != "Fz" or target_abs <= 10.0:
        return {
            "mode": "exact_display_ratio",
            "window_samples": 30,
            "required_ratio": 0.90,
            "stop_lead": 0.0,
            "note": "non-Fz<=4N and Fz<=10N use exact displayed force ratio",
        }
    if target_abs >= 30.0:
        return {"mode": "avg_span_slope", "tolerance_n": 0.5, "span_limit_n": 0.5, "slope_limit_nps": 0.12, "observe_s": 5.0}
    if target_abs >= 20.0:
        return {"mode": "avg_span_slope", "tolerance_n": 0.4, "span_limit_n": 0.4, "slope_limit_nps": 0.10, "observe_s": 4.0}
    return {"mode": "avg_span_slope", "tolerance_n": 0.3, "span_limit_n": 0.3, "slope_limit_nps": 0.08, "observe_s": 3.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", default="Fz")
    parser.add_argument("--targets", nargs="+", type=float, default=[0.2, 4.0, 10.0, 20.0, 30.0])
    args = parser.parse_args()
    print(f"[Stable policy preview] axis={args.axis}")
    for t in args.targets:
        print(f"target={t:g}N -> {policy(args.axis, t)}")


if __name__ == "__main__":
    main()
