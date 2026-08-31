#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import rclpy

from probe_app.config import ProbeConfig
from probe_app.moveit_robot import MoveItRobot


def safe_filename(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in text)


def pose_to_dict(pose):
    return {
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


def main():
    parser = argparse.ArgumentParser(description="Save current TCP pose for EXP2 scenario")
    parser.add_argument("pose_name", help="e.g. pose_Fz, pose_Fx_pos")
    parser.add_argument("--base-frame", default="base")
    parser.add_argument("--ee-link", default="tool0")
    parser.add_argument("--yes", action="store_true", help="overwrite without prompt")
    args = parser.parse_args()

    pose_dir = PROJECT_ROOT / "config" / "home_poses"
    pose_dir.mkdir(parents=True, exist_ok=True)
    path = pose_dir / f"home_pose_{safe_filename(args.pose_name)}.json"
    if path.exists() and not args.yes:
        answer = input(f"{path} already exists. Overwrite? [y/N]: ").strip().lower()
        if answer != "y":
            print("취소")
            return

    config = ProbeConfig(base_frame=args.base_frame, ee_link=args.ee_link)

    rclpy.init()
    robot = None
    try:
        robot = MoveItRobot(config)
        robot.spin_for_tf_init(seconds=2.0)
        pose = robot.get_current_pose()
        if pose is None:
            raise RuntimeError("current pose 읽기 실패")
        with path.open("w", encoding="utf-8") as f:
            json.dump(pose_to_dict(pose), f, indent=2)
        print(f"[OK] saved: {path}")
    finally:
        if robot is not None:
            robot.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
