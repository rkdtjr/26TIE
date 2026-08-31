#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Small TCP-offset wobble test with fixed pivot and keep-alive wait."""

import argparse
import math
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Pose

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from probe_app.config import ProbeConfig
from probe_app.moveit_robot import MoveItRobot
from probe_app.quaternion_utils import QuaternionUtils


def clone_pose(pose: Pose) -> Pose:
    out = Pose()
    out.position.x = pose.position.x
    out.position.y = pose.position.y
    out.position.z = pose.position.z
    out.orientation.x = pose.orientation.x
    out.orientation.y = pose.orientation.y
    out.orientation.z = pose.orientation.z
    out.orientation.w = pose.orientation.w
    return out


def get_q(pose: Pose):
    return (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)


def set_q(pose: Pose, q):
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q


def create_pivot_wobble_waypoints(initial_pose: Pose, tcp_offset_tool, tilt_deg: float, steps: int, reference: str):
    steps = max(8, int(steps))
    tilt_rad = math.radians(float(tilt_deg))
    q_initial = get_q(initial_pose)
    offset_initial_base = QuaternionUtils.rotate_vector(q_initial, tcp_offset_tool)
    pivot_base = (
        initial_pose.position.x + offset_initial_base[0],
        initial_pose.position.y + offset_initial_base[1],
        initial_pose.position.z + offset_initial_base[2],
    )
    waypoints = [clone_pose(initial_pose)]
    for i in range(steps + 1):
        phi = 2.0 * math.pi * (i / steps)
        axis_tool = (math.cos(phi), math.sin(phi), 0.0)
        q_delta = QuaternionUtils.from_axis_angle(axis_tool, tilt_rad)
        if reference.lower() == "tool":
            q_target = QuaternionUtils.multiply(q_initial, q_delta)
        else:
            q_target = QuaternionUtils.multiply(q_delta, q_initial)
        offset_target_base = QuaternionUtils.rotate_vector(q_target, tcp_offset_tool)
        target = Pose()
        target.position.x = pivot_base[0] - offset_target_base[0]
        target.position.y = pivot_base[1] - offset_target_base[1]
        target.position.z = pivot_base[2] - offset_target_base[2]
        set_q(target, q_target)
        waypoints.append(target)
    waypoints.append(clone_pose(initial_pose))
    return waypoints, pivot_base


def main():
    parser = argparse.ArgumentParser(description="Small TCP offset wobble test")
    parser.add_argument("--tcp-x", type=float, default=0.0)
    parser.add_argument("--tcp-y", type=float, default=0.0)
    parser.add_argument("--tcp-z", type=float, default=0.038)
    parser.add_argument("--tilt-deg", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--reference", choices=["tool", "base"], default="tool")
    parser.add_argument("--base-frame", default="base")
    parser.add_argument("--ee-link", default="tool0")
    parser.add_argument("--move-group", default="ur_manipulator")
    parser.add_argument("--max-step", type=float, default=0.001)
    parser.add_argument("--min-fraction", type=float, default=0.9)
    parser.add_argument("--vel-scale", type=float, default=0.1)
    parser.add_argument("--acc-scale", type=float, default=0.1)
    parser.add_argument("--no-confirm", action="store_true")
    args = parser.parse_args()

    if abs(args.tilt_deg) > 5.0:
        print("[ERROR] --tilt-deg is a cone tilt, not full-circle angle. Use 0.5~2.0 deg first.")
        return

    config = ProbeConfig(
        base_frame=args.base_frame,
        ee_link=args.ee_link,
        move_group=args.move_group,
        max_step=args.max_step,
        min_fraction=args.min_fraction,
        vel_scale=args.vel_scale,
        acc_scale=args.acc_scale,
        rotate_about_tcp_tip=True,
        tcp_offset_x=args.tcp_x,
        tcp_offset_y=args.tcp_y,
        tcp_offset_z=args.tcp_z,
    )

    rclpy.init()
    robot = None
    try:
        robot = MoveItRobot(config)
        robot.spin_for_tf_init(seconds=2.0)
        if not robot.wait_for_moveit():
            print("[ERROR] MoveIt 준비 실패")
            return
        current_pose = robot.get_current_pose()
        if current_pose is None:
            print("[ERROR] current pose 읽기 실패")
            return
        waypoints, pivot = create_pivot_wobble_waypoints(
            current_pose,
            (args.tcp_x, args.tcp_y, args.tcp_z),
            args.tilt_deg,
            args.steps,
            args.reference,
        )
        print("\n[TCP OFFSET WOBBLE TEST]")
        print(f"tcp_offset=({args.tcp_x:.4f}, {args.tcp_y:.4f}, {args.tcp_z:.4f}) m")
        print(f"tilt={args.tilt_deg:.3f}deg, steps={args.steps}, duration={args.duration:.2f}s")
        print(f"fixed pivot_base≈({pivot[0]:.6f}, {pivot[1]:.6f}, {pivot[2]:.6f})")
        for idx in [0, 1, len(waypoints)//2, -1]:
            p = waypoints[idx].position
            print(f"  wp[{idx:>3}] x={p.x:.6f}, y={p.y:.6f}, z={p.z:.6f}")
        if not args.no_confirm:
            input("\nPreview 확인 후 Enter를 누르면 실행합니다. Ctrl+C로 취소: ")
        goal_handle, result_future = robot.start_waypoint_motion(
            waypoints=waypoints,
            duration_sec=args.duration,
            motion_name="TCP_OFFSET_WOBBLE",
        )
        if goal_handle is None or result_future is None:
            print("[ERROR] trajectory 시작 실패")
            return
        wait_s = args.duration + 2.0
        print(f"[WAIT] keep node alive for {wait_s:.1f}s while trajectory executes...")
        start = time.time()
        while rclpy.ok() and time.time() - start < wait_s:
            rclpy.spin_once(robot, timeout_sec=0.02)
            time.sleep(0.002)
        print("[DONE] TCP offset wobble test finished")
    finally:
        if robot is not None:
            robot.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
