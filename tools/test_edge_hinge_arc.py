#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Gen2 v0.3 edge-hinge arc test.

Purpose:
- Test the Mx/My opposite-edge hinge geometry without running a full force scenario.
- The current indenter tip is treated as the moving edge.
- The opposite edge on the same cell top plane is treated as the hinge axis.
- TCP is fixed to tool0 -> indenter tip, default z=0.038 m.

Example:
    python3 tools/test_edge_hinge_arc.py --axis y --hinge-distance 0.010 --angle-deg 1.0 --duration 8

Reverse direction:
    python3 tools/test_edge_hinge_arc.py --axis y --hinge-distance 0.010 --angle-deg -1.0 --duration 8

If the arc moves the wrong side of the cell, flip edge sign:
    python3 tools/test_edge_hinge_arc.py --axis y --edge-sign -1 --angle-deg 1.0
"""

import argparse
import sys
import time
from pathlib import Path

import rclpy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from probe_app.config import ProbeConfig
from probe_app.moveit_robot import MoveItRobot


def main():
    parser = argparse.ArgumentParser(description="Test Gen2 v0.3 opposite-edge hinge arc")
    parser.add_argument("--axis", default="y", help="hinge axis: x/y/z or rx/ry/rz")
    parser.add_argument("--reference", choices=["base", "tool"], default="base")
    parser.add_argument("--surface-normal-axis", default="z")
    parser.add_argument("--edge-sign", type=float, default=1.0)
    parser.add_argument("--hinge-distance", type=float, default=0.010, help="m, opposite edge axis to current contact edge")
    parser.add_argument("--angle-deg", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--waypoints", type=int, default=12)
    parser.add_argument("--tcp-x", type=float, default=0.0)
    parser.add_argument("--tcp-y", type=float, default=0.0)
    parser.add_argument("--tcp-z", type=float, default=0.038)
    parser.add_argument("--base-frame", default="base")
    parser.add_argument("--ee-link", default="tool0")
    parser.add_argument("--move-group", default="ur_manipulator")
    parser.add_argument("--max-step", type=float, default=0.001)
    parser.add_argument("--min-fraction", type=float, default=0.9)
    parser.add_argument("--vel-scale", type=float, default=0.1)
    parser.add_argument("--acc-scale", type=float, default=0.1)
    parser.add_argument("--no-confirm", action="store_true")
    args = parser.parse_args()

    if abs(args.angle_deg) > 5.0:
        print("[ERROR] --angle-deg is too large for this contact test. Use 0.5~2.0 deg first.")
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

        waypoints = robot.create_edge_hinge_waypoints(
            initial_pose=current_pose,
            axis_name=args.axis,
            total_angle_deg=args.angle_deg,
            reference=args.reference,
            waypoint_count=args.waypoints,
            hinge_distance_m=args.hinge_distance,
            surface_normal_axis=args.surface_normal_axis,
            edge_sign=args.edge_sign,
        )

        print("\n[EDGE HINGE ARC TEST]")
        print(f"axis={args.axis}, angle={args.angle_deg:.3f}deg, hinge_distance={args.hinge_distance*1000:.2f}mm")
        print(f"reference={args.reference}, surface_normal_axis={args.surface_normal_axis}, edge_sign={args.edge_sign}")
        print(f"tcp_offset=({args.tcp_x:.4f}, {args.tcp_y:.4f}, {args.tcp_z:.4f}) m")
        print(f"duration={args.duration:.2f}s, waypoints={args.waypoints}")
        print("\n[WAYPOINT PREVIEW]")
        preview_indices = [0, 1, len(waypoints)//2, len(waypoints)-1]
        for idx in preview_indices:
            p = waypoints[idx].position
            print(f"  wp[{idx:>3}] x={p.x:.6f}, y={p.y:.6f}, z={p.z:.6f}")

        if not args.no_confirm:
            input("\nPreview 확인 후 Enter를 누르면 실행합니다. Ctrl+C로 취소: ")

        goal_handle, result_future = robot.start_edge_hinge_motion(
            axis_name=args.axis,
            angle_deg=args.angle_deg,
            hinge_distance_m=args.hinge_distance,
            duration_sec=args.duration,
            reference=args.reference,
            waypoint_count=args.waypoints,
            surface_normal_axis=args.surface_normal_axis,
            edge_sign=args.edge_sign,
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

        print("[DONE] edge hinge arc test finished")

    finally:
        if robot is not None:
            robot.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
