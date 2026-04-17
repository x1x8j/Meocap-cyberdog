#!/usr/bin/env python3
from __future__ import annotations

import math
import signal
import sys
import time
from pathlib import Path

import rclpy

from config import parse_args

RACE_MOTION_DIR = Path(__file__).resolve().parents[1] / "race_motion"
if str(RACE_MOTION_DIR) not in sys.path:
    sys.path.insert(0, str(RACE_MOTION_DIR))

from controller import RobotCtrl, initialize_motion_state  # noqa: E402
from localization import OdomPoseNode  # noqa: E402


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_rad(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _inner_loop_points() -> list[tuple[float, float]]:
    return [
        (-6.8, -2.2),
        (6.8, -2.2),
        (6.8, 2.35),
        (-6.8, 2.35),
    ]


def _nearest_index(x: float, y: float, points: list[tuple[float, float]]) -> int:
    best_i = 0
    best_d = 1e9
    for i, (tx, ty) in enumerate(points):
        d = math.hypot(tx - x, ty - y)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def main() -> None:
    args = parse_args()
    interval = 1.0 / max(1.0, float(args.loop_hz))

    rclpy.init()
    pose_node = OdomPoseNode(
        odom_topic=args.odom_topic,
        pose_source=args.pose_source,
        lcm_uri=args.lcm_pose_uri,
        lcm_channel=args.lcm_pose_channel,
    )
    ctrl = RobotCtrl(args.cmd_uri, args.resp_uri, args.cmd_channel, args.resp_channel)

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print("[rehab] started (pure fixed loop)")

    initialize_motion_state(ctrl, warmup_seconds=args.warmup_seconds, gait_id=args.gait_id)

    points = _inner_loop_points()
    rclpy.spin_once(pose_node, timeout_sec=0.1)
    p = pose_node.snapshot()
    target_idx = _nearest_index(p.x, p.y, points)

    try:
        while running:
            loop_start = time.time()

            rclpy.spin_once(pose_node, timeout_sec=0.0)
            ctrl.pump_response(4)
            pose = pose_node.snapshot()

            tx, ty = points[target_idx]
            dist = math.hypot(tx - pose.x, ty - pose.y)
            if dist <= max(0.25, args.switch_radius):
                target_idx = (target_idx + 1) % len(points)
                tx, ty = points[target_idx]
                dist = math.hypot(tx - pose.x, ty - pose.y)

            target_heading = math.atan2(ty - pose.y, tx - pose.x)
            heading_err = _wrap_rad(target_heading - pose.yaw)

            yaw_cmd = _clamp(
                args.waypoint_heading_kp * heading_err,
                -abs(args.waypoint_max_yaw_rate),
                abs(args.waypoint_max_yaw_rate),
            )

            speed = min(float(args.target_speed), float(args.waypoint_cruise_speed))
            abs_herr = abs(heading_err)
            if abs_herr > 0.55:
                speed = 0.0
            elif abs_herr > 0.35:
                speed *= 0.45
            elif abs_herr > 0.20:
                speed *= 0.70
            if dist < 0.9:
                speed *= 0.82
            speed = max(0.0, speed)

            ctrl.send_locomotion(
                vel_x=speed,
                yaw_rate=yaw_cmd,
                gait_id=args.gait_id,
                duration_ms=180,
                step_height=args.default_step_height,
            )

            print(
                f"[rehab] fixed_loop target#{target_idx}=({tx:.2f},{ty:.2f}) "
                f"pose=({pose.x:.2f},{pose.y:.2f},{pose.yaw:.3f}) dist={dist:.2f} "
                f"th={target_heading:.3f} herr={heading_err:.3f} vel={speed:.3f} yaw={yaw_cmd:.3f}"
            )

            elapsed = time.time() - loop_start
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        try:
            ctrl.send_locomotion(
                vel_x=0.0,
                yaw_rate=0.0,
                gait_id=args.gait_id,
                duration_ms=220,
                step_height=args.default_step_height,
            )
        except Exception:
            pass

        ctrl.close()
        pose_node.destroy_node()
        rclpy.shutdown()
        print("[rehab] stopped")


if __name__ == "__main__":
    main()
