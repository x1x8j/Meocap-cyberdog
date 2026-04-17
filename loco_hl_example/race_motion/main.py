#!/usr/bin/env python3
from __future__ import annotations

import math
import signal
import time
from dataclasses import dataclass
from typing import Callable

import rclpy

from config import parse_args
from controller import RobotCtrl, initialize_motion_state
from localization import OdomPoseNode, PoseState
from models import ActionSpec, build_default_actions


@dataclass
class Segment:
    name: str
    drive_heading_deg: float
    forward_speed: float
    stop_when: Callable[[PoseState, PoseState], bool]



def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))



def wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0



def yaw_rad_to_deg(yaw_rad: float) -> float:
    return math.degrees(float(yaw_rad))



def wrap_360(deg: float) -> float:
    return deg % 360.0



def projected_distance(start_pose: PoseState, pose: PoseState, heading_deg: float) -> float:
    h = math.radians(float(heading_deg))
    dx = float(pose.x - start_pose.x)
    dy = float(pose.y - start_pose.y)
    return dx * math.cos(h) + dy * math.sin(h)



def cross_track_error(start_pose: PoseState, pose: PoseState, heading_deg: float) -> float:
    h = math.radians(float(heading_deg))
    dx = float(pose.x - start_pose.x)
    dy = float(pose.y - start_pose.y)
    return -dx * math.sin(h) + dy * math.cos(h)



def execute_heading_hold_step(
    ctrl: RobotCtrl,
    actions: dict[int, ActionSpec],
    gait_id: int,
    step_height: float,
    pose: PoseState,
    target_heading_deg: float,
    forward_speed: float,
    heading_kp: float,
    heading_yaw_max: float,
) -> tuple[float, float]:
    heading_deg = yaw_rad_to_deg(pose.yaw)
    heading_err = wrap_deg(target_heading_deg - heading_deg)
    yaw_cmd = clamp(heading_kp * heading_err, -abs(heading_yaw_max), abs(heading_yaw_max))

    spec = actions[2]
    ctrl.send_locomotion(
        vel_x=max(0.18, float(forward_speed)),
        vel_y=spec.vel_y,
        yaw_rate=yaw_cmd,
        gait_id=gait_id,
        duration_ms=0,
        step_height=step_height,
    )
    return heading_err, yaw_cmd



def ensure_locomotion_mode(ctrl: RobotCtrl, args, timeout_s: float = 8.0) -> bool:
    deadline = time.time() + max(1.0, timeout_s)
    while time.time() < deadline:
        ctrl.pump_response(20)
        mode = int(ctrl.latest_response().get("mode", -1))
        if mode == 11:
            ctrl.send_locomotion(
                vel_x=0.06,
                yaw_rate=0.0,
                gait_id=args.gait_id,
                duration_ms=180,
                step_height=args.default_step_height,
            )
            return True
        if mode == 7:
            ctrl.send_mode_command(mode=12, gait_id=0, duration_ms=320)
            time.sleep(0.08)
            ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=220)
            ctrl.send_locomotion(
                vel_x=0.06,
                yaw_rate=0.0,
                gait_id=args.gait_id,
                duration_ms=180,
                step_height=args.default_step_height,
            )
        else:
            ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=220)
        time.sleep(0.12)
    return False


def run_segment(
    ctrl: RobotCtrl,
    odom_node: OdomPoseNode,
    actions: dict[int, ActionSpec],
    start_pose: PoseState,
    segment: Segment,
    args,
    running_ref: Callable[[], bool],
) -> None:
    interval = 1.0 / max(1.0, args.loop_hz)
    last_realign = 0.0

    hard_realign_hits = 0

    while running_ref():
        loop_start = time.time()
        rclpy.spin_once(odom_node, timeout_sec=0.0)
        ctrl.pump_response(4)
        pose = odom_node.snapshot()

        if segment.stop_when(start_pose, pose):
            ctrl.execute(0, actions)
            break

        response = ctrl.latest_response()
        mode = int(response.get("mode", -1))
        if mode != 11:
            if mode == 7:
                ctrl.send_mode_command(mode=12, gait_id=0, duration_ms=320)
                time.sleep(0.08)
                ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=220)
                ctrl.send_locomotion(
                    vel_x=0.06,
                    yaw_rate=0.0,
                    gait_id=args.gait_id,
                    duration_ms=180,
                    step_height=args.default_step_height,
                )
                recover_action = "send_stand_then_walk"
            elif mode == 12:
                ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=220)
                ctrl.send_locomotion(
                    vel_x=0.06,
                    yaw_rate=0.0,
                    gait_id=args.gait_id,
                    duration_ms=180,
                    step_height=args.default_step_height,
                )
                recover_action = "send_walk_plus_tiny_forward"
            elif mode == 9:
                ctrl.send_mode_command(mode=12, gait_id=0, duration_ms=420)
                time.sleep(0.10)
                ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=260)
                ctrl.send_locomotion(
                    vel_x=0.05,
                    yaw_rate=0.0,
                    gait_id=args.gait_id,
                    duration_ms=180,
                    step_height=args.default_step_height,
                )
                recover_action = "mode9_reset_stand_then_walk"
            else:
                ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=220)
                recover_action = "send_walk"

            print(
                f"[race] phase={segment.name} waiting locomotion mode={mode} recover={recover_action}"
            )
            elapsed = time.time() - loop_start
            if elapsed < interval:
                time.sleep(interval - elapsed)
            continue

        heading_deg = yaw_rad_to_deg(pose.yaw)
        cte = cross_track_error(start_pose, pose, segment.drive_heading_deg)
        cte_gain = 18.0
        cte_limit_deg = 10.0
        cte_heading_deg = clamp(cte * cte_gain, -cte_limit_deg, cte_limit_deg)
        target_heading_with_cte = wrap_360(segment.drive_heading_deg - cte_heading_deg)
        heading_err = wrap_deg(target_heading_with_cte - heading_deg)
        now = time.time()

        if abs(heading_err) > abs(args.heading_hard_error_deg):
            hard_realign_hits += 1
        else:
            hard_realign_hits = 0

        if hard_realign_hits >= 3:
            ctrl.execute(0, actions)
            ok = ctrl.turn_to_angle(
                target_deg=target_heading_with_cte,
                actions=actions,
                pose_getter=odom_node.snapshot,
                tolerance_deg=args.turn_tolerance_deg,
                timeout_s=8.0,
            )
            print(
                f"[race] phase={segment.name} hard_realign err={heading_err:.2f} cte={cte:.3f} ok={ok}"
            )
            last_realign = now
            hard_realign_hits = 0
            continue

        if now - last_realign >= max(0.2, args.realign_period_sec):
            if abs(heading_err) > max(2.0, args.turn_tolerance_deg):
                ctrl.turn_to_angle(
                    target_deg=target_heading_with_cte,
                    actions=actions,
                    pose_getter=odom_node.snapshot,
                    tolerance_deg=args.turn_tolerance_deg,
                    timeout_s=4.0,
                )
            last_realign = now

        heading_err, yaw_cmd = execute_heading_hold_step(
            ctrl=ctrl,
            actions=actions,
            gait_id=args.gait_id,
            step_height=args.default_step_height,
            pose=pose,
            target_heading_deg=target_heading_with_cte,
            forward_speed=segment.forward_speed,
            heading_kp=args.heading_kp,
            heading_yaw_max=args.heading_yaw_max,
        )

        print(
            f"[race] phase={segment.name} pose=({pose.x:.2f},{pose.y:.2f},{heading_deg:.1f}deg) "
            f"target={target_heading_with_cte:.1f} base={segment.drive_heading_deg:.1f} cte={cte:.3f} "
            f"err={heading_err:.2f} yaw_cmd={yaw_cmd:.3f}"
        )

        elapsed = time.time() - loop_start
        if elapsed < interval:
            time.sleep(interval - elapsed)



def build_race_default_segments(start_pose: PoseState, args) -> list[Segment]:
    _ = start_pose
    heading_to_stone = 0.0
    heading_after_left = 90.0

    return [
        Segment(
            name="straight_to_stone",
            drive_heading_deg=heading_to_stone,
            forward_speed=args.forward_speed,
            stop_when=lambda s, p: projected_distance(s, p, heading_to_stone) >= 2.6,
        ),
        Segment(
            name="stone_cross",
            drive_heading_deg=heading_to_stone,
            forward_speed=args.slow_forward_speed,
            stop_when=lambda s, p: projected_distance(s, p, heading_to_stone) >= 0.7,
        ),
        Segment(
            name="turn_left_90",
            drive_heading_deg=heading_after_left,
            forward_speed=0.0,
            stop_when=lambda s, p: False,
        ),
        Segment(
            name="north_straight",
            drive_heading_deg=heading_after_left,
            forward_speed=args.forward_speed,
            stop_when=lambda s, p: projected_distance(s, p, heading_after_left) >= 4.8,
        ),
    ]



def main() -> None:
    args = parse_args()
    rclpy.init()

    ctrl = RobotCtrl(args.cmd_uri, args.resp_uri, args.cmd_channel, args.resp_channel)
    odom_node = OdomPoseNode(
        odom_topic=args.odom_topic,
        pose_source=args.pose_source,
        lcm_uri=args.lcm_pose_uri,
        lcm_channel=args.lcm_pose_channel,
    )

    actions = build_default_actions(
        gait_id=args.gait_id,
        step_height=args.default_step_height,
        turn_rate=args.turn_rate,
        forward_speed=args.forward_speed,
        slow_forward_speed=args.slow_forward_speed,
    )

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print("[race] started")
    print(
        f"[race] pose_source={args.pose_source} pose_channel={args.lcm_pose_channel} "
        f"cmd={args.cmd_channel}/{args.resp_channel}"
    )

    initialize_motion_state(ctrl, warmup_seconds=args.warmup_seconds, gait_id=args.gait_id)
    ctrl.execute(1, actions)
    time.sleep(0.5)

    locomotion_ready = ensure_locomotion_mode(ctrl, args, timeout_s=10.0)
    print(f"[race] locomotion_handshake_ready={locomotion_ready}")

    rclpy.spin_once(odom_node, timeout_sec=0.05)
    start_pose = odom_node.snapshot()
    start_heading = yaw_rad_to_deg(start_pose.yaw)
    print(f"[race] start pose=({start_pose.x:.2f},{start_pose.y:.2f},{start_heading:.1f}deg)")

    if args.phase_script == "race_default":
        segments = build_race_default_segments(start_pose, args)
    else:
        segments = []

    try:
        for seg in segments:
            if not running:
                break
            if seg.name.startswith("turn"):
                ok = ctrl.turn_to_angle(
                    target_deg=seg.drive_heading_deg,
                    actions=actions,
                    pose_getter=odom_node.snapshot,
                    tolerance_deg=args.turn_tolerance_deg,
                    timeout_s=10.0,
                )
                print(f"[race] phase={seg.name} turn ok={ok}")
                continue

            seg_start = odom_node.snapshot()
            run_segment(
                ctrl=ctrl,
                odom_node=odom_node,
                actions=actions,
                start_pose=seg_start,
                segment=seg,
                args=args,
                running_ref=lambda: running,
            )

        ctrl.execute(0, actions)
    finally:
        try:
            ctrl.execute(0, actions)
        except Exception:
            pass
        ctrl.close()
        odom_node.destroy_node()
        rclpy.shutdown()
        print("[race] stopped")


if __name__ == "__main__":
    main()
