from __future__ import annotations

from models import MotionCommand, ObstacleState


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def adaptive_forward_angle_deg(
    state: ObstacleState,
    min_forward_angle_deg: float,
    max_forward_angle_deg: float,
) -> float:
    if state.nearest_distance is None:
        return max_forward_angle_deg

    near_factor = clamp((0.60 - state.nearest_distance) / 0.50, 0.0, 1.0)
    open_factor = clamp((state.center_open_ratio - 0.3) / 0.7, 0.0, 1.0)

    ratio = clamp(0.25 + 0.60 * (1.0 - near_factor) + 0.15 * open_factor, 0.0, 1.0)
    return min_forward_angle_deg + (max_forward_angle_deg - min_forward_angle_deg) * ratio


def detect_stair_candidate(
    state: ObstacleState,
    stair_min_distance: float,
    stair_max_distance: float,
    stair_center_close_ratio: float,
    stair_side_balance_tol: float,
    use_imu: bool,
    imu_pitch_min_deg: float,
    imu_pitch_rate_min_dps: float,
    imu_timeout_sec: float,
) -> bool:
    if state.nearest_distance is None:
        return False
    if state.center_clearance <= 0.0:
        return False
    if not (stair_min_distance <= state.center_clearance <= stair_max_distance):
        return False
    if state.center_close_ratio < stair_center_close_ratio:
        return False

    side_delta = abs(state.left_clearance - state.right_clearance)
    if side_delta > stair_side_balance_tol:
        return False

    if not use_imu:
        return True

    if state.imu_age_sec > max(0.05, imu_timeout_sec):
        return False
    if state.imu_pitch_deg is None or state.imu_pitch_rate_dps is None:
        return False

    pitch_cond = abs(state.imu_pitch_deg) >= abs(imu_pitch_min_deg)
    rate_cond = abs(state.imu_pitch_rate_dps) >= abs(imu_pitch_rate_min_dps)
    return pitch_cond or rate_cond


def decide_motion(
    state: ObstacleState,
    target_speed: float,
    safety_margin: float,
    emergency_stop_distance: float,
    emergency_stop_front_angle_deg: float,
    emergency_stop_center_close_ratio: float,
    turn_rate: float,
    min_clearance_to_move: float,
    yellow_avoid_weight: float,
    yellow_center_block_ratio: float,
    yellow_stop_distance: float,
    use_camera: bool,
    vision_timeout_sec: float,
    normal_gait_id: int,
    stair_mode: bool,
    stair_gait_id: int,
    stair_speed: float,
    default_step_height: float,
    stair_step_height: float,
    slab_mode: bool,
    slab_gait_id: int,
    slab_speed: float,
    slab_step_height: float,
    balance_deadband: float,
    avoid_score_deadband: float,
    waypoint_enabled: bool,
    waypoint_pose_ok: bool,
    waypoint_route_done: bool,
    waypoint_off_route: bool,
    waypoint_heading_error: float,
    waypoint_speed_scale: float,
    waypoint_heading_kp: float,
    waypoint_max_yaw_rate: float,
    waypoint_cruise_speed: float,
    waypoint_offroute_behavior: str,
) -> MotionCommand:
    if stair_mode:
        balance = max(-1.0, min(1.0, state.left_clearance - state.right_clearance))
        if abs(balance) < balance_deadband:
            balance = 0.0
        yaw = max(-turn_rate * 0.35, min(turn_rate * 0.35, balance * 0.6))
        return MotionCommand(
            "stair_cross",
            max(0.08, stair_speed),
            yaw,
            320,
            stair_gait_id,
            stair_step_height,
        )

    if slab_mode:
        has_center_scan = state.center_clearance > 0.01
        if has_center_scan:
            balance = max(-1.0, min(1.0, state.left_clearance - state.right_clearance))
            if abs(balance) < balance_deadband:
                balance = 0.0
            yaw = max(-turn_rate * 0.20, min(turn_rate * 0.20, balance * 0.25))
        else:
            yaw = 0.0
        return MotionCommand(
            "slab_cross",
            max(0.12, slab_speed),
            yaw,
            260,
            slab_gait_id,
            slab_step_height,
        )

    waypoint_active = waypoint_enabled and waypoint_pose_ok and (not waypoint_route_done)
    if waypoint_enabled and waypoint_pose_ok and waypoint_route_done:
        return MotionCommand("route_done", 0.0, 0.0, 220, normal_gait_id, default_step_height)

    if state.nearest_distance is None:
        if waypoint_active:
            yaw = clamp(waypoint_heading_error * waypoint_heading_kp, -abs(waypoint_max_yaw_rate), abs(waypoint_max_yaw_rate))
            speed = max(0.10, waypoint_cruise_speed * max(0.2, waypoint_speed_scale))
            if waypoint_off_route and waypoint_offroute_behavior == "stop":
                return MotionCommand("offroute_stop", 0.0, 0.0, 220, normal_gait_id, default_step_height)
            if waypoint_off_route:
                speed *= 0.55
            return MotionCommand("waypoint_track", speed, yaw, 180, normal_gait_id, default_step_height)
        return MotionCommand("search", target_speed * 0.35, 0.0, 180, normal_gait_id, default_step_height)

    vision_ok = (not use_camera) or (state.vision_age_sec <= max(0.05, vision_timeout_sec))
    center_yellow_blocked = vision_ok and state.yellow_center_ratio >= yellow_center_block_ratio
    yellow_too_close = (
        vision_ok
        and state.yellow_distance_m is not None
        and state.yellow_distance_m <= max(0.1, yellow_stop_distance)
    )

    nearest_in_front = (
        state.nearest_angle_deg is not None
        and abs(state.nearest_angle_deg) <= abs(emergency_stop_front_angle_deg)
    )
    front_too_close = (
        state.nearest_distance <= emergency_stop_distance
        and nearest_in_front
        and state.center_close_ratio >= emergency_stop_center_close_ratio
    )

    if front_too_close:
        return MotionCommand("emergency_stop", 0.0, 0.0, 220, normal_gait_id, default_step_height)
    if yellow_too_close:
        return MotionCommand("yellow_stop", 0.0, 0.0, 220, normal_gait_id, default_step_height)

    if waypoint_active:
        yaw = clamp(waypoint_heading_error * waypoint_heading_kp, -abs(waypoint_max_yaw_rate), abs(waypoint_max_yaw_rate))
        speed = max(0.10, waypoint_cruise_speed * max(0.2, waypoint_speed_scale))
        if waypoint_off_route and waypoint_offroute_behavior == "stop":
            return MotionCommand("offroute_stop", 0.0, 0.0, 220, normal_gait_id, default_step_height)
        if waypoint_off_route:
            yaw = clamp(yaw * 1.15, -abs(waypoint_max_yaw_rate), abs(waypoint_max_yaw_rate))
            speed *= 0.55
        if center_yellow_blocked:
            speed *= 0.7
        return MotionCommand("waypoint_track", speed, yaw, 180, normal_gait_id, default_step_height)

    center_viable = (
        state.center_clearance >= min_clearance_to_move
        and state.center_open_ratio >= 0.45
        and not center_yellow_blocked
    )

    if center_viable:
        balance = max(-1.0, min(1.0, state.left_clearance - state.right_clearance))
        if abs(balance) < balance_deadband:
            balance = 0.0
        yaw = max(-turn_rate * 0.45, min(turn_rate * 0.45, balance * 0.5))
        speed_scale = max(0.5, min(1.0, state.center_clearance / max(min_clearance_to_move, 0.05)))
        if vision_ok:
            speed_scale *= max(0.2, 1.0 - min(1.0, state.yellow_center_ratio * yellow_avoid_weight))
        return MotionCommand(
            "go_gap_center",
            target_speed * speed_scale,
            yaw,
            180,
            normal_gait_id,
            default_step_height,
        )

    open_left_score = state.left_clearance * (0.4 + state.left_open_ratio)
    open_right_score = state.right_clearance * (0.4 + state.right_open_ratio)

    if vision_ok:
        open_left_score -= yellow_avoid_weight * state.yellow_left_ratio
        open_right_score -= yellow_avoid_weight * state.yellow_right_ratio

    score_delta = open_left_score - open_right_score
    if abs(score_delta) <= avoid_score_deadband:
        return MotionCommand(
            "avoid_forward",
            max(0.10, target_speed * 0.25),
            0.0,
            220,
            normal_gait_id,
            default_step_height,
        )

    choose_left = score_delta > 0.0
    yaw = abs(turn_rate) if choose_left else -abs(turn_rate)

    if front_too_close and max(open_left_score, open_right_score) < safety_margin * 0.65:
        return MotionCommand("emergency_stop", 0.0, 0.0, 220, normal_gait_id, default_step_height)

    return MotionCommand(
        "avoid_turn",
        max(0.12, target_speed * 0.3),
        yaw,
        280,
        normal_gait_id,
        default_step_height,
    )
