from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ObstacleState:
    nearest_distance: float | None = None
    nearest_angle_deg: float | None = None
    left_clearance: float = 0.0
    center_clearance: float = 0.0
    right_clearance: float = 0.0
    left_open_ratio: float = 0.0
    center_open_ratio: float = 0.0
    right_open_ratio: float = 0.0
    center_close_ratio: float = 0.0
    yellow_left_ratio: float = 0.0
    yellow_center_ratio: float = 0.0
    yellow_right_ratio: float = 0.0
    yellow_distance_m: float | None = None
    slab_left_ratio: float = 0.0
    slab_center_ratio: float = 0.0
    slab_right_ratio: float = 0.0
    slab_distance_m: float | None = None
    vision_age_sec: float = 1e9
    imu_pitch_deg: float | None = None
    imu_pitch_rate_dps: float | None = None
    imu_age_sec: float = 0.0
    used_forward_angle_deg: float = 0.0
    stamp_sec: float = 0.0


@dataclass
class MotionCommand:
    action: str
    vel_x: float
    yaw_rate: float
    duration_ms: int
    gait_id: int
    step_height: float


@dataclass
class ActionSpec:
    name: str
    mode: int
    gait_id: int
    vel_x: float = 0.0
    vel_y: float = 0.0
    yaw_rate: float = 0.0
    step_height: float = 0.06
    duration_ms: int = 180


def build_default_actions(
    gait_id: int,
    step_height: float,
    turn_rate: float,
    forward_speed: float,
    slow_forward_speed: float,
) -> dict[int, ActionSpec]:
    return {
        0: ActionSpec("stop", mode=11, gait_id=gait_id, vel_x=0.0, yaw_rate=0.0, step_height=step_height, duration_ms=200),
        1: ActionSpec("stand", mode=12, gait_id=0, duration_ms=400),
        2: ActionSpec("forward", mode=11, gait_id=gait_id, vel_x=forward_speed, yaw_rate=0.0, step_height=step_height, duration_ms=180),
        3: ActionSpec("turn_left", mode=11, gait_id=gait_id, vel_x=0.0, yaw_rate=abs(turn_rate), step_height=step_height, duration_ms=180),
        4: ActionSpec("turn_right", mode=11, gait_id=gait_id, vel_x=0.0, yaw_rate=-abs(turn_rate), step_height=step_height, duration_ms=180),
        10: ActionSpec("forward_slow", mode=11, gait_id=gait_id, vel_x=slow_forward_speed, yaw_rate=0.0, step_height=step_height, duration_ms=180),
    }
