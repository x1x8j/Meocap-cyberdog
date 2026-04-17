#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import signal
import time
from dataclasses import dataclass
from threading import Lock

import lcm
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, LaserScan

try:
    import cv2
    import numpy as np
except Exception:  # noqa: BLE001
    cv2 = None
    np = None

from robot_control_cmd_lcmt import robot_control_cmd_lcmt
from robot_control_response_lcmt import robot_control_response_lcmt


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


class LidarNearestNode(Node):
    def __init__(
        self,
        scan_topic: str,
        imu_topic: str,
        use_imu: bool,
        camera_topic: str,
        use_camera: bool,
        yellow_h_min: int,
        yellow_h_max: int,
        yellow_s_min: int,
        yellow_v_min: int,
        yellow_roi_ratio: float,
        slab_roi_ratio: float,
        slab_canny_low: int,
        slab_canny_high: int,
        slab_density_center_enter: float,
        slab_density_center_exit: float,
        slab_min_contour_area: float,
        slab_ref_height_m: float,
        forward_angle_deg: float,
        passable_distance: float,
        center_band_deg: float,
        stair_probe_distance: float,
        min_valid_distance: float,
    ):
        super().__init__("obstacle_avoid_realtime")
        self._active_forward_angle_rad = math.radians(abs(forward_angle_deg))
        self._center_band_rad = math.radians(abs(center_band_deg))
        self._passable_distance = max(0.05, float(passable_distance))
        self._stair_probe_distance = max(0.05, float(stair_probe_distance))
        self._min_valid_distance = max(0.02, float(min_valid_distance))
        self._state = ObstacleState(used_forward_angle_deg=abs(forward_angle_deg))
        self._lock = Lock()
        self._imu_pitch_deg: float | None = None
        self._imu_pitch_rate_dps: float | None = None
        self._imu_stamp_sec: float = 0.0
        self._use_imu = bool(use_imu)

        self._use_camera = bool(use_camera and cv2 is not None and np is not None)
        self._yellow_h_min = max(0, min(179, int(yellow_h_min)))
        self._yellow_h_max = max(self._yellow_h_min, min(179, int(yellow_h_max)))
        self._yellow_s_min = max(0, min(255, int(yellow_s_min)))
        self._yellow_v_min = max(0, min(255, int(yellow_v_min)))
        self._yellow_roi_ratio = max(0.2, min(1.0, float(yellow_roi_ratio)))
        self._yellow_ref_width_m = 0.20
        self._yellow_camera_focal_px = 600.0
        self._yellow_min_contour_area = 200.0
        self._yellow_left_ratio = 0.0
        self._yellow_center_ratio = 0.0
        self._yellow_right_ratio = 0.0
        self._yellow_distance_m: float | None = None

        self._slab_roi_ratio = max(0.2, min(1.0, float(slab_roi_ratio)))
        self._slab_canny_low = max(0, min(255, int(slab_canny_low)))
        self._slab_canny_high = max(self._slab_canny_low + 1, min(255, int(slab_canny_high)))
        self._slab_density_center_enter = max(0.005, min(0.8, float(slab_density_center_enter)))
        self._slab_density_center_exit = max(0.002, min(self._slab_density_center_enter, float(slab_density_center_exit)))
        self._slab_min_contour_area = max(20.0, float(slab_min_contour_area))
        self._slab_ref_height_m = max(0.02, float(slab_ref_height_m))
        self._slab_left_ratio = 0.0
        self._slab_center_ratio = 0.0
        self._slab_right_ratio = 0.0
        self._slab_distance_m: float | None = None
        self._vision_stamp_sec = 0.0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(LaserScan, scan_topic, self._on_scan, qos)
        if self._use_imu:
            self.create_subscription(Imu, imu_topic, self._on_imu, qos)
        if self._use_camera:
            self.create_subscription(Image, camera_topic, self._on_camera, qos)
        elif use_camera:
            self.get_logger().warning("use_camera 已开启，但缺少 cv2/numpy，视觉避黄线已禁用")

    def set_forward_angle_deg(self, forward_angle_deg: float) -> None:
        with self._lock:
            self._active_forward_angle_rad = math.radians(max(5.0, abs(forward_angle_deg)))

    def _on_imu(self, msg: Imu) -> None:
        qx = float(msg.orientation.x)
        qy = float(msg.orientation.y)
        qz = float(msg.orientation.z)
        qw = float(msg.orientation.w)

        sinp = 2.0 * (qw * qy - qz * qx)
        if abs(sinp) >= 1.0:
            pitch_rad = math.copysign(math.pi / 2.0, sinp)
        else:
            pitch_rad = math.asin(sinp)

        pitch_deg = math.degrees(pitch_rad)
        pitch_rate_dps = math.degrees(float(msg.angular_velocity.y))

        with self._lock:
            self._imu_pitch_deg = float(pitch_deg)
            self._imu_pitch_rate_dps = float(pitch_rate_dps)
            self._imu_stamp_sec = time.time()

    def _on_camera(self, msg: Image) -> None:
        if not self._use_camera or cv2 is None or np is None:
            return

        if msg.encoding.lower() not in ("rgb8", "bgr8"):
            return

        try:
            frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        except Exception:  # noqa: BLE001
            return

        if msg.encoding.lower() == "rgb8":
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            bgr = frame

        h = bgr.shape[0]

        yellow_y0 = int(h * (1.0 - self._yellow_roi_ratio))
        yellow_roi = bgr[max(0, min(yellow_y0, h - 1)) :, :]
        slab_y0 = int(h * (1.0 - self._slab_roi_ratio))
        slab_roi = bgr[max(0, min(slab_y0, h - 1)) :, :]
        if yellow_roi.size == 0 or slab_roi.size == 0:
            return

        def _ratio(m: np.ndarray) -> float:
            if m.size == 0:
                return 0.0
            return float(np.count_nonzero(m)) / float(m.size)

        def _split_ratio(mask: np.ndarray) -> tuple[float, float, float]:
            w = mask.shape[1]
            l_end = max(1, w // 3)
            r_start = min(w - 1, (w * 2) // 3)
            left = mask[:, :l_end]
            center = mask[:, l_end:r_start]
            right = mask[:, r_start:]
            return _ratio(left), _ratio(center), _ratio(right)

        hsv = cv2.cvtColor(yellow_roi, cv2.COLOR_BGR2HSV)
        lower = np.array([self._yellow_h_min, self._yellow_s_min, self._yellow_v_min], dtype=np.uint8)
        upper = np.array([self._yellow_h_max, 255, 255], dtype=np.uint8)
        yellow_mask = cv2.inRange(hsv, lower, upper)
        yellow_kernel = np.ones((5, 5), np.uint8)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, yellow_kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, yellow_kernel)

        yellow_left_ratio, yellow_center_ratio, yellow_right_ratio = _split_ratio(yellow_mask)

        yellow_contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        yellow_valid_contours = [cnt for cnt in yellow_contours if cv2.contourArea(cnt) > self._yellow_min_contour_area]
        yellow_distance_m = None
        if yellow_valid_contours:
            best_contour = max(yellow_valid_contours, key=cv2.contourArea)
            _, _, bw, _ = cv2.boundingRect(best_contour)
            if bw > 0:
                yellow_distance_m = (self._yellow_ref_width_m * self._yellow_camera_focal_px) / float(bw)

        gray = cv2.cvtColor(slab_roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self._slab_canny_low, self._slab_canny_high)
        slab_kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, slab_kernel, iterations=1)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, slab_kernel)

        slab_left_ratio, slab_center_ratio, slab_right_ratio = _split_ratio(edges)

        slab_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        slab_distance_m = None
        slab_candidate = False
        slab_candidates = []
        for cnt in slab_contours:
            area = cv2.contourArea(cnt)
            if area < self._slab_min_contour_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh < 4 or bw < 6:
                continue
            aspect = float(bw) / float(max(1, bh))
            if aspect < 1.2:
                continue
            cy = y + (bh // 2)
            center_band_ok = abs((x + bw * 0.5) - (edges.shape[1] * 0.5)) <= edges.shape[1] * 0.35
            if cy < int(edges.shape[0] * 0.45):
                continue
            if not center_band_ok:
                continue
            slab_candidates.append((bh, bw, area))

        if slab_candidates:
            best_h, best_w, _ = max(slab_candidates, key=lambda it: (it[0], it[1]))
            slab_candidate = slab_center_ratio >= self._slab_density_center_enter
            if best_h > 0:
                slab_distance_m = (self._slab_ref_height_m * self._yellow_camera_focal_px) / float(best_h)

        if slab_center_ratio <= self._slab_density_center_exit:
            slab_candidate = False

        with self._lock:
            self._yellow_left_ratio = yellow_left_ratio
            self._yellow_center_ratio = yellow_center_ratio
            self._yellow_right_ratio = yellow_right_ratio
            self._yellow_distance_m = yellow_distance_m
            self._slab_left_ratio = slab_left_ratio
            self._slab_center_ratio = slab_center_ratio
            self._slab_right_ratio = slab_right_ratio
            self._slab_distance_m = slab_distance_m if slab_candidate else None
            self._vision_stamp_sec = time.time()

    @staticmethod
    def _quantile20(values: list[float]) -> float:
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        idx = int((len(sorted_vals) - 1) * 0.2)
        return float(sorted_vals[idx])

    def _sector_metrics(self, values: list[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        clearance = self._quantile20(values)
        open_ratio = sum(1 for v in values if v >= self._passable_distance) / len(values)
        return clearance, float(open_ratio)

    def _on_scan(self, msg: LaserScan) -> None:
        best_distance = None
        best_angle = None

        with self._lock:
            active_forward_angle_rad = self._active_forward_angle_rad
            imu_pitch_deg = self._imu_pitch_deg
            imu_pitch_rate_dps = self._imu_pitch_rate_dps
            imu_age_sec = (time.time() - self._imu_stamp_sec) if self._imu_stamp_sec > 0 else 1e9
            yellow_left_ratio = self._yellow_left_ratio
            yellow_center_ratio = self._yellow_center_ratio
            yellow_right_ratio = self._yellow_right_ratio
            yellow_distance_m = self._yellow_distance_m
            slab_left_ratio = self._slab_left_ratio
            slab_center_ratio = self._slab_center_ratio
            slab_right_ratio = self._slab_right_ratio
            slab_distance_m = self._slab_distance_m
            vision_age_sec = (time.time() - self._vision_stamp_sec) if self._vision_stamp_sec > 0 else 1e9

        sector_split_rad = active_forward_angle_rad / 3.0

        sectors: dict[str, list[float]] = {"left": [], "center": [], "right": []}
        center_hits = 0
        center_close_hits = 0

        for idx, raw in enumerate(msg.ranges):
            if not math.isfinite(raw):
                continue
            if raw <= max(msg.range_min, self._min_valid_distance) or raw >= msg.range_max:
                continue

            angle = msg.angle_min + idx * msg.angle_increment
            if abs(angle) > active_forward_angle_rad:
                continue

            if best_distance is None or raw < best_distance:
                best_distance = float(raw)
                best_angle = math.degrees(angle)

            if angle > sector_split_rad:
                sectors["left"].append(float(raw))
            elif angle < -sector_split_rad:
                sectors["right"].append(float(raw))
            else:
                sectors["center"].append(float(raw))

            if abs(angle) <= self._center_band_rad:
                center_hits += 1
                if raw <= self._stair_probe_distance:
                    center_close_hits += 1

        left_clearance, left_open_ratio = self._sector_metrics(sectors["left"])
        center_clearance, center_open_ratio = self._sector_metrics(sectors["center"])
        right_clearance, right_open_ratio = self._sector_metrics(sectors["right"])
        center_close_ratio = (center_close_hits / center_hits) if center_hits > 0 else 0.0

        with self._lock:
            self._state = ObstacleState(
                nearest_distance=best_distance,
                nearest_angle_deg=best_angle,
                left_clearance=left_clearance,
                center_clearance=center_clearance,
                right_clearance=right_clearance,
                left_open_ratio=left_open_ratio,
                center_open_ratio=center_open_ratio,
                right_open_ratio=right_open_ratio,
                center_close_ratio=float(center_close_ratio),
                yellow_left_ratio=float(yellow_left_ratio),
                yellow_center_ratio=float(yellow_center_ratio),
                yellow_right_ratio=float(yellow_right_ratio),
                yellow_distance_m=yellow_distance_m,
                slab_left_ratio=float(slab_left_ratio),
                slab_center_ratio=float(slab_center_ratio),
                slab_right_ratio=float(slab_right_ratio),
                slab_distance_m=slab_distance_m,
                vision_age_sec=float(vision_age_sec),
                imu_pitch_deg=imu_pitch_deg,
                imu_pitch_rate_dps=imu_pitch_rate_dps,
                imu_age_sec=float(imu_age_sec),
                used_forward_angle_deg=math.degrees(active_forward_angle_rad),
                stamp_sec=time.time(),
            )

    def snapshot(self) -> ObstacleState:
        with self._lock:
            return ObstacleState(
                nearest_distance=self._state.nearest_distance,
                nearest_angle_deg=self._state.nearest_angle_deg,
                left_clearance=self._state.left_clearance,
                center_clearance=self._state.center_clearance,
                right_clearance=self._state.right_clearance,
                left_open_ratio=self._state.left_open_ratio,
                center_open_ratio=self._state.center_open_ratio,
                right_open_ratio=self._state.right_open_ratio,
                center_close_ratio=self._state.center_close_ratio,
                yellow_left_ratio=self._state.yellow_left_ratio,
                yellow_center_ratio=self._state.yellow_center_ratio,
                yellow_right_ratio=self._state.yellow_right_ratio,
                yellow_distance_m=self._state.yellow_distance_m,
                slab_left_ratio=self._state.slab_left_ratio,
                slab_center_ratio=self._state.slab_center_ratio,
                slab_right_ratio=self._state.slab_right_ratio,
                slab_distance_m=self._state.slab_distance_m,
                vision_age_sec=self._state.vision_age_sec,
                imu_pitch_deg=self._state.imu_pitch_deg,
                imu_pitch_rate_dps=self._state.imu_pitch_rate_dps,
                imu_age_sec=self._state.imu_age_sec,
                used_forward_angle_deg=self._state.used_forward_angle_deg,
                stamp_sec=self._state.stamp_sec,
            )


class RobotCtrl:
    def __init__(self, cmd_uri: str, resp_uri: str, cmd_channel: str, resp_channel: str):
        self._cmd_uri = cmd_uri
        self._resp_uri = resp_uri
        self._cmd_channel = cmd_channel
        self._resp_channel = resp_channel

        self._lc_s = lcm.LCM(self._cmd_uri)
        self._lc_r = lcm.LCM(self._resp_uri)

        self._latest_response: dict[str, int] = {}
        self._life_count = 0

        self._subscription = self._lc_r.subscribe(self._resp_channel, self._on_response)

    def _on_response(self, _channel: str, data: bytes) -> None:
        decoded = robot_control_response_lcmt.decode(data)
        self._latest_response = {
            "mode": int(decoded.mode),
            "gait_id": int(decoded.gait_id),
            "order_process_bar": int(decoded.order_process_bar),
            "switch_status": int(decoded.switch_status),
        }

    def send_locomotion(
        self,
        vel_x: float,
        yaw_rate: float,
        gait_id: int,
        duration_ms: int,
        step_height: float,
    ) -> None:
        self._life_count = (self._life_count + 1) % 120

        msg = robot_control_cmd_lcmt()
        msg.mode = 11
        msg.gait_id = gait_id
        msg.life_count = self._life_count
        msg.vel_des = [float(vel_x), 0.0, float(yaw_rate)]
        msg.duration = int(duration_ms)
        msg.step_height = [float(step_height), float(step_height)]

        self._lc_s.publish(self._cmd_channel, msg.encode())

    def send_mode_command(self, mode: int, gait_id: int = 0, duration_ms: int = 0) -> None:
        self._life_count = (self._life_count + 1) % 120

        msg = robot_control_cmd_lcmt()
        msg.mode = int(mode)
        msg.gait_id = int(gait_id)
        msg.life_count = self._life_count
        msg.duration = int(duration_ms)

        self._lc_s.publish(self._cmd_channel, msg.encode())

    def pump_response(self, timeout_ms: int = 5) -> None:
        if hasattr(self._lc_r, "handle_timeout"):
            self._lc_r.handle_timeout(timeout_ms)

    def latest_response(self) -> dict[str, int]:
        return dict(self._latest_response)

    def close(self) -> None:
        self._lc_r.unsubscribe(self._subscription)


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

    # 近距离优先收窄视场，中心通畅时再适度放宽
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
) -> MotionCommand:
    if state.nearest_distance is None:
        return MotionCommand("search", target_speed * 0.35, 0.0, 180, normal_gait_id, default_step_height)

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
        balance = max(-1.0, min(1.0, state.left_clearance - state.right_clearance))
        if abs(balance) < balance_deadband:
            balance = 0.0
        yaw = max(-turn_rate * 0.30, min(turn_rate * 0.30, balance * 0.4))
        return MotionCommand(
            "slab_cross",
            max(0.10, slab_speed),
            yaw,
            240,
            slab_gait_id,
            slab_step_height,
        )

    vision_ok = (not use_camera) or (state.vision_age_sec <= max(0.05, vision_timeout_sec))
    center_yellow_blocked = vision_ok and state.yellow_center_ratio >= yellow_center_block_ratio
    yellow_too_close = (
        vision_ok
        and state.yellow_distance_m is not None
        and state.yellow_distance_m <= max(0.1, yellow_stop_distance)
    )

    center_viable = (
        state.center_clearance >= min_clearance_to_move
        and state.center_open_ratio >= 0.45
        and not center_yellow_blocked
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

    if center_viable and not front_too_close and not yellow_too_close:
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

    if yellow_too_close:
        return MotionCommand("yellow_stop", 0.0, 0.0, 220, normal_gait_id, default_step_height)

    return MotionCommand(
        "avoid_turn",
        max(0.12, target_speed * 0.3),
        yaw,
        280,
        normal_gait_id,
        default_step_height,
    )


def initialize_motion_state(ctrl: RobotCtrl, warmup_seconds: float, gait_id: int) -> bool:
    deadline = time.time() + max(0.5, warmup_seconds)
    stage = "stand"

    while time.time() < deadline:
        if stage == "stand":
            ctrl.send_mode_command(mode=12, gait_id=0, duration_ms=400)
        else:
            ctrl.send_mode_command(mode=11, gait_id=gait_id, duration_ms=150)

        ctrl.pump_response(20)
        response = ctrl.latest_response()
        mode = int(response.get("mode", -1))

        if mode == 12 and stage == "stand":
            stage = "walk"
        elif mode == 11:
            print("[obstacle] locomotion state ready")
            return True

        time.sleep(0.1)

    print("[obstacle] warmup timeout, continue with current controller state")
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use realtime lidar nearest obstacle to drive Cyberdog locomotion over LCM.")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--imu-topic", default="/imu")
    parser.add_argument("--use-imu", action="store_true")
    parser.add_argument("--camera-topic", default="/rgb_camera/image_raw")
    parser.add_argument("--use-camera", action="store_true")
    parser.add_argument("--forward-angle-deg", type=float, default=45.0)
    parser.add_argument("--min-forward-angle-deg", type=float, default=18.0)
    parser.add_argument("--max-forward-angle-deg", type=float, default=50.0)
    parser.add_argument("--center-band-deg", type=float, default=12.0)
    parser.add_argument("--target-speed", type=float, default=0.55)
    parser.add_argument("--safety-margin", type=float, default=0.35)
    parser.add_argument("--passable-distance", type=float, default=0.33)
    parser.add_argument("--min-valid-distance", type=float, default=0.08)
    parser.add_argument("--min-clearance-to-move", type=float, default=0.30)
    parser.add_argument("--emergency-stop-distance", type=float, default=0.13)
    parser.add_argument("--emergency-stop-front-angle-deg", type=float, default=20.0)
    parser.add_argument("--emergency-stop-center-close-ratio", type=float, default=0.45)
    parser.add_argument("--turn-rate", type=float, default=0.55)
    parser.add_argument("--balance-deadband", type=float, default=0.06)
    parser.add_argument("--avoid-score-deadband", type=float, default=0.05)
    parser.add_argument("--gait-id", type=int, default=26)
    parser.add_argument("--default-step-height", type=float, default=0.06)

    parser.add_argument("--yellow-h-min", type=int, default=18)
    parser.add_argument("--yellow-h-max", type=int, default=38)
    parser.add_argument("--yellow-s-min", type=int, default=80)
    parser.add_argument("--yellow-v-min", type=int, default=80)
    parser.add_argument("--yellow-roi-ratio", type=float, default=0.45)
    parser.add_argument("--yellow-avoid-weight", type=float, default=0.9)
    parser.add_argument("--yellow-center-block-ratio", type=float, default=0.12)
    parser.add_argument("--yellow-stop-distance", type=float, default=0.9)
    parser.add_argument("--vision-timeout-sec", type=float, default=0.45)

    parser.add_argument("--slab-roi-ratio", type=float, default=0.42)
    parser.add_argument("--slab-canny-low", type=int, default=40)
    parser.add_argument("--slab-canny-high", type=int, default=130)
    parser.add_argument("--slab-density-center-enter", type=float, default=0.085)
    parser.add_argument("--slab-density-center-exit", type=float, default=0.050)
    parser.add_argument("--slab-min-contour-area", type=float, default=180.0)
    parser.add_argument("--slab-ref-height-m", type=float, default=0.06)
    parser.add_argument("--slab-max-distance", type=float, default=1.35)
    parser.add_argument("--slab-confirm-cycles", type=int, default=4)
    parser.add_argument("--slab-mode-hold-seconds", type=float, default=1.9)
    parser.add_argument("--slab-gait-id", type=int, default=27)
    parser.add_argument("--slab-speed", type=float, default=0.18)
    parser.add_argument("--slab-step-height", type=float, default=0.12)

    parser.add_argument("--stair-probe-distance", type=float, default=0.50)
    parser.add_argument("--stair-min-distance", type=float, default=0.16)
    parser.add_argument("--stair-max-distance", type=float, default=0.42)
    parser.add_argument("--stair-center-close-ratio", type=float, default=0.62)
    parser.add_argument("--stair-side-balance-tol", type=float, default=0.12)
    parser.add_argument("--imu-pitch-min-deg", type=float, default=5.0)
    parser.add_argument("--imu-pitch-rate-min-dps", type=float, default=8.0)
    parser.add_argument("--imu-timeout-sec", type=float, default=0.35)
    parser.add_argument("--stair-confirm-cycles", type=int, default=5)
    parser.add_argument("--stair-mode-hold-seconds", type=float, default=2.5)
    parser.add_argument("--stair-gait-id", type=int, default=27)
    parser.add_argument("--stair-speed", type=float, default=0.22)
    parser.add_argument("--stair-step-height", type=float, default=0.10)

    parser.add_argument("--ready-retry-seconds", type=float, default=0.35)
    parser.add_argument("--loop-hz", type=float, default=10.0)
    parser.add_argument("--cmd-uri", default="udpm://239.255.76.67:7671?ttl=255")
    parser.add_argument("--resp-uri", default="udpm://239.255.76.67:7670?ttl=255")
    parser.add_argument("--cmd-channel", default="robot_control_cmd")
    parser.add_argument("--resp-channel", default="robot_control_response")
    parser.add_argument("--warmup-seconds", type=float, default=4.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    interval = 1.0 / max(1.0, args.loop_hz)

    rclpy.init()
    lidar_node = LidarNearestNode(
        args.scan_topic,
        args.imu_topic,
        args.use_imu,
        args.camera_topic,
        args.use_camera,
        args.yellow_h_min,
        args.yellow_h_max,
        args.yellow_s_min,
        args.yellow_v_min,
        args.yellow_roi_ratio,
        args.slab_roi_ratio,
        args.slab_canny_low,
        args.slab_canny_high,
        args.slab_density_center_enter,
        args.slab_density_center_exit,
        args.slab_min_contour_area,
        args.slab_ref_height_m,
        args.forward_angle_deg,
        args.passable_distance,
        args.center_band_deg,
        args.stair_probe_distance,
        args.min_valid_distance,
    )
    ctrl = RobotCtrl(args.cmd_uri, args.resp_uri, args.cmd_channel, args.resp_channel)

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print("[obstacle] started")
    print(f"[obstacle] scan_topic={args.scan_topic}, cmd_channel={args.cmd_channel}, resp_channel={args.resp_channel}")

    controller_ready = initialize_motion_state(ctrl, warmup_seconds=args.warmup_seconds, gait_id=args.gait_id)
    last_ready_retry = 0.0
    mode_not_ready_count = 0
    stair_candidate_count = 0
    stair_mode_until = 0.0
    slab_candidate_count = 0
    slab_mode_until = 0.0

    min_forward_angle_deg = max(8.0, min(args.min_forward_angle_deg, args.max_forward_angle_deg))
    max_forward_angle_deg = max(min_forward_angle_deg, args.max_forward_angle_deg)

    try:
        while running:
            loop_start = time.time()

            rclpy.spin_once(lidar_node, timeout_sec=0.01)
            ctrl.pump_response(4)

            state = lidar_node.snapshot()
            response = ctrl.latest_response()
            mode = int(response.get("mode", -1))
            now = time.time()

            desired_forward_angle_deg = adaptive_forward_angle_deg(
                state=state,
                min_forward_angle_deg=min_forward_angle_deg,
                max_forward_angle_deg=max_forward_angle_deg,
            )
            lidar_node.set_forward_angle_deg(desired_forward_angle_deg)

            if mode == 11:
                controller_ready = True
                mode_not_ready_count = 0
            else:
                mode_not_ready_count += 1
                if mode_not_ready_count >= 3:
                    controller_ready = False

            if not controller_ready and now - last_ready_retry >= max(0.15, args.ready_retry_seconds):
                if (mode_not_ready_count % 4) == 0:
                    ctrl.send_mode_command(mode=12, gait_id=0, duration_ms=320)
                else:
                    ctrl.send_mode_command(mode=11, gait_id=args.gait_id, duration_ms=220)
                last_ready_retry = now

            stair_candidate = detect_stair_candidate(
                state=state,
                stair_min_distance=args.stair_min_distance,
                stair_max_distance=args.stair_max_distance,
                stair_center_close_ratio=args.stair_center_close_ratio,
                stair_side_balance_tol=args.stair_side_balance_tol,
                use_imu=args.use_imu,
                imu_pitch_min_deg=args.imu_pitch_min_deg,
                imu_pitch_rate_min_dps=args.imu_pitch_rate_min_dps,
                imu_timeout_sec=args.imu_timeout_sec,
            )

            if stair_candidate:
                stair_candidate_count = min(stair_candidate_count + 1, max(1, args.stair_confirm_cycles) + 2)
            else:
                stair_candidate_count = max(0, stair_candidate_count - 1)

            if stair_candidate_count >= max(1, args.stair_confirm_cycles):
                stair_mode_until = max(stair_mode_until, now + max(0.5, args.stair_mode_hold_seconds))

            stair_mode = now < stair_mode_until

            vision_ok = (not args.use_camera) or (state.vision_age_sec <= max(0.05, args.vision_timeout_sec))
            slab_signal = (
                vision_ok
                and state.slab_center_ratio >= args.slab_density_center_enter
                and state.slab_distance_m is not None
                and state.slab_distance_m <= max(0.2, args.slab_max_distance)
            )

            if slab_signal:
                slab_candidate_count = min(slab_candidate_count + 1, max(1, args.slab_confirm_cycles) + 2)
            else:
                slab_candidate_count = max(0, slab_candidate_count - 1)

            if slab_candidate_count >= max(1, args.slab_confirm_cycles):
                slab_mode_until = max(slab_mode_until, now + max(0.4, args.slab_mode_hold_seconds))

            slab_mode = (now < slab_mode_until) and (not stair_mode)

            command = decide_motion(
                state=state,
                target_speed=args.target_speed,
                safety_margin=args.safety_margin,
                emergency_stop_distance=args.emergency_stop_distance,
                emergency_stop_front_angle_deg=args.emergency_stop_front_angle_deg,
                emergency_stop_center_close_ratio=args.emergency_stop_center_close_ratio,
                turn_rate=args.turn_rate,
                min_clearance_to_move=args.min_clearance_to_move,
                yellow_avoid_weight=args.yellow_avoid_weight,
                yellow_center_block_ratio=args.yellow_center_block_ratio,
                yellow_stop_distance=args.yellow_stop_distance,
                use_camera=args.use_camera,
                vision_timeout_sec=args.vision_timeout_sec,
                normal_gait_id=args.gait_id,
                stair_mode=stair_mode,
                stair_gait_id=args.stair_gait_id,
                stair_speed=args.stair_speed,
                default_step_height=args.default_step_height,
                stair_step_height=args.stair_step_height,
                slab_mode=slab_mode,
                slab_gait_id=args.slab_gait_id,
                slab_speed=args.slab_speed,
                slab_step_height=args.slab_step_height,
                balance_deadband=max(0.0, args.balance_deadband),
                avoid_score_deadband=max(0.0, args.avoid_score_deadband),
            )



            if controller_ready:
                ctrl.send_locomotion(
                    vel_x=command.vel_x,
                    yaw_rate=command.yaw_rate,
                    gait_id=command.gait_id,
                    duration_ms=command.duration_ms,
                    step_height=command.step_height,
                )
            else:
                ctrl.send_locomotion(
                    vel_x=0.0,
                    yaw_rate=0.0,
                    gait_id=args.gait_id,
                    duration_ms=180,
                    step_height=args.default_step_height,
                )

            dist_text = "None" if state.nearest_distance is None else f"{state.nearest_distance:.3f}"
            angle_text = "None" if state.nearest_angle_deg is None else f"{state.nearest_angle_deg:.1f}"
            imu_pitch_text = "None" if state.imu_pitch_deg is None else f"{state.imu_pitch_deg:.2f}"
            imu_rate_text = "None" if state.imu_pitch_rate_dps is None else f"{state.imu_pitch_rate_dps:.2f}"
            yellow_dist_text = "None" if state.yellow_distance_m is None else f"{state.yellow_distance_m:.2f}"
            slab_dist_text = "None" if state.slab_distance_m is None else f"{state.slab_distance_m:.2f}"
            print(
                f"[obstacle] d={dist_text}m angle={angle_text} action={command.action} "
                f"vel={command.vel_x:.3f} yaw={command.yaw_rate:.3f} gait={command.gait_id} "
                f"step={command.step_height:.3f} ready={controller_ready} mode={mode} stair={stair_mode} slab={slab_mode} "
                f"fov={state.used_forward_angle_deg:.1f}->{desired_forward_angle_deg:.1f} "
                f"L/C/R={state.left_clearance:.2f}/{state.center_clearance:.2f}/{state.right_clearance:.2f} "
                f"open={state.left_open_ratio:.2f}/{state.center_open_ratio:.2f}/{state.right_open_ratio:.2f} "
                f"closeC={state.center_close_ratio:.2f} yellow={state.yellow_left_ratio:.2f}/"
                f"{state.yellow_center_ratio:.2f}/{state.yellow_right_ratio:.2f} "
                f"yellowDist={yellow_dist_text}m slab={state.slab_left_ratio:.2f}/"
                f"{state.slab_center_ratio:.2f}/{state.slab_right_ratio:.2f} "
                f"slabDist={slab_dist_text}m visionAge={state.vision_age_sec:.2f} useCam={args.use_camera} "
                f"imuPitch={imu_pitch_text} imuRate={imu_rate_text} "
                f"imuAge={state.imu_age_sec:.2f} useImu={args.use_imu} resp={response}"
            )


            elapsed = time.time() - loop_start
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        # 安全收尾：发送 0 速直行命令
        try:
            ctrl.send_locomotion(
                vel_x=0.0,
                yaw_rate=0.0,
                gait_id=args.gait_id,
                duration_ms=200,
                step_height=args.default_step_height,
            )
        except Exception:
            pass

        ctrl.close()
        lidar_node.destroy_node()
        rclpy.shutdown()
        print("[obstacle] stopped")


if __name__ == "__main__":
    main()
