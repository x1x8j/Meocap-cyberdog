from __future__ import annotations

import math
import time
from threading import Lock

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, LaserScan

from models import ObstacleState

try:
    import cv2
    import numpy as np
except Exception:  # noqa: BLE001
    cv2 = None
    np = None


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
        super().__init__("race_obstacle_avoid")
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
