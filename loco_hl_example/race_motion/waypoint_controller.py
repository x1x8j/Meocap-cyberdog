from __future__ import annotations

import json
import math
from dataclasses import dataclass

from localization import PoseState


@dataclass
class Waypoint:
    x: float
    y: float
    speed_scale: float = 1.0


@dataclass
class WaypointGuidance:
    target_heading: float = 0.0
    heading_error: float = 0.0
    cross_track_error: float = 0.0
    segment_idx: int = 0
    route_done: bool = False
    off_route: bool = False
    speed_limit: float = 1.0


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


class WaypointController:
    def __init__(
        self,
        waypoints: list[Waypoint],
        switch_radius: float,
        corridor_width: float,
        lookahead_dist: float,
        final_stop_radius: float,
    ):
        self._waypoints = waypoints
        self._switch_radius = max(0.05, float(switch_radius))
        self._corridor_width = max(0.05, float(corridor_width))
        self._lookahead_dist = max(0.05, float(lookahead_dist))
        self._final_stop_radius = max(0.05, float(final_stop_radius))
        self._segment_idx = 0

    @property
    def has_route(self) -> bool:
        return len(self._waypoints) >= 2

    @staticmethod
    def parse_waypoints_text(text: str) -> list[Waypoint]:
        parsed: list[Waypoint] = []
        text = (text or "").strip()
        if not text:
            return parsed
        chunks = [c.strip() for c in text.split(";") if c.strip()]
        for item in chunks:
            parts = [p.strip() for p in item.split(",") if p.strip()]
            if len(parts) < 2:
                continue
            x = float(parts[0])
            y = float(parts[1])
            speed_scale = float(parts[2]) if len(parts) >= 3 else 1.0
            parsed.append(Waypoint(x=x, y=y, speed_scale=max(0.1, min(1.5, speed_scale))))
        return parsed

    @staticmethod
    def parse_waypoints_file(file_path: str) -> list[Waypoint]:
        if not file_path:
            return []
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        values = data.get("waypoints", data) if isinstance(data, dict) else data
        result: list[Waypoint] = []
        if not isinstance(values, list):
            return result
        for item in values:
            if isinstance(item, dict):
                x = float(item.get("x", 0.0))
                y = float(item.get("y", 0.0))
                speed_scale = float(item.get("speed_scale", 1.0))
            elif isinstance(item, list) or isinstance(item, tuple):
                if len(item) < 2:
                    continue
                x = float(item[0])
                y = float(item[1])
                speed_scale = float(item[2]) if len(item) >= 3 else 1.0
            else:
                continue
            result.append(Waypoint(x=x, y=y, speed_scale=max(0.1, min(1.5, speed_scale))))
        return result

    def _advance_segment(self, pose: PoseState) -> None:
        if not self.has_route:
            return
        while self._segment_idx < len(self._waypoints) - 2:
            nxt = self._waypoints[self._segment_idx + 1]
            d = math.hypot(nxt.x - pose.x, nxt.y - pose.y)
            if d > self._switch_radius:
                break
            self._segment_idx += 1

    def update(self, pose: PoseState) -> WaypointGuidance:
        if not self.has_route:
            return WaypointGuidance(route_done=True)

        self._advance_segment(pose)
        cur = self._waypoints[self._segment_idx]
        nxt = self._waypoints[self._segment_idx + 1]

        seg_dx = nxt.x - cur.x
        seg_dy = nxt.y - cur.y
        seg_len = max(1e-6, math.hypot(seg_dx, seg_dy))
        seg_ux = seg_dx / seg_len
        seg_uy = seg_dy / seg_len

        rel_x = pose.x - cur.x
        rel_y = pose.y - cur.y
        proj = rel_x * seg_ux + rel_y * seg_uy
        proj_clamped = max(0.0, min(seg_len, proj + self._lookahead_dist))

        target_x = cur.x + seg_ux * proj_clamped
        target_y = cur.y + seg_uy * proj_clamped

        target_heading = math.atan2(target_y - pose.y, target_x - pose.x)
        heading_error = _wrap_angle(target_heading - pose.yaw)

        cross_track = rel_x * (-seg_uy) + rel_y * seg_ux
        off_route = abs(cross_track) > self._corridor_width

        final_wp = self._waypoints[-1]
        dist_final = math.hypot(final_wp.x - pose.x, final_wp.y - pose.y)
        route_done = dist_final <= self._final_stop_radius

        speed_limit = max(0.1, min(1.5, nxt.speed_scale))
        return WaypointGuidance(
            target_heading=float(target_heading),
            heading_error=float(heading_error),
            cross_track_error=float(cross_track),
            segment_idx=int(self._segment_idx),
            route_done=bool(route_done),
            off_route=bool(off_route),
            speed_limit=float(speed_limit),
        )
