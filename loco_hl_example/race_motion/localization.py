from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from threading import Lock

from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy


@dataclass
class PoseState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    stamp_sec: float = 0.0

    @property
    def age_sec(self) -> float:
        if self.stamp_sec <= 0.0:
            return 1e9
        return max(0.0, time.time() - self.stamp_sec)


class OdomPoseNode(Node):
    def __init__(
        self,
        odom_topic: str,
        pose_source: str = "auto",
        lcm_uri: str = "udpm://239.255.76.67:7667?ttl=255",
        lcm_channel: str = "simulator_state",
    ):
        super().__init__("race_pose")
        self._state = PoseState()
        self._lock = Lock()

        self._pose_source = (pose_source or "auto").lower()
        self._lcm_uri = lcm_uri
        self._lcm_channel = lcm_channel

        self._odom_updates = 0
        self._lcm_updates = 0

        self._last_lcm_yaw_rad: float | None = None
        self._last_lcm_stamp_sec: float = 0.0

        self._lcm = None
        self._lcm_running = False
        self._lcm_thread = None

        if self._pose_source in ("auto", "odom"):
            qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )
            self.create_subscription(Odometry, odom_topic, self._on_odom, qos)

        if self._pose_source in ("auto", "lcm"):
            self._try_start_lcm()

        if self._pose_source == "lcm" and self._lcm is None:
            self.get_logger().error("pose_source=lcm but LCM source init failed")

    @staticmethod
    def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def _wrap_rad(rad: float) -> float:
        return math.atan2(math.sin(rad), math.cos(rad))

    def _set_pose(self, x: float, y: float, z: float, yaw: float, source: str) -> None:
        with self._lock:
            self._state = PoseState(
                x=float(x),
                y=float(y),
                z=float(z),
                yaw=float(self._wrap_rad(yaw)),
                stamp_sec=time.time(),
            )
        if source == "odom":
            self._odom_updates += 1
        elif source == "lcm":
            self._lcm_updates += 1

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = self._yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
        self._set_pose(
            x=float(msg.pose.pose.position.x),
            y=float(msg.pose.pose.position.y),
            z=float(msg.pose.pose.position.z),
            yaw=float(yaw),
            source="odom",
        )

    def _try_start_lcm(self) -> None:
        try:
            import lcm  # type: ignore
        except Exception as e:
            self.get_logger().warn(f"LCM import failed, skip LCM pose source: {e}")
            return

        sim_cls = self._import_simulator_lcmt()
        if sim_cls is None:
            self.get_logger().warn("simulator_lcmt import failed, skip LCM pose source")
            return

        try:
            self._lcm = lcm.LCM(self._lcm_uri)
            self._lcm.subscribe(self._lcm_channel, lambda c, d: self._on_lcm(sim_cls, c, d))
            self._lcm_running = True
            self._lcm_thread = threading.Thread(target=self._lcm_loop, daemon=True)
            self._lcm_thread.start()
            self.get_logger().info(
                f"LCM pose source enabled: uri={self._lcm_uri} channel={self._lcm_channel}"
            )
        except Exception as e:
            self.get_logger().warn(f"LCM pose source init failed: {e}")
            self._lcm = None
            self._lcm_running = False

    def _import_simulator_lcmt(self):
        try:
            from simulator_lcmt import simulator_lcmt  # type: ignore

            return simulator_lcmt
        except Exception:
            pass

        try:
            from lcm_type.simulator_lcmt import simulator_lcmt  # type: ignore

            return simulator_lcmt
        except Exception:
            pass

        candidate = "/home/cyberdog_sim/src/cyberdog_locomotion/common/lcm_type/lcm"
        if os.path.isdir(candidate):
            import sys

            if candidate not in sys.path:
                sys.path.append(candidate)
            try:
                from simulator_lcmt import simulator_lcmt  # type: ignore

                return simulator_lcmt
            except Exception:
                return None
        return None

    def _on_lcm(self, sim_cls, _channel, data) -> None:
        try:
            msg = sim_cls().decode(data)
            pos = list(msg.p)
            rpy = list(msg.rpy)
            yaw = float(rpy[2]) if len(rpy) >= 3 else 0.0

            now = time.time()
            if self._last_lcm_yaw_rad is not None and self._last_lcm_stamp_sec > 0.0:
                dt = max(1e-3, now - self._last_lcm_stamp_sec)
                dyaw = self._wrap_rad(yaw - self._last_lcm_yaw_rad)
                max_slew = math.radians(220.0) * dt
                frame_jump_limit = math.radians(35.0)
                if abs(dyaw) > max(max_slew, frame_jump_limit):
                    yaw = self._last_lcm_yaw_rad

            self._last_lcm_yaw_rad = yaw
            self._last_lcm_stamp_sec = now

            z = float(pos[2]) if len(pos) >= 3 else 0.0
            self._set_pose(x=float(pos[0]), y=float(pos[1]), z=z, yaw=yaw, source="lcm")
        except Exception:
            return

    def _lcm_loop(self) -> None:
        while self._lcm_running and self._lcm is not None:
            try:
                self._lcm.handle_timeout(100)
            except Exception:
                time.sleep(0.05)

    def source_status(self) -> str:
        with self._lock:
            age = self._state.age_sec
        return (
            f"updates(odom={self._odom_updates},lcm={self._lcm_updates}) age={age:.2f}s "
            f"mode={self._pose_source}"
        )

    def snapshot(self) -> PoseState:
        with self._lock:
            return PoseState(
                x=self._state.x,
                y=self._state.y,
                z=self._state.z,
                yaw=self._state.yaw,
                stamp_sec=self._state.stamp_sec,
            )

    def destroy_node(self):
        self._lcm_running = False
        return super().destroy_node()
