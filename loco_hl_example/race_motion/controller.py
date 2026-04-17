from __future__ import annotations

import math
import time
from typing import Callable

import lcm

from models import ActionSpec
from robot_control_cmd_lcmt import robot_control_cmd_lcmt
from robot_control_response_lcmt import robot_control_response_lcmt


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
        vel_y: float = 0.0,
    ) -> None:
        self._life_count = (self._life_count + 1) % 120

        msg = robot_control_cmd_lcmt()
        msg.mode = 11
        msg.gait_id = gait_id
        msg.life_count = self._life_count
        msg.vel_des = [float(vel_x), float(vel_y), float(yaw_rate)]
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

    def execute_action(self, spec: ActionSpec) -> None:
        if int(spec.mode) == 11:
            self.send_locomotion(
                vel_x=float(spec.vel_x),
                vel_y=float(spec.vel_y),
                yaw_rate=float(spec.yaw_rate),
                gait_id=int(spec.gait_id),
                duration_ms=int(spec.duration_ms),
                step_height=float(spec.step_height),
            )
            return
        self.send_mode_command(mode=int(spec.mode), gait_id=int(spec.gait_id), duration_ms=int(spec.duration_ms))

    def execute(self, action_id: int, actions: dict[int, ActionSpec]) -> ActionSpec:
        if action_id not in actions:
            raise KeyError(f"unknown action_id={action_id}")
        spec = actions[action_id]
        self.execute_action(spec)
        return spec

    def hold_action(self, action_id: int, actions: dict[int, ActionSpec], seconds: float, loop_hz: float = 10.0) -> None:
        end_time = time.time() + max(0.0, float(seconds))
        interval = 1.0 / max(1.0, float(loop_hz))
        while time.time() < end_time:
            self.execute(action_id, actions)
            self.pump_response(5)
            time.sleep(interval)

    def turn_to_angle(
        self,
        target_deg: float,
        actions: dict[int, ActionSpec],
        pose_getter: Callable[[], object],
        tolerance_deg: float = 3.0,
        timeout_s: float = 20.0,
        left_action_id: int = 3,
        right_action_id: int = 4,
    ) -> bool:
        deadline = time.time() + max(0.5, timeout_s)
        tolerance = abs(float(tolerance_deg))
        while time.time() < deadline:
            pose = pose_getter()
            cur_deg = math.degrees(float(getattr(pose, "yaw", 0.0)))
            err = _wrap_deg(float(target_deg) - cur_deg)
            if abs(err) <= tolerance:
                return True
            action_id = left_action_id if err > 0 else right_action_id
            self.execute(action_id, actions)
            self.pump_response(8)
            time.sleep(0.08)
        return False

    def pump_response(self, timeout_ms: int = 5) -> None:
        if hasattr(self._lc_r, "handle_timeout"):
            self._lc_r.handle_timeout(timeout_ms)

    def latest_response(self) -> dict[str, int]:
        return dict(self._latest_response)

    def close(self) -> None:
        self._lc_r.unsubscribe(self._subscription)


def _wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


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
            print("[race] locomotion state ready")
            return True

        time.sleep(0.1)

    print("[race] warmup timeout, continue with current controller state")
    return False
