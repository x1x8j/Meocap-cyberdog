from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        #description="T2025-style race.world controller: segmented route + realtime pose closed loop."
        description="Rehab corridor controller: segmented route + realtime pose closed loop."
    )

    parser.add_argument("--pose-source", choices=["auto", "odom", "lcm"], default="lcm")
    parser.add_argument("--odom-topic", default="odom_out")
    parser.add_argument("--lcm-pose-uri", default="udpm://239.255.76.67:7667?ttl=255")
    parser.add_argument("--lcm-pose-channel", default="simulator_state")

    parser.add_argument("--cmd-uri", default="udpm://239.255.76.67:7671?ttl=255")
    parser.add_argument("--resp-uri", default="udpm://239.255.76.67:7670?ttl=255")
    parser.add_argument("--cmd-channel", default="robot_control_cmd")
    parser.add_argument("--resp-channel", default="robot_control_response")

    parser.add_argument("--gait-id", type=int, default=26)
    parser.add_argument("--default-step-height", type=float, default=0.06)
    parser.add_argument("--turn-rate", type=float, default=0.55)
    parser.add_argument("--forward-speed", type=float, default=0.26)
    parser.add_argument("--slow-forward-speed", type=float, default=0.18)

    parser.add_argument("--heading-kp", type=float, default=0.035)
    parser.add_argument("--heading-yaw-max", type=float, default=0.35)
    parser.add_argument("--heading-hard-error-deg", type=float, default=12.0)
    parser.add_argument("--realign-period-sec", type=float, default=1.0)
    parser.add_argument("--turn-tolerance-deg", type=float, default=3.0)

    parser.add_argument("--phase-script", choices=["race_default"], default="race_default")
    parser.add_argument("--warmup-seconds", type=float, default=4.0)
    parser.add_argument("--ready-retry-seconds", type=float, default=0.35)
    parser.add_argument("--loop-hz", type=float, default=12.0)
    return parser.parse_args()
