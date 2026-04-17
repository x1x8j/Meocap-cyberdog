from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rehab corridor patrol controller (waypoint-guided + obstacle avoidance)."
    )

    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--imu-topic", default="/imu")
    parser.add_argument("--use-imu", action="store_true")
    parser.add_argument("--camera-topic", default="/cyberdog/front_camera/image_raw")
    parser.add_argument("--use-camera", action="store_true")

    parser.add_argument("--pose-source", choices=["auto", "odom", "lcm"], default="auto")
    parser.add_argument("--odom-topic", default="odom_out")
    parser.add_argument("--lcm-pose-uri", default="udpm://239.255.76.67:7667?ttl=255")
    parser.add_argument("--lcm-pose-channel", default="simulator_state")
    parser.add_argument("--pose-timeout-sec", type=float, default=1.0)

    parser.add_argument("--patrol-mode", choices=["loop_corridor"], default="loop_corridor")
    parser.add_argument("--waypoints-file", default="")
    parser.add_argument("--switch-radius", type=float, default=0.60)
    parser.add_argument("--corridor-width", type=float, default=1.00)
    parser.add_argument("--lookahead-dist", type=float, default=0.95)
    parser.add_argument("--final-stop-radius", type=float, default=0.50)
    parser.add_argument("--waypoint-heading-kp", type=float, default=1.15)
    parser.add_argument("--waypoint-max-yaw-rate", type=float, default=0.38)
    parser.add_argument("--waypoint-cruise-speed", type=float, default=0.18)
    parser.add_argument("--waypoint-offroute-behavior", choices=["slow", "stop"], default="slow")

    parser.add_argument("--forward-angle-deg", type=float, default=42.0)
    parser.add_argument("--min-forward-angle-deg", type=float, default=16.0)
    parser.add_argument("--max-forward-angle-deg", type=float, default=52.0)
    parser.add_argument("--center-band-deg", type=float, default=12.0)

    parser.add_argument("--target-speed", type=float, default=0.22)
    parser.add_argument("--turn-rate", type=float, default=0.50)
    parser.add_argument("--gait-id", type=int, default=26)
    parser.add_argument("--default-step-height", type=float, default=0.06)

    parser.add_argument("--safety-margin", type=float, default=0.36)
    parser.add_argument("--passable-distance", type=float, default=0.35)
    parser.add_argument("--min-valid-distance", type=float, default=0.08)
    parser.add_argument("--min-clearance-to-move", type=float, default=0.34)
    parser.add_argument("--emergency-stop-distance", type=float, default=0.32)
    parser.add_argument("--center-hard-stop-distance", type=float, default=0.42)
    parser.add_argument("--emergency-stop-front-angle-deg", type=float, default=28.0)
    parser.add_argument("--emergency-stop-center-close-ratio", type=float, default=0.24)
    parser.add_argument("--front-block-distance", type=float, default=0.70)
    parser.add_argument("--front-block-open-ratio", type=float, default=0.35)
    parser.add_argument("--side-clearance-safe", type=float, default=0.45)
    parser.add_argument("--avoid-turn-speed", type=float, default=0.08)
    parser.add_argument("--avoid-turn-yaw", type=float, default=0.45)
    parser.add_argument("--invert-lr", action="store_true")

    parser.add_argument("--corridor-kp", type=float, default=0.18)
    parser.add_argument("--balance-deadband", type=float, default=0.05)
    parser.add_argument("--avoid-score-deadband", type=float, default=0.04)
    parser.add_argument("--trim-alpha", type=float, default=0.03)
    parser.add_argument("--trim-update-min-distance", type=float, default=0.90)
    parser.add_argument("--trim-update-min-open-ratio", type=float, default=0.72)

    parser.add_argument("--scan-timeout-sec", type=float, default=0.40)
    parser.add_argument("--ready-retry-seconds", type=float, default=0.35)
    parser.add_argument("--loop-hz", type=float, default=15.0)
    parser.add_argument("--warmup-seconds", type=float, default=4.0)

    parser.add_argument("--cmd-uri", default="udpm://239.255.76.67:7671?ttl=255")
    parser.add_argument("--resp-uri", default="udpm://239.255.76.67:7670?ttl=255")
    parser.add_argument("--cmd-channel", default="robot_control_cmd")
    parser.add_argument("--resp-channel", default="robot_control_response")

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
    parser.add_argument("--slab-density-center-exit", type=float, default=0.05)
    parser.add_argument("--slab-min-contour-area", type=float, default=180.0)
    parser.add_argument("--slab-ref-height-m", type=float, default=0.06)

    return parser.parse_args()
