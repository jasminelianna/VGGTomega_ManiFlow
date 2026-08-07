#!/usr/bin/env python3
"""
Patch bimanual teleop trajectory execution so Robotiq grippers are commanded
at trajectory waypoint rate instead of inside the 500 Hz servoJ loop.

The patch:
- creates a timestamped backup;
- leaves arm servoJ interpolation unchanged;
- sends checkpoint-predicted gripper targets asynchronously at waypoint changes;
- does not hard-code when either gripper opens or closes;
- is idempotent and refuses to patch unexpected source text.
"""

from __future__ import annotations

import argparse
import ast
import shutil
import sys
from datetime import datetime
from pathlib import Path


MARKER = "MANIFLOW_GRIPPER_WAYPOINT_PATCH_V1"


HELPER_OLD = '''        def _lerp(a, b, alpha):
            return [a[i] + (b[i] - a[i]) * alpha for i in range(len(a))]

        try:
'''

HELPER_NEW = '''        def _lerp(a, b, alpha):
            return [a[i] + (b[i] - a[i]) * alpha for i in range(len(a))]

        # MANIFLOW_GRIPPER_WAYPOINT_PATCH_V1
        # RobotiqGripper.move() performs network I/O and sleeps for 8 ms.
        # It must not run inside the 500 Hz arm servo loop. Keep the arm
        # interpolation at high rate, while issuing model-predicted gripper
        # targets once per trajectory waypoint on short-lived worker threads.
        _last_gripper_raw = {"left": None, "right": None}

        def _send_gripper_waypoint_async(side, robot, value):
            if robot is None or not robot._use_gripper:
                return

            clipped = max(0.0, min(1.0, float(value)))
            raw = int(round(clipped * 255.0))

            if _last_gripper_raw[side] == raw:
                return
            _last_gripper_raw[side] = raw

            def _worker():
                try:
                    robot.gripper.move(raw, 255, 10)
                except Exception as exc:
                    print(
                        f"[Motion] {side} gripper waypoint command "
                        f"failed (raw={raw}): {exc}"
                    )

            threading.Thread(
                target=_worker,
                name=f"trajectory-gripper-{side}",
                daemon=True,
            ).start()

        try:
'''

INNER_OLD = '''                    if self._robot_left is not None:
                        self._robot_left.robot.servoJ(
                            lj, sv_vel, sv_acc, sv_dt, sv_look, sv_gain
                        )
                        if self._robot_left._use_gripper:
                            self._robot_left.gripper.move(int(lg * 255), 255, 10)

                    if self._robot_right is not None:
                        self._robot_right.robot.servoJ(
                            rj, sv_vel, sv_acc, sv_dt, sv_look, sv_gain
                        )
                        if self._robot_right._use_gripper:
                            self._robot_right.gripper.move(int(rg * 255), 255, 10)

                    self.shared.update_left(lj,  lg)
                    self.shared.update_right(rj, rg)
'''

INNER_NEW = '''                    if self._robot_left is not None:
                        self._robot_left.robot.servoJ(
                            lj, sv_vel, sv_acc, sv_dt, sv_look, sv_gain
                        )

                    if self._robot_right is not None:
                        self._robot_right.robot.servoJ(
                            rj, sv_vel, sv_acc, sv_dt, sv_look, sv_gain
                        )

                    self.shared.update_left(lj,  lg)
                    self.shared.update_right(rj, rg)
'''

LOOP_OLD = '''            for seg in range(len(points) - 1):
'''

LOOP_NEW = '''            # Send the first checkpoint-predicted gripper waypoint.
            _send_gripper_waypoint_async(
                "left", self._robot_left, points[0].get("left_gripper", 0.0)
            )
            _send_gripper_waypoint_async(
                "right", self._robot_right, points[0].get("right_gripper", 0.0)
            )

            for seg in range(len(points) - 1):
'''

SEGMENT_END_OLD = '''                    self.shared.update_left(lj,  lg)
                    self.shared.update_right(rj, rg)

            # Send final waypoint a few extra times so the robot settles there
'''

SEGMENT_END_NEW = '''                    self.shared.update_left(lj,  lg)
                    self.shared.update_right(rj, rg)

                # Issue the next model-predicted gripper target at waypoint
                # cadence, outside the 500 Hz arm interpolation loop.
                if self._sm.state is SystemState.MOTION_PLAN_EXECUTING:
                    _send_gripper_waypoint_async(
                        "left", self._robot_left, lg_b
                    )
                    _send_gripper_waypoint_async(
                        "right", self._robot_right, rg_b
                    )

            # Send final waypoint a few extra times so the robot settles there
'''


def replace_exact(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one source block, found {count}. "
            "No file was changed."
        )
    return text.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        type=Path,
        default=Path(
            "/home/cartin/workspaces/hmgics_cable_ws/src/"
            "bimanual-ur10e-teleop/teleop_interface/server/robot_manager.py"
        ),
    )
    args = parser.parse_args()
    target = args.target.expanduser().resolve()

    if not target.is_file():
        raise FileNotFoundError(target)

    original = target.read_text()

    if MARKER in original:
        print(f"Already patched: {target}")
        return 0

    patched = replace_exact(
        original, HELPER_OLD, HELPER_NEW, "helper insertion"
    )
    patched = replace_exact(
        patched, LOOP_OLD, LOOP_NEW, "initial waypoint insertion"
    )
    patched = replace_exact(
        patched, INNER_OLD, INNER_NEW, "500 Hz gripper-call removal"
    )
    patched = replace_exact(
        patched, SEGMENT_END_OLD, SEGMENT_END_NEW, "waypoint command insertion"
    )

    ast.parse(patched, filename=str(target))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = target.with_name(f"{target.name}.pre_maniflow_patch_{stamp}.bak")
    shutil.copy2(target, backup)

    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(patched)
    temp.replace(target)

    print(f"Patched: {target}")
    print(f"Backup:  {backup}")
    print("Syntax check: PASS")
    print()
    print("The arm servoJ loop remains at 500 Hz.")
    print("Gripper targets are now issued asynchronously at waypoint cadence.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
