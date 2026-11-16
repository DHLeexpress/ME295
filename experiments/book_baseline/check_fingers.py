"""Do the mounted (orange) fingers match the blade v1 in the MuJoCo assembly? Read-only: renders the simulated wrist
ZED at the robot's current joints and gripper position and blends it with a real frame.

    python experiments/book_baseline/check_fingers.py results/vision/books/look_0/frame.npz
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(p))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from shear_agent.robot import SimRobot, SimRobotiqGripper  # noqa: E402
from vision.camera import RGBDFrame  # noqa: E402
from vision.sim.tabletop import SCENE  # noqa: E402
from vision.sim_zed import SimZedCamera, add_wrist_zed  # noqa: E402
from vision.stream import RTDEPoses  # noqa: E402
from vision.wrist import WristCamera  # noqa: E402

HOST = "192.168.0.2"


def gripper_pos(host=HOST) -> int:
    s = socket.create_connection((host, 63352), timeout=2.0)
    s.sendall(b"GET POS\n")
    v = int(s.recv(64).decode().split()[-1])
    s.close()
    return v


def main():
    real = RGBDFrame.load(sys.argv[1])
    out = Path(sys.argv[1]).parent
    poses = RTDEPoses(HOST)
    q = np.asarray(poses.latest()[2], float)
    poses.close()
    try:
        pos = gripper_pos()
    except ValueError:
        pos = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        print(f"gripper not answering (URCap returns ?): assuming register {pos}")
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for b in ("table", "box"):
        spec.delete(spec.body(b))
    add_wrist_zed(spec, WristCamera.active(warn=False))
    m = spec.compile()
    rob = SimRobot(model=m, verbose=False)
    grip = SimRobotiqGripper(rob, speed=255, force=0)
    rob.reset(q)
    grip.set_position(pos, _log=False)
    grip._ramp = float(pos)
    rob.sleep(0.6)
    cam = SimZedCamera(m, scale=1.0, min_depth=0.05)
    sim = cam.grab(rob.d)
    a = real.rgb.astype(float)
    b = cv2.resize(sim.rgb, (a.shape[1], a.shape[0])).astype(float)
    blend = (0.5 * a + 0.5 * b).astype(np.uint8)
    # outline of the simulated gripper (near pixels) on the real image
    near = cv2.resize((np.nan_to_num(sim.depth, nan=9) < 0.30).astype(np.uint8), (a.shape[1], a.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    edge = cv2.morphologyEx(near, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    over = real.rgb.copy()
    over[edge] = (0, 255, 255)
    cv2.putText(over, f"cyan: MuJoCo blade v1 at gripper pos {pos}", (20, 40), 0, 1.0, (0, 255, 255), 2)
    cv2.imwrite(str(out / "fingers_overlay.jpg"), over[..., ::-1])
    cv2.imwrite(str(out / "fingers_sim.jpg"), sim.rgb[..., ::-1])
    cv2.imwrite(str(out / "fingers_blend.jpg"), blend[..., ::-1])
    print(f"gripper pos {pos}; q (deg) {np.round(np.degrees(q), 1).tolist()} -> {out}/fingers_*.jpg")
    cam.close()


if __name__ == "__main__":
    main()
