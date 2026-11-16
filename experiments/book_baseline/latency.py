"""Measure the latencies of the sensorless baseline's loop (read-only: nothing moves).

    sg zed -c "sg video -c '.venv/bin/python experiments/book_baseline/latency.py'"

  camera      ZED Mini HD720 NEURAL depth: exposure timestamp -> RGB-D frame in Python (host clock), and the frame rate
  robot state RTDE receive: sample period and jitter of the controller timestamps (joints, flange pose, wrist F/T)
  perception  wedge-book segmentation + fit on a saved frame, and the reward map (book_perception / reward_map)
  safety      one barrier-filter step (vision/safety.py) on the current joints
  gripper     command -> register echo -> fingers moving, from the R2 grip log (results/r2_grip/session_03): the gripper
              does not answer now, and moving it is not read-only anyway
Writes experiments/book_baseline/latency.json (read by make_diagram.py).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

HOST = "192.168.0.2"
OUT = Path(__file__).resolve().parent / "latency.json"


def stats(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
            "n": int(len(x))}


def camera(n=90):
    from vision.zed import ZedCamera
    lat, period, grab = [], [], []
    with ZedCamera(depth_mode="NEURAL") as cam:
        for _ in range(10):
            cam.grab()
        last = None
        for _ in range(n):
            t0 = time.time()
            f = cam.grab()
            t1 = time.time()
            lat.append(1e3 * (t1 - f.stamp))
            grab.append(1e3 * (t1 - t0))
            if last is not None:
                period.append(1e3 * (f.stamp - last))
            last = f.stamp
    return {"exposure_to_python_ms": stats(lat), "frame_period_ms": stats(period), "grab_call_ms": stats(grab)}


def robot_state(seconds=2.0):
    import rtde_receive
    r = rtde_receive.RTDEReceiveInterface(HOST, 500.0)
    ts, host = [], []
    t_end = time.time() + seconds
    last = None
    while time.time() < t_end:
        t = r.getTimestamp()
        if t != last:
            ts.append(t)
            host.append(time.time())
            last = t
        time.sleep(0.0002)
    r.disconnect()
    d = np.diff(ts) * 1e3
    return {"controller_period_ms": stats(d), "host_receive_period_ms": stats(np.diff(host) * 1e3),
            "rate_hz": float(1e3 / np.median(d))}


def perception(frame_path):
    from vision.camera import RGBDFrame
    import book_perception as bp
    import reward_map as rm
    f = RGBDFrame.load(frame_path)
    t = []
    for _ in range(5):
        t0 = time.time()
        book = bp.find_books(f)
        t.append(1e3 * (time.time() - t0))
    out = {"segment_and_fit_ms": stats(t)}
    t = []
    for _ in range(3):
        t0 = time.time()
        rm.reward_map(rm.BookModel.default(), samples=128)
        t.append(1e3 * (time.time() - t0))
    out["reward_map_ms"] = stats(t)
    return out


def safety():
    from vision.safety import SafetyConfig, SafetyFilter
    from vision.stream import RTDEPoses
    p = RTDEPoses(HOST)
    _, T, q = p.latest()
    p.close()
    sf = SafetyFilter(SafetyConfig(z_table=0.0))
    v = np.array([0.0, 0.0, -0.01, 0.0, 0.0, 0.0])
    tcp = (T @ np.array([0.0, 0.0, 0.28, 1.0]))[:3]
    t = []
    for _ in range(200):
        t0 = time.perf_counter()
        sf.filter_twist(T, tcp, v)
        t.append(1e3 * (time.perf_counter() - t0))
    return {"filter_step_ms": stats(t)}


def gripper(session=ROOT / "results" / "r2_grip" / "session_03"):
    d = np.load(session / "log.npz", allow_pickle=True)
    g = d["gripper"]
    cols = list(d["gripper_cols"])
    t, pos, pre = g[:, 0], g[:, cols.index("POS")], g[:, cols.index("PRE")]
    ev = json.loads((session / "events.json").read_text())["events"]
    echo, move = [], []
    for e in ev:
        if not e["label"].startswith("open 1 step"):
            continue
        k = np.searchsorted(t, e["t"])
        p0 = pos[k - 1] if k > 0 else pos[k]
        target = e["pos"]
        ke = np.nonzero(pre[k:] == target)[0]
        km = np.nonzero(pos[k:] != p0)[0]
        if len(ke):
            echo.append(1e3 * (t[k + ke[0]] - e["t"]))
        if len(km):
            move.append(1e3 * (t[k + km[0]] - e["t"]))
    return {"poll_period_ms": stats(np.diff(t) * 1e3), "command_to_echo_ms": stats(echo),
            "command_to_motion_ms": stats(move), "source": str(session.relative_to(ROOT))}


def refine(frame_path=ROOT / "results" / "book_baseline" / "20261115_pull4" / "success_look.npz", n=4):
    """One close look (book_pick.measure_between_fingers): n frames in the flange frame, blades and spine found.
    Compute time on a saved real frame (the same frame n times); the frame wait is n frames at 30 Hz."""
    import book_pick as bk
    from vision.camera import RGBDFrame
    f = RGBDFrame.load(frame_path)

    class Cell:
        pump = None

        def grab(self):
            return f
    t = []
    for _ in range(3):
        t0 = time.time()
        bk.measure_between_fingers(Cell(), {"w_open": 0.11, "t_contact": 0.071})
        t.append(1e3 * (time.time() - t0))
    return {"compute_ms": float(np.median(t)), "frames": n, "frame_wait_ms": n * 1e3 / 30.0,
            "source": str(Path(frame_path).relative_to(ROOT))}


def twin():
    """The MuJoCo twin's work per move (IK, table/self-collision check, book check) and one full rehearsal of the
    side lift (sim_v2.py, condition v2-skin, headless)."""
    import mujoco
    import book_pick as bk
    import sim_v2
    from vision.motion_check import plan_joint_move
    from vision.safety import fk_frames
    q0 = bk.Q_SIDE_SEED
    T = fk_frames(q0)[-1].copy()
    T[0, 3] += 0.10
    T[2, 3] -= 0.10
    bk.ik(T, q0)                                       # load the model once
    t = []
    for _ in range(5):
        t0 = time.perf_counter()
        q, _ = bk.ik(T, q0)
        t.append(1e3 * (time.perf_counter() - t0))
    ik_ms = float(np.median(t))
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        plan_joint_move(q0, q, v_max=0.14, z_table=0.0065)
        t.append(1e3 * (time.perf_counter() - t0))
    move_ms = float(np.median(t))
    books = bk.seen_books()
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        bk.books_clear(q0, q, books)
        t.append(1e3 * (time.perf_counter() - t0))
    books_ms = float(np.median(t))
    t0 = time.time()
    _, log = sim_v2.run_condition("v2-skin", record=False)
    wall = time.time() - t0
    return {"ik_ms": ik_ms, "joint_move_check_ms": move_ms, "books_check_ms": books_ms,
            "rehearsal_wall_s": wall, "rehearsal_sim_s": float(log["t"][-1]), "mujoco": mujoco.__version__}


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    which = sys.argv[1:] or ["camera", "robot_state", "safety", "gripper", "perception"]
    frame = ROOT / "results" / "book_baseline" / "sim_20261115" / "look.npz"   # a top-down look (sim until the real one)
    for k in which:
        try:
            res[k] = perception(frame) if k == "perception" else globals()[k]()
        except Exception as e:  # noqa: BLE001
            res[k] = {"error": repr(e)}
        print(k, json.dumps(res[k], indent=1))
    res["measured"] = time.strftime("%Y-%m-%d %H:%M")
    OUT.write_text(json.dumps(res, indent=2))
    print("->", OUT)


if __name__ == "__main__":
    main()
