"""Sensorless baseline: pick the green wedge-shaped book (a ring binder standing on its bottom edge, spine toward the
robot) with the blade v1 fingers (orange, no skin yet), at <= 4 cm/s. The grasp comes from the free-body reward map
(reward_map.py); one grasp it predicts to hold, one it predicts to fail. Every trial is recorded (wrist-ZED video with
a HUD, wrist F/T and gripper log).

    python experiments/book_baseline/book_pick.py look  [--execute]          # top-down view over the books, observe
    python experiments/book_baseline/book_pick.py trial --grasp success [--execute]
    python experiments/book_baseline/book_pick.py trial --grasp failure [--execute]
    --sim   the same sequence in MuJoCo (the arm, the blade v1 fingers with the skin cells set to the printed blade's
            friction, two wedge binders where the real ones were seen), starting from the real robot's joints

Without --execute nothing moves (plans and checks are printed). Real robot: remote control mode, ZED groups
(sg zed -c "sg video -c '...'"). Safety: joint moves planned so that every point of the arm, gripper and camera stays
<= v_max; linear moves through the barrier filter (table, workspace, speed caps); a monitor stops everything if the
flange exceeds 2.5 v_max or the safety mode leaves NORMAL; approach and descent stop on a contact force jump.

Trial (both grasps): pre-grasp (planned joint move) -> open to fit beside the book -> linear approach -> close at
F = 100 N per finger -> lift 4 cm at 2 cm/s -> hold 4 s -> lower -> open -> retreat -> back to the view.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src", HERE, ROOT / "vision" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import book_perception as bp  # noqa: E402
import reward_map as rm  # noqa: E402
from vision import WristCamera  # noqa: E402
from vision.grippers import profile as gripper_profile  # noqa: E402
from vision.look import view_pose  # noqa: E402
from vision.motion_check import plan_joint_move  # noqa: E402
from vision.safety import SafetyConfig, SafetyFilter  # noqa: E402

HOST = "192.168.0.2"
Z_TABLE = 0.0065
PROF = gripper_profile("blade")      # blade v1 geometry (the skin's 0.5 mm is not on: pads 1 mm further apart)
BLADE_T = 0.004                      # blade plate thickness beside the pad (m), for the gap check
FORCE_N = 125.0                      # 2F-140 maximum (register 255): the binder is not fragile
PULL = 0.12                          # librarian pull along the table (m)
LIFT = 0.20                          # as high as the binder can swing without reaching the table (user: raise it)
V_APPROACH, V_LIFT, V_RETREAT = 0.05, 0.03, 0.08    # caps for the contact phases (m/s); free joint moves use v_max
OUT = ROOT / "results" / "book_baseline"
# where the binders were seen from the robot's 2026-11-15 pose (side view): spine centres, used for the sim scene and
# as the default view target until a top-down look replaces them
SEEN = {"blue": {"O": (0.425, -0.589), "t0": 0.057, "t1": 0.042, "H": 0.280, "m": 1.5, "rgba": (0.10, 0.12, 0.25, 1)},
        "green": {"O": (0.415, -0.698), "t0": 0.063, "t1": 0.045, "H": 0.290, "m": 1.75, "rgba": (0.10, 0.28, 0.22, 1)}}
SEEN_D = 0.27
Q_SIDE_SEED = np.radians([52.8, -74.9, 114.9, -40.8, -39.0, 356.2])   # the user's horizontal pose (camera up)
Q_HIGH = np.radians([52.8, -86.0, 99.9, -14.7, -39.0, 356.2])           # the same, 25 cm higher: the waypoint between
                                                                         # horizontal and top-down tool orientations


def rotvec(R):
    from vision.safety import _rotvec
    return _rotvec(R)


def force_register(F):
    return int(round(255 * np.clip((F - 10.0) / 115.0, 0, 1)))


# ----------------------------------------------------------------------------------------------- sim cell
class SimBookCell:
    sim = True

    def __init__(self, a, q_start):
        import mujoco
        from shear_agent.robot import SimRobot, SimRobotiqGripper
        from vision.sim.tabletop import SCENE
        from vision.sim_zed import SimZedCamera, add_wrist_zed
        self.a = a
        spec = mujoco.MjSpec.from_file(str(SCENE))
        for b in ("table", "box"):
            spec.delete(spec.body(b))
        spec.geom("floor").pos = [0.0, 0.0, -0.75]
        top = spec.worldbody.add_geom()
        top.name, top.type = "tabletop", mujoco.mjtGeom.mjGEOM_BOX
        top.size, top.pos, top.rgba = [0.75, 0.6, 0.02], [0.30, -0.50, Z_TABLE - 0.02], [0.80, 0.64, 0.42, 1]
        top.friction = [0.5, 0.005, 0.0001]
        for name, b in SEEN.items():
            t0, t1, H, D = b["t0"], b["t1"], b["H"], SEEN_D
            verts = []
            for s_, t_ in ((0.0, t0), (D, t1)):
                for a_ in (-t_ / 2, t_ / 2):
                    for h_ in (0.0, H):
                        verts += [s_, a_, h_]
            mesh = spec.add_mesh()
            mesh.name, mesh.uservert = f"{name}_wedge", verts
            body = spec.worldbody.add_body()
            body.name = f"book_{name}"
            body.pos = [b["O"][0], b["O"][1], Z_TABLE + 0.0005]
            body.add_freejoint().name = f"book_{name}"
            g = body.add_geom()
            g.name, g.type, g.meshname = f"book_{name}", mujoco.mjtGeom.mjGEOM_MESH, mesh.name
            g.mass, g.rgba = b["m"], list(b["rgba"])
            g.friction = [0.35, 0.005, 0.0001]
            g.conaffinity = 3
        cam = spec.worldbody.add_camera()
        cam.name, cam.pos = "ext", [0.95, -1.30, 0.50]          # from the green book's free side, in front
        from baseline.sim.scene import look_at_xyaxes
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = look_at_xyaxes(cam.pos, (0.45, -0.66, 0.20))
        cam.fovy = 45.0
        add_wrist_zed(spec, WristCamera.active(warn=False))
        self.m = spec.compile()
        m = self.m
        for gi in range(m.ngeom):                  # no skin on the real blades: printed plastic on vinyl
            if "_pdms_" in (m.geom(gi).name or ""):
                m.geom_friction[gi, 0] = 0.35
        self.rob = SimRobot(model=m, verbose=False)
        mujoco.mj_setConst(m, self.rob.d)
        self.gripper = SimRobotiqGripper(self.rob, speed=0, force=0)
        self.cam = SimZedCamera(m, scale=0.5, seed=a.seed)
        self.rob.reset(q_start)
        self.gripper.set_position(0, _log=False)
        self.gripper._ramp = 0.0
        self.rob.sleep(0.5)
        self.trip = None
        self.max_flange_speed = 0.0
        self.frames, self.ext = [], []
        self._next = 0.0
        self.renderer = mujoco.Renderer(m, 540, 960)
        self.state = None
        self.rob.callbacks.append(self._tick)

    def _tick(self, r):
        if self.state is None or r.time < self._next:
            return
        self._next = r.time + 1.0 / 15
        import mujoco
        self.renderer.update_scene(r.d, camera="ext")
        self.ext.append((self.renderer.render().copy(), dict(self.state)))

    def book(self, name="green"):
        b = self.m.body(f"book_{name}").id
        return self.rob.d.xpos[b].copy(), self.rob.d.xmat[b].reshape(3, 3).copy()

    def check(self):
        pass

    def halt(self):
        self.rob.stopj(0.5)

    def q(self):
        return np.asarray(self.rob.getj(), float)

    def clock(self):
        return self.rob.time

    def sleep(self, dt):
        self.rob.sleep(dt)

    def grab(self):
        f = self.cam.grab(self.rob.d)
        f.meta = {**(f.meta or {}), "T_base_flange": self.rob.flange_pose()}
        return f

    def ft(self):
        return np.asarray(self.rob.get_tcp_force(), float)

    def movej(self, q, plan):
        self.rob.movej(list(q), acc=plan["acc"], vel=plan["vel"], wait=False)
        t_end = self.rob.time + 1.5 * plan["duration"] + 10.0
        self.rob.sleep(0.05)
        while self.rob.is_program_running():
            if self.rob.time > t_end:
                raise RuntimeError("moveJ did not arrive in time")
            self.rob.sleep(0.05)
        self.rob.sleep(0.3)

    def close(self):
        self.cam.close()
        self.renderer.close()


def real_cell(a, control, camera):
    from real_session import RealCell
    cell = RealCell(a, control=control, camera=camera)
    cell.ft = lambda: np.asarray(cell._mon.getActualTCPForce(), float)
    return cell


# ----------------------------------------------------------------------------------------------- motion
def ik(T_flange, q_seed):
    import mujoco
    from shear_agent.robot import SimRobot
    from vision.sim.tabletop import SCENE
    if not hasattr(ik, "sim"):
        ik.sim = SimRobot(model=mujoco.MjModel.from_xml_path(str(SCENE)), verbose=False)
    q, err = ik.sim.ik(T_flange, q_seed, iters=400)
    return q, err


def joints_ok(q):
    """Every joint >= 2 deg inside the UR10e's +-360 deg, elbow inside +-170 deg."""
    q = np.asarray(q)
    return bool(np.all(np.abs(q) < np.radians(358)) and abs(q[2]) < np.radians(170))


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def book_points(books, pad=0.015, n=7):
    """Sample points filling each perceived book's bounding box (padded)."""
    out = []
    for b in books:
        t = max(b.t0, b.t1)
        S, A, Hh = np.meshgrid(np.linspace(-pad, b.D + pad, n), np.linspace(-t / 2 - pad, t / 2 + pad, 4),
                               np.linspace(0.0, b.H + pad, n), indexing="ij")
        out.append(np.array([b.to_base(s_, a_, h_) for s_, a_, h_ in zip(S.ravel(), A.ravel(), Hh.ravel())]))
    return np.vstack(out) if out else np.zeros((0, 3))


def books_clear(q0, q1, books, steps=80, pad=0.0):
    """No book point inside the gripper + camera envelope anywhere on the joint path q0 -> q1."""
    from vision.safety import fk_frames
    P = book_points(books)
    if not len(P):
        return True, "no books"
    for s in np.linspace(0.0, 1.0, steps):
        F = fk_frames((1 - s) * np.asarray(q0) + s * np.asarray(q1))[-1]
        Fi = np.linalg.inv(F)
        pf = P @ Fi[:3, :3].T + Fi[:3, 3]
        for lo, hi in PROF.envelope:
            inside = np.all((pf >= np.asarray(lo) - pad) & (pf <= np.asarray(hi) + pad), axis=1)
            if inside.any():
                return False, f"the gripper would sweep through a book at {100 * s:.0f} % of the move"
    return True, "clear of the books"


def route(q0, q1, books):
    """Joint-move legs from q0 to q1 that keep the gripper + camera envelope out of the books: direct, or via Q_HIGH."""
    if not books or books_clear(q0, q1, books)[0]:
        return [q1]
    if books_clear(q0, Q_HIGH, books)[0] and books_clear(Q_HIGH, q1, books)[0]:
        return [Q_HIGH, q1]
    raise RuntimeError("no joint route clear of the books")


def goto(cell, q, a, label, books=None):
    from real_session import goto as rs_goto
    q_from = cell.q()
    legs = route(q_from, q, books)
    for k, qk in enumerate(legs):
        nm = label if k == len(legs) - 1 else f"{label}: via the raised horizontal pose"
        if books:
            print(f"   {nm}: {books_clear(q_from, qk, books)[1]}")
        if a.execute:
            rs_goto(cell, qk, a, nm)
        else:                                       # dry run: plan each leg from the previous leg's end
            pm = plan_joint_move(q_from, qk, v_max=0.95 * a.v_max, z_table=Z_TABLE)
            print(f"   {nm}: {pm['duration']:.0f} s at <= {1e3 * a.v_max:.0f} mm/s, table/self {pm['msg']} (dry run)")
            if not pm["ok"]:
                raise RuntimeError(f"{nm}: {pm['msg']}")
        q_from = qk


def servo(cell, safety, T_goal, tcp_z, v_max, w_max, timeout, f_abort=12.0, state=None, label=""):
    """Straight-line flange servo to T_goal (base frame) through the barrier filter; stops on arrival, timeout or a
    contact force jump > f_abort (N) since the start."""
    f0 = cell.ft()[:3]
    t_end = cell.clock() + timeout
    period = 0.02
    reason = "timeout"
    while cell.clock() < t_end:
        cell.check()
        T = cell.rob.flange_pose()
        tcp = (T @ np.array([0.0, 0.0, tcp_z, 1.0]))[:3]
        goal_tcp = (T_goal @ np.array([0.0, 0.0, tcp_z, 1.0]))[:3]
        e_p = goal_tcp - tcp
        e_r = rotvec(T_goal[:3, :3] @ T[:3, :3].T)
        if np.linalg.norm(e_p) < 0.0015 and np.linalg.norm(e_r) < np.radians(0.5):
            reason = "arrived"
            break
        df = float(np.linalg.norm(cell.ft()[:3] - f0))
        if df > f_abort:
            reason = f"contact force jump {df:.1f} N"
            break
        v = 1.5 * e_p
        n = np.linalg.norm(v)
        if n > v_max:
            v *= v_max / n
        if n < 0.004 and np.linalg.norm(e_p) > 0.0015:
            v = e_p / np.linalg.norm(e_p) * 0.004       # creep the last mm
        w = 1.0 * e_r
        nw = np.linalg.norm(w)
        if nw > w_max:
            w *= w_max / nw
        twist, _ = safety.filter_twist(T, tcp, np.r_[v, w])
        cell.rob.speedl(list(twist), acc=0.1, min_time=2 * period)
        if state is not None:
            state["z"] = float(tcp[2])
        cell.sleep(period)
    cell.rob.speedl([0, 0, 0, 0, 0, 0], acc=0.1, min_time=period)
    cell.sleep(0.3)
    print(f"   servo {label}: {reason}")
    return reason


def wait_gripper(cell, timeout, state=None, until_obj=False):
    t_end = cell.clock() + timeout
    cell.sleep(0.3)
    last, still = None, 0
    while cell.clock() < t_end:
        pos, obj = cell.gripper.get_position(), cell.gripper.get_object_status()
        if state is not None:
            state.update(gpos=pos, gobj=obj)
        if until_obj and obj in (1, 2):
            break
        still = still + 1 if pos == last else 0
        last = pos
        if not until_obj and still >= 4:
            break
        cell.sleep(0.1)
    return cell.gripper.get_position(), cell.gripper.get_object_status()


# ----------------------------------------------------------------------------------------------- planning
def view_target(books=None):
    if books:
        g = books
        c = np.mean([b.to_base(b.D / 2, 0, b.H) for b in g], 0)
        return c
    O = np.mean([SEEN[k]["O"] for k in SEEN], 0)
    return np.array([O[0] + SEEN_D / 2, O[1], 0.29])


def plan_view(q0, target, dist=0.50):
    w = WristCamera.active(warn=False)
    sf = SafetyFilter(SafetyConfig(z_table=Z_TABLE))
    best = None
    for yaw_deg in range(-180, 180, 15):
        T = view_pose(w, target, distance=dist, pixel=(0.5, 0.30), yaw=np.radians(yaw_deg))
        q, err = ik(T, q0)
        if err > 1e-5 or not joints_ok(q) or not sf.check_q(q).safe:
            continue
        lead = float(np.abs(q - q0).max())
        if best is None or lead < best[0]:
            best = (lead, q, yaw_deg)
    if best is None:
        raise RuntimeError("no safe top-down view pose found")
    return best[1]


def book_model(b: bp.Book, mass=None) -> rm.BookModel:
    return rm.BookModel(D=b.D, H=b.H, t0=b.t0, t1=b.t1, m=mass or rm.BookModel.m)


def plan_trial(books, kind, q_now, a):
    green = next((b for b in books if b.color == "green"), None)
    if green is None:
        raise RuntimeError(f"no green book among {[b.color for b in books]}")
    others = [b for b in books if b is not green]
    nb = min(others, key=lambda o: np.linalg.norm(o.O - green.O)) if others else None
    side = (1 if (nb.O - green.O) @ green.v > 0 else -1) if nb is not None else 1
    model = book_model(green)
    maps = rm.reward_map(model, F=FORCE_N)

    def gap_at(s0, s1):
        if nb is None:
            return np.inf
        return float(np.min(bp.side_gap(green, nb, np.linspace(max(0.0, s0), min(green.D, s1), 5), side)))

    def fits(s):
        return gap_at(s - rm.PAD_ACROSS / 2, s + rm.PAD_ACROSS / 2) >= BLADE_T + 0.012
    good, bad = rm.choose(model, maps, gap_ok=fits)
    g = good if kind == "success" else bad
    up = np.array([0.0, 0.0, 1.0])
    if g.approach == "top":
        s_lo, s_hi = g.s - rm.PAD_ACROSS / 2, g.s + rm.PAD_ACROSS / 2
        t_contact = float(green.thickness(max(0.0, s_lo)))
        p = green.to_base(g.s, 0.0, g.h)
        z_t = -up
        pre_off = 0.10 * up
    else:
        s_lo, s_hi = -0.005, rm.PAD_ALONG - 0.005
        t_contact = green.t0
        s_tcp = rm.PAD_ALONG / 2 - 0.005
        p = green.to_base(s_tcp, 0.0, g.h)
        z_t = green.u
        pre_off = -0.12 * green.u
    gap = gap_at(s_lo, s_hi)
    w_open = float(np.clip(t_contact + gap - BLADE_T, t_contact + 0.016, 0.150))
    if not np.isfinite(gap):
        w_open = float(min(t_contact + 0.04, 0.150))
    x_t = green.v.copy()
    y_t = np.cross(z_t, x_t)
    R = np.stack([x_t, y_t, z_t], 1)
    w_contact = max(PROF.min_width, t_contact - 0.002)
    tcp_contact = PROF.tcp_z(w_contact)
    T_tcp = np.eye(4)
    T_tcp[:3, :3], T_tcp[:3, 3] = R, p
    T_fl = T_tcp.copy()
    T_fl[:3, 3] = p - R @ np.array([0.0, 0.0, tcp_contact])
    T_pre = T_fl.copy()
    T_pre[:3, 3] += pre_off
    # top: both tool-x signs (take the IK closest to the current joints); side: camera up only, rolled about the
    # approach axis by up to 5 deg if needed to keep wrist 3 inside its limit (the user's own horizontal pose is
    # rolled 4.6 deg)
    cands = []
    sf = SafetyFilter(SafetyConfig(z_table=Z_TABLE))
    options = ([(0.0, False), (0.0, True)] if g.approach == "top"
               else [(np.radians(r), False) for r in (0, -1, -2, -3, -4, -5, 1, 2, 3, 4, 5)])
    for roll, flip in options:
        Rk = R @ _rz(roll) @ (np.diag([-1.0, -1.0, 1.0]) if flip else np.eye(3))
        Tf, Tp = np.eye(4), np.eye(4)
        Tf[:3, :3] = Tp[:3, :3] = Rk
        Tf[:3, 3] = p - Rk @ np.array([0.0, 0.0, tcp_contact])
        Tp[:3, 3] = Tf[:3, 3] + pre_off
        for seed in (q_now, Q_SIDE_SEED):
            q_pre, e1 = ik(Tp, seed)
            q_g, e2 = ik(Tf, q_pre)
            if (e1 < 1e-5 and e2 < 1e-5 and joints_ok(q_pre) and joints_ok(q_g) and sf.check_q(q_pre).safe
                    and sf.check_q(q_g).safe):
                cands.append((abs(roll), float(np.abs(q_pre - q_now).max()), flip, Tf, Tp, q_pre, q_g, roll))
        if cands:
            break
    if not cands:
        raise RuntimeError("no IK for the grasp")
    _, _, flip, T_fl, T_pre, q_pre, q_g, roll = min(cands, key=lambda c: (c[0], c[1]))
    T_lift = T_fl.copy()
    T_lift[:3, 3] += LIFT * up
    q_stage = None
    if g.approach == "side":                       # high and in front of the spines, same orientation
        T_st = T_pre.copy()
        T_st[:3, 3] += -0.18 * green.u + (green.H + 0.10 - g.h) * up
        q_stage, e = ik(T_st, Q_SIDE_SEED)
        if e > 1e-5 or not joints_ok(q_stage) or not sf.check_q(q_stage).safe:
            raise RuntimeError("no safe staging pose in front of the books")
    return {"kind": kind, "grasp": g, "good": good, "bad": bad, "green": green, "neighbour": nb, "side": side,
            "model": model, "maps": maps, "gap": gap, "w_open": w_open, "t_contact": t_contact, "T_grasp": T_fl,
            "T_pre": T_pre, "T_lift": T_lift, "q_stage": q_stage, "q_pre": q_pre,
            "waypoints": ([Q_SIDE_SEED, q_stage] if q_stage is not None else []) + [q_pre], "q_grasp": q_g, "tcp_open": PROF.tcp_z(w_open),
            "tcp_contact": tcp_contact, "roll_deg": float(np.degrees(roll)), "reg_open": PROF.register_for_width(w_open), "reg_force": force_register(FORCE_N)}


def plan_side(frame, kind, q_now, a, top_books):
    """Librarian-style grasp from the spine side, in the user's own horizontal tool orientation (camera up, wrist 3 at
    356 deg). Green book: lateral centre, thickness, height, depth from the top-down look; how far in from the
    nearest spine surface in the live side view (the conservative choice)."""
    from vision.safety import fk_frames
    target = getattr(a, "book", "green")
    green = next(b for b in top_books if b.color == target)          # the target book (named green for history)
    blue = next((b for b in top_books if b.color != target), None)   # its neighbour
    F_user = fk_frames(Q_SIDE_SEED)[-1]
    R = F_user[:3, :3]
    u = R[:, 2].copy()
    u[2] = 0.0
    u /= np.linalg.norm(u)
    v = np.cross([0.0, 0.0, 1.0], u)
    yc_top = float(green.O[:2] @ v[:2])
    side = 1 if blue is None or float(blue.O[:2] @ v[:2]) > yc_top else -1     # +1: neighbour on +v (left)
    pts, rgb = frame.points_base(stride=1)
    T = (frame.meta or {}).get("T_base_flange")
    if T is not None:
        keep = ~bp.robot_mask(pts, T, 0.01)
        pts, rgb = pts[keep], rgb[keep]
    lat = pts[:, :2] @ v[:2]
    dep = pts[:, :2] @ u[:2]
    hz = pts[:, 2] - green.z_table
    orange = (rgb[:, 0].astype(int) - rgb[:, 2] > 60)            # stereo flying pixels off the orange fingers
    band = (hz > 0.05) & (hz < green.H - 0.04) & (dep > 0.30) & (dep < 0.62) & ~orange
    # nearest surface along u in 2.5 mm lateral strips around the top-view centre
    edges = np.arange(yc_top - 0.12, yc_top + 0.12, 0.0025)
    front = np.full(len(edges), np.nan)
    for i, e in enumerate(edges):
        m = band & (lat >= e) & (lat < e + 0.0025)
        if m.sum() >= 10:
            front[i] = np.percentile(dep[m], 5)
    i0 = int(np.argmin(np.abs(edges - yc_top)))
    near = np.nanmin(front[max(0, i0 - 12):i0 + 13])
    on = np.isfinite(front) & (front < near + 0.05)      # the spine face reads angled by up to ~4.5 cm in depth
    idx = np.nonzero(on)[0]                              # holes <= 15 mm inside a spine are occlusion / dropouts
    for k1, k2 in zip(idx[:-1], idx[1:]):
        if 1 < k2 - k1 <= 6:
            on[k1:k2] = True
    if not on[i0]:
        cand = np.nonzero(on)[0]
        i0 = int(cand[np.argmin(np.abs(cand - i0))])
    lo = hi = i0
    while hi + 1 < len(on) and on[hi + 1]:
        hi += 1
    while lo - 1 >= 0 and on[lo - 1]:
        lo -= 1
    # the edge next to the gap (where one blade goes) is measured; the centre comes from that edge and the top
    # view's thickness (the far side may be hidden by a finger)
    t0 = float(green.t0)
    if side > 0:
        y_edge = edges[hi] + 0.0025
        yc = y_edge - t0 / 2
        j = hi + 1
        while j < len(on) and not on[j]:
            j += 1
        gap = (edges[j] - y_edge) if j < len(on) else np.inf
    else:
        y_edge = edges[lo]
        yc = y_edge + t0 / 2
        j = lo - 1
        while j >= 0 and not on[j]:
            j -= 1
        gap = (y_edge - (edges[j] + 0.0025)) if j >= 0 else np.inf
    span = np.isfinite(front) & (edges >= yc - t0 / 2) & (edges < yc + t0 / 2)
    x_side = float(np.nanmedian(front[span]))              # median spine surface (the runs that gripped used this;
                                                           # the nearest point put the pads ~5 mm short: they missed)
    if not (0.045 <= t0 <= 0.095):
        raise RuntimeError(f"{target} spine width {1e3 * t0:.0f} mm: not trusted")
    x_top = float(green.O[:2] @ u[:2])
    x_s = x_side
    print(f"   side view: {target} spine {1e3 * t0:.0f} mm wide, centre {1e3 * yc:.0f} mm across (top view "
          f"{1e3 * yc_top:.0f}), face at {1e3 * x_side:.0f} mm along the approach (top view {1e3 * x_top:.0f}); "
          f"gap to the neighbour ({'left' if side > 0 else 'right'}) {1e3 * gap:.0f} mm")
    O = x_s * u + yc * v
    book = bp.Book(target, np.array([O[0], O[1], green.z_table]), u, v, green.D, green.H, t0, green.t1 * t0 / green.t0,
                   green.z_table)
    model = book_model(book, a.mass)
    maps = rm.reward_map(model, F=FORCE_N)
    hs = np.asarray(maps["h"])
    if a.task == "pull":                               # librarian: pull it out along the table
        pmap = rm.pull_map(model, F=FORCE_N)
        maps.update({"pull": pmap["pull"], "pull_raw": pmap["pull_raw"]})
        j = int(np.argmax(pmap["pull"] - 1e-6 * hs))    # best pull grasp (ties -> lower)
        good = rm.Grasp("side", rm.PAD_ALONG, float(hs[j]), FORCE_N)
        bad = rm.Grasp("side", rm.PAD_ALONG, float(hs[-1]), FORCE_N)
    else:
        j = int(np.argmax(maps["side"] + 1e-6 * hs))    # best side grasp for lifting (ties -> higher)
        good = rm.Grasp("side", rm.PAD_ALONG, float(hs[j]), FORCE_N)
        bad = rm.Grasp("side", rm.PAD_ALONG, float(hs[0]), FORCE_N)
    if getattr(a, "pinch_h", None):                     # the user's choice of pinch height (e.g. mid-spine)
        if kind == "success":
            good = rm.Grasp("side", rm.PAD_ALONG, float(a.pinch_h), FORCE_N)
        else:
            bad = rm.Grasp("side", rm.PAD_ALONG, float(a.pinch_h), FORCE_N)
    g = good if kind == "success" else bad
    w_open = float(np.clip(t0 + gap - BLADE_T, t0 + 0.016, 0.150)) if np.isfinite(gap) else min(t0 + 0.04, 0.150)
    if getattr(a, "open", None):
        w_open = float(min(a.open, 0.150))
    w_contact = max(PROF.min_width, t0 - 0.002)
    tcp_contact = PROF.tcp_z(w_contact)
    s_tcp = rm.PAD_ALONG / 2 + getattr(a, "insert", -0.002)   # pad's palm-side edge relative to the spine surface
    p = book.to_base(s_tcp, 0.0, g.h)
    sol = None
    for roll in (0.0, -2.0, -4.0, 2.0):                    # wrist 3 sits near +357 deg: roll the jaw a little if needed
        Rk = R @ _rz(np.radians(roll))
        T_fl = np.eye(4)
        T_fl[:3, :3] = Rk
        T_fl[:3, 3] = p - Rk @ np.array([0.0, 0.0, tcp_contact])
        T_pre = T_fl.copy()
        T_pre[:3, 3] -= 0.15 * u
        T_lift = T_fl.copy()
        T_lift[2, 3] += LIFT
        q_pre, e1 = ik(T_pre, Q_SIDE_SEED)
        q_g, e2 = ik(T_fl, q_pre)
        q_l, e3 = ik(T_lift, q_g)
        if max(e1, e2, e3) < 1e-5 and joints_ok(q_pre) and joints_ok(q_g) and joints_ok(q_l):
            sol = (roll, T_fl, T_pre, T_lift, q_pre, q_g)
            break
    if sol is None:
        raise RuntimeError("no IK for the side grasp (wrist 3 limit)")
    roll, T_fl, T_pre, T_lift, q_pre, q_g = sol
    return {"kind": kind, "grasp": g, "good": good, "bad": bad, "green": book, "neighbour": blue, "side": 1,
            "model": model, "maps": maps, "gap": gap, "w_open": w_open, "t_contact": t0, "T_grasp": T_fl,
            "T_pre": T_pre, "T_lift": T_lift, "q_stage": None, "q_pre": q_pre, "q_grasp": q_g,
            "waypoints": [q_pre], "tcp_open": PROF.tcp_z(w_open), "tcp_contact": tcp_contact, "roll_deg": float(roll),
            "reg_open": PROF.register_for_width(w_open), "reg_force": force_register(FORCE_N), "x_side": x_side,
            "x_top": x_top}


# ----------------------------------------------------------------------------------------------- close-range refine
TIP_BEYOND_PAD = 0.028          # blade plate beyond the pad's far edge (blade v1)


def flange_points(cell, n=4):
    """Points of the last n frames in the FLANGE frame (camera -> flange calibration only, no arm kinematics)."""
    Tfc = WristCamera.active(warn=False).T_flange_cam
    P, C = [], []
    pump = getattr(cell, "pump", None)
    frames = pump.frames_after(n) if pump is not None and pump.is_alive() else [cell.grab() for _ in range(n)]
    for f in frames:
        xyz = f.xyz.reshape(-1, 3)
        ok = np.isfinite(xyz).all(1)
        P.append(xyz[ok] @ Tfc[:3, :3].T + Tfc[:3, 3])
        C.append(f.rgb.reshape(-1, 3)[ok])
    return np.vstack(P), np.vstack(C), f


def measure_between_fingers(cell, pl, out=None, tag="refine"):
    """In the flange frame (tool x across the jaw, y up, z along the approach):
       blades  orange points: inner faces (jaw centre line) and tips (real pad depth)
       spine   nearest non-orange surface along z in 5 mm strips of x, at the pads' height
    Returns the lateral offset of the spine centre from the jaw centre, the spine front, the blade tips, widths."""
    P, C, f = flange_points(cell)
    R, B = C[:, 0].astype(int), C[:, 2].astype(int)
    orange = (R > 140) & (R - B > 70)
    blade = orange & (np.abs(P[:, 1]) < 0.035) & (P[:, 2] > 0.18) & (P[:, 2] < 0.40) & (np.abs(P[:, 0]) < 0.12)
    info = {}
    if blade.sum() > 50:
        Lb, Rb = blade & (P[:, 0] > 0.0), blade & (P[:, 0] < 0.0)
        if Lb.sum() > 20 and Rb.sum() > 20:
            xl = float(np.percentile(P[Lb, 0], 3))
            xr = float(np.percentile(P[Rb, 0], 97))
            info.update(jaw_mid=0.5 * (xl + xr), jaw_gap=xl - xr,
                        tip_z=float(np.percentile(P[blade, 2], 99)))
    band = ~orange & (P[:, 1] > -0.03) & (P[:, 1] < 0.05) & (P[:, 2] > 0.27) & (P[:, 2] < 0.70) & (np.abs(P[:, 0]) < 0.15)
    # z > 0.27: beyond the 2F-140 links and blade housings (the camera sees them up to ~0.25)
    xs = np.arange(-0.15, 0.15, 0.005)
    front = np.full(len(xs), np.nan)
    for i, x0 in enumerate(xs):
        m = band & (P[:, 0] >= x0) & (P[:, 0] < x0 + 0.005)
        if m.sum() >= 15:
            front[i] = np.percentile(P[m, 2], 5)
    mid = info.get("jaw_mid", 0.0)
    i0 = int(np.argmin(np.abs(xs + 0.0025 - mid)))
    if not np.isfinite(front[i0]):
        cand = np.nonzero(np.isfinite(front))[0]
        i0 = int(cand[np.argmin(np.abs(cand - i0))])
    near = np.nanmin(front[max(0, i0 - 10):i0 + 11])
    on = np.isfinite(front) & (front < near + 0.03)
    if not on[i0]:
        cand = np.nonzero(on)[0]
        i0 = int(cand[np.argmin(np.abs(cand - i0))])
    lo = hi = i0
    while lo - 1 >= 0 and on[lo - 1]:
        lo -= 1
    while hi + 1 < len(on) and on[hi + 1]:
        hi += 1
    x_r, x_l = xs[lo], xs[hi] + 0.005
    info.update(spine_left=float(x_l), spine_right=float(x_r), spine_mid=0.5 * (x_l + x_r), spine_width=float(x_l - x_r),
                spine_front=float(np.nanmedian(front[lo:hi + 1])))
    j = hi + 1
    while j < len(on) and not on[j]:
        j += 1
    info["neighbour_edge"] = float(xs[j]) if j < len(on) else None          # +x (left) side
    j = lo - 1
    while j >= 0 and not on[j]:
        j -= 1
    info["neighbour_edge_right"] = float(xs[j] + 0.005) if j >= 0 else None  # -x (right) side
    if out is not None:
        np.savez(out / f"{tag}_flange_points.npz", P=P[::7], C=C[::7])
        import cv2
        cv2.imwrite(str(out / f"{tag}.jpg"), f.rgb[..., ::-1])
    return info


def refine_goal(cell, pl, a, out, tag):
    """Corrected flange goal from a close-range measurement (or None + reason)."""
    m = measure_between_fingers(cell, pl, out, tag)
    T = cell.rob.flange_pose()
    w_open = pl["w_open"]
    tip_model = PROF.tcp_z(w_open) + rm.PAD_ALONG / 2 + TIP_BEYOND_PAD
    tip = m.get("tip_z", tip_model)
    if abs(tip - tip_model) > 0.015:          # the plates' tips are hidden behind the housings: keep the model
        tip = tip_model
    mid = m.get("jaw_mid", 0.0)
    ne = ("-" if m["neighbour_edge"] is None else f"{1e3 * m['neighbour_edge']:+.0f}") + " / " + \
        ("-" if m.get("neighbour_edge_right") is None else f"{1e3 * m['neighbour_edge_right']:+.0f}")
    print(f"   [{tag}] jaw centre {1e3 * mid:+.1f} mm (gap {1e3 * m.get('jaw_gap', float('nan')):.0f} mm), blade tips "
          f"{1e3 * tip:.0f} mm (model {1e3 * tip_model:.0f}); spine {1e3 * m['spine_width']:.0f} mm wide, centre "
          f"{1e3 * m['spine_mid']:+.1f} mm, front {1e3 * m['spine_front']:.0f} mm; neighbour edge {ne} mm")
    if not (0.045 <= m["spine_width"] <= 0.110):
        return None, m, f"spine width {1e3 * m['spine_width']:.0f} mm not trusted"
    dx = m["spine_mid"] - mid
    # pad's palm-side edge 2 mm in front of the spine at contact; the fingertips travel toward the tip while closing
    closing_travel = PROF.tcp_z(pl["t_contact"]) - PROF.tcp_z(w_open)
    pad_near_edge_now = tip - TIP_BEYOND_PAD - rm.PAD_ALONG
    dz = (m["spine_front"] + getattr(a, "insert", -0.002)) - (pad_near_edge_now + closing_travel)
    # jaw opening that keeps both blades >= 8 mm from the neighbours and the mounting blocks (8.2 mm proud) >= 6 mm
    # from the spine: narrow the jaw if needed
    room = [w_open / 2]
    ne, nr = m.get("neighbour_edge"), m.get("neighbour_edge_right")
    if ne is not None and ne > 0:
        room.append(ne - dx - 0.008 - BLADE_T)
    if nr is not None and nr < 0:
        room.append(dx - nr - 0.008 - BLADE_T)
    w_fit = 2 * min(room)
    w_min = m["spine_width"] + 2 * (0.0082 + 0.006)
    if w_fit < w_min:
        return None, m, f"no jaw opening fits: blades need <= {1e3 * w_fit:.0f} mm, the blocks need >= {1e3 * w_min:.0f} mm"
    if w_fit < w_open - 1e-4:
        m["w_open_new"] = float(w_fit)
        w_open = w_fit
        tip_model = PROF.tcp_z(w_open) + rm.PAD_ALONG / 2 + TIP_BEYOND_PAD
        tip = tip_model
        closing_travel = PROF.tcp_z(pl["t_contact"]) - PROF.tcp_z(w_open)
        pad_near_edge_now = tip - TIP_BEYOND_PAD - rm.PAD_ALONG
        dz = (m["spine_front"] + getattr(a, "insert", -0.002)) - (pad_near_edge_now + closing_travel)
    if abs(dx) > 0.04 or dz < -0.05 or dz > 0.25:
        return None, m, f"correction too large (dx {1e3 * dx:+.0f} mm, dz {1e3 * dz:+.0f} mm)"
    G = T.copy()
    G[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([dx, 0.0, dz])
    m.update(dx=float(dx), dz=float(dz))
    return G, m, "ok"


def _apply_opening(cell, pl, m, state):
    w = m.get("w_open_new")
    if w is None:
        return
    pl["w_open"], pl["tcp_open"], pl["reg_open"] = w, PROF.tcp_z(w), PROF.register_for_width(w)
    print(f"   narrowing the jaw to {1e3 * w:.0f} mm (register {pl['reg_open']}) to clear the neighbour")
    cell.gripper.set_position(pl["reg_open"])
    wait_gripper(cell, 6.0, state)


def pad_polygon(pl, which):
    """Corners of the planned pad on the green book's near face (for the overlay)."""
    b, g = pl["green"], pl[which]
    if g.approach == "top":
        s0, s1, h0, h1 = g.s - rm.PAD_ACROSS / 2, g.s + rm.PAD_ACROSS / 2, g.h - rm.PAD_ALONG / 2, min(b.H, g.h + rm.PAD_ALONG / 2)
    else:
        s0, s1, h0, h1 = -0.005, rm.PAD_ALONG - 0.005, g.h - rm.PAD_ACROSS / 2, g.h + rm.PAD_ACROSS / 2
    a = pl["side"] * 0.5 * float(b.thickness(max(0.0, s0)))
    return np.array([b.to_base(s0, a, h0), b.to_base(s1, a, h0), b.to_base(s1, a, h1), b.to_base(s0, a, h1)])


def check_plan(pl, q_now, a):
    sf = SafetyFilter(SafetyConfig(z_table=Z_TABLE))
    msgs, ok = [], True
    for nm, q in (("pre-grasp", pl["q_pre"]), ("grasp", pl["q_grasp"])):
        r = sf.check_q(q)
        msgs.append(f"{nm}: {'OK' if r.safe else 'FAIL'} {r.message}")
        ok &= r.safe
    for nm, (A, B) in (("approach", (pl["T_pre"], pl["T_grasp"])), ("lift", (pl["T_grasp"], pl["T_lift"]))):
        good, r, i = sf.check_linear(A, B)
        msgs.append(f"{nm} line: {'OK' if good else 'FAIL at sample ' + str(i)} {r.message}")
        ok &= good
    bks = [b for b in (pl["green"], pl["neighbour"]) if b is not None]
    qa = q_now
    for qb in pl["waypoints"]:
        try:
            legs = route(qa, qb, bks)
        except RuntimeError as e:
            msgs.append(f"joint move: {e}")
            ok = False
            break
        for qc in legs:
            pm = plan_joint_move(qa, qc, v_max=0.95 * a.v_max, z_table=Z_TABLE)
            msgs.append(f"joint move ({pm['duration']:.0f} s){' via the raised pose' if len(legs) > 1 and qc is legs[0] else ''}: "
                        f"{books_clear(qa, qc, bks)[1]}; table/self: {pm['msg']}")
            ok &= pm["ok"]
            qa = qc
    tips = (pl["T_grasp"] @ np.array([0, 0, PROF.tip_z, 1.0]))[2]
    msgs.append(f"blade tips at the grasp: z = {tips:.3f} m (table {Z_TABLE})")
    ok &= tips > Z_TABLE + 0.02
    if not np.isfinite(pl["gap"]) or pl["gap"] >= BLADE_T + 0.012:
        msgs.append(f"gap beside the book for the blade: {1e3 * pl['gap']:.0f} mm, open to {1e3 * pl['w_open']:.0f} mm")
    else:
        msgs.append(f"gap beside the book too narrow for the blade: {1e3 * pl['gap']:.0f} mm")
        ok = False
    return ok, msgs


# ----------------------------------------------------------------------------------------------- recording
class FTLogger(threading.Thread):
    def __init__(self, cell, rate=125.0):
        super().__init__(daemon=True)
        self.cell, self.rate, self.rows, self.stop_ = cell, rate, [], False
        self.events = []

    def run(self):
        while not self.stop_:
            try:
                self.rows.append((time.time(), *self.cell.ft(), *self.cell.poses.latest()[1][:3, 3]))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0 / self.rate)

    def mark(self, label, **kw):
        self.events.append({"t": time.time(), "label": label, **kw})

    def close(self, path):
        self.stop_ = True
        self.join(timeout=1.0)
        np.savez(path, ft=np.array(self.rows), cols=np.array(["t", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "x", "y", "z"]))


class FramePump(threading.Thread):
    """The only camera reader during a trial: reads the calibrated stream continuously so its listeners (the video
    recorder) get every frame, and keeps the latest frames for measurements (frames_after)."""

    def __init__(self, cell):
        super().__init__(daemon=True)
        self.cell, self.stop_, self.n = cell, False, 0
        self.frames = []
        self.lock = threading.Lock()
        cell.pump = self

    def run(self):
        while not self.stop_:
            try:
                f = self.cell.grab()
                with self.lock:
                    self.frames = (self.frames + [f])[-8:]
                self.n += 1
            except Exception:  # noqa: BLE001
                time.sleep(0.01)

    def frames_after(self, n, timeout=3.0):
        n0 = self.n
        t_end = time.time() + timeout
        while self.n < n0 + n and time.time() < t_end:
            time.sleep(0.01)
        with self.lock:
            return self.frames[-n:]


class SimMarks:
    def __init__(self, cell):
        self.cell, self.events, self.rows = cell, [], []
        cell.rob.callbacks.append(self._tick)
        self._next = 0.0

    def _tick(self, r):
        if r.time >= self._next:
            self._next = r.time + 1 / 125
            self.rows.append((r.time, *r.get_tcp_force(), *r.flange_pose()[:3, 3]))

    def mark(self, label, **kw):
        self.events.append({"t": self.cell.rob.time, "label": label, **kw})

    def close(self, path):
        np.savez(path, ft=np.array(self.rows), cols=np.array(["t", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "x", "y", "z"]))


def write_sim_video(cell, path):
    import cv2
    import imageio_ffmpeg
    if not cell.ext:
        return
    h, w = cell.ext[0][0].shape[:2]
    wr = imageio_ffmpeg.write_frames(str(path), (w, h), fps=15, quality=7, macro_block_size=1)
    wr.send(None)
    for img, st in cell.ext:
        img = img.copy()
        cv2.rectangle(img, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.putText(img, st.get("title", "")[:100], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"{st.get('phase', '')}   {st.get('force', '')}"[:110], (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        wr.send(np.ascontiguousarray(img))
    wr.close()


# ----------------------------------------------------------------------------------------------- steps
def observe(cell, out: Path, tag="look"):
    import cv2
    f = cell.grab()
    for _ in range(0 if cell.sim else 4):
        f = cell.grab()
    books = bp.find_books(f)
    out.mkdir(parents=True, exist_ok=True)
    f.save(out / f"{tag}.npz")
    cv2.imwrite(str(out / f"{tag}.jpg"), bp.draw(f, books)[..., ::-1])
    for b in books:
        print("  " + b.summary())
    return f, books


def scene_still(cell, wait=1.5):
    """Two looks `wait` s apart must agree (nobody placing things / reaching in)."""
    if cell.sim:
        return True, "sim"
    f1 = cell.grab()
    t_end = time.time() + wait
    while time.time() < t_end:
        f2 = cell.grab()
    z1, z2 = f1.depth, f2.depth
    both = np.isfinite(z1) & np.isfinite(z2) & (z1 < 1.0)
    moved = float(np.mean(np.abs(z1[both] - z2[both]) > 0.02)) if both.any() else 1.0
    return moved < 0.01, f"{100 * moved:.2f} % of near pixels moved > 2 cm between two looks"


def seen_books():
    return [bp.Book(k, np.array([*v["O"], Z_TABLE]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), SEEN_D, v["H"],
                    v["t0"], v["t1"], Z_TABLE) for k, v in SEEN.items()]


def look(cell, a, out):
    q0 = cell.q()
    target = view_target()
    q_view = plan_view(q0, target)
    print(f"top-down view over {np.round(target, 3).tolist()}: q (deg) {np.round(np.degrees(q_view), 1).tolist()}")
    goto(cell, q_view, a, "top-down view over the books", seen_books())
    if a.execute:
        f, books = observe(cell, out, "look")
        if books:
            print(f"   table plane under the books: {1e3 * (np.median([b.z_table for b in books]) - Z_TABLE):+.1f} mm "
                  "from the calibration's table (trial refuses beyond 10 mm)")
        (out / "q_view.json").write_text(json.dumps(np.degrees(q_view).tolist()))
        (out / "books.json").write_text(json.dumps([b.to_dict() for b in books], indent=1))
        return f, books
    return None, []


def load_top_books(path):
    d = json.loads(Path(path).read_text())
    return [bp.Book(b["color"], np.array(b["O"]), np.array(b["u"]), np.array(b["v"]), b["D"], b["H"], b["t0"], b["t1"],
                    b["z_table"], None, tuple(b["rgb"]), b["fit_rms_mm"]) for b in d]


def trial(cell, a, out, kind):
    out.mkdir(parents=True, exist_ok=True)
    if a.approach == "side":
        import cv2
        if not cell.sim and cell.gripper is not None:   # fingers out of the camera's way for the far look
            cell.gripper.set_speed(255)
            cell.gripper.set_position(0)
            wait_gripper(cell, 6.0)
        f = cell.grab()
        for _ in range(0 if cell.sim else 4):
            f = cell.grab()
        f.save(out / f"{kind}_look.npz")
        cv2.imwrite(str(out / f"{kind}_look.jpg"), f.rgb[..., ::-1])
        top = load_top_books(a.top_books)
        books = [b for b in top if b.color in ("green", "blue")]
        q_now = cell.q()
        pl = plan_side(f, kind, q_now, a, books)
        return _execute(cell, a, out, kind, f, books, pl, q_now)
    f, books = observe(cell, out, f"{kind}_look")
    q_now = cell.q()
    if books and not cell.sim:
        dz = float(np.median([b.z_table for b in books])) - Z_TABLE
        print(f"   table plane under the books: {1e3 * dz:+.1f} mm from the calibration's table (z = {Z_TABLE})")
        if abs(dz) > 0.010:
            raise RuntimeError(f"the table appears {1e3 * dz:+.0f} mm off: the camera may have moved when the fingers "
                               "were changed; re-check the hand-eye calibration (vision/zed_calibration_live) first")
    pl = plan_trial(books, kind, q_now, a)
    return _execute(cell, a, out, kind, f, books, pl, q_now)


def _execute(cell, a, out, kind, f, books, pl, q_now):
    books = [b for b in (pl["green"], pl["neighbour"]) if b is not None]
    g = pl["grasp"]
    d = rm.describe(pl["model"], g)
    if getattr(a, "task", "lift") == "pull":
        r_, m_, fb_ = rm.outcome_pull(pl["model"], g)
        d = {"grasp": g.__dict__, "nominal_reward": r_, "mode": m_, "fbd": fb_,
             "smoothed_reward": float(np.interp(g.h, pl["maps"]["h"], pl["maps"]["pull"]))}
    print(f"{kind} grasp ({g.approach}): s {1e3 * g.s:.0f} mm, h {1e3 * g.h:.0f} mm, F {g.F:.0f} N -> FBD {d['mode']} "
          f"(rho {d['fbd'].get('rho', float('nan')):.2f}, lever {1e3 * d['fbd'].get('lever_m', float('nan')):.0f} mm), "
          f"reward {d['nominal_reward']:.2f} nominal / {d['smoothed_reward']:.2f} smoothed")
    print(f"   jaw roll about the approach axis {pl['roll_deg']:.0f} deg; q pre-grasp (deg) "
          f"{np.round(np.degrees(pl['q_pre']), 1).tolist()}")
    print(f"   open to {1e3 * pl['w_open']:.0f} mm (register {pl['reg_open']}), close at register {pl['reg_force']} "
          f"(~{FORCE_N:.0f} N/finger); contact width ~{1e3 * pl['t_contact']:.0f} mm")
    ok, msgs = check_plan(pl, q_now, a)
    for m_ in msgs:
        print("   " + m_)
    import cv2
    img = bp.draw(f, books, [("success", pad_polygon(pl, "good"), (0, 255, 0)), ("failure", pad_polygon(pl, "bad"), (255, 60, 60))])
    cv2.imwrite(str(out / f"{kind}_plan.jpg"), img[..., ::-1])
    rm.save(out / f"{kind}_reward.json", pl["model"], pl["maps"], pl["good"], pl["bad"])
    if not ok:
        raise RuntimeError("the plan fails the checks")
    if not a.execute:
        print("   dry run: not moving (add --execute)")
        return pl
    still, why = scene_still(cell)
    print(f"   scene check: {why}")
    if not still:
        raise RuntimeError(f"not moving: {why}")
    safety = SafetyFilter(SafetyConfig(z_table=Z_TABLE, v_max=a.v_max, w_max=a.w_max, point_v_max=a.v_max))
    task = getattr(a, "task", "lift")
    where = "mid" if abs(g.h - pl["green"].H / 2) < 0.03 else ("top" if g.h > pl["green"].H / 2 else "low")
    obj = getattr(a, "label", None) or f"{pl['green'].color} book"
    title = (f"{'SUCCESS' if kind == 'success' else 'FAILURE'} case ({task}): {obj}, side grasp, {where} of the front "
             f"(h={1e3 * g.h:.0f} mm), {FORCE_N:.0f} N/finger, no touch sensing, <= {1e3 * a.v_max:.0f} mm/s")
    state = {"title": title, "phase": "start", "t0": time.time(), "force": ""}
    rec, log = None, None
    if cell.sim:
        cell.state = state
        log = SimMarks(cell)
    else:
        from real_session import Recorder
        if cell.gripper._get("STA") != 3:
            print("   activating the gripper (it opens and closes once) ...")
            cell.gripper.activate(timeout=15.0)
        rec = Recorder(out / f"{kind}.mp4", state)
        cell.stream.listeners.append(rec.on_frame)
        pump = FramePump(cell)               # nothing else reads the camera during the trial: keep frames flowing
        pump.start()
        log = FTLogger(cell)
        log.start()
    res = {"kind": kind, "grasp": g.__dict__, "fbd": d}
    try:
        def phase(p, **kw):
            state["phase"] = p
            log.mark(p, **kw)
            print(f" -> {p}")
        names = (["your horizontal pose (in front of the books)", "staging pose in front of the books"]
                 if pl["q_stage"] is not None else []) + ["pre-grasp"]
        for nm, qw in zip(names, pl["waypoints"]):
            phase(f"to {nm}")
            goto(cell, qw, a, nm, books)
        phase("open beside the book")
        cell.gripper.set_speed(0)
        cell.gripper.set_force(pl["reg_force"])
        cell.gripper.set_position(pl["reg_open"])
        wait_gripper(cell, 8.0, state)
        if a.approach == "side" and not cell.sim:
            phase("measure between the fingers")
            G, m1, why = refine_goal(cell, pl, a, out, f"{kind}_refine1")
            res["refine1"] = m1
            if G is None:
                raise RuntimeError(f"close-range measurement: {why}")
            _apply_opening(cell, pl, m1, state)
            T_now = cell.rob.flange_pose()
            G_half = G.copy()
            G_half[:3, 3] = T_now[:3, 3] + 0.5 * (G[:3, 3] - T_now[:3, 3])
            G_half[:3, 3] += T_now[:3, :3] @ np.array([0.5 * m1["dx"], 0.0, 0.0])   # lateral fully corrected first
            phase("approach (half)")
            r = servo(cell, safety, G_half, pl["tcp_open"], min(V_APPROACH, 0.6 * a.v_max), a.w_max, 60.0, 6.0, state,
                      "approach half")
            if r != "arrived":
                raise RuntimeError(f"approach stopped: {r}")
            phase("re-measure")
            G, m2, why = refine_goal(cell, pl, a, out, f"{kind}_refine2")
            res["refine2"] = m2
            if G is None:
                raise RuntimeError(f"close-range re-measurement: {why}")
            _apply_opening(cell, pl, m2, state)
            pl["T_grasp"] = G
            T_l = G.copy()
            T_l[2, 3] += LIFT
            pl["T_lift"] = T_l
            phase("approach")
            r = servo(cell, safety, G, pl["tcp_open"], min(V_APPROACH, 0.6 * a.v_max), a.w_max, 60.0, 6.0, state,
                      "approach")
        else:
            phase("approach")
            r = servo(cell, safety, pl["T_grasp"], pl["tcp_open"], min(V_APPROACH, 0.6 * a.v_max), a.w_max, 60.0, 12.0,
                      state, "approach")
        if r != "arrived":
            raise RuntimeError(f"approach stopped: {r}")
        phase("close")
        cell.gripper.set_position(255)
        pos, obj = wait_gripper(cell, 8.0, state, until_obj=True)
        res["closed"] = {"pos": pos, "obj": obj}
        print(f"   closed: pos {pos}, object status {obj}")
        cell.sleep(1.0)
        F0 = np.mean([cell.ft()[2] for _ in range(10)])
        phase("lift" if task == "lift" else "grasped", F0=float(F0))
        t_lift = cell.clock()
        loads = []
        loads_all = []
        live = {"on": True}

        def hud_load():
            while live["on"]:
                try:
                    W = -(cell.ft()[2] - F0)
                    loads_all.append(W)
                    state["force"] = f"held load {1e3 * W / 9.81:5.0f} g   (grip register {pl['reg_force']} ~ {FORCE_N:.0f} N)"
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.05)
        if not cell.sim:
            threading.Thread(target=hud_load, daemon=True).start()

        def lift_load():
            W = -(cell.ft()[2] - F0)
            loads.append((cell.clock() - t_lift, W))
            state["force"] = f"held load {1e3 * W / 9.81:5.0f} g   (grip register {pl['reg_force']} ~ {FORCE_N:.0f} N)"
            return W
        if task == "pull":
            T_out = _raised(pl["T_grasp"], 0.002)
            T_out[:3, 3] -= PULL * pl["green"].u
            phase("pull out")
            r = servo(cell, safety, T_out, pl["tcp_contact"], min(V_LIFT, 0.5 * a.v_max), a.w_max, 30.0, 40.0, state,
                      "pull")
            res["pull"] = r
            phase("hold (pulled out)")
            t_end = cell.clock() + 3.0
            while cell.clock() < t_end:
                cell.check()
                cell.sleep(0.05)
            ft = cell.ft()
            res["pull_force_N"] = float(np.asarray(ft[:3]) @ pl["green"].u)
            phase("push back")
            servo(cell, safety, _raised(pl["T_grasp"], 0.002), pl["tcp_contact"], min(V_LIFT, 0.5 * a.v_max), a.w_max, 30.0,
                  40.0, state, "push back")
            live["on"] = False
            phase("release")
            cell.gripper.set_position(pl["reg_open"])
            wait_gripper(cell, 8.0, state)
            phase("retreat")
            T_back = cell.rob.flange_pose().copy()
            T_back[:3, 3] -= 0.15 * pl["green"].u
            servo(cell, safety, T_back, pl["tcp_open"], min(V_RETREAT, 0.6 * a.v_max), a.w_max, 60.0, 25.0, state, "retreat")
            phase("back to your initial configuration")
            goto(cell, Q_SIDE_SEED, a, "your initial horizontal configuration", books)
            phase("done")
            cell.sleep(0.5)
            return pl, res
        r = servo(cell, safety, pl["T_lift"], pl["tcp_contact"], min(a.v_lift, 0.5 * a.v_max), a.w_max, 30.0, 60.0, state,
                  "lift")
        phase("hold")
        t_end = cell.clock() + a.hold
        while cell.clock() < t_end:
            lift_load()
            cell.check()
            cell.sleep(0.05)
        W = np.array([w for _, w in loads])
        res["held_load_N"] = float(np.median(W[-20:])) if len(W) else None
        res["peak_load_N"] = float(np.max(W)) if len(W) else None
        if cell.sim:
            pos_b, R_b = cell.book("green")
            res["sim_book"] = {"z": float(pos_b[2]), "tilt_deg": float(np.degrees(np.arccos(np.clip(R_b[2, 2], -1, 1))))}
            print(f"   sim: green book origin z {pos_b[2]:.3f} m, tilt {res['sim_book']['tilt_deg']:.1f} deg")
        peak = max([res["peak_load_N"] or 0.0] + loads_all + [1e-6])
        res["peak_load_N"] = float(peak)
        F_now = -(cell.ft()[2] - F0)
        dropped = F_now < 0.3 * peak
        res["dropped"] = bool(dropped)
        print(f"   held load at the end of the hold {res['held_load_N']:.1f} N ({1e3 * res['held_load_N'] / 9.81:.0f} g), "
              f"peak {peak:.1f} N, now {F_now:.1f} N -> {'DROPPED' if dropped else 'still held'}")
        live["on"] = False
        if dropped:
            phase("dropped: open, retreat at this height")
            state["force"] = f"DROPPED (peak load {1e3 * peak / 9.81:.0f} g)"
            cell.gripper.set_position(pl["reg_open"])
            wait_gripper(cell, 8.0, state)
            T_back = pl["T_lift"].copy()
            T_back[:3, 3] -= 0.15 * pl["green"].u
            servo(cell, safety, T_back, pl["tcp_open"], min(V_RETREAT, 0.6 * a.v_max), a.w_max, 60.0, 25.0, state,
                  "retreat (high)")
        else:
            phase("lower")
            servo(cell, safety, _raised(pl["T_grasp"], 0.003), pl["tcp_contact"], min(V_LIFT, 0.5 * a.v_max), a.w_max,
                  30.0, 25.0, state, "lower")
            phase("release")
            cell.gripper.set_position(pl["reg_open"])
            wait_gripper(cell, 8.0, state)
            phase("retreat")
            T_back = cell.rob.flange_pose().copy()
            T_back[:3, 3] -= 0.15 * pl["green"].u
            servo(cell, safety, T_back, pl["tcp_open"], min(V_RETREAT, 0.6 * a.v_max), a.w_max, 60.0, 25.0, state,
                  "retreat")
        if a.approach == "side":
            phase("back to your initial configuration")
            goto(cell, Q_SIDE_SEED, a, "your initial horizontal configuration", books)
        else:
            phase("back to the view")
            q_view = plan_view(cell.q(), view_target())
            goto(cell, q_view, a, "top-down view (return)", books)
        phase("done")
        cell.sleep(0.5)
    finally:
        if rec is not None:
            pump.stop_ = True
            pump.join(timeout=2.0)
            cell.stream.listeners.remove(rec.on_frame)
            rec.close()
            res["video"] = str(rec.path)
            print(f"   video -> {rec.path} ({rec.n} frames)")
        if log is not None:
            log.close(out / f"{kind}_ft.npz")
            res["events"] = log.events
        if cell.sim:
            write_sim_video(cell, out / f"{kind}_sim.mp4")
            res["video"] = str(out / f"{kind}_sim.mp4")
            cell.state = None
        (out / f"{kind}.json").write_text(json.dumps(res, indent=2, default=str))
    return pl, res


def _raised(T, dz):
    T = T.copy()
    T[2, 3] += dz
    return T


def main():
    global FORCE_N
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["look", "trial", "home"])
    ap.add_argument("--grasp", choices=["success", "failure"], default="success")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--v-max", type=float, default=0.15)
    ap.add_argument("--task", choices=["lift", "pull"], default="lift", help="lift it, or pull it out along the table")
    ap.add_argument("--v-lift", type=float, default=V_LIFT, help="lift speed (m/s)")
    ap.add_argument("--hold", type=float, default=5.0, help="hold time at the top (s)")
    ap.add_argument("--pinch-h", type=float, default=None, help="pad centre height on the spine (m), overrides the map")
    ap.add_argument("--insert", type=float, default=-0.002,
                    help="pad's palm-side edge past the spine surface (m); deeper puts the blades' mounting blocks on the spine")
    ap.add_argument("--open", type=float, default=None, help="jaw opening before the approach (m, <= 0.150)")
    ap.add_argument("--book", choices=["green", "blue"], default="green", help="which book to pick (blue: the slot "
                    "left of the green one, also used for the cheese box that replaced it)")
    ap.add_argument("--grip-n", type=float, default=None, help="grip force per finger (N); default 125 (binders)")
    ap.add_argument("--label", default=None, help="object name for the video title")
    ap.add_argument("--mass", type=float, default=None, help="book mass (kg) if measured (first trial: 1.27)")
    ap.add_argument("--approach", choices=["side", "top"], default="side",
                    help="side: from the spine like the librarian (default); top: from above (not wanted by the user)")
    ap.add_argument("--top-books", type=Path, default=OUT / "20261115" / "books.json",
                    help="side: the books measured in the top-down look")
    ap.add_argument("--w-max", type=float, default=None)
    ap.add_argument("--force", type=int, default=force_register(FORCE_N))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q-start", type=float, nargs=6)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.w_max = a.w_max or 3.0 * a.v_max
    if a.grip_n:
        FORCE_N = float(np.clip(a.grip_n, 10.0, 125.0))
    if a.v_max > 0.15 and not a.sim:
        sys.exit("--v-max above 15 cm/s is not allowed on the real robot (the user's limit)")
    out = a.out or OUT / (("sim_" if a.sim else "") + time.strftime("%Y%m%d"))
    if a.sim:
        a.execute = True
        if a.q_start is not None:
            q0 = np.radians(a.q_start)
        else:
            from vision.stream import RTDEPoses
            p = RTDEPoses(a.host)
            q0 = np.asarray(p.latest()[2], float)
            p.close()
        cell = SimBookCell(a, q0)
    else:
        cell = real_cell(a, control=a.execute, camera=a.step != "home")
    try:
        if a.step == "home":                       # back to the user's horizontal configuration
            goto(cell, Q_SIDE_SEED, a, "your initial horizontal configuration", seen_books())
        elif a.step == "look":
            look(cell, a, out)
        elif a.step == "trial":
            if cell.sim and a.approach == "top":
                look(cell, a, out)
            trial(cell, a, out, a.grasp)
    except Exception as e:  # noqa: BLE001
        print(f"STOPPED: {e!r}")
        cell.halt()
        raise
    finally:
        cell.close()


if __name__ == "__main__":
    main()
