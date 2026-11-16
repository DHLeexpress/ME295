"""Today's side lift of the green wedge binder in MuJoCo 4 (the twin), without and with the PDMS skin.

    MUJOCO_GL=egl python experiments/book_baseline/sim_v2.py                 # three conditions -> results/book_baseline/sim_v2/
    MUJOCO_GL=egl python experiments/book_baseline/sim_v2.py --video         # + the side-by-side video

Conditions (same scene, same approach from the user's horizontal pose, same pinch: mid-spine h = 144 mm, the pads' near edge
2 mm in front of the spine face; lift 20 cm at 5 cm/s, hold 3 s):
  v1          today's hardware: blade v1 without the skin. The skin cells' contacts are switched off, so the printed
              blade's own collision pieces touch the book (plastic on vinyl, mu 0.35). Fixed grip 125 N per finger
              (FixedForceGrasp, register 255).
  v2-open     blade v1 with the 0.5 mm PDMS skin (5 x 7 cells, the assembly's placeholder mu = 1.0), a gentle fixed
              grip of 10 N per finger and no feedback (FixedForceGrasp, register 0).
  v2-skin     the same skin read at 20 Hz (SkinSensor) in the loop: ShearMarginGrasp starts at 10 N, raises the Robotiq
              force register while the patch margin q < 0.5 and pauses the arm while q < 0.2.

Scene (from today's measurements where we have them): green binder D 274, H 288, spine 71 mm (top-down look),
fore-edge 45 mm (assumed: the top-down fit was poor), 1.27 kg (wrist F/T, first real lift), its spine face 0.40 m along
the approach (side view); the navy binder (0.75 kg, wrist F/T) beside it with a ~5 cm gap; cover friction 0.35
against plastic (assumed). Everything else is the repo's MuJoCo assembly (UR10e, 2F-140, blade v1, PDMS cells).

Ground truth per run (simulator state): the book's rotation in its cover plane relative to the grasp, its height,
dropped or held, the squeeze (skin cells' normal force or the commanded force), the skin margin, the wrist load.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

OUT = ROOT / "results" / "book_baseline" / "sim_v2"
Q_USER = np.radians([52.8, -74.9, 114.9, -40.8, -39.0, 356.2])     # the user's horizontal pose
Z_TABLE = 0.0065
GREEN = dict(D=0.274, H=0.288, t0=0.071, t1=0.045, m=1.27, spine_x=0.400, y=-0.706, rgba=(0.10, 0.28, 0.22, 1))
NAVY = dict(D=0.255, H=0.294, t0=0.065, t1=0.045, m=0.75, spine_x=0.405, y=-0.590, rgba=(0.10, 0.12, 0.25, 1))
PINCH_H, INSERT, LIFT, V_LIFT, HOLD = 0.144, -0.002, 0.20, 0.05, 3.0
# INSERT: the pads' near edge 2 mm in front of the spine face, so the pads (and the skin) are the contact. Deeper
# (the real runs' 25 mm) puts the blades' mounting blocks (8.2 mm proud) beside the thick spine: they touch first and
# hold the jaw open, so the skin never reaches the cover (checked: the skin read 0 N).
MU_COVER_PLASTIC = 0.35
BLADE_T = 0.004


def wedge_mesh(spec, name, b):
    verts = []
    for s_, t_ in ((0.0, b["t0"]), (b["D"], b["t1"])):
        for a_ in (-t_ / 2, t_ / 2):
            for h_ in (0.0, b["H"]):
                verts += [s_, a_, h_]
    mesh = spec.add_mesh()
    mesh.name, mesh.uservert = f"{name}_wedge", verts
    return mesh.name


def build(condition: str):
    """MuJoCo 4 model of today's scene for one condition."""
    from vision.sim.tabletop import SCENE
    from baseline.sim.scene import look_at_xyaxes
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for b in ("table", "box"):
        spec.delete(spec.body(b))
    spec.geom("floor").pos = [0.0, 0.0, -0.75]
    top = spec.worldbody.add_geom()
    top.name, top.type = "tabletop", mujoco.mjtGeom.mjGEOM_BOX
    top.size, top.pos, top.rgba = [0.75, 0.6, 0.02], [0.30, -0.50, Z_TABLE - 0.02], [0.80, 0.64, 0.42, 1]
    top.friction = [0.5, 0.005, 0.0001]
    # books, axis along the approach direction (the user's tool z, ~1.7 deg off +x)
    from vision.safety import fk_frames
    R = fk_frames(Q_USER)[-1][:3, :3]
    u = R[:, 2].copy()
    u[2] = 0.0
    u /= np.linalg.norm(u)
    yaw = float(np.arctan2(u[1], u[0]))
    for name, b in (("green", GREEN), ("navy", NAVY)):
        mesh = wedge_mesh(spec, name, b)
        body = spec.worldbody.add_body()
        body.name = f"book_{name}"
        body.pos = [b["spine_x"], b["y"], Z_TABLE + 0.0005]
        body.quat = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        body.add_freejoint().name = f"book_{name}"
        g = body.add_geom()
        g.name, g.type, g.meshname = f"book_{name}", mujoco.mjtGeom.mjGEOM_MESH, mesh
        g.mass, g.rgba = b["m"], list(b["rgba"])
        g.friction = [MU_COVER_PLASTIC, 0.005, 0.0001]
    for cname, pos, look, fovy in (("side", (0.50, -1.78, 0.40), (0.48, -0.70, 0.25), 46.0),
                                   ("front", (0.02, -0.98, 0.42), (0.45, -0.70, 0.20), 45.0)):
        cam = spec.worldbody.add_camera()
        cam.name, cam.pos = cname, list(pos)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = look_at_xyaxes(pos, look)
        cam.fovy = fovy
    m = spec.compile()
    # several contacts per convex pair on flat faces: MuJoCo 4 has multi-CCD on by default (a disable flag)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    for gi in range(m.ngeom):
        nm = m.geom(gi).name or ""
        if "_pdms_" in nm and condition in ("v1", "v1-line"):       # no skin: the printed blade's own collision
            m.geom_contype[gi] = 0                                   # pieces touch the book (MuJoCo puts the
            m.geom_conaffinity[gi] = 0                               # contact points at the ends of the line)
        if "_pdms_" in nm and condition == "v1-grid" and m.geom_contype[gi]:
            m.geom_friction[gi, 0] = MU_COVER_PLASTIC                # the same 5 x 7 contact grid as the skin,
                                                                     # made rigid below, with plastic friction
        if condition.startswith("v1") and ("blade" in nm) and m.geom_contype[gi]:
            m.geom_friction[gi, 0] = MU_COVER_PLASTIC
            if condition == "v1-line":                               # no per-contact torsional friction: the
                m.geom_condim[gi] = 3                                # twist resistance comes only from where the
                                                                     # rigid contacts sit (the FBD's line contact)
    if condition == "v1-grid":                                       # rigid: the cells' elastic joints x 1000
        for j in range(m.njnt):
            if "_pdms_" in (m.joint(j).name or ""):
                m.jnt_stiffness[j] *= 1000.0
    return m, u


def book_state(m, d, name="green"):
    b = m.body(f"book_{name}").id
    R = d.xmat[b].reshape(3, 3)
    return d.xpos[b].copy(), R


def pitch_deg(R, u):
    """Rotation of the book in its cover plane: angle of its depth axis (local x) above the horizontal along u."""
    ax = R[:, 0]
    return float(np.degrees(np.arctan2(ax[2], ax[:2] @ u[:2])))


def run_condition(condition: str, record: bool = False, fps: float = 15.0, size=(640, 480)):
    from shear_agent.control.base import run
    from shear_agent.control.margin import FixedForceGrasp, ShearMarginGrasp
    from shear_agent.robot import PDMSSkin, SimRobot, SimRobotiqGripper, SkinSensor, mat_to_pose
    from vision.grippers import profile
    PROF = profile("blade")
    m, u = build(condition)
    rob = SimRobot(model=m, verbose=False)
    mujoco.mj_setConst(m, rob.d)
    rob.reset(Q_USER)
    gripper = SimRobotiqGripper(rob, speed=255, force=0)
    gripper.set_position(0, _log=False)
    gripper._ramp = 0.0
    rob.sleep(0.5)
    skins = None
    if not condition.startswith("v1"):
        skins = {s: SkinSensor(PDMSSkin(m, s), rate_hz=20.0) for s in ("left", "right")}
        for sk in skins.values():
            rob.callbacks.append(sk.tick)
    # grasp geometry (ground truth, same rule as the real run): TCP = pad centre, 25 mm past the spine face
    from vision.safety import fk_frames
    R = fk_frames(Q_USER)[-1][:3, :3]
    v = np.cross([0.0, 0.0, 1.0], u)
    O = np.array([GREEN["spine_x"], GREEN["y"], Z_TABLE])
    gap = (NAVY["y"] - NAVY["t0"] / 2) - (GREEN["y"] + GREEN["t0"] / 2)
    w_open = float(np.clip(GREEN["t0"] + gap - BLADE_T, GREEN["t0"] + 0.016, 0.150))
    tcp_contact = PROF.tcp_z(GREEN["t0"] - 0.002)
    import reward_map as rm
    s_tcp = rm.PAD_ALONG / 2 + INSERT
    p = O + s_tcp * u + PINCH_H * np.array([0, 0, 1.0])
    rob.set_tcp((0.0, 0.0, tcp_contact, 0.0, 0.0, 0.0))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    pre = T.copy()
    pre[:3, 3] -= 0.15 * u
    log = {"t": [], "phase": [], "pitch": [], "z": [], "grip_N": [], "Q": [], "load_N": [], "frames": [], "skin": []}
    state = {"phase": "approach"}
    renderer = mujoco.Renderer(m, size[1], size[0]) if record else None
    fdir = OUT / f"frames_{condition}"
    if record:
        import shutil
        shutil.rmtree(fdir, ignore_errors=True)
        fdir.mkdir(parents=True)
    t_next = [0.0]
    pitch0 = [None]

    def tick(r):
        if r.time + 1e-9 < t_next[0]:
            return
        t_next[0] = r.time + 1.0 / fps
        pos, Rb = book_state(m, r.d)
        pt = pitch_deg(Rb, u)
        if pitch0[0] is None:
            pitch0[0] = pt
        log["t"].append(r.time)
        log["phase"].append(state["phase"])
        log["pitch"].append(pt - pitch0[0])
        log["z"].append(float(pos[2]))
        newton = 10.0 + 115.0 * np.clip(gripper.force, 0, 255) / 255.0
        if skins:
            fr = {s: sk.latest for s, sk in skins.items()}
            squeeze = float(np.mean([f.total_normal for f in fr.values()]))
            Q = float(min(f.net_margin() for f in fr.values()))
            log["skin"].append({s: (f.normal.copy(), f.shear.copy()) for s, f in fr.items()})
        else:
            squeeze, Q = (newton if gripper.get_object_status() in (1, 2) or state["phase"] not in ("approach", "insert")
                          else 0.0), float("nan")
            log["skin"].append(None)
        log["grip_N"].append(squeeze)
        log["Q"].append(Q)
        log["load_N"].append(float(-r.get_tcp_force()[2]))
        if renderer is not None:                       # frames to disk (memory): <OUT>/frames_<condition>/
            import cv2
            k = len(log["t"]) - 1
            for cam in ("side", "front"):
                renderer.update_scene(r.d, camera=cam)
                cv2.imwrite(str(fdir / f"{k:05d}_{cam}.jpg"), renderer.render()[..., ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
    rob.callbacks.append(tick)
    state["phase"] = "approach"
    gripper.set_position(PROF.register_for_width(w_open), _log=False)
    rob.movel(list(mat_to_pose(pre)), acc=0.5, vel=0.15)
    state["phase"] = "insert"
    rob.movel(list(mat_to_pose(T)), acc=0.2, vel=0.03)
    rob.sleep(0.3)
    pitch0[0] = None                                    # rotation measured from the moment the jaw closes
    if condition.startswith("v1"):
        ctrl = FixedForceGrasp(force=255, pull_dist=0.0, lift=LIFT, lift_speed=V_LIFT, hold_time=HOLD)
    elif condition == "v2-open":
        ctrl = FixedForceGrasp(force=0, pull_dist=0.0, lift=LIFT, lift_speed=V_LIFT, hold_time=HOLD)
    else:
        ctrl = ShearMarginGrasp(pull_dist=0.0, lift=LIFT, lift_speed=V_LIFT, hold_time=HOLD, q_star=0.5, q_pause=0.2,
                                force_start=0, force_step=6, abort_time=2.0)

    def on_step(obs, cmd):
        state["phase"] = cmd.phase
    hist = run(ctrl, rob, gripper, skins=skins, max_time=30.0, on_step=on_step)
    state["phase"] = hist[-1].phase if hist else "?"
    rob.sleep(0.5)
    pos, Rb = book_state(m, rob.d)
    lifted = float(pos[2] - (Z_TABLE + 0.0005))
    res = {"condition": condition, "final_phase": state["phase"], "book_lift_m": lifted,
           "max_rotation_deg": float(np.max(np.abs(log["pitch"]))) if log["pitch"] else None,
           "final_rotation_deg": float(log["pitch"][-1]) if log["pitch"] else None,
           "held_level": bool(lifted > 0.15 and abs(log["pitch"][-1]) < 5.0),
           "dropped": bool(lifted < 0.03),
           "grip_N_end": float(log["grip_N"][-1]), "grip_N_max": float(np.nanmax(log["grip_N"])),
           "gripper_register_end": int(gripper.force), "w_open": w_open, "gap": gap, "insert": INSERT,
           "pinch_h": PINCH_H, "skin_contact_N_max": (float(np.nanmax(log["grip_N"])) if skins else None),
           "mujoco": mujoco.__version__}
    if renderer is not None:
        renderer.close()
    return res, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--only", nargs="*", default=["v1-grid", "v2-open", "v2-skin", "v1", "v1-line"])
    ap.add_argument("--insert", type=float, default=None, help="override INSERT (m)")
    a = ap.parse_args()
    global INSERT
    if a.insert is not None:
        INSERT = a.insert
    OUT.mkdir(parents=True, exist_ok=True)
    results, logs = {}, {}
    for c in a.only:
        res, log = run_condition(c, record=a.video)
        results[c], logs[c] = res, log
        print(json.dumps(res))
        skin_n = np.array([[sk[s][0] for s in ("left", "right")] if sk else np.zeros((2, 7, 5))
                           for sk in log["skin"]])
        skin_s = np.array([[sk[s][1] for s in ("left", "right")] if sk else np.zeros((2, 7, 5, 2))
                           for sk in log["skin"]])
        np.savez_compressed(OUT / f"{c}_log.npz", **{k: np.asarray(v) for k, v in log.items()
                                                     if k in ("t", "pitch", "z", "grip_N", "Q", "load_N")},
                            phase=np.asarray(log["phase"]), skin_normal=skin_n, skin_shear=skin_s)
    prev = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() else {}
    prev.update(results)
    (OUT / "results.json").write_text(json.dumps(prev, indent=1))
    if a.video:
        import sim_v2_video
        sim_v2_video.compose(out=OUT / "sim_v2.mp4")


if __name__ == "__main__":
    main()
