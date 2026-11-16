"""Island solver check (study robot finding): the study's one-hinge repros stepped with islands on and off. With the
3.17 bug the island run diverges (BADQACC); fixed, both runs follow the same trajectory."""
from pathlib import Path
import mujoco, numpy as np
R = Path(__file__).resolve().parent.parent / "robot" / "repro"
for name in ("minimal_repro.xml", "min_m_floor.xml", "min_m_limit.xml"):
    out = {}
    for island in (True, False):
        m = mujoco.MjModel.from_xml_path(str(R / name))
        if not island:
            m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
        d = mujoco.MjData(m)
        qs = []
        for k in range(1000):
            mujoco.mj_step(m, d)
            if k + 1 in (200, 1000):
                qs.append(d.qpos.copy())
        out[island] = (qs, d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
    (qa, ba), (qb, bb) = out[True], out[False]
    diff = [float(np.max(np.abs(a - b))) for a, b in zip(qa, qb)]
    print(f"mujoco {mujoco.__version__} {name:18s} BADQACC islands on/off {ba}/{bb}  "
          f"max|q_on - q_off| at 0.1 s {diff[0]:.1e}, at 0.5 s {diff[1]:.1e}")
