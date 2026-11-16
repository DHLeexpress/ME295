"""Force-sensor check (study finding: F/T blind to flex contacts). A 0.2 kg box rests on a pad mounted on a welded body
that carries a force sensor; the pad is a pinned 3D flex (E 1 MPa, nu 0.45) or a rigid box geom. Contact settings as on
the robot (priority 2, stiff solref)."""
import mujoco, numpy as np
PAD = {"flex": """<flexcomp name="pad" type="grid" dim="3" count="5 5 2" spacing="0.01 0.01 0.0015" radius="0"
         mass="0.0006" pos="0 0 0.00075"><elasticity young="1e6" poisson="0.45"/>
         <contact condim="3" priority="2" friction="1" solref="0.0001 1" solimp="0.99 0.99 0.001" selfcollide="none"/>
         <pin gridrange="0 0 0 4 4 0"/></flexcomp>""",
       "rigid": """<geom type="box" size="0.02 0.02 0.00075" pos="0 0 0.00075" mass="0.0006" priority="2"
         solref="0.0001 1" solimp="0.99 0.99 0.001"/>"""}
def xml(pad):
    return f"""<mujoco><option integrator="discrete" solver="CG" iterations="1000" tolerance="1e-10" timestep="0.0005"
      cone="elliptic"><flag refsafe="disable"/></option>
    <worldbody><body name="mount" pos="0 0 0.1"><site name="ft"/>{PAD[pad]}</body>
    <body name="box" pos="0 0 0.1116"><freejoint/><geom type="box" size="0.01 0.01 0.01" mass="0.2"/></body></worldbody>
    <sensor><force site="ft"/></sensor></mujoco>"""
for pad in ("rigid", "flex"):
    m = mujoco.MjModel.from_xml_string(xml(pad)); d = mujoco.MjData(m)
    for _ in range(4000):
        mujoco.mj_step(m, d)
    mujoco.mj_rnePostConstraint(m, d)
    box = m.body("box").id
    nflex = sum(1 for i in range(d.ncon) if d.contact[i].geom[0] < 0 or d.contact[i].geom[1] < 0)
    print(f"mujoco {mujoco.__version__} pad {pad:5s}: contacts {d.ncon} ({nflex} flex), box resting "
          f"{(d.xpos[box][2] - 0.1115) * 1e3:+.3f} mm above the pad top; force sensor |F| "
          f"{np.linalg.norm(d.sensordata[:3]):.3f} N (box weight 1.961 N); cfrc_ext on box {d.cfrc_ext[box][5]:+.3f} N")
