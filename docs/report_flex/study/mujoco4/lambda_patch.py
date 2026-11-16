"""3D flex Lame check (study finding 1): one free tetrahedron under uniaxial strain e_xx, MuJoCo's nodal forces vs
linear elasticity with E = 1 MPa, nu = 0.45. Ratio 1 = correct.
argv: optional `young poisson` to enter in the XML instead of the true values (the repo's MuJoCo 3.17 workaround is
971787 0.409091)."""
import sys
import mujoco, numpy as np
E, nu, eps = 1e6, 0.45, 1e-6
E_in, nu_in = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (E, nu)
xml = f"""<mujoco><worldbody><flexcomp name="t" type="direct" dim="3" radius="0" mass="1"
  point="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
  <elasticity young="{E_in}" poisson="{nu_in}"/></flexcomp></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
d.qpos[:] = (X @ np.diag([eps, 0, 0])).ravel()                  # u = eps*x (vertex bodies: 3 slides each)
mujoco.mj_forward(m, d)
f_mj = d.qfrc_spring.reshape(4, 3)
lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
G = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])   # grad N_a
f_ex = -(1 / 6) * G @ (np.diag([lam + 2 * mu, lam, lam]) * eps)  # f_a = -V sigma grad N_a
print(f"mujoco {mujoco.__version__}, entered young={E_in:g} poisson={nu_in:g}: "
      f"x-force ratio {f_mj[1, 0] / f_ex[1, 0]:.4f} (confined, lambda+2mu), y-force ratio {f_mj[2, 1] / f_ex[2, 1]:.4f} "
      f"(lambda only); doubled lambda would give {(2 * lam + 2 * mu) / (lam + 2 * mu):.4f} / 2.0000")
