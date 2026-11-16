"""2D flex (thin shell) constants vs plate theory, static force checks (no contact, no dynamics).
A) membrane: one free triangle, homogeneous in-plane strain -> nodal forces vs plane-stress linear elasticity.
B) bending: N x N grid, w = a sin(pi x/L) sin(pi y/L) -> centre vertex force vs Kirchhoff plate D lap^2 w."""
import mujoco, numpy as np
E, t = 1e6, 1.5e-3
print(f"mujoco {mujoco.__version__} (ratio 1 = plate theory)")
for nu in (0.3, 0.45):
    lam_s, mu = E * nu / (1 - nu**2), E / (2 * (1 + nu))
    xml = f"""<mujoco><option integrator="discrete"/><worldbody><flexcomp name="s" type="direct" dim="2" radius="0.0005"
      mass="1" point="0 0 0  0.01 0 0  0 0.01 0" element="0 1 2">
      <elasticity young="{E}" poisson="{nu}" thickness="{t}" elastic2d="stretch"/></flexcomp></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    X = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0.]]); A = 0.5e-4
    G = np.array([[-1, -1], [1, 0], [0, 1.]]) / 0.01                # grad N_a
    eps, out = 1e-7, []
    for name, Fg in (("uniaxial strain", np.array([[eps, 0], [0, 0]])), ("shear", np.array([[0, eps], [0, 0]]))):
        U = np.zeros((3, 3)); U[:, :2] = X[:, :2] @ Fg.T
        d.qpos[:] = U.ravel(); mujoco.mj_forward(m, d)
        f = d.qfrc_spring.reshape(3, 3)[:, :2]
        e = 0.5 * (Fg + Fg.T)
        fex = -A * t * G @ (lam_s * np.trace(e) * np.eye(2) + 2 * mu * e)
        k = np.unravel_index(np.argmax(np.abs(fex)), fex.shape)
        out.append(f"{name} {f[k] / fex[k]:.4f}")
    print(f"  nu {nu}: membrane " + ", ".join(out))
    for N in (21, 41):
        L = 0.1; h = L / (N - 1); D = E * t**3 / (12 * (1 - nu**2))
        xml = f"""<mujoco><option integrator="discrete"/><worldbody><flexcomp name="p" type="grid" dim="2" count="{N} {N} 1"
          spacing="{h} {h} {h}" radius="0.0005" mass="1">
          <elasticity young="{E}" poisson="{nu}" thickness="{t}" elastic2d="bend"/></flexcomp></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        P = d.flexvert_xpos.copy(); x, y = P[:, 0] - P[:, 0].min(), P[:, 1] - P[:, 1].min()
        w = 1e-6 * np.sin(np.pi * x / L) * np.sin(np.pi * y / L)
        q = np.zeros(m.nq); q[2::3] = w                                # each vertex body: slides x, y, z
        d.qpos[:] = q; mujoco.mj_forward(m, d)
        c = np.argmin((x - L / 2)**2 + (y - L / 2)**2)
        fex = -D * (2 * np.pi**2 / L**2)**2 * w[c] * h * h
        print(f"  nu {nu}: bending sin x sin, {N}x{N} grid, centre vertex force {d.qfrc_spring[2::3][c] / fex:.4f}")
