"""2D flex bending energy for small prescribed curvature modes vs Kirchhoff plate energy (ratio 1 = plate theory).
E_mujoco = -1/2 u.f (forces are linear in u about the flat reference). Meshes: flexcomp grid (all diagonals one way)
and a direct mesh of the same vertices with alternating ('union jack') diagonals."""
import mujoco, numpy as np
E, t, L = 1e6, 1.5e-3, 0.1
def grid_xml(N, nu):
    h = L / (N - 1)
    return f"""<mujoco><option integrator="discrete"/><worldbody><flexcomp name="p" type="grid" dim="2" count="{N} {N} 1"
      spacing="{h} {h} {h}" radius="0.0005" mass="1">
      <elasticity young="{E}" poisson="{nu}" thickness="{t}" elastic2d="bend"/></flexcomp></worldbody></mujoco>"""
def jack_xml(N, nu):
    h = L / (N - 1); pts, el = [], []
    for j in range(N):
        for i in range(N):
            pts += [i * h, j * h, 0]
    for j in range(N - 1):
        for i in range(N - 1):
            a, b, c, dd = j * N + i, j * N + i + 1, (j + 1) * N + i + 1, (j + 1) * N + i
            el += [a, b, c, a, c, dd] if (i + j) % 2 == 0 else [a, b, dd, b, c, dd]
    return f"""<mujoco><option integrator="discrete"/><worldbody><flexcomp name="p" type="direct" dim="2" radius="0.0005"
      mass="1" point="{' '.join(f'{v:.6g}' for v in pts)}" element="{' '.join(map(str, el))}">
      <elasticity young="{E}" poisson="{nu}" thickness="{t}" elastic2d="bend"/></flexcomp></worldbody></mujoco>"""
MODES = ("cyl-x", "cyl-y", "cyl-(x+y)", "cyl-(x-y)", "sphere", "saddle", "twist")
def ratios(xml, nu):
    D = E * t**3 / (12 * (1 - nu**2))
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    P = d.flexvert_xpos.copy(); x, y = P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()
    k = 1e-3                                                            # curvature (1/m): linear regime
    modes = ((k * x**2 / 2, (k, 0, 0)), (k * y**2 / 2, (0, k, 0)),
             (k * (x + y)**2 / 4, (k / 2, k / 2, k / 2)), (k * (x - y)**2 / 4, (k / 2, k / 2, -k / 2)),
             (k * (x**2 + y**2) / 2, (k, k, 0)), (k * (x**2 - y**2) / 2, (k, -k, 0)), (k * x * y, (0, 0, k)))
    out = []
    for w, (wxx, wyy, wxy) in modes:
        q = np.zeros(m.nq); q[2::3] = w; d.qpos[:] = q; mujoco.mj_forward(m, d)
        Ek = D / 2 * ((wxx + wyy)**2 - 2 * (1 - nu) * (wxx * wyy - wxy**2)) * L * L
        out.append(-0.5 * q @ d.qfrc_spring / Ek)
    return out
print(f"mujoco {mujoco.__version__}: bending energy / Kirchhoff energy")
print(f"  {'nu':4s} {'mesh':16s} " + " ".join(f"{s:>9s}" for s in MODES))
for nu, label, xml in ((0.3, "grid 41x41", grid_xml(41, 0.3)), (0.45, "grid 21x21", grid_xml(21, 0.45)),
                       (0.45, "grid 41x41", grid_xml(41, 0.45)), (0.45, "union-jack 41x41", jack_xml(41, 0.45))):
    print(f"  {nu:<4} {label:16s} " + " ".join(f"{r:9.3f}" for r in ratios(xml, nu)))
