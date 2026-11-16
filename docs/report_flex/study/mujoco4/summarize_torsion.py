"""Table of the torsion runs: out/torsion/*.json (this re-check) and ../torsion/out_*.json (the Oct 31 study, 3.17)."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SOLVER = {0: "PGS", 1: "CG", 2: "Newton"}
files = sorted(glob.glob(os.path.join(HERE, "..", "torsion", "out_*.json"))) + sorted(glob.glob(os.path.join(HERE, "out", "torsion", "*.json")))
print(f"{'run':52s} {'F':>4s} {'1deg':>6s} {'5deg':>6s} {'solver':>7s} {'N L/R':>11s} {'r_max L/R mm':>13s} {'ncon L/R':>9s} {'ms/step':>8s}")
for f in files:
    d = json.load(open(f)); c = d["contacts_before"]
    name = os.path.relpath(f, HERE)
    steps = (d["torque_at_5deg"] or d["torque_at_1deg"] or 0) / 2.0 / 0.0005
    solver = SOLVER.get(d["solver"], "?") + ("-dense" if d.get("jacobian") == 0 else "")
    t1, t5 = (f"{v:.3f}" if v is not None else "-" for v in (d["torque_at_1deg"], d["torque_at_5deg"]))
    print(f"{name:52s} {d['scale']:4.1f} {t1:>6s} {t5:>6s} {solver:>7s} {c['left']['N']:5.1f}/{c['right']['N']:5.1f} "
          f"{c['left'].get('r_max_mm', 0):6.1f}/{c['right'].get('r_max_mm', 0):5.1f} {c['left']['n']:4d}/{c['right']['n']:4d} "
          f"{1e3 * d['wall_s'] / max(steps, 1):8.1f}{'  diverged' if d.get('diverged') else ''}")
