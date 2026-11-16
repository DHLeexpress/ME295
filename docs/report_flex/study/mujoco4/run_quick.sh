#!/bin/bash
# Every quick check of the re-check (no robot; about 30 s). Usage: run_quick.sh PYTHON
# Run it once with a MuJoCo 3.17.0 environment and once with 4.0.0; out/quick_mujoco-<version>.txt are the outputs.
set -euo pipefail
PY=$1; HERE=$(cd "$(dirname "$0")" && pwd); S=$(dirname "$HERE")
echo "# $("$PY" -c 'import mujoco, sys; print("mujoco", mujoco.__version__, "| python", sys.version.split()[0])')"
echo; echo "## 3D flex Lame constants (one tetrahedron): true inputs, then the repo's 3.17 workaround"
"$PY" -I "$HERE/lambda_patch.py"; "$PY" -I "$HERE/lambda_patch.py" 971787 0.409091
echo; echo "## Island solver: the study's robot repros (../robot/repro), first BADQACC within 0.1 s"
for x in minimal_repro min_m_floor min_m_limit min_m_eq_g3x3x2; do
  echo "$x:"; "$PY" -I "$S/robot/repro/run_repro.py" "$S/robot/repro/$x.xml" 2>&1 | grep '^mujoco'
done
"$PY" -I "$HERE/islands.py"
echo; echo "## Force sensor under a load carried by flex contacts"
"$PY" -I "$HERE/ft_sensor.py"
echo; echo "## Interpolated flexes: elastic force leaking into the parent joint (Q_base, expected 0)"
TMP=$(mktemp -d); cp "$S"/bench_static/*.py "$TMP"/
"$PY" -I "$TMP/verify_upstream_force.py" | grep '"slide"' | "$PY" -c '
import json, sys
for line in sys.stdin:
    r = json.loads(line); print("  %-26s Q_base %+.4g N (max point force %.3g N)" % (r["id"], r["Q_base"], r["max_point_force"]))'
rm -rf "$TMP"
echo; echo "## 2D flex (shell) membrane and bending"
"$PY" -I "$HERE/shell_membrane_bend.py"
"$PY" -I "$HERE/shell_modes.py"
