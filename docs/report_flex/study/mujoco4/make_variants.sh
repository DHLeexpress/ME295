#!/bin/bash
# Build copies of the robot scene with the PDMS-skin variants that run_torsion.sh uses. The repo is not modified.
# Usage: make_variants.sh DEST [PYTHON]   (PYTHON: an environment with the repo's [sim] extras; default: python)
set -euo pipefail
DEST=$(mkdir -p "$1" && cd "$1" && pwd); PY=${2:-python}
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
STL=gripper_dohyun_v1.stl
base() {   # scene copy; model/ entries are symlinked, except the STL that make_blade_assets.py resolves in the copy
  local d=$DEST/$1; rm -rf "$d"; mkdir -p "$d/model"; cp -r "$REPO"/{assembly,scripts_sim,src} "$d"/
  for e in "$REPO"/model/*; do [ "$(basename "$e")" = "$STL" ] || ln -s "$e" "$d/model/"; done
  cp "$REPO/model/$STL" "$d/model/"
}
flex() {   # 3D flex skin, written by the generator for MuJoCo 3.17 (remapped Lame inputs, CG 1000, islands off)
  base "$1"; (cd "$DEST/$1" && "$PY" scripts_sim/make_blade_assets.py "model/$STL" --pdms-only --pdms-model flex ${2:+--flex-grid $2} >/dev/null)
}
true_inputs() {   # enter the true E, nu (correct for MuJoCo 4.0)
  sed -i 's/young="971787" poisson="0.409091"/young="1e+06" poisson="0.45"/' "$DEST/$1"/assembly/pdms_{left,right}.xml
  grep -q 'young="1e+06" poisson="0.45"' "$DEST/$1/assembly/pdms_left.xml"
}
option() { printf '<mujoco>\n  <option %s/>\n</mujoco>\n' "$2" > "$DEST/$1/assembly/pdms_option.xml"; }
copy() { rm -rf "$DEST/$2"; cp -r "$DEST/$1" "$DEST/$2"; }

base cells                                                     # the repo default (5x7 cells, Newton)
flex flex_remap                                                # what the generator writes today
copy flex_remap flex;              true_inputs flex            # true inputs, generator's CG 1000 / islands off
copy flex flex_cg_islands;         option flex_cg_islands 'solver="CG" iterations="1000" tolerance="1e-10"'
copy flex flex_newton;             option flex_newton 'solver="Newton"'
copy flex flex_newton_dense;       option flex_newton_dense 'solver="Newton" jacobian="dense"'
for g in 11x15x2 11x15x3; do
  flex flex$g $g;                  true_inputs flex$g
  copy flex$g flex${g}_newton;     option flex${g}_newton 'solver="Newton"'
done
ls "$DEST"
