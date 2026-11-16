#!/bin/bash
# Re-run every torsion case of the re-check (heavy: about 10 min with the runs in parallel).
# Usage: run_torsion.sh PYTHON_317 PYTHON_400 VARIANTS   (VARIANTS: the DEST of make_variants.sh)
# Writes out/torsion/<mujoco>_<skin>_<solver>_F<scale>.json; tabulate with summarize_torsion.py.
set -euo pipefail
P3=$1; P4=$2; V=$(cd "$3" && pwd); HERE=$(cd "$(dirname "$0")" && pwd); OUT=$HERE/out/torsion
mkdir -p "$OUT"
run() { "$1" -I "$HERE/torsion.py" "$V/$2" "$3" "$4" > "$OUT/$4.json" 2> "$OUT/$4.err" & }
run "$P3" cells              0.2 v3.17_cells_newton_F0.2
run "$P3" flex_remap         0.2 v3.17_flex6x8x2_cg1000_F0.2
run "$P3" flex_remap         1.0 v3.17_flex6x8x2_cg1000_F1.0
run "$P4" cells              0.2 v4.0_cells_newton_F0.2
run "$P4" cells              1.0 v4.0_cells_newton_F1.0
run "$P4" flex_remap         0.2 v4.0_flex6x8x2-remapped_cg1000_F0.2
run "$P4" flex               0.2 v4.0_flex6x8x2_cg1000_F0.2
run "$P4" flex               1.0 v4.0_flex6x8x2_cg1000_F1.0
run "$P4" flex_cg_islands    0.2 v4.0_flex6x8x2_cg1000-islands_F0.2
run "$P4" flex_newton        0.2 v4.0_flex6x8x2_newton_F0.2
run "$P4" flex_newton        1.0 v4.0_flex6x8x2_newton_F1.0
run "$P4" flex_newton_dense  0.2 v4.0_flex6x8x2_newton-dense_F0.2
run "$P4" flex_newton_dense  1.0 v4.0_flex6x8x2_newton-dense_F1.0
run "$P4" flex11x15x2        0.2 v4.0_flex11x15x2_cg1000_F0.2
run "$P4" flex11x15x3        0.2 v4.0_flex11x15x3_cg1000_F0.2
run "$P4" flex11x15x2_newton 0.2 v4.0_flex11x15x2_newton_F0.2
run "$P4" flex11x15x3_newton 0.2 v4.0_flex11x15x3_newton_F0.2
wait
for f in "$OUT"/*.err; do [ -s "$f" ] || rm "$f"; done
python "$HERE/summarize_torsion.py"
