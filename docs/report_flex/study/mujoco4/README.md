# study/mujoco4: re-check of the flex study under MuJoCo 4.0.0

These are the scripts and outputs behind [../../MUJOCO4.md](../../MUJOCO4.md). Each test runs unchanged under MuJoCo
3.17.0 and 4.0.0. The repo itself is never modified: the robot tests run on scene copies built by `make_variants.sh`.

## Environments
Two Python environments, the same except for the MuJoCo version:
- `pip install mujoco==3.17.0` plus the repo's `[sim]` extras (trimesh and others; needed for `make_variants.sh`).
- `pip install mujoco==4.0.0 numpy scipy`.

We used Python 3.12.

## Quick checks (no robot, about 30 s)
```bash
./run_quick.sh /path/to/py317/bin/python > out/quick_mujoco-3.17.0.txt
./run_quick.sh /path/to/py400/bin/python > out/quick_mujoco-4.0.0.txt
```

| Script | What it checks |
|---|---|
| `lambda_patch.py [young poisson]` | 3D Lamé constants on one tetrahedron, with the true inputs or the 3.17 workaround |
| `../robot/repro/run_repro.py`, `islands.py` | island solver: BADQACC with islands on, and the on/off trajectory difference |
| `ft_sensor.py` | a force sensor under a box resting on a flex pad vs a rigid pad |
| `../bench_static/verify_upstream_force.py` | trilinear/quadratic flexes leaking elastic force into the parent joint (run from a temporary copy) |
| `shell_membrane_bend.py` | 2D flex stretching (patch test) and bending (sin×sin bump) vs plate theory |
| `shell_modes.py` | 2D bending energy for seven curvature modes vs Kirchhoff, on two meshes |

## Platen contact test
This is the study's `../internals/scripts/c2_platen_static.py`, unchanged. To give both versions the same elastic
layer, 3.17 needs the remapped inputs. In a copy of `../internals/scripts`, change the `layer_xml` default in
`c1_contact_census.py` (line 27) from `young=1e6, poisson=0.45` to `young=971787, poisson=0.409091`, then run it
with 3.17. The 4.0 run uses an unchanged copy. Outputs:
- `out/platen_mujoco-3.17.0_remapped.json`
- `out/platen_mujoco-4.0.0.json`

## Torsion on the robot (heavy, about 10 min in parallel)
```bash
./make_variants.sh /scratch/variants /path/to/py317/bin/python    # scene copies: cells and flex variants
./run_torsion.sh /path/to/py317/bin/python /path/to/py400/bin/python /scratch/variants
python summarize_torsion.py                                       # table, including the Oct 31 runs in ../torsion
```

Each run writes `out/torsion/<mujoco>_<skin>_<solver>_F<scale>.json`:
- `scale`: 0.2 is about 24 N per pad, 1.0 about 121 N.
- The fields hold the torque at 1° and 5° of slip, the contacts carrying the grip, and the torque-angle curve with
  solver iterations every 0.05 s.
- `remapped`: the 3.17 Lamé workaround left in.
- `cg1000`: the generator's CG at 1000 iterations with islands off. `-islands`: islands on.
- `newton` is sparse. `newton-dense` sets `jacobian="dense"`, which sidesteps the 4.0.0 sparse-Cholesky bug.

The JSON files here come from the Nov 10 runs. Two changes were made when copying them: the tags were renamed to the
scheme above, and a 4th curve column that was always 0 was dropped. `v3.17_cells_newton_F0.2` was run with the
original `../torsion/torsion.py`, so it has no curve. The cleaned `torsion.py` reproduces
`v4.0_flex6x8x2_newton_F0.2` exactly (0.438 / 0.601 N·m).

Timings come from a shared machine with the runs in parallel, so they are indicative only. A CG run at 5000
iterations was started but did not finish, so it is not included.
