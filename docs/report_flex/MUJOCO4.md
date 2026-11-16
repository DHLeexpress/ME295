# MuJoCo 4.0 and the flex skin: what changed since the 3.17 study

The flex study in this folder ran on MuJoCo 3.17.0 (Oct 31). MuJoCo 4.0.0 (released Nov 6, 2026) rewrote the flex
elastic constants and changed the solver and flex contacts. On Nov 10 we re-ran the study's own tests and the robot
torsion test under 3.17.0 and 4.0.0: same scenes, same scripts, same physical inputs (E = 1 MPa, ν = 0.45).
Scripts, how to re-run, and raw outputs: [study/mujoco4/](study/mujoco4/).

**In short:** 4.0 fixes the doubled-λ bug, the island-solver bug and the 2D stretching constants. Wrist force/torque
still ignores flex contacts, and the torsional grip on the flex is still about half that on the cells. So the
librarian task stays on the cells. The default cell model behaves the same under 4.0. The flex option of the
generator needs the changes below.

## Using MuJoCo 4.0 in this repo

1. **Install.** `requirements.txt` and `pyproject.toml` ask for `mujoco>=3.17`, so a fresh install on Python ≥ 3.11
   gets 4.0. 4.0 dropped Python 3.10; there pip stays on 3.17. The package is now split into `mujoco-core` and
   `mujoco-studio`. When upgrading an existing environment, run `pip uninstall -y mujoco && pip install mujoco`
   (changelog 4.0.0, item 3).
2. **Default skin (cells, `--pdms-model cells`): nothing to change.** Torsional grip: 1.110 → 1.140 N·m at 24 N per
   pad, 4.611 → 4.613 N·m at 121 N.
3. **Flex skin (`--pdms-model flex`): the generator still writes the 3.17 setup.** Under 4.0, change it as follows:
   - **Enter the true E and ν:** `<elasticity young="1e+06" poisson="0.45"/>`.
     `flex_lame_inputs()` in `scripts_sim/make_blade_assets.py` enters 971787 / 0.409091 to undo the 3.17 bug. Under
     4.0 that halves λ: confined compression comes out 0.591× (41 % too soft) and the λ term 0.500×.
   - **Use Newton with a dense Jacobian:** `<option solver="Newton" jacobian="dense"/>` in `assembly/pdms_option.xml`.
     - Newton now works for a flex pinned to the arm (changelog item 19). It converges in about 10–40 iterations per
       step.
     - Keep the Jacobian dense until 4.0.1. 4.0.0 has a sparse-Cholesky bug in Newton (issue 3767, fixed upstream,
       not yet released). Here it shows as 0.438 vs 0.480 N·m at 24 N and 1.68 vs 2.05 N·m at 121 N (sparse vs
       dense). Dense costs about 110–190 ms per step, against about 7 ms sparse.
     - Do not keep the generator's CG at 1000 iterations. Under 4.0 it hits the cap on every step and the gripped box
       creeps: 0.32 N·m at 24 N and 0.59 N·m at 121 N.
   - **Islands can stay on.** The bug is fixed, so `<flag island="disable"/>` is no longer needed.
   - **Still true:** do not read the wrist F/T or `cfrc_ext` when a flex carries the load. Do not put
     trilinear/quadratic flexes on the robot.
4. **2D shells (thin sheets, `dim="2"`):** stretching now matches plate theory exactly. Bending matches only for a
   sheet curled along a grid axis or one diagonal (see below).

The 4.0 changelog gives inverse formulas to keep 3.17 behaviour (3D: ν' = 2ν/(1+2ν), E' = E(1+ν')/(1+ν)). They exist
for models that were tuned on 3.17. We do not need them: we always meant the true E and ν.

## Finding by finding

| Oct 31 finding (3.17) | 3.17.0 | 4.0.0 | Status |
|---|---|---|---|
| 1. 3D flex uses twice the Lamé λ (one tetrahedron, uniaxial strain) | confined 1.818×, λ term 2.000× | 1.000×, 1.000× | **fixed** (changelog item 11) |
| Island solver leaves out flex stiffness (robot repros) | islands on: BADQACC at step 3, 4, 186, 3 | none; islands on/off agree within 3e-9 | **fixed** |
| Force sensor ignores flex contacts (0.2 kg box on a pad) | 0.003 N (rigid pad: 1.968 N) | 0.003 N | **not fixed** (same `geom < 0` skip in `mj_rnePostConstraint`) |
| Trilinear/quadratic flex leaks elastic force into the parent joint (expected 0) | +2.534 / +0.602 N | +2.531 / +0.604 N | **not fixed** |
| 50-contact cap per flex pair (`mjMAXCONPAIR`), trilinear/quadratic | in source | in source | **not fixed** (source only, not re-run) |
| Contact softness from vertex mass (platen on the 11×15×3 flex; exact 8.566 N/µm) | plate on vertices −33 %, box on elements −34 % | −33 %, −41 % | vertex contact unchanged; element contact softer |
| Torsional grip, 6×8×2 flex, 24 N per pad (cells 1.11 N·m) | 0.581 N·m | 0.480 N·m (Newton, dense) | **not fixed**, slightly worse |

## Details

### 3D elasticity
`lambda_patch.py`, one free tetrahedron under uniaxial strain, compared with linear elasticity:

| Inputs entered | 3.17.0: confined / λ term | 4.0.0: confined / λ term |
|---|---|---|
| true E = 1e6, ν = 0.45 | 1.8182 / 2.0000 | **1.0000 / 1.0000** |
| repo's 3.17 workaround, 971787 / 0.409091 | **1.0000 / 1.0000** | 0.5909 / 0.5000 |

### Island solver
The study's robot repros (`study/robot/repro/`) no longer diverge with islands on. `islands.py` steps three of them
0.5 s with islands on and off. The largest joint difference (max |Δqpos|) is up to 1.9e-2 in 3.17, where the island
run blows up, and at most 3e-9 in 4.0.

### Contact on the layer (platen test, 11×15×3 flex, equal physics)
3.17 with the remapped inputs vs 4.0 with the true inputs, so the elastic layer is identical in both. Exact whole-face
stiffness: 8.566 N/µm.

| Tool, contact setting | 3.17.0 | 4.0.0 | Solver iterations (3.17 / 4.0) |
|---|---|---|---|
| plate on vertices, solref 1e-4, μ 1 | 5.710 (−33 %) | 5.719 (−33 %) | 19 / 1 |
| plate on vertices, μ 0 | 5.477 (−36 %) | 5.477 (−36 %) | 3 / 2 |
| plate on vertices, stiff solref 1e-5 | 8.179 (−5 %), but chatters: face u_z/δ from −0.33 to 3.00 | 7.752 (−10 %), uniform 0.86–0.98 | 100 / 1 |
| plate on vertices, solref 1e-6 | 7.271 (−15 %), chatters: 0.43 to 4.57 | 7.786 (−9 %), uniform 0.87–0.98 | 100 / 1 |
| box on elements, solref 1e-4, μ 1, converged | 5.682 (−34 %) | 5.023 (−41 %) | 1000 / 129 |
| box on elements, stiff solref 1e-5 / 1e-6 | 7.438 (−13 %) / 7.764 (−9 %) | 5.116 (−40 %) / 5.071 (−41 %) | 100 / 100 |
| box on elements, default refsafe | 1.240 (−86 %) | 1.211 (−86 %) | 100 / 40 |

What this means:
- Contacts on vertices give the same stiffness. In 4.0 they converge at once, and stiff contacts no longer chatter.
- Contacts on elements now spread the force over the element's vertices by barycentric weights, i.e. by where the
  contact lands (changelog item 22). That makes element contact softer, and stiffer solref no longer helps.
- The pressure under a box is still lumpy: u_z reaches about 2.3δ.

### Torsional grip on the robot
`torsion.py`: squeeze the 50×80×60 mm box, lift it, ramp a torque about the jaw axis. The table gives the torque
(N·m) at which the box has turned 1° relative to the pad. All flex runs use the true E and ν. The cells' value matches
the exact pressure estimate μΣN r̄ = 1.11 N·m.

| Skin, grip per pad | 3.17.0 (CG 1000, islands off) | 4.0 Newton, dense | 4.0 Newton, sparse (bug) | 4.0 CG 1000 |
|---|---|---|---|---|
| cells 5×7, 24 N | 1.110 (Newton) | | 1.140 | |
| cells 5×7, 121 N | 4.611 (Newton) | | 4.613 | |
| flex 6×8×2, 24 N | 0.581 | 0.480 | 0.438 | 0.318 (0.350 with islands on) |
| flex 6×8×2, 121 N | 2.208 | 2.050 | 1.680 | 0.588 |
| flex 11×15×2, 24 N | 0.486 | | 0.430 | 0.347 |
| flex 11×15×3, 24 N | 0.313 | | 0.272 | 0.229 |
| flex 6×8×2 with the 3.17 workaround left in, 24 N | | | | 0.373 |

- **Contacts reach further out but grip less.** Grip contacts now reach 31–32 mm from the pad centre, against 27–28 mm
  in 3.17 (the cells reach 38–40 mm). The stick is softer, though, so the box still starts to turn at about half the
  cells' torque.
- **Speed** (6×8×2, shared machine, runs in parallel, indicative only): about 7 ms per step for Newton sparse,
  110–190 for Newton dense, 50–58 for CG 1000 (3.17: 38–42).

### 2D shells (thin sheets)
`shell_membrane_bend.py` and `shell_modes.py`. E = 1 MPa, t = 1.5 mm. Ratio 1 means plate theory.

| Check | 3.17.0 | 4.0.0 |
|---|---|---|
| Stretching, uniaxial strain, ν 0.3 / 0.45 | 0.4375 / 1.3750 | 1.0000 / 1.0000 |
| Stretching, shear | 0.2500 | 1.0000 |
| Bending stiffness | ¾(1−ν)·D | D, 2.42× the 3.17 value at ν 0.45 |

Bending energy for prescribed curvature modes, against Kirchhoff plate energy (ν 0.45, flexcomp grid 41×41; the
21×21 grid gives the same within 3 %):

| Mode | 3.17.0 | 4.0.0 | 4.0.0, alternating-diagonal mesh |
|---|---|---|---|
| curled along x or y (cylinder) | 0.402 | 0.975 (the 2.5 % is the free edge) | 0.975 |
| curled along the diagonal x−y | 0.412 | 1.000 | 1.488 |
| curled along the diagonal x+y | 1.217 | 2.950 | 1.488 |
| bowl (x² + y²) | 0.277 | 0.672 | 0.672 |
| saddle (x² − y²) | 0.731 | 1.773 | 1.773 |
| pure twist (xy) | 2.231 | 5.409 | 3.636 |

- 4.0 bending is a hinge model calibrated only for a sheet curled into a cylinder along a grid axis (and, on
  flexcomp's grid, one diagonal).
- Other shapes are off by up to 5.4×. Refining the mesh does not help, and the triangulation sets the pattern.
- On a sin×sin bump, the interior force is about 2.0× the plate value (3.17: 0.82× at ν 0.45).
- The changelog does not mention this. It matters only if the skin is ever modelled as a shell instead of a 3D layer.

## Not re-checked
- The 50-contact cap: checked in the source only.
- CG with 5000 iterations on the robot: the run did not finish. Newton dense already gives the converged answer.
- New in 4.0, not tested: flex plasticity, the contact fix for quadratic flexes, analytic sphere/capsule contacts
  with 3D flexes, and the IPC flag with Newton.
