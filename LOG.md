# Running log

Newest first. One entry per working session: **what we did → result → next**. Bottlenecks are tagged **[block]**.

## 2026-11-15 (Sun) · Dohyun
- **Gripper.** The blade v1 fingers (`model/gripper_dohyun_v1.stl`, printed orange) are mounted, **without the PDMS
  skin**. They match the MuJoCo blade v1, as checked by rendering the simulated wrist view at the real joints. The
  Robotiq URCap needed reconnecting after the finger swap.
- **Sensorless baseline for wedge-shaped books** (`experiments/book_baseline/`). Two ring binders stand spine-first;
  task: pick up the green one, side approach only.
  - Perceive: one side look, then two close looks that centre the book between the orange fingers in the flange frame.
  - Mechanics: a free-body reward map (line-contact friction limit on the wedge, smoothed over the unknowns, after
    Pang, Suh, Yang & Tedrake 2023).
  - Control: a straight-line servo through the safety barrier, with an F/T contact stop.
  - Up to 15 cm/s; rehearsed in MuJoCo first.
- **Result: no lift succeeded.** Top, mid and deep pinches on the green binder, two on the navy one and one on a
  cereal box all pivoted out or dropped once lifted; the best (green, mid-spine, 25 mm deep) held 1.2 kg (smoothed wrist-F/T peak) to 18.5 cm,
  then rotated ~90°. A librarian pull along the table did work (not counted). **Cause: rigid pads (no PDMS).** On a
  wedge they touch a line at the spine, 12 cm from the centre of mass; the friction torque is too small.
- **Found:**
  - The camera has to measure the book relative to the fingers. The far look was ~1 cm off and the first grasps
    missed or nudged the book.
  - The model ranked a high pinch best; the robot did better at mid-height and deeper. The model needs a
    contact-area term.
  - The rehearsal caught the blades sweeping through the books on a direct joint move. Hence the book-collision
    check and a raised waypoint.
  - One protective stop: objects left under the gripper's path.
- **MuJoCo 4.** Pulled the 4.0 re-check (`bab4868`) and upgraded the venv to MuJoCo 4.0.1 (`pip uninstall -y mujoco &&
  pip install mujoco`). The repository's tests pass (36 core, 14 vision, 8 baseline), and the side-lift rehearsal runs.
  In the stack the twin gives IK (0.12 ms), table and self-collision checks (85 ms) and book-collision checks (4 ms)
  for every move, plus full rehearsals (5.8 s per lift, 2.9× real time; `latency.py twin`).
- **Twin preview of v2** (`experiments/book_baseline/sim_v2.py`). Today's side lift: green binder, 1.27 kg, mid-spine,
  20 cm.
  - v1 (rigid pads on the skin's 5×7 contact grid, μ 0.35, 125 N): held, 7°.
  - v2 with the skin at a fixed 10 N: swung 70°.
  - v2 with the skin in the loop (margin rule): q fell to 0.06 at lift-off, the grip rose to 75 N within 2 s, and the
    book held at 6°, ending at 85 N (both still creeping slowly when the hold ended).
  - **[gap]** The twin is optimistic about rigid contact. Its v1 held, and the default rigid blade model held at
    1.5–1.8°, where all 7 real lifts failed. Calibrate it against today's failures before trusting its v2 margins.
- **Control diagram** in the style of the reference figure: `control/baseline_diagram.png` and an animated
  `docs/media/baseline_diagram.mp4` (GIF on the README).
  - It shows perceive → mechanics → control, with a black "sensor module, TBD" box on mechanics, the measured
    latencies, the real wrist view, and the MuJoCo 4 twin (rehearsal, then the v2 preview aligned at lift-off).
  - The camera images are cropped to the work area; only whiteboard text and faces are blurred.
- **Lab Report 3** (`reports/LR3/`, English and Korean PDFs).
  - Covers mechanics (the wedge, the line contact, the torque margin and the reward map's smoothing after Pang, Suh
    et al.), control and the twin's role.
  - Compares LR2's plan against status.
- **Next:**
  - Repeat the seven-lift protocol with the v2 configuration rehearsed in the twin.
  - Calibrate the twin's contact on today's failures.
  - Add the contact-area term to the model.

## 2026-11-10 (Tue) · Dohyun
- **MuJoCo 4.0.0 (released Nov 6) vs 3.17 for the flex skin.** Re-ran the flex study's tests and the robot torsion
  test under both versions (`docs/report_flex/MUJOCO4.md`, scripts and outputs in `docs/report_flex/study/mujoco4/`).
  - Fixed in 4.0: doubled Lamé λ (patch test 1.82× → 1.00×), the island-solver divergence, the 2D shell stretching
    constants. 2D bending is rescaled but still anisotropic: right for a cylinder along a grid axis or one diagonal,
    0.67–5.4× plate theory for other shapes.
  - Not fixed: force/torque sensors skip flex contacts (0.003 N vs 1.968 N on a rigid pad); trilinear/quadratic
    flexes leak force into the parent joint. Torsional grip on the 6×8×2 flex: 0.58 → 0.48 N·m (cells 1.11 → 1.14).
  - The default cell model is unchanged. With `--pdms-model flex` on 4.0, drop the λ remap (it now makes the layer
    41 % too soft in confined compression) and use Newton with `jacobian="dense"`: CG at 1000 iterations creeps,
    and the sparse Newton in 4.0.0 has a factorization bug (issue 3767).
- **Next:** keep the demo on the cells. Gate `flex_lame_inputs` and the flex solver option on the MuJoCo version
  before the flex is used on 4.0.

## 2026-11-09 (Mon, night) · Dohyun
- **ZED SDK access.** Joined the `zed` / `video` groups; installed `pyzed` 5.4 into the venv. OpenCV is pinned
  < 5, because 5.0's Python API lost `calibrateHandEye`.
- **Calibration check.** Captured 15 new poses of the ChArUco board (`vision/zed_calibration_live/`). The
  2026-10-13 hand-eye calibration explains them to 6.1 ± 0.9 mm / 0.32°. A fresh solve from these poses was worse
  (board ~1.1 m away, few tilts), and a joint refit with the old session gains only ~1 mm. **Kept the 2026-10-13
  calibration.**
- **First real-robot picks** (`vision/scripts/real_session.py`, video `docs/media/real_picks_wrist.mp4`):
  - Bottle, apple and plastic cylinder were picked, lifted 5 cm, held and put back. All 3 succeeded on the first
    run at ≤ 4 cm/s. An earlier 9 mm/s run picked the bottle, then stopped on the `moveJ` bug noted below.
  - Controller: the **scripted open-loop** one. One look from a top-down view pose, a plan, then align, descend,
    close and lift.
  - Grip force per object: F ≥ 2 m g / (2 μ), at least 10 N. Bottle 15 N, apple and cylinder 10 N.
  - Safety layers: speed-planned joint moves checked for table and self-collision, a barrier filter on every twist,
    a speed / safety-mode monitor, and a "nobody in the workspace" scene check before each pick.
- **Found:**
  - The mounted gripper was a plain 2F-140, not our blade + skin fingers. Measured with the camera; a `bare` gripper
    profile was added.
  - A grey textureless cone gives no stereo depth (skipped).
  - `ur_rtde` ignores a `moveJ` sent while it is still in `speedL` mode.
  - The cylinder's return move peaked at 41 mm/s against the 40 mm/s limit; joint moves now plan at 95 % of the
    limit.
- **Next:**
  - Contact-rich manipulation needs a closed loop through contact. Options: a VLA-assisted policy fine-tuned to close
    the sim-to-real gap (`baseline/`), or a hand-crafted closed-loop policy on touch and force.
  - Mount the skin fingers again (then re-check the calibration).
  - Run PBVS / MPC on hardware.
  - RGB segmentation for textureless objects.

## 2026-11-09 (Mon, evening) · Dohyun
- **Real vision: the wrist ZED Mini (`vision/`).** Brought the lab's ZED hand-eye calibration bundle into the repo
  (`vision/zed_calibration/`). Checked its frames against the simulator: sim flange kinematics match the recorded urx
  poses to 0.02 mm. Added the calibrated ZED (real HD720 intrinsics, calibrated mount) to MuJoCo, one RGB-D frame
  type for the real and simulated camera, and a real-time calibrated stream (robot pose over RTDE, interpolated at
  each image's timestamp).
- **Bookshelf perception.** From one look, ray casting onto the fitted spine plane gives each book's edges, thickness
  and gaps. On the baseline's held-out suites (90 cases, exact or noisy depth) it picks the instructed book every
  time, with ±1 mm centre and −1.2 mm gap error. Pessimistic stereo edge fattening narrows gaps by ~3 mm and breaks the
  7 mm suite. `run_librarian.py --perception sim` shelves the book end to end from vision.
- **Top-down grasp ablation** in a simulated tabletop with the same safety filter for the real robot: scripted vs
  PBVS vs MPC (`vision/README.md`).
- **Found:** the ZED's optical axis crosses the tool axis at the pads, so the gripper fills ~30–45 % of the image;
  perception must happen from a look / view pose, not at insertion.
- **[block]** This account cannot read the ZED SDK (`/usr/local/zed`, group `zed`): no depth or `pyzed` on hardware
  yet. The raw UVC stream works.

## 2026-11-09 (Mon) · Dohyun
- **Explainers for the VLA results table.** A 60 s paper-reel explainer with voice-over and sim footage; the results
  table and the failure-mode table are built on screen as they are read (`baseline/results/media/reel_results_60s.mp4`,
  source in `baseline/reel/`). Two figures: one test case per suite
  (`fig_suites`) and key frames per outcome (`fig_outcomes`), plus a 6-clip GIF. The clips are high-resolution re-runs
  of evaluation test cases (`evaluate.py --media`, `sim/media.py`); they are not counted in the results.
- **Correction:** most "jams" are **push-ins**. In 12 of the 17 episodes, the blade tips push the book 55-64 mm deeper
  into the shelf and the pads never touch it (8 of the 12 are 44-45 mm books). So the inner-face skin is blind to this
  failure; a blade-tip sensor or the F/T during insertion would see it. Only 5 are true jams (pads squeeze, book
  stuck). `analyze_failures.py`, `RESULTS.md` §3.2-3.4.
- **Next:** unchanged: skin-set grip force on the heavy / low-friction suite.

## 2026-11-08 (Sun) · Dohyun
- **VLA baseline in the MuJoCo cell (`baseline/`).** Literature check (arXiv, Nov 2026) → π0.5 (openpi) is the open VLA
  to beat: it wins most independent 2026 comparisons after fine-tuning and is the backbone and vision-only baseline
  of the 2026 tactile-VLA papers (e.g. TacVLA: LoRA on `pi05_base` vs fine-tuned π0.5). `baseline/docs/SOTA_survey.md`.
- **Modular kinematics.** One TOML card per component, as in `model/DESCRIPTION.md` (UR10e → coupling → 2F-140 → blade
  v1 → PDMS skin); FK matches MuJoCo to 1e-15 m. TCP between the pads: 292.3 mm from the flange at a 40 mm grasp,
  moves 23.7 mm as the jaw closes; blade + skin 3.5 mm thick. A new blade is a new card.
- **Result** ("pick up the {colour} book", success %): zero-shot π0.5-DROID 0 / 0 (nominal / randomized; hits the
  shelf, UR protective stop). π0.5 fine-tuned with LoRA on 251 scripted demos: 100 / 72 / 73 / 43 % (nominal /
  randomized / narrow gaps / heavy + μ 0.5); privileged expert 100 / 100 / 100 / 57 %. Fine-tuned failures: jams
  beside 44-45 mm books (it does not size the jaw to the book), shoving neighbours in narrow gaps, slips under the
  fixed 67 N grip. `baseline/RESULTS.md`.
- **Next:** same backbone + same episodes (skin maps and F/T already in the dataset) with touch: first the skin setting
  the grip force on the heavy / low-friction suite.

## 2026-10-31 (Sat) · Dohyun
*(Oct 28–31; logged on Nov 10.)*
- **PDMS skin as a deformable body** (Oct 28): the blade skin in the sim became 5×7 elastic cells.
- **Flex study** (Oct 31; `docs/report_flex/`: `SUMMARY.md`, `flex_study.pdf`). Added a 3D finite-element flex as an
  alternative skin (`make_blade_assets.py --pdms-model flex`) and validated it against exact solutions.
  - Ground truth: an integral-transform solution of the bonded layer and an independent quadratic FEM, agreeing to
    0.12 %. Whole-face platen 8.566 N/µm, one-taxel punch 0.2166 N/µm at ν 0.45.
  - Two MuJoCo 3.17 bugs:
    - the flex uses a doubled Lamé λ (1.82× too stiff when confined). Workaround: remapped E, ν in
      `flex_lame_inputs`.
    - the island solver leaves out the flex stiffness, so the robot diverges. Workaround: `island="disable"`, CG
      at 1000 iterations.
  - Contact compliance tied to the vertex mass is the largest error. Finer meshes make it worse.
- **[block]** The full librarian task fails on the flex: the book turns 31° in the grasp. Torsional grip is 0.58 N·m
  on the 6×8×2 flex vs 1.11 on the cells, and finer pads do not help (11×15×2: 0.49, 11×15×3: 0.31). The wrist
  F/T ignores flex contacts. **Next:** the demo stays on the cells; the flex is for fixed-rig sensor studies.

## 2026-10-17 (Sat) · Dohyun
- **Repo.** Created the public repo [DHLeexpress/ME295](https://github.com/DHLeexpress/ME295) and pointed the local repo at it (`origin`). Next: add Jihoon (@jhahn2) as a collaborator.
- **Hero figure.** Redrew it so the book comes out *sideways*, not lifted. Real shelves leave no headroom, so the gripper approaches horizontally, slides the thin fingers into the gaps, pinches and pulls. Added a top-view inset of the gap showing book | skin | finger | next book, with the shear direction.
- **API handling for a public repo.**
  - Keys: `.env*` is git-ignored (template `.env.example`). A pre-commit hook (`git config core.hooksPath .githooks`) blocks key-shaped strings and `.env` files; tested on a throwaway clone. CI runs the tests, an offline agent episode and a key scan.
  - Client: dependency-free `LLMClient` (Anthropic by default, OpenAI-compatible optional) with a 60 s timeout, up to 4 retries with backoff on 429/5xx/529 that honour Retry-After, token and turn caps, and token-usage reporting. The key is never printed or put into errors.
  - Robot safety: every tool call is schema-validated before it reaches the robot backend (skill enum, 0 ≤ Q\* ≤ 0.8, no unknown arguments).
  - Agent loop + `MockLLM`: `scripts/run_agent.py --mock` runs the full episode offline. Added `insert` to the skills.
  - 23 unit tests pass.
- **Report.** Made a 2-page Word version of Lab Report 1 (Times New Roman) with the revised hero.
- **[block]** API key still not verified (`scripts/check_llm_api.py`).

## 2026-10-16 (Fri) · Dohyun
- Created the repo. Python ≥3.10 with numpy + matplotlib only. Raw sensor data, recordings and internal lab material are git-ignored.
- Wrote the [related-work note](docs/related_work.md) (3 core papers + 9 adjacent) and the [draft proposal](docs/proposal_draft.md) for the A+B+C direction.
- Implemented the friction-margin grasp quality Q and the gentlest-closure helper from our internal grasp-quality slide (`src/shear_agent/grasp_quality.py`), with unit tests.
- Built a toy 1-D slip simulator to set up the evaluation harness before hardware time: 4 controllers (fixed 15 N, fixed 60 N, slip-reactive, shear-margin) on 500 random books, plus a latency sweep.
  - Result (synthetic): shear-margin had 0 % failed pulls at 16.7 N mean grip, vs 60 N for the strong fixed grip. Mean slip was 1.2 mm vs 3.9 mm for slip-reactive.
  - First version (no slip reflex, fixed 130 ms lead) had more failed pulls than slip-reactive at ≥150 ms latency. Two lessons, both now in the controller:
    1. During gross slip, measured shear saturates at the friction limit and under-reports the load, so a slip reflex is needed.
    2. The feed-forward lead must match the loop delay (sensing latency + gripper lag).
  - Next: replace the toy plant with logged hardware data.
- Defined the agent's tactile tool schemas (`contact_state`, `shear_margin`, `incipient_slip`, `set_margin`, `execute_skill`). An offline dry run works: pull → incipient slip → raise Q\* → regrasp.
  - Wrote `scripts/check_llm_api.py` (one real tool-use round trip). **[block]** API key not verified yet.
- Made the hero figure (`scripts/make_hero.py`) and wrote Lab Report 1.

## 2026-10-15 (Thu) · Dohyun
- Reviewed our internal lab deck (tactile gripper v1, pipeline timing, open questions) and the course lab guideline.
- Literature scan: slip detection and grip-force control; LLM-parameterized grasping; visuo-tactile policies and tactile foundation models; book and shelf manipulation.
- Brainstormed 5 directions:
  - A: shear-margin control
  - B: book extraction
  - C: agent with tactile tools
  - D: visuo-tactile imitation learning
  - E: pretrained optical tactile encoders
- **Chose A+B+C.** D stays as a stretch comparison. E is dropped because of the domain gap from optical tactile images.
  - B follows our last discussion with Prof. Burdick: a thin, shear-sensing parallel-jaw finger suits pulling a book from a shelf, where a full hand is bulky.
- The literature scan and repo scaffolding were AI-assisted (Claude).

## Context carried in from earlier lab work (from the internal deck)
- **Tactile gripper v1:** thin tactile skin on one Robotiq 2F-140 finger, with a dummy finger on the other side.
- **Real-time pipeline:** sensor frame → strain (e_xx, e_yy, e_xy, shape) → ROS → UR10e PC, ~50 ms per cycle (~16 fps).
  - Link test: a 10×10 double matrix goes at ~20 000 msg/s, a single .bmp at ~5 fps. Images are the slow part.
- **UR10e tests:** pushing tests on flat, inclined and compliant surfaces. Shear-only tactile control of the UR10e is in progress.
- **[block]** The new acquisition hardware for double-sided sensing has shipped, ETA ~2 weeks per the latest update.
