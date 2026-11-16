# Shear-Aware Agentic Grasping

**A thin tactile skin lets a parallel-jaw gripper feel shear; an LLM agent uses that touch as a tool to grasp gently and pull books off a shelf.**

AM/ME/CE 295 research project (Caltech, Fall 2026) · Dohyun ([@DHLeexpress](https://github.com/DHLeexpress)) · Jihoon ([@jhahn2](https://github.com/jhahn2))

<p align="center">
  <img src="docs/media/baseline_diagram.gif" width="96%" alt="Animated control diagram: wrist camera and robot state feed three blocks, perceive, mechanics (with an empty black sensor-module box) and control; on the right the real UR10e's wrist view lifts a green ring binder from the side and loses it, while below the MuJoCo 4 twin runs the same lift with the skin in the loop and keeps it.">
</p>
<p align="center">
  <b>Top, latest (<a href="#lab-report-3-2026-11-15-a-sensorless-baseline-on-the-real-ur10e-and-its-mujoco-4-twin">Lab Report 3</a>, 2026-11-15):</b>
  the stack that ran on the real UR10e (perceive &rarr; mechanics &rarr; control), with measured latencies. Right: the
  real UR10e lifting a 1.3 kg ring binder from the side (it turns in the grip and is lost), and below it the same lift
  in the MuJoCo 4 twin with the skin in the loop (held). Full video: <a href="docs/media/baseline_diagram.mp4">MP4, 48 s</a>.
</p>
<p align="center">
  <img src="docs/media/librarian_demo.gif" width="64%" alt="Simulated UR10e with a Robotiq 2F-140 and PDMS-skin blade fingers slides the blades beside a book, pulls it sideways out of a packed shelf, carries it and shelves it in a second bookcase.">
</p>
<p align="center">
  <img src="docs/media/flex_contact_closeup.gif" width="92%" alt="Close-up of the 1.5 mm PDMS skin modelled as a MuJoCo finite-element flex: a sphere, a box edge and a cube press and slide on it; right, the free surface with the displacement exaggerated 40 times.">
</p>
<p align="center">
  <b>Middle:</b> the librarian task in MuJoCo (2.5&times; speed): insert beside the book, squeeze with the tactile controller, pull, carry, shelve.
  <b>Bottom:</b> the PDMS skin (FEM flex) under a sphere, a box edge and a cube, true-scale render and surface &times;40.<br>
  Full videos: <a href="docs/media/librarian_demo.mp4">librarian demo with the 3D skin panel (MP4, 37 s)</a> ·
  <a href="docs/media/flex_contact_closeup.mp4">skin close-up, 8 objects (MP4, 42 s)</a>
</p>

> **Status: Lab Report 3 (2026-11-15): the sensorless baseline on the real UR10e and its MuJoCo 4 twin (below).** Latest report: [Lab Report 3 (PDF, 5 pages)](reports/LR3/LR3.pdf) · [한국어판](reports/LR3/LR3_ko.pdf) · [Lab Report 2 (PDF)](reports/LR2_week2_v0/LR2_week2_v0.pdf) · [Lab Report 1](reports/LR1_week02.md) · running log: [LOG.md](LOG.md) · [draft proposal](docs/proposal_draft.md) · [related work](docs/related_work.md)

## Lab Report 3 (2026-11-15): a sensorless baseline on the real UR10e, and its MuJoCo 4 twin
The animated diagram at the top of this page is the stack behind this report.

- **Real robot, no skin** (printed blade v1 fingers): seven side lifts of two ring binders and a cereal box, at the
  gripper's maximum 125 N (50 N for the box). Every grasp closed on the object and lifted it level; every book then
  slid or turned in the grip and was lost 11–19 cm up. The wrist load reports the loss, not the margin: flat until the
  fall for the top pinches, sagging only once the book had started to slide or turn for the others.
- **Mechanics:** a closed binder is a wedge, so a rigid flat pad touches only the spine edge, 12.7 cm from the centre
  of mass. The twist the book needs (1.58 N·m) exceeds what friction can supply at 125 N (margin ρ = 1.43 at any pinch
  height). The grasp is chosen on a free-body reward map smoothed over the unknowns, after Pang, Suh et al.
- **MuJoCo 4 twin** (4.0.1; the repository's tests pass): IK and collision checks for every move, rehearsals before
  the robot, and a preview of v2. With the 0.5 mm skin read in the loop, the grip rises from 10 N to 85 N at lift-off
  and the book holds (6° in the grip at the end of the hold, still creeping slowly); the same skin without feedback lets
  it swing 70°. The twin is optimistic about
  rigid contact (its v1 held), so it is calibrated against today's failures next.
  Video: <a href="docs/media/twin_side_lift_v1_v2.mp4">v1 vs v2 in the twin (MP4, 26 s)</a>.
- Code and runs: [experiments/book_baseline/](experiments/book_baseline/README.md) · diagram: [control/make_diagram.py](control/make_diagram.py).

## First real-robot test: zero-shot top-down picks with the wrist camera (2026-11-09)
<p align="center">
  <img src="docs/media/real_picks_wrist.gif" width="72%" alt="View from the wrist ZED Mini on the real UR10e: the open 2F-140 jaws come down over an upright plastic bottle, an apple and a white plastic cylinder in turn, close and lift each one; 3x speed.">
</p>
<p align="center">
  The real UR10e picks three objects it has never seen, seen from its wrist camera (3&times; speed). Full run, all
  three picks with put-back: <a href="docs/media/real_picks_wrist.mp4">MP4, 73 s at 2&times;</a>.
</p>

A first, deliberately simple end-to-end example, with no learning:
- **Perception:** the calibrated wrist ZED Mini looks once from a top-down view pose. A table plane is fitted, and the
  objects on it are segmented.
- **Grasp plan:** a top-down grasp across each object's narrow side.
- **Control:** a scripted open-loop controller (look, plan, move; `vision/controllers/scripted.py`). It goes above
  the object, aligns the jaws, descends, closes, lifts 5 cm, holds, puts the object back and retreats. Its speed limit is 4 cm/s
  (one return move peaked at 4.1 cm/s; moves are now planned 5 % under the limit), and every command passes a
  table / workspace safety filter.
- **Grip force per object:** force ≥ 2 × m g / (2 μ) per finger, at least the gripper's 10 N minimum.

| object | grip force per finger | why |
|---|---|---|
| plastic bottle (could be full, 0.55 kg; smooth PET, μ ≈ 0.35) | 15 N | 7.7 N needed, × 2 margin |
| apple (0.2 kg) | 10 N (minimum) | 1.6 N needed; any more would bruise it |
| plastic cylinder (0.15 kg) | 10 N (minimum) | thin walls |

**What it is not:**
- It was a plain 2F-140 with standard fingertips, not our skin fingers.
- It has no contact reasoning: no force or touch feedback after the jaws close.
- A grey textureless cone was invisible to the stereo depth and was skipped.

Contact-rich manipulation (pulling a book from a packed shelf) needs a closed loop through contact. Either a
VLA-assisted policy fine-tuned to close the sim-to-real gap (baseline: [baseline/](baseline/README.md)), or a
hand-crafted closed-loop policy driven by touch and force, which is what the skin is for. Setup, safety layers,
calibration check and the simulated controller ablation (scripted / PBVS / MPC): [vision/README.md](vision/README.md).

## Idea
Parallel-jaw grippers know how far they closed and roughly how hard they squeeze, but not how close each contact is to slipping. Vision cannot see that either, least of all inside a packed shelf. Our thin tactile skin on a Robotiq 2F-140 finger measures the shear-strain field at the contact (~50 ms per frame today). We use it at three levels:

| | Layer | What we build | Compared against |
|---|---|---|---|
| **A** | Control | friction-margin grasp quality Q from measured shear → *squeeze just enough* + slip reflex | fixed force · slip-reactive regrasp · LLM-prior force (DeliGrasp-style) |
| **B** | Application | pull one book out of a tightly packed shelf *sideways*: shelves leave no headroom to lift, so thin fingers slide into the gaps, pinch and pull | scripted vision-only tilt → grasp → pull (Trixi-style) |
| **C** | Agent | LLM agent that calls tactile tools (`contact_state`, `shear_margin`, `incipient_slip`, …) to plan, monitor and recover | same agent with vision-only tools; learned visuo-tactile policy (RDP-style, stretch) |

## Repository layout
```
src/shear_agent/
  grasp_quality.py     friction-cone margin Q, required grip force, gentlest closure
  sim/toy_grasp.py     toy 1-D slip simulator + baseline controllers (evaluation harness)
  agent/tools.py       tactile tool schemas + input validation + offline mock gripper
  agent/llm.py         dependency-free LLM client (Anthropic / OpenAI-compatible) + MockLLM
  agent/loop.py        tool-use loop with turn/token accounting
  robot/               python-urx-compatible UR10e + Robotiq in MuJoCo, PDMS skin readout,
                       Filament/classic renderer, real-robot adapter (urx + Robotiq URCap socket)
  control/             controller interface for the contact phase + rule-based placeholder (MPC/MPPI/VLFA slots)
model/                 CAD: UR10e, Robotiq 2F-140, blade gripper_dohyun_v1 (+ PDMS), AGC tip (reference)
assembly/              MuJoCo models: robot + gripper, test scene, desk + bookshelf scene
scripts_sim/           librarian demo (viewer / video / real robot), gripper checks, asset generators
baseline/              VLA baseline (π0.5 via openpi) in the same MuJoCo cell + modular gripper/sensor kinematics:
                       baseline/README.md
vision/                wrist ZED Mini: hand-eye calibration bundle, real-time calibrated RGB-D, shelf + tabletop
                       perception, table safety filter, grasp controllers (scripted / PBVS / MPC): vision/README.md
scripts/               run_toy_benchmark.py · run_agent.py · check_llm_api.py · make_hero.py
tests/                 unit tests (stdlib unittest; pytest also works), no API key needed
docs/                  proposal draft, related-work note, refs.bib, figures
reports/               biweekly lab reports (LR1: Markdown + Word; LR2: LaTeX + PDF)
results/               small generated tables (raw data and agent logs stay out of git)
.githooks/             pre-commit hook that blocks API keys and .env files
.github/workflows/     CI: tests, offline agent episode, key scan
LOG.md                 running log
```
Hardware-side code (sensor acquisition, ROS 2 wrapper, UR10e/Robotiq drivers) will move into `sensing/` and `ros2_ws/`.

## Quickstart
```bash
git clone https://github.com/DHLeexpress/ME295.git && cd ME295
git config core.hooksPath .githooks           # once per clone: blocks committed keys
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # numpy, matplotlib (+ pytest); or: pip install -e .
python -m unittest discover -s tests          # 36 tests, offline (incl. MuJoCo)
python scripts/run_toy_benchmark.py           # -> docs/figures/lr1_toy_benchmark.png, results/toy_benchmark.md
python scripts/run_agent.py --mock            # agent loop on the mock gripper, no key needed
cp .env.example .env                          # add your key, then:
python scripts/check_llm_api.py               # verifies key, network and tool use
python scripts/run_agent.py                   # same episode with the real model
```
Scripts and tests add `src/` to the path themselves, so no install is required.

## MuJoCo simulation (v0)
**How to use it: [docs/MuJoCo_simulator_v0.md](docs/MuJoCo_simulator_v0.md)** (install, commands, Python API, skin options, known limits). v0 is a working draft: it runs the full task, but the skin model and visuals are still being improved.
```bash
python -m mujoco.viewer --mjcf assembly/scene_bookshelf.xml        # browse the cell
python scripts_sim/run_librarian.py --viewer                        # live task + HUD (macOS: mjpython ...)
python scripts_sim/run_librarian.py --video results/librarian.mp4   # skin | MuJoCo | wrist camera video
python scripts_sim/run_librarian.py --backend urx --host <robot ip> # same task on the real UR10e
python scripts_sim/ablation.py                                      # skin vs fixed grip, 40 runs in parallel
```
- **Demo:** [docs/media/librarian_demo.mp4](docs/media/librarian_demo.mp4). The robot approaches shelf A horizontally, slides the blades beside a book, squeezes, pulls it out and lifts it, then carries it to shelf B and shelves it in the free slot.
- **Transfer to the robot:** the task is written against the python-urx API (`movej`, `movel`, `getj`, `get_tcp_force`, `gripper_action`, ...), so it runs on the UR10e unchanged.
- **Deformable PDMS:** the blades' 1.5 mm PDMS layer is a deformable body: 5 × 7 elastic cells by default (fast), or a MuJoCo finite-element flex (`make_blade_assets.py --pdms-model flex`). The skin panel shows, in the robot base frame (3D), the contact force and the deformation of each cell.
- **Report:** [docs/report_sim/librarian_sim.pdf](docs/report_sim/librarian_sim.pdf), 7 pages:
  - how MuJoCo computes force and displacement;
  - what the plots show, and which parts are assumptions about the sensor;
  - the control;
  - when the skin helps;
  - revision (Sec. 7-8): the 1.5 mm layer, the flex, the thin-layer model against exact solutions, contact and boundary conditions, the 3D panel, and when a high-level planner is needed.
- **MuJoCo flex study:** [docs/report_flex/flex_study.pdf](docs/report_flex/flex_study.pdf) (5 pages; [one-page summary](docs/report_flex/SUMMARY.md)): how flex computes, verification against exact solutions, cell size vs accuracy and cost, two MuJoCo 3.17 defects and their workarounds, and a [close-up contact video](docs/media/flex_contact_closeup.mp4).
- **Setup and backends:** per-OS setup, rendering backends and the controller slot are in [docs/SIM.md](docs/SIM.md); the gripper model is in [assembly/README.md](assembly/README.md).

## LLM API and keys (public repo)
- **Keys live only in `.env`**, which is git-ignored; `.env.example` is the template. The pre-commit hook and CI reject anything that looks like a key, and any `.env*` file other than the template.
- **Providers.** Anthropic Messages API by default (`ANTHROPIC_API_KEY`, `LLM_MODEL`). Any OpenAI-compatible endpoint works with `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `LLM_MODEL` and an optional `LLM_BASE_URL`.
- **Robust calls.** 60 s timeout; up to 4 retries with exponential backoff on 429 / 5xx / 529 and network errors, honouring `Retry-After`; capped output tokens and agent turns. Token usage is reported per run. The key is never printed, logged or put into error messages.
- **The model cannot command forces.** Every tool call is validated against its schema before it reaches the robot backend (skill names are an enum, 0 ≤ Q\* ≤ 0.8, no unknown arguments). Invalid calls come back to the model as errors. The low-level controller clamps grip force to the gripper's range.
- **Offline by default.** `MockLLM` runs the same loop without a key, so tests and CI never need one.

## Hardware (current)
UR10e · Robotiq 2F-140 (10–125 N grip force) with the printed blade v1 fingers (skin not mounted on them as of Nov 15) · wrist ZED Mini · sensing PC ↔ robot PC over Ethernet/ROS.

## Data and confidentiality
Raw sensor frames, recordings, agent run logs and internal lab material are **not** tracked (`data/`, `recordings/`, `results/agent_runs/`, `internal/` are git-ignored). Sensor-design details stay out of this public repo until they are cleared for publication.
