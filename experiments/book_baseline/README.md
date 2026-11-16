# Sensorless baseline: picking a heavy wedge-shaped book

**Setup (2026-11-15).** Two ring binders (navy and green) stand on the table, spines toward the robot. A closed
binder is a wedge: 71 mm thick at the spine (top-down look; the first side view read 62 mm), ~45 mm at the fore-edge (assumed). The gripper is the 2F-140 with our blade v1
fingers (`model/gripper_dohyun_v1.stl`, printed in orange), **without the skin**: the pads are rigid plastic.
Task: *pick up the green book*, with no touch sensing.

| | |
|---|---|
| ![](../../control/baseline_diagram.png) | the control loop and its measured latencies (`control/make_diagram.py`, style of `control/figure.png`) |

## The mechanics (simplest formulation, `reward_map.py`)
- **Free-body diagram** of the lifted book, quasi-static, in the cover plane:
  - the weight m g acts at the centre of mass;
  - each pad gives a normal force F, a friction force f and a friction torque τ about the jaw axis.
- **The wedge.**
  - A rigid flat pad on a tapered cover touches only the **thick edge** under it: a vertical line of length L.
  - The squeeze also pushes the book toward its spine with F sin α per pad.
- **Holding condition.** The elliptic friction limit of a line contact must hold:
  ρ = √((f / μF)² + (τ / (μFL/4))²) ≤ 1,
  with f = √((mg/2)² + (F sin α)²) and τ = m g ℓ / 2, where ℓ is the horizontal lever from the contact line to the
  centre of mass.
- **If it doesn't hold.**
  - The book **slides out** when f > μF.
  - Otherwise it **rotates** about the jaw axis:
    - centre of mass below the grip: it swings and sticks again (held, but tilted);
    - centre of mass above the grip (a grasp low on the book): the lever grows as it turns and it **topples**.
  - Reward: 1 held level, 0.5·(1 − θ/90°) swung by θ, 0 slid out or toppled.
- **Smoothing.** As in Pang, Suh, Yang & Tedrake, *Global Planning for Contact-Rich Manipulation via Local Smoothing
  of Quasi-dynamic Contact Models* (arXiv 2206.10787), but on this one-step model:
  - The raw reward is a step function of the grasp, because stick, swing and topple are separate contact modes.
  - Its expectation over what we don't know (mass 1–2.5 kg, μ 0.25–0.45, centre of mass ±15/20 mm, grasp position
    ±6 mm from the calibration, force ×0.85–1.05) is smooth.
  - The robust grasp is that expectation's maximum.

**What it predicts for the green book (100 N per finger):**

| grasp | contact | lever ℓ | torque needed / available | outcome | reward (nominal / smoothed) |
|---|---|---|---|---|---|
| **success:** top-down, pads over the centre of mass (s = 147 mm, 60 mm down the cover) | thick edge at s = 122 mm | 4 mm | 0.06 | holds level | 1.00 / 0.99 |
| **failure:** horizontal from the spine, low (pad centre 135 mm, the lowest the gripper + camera can go) | pinned at the spine by the wedge | 125 mm | 2.4 | topples (centre of mass above the grip) | 0.00 / 0.06 |

- **On the robot only the side approach was used** (no picking from above): see the session results below.
- **The wedge decides the failure.** From the spine side (the librarian's approach), a rigid pad meets the cover only
  at the thick spine, however deep the blades go: deeper, the blades' mounting blocks hit the spine first. The lever
  is therefore always about half the book's depth. No grip force the 2F-140 can give (≤ 125 N) carries that torque:
  the book pivots in the grip.
- **On a real shelf you can't come from the top.** That is why the librarian pulls with the shelf carrying the weight,
  and why the skin (shear, contact patch, incipient rotation) is the missing sensor.

![](reward_map_sim.png)

## Procedure (`book_pick.py`)
1. **Look** (`look --execute`). The arm moves from the current horizontal pose to a top-down view over the books:
   - first straight up 25 cm, then over;
   - every leg is checked against the books' boxes, the table and self-collision;
   - all moves ≤ 4 cm/s.

   Perception then fits each book's wedge (spine, axis, t0 → t1, depth, height, colour) and the free gap beside the
   green book. **Gate:** the table plane under the books must agree with the calibration's table within 10 mm.
   Today's oblique side view read it 15 mm low, so the camera may have shifted when the fingers were swapped; the
   top-down look settles it.
2. **Plan.**
   - The reward map on the measured book, and the success / failure grasps.
   - The blade opening that fits the left blade into the gap beside the navy binder.
   - IK, and every check printed.
3. **Trial** (`trial --grasp success|failure --execute`):
   - pre-grasp (horizontal grasp: via the raised pose, your horizontal pose and a staging pose in front of the spines);
   - open to fit beside the book;
   - straight-line approach (stops on a > 12 N contact jump);
   - close at 100 N (register 200);
   - lift 4 cm at 2 cm/s, hold 4 s;
   - lower, open, retreat, back to the view.

**Recorded:** a wrist-ZED video with a HUD (phase, held load, grip), the wrist F/T at 125 Hz, events, and the plan and
reward JSON. Outputs go to `results/book_baseline/<day>/`, kept local because the videos show the room.

**Safety:**
- Joint moves are planned so every point of the arm, gripper and camera stays ≤ v_max.
- Linear moves go through the barrier filter (table, workspace, per-point speed cap).
- A monitor stops everything above 2.5 v_max or if the safety mode leaves NORMAL.
- A scene-still check (two looks 1.5 s apart) runs before each trial.
- The script refuses v_max > 4 cm/s on the real robot.
- Wrist 3 is kept ≥ 2° inside ±360°, so the horizontal grasp rolls the jaw 3° (your own pose is rolled 4.6°).

## MuJoCo rehearsal (`--sim`, from the real robot's joints)
- **Success:** the green book (1.75 kg in the model) is lifted 4 cm level (tilt 0.1°). The simulated wrist F/T reads
  1.70 kg.
- **Failure:** the spine is lifted and the book pivots fore-edge-down in the grip (9° tilt) until its far corner rests
  on the table.
- **The rehearsal found a real hazard:** the direct joint move from the top-down view down to the low horizontal
  pre-grasp swept the blades through both binders. Hence the book-collision check on every joint move and the
  raised-pose / staging route.

## Real-robot session (2026-11-15): no success case without the skin
Every lift was from the side (the librarian's approach: horizontal, the blades slide in beside the spine), in the
user's horizontal pose, recorded with the wrist ZED, the wrist F/T and the gripper. Videos stay local (room, people).

Peak load (wrist F/T, averaged over 0.2 s) and the lift height from which the held load stayed below half its peak;
extracted into `reports/LR3/hardware_runs.json`.

| run (`results/book_baseline/`) | object | pinch on the spine | grip | peak load | fell at | outcome |
|---|---|---|---|---|---|---|
| `20261115` | green binder | top (257 mm), at the spine face | 125 N | 1.37 kg | 13.5 cm | **dropped** |
| `20261115_lift2` | green | top, centred by the close looks | 125 N | 1.51 kg | 14.4 cm | **dropped** |
| `20261115_mid` | green | mid (144 mm), at the spine face | 125 N | 1.04 kg | 18.2 cm | **dropped** |
| `20261115_mid_deep` | green | mid, 25 mm past the spine face | 125 N | 1.23 kg | 18.5 cm | **rotated ~90°**, held by the spine end with the far end on the table |
| `20261115_blue` | navy binder | 200 mm, 35 mm deep | 125 N | 0.71 kg | 10.8 cm | **dropped** |
| `20261115_blue_low` | navy | 165 mm, 35 mm deep | 125 N | 0.70 kg | 11.1 cm | **rotated out** (far end on the table) |
| `20261115_cheese2` | cereal box | 150 mm, at the front face | 50 N | 0.42 kg | 11.9 cm | **dropped** |
| `20261115_pull4` | green | low (141 mm) | 125 N | – | – | librarian pull (11.7 cm along the table, no lift): came out straight; not counted as the success case |

The green binder's mass used in the model, 1.27 kg, is the mean held load over 0.5–3 s of the first lift (`20261115`).
The insertion depths (25, 35 mm) and the hand-chosen pinch heights were command-line options (`--insert`,
`--pinch-h`); only the first pinch and the pull height came from the reward map.

**Why no lift succeeded.** The pads are rigid printed plastic: the PDMS skin is not mounted. On a wedge-shaped
binder a rigid flat pad touches a line (or a small patch) at the thick spine edge, about 12 cm from the centre of mass;
the friction torque of that contact is far below the book's weight times that lever, so the book pivots out of the
grip whatever the pinch height or depth (the free-body diagram's prediction, `reward_map.py`). A thin elastomer
conforms to the cover and turns the line into a patch, which is the missing torque capacity; it is also the sensor.

**What the runs taught the baseline:**
- **The camera must measure the book relative to the fingers.** The first low grasps missed (the pads closed on
  nothing, or a blade nudged the book aside): the far look's depth and lateral estimate were ~1 cm off, enough for a
  rigid pad to slip off the rounded spine. Two close looks at the pre-grasp and half-way, with the book's spine and the
  two orange blades in the same depth image (flange frame), centre the book between the fingers (corrections 7-10 mm
  across, 11 mm in depth); after that every grasp closed on the object.
- **The model's height preference was wrong.** It ranked a high pinch (centre of mass below the grip) above a mid one;
  the robot did better at mid-height and deeper (more contact area: the covers are squeezed onto the page stack and the
  blades' mounting blocks join the contact). The line-contact model needs a contact-area term that depends on where the
  pads land.
- **Safety:** the rehearsal found the blades sweeping through both books on a direct joint move (hence the book-collision
  check and the raised waypoint); the close-range check refused a grasp whose blade would pass 8 mm from the neighbour
  (hence the adaptive jaw opening); one protective stop when the gripper's underside met objects left on the table.

**Control diagram:** `control/baseline_diagram.png` (still) and `control/baseline_diagram.mp4` (animated, from the
`20261115_mid_deep` run: the panels play the real recording, the active layer lights up phase by phase, dots run
along the data paths at their rates); `python control/make_diagram.py --video`. The black box on the mechanics layer is
the sensor module still to be decided.

```bash
# real robot, inside the ZED groups (sg zed -c "sg video -c '<command>'"), from the user's horizontal pose:
.venv/bin/python experiments/book_baseline/book_pick.py trial --book green --pinch-h 0.144 --insert 0.025 --open 0.140 \
    --v-lift 0.05 --hold 3 --execute       # side lift: far look, close looks, pinch, lift 20 cm, hold, put back
.venv/bin/python experiments/book_baseline/book_pick.py home --execute    # back to the horizontal pose
```

| file | what |
|---|---|
| `reward_map.py` | free-body model (lift and pull), raw and smoothed reward maps, grasp choice |
| `book_perception.py` | wedge-book fit from a top-down look; side-view spine profile; overlay |
| `book_pick.py` | look / trial / home on the real robot or in MuJoCo (`--sim`); close looks between the fingers; recording |
| `figure_reward.py` | the FBD + reward-map figure |
| `latency.py` | measured latencies -> `latency.json` (read by `control/make_diagram.py`) |
| `check_fingers.py` | the mounted fingers against the MuJoCo blade v1 (simulated wrist view at the real joints) |
