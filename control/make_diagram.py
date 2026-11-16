"""Control diagram of the sensorless baseline (perceive -> mechanics -> control on the real UR10e, with the MuJoCo 4
twin), in the style of control/figure.png (Figure's Helix diagram: Inter, a grey panel holding white boxes with
lavender outlines, dashed sensor lines with rates), as a still and as an animated video (like the Helix page: the
panels play the real recording, data dots run along the lines at their rates, the active layer lights up).

    python control/make_diagram.py             # -> control/baseline_diagram.png
    python control/make_diagram.py --video     # -> control/baseline_diagram.mp4 (and the still)

Data: one real trial, results/book_baseline/<run>/ (default 20261115_mid_deep: side pinch at mid-spine, 25 mm deep,
125 N; it lifted the full 1.35 kg, then the book rotated out of the grip at 18 cm); the twin's runs from
experiments/book_baseline/sim_v2.py (results/book_baseline/sim_v2/: a rehearsal of the lift with rigid pads, and the
same lift with the skin in the loop). Latencies from experiments/book_baseline/latency.json.
Camera images are cropped to the work area (table, books, fingers); only whiteboard text and faces are blurred.

Font: Inter (OFL), not committed; fetch it once into control/fonts/ (Inter-{Regular,Medium,SemiBold}.ttf from
https://github.com/rsms/inter/releases/tag/v4.0, extras/ttf/); without it the figure falls back to Liberation Sans.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM = ROOT / "results" / "book_baseline" / "sim_v2"
W, H = 1800, 760
INK, GREY, LIGHT, PANEL, LAV, LAV_TXT = "#111111", "#6b6b6b", "#a9a9a9", "#e9e9e9", "#b9b4f6", "#6f69e6"

for f in ("Inter-Regular", "Inter-Medium", "Inter-SemiBold"):
    p = HERE / "fonts" / f"{f}.ttf"
    if p.exists():
        font_manager.fontManager.addfont(str(p))
FAMILY = "Inter" if (HERE / "fonts" / "Inter-Regular.ttf").exists() else "Liberation Sans"
plt.rcParams["font.family"] = FAMILY

# ---------------------------------------------------------------------------------------------- layout (px, 1x)
CAM = (32, 57, 273, 233)              # wrist camera panel
STATE = (32, 438, 277, 606)           # robot state panel
ROBOT = (1425, 143, 1784, 368)        # real UR10e, wrist view
TWIN = (1425, 413, 1784, 603)         # MuJoCo 4 twin
PANEL_BOX = (357, 143, 1325, 548)
BOXES = {"perceive": (377, 259, 627, 486), "mechanics": (680, 259, 940, 486), "control": (993, 259, 1303, 486)}
SENSOR = (680, 500, 940, 534)         # black TBD sensor module on the mechanics block
LINES = {
    "cam_perceive": [(273, 104), (502, 104), (502, 259)],
    "cam_control": [(273, 82), (1148, 82), (1148, 259)],
    "state_perceive": [(277, 553), (502, 553), (502, 486)],
    "state_control": [(277, 576), (1148, 576), (1148, 486)],
    "instruction": [(278, 327), (377, 327)],
    "pose": [(627, 372), (680, 372)],
    "pinch": [(940, 372), (993, 372)],
    "output": [(1303, 327), (1425, 327)],
    "twin": [(1303, 452), (1364, 452), (1364, 508), (1425, 508)],
}


def lat():
    p = ROOT / "experiments" / "book_baseline" / "latency.json"
    d = json.loads(p.read_text()) if p.exists() else {}

    def g(*k, default=float("nan")):
        x = d
        for kk in k:
            if not isinstance(x, dict) or kk not in x:
                return default
            x = x[kk]
        return x
    ref = d.get("refine", {})
    return {"cam_ms": g("camera", "exposure_to_python_ms", "median"),
            "cam_hz": 1e3 / g("camera", "frame_period_ms", "median", default=33.3),
            "state_ms": g("robot_state", "controller_period_ms", "median", default=2.0),
            "seg_ms": g("perception", "segment_and_fit_ms_real_hd720", "median"),
            "map_ms": g("perception", "reward_map_ms", "median"),
            "safety_ms": g("safety", "filter_step_ms", "median"),
            "grip_ms": g("gripper", "command_to_motion_ms", "median"),
            "look_s": (ref.get("frame_wait_ms", 133) + ref.get("compute_ms", 470)) / 1e3,
            "move_check_ms": g("twin", "joint_move_check_ms"), "books_ms": g("twin", "books_check_ms"),
            "rehearsal_s": g("twin", "rehearsal_wall_s"), "rehearsal_sim_s": g("twin", "rehearsal_sim_s"),
            "mujoco": g("twin", "mujoco", default="4"),
            "measured": d.get("measured", "?")}


# ---------------------------------------------------------------------------------------------- images: crop, not blur
_FACES = None


def focus(img, kind):
    """Crop a wrist image to the work area (books, table, fingers) instead of blurring the frame. Inside the crop
    only whiteboard text (bright, unsaturated pixels in the upper band) and detected faces are blurred."""
    global _FACES
    h, w = img.shape[:2]
    if kind == "look":                     # 1280 x 720 frames: the far and close looks
        x0, y0, x1, y1 = (int(w * 300 / 1280), int(h * 180 / 720), int(w * 1060 / 1280), h)
    else:                                  # 960 x 540 recorded trial frames (HUD bar above y = 74)
        x0, y0, x1, y1 = (int(w * 120 / 960), int(h * 90 / 540), int(w * 840 / 960), h)
    out = img[y0:y1, x0:x1].copy()
    ch, cw = out.shape[:2]
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    board = (hsv[..., 2] > 165) & (hsv[..., 1] < 45)
    board[int(0.40 * ch):] = False
    board = cv2.dilate(board.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if _FACES is None:
        _FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = np.zeros((ch, cw), bool)
    for (x, y, fw, fh) in _FACES.detectMultiScale(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY), 1.1, 5,
                                                   minSize=(max(14, cw // 30), max(14, cw // 30))):
        faces[max(0, y - fh // 2): y + fh + fh // 2, max(0, x - fw // 2): x + fw + fw // 2] = True
    mask = board | faces
    if mask.any():
        blur = cv2.GaussianBlur(out, (0, 0), max(3, cw / 120))
        out[mask] = blur[mask]
    return out


def twin_frame(cond, k):
    p = SIM / f"frames_{cond}" / f"{k:05d}_side.jpg"
    img = cv2.imread(str(p))
    if img is None:
        return np.full((339, 640, 3), 230, np.uint8)
    return img[70:409, :, ::-1]


def n_twin(cond):
    return len(list((SIM / f"frames_{cond}").glob("*_side.jpg")))


# ---------------------------------------------------------------------------------------------- data
class Trial:
    def __init__(self, run: Path):
        self.run = run
        r = json.loads((run / "success.json").read_text())
        self.ev = r["events"]
        self.t0 = self.ev[0]["t"]
        self.grasp = r.get("grasp", {})
        self.lab = {e["label"]: e["t"] - self.t0 for e in self.ev}
        d = np.load(run / "success_ft.npz")["ft"]
        lift = next((e for e in self.ev if e["label"] == "lift"), None)
        F0 = lift.get("F0", d[0, 3]) if lift else d[0, 3]
        self.ft_t = d[:, 0] - self.t0
        Wn = -(d[:, 3] - F0) / 9.81
        self.load_g = 1e3 * np.convolve(Wn, np.ones(25) / 25, "same")
        self.video = run / "success.mp4"
        self.look = run / "success_look.jpg"
        self.refine = [run / "success_refine1.jpg", run / "success_refine2.jpg"]

    def phase_at(self, t):
        cur = "start"
        for e in self.ev:
            if e["t"] - self.t0 <= t:
                cur = e["label"]
        return cur

    def load_at(self, t):
        return float(np.interp(t, self.ft_t, self.load_g))


def layer_for(phase: str) -> str:
    return "perceive" if phase.startswith(("measure", "re-measure")) else "control"


def ft_plot(trial: Trial, size=(245, 168), dpi=200):
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=dpi)
    ax = fig.add_axes([0.2, 0.2, 0.77, 0.72])
    t_end = trial.lab.get("done", trial.ft_t[-1])
    m = (trial.ft_t > -0.5) & (trial.ft_t < t_end + 0.5)
    ax.plot(trial.ft_t[m], trial.load_g[m], color="#222222", lw=1.1)
    if "lift" in trial.lab and "lower" in trial.lab:
        ax.axvspan(trial.lab["lift"], trial.lab["lower"], color="#dedede", lw=0)
        ax.text(trial.lab["lift"] + 0.3, 1430, "lift + hold", fontsize=6, color="#555555")
    ax.set_xlim(-0.5, t_end + 0.5)
    ax.set_ylim(-300, 1600)
    ax.set_xlabel("s", fontsize=6.5, labelpad=1)
    ax.set_ylabel("held load (g)", fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=5.5, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    bb = ax.get_window_extent()
    sx = img.shape[1] / fig.bbox.width
    box = (ax.get_xlim(), (bb.x0 * sx, bb.x1 * sx), (img.shape[0] - bb.y1 * sx, img.shape[0] - bb.y0 * sx))
    plt.close(fig)
    return img, box


# ---------------------------------------------------------------------------------------------- static layer
def cover(img, w, h):
    ih, iw = img.shape[:2]
    a = w / h
    if iw / ih > a:
        nw = int(ih * a)
        return img[:, (iw - nw) // 2:(iw + nw) // 2]
    nh = int(iw / a)
    return img[(ih - nh) // 2:(ih + nh) // 2]


class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")

    def text(self, x, y, s, size=14, color=INK, weight="normal", ha="left", va="center", **kw):
        self.ax.text(x, y, s, fontsize=size * 0.75, color=color, fontweight=weight, ha=ha, va=va, **kw)

    def box(self, x0, y0, x1, y1, fc="white", ec=LAV, lw=1.2, r=12, ls="-", z=1):
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def image(self, img, rect, r=12):
        x0, y0, x1, y1 = rect
        img = cover(img, x1 - x0, y1 - y0)
        im = self.ax.imshow(img, extent=(x0, x1, y1, y0), zorder=2)
        clip = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                              transform=self.ax.transData, fc="none", ec="none")
        self.ax.add_patch(clip)
        im.set_clip_path(clip)

    def line(self, pts, dashed=False, color=INK, lw=1.0, dot=None):
        x, y = zip(*pts)
        self.ax.plot(x, y, color=color, lw=lw, ls=(0, (3, 2)) if dashed else "-", zorder=3, solid_capstyle="butt")
        if dot is not None:
            self.ax.plot(*dot, "o", color=color, ms=3.2, zorder=4)

    def array(self, dpi):
        self.fig.set_dpi(dpi)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def save(self, path, dpi=200):
        self.fig.savefig(path, dpi=dpi)

    def close(self):
        plt.close(self.fig)


def draw_static(c: Canvas, L, trial: Trial, images=True):
    c.text(152, 37, "WRIST CAMERA  (ZED MINI)", 13, GREY, ha="center")
    c.text(152, 297, "INSTRUCTION", 13, LAV_TXT, ha="center")
    c.text(150, 326, "“Pick up the", 22, INK, "medium", ha="center")
    c.text(150, 353, "green book.”", 22, INK, "medium", ha="center")
    c.text(152, 415, "ROBOT STATE", 13, GREY, ha="center")
    c.text(150, 632, "Joint angles, wrist F/T", 18, INK, ha="center")
    c.text(150, 658, "Gripper position", 18, INK, ha="center")
    if images:
        c.image(focus(cv2.imread(str(trial.look))[..., ::-1], "look"), CAM)
        c.image(ft_plot(trial)[0], STATE)
    c.box(*PANEL_BOX, fc=PANEL, ec="none", r=14, z=0)
    c.text(1302, 186, " ".join("SENSORLESS") + " " + " ".join("BASELINE"), 19, "#3c3c3c", ha="right")
    wedge = np.array([[382, 172], [404, 176], [404, 200], [382, 204]])
    c.ax.add_patch(plt.Polygon(wedge, closed=True, fc="none", ec="#555555", lw=1.3, zorder=2))
    c.line([(382, 172), (382, 204)], color="#555555", lw=3)
    texts = {
        "perceive": ("PERCEIVE", ["Spine and gap from one", "side look; two close looks", "centre the book between",
                                  "the orange fingers"], "RGB-D + hand-eye", "30 Hz"),
        "mechanics": ("MECHANICS", ["Free-body diagram of the", "lifted book: friction limit", "at the pads, averaged over",
                                    "the unknowns: randomized", "smoothing [Pang & Suh '23]"],
                      "FBD + smoothing", "CPU, once"),
        "control": ("CONTROL", ["Straight-line servo through", "the safety barrier; F/T", "contact stop; grip set",
                                "once, open loop"], "speedL + CBF filter", "CPU, 50 Hz")}
    for k, (x0, y0, x1, y1) in BOXES.items():
        title, body, foot, hw = texts[k]
        c.box(x0, y0, x1, y1)
        c.text(x0 + 19, 284, title, 20, INK, "semibold")
        for i, line in enumerate(body):
            c.text(x0 + 19, 326 + 23 * i, line, 15.5)
        c.text(x0 + 19, 461, foot, 15)
        c.text(x1 - 14, 463, hw, 12, ha="right")
    c.line([(810, 486), (810, 500)], color=INK, lw=1.4)
    c.box(*SENSOR, fc="#111111", ec="#111111", r=8, z=2)
    c.text(810, 517, "SENSOR MODULE  (TBD)", 12.5, "white", "semibold", ha="center")
    c.line(LINES["pose"])
    c.text(653.5, 350, "pose", 11, GREY, ha="center")
    c.line(LINES["pinch"])
    c.text(966.5, 350, "pinch,\nforce", 11, GREY, ha="center")
    # the real robot and the twin
    c.text(1604, 129, "REAL UR10e  ·  WRIST VIEW", 12, GREY, ha="center")
    c.text(1604, 399, f"MUJOCO {L['mujoco']} TWIN", 12, GREY, ha="center")
    c.line(LINES["output"], dot=(1307, 327))
    c.text(1374, 311, "speedL 50 Hz", 13, GREY, ha="center")
    c.text(1374, 345, f"gripper {L['grip_ms']:.0f} ms", 13, GREY, ha="center")
    c.line(LINES["twin"], dashed=True, dot=(1307, 452))
    c.text(1370, 478, "rehearse,", 11, GREY)
    c.text(1370, 493, "check", 11, GREY)
    c.text(1604, 622, f"IK + collision check per move {L['move_check_ms']:.0f} ms  ·  rehearsal of a lift "
           f"{L['rehearsal_s']:.0f} s", 11.5, GREY, ha="center")
    c.text(1604, 640, "same UR10e, 2F-140 and blade v1 as the real cell, plus the planned skin", 11.5, GREY, ha="center")
    # dashed sensor lines
    c.line([(273, 82), (1148, 82), (1148, 160)], dashed=True, dot=(767, 82))
    c.line([(1148, 212), (1148, 259)], dashed=True)
    c.text(285, 68, f"2 close looks, {L['look_s']:.1f} s each", 12, GREY)
    c.line(LINES["cam_perceive"], dashed=True, dot=(366, 104))
    c.text(285, 118, f"{L['cam_hz']:.0f} Hz, {L['cam_ms']:.0f} ms", 13, GREY)
    c.line(LINES["state_perceive"], dashed=True, dot=(368, 553))
    c.text(285, 540, "pose at the frame time", 12, GREY)
    c.line(LINES["state_control"], dashed=True, dot=(769, 576))
    c.text(285, 591, f"{1e3 / L['state_ms']:.0f} Hz, {L['state_ms']:.0f} ms: contact stop, load", 13, GREY)
    c.line(LINES["instruction"])
    c.text(32, 708, "LATENCY (measured Nov 9–15, 2026; the gripper value is from the Nov 9 cup test)", 12, GREY)
    c.text(32, 734, f"camera exposure → frame {L['cam_ms']:.0f} ms   ·   spine + gap fit {L['seg_ms']:.0f} ms   ·   "
           f"close look {L['look_s']:.1f} s   ·   reward map {L['map_ms'] / 1e3:.2f} s   ·   robot state {L['state_ms']:.0f} ms   "
           f"·   safety filter {L['safety_ms']:.1f} ms   ·   servo 20 ms   ·   gripper position command → motion "
           f"{L['grip_ms']:.0f} ms", 13.5, INK)


# ---------------------------------------------------------------------------------------------- dynamic layer
def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rounded_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m.astype(float)[..., None] / 255.0


def paste(frame, img, rect, s, r=12):
    x0, y0, x1, y1 = [int(round(v * s)) for v in rect]
    w, h = x1 - x0, y1 - y0
    img = cv2.resize(cover(img, w, h), (w, h), interpolation=cv2.INTER_AREA)
    m = rounded_mask(w, h, int(r * s))
    roi = frame[y0:y1, x0:x1].astype(float)
    frame[y0:y1, x0:x1] = (m * img + (1 - m) * roi).astype(np.uint8)


def rounded_rect(frame, rect, s, color, th, r=12):
    x0, y0, x1, y1 = [int(round(v * s)) for v in rect]
    r = int(r * s)
    col = hexrgb(color)
    for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)),
                 ((x1, y0 + r), (x1, y1 - r))):
        cv2.line(frame, a, b, col, th, cv2.LINE_AA)
    for cx, cy, a0 in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(frame, (cx, cy), (r, r), a0, 0, 90, col, th, cv2.LINE_AA)


def polyline_points(pts, spacing, offset):
    P = np.array(pts, float)
    seg = np.diff(P, axis=0)
    Ls = np.linalg.norm(seg, axis=1)
    cum = np.cumsum(Ls)
    out, d = [], offset % spacing
    while d < cum[-1]:
        k = min(int(np.searchsorted(cum, d, side="right")), len(Ls) - 1)
        out.append(P[k] + seg[k] * (d - (cum[k] - Ls[k])) / max(Ls[k], 1e-9))
        d += spacing
    return out


def dots(frame, pts, s, t, speed, spacing, color=INK, r=3):
    for p in polyline_points(pts, spacing, speed * t):
        cv2.circle(frame, (int(p[0] * s), int(p[1] * s)), max(1, int(r * s)), hexrgb(color), -1, cv2.LINE_AA)


def put_text(frame, xy, s, txt, size=13, color=INK, bold=False, anchor="lm"):
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(str(HERE / "fonts" / ("Inter-SemiBold.ttf" if bold else "Inter-Regular.ttf")),
                                  int(size * s))
        im = Image.fromarray(frame)
        ImageDraw.Draw(im).text((xy[0] * s, xy[1] * s), txt, font=font, fill=hexrgb(color), anchor=anchor)
        frame[:] = np.asarray(im)
    except Exception:  # noqa: BLE001
        cv2.putText(frame, txt, (int(xy[0] * s), int(xy[1] * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * s, hexrgb(color), 1,
                    cv2.LINE_AA)


def make_video(trial: Trial, L, out: Path, s=1.0, fps=15):
    import imageio.v3 as iio
    import imageio_ffmpeg
    c = Canvas()
    draw_static(c, L, trial, images=False)
    base = c.array(int(100 * s))
    c.close()
    Hs, Ws = base.shape[0] - base.shape[0] % 2, base.shape[1] - base.shape[1] % 2
    base = base[:Hs, :Ws]
    vid = iio.imread(trial.video)
    look = focus(cv2.imread(str(trial.look))[..., ::-1], "look")
    refine = [focus(cv2.imread(str(p))[..., ::-1], "look") if p.exists() else look for p in trial.refine]
    plot, ((x0, x1), (px0, px1), (py0, py1)) = ft_plot(trial)
    sw, sh = STATE[2] - STATE[0], STATE[3] - STATE[1]
    crop = cover(plot, sw, sh)
    off_x, off_y = (plot.shape[1] - crop.shape[1]) / 2, (plot.shape[0] - crop.shape[0]) / 2
    kx, ky = sw * s / crop.shape[1], sh * s / crop.shape[0]
    reh_n, v2_n = n_twin("v1-grid"), n_twin("v2-skin")
    v2_log = np.load(SIM / "v2-skin_log.npz", allow_pickle=True)
    ph2 = list(v2_log["phase"])
    v2_lift_k = next((i for i, p in enumerate(ph2) if p == "lift"), 0)
    real_lift = trial.lab.get("lift", 0.0)

    def plot_xy(t):
        px = px0 + (t - x0) / (x1 - x0) * (px1 - px0)
        return (int(STATE[0] * s + (px - off_x) * kx), int(STATE[1] * s + (py0 - off_y) * ky),
                int(STATE[1] * s + (py1 - off_y) * ky))
    w = imageio_ffmpeg.write_frames(str(out), (Ws, Hs), fps=fps, quality=8, macro_block_size=2)
    w.send(None)
    seg = {"perceive": 1.5, "mechanics": 1.5, "rehearse": 3.0}
    n_intro = int(sum(seg.values()) * fps)
    n_vid = len(vid)
    g = trial.grasp
    plan_txt = f"pinch {1e3 * g.get('h', 0):.0f} mm, 25 mm deep, {g.get('F', 125):.0f} N"
    first_real = focus(vid[0], "trial")
    for k in range(n_intro + n_vid):
        frame = base.copy()
        tg = k / fps
        twin_label = ""
        if k < n_intro:
            if tg < seg["perceive"]:
                active, phase = "perceive", "side look: spine, gap"
                tw = twin_frame("v1-grid", 0)
            elif tg < seg["perceive"] + seg["mechanics"]:
                active, phase = "mechanics", "plan: " + plan_txt
                tw = twin_frame("v1-grid", 0)
            else:
                active, phase = "twin", "rehearse the lift in the twin first"
                f = (tg - seg["perceive"] - seg["mechanics"]) / seg["rehearse"]
                tw = twin_frame("v1-grid", min(reh_n - 1, int(f * reh_n)))
                twin_label = "rehearsal (rigid pads)"
            cam_img, robot_img, t = look, first_real, 0.0
        else:
            t = (k - n_intro) / fps
            phase = trial.phase_at(t)
            active = layer_for(phase)
            fr = vid[min(k - n_intro, n_vid - 1)]
            robot_img = focus(fr, "trial")
            cam_img = refine[0] if phase.startswith("measure") else refine[1] if phase.startswith("re-measure") \
                else focus(fr, "trial")
            ks = v2_lift_k + int(round((t - real_lift) * fps)) if t >= real_lift else int(v2_lift_k * t / max(real_lift, 1e-6))
            tw = twin_frame("v2-skin", int(np.clip(ks, 0, v2_n - 1)))
            twin_label = "v2 preview: skin in the loop (aligned at lift-off)"
        paste(frame, cam_img, CAM, s)
        paste(frame, robot_img, ROBOT, s)
        paste(frame, tw, TWIN, s)
        paste(frame, crop, STATE, s)
        if k >= n_intro:
            xc, ya, yb = plot_xy(t)
            if STATE[0] * s < xc < STATE[2] * s:
                cv2.line(frame, (xc, ya), (xc, yb), hexrgb(LAV_TXT), max(1, int(1.5 * s)), cv2.LINE_AA)
        if active == "twin":
            rounded_rect(frame, TWIN, s, LAV_TXT, max(2, int(3 * s)))
            dots(frame, LINES["twin"], s, tg, 90, 28, LAV_TXT, 4)
        else:
            rounded_rect(frame, BOXES[active], s, LAV_TXT, max(2, int(3 * s)))
            bx = BOXES[active]
            cv2.circle(frame, (int((bx[2] - 18) * s), int((bx[1] + 22) * s)), int(5 * s), hexrgb(LAV_TXT), -1,
                       cv2.LINE_AA)
        dots(frame, LINES["cam_perceive"], s, tg, 140, 46)
        dots(frame, LINES["state_perceive"], s, tg, 260, 30)
        dots(frame, LINES["state_control"], s, tg, 260, 30)
        if active == "perceive" and k >= n_intro:
            dots(frame, LINES["cam_control"], s, tg, 220, 60, LAV_TXT, 4)
        if active == "mechanics":
            dots(frame, LINES["pose"], s, tg, 60, 26, LAV_TXT, 4)
            dots(frame, LINES["pinch"], s, tg, 60, 26, LAV_TXT, 4)
        if active == "control" and k >= n_intro:
            dots(frame, LINES["output"], s, tg, 120, 36, LAV_TXT, 4)
        if twin_label:
            x0b, y0b, x1b, y1b = [int(round(v * s)) for v in (TWIN[0] + 1, TWIN[3] - 20, TWIN[2] - 1, TWIN[3] - 1)]
            roi = frame[y0b:y1b, x0b:x1b].astype(float)
            frame[y0b:y1b, x0b:x1b] = (0.35 * roi + 0.65 * 20).astype(np.uint8)
            put_text(frame, (1433, 593), s, twin_label, 11, "#ffffff", True)
        put_text(frame, (1425, 668), s, phase, 13, INK, True)
        if k >= n_intro:
            put_text(frame, (1425, 690), s, f"t {t:4.1f} s   held load {trial.load_at(t):5.0f} g   grip 125 N", 12, GREY)
        w.send(np.ascontiguousarray(frame))
    w.close()
    print("->", out, n_intro + n_vid, "frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--run", type=Path, default=ROOT / "results" / "book_baseline" / "20261115_mid_deep")
    ap.add_argument("--hold", type=float, default=0.55, help="still: which moment of the trial video (fraction)")
    a = ap.parse_args()
    import imageio.v3 as iio
    L = lat()
    trial = Trial(a.run)
    c = Canvas()
    draw_static(c, L, trial, images=True)
    vid = iio.imread(trial.video)
    c.image(focus(vid[int(a.hold * len(vid))], "trial"), ROBOT)
    v2n = n_twin("v2-skin")
    c.image(twin_frame("v2-skin", int(0.85 * v2n)), TWIN)
    c.save(HERE / "baseline_diagram.png")
    c.close()
    print("->", HERE / "baseline_diagram.png")
    if a.video:
        make_video(trial, L, HERE / "baseline_diagram.mp4")


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    main()
