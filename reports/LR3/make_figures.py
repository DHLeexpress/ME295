"""Figures for Lab Report 3 (Nov 15, 2026): the sensorless baseline on the real UR10e and the MuJoCo 4 twin.

Every curve and number comes from files in the repository:
  results/book_baseline/<run>/success.json, success_ft.npz, success.mp4   the real side lifts (wrist F/T, wrist ZED)
  reports/LR3/hardware_runs.json                                          table extracted from those files
  results/book_baseline/sim_v2/{results.json, <condition>_log.npz, frames_<condition>/}   the twin (sim_v2.py)
  experiments/book_baseline/reward_map.py                                 the free-body model
  control/baseline_diagram.png                                            the control diagram (control/make_diagram.py)

    python reports/LR3/make_figures.py      -> reports/LR3/fig/*.pdf, fig_diagram.png
"""
import json
import os
import shutil
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "fig")
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [os.path.join(ROOT, "experiments", "book_baseline"), ROOT, os.path.join(ROOT, "src"),
                os.path.join(ROOT, "control")]
import reward_map as rm  # noqa: E402
from make_diagram import focus  # noqa: E402  (imported before the report style below: it sets its own font)

RUNS = os.path.join(ROOT, "results", "book_baseline")
SIM = os.path.join(RUNS, "sim_v2")
BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6f69e6"
GOOD, CRIT = "#0ca30c", "#d03b3b"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.2,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontweight="bold", pad=5)


def crop_trial(img):
    """Same as the diagram: crop a 960 x 540 recorded frame to the work area (no people); blur only whiteboard text
    and faces inside the crop (control/make_diagram.py: focus)."""
    return focus(img, "trial")


# ----------------------------------------------------------------------------------------------- hardware
LIFTS = [("20261115", "green, top (257 mm)", INK),
         ("20261115_lift2", "green, top, centred", INK2),
         ("20261115_mid", "green, mid (144 mm)", BLUE),
         ("20261115_mid_deep", "green, mid, 25 mm deep", PURPLE),
         ("20261115_blue", "navy, 200 mm", ORANGE),
         ("20261115_blue_low", "navy, 165 mm", YELLOW),
         ("20261115_cheese2", "cereal box, 150 mm", AQUA)]


def load_trace(run):
    p = os.path.join(RUNS, run)
    r = json.load(open(os.path.join(p, "success.json")))
    lab = {e["label"]: e for e in r["events"]}
    d = np.load(os.path.join(p, "success_ft.npz"))["ft"]
    t0, F0 = lab["lift"]["t"], lab["lift"]["F0"]
    W = -(d[:, 3] - F0) / 9.81
    Ws = np.convolve(W, np.ones(25) / 25, "same")
    return d[:, 0] - t0, Ws, lab


def fig_hardware():
    import imageio.v3 as iio
    fig = plt.figure(figsize=(6.9, 3.85))
    run = "20261115_mid_deep"
    v = iio.imread(os.path.join(RUNS, run, "success.mp4"))
    r = json.load(open(os.path.join(RUNS, run, "success.json")))
    t_start = r["events"][0]["t"]
    lab = {e["label"]: e["t"] - t_start for e in r["events"]}
    shots = [(lab["close"] + 0.3, "closing beside the spine"), (lab["lift"] + 0.6, "lift-off: 1.2 kg held"),
             (lab["lift"] + 3.0, "rising, still level"), (lab["lift"] + 5.5, "rotated in the grip")]
    for i, (t, cap) in enumerate(shots):
        ax = fig.add_axes([0.01 + i * 0.2475, 0.52, 0.235, 0.44])
        k = min(len(v) - 1, int(round(t * 15)))
        ax.imshow(crop_trial(v[k]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.02, 0.04, f"({chr(97 + i)}) {cap}", transform=ax.transAxes, color="white", fontsize=7.5,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="#000000aa", ec="none"))
    ax = fig.add_axes([0.075, 0.1, 0.6, 0.34])
    for run, name, col in LIFTS:
        t, W, lab = load_trace(run)
        t_end = lab.get("lower", lab.get("dropped: open, retreat at this height", {"t": None}))["t"]
        m = (t > -1.0) & (t < (t_end - lab["lift"]["t"] + 0.5 if t_end else 9.0))
        ax.plot(t[m], W[m], color=col, lw=1.2, label=name)
    ax.axvspan(0, 4.0, color="#f1f2f4", lw=0, zorder=0)
    ax.text(0.15, 1.62, "lift: 20 cm at 3 to 5 cm/s", fontsize=7, color=INK2)
    ax.set_xlim(-1, 8.5)
    ax.set_ylim(-0.4, 1.75)
    ax.set_xlabel("time since lift-off (s)")
    ax.set_ylabel("held load (kg)")
    title(ax, "(e) wrist F/T: the load each lift held")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, handlelength=1.6)
    fig.savefig(os.path.join(OUT, "fig_hardware.pdf"))
    fig.savefig(os.path.join(OUT, "fig_hardware.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- mechanics
def fig_mechanics():
    b = rm.BookModel(D=0.274, H=0.288, t0=0.071, t1=0.045, m=1.27, mu=0.35)
    sm, hm = b.com
    fig = plt.figure(figsize=(6.9, 2.55))
    # (a) side view, the cover plane
    ax = fig.add_axes([0.035, 0.12, 0.28, 0.78])
    ax.add_patch(Rectangle((0, 0), 274, 288, fc="#eef1ee", ec=INK2, lw=0.8))
    ax.plot([0, 0], [0, 288], color=INK, lw=3)
    ax.plot([0, 0], [144 - 25.5, 144 + 25.5], color=CRIT, lw=4.5, solid_capstyle="butt")
    ax.plot(1e3 * sm, 1e3 * hm, "o", color=INK, ms=4)
    ax.add_patch(FancyArrowPatch((1e3 * sm, 1e3 * hm), (1e3 * sm, 1e3 * hm - 70), arrowstyle="-|>", mutation_scale=9,
                                 color=INK, lw=1.0))
    ax.text(1e3 * sm + 6, 1e3 * hm - 62, "$mg$", fontsize=8)
    ax.annotate("", (1e3 * sm, 152), (0, 152), arrowprops=dict(arrowstyle="<->", color=CRIT, lw=0.8))
    ax.text(10, 160, r"lever $\ell\approx 12.7$ cm", fontsize=7.5, ha="left", color=CRIT)
    ax.text(8, 112, "pads touch\nonly here", fontsize=7, color=CRIT, va="top")
    ax.text(-6, 270, "spine", rotation=90, fontsize=7, ha="right", va="top", color=INK2)
    ax.set_xlim(-30, 290)
    ax.set_ylim(-10, 300)
    ax.set_aspect("equal")
    ax.axis("off")
    title(ax, "(a) lifted from the side")
    # (b) top view: rigid flat pads on the wedge
    ax = fig.add_axes([0.34, 0.12, 0.26, 0.78])
    D, t0, t1 = 274, 71, 45
    ax.add_patch(Polygon([[0, -t0 / 2], [D, -t1 / 2], [D, t1 / 2], [0, t0 / 2]], fc="#eef1ee", ec=INK2, lw=0.8))
    ax.plot([0, 0], [-t0 / 2, t0 / 2], color=INK, lw=3)
    for sg in (-1, 1):
        y = sg * (t0 / 2 + 2.5)
        ax.plot([-5, 66], [y, y], color=INK2, lw=3.2, solid_capstyle="butt")
        ax.plot(0.5, sg * t0 / 2, "o", color=CRIT, ms=4.5)
        ax.add_patch(FancyArrowPatch((30, sg * (t0 / 2 + 22)), (30, sg * (t0 / 2 + 6)), arrowstyle="-|>",
                                     mutation_scale=8, color=INK, lw=0.9))
    ax.text(36, t0 / 2 + 15, "$F$", fontsize=8)
    ax.text(60, -t0 / 2 - 34, "rigid flat pad: the thick spine edge\nis the only contact (a line, seen\nend-on as a dot)",
            fontsize=7, color=INK2, va="top")
    ax.text(D, t1 / 2 + 6, f"{t1} mm", fontsize=7, ha="right", color=INK2)
    ax.text(4, t0 / 2 + 30, f"{t0} mm", fontsize=7, color=INK2)
    ax.set_xlim(-12, 285)
    ax.set_ylim(-95, 75)
    ax.set_aspect("equal")
    ax.axis("off")
    title(ax, "(b) top view of the wedge")
    # (c) torque needed vs available
    ax = fig.add_axes([0.665, 0.17, 0.32, 0.7])
    F = np.linspace(10, 130, 200)
    L = rm.PAD_ACROSS

    def avail(mu, F, m):
        f = np.hypot(m * 9.81 / 2, F * np.sin(b.alpha))
        frac = np.clip(f / (mu * F), 0, 1)
        return 2 * mu * F * L / 4 * np.sqrt(1 - frac ** 2)
    lever = sm
    need_lo, need_hi = 1.0 * 9.81 * lever, 1.5 * 9.81 * lever
    ax.axhspan(need_lo, need_hi, color="#fbe3e3", lw=0)
    ax.text(128, need_lo + 0.08, "torque the book needs,\n$mg\\ell$ for 1.0 to 1.5 kg", fontsize=7, color=CRIT, ha="right")
    ax.plot(F, avail(0.35, F, 1.27), color=INK, label=r"rigid pad, $\mu$ 0.35")
    ax.plot(F, avail(1.0, F, 1.27), color=BLUE, label=r"0.5 mm skin, $\mu$ 1.0")
    ax.plot([125], [avail(0.35, np.array([125.0]), 1.27)[0]], "s", color=INK, ms=4.5)
    ax.annotate("hardware v1: 125 N", (125, avail(0.35, np.array([125.0]), 1.27)[0]), (84, 0.3), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    res = json.load(open(os.path.join(SIM, "results.json")))
    Fv2 = res["v2-skin"]["grip_N_end"]
    ax.plot([Fv2], [avail(1.0, np.array([Fv2]), 1.27)[0]], "o", color=BLUE, ms=4.5)
    ax.annotate(f"twin v2: {Fv2:.0f} N", (Fv2, avail(1.0, np.array([Fv2]), 1.27)[0]), (97, 1.97), fontsize=7,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(10, 130)
    ax.set_ylim(0, 3.4)
    ax.set_xlabel("grip per finger $F$ (N)")
    ax.set_ylabel("friction torque (N m)")
    ax.legend(loc="upper left", frameon=False)
    title(ax, "(c) what friction can hold")
    fig.savefig(os.path.join(OUT, "fig_mechanics.pdf"))
    fig.savefig(os.path.join(OUT, "fig_mechanics.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- twin
CONDS = [("v1-grid", "v1: rigid pad, 125 N", INK), ("v2-open", "v2: skin, fixed 10 N", ORANGE),
         ("v2-skin", "v2: skin in the loop", BLUE)]


def fig_twin():
    res = json.load(open(os.path.join(SIM, "results.json")))
    fig = plt.figure(figsize=(6.9, 3.6))
    for i, (c, name, col) in enumerate(CONDS):
        frames = sorted(f for f in os.listdir(os.path.join(SIM, f"frames_{c}")) if f.endswith("_side.jpg"))
        img = cv2.imread(os.path.join(SIM, f"frames_{c}", frames[int(0.97 * (len(frames) - 1))]))[70:409, :, ::-1]
        ax = fig.add_axes([0.01 + i * 0.33, 0.55, 0.32, 0.42])
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        r = res[c]
        held = abs(r["final_rotation_deg"]) < 10
        ax.text(0.02, 0.05, f"({chr(97 + i)}) {name}: {'held' if held else 'swung'} {abs(r['final_rotation_deg']):.0f}°",
                transform=ax.transAxes, color="white", fontsize=7.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc=(GOOD if held else CRIT) + "dd", ec="none"))
    axes = [fig.add_axes([0.07 + j * 0.325, 0.1, 0.25, 0.33]) for j in range(3)]
    for c, name, col in CONDS:
        d = np.load(os.path.join(SIM, f"{c}_log.npz"), allow_pickle=True)
        ph = list(d["phase"])
        k0 = next(i for i, p in enumerate(ph) if p == "close")
        t = d["t"][k0:] - d["t"][k0]
        axes[0].plot(t, np.abs(d["pitch"][k0:]), color=col, label=name)
        axes[1].plot(t, d["grip_N"][k0:], color=col)
        if c != "v1-grid":
            axes[2].plot(t, d["Q"][k0:], color=col)
    axes[2].axhline(0.5, color=INK2, lw=0.8, ls="--")
    axes[2].text(0.2, 0.56, r"$q^\star=0.5$", fontsize=7, color=INK2)
    axes[0].set_ylabel("rotation in the grip (°)")
    axes[1].set_ylabel("grip per finger (N)")
    axes[2].set_ylabel("skin margin $q$")
    axes[2].set_ylim(-0.25, 1.05)
    for a, ttl in zip(axes, ("(d) rotation in the grip", "(e) grip per finger", "(f) margin from the skin")):
        a.set_xlabel("time since the jaw closes (s)")
        title(a, ttl)
    axes[0].legend(loc="upper left", frameon=False, fontsize=6.8)
    fig.savefig(os.path.join(OUT, "fig_twin.pdf"))
    fig.savefig(os.path.join(OUT, "fig_twin.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    shutil.copy(os.path.join(ROOT, "control", "baseline_diagram.png"), os.path.join(OUT, "fig_diagram.png"))
    fig_hardware()
    fig_mechanics()
    fig_twin()
    print("->", OUT, sorted(os.listdir(OUT)))
