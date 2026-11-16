"""Free-body diagram + grasp reward map of the green wedge book (figure for the README / report).

    python experiments/book_baseline/figure_reward.py results/book_baseline/<day>/success_reward.json [out.png]

(a) the free-body diagram in the cover plane with the two planned grasps, and a top view of the wedge (why a rigid pad
    touches only the thick edge); (b) the raw quasi-static reward (one set of nominal parameters: a step function of
    the grasp); (c) the smoothed reward (expected over mass, friction, centre of mass, calibration and force error).
The maps are drawn where the pads would be: a band along the top edge (top-down pinch) and a band along the spine
(horizontal pinch from the spine side).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import reward_map as rm  # noqa: E402

for f in ("Inter-Regular", "Inter-Medium", "Inter-SemiBold"):
    p = ROOT / "control" / "fonts" / f"{f}.ttf"
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": "Inter", "font.size": 10, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555"})
INK, MUTED, FACE = "#1d1d1d", "#6b6b6b", "#f0efec"
GOOD, BAD = "#0ca30c", "#d03b3b"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef4fc", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def book_outline(ax, b, spine_label=True):
    ax.add_patch(Rectangle((0, 0), b.D * 1e3, b.H * 1e3, fc=FACE, ec="#8a8a8a", lw=1.0, zorder=0))
    ax.plot([0, 0], [0, b.H * 1e3], color="#444444", lw=3.0, zorder=1, solid_capstyle="butt")
    if spine_label:
        ax.text(-6, b.H * 1e3 - 30, "spine", rotation=90, ha="right", va="center", color=MUTED, fontsize=9)
    ax.axhline(0, color="#8a8a8a", lw=0.8, zorder=0)


def maps_on_face(ax, b, mp, key_top, key_side, title):
    book_outline(ax, b, spine_label=False)
    s = np.asarray(mp["s"]) * 1e3
    L = np.asarray(mp["L"]) * 1e3
    top = np.asarray(mp[key_top])
    h_centre = b.H * 1e3 - L + rm.PAD_ALONG * 1e3 / 2          # pad centre height for each overlap
    ds = s[1] - s[0]
    dh = h_centre[0] - h_centre[1]
    ax.imshow(top, extent=(s[0] - ds / 2, s[-1] + ds / 2, h_centre[-1] - dh / 2, h_centre[0] + dh / 2), origin="upper",
              cmap=BLUES, vmin=0, vmax=1, aspect="auto", zorder=2)
    hs = np.asarray(mp["h"]) * 1e3
    side = np.asarray(mp[key_side])[:, None]
    dhs = hs[1] - hs[0]
    ax.imshow(side, extent=(-38, -8, hs[0] - dhs / 2, hs[-1] + dhs / 2), origin="lower", cmap=BLUES, vmin=0, vmax=1,
              aspect="auto", zorder=2)
    ax.text(-23, hs[-1] + dhs / 2 + 4, "from\nthe\nspine", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.text(s[-1] / 2, h_centre[0] + dh / 2 + 6, "from the top: pad centre along the depth", ha="center", va="bottom",
            fontsize=8, color=MUTED)
    ax.set_xlim(-55, b.D * 1e3 + 10)
    ax.set_ylim(-10, b.H * 1e3 + 140)
    ax.set_aspect("equal")
    ax.set_xlabel("depth from the spine s (mm)")
    ax.set_ylabel("height above the table h (mm)")
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="medium")
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)


def mark(ax, x, y, ok, label):
    ax.plot(x, y, "o", ms=11, mfc="white", mec=GOOD if ok else BAD, mew=2.2, zorder=5)
    ax.text(x, y, "✓" if ok else "✕", ha="center", va="center", color=GOOD if ok else BAD, fontsize=9,
            fontweight="bold", zorder=6)
    ax.annotate(label, (x, y), xytext=(14, -2), textcoords="offset points", fontsize=8.5, color=INK, va="center",
                zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def fbd(ax, b, good, bad, F, info):
    book_outline(ax, b)
    sm, hm = b.com
    ax.plot(sm * 1e3, hm * 1e3, "o", ms=7, color=INK, zorder=4)
    ax.add_patch(FancyArrowPatch((sm * 1e3, hm * 1e3), (sm * 1e3, hm * 1e3 - 45), arrowstyle="-|>", mutation_scale=12,
                                 color=INK, lw=1.4, zorder=4))
    ax.text(sm * 1e3 + 6, hm * 1e3 - 30, f"m g ({b.m:.2f} kg)", fontsize=8.5, color=INK, va="center")
    ax.text(sm * 1e3 + 6, hm * 1e3 + 6, "centre of mass", fontsize=8, color=MUTED)
    for g, ok in ((good, True), (bad, False)):
        col = GOOD if ok else BAD
        s_c, h_lo, h_hi = g.contact(b)
        if g.approach == "top":
            x0, x1, y0, y1 = g.s - rm.PAD_ACROSS / 2, g.s + rm.PAD_ACROSS / 2, g.h - rm.PAD_ALONG / 2, g.h + rm.PAD_ALONG / 2
        else:
            x0, x1, y0, y1 = -0.005, rm.PAD_ALONG - 0.005, g.h - rm.PAD_ACROSS / 2, g.h + rm.PAD_ACROSS / 2
        ax.add_patch(Rectangle((x0 * 1e3, y0 * 1e3), (x1 - x0) * 1e3, (y1 - y0) * 1e3, fc=col, alpha=0.12, ec=col,
                               lw=1.0, ls="--", zorder=2))
        ax.plot([s_c * 1e3] * 2, [h_lo * 1e3, h_hi * 1e3], color=col, lw=3.5, zorder=3, solid_capstyle="butt")
        hk = 0.5 * (h_lo + h_hi) * 1e3
        lever = sm * 1e3 - s_c * 1e3
        yy = hk if ok else hk - 6
        ax.annotate("", (sm * 1e3, yy), (s_c * 1e3, yy), arrowprops=dict(arrowstyle="<->", color=col, lw=1.0), zorder=3)
        d = info[g.approach]
        txt = (f"{'top-down' if g.approach == 'top' else 'horizontal, low on the spine'}: lever {abs(lever):.0f} mm\n"
               f"torque needed / friction can give = {d['tau_ratio']:.2f}\n"
               f"{'HOLDS level' if ok else ('TOPPLES (centre of mass above the grip)' if d['mode'] == 'topple' else d['mode'].upper())}")
        tx, ty = (200, 200) if ok else (85, 45)
        ax.text(tx, ty, txt, fontsize=8, color=INK, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=0.8), zorder=6)
    ax.set_xlim(-55, b.D * 1e3 + 10)
    ax.set_ylim(-10, b.H * 1e3 + 140)
    ax.set_aspect("equal")
    ax.set_xlabel("depth from the spine s (mm)")
    ax.set_ylabel("height above the table h (mm)")
    ax.set_title("(a) free-body diagram in the cover plane", loc="left", fontsize=11, color=INK, fontweight="medium")
    for spn in ("top", "right"):
        ax.spines[spn].set_visible(False)
    # top-view inset: the wedge and the two rigid pads
    ins = ax.inset_axes([0.22, 0.80, 0.60, 0.19])
    D, t0, t1 = b.D * 1e3, b.t0 * 1e3, b.t1 * 1e3
    ins.add_patch(Polygon([[0, -t0 / 2], [D, -t1 / 2], [D, t1 / 2], [0, t0 / 2]], fc=FACE, ec="#8a8a8a", lw=0.8))
    ins.plot([0, 0], [-t0 / 2, t0 / 2], color="#444444", lw=2.5)
    sc = good.s * 1e3
    tc = b.thickness(good.s - rm.PAD_ACROSS / 2) * 1e3
    for sg in (-1, 1):
        y = sg * tc / 2 + sg * 1.2
        ins.plot([sc - 25.5, sc + 25.5], [y, y], color=GOOD, lw=3, solid_capstyle="butt")
        ins.plot(sc - 25.5, sg * tc / 2, "o", ms=3.5, color=GOOD)
    ins.annotate("rigid pad touches\nonly the thick edge", (sc - 25.5, tc / 2), (sc + 60, t0 / 2 + 20), fontsize=7,
                 color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6), va="center")
    ins.text(D / 2, -t0 / 2 - 14, f"top view: {t0:.0f} → {t1:.0f} mm, half-angle {np.degrees(b.alpha):.1f}°; "
             f"the squeeze pushes it toward the spine", fontsize=6.5, color=MUTED, ha="center", va="top")
    ins.set_xlim(-10, D + 10)
    ins.set_ylim(-t0 / 2 - 30, t0 / 2 + 35)
    ins.set_aspect("equal")
    ins.axis("off")


def main(path, out=None):
    d = json.loads(Path(path).read_text())
    b = rm.BookModel(**d["book"])
    mp = d["maps"]
    good = rm.Grasp(**d["success"]["grasp"])
    bad = rm.Grasp(**d["failure"]["grasp"])
    info = {"top": {**d["success"]["fbd"], "mode": d["success"]["mode"]},
            "side": {**d["failure"]["fbd"], "mode": d["failure"]["mode"]}}
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.8), gridspec_kw={"wspace": 0.18})
    fbd(axs[0], b, good, bad, mp["F"], info)
    maps_on_face(axs[1], b, mp, "top_raw", "side_raw", "(b) raw reward (nominal parameters)")
    maps_on_face(axs[2], b, mp, "top", "side", "(c) smoothed reward (over the uncertainty)")
    for ax, key in ((axs[1], "nominal_reward"), (axs[2], "smoothed_reward")):
        mark(ax, good.s * 1e3, good.h * 1e3, True, f"success grasp ({d['success'][key]:.2f})")
        mark(ax, -23, bad.h * 1e3, False, f"failure grasp ({d['failure'][key]:.2f})")
    sm = plt.cm.ScalarMappable(cmap=BLUES, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axs[1:], fraction=0.025, pad=0.03, shrink=0.8)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0  slides out / topples", "0.5  held, swung", "1  held level"])
    cb.outline.set_visible(False)
    u = d["uncertainty"]
    fig.text(0.01, -0.03, f"Grip {mp['F']:.0f} N per finger, rigid printed pads (no skin), mu {b.mu:.2f} nominal. Smoothing: "
             f"m {u['m_range'][0]}-{u['m_range'][1]} kg, mu {u['mu_range'][0]}-{u['mu_range'][1]}, centre of mass "
             f"+-{1e3 * u['com_sd'][0]:.0f}/{1e3 * u['com_sd'][1]:.0f} mm, grasp position +-{1e3 * u['pos_sd']:.0f} mm, "
             f"force x{u['F_range'][0]}-{u['F_range'][1]}. Model: quasi-static free-body diagram + elliptic friction limit "
             f"of a line contact (reward_map.py).", fontsize=8, color=MUTED)
    out = out or Path(path).with_name("reward_map.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
