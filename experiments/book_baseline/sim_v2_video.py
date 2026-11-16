"""Side-by-side video of the MuJoCo 4 twin runs (sim_v2.py): today's side lift without and with the skin.

    python experiments/book_baseline/sim_v2_video.py            # reads results/book_baseline/sim_v2/ -> sim_v2.mp4

Columns: v1 (rigid blade, 125 N) | v2 fixed 10 N (skin, no feedback) | v2 skin in the loop. Each column: the
twin's side view, what the two skins feel (normal force per cell, shear arrows), and the rotation / grip / margin
traces with a cursor. Everything shown is simulator output; the closing card adds the hardware outcome.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "book_baseline" / "sim_v2"
FONTS = ROOT / "control" / "fonts"
W, H, COL = 1920, 1080, 640
INK, GREY, LAV, BG, PANEL = (17, 17, 17), (107, 107, 107), (111, 105, 230), (255, 255, 255), (238, 238, 238)
GOOD, BAD = (12, 163, 12), (208, 59, 59)
COLUMNS = [("v1-grid", "v1 · today's hardware", "printed blade, no skin, 125 N · on the real robot: 7/7 failed"),
           ("v2-open", "v2 · skin, no feedback", "same skin, fixed gentle 10 N"),
           ("v2-skin", "v2 · skin in the loop", "grip raised while the skin's margin q < 0.5")]

for f in ("Inter-Regular", "Inter-SemiBold"):
    if (FONTS / f"{f}.ttf").exists():
        font_manager.fontManager.addfont(str(FONTS / f"{f}.ttf"))
plt.rcParams["font.family"] = "Inter" if (FONTS / "Inter-Regular.ttf").exists() else "DejaVu Sans"


def font(size, bold=False):
    p = FONTS / ("Inter-SemiBold.ttf" if bold else "Inter-Regular.ttf")
    try:
        return ImageFont.truetype(str(p), size)
    except OSError:
        return ImageFont.load_default()


def text(img, xy, s, size=20, color=INK, bold=False, anchor="la"):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text(xy, s, font=font(size, bold), fill=color, anchor=anchor)
    img[:] = np.asarray(im)


def load(c):
    d = np.load(OUT / f"{c}_log.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def traces(log, show_q, size=(600, 270), dpi=100):
    """Static plot image + the data->pixel map for the cursor."""
    t = log["t"] - log["t"][0]
    fig = plt.figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    n = 3 if show_q else 2
    axes = [fig.add_axes([0.11, 0.12 + i * (0.84 / n), 0.86, 0.84 / n - 0.05]) for i in range(n)][::-1]
    axes[0].plot(t, log["pitch"], color="#111111", lw=1.6)
    axes[0].set_ylim(-78, 5)
    axes[0].set_ylabel("rotation\nin grip (°)", fontsize=8)
    axes[1].plot(t, log["grip_N"], color="#6f69e6", lw=1.6)
    axes[1].set_ylim(0, 135)
    axes[1].set_ylabel("grip (N)", fontsize=8)
    if show_q:
        q = np.where(np.isfinite(log["Q"]), log["Q"], np.nan)
        axes[2].plot(t, q, color="#0ca30c", lw=1.6)
        axes[2].axhline(0.5, color="#888888", lw=0.8, ls="--")
        axes[2].text(t[0] + 0.2, 0.55, "q* = 0.5", fontsize=7, color="#666666")
        axes[2].set_ylim(-0.2, 1.05)
        axes[2].set_ylabel("skin margin q", fontsize=8)
    for ax in axes:
        ax.set_xlim(t[0], t[-1])
        ax.tick_params(labelsize=7, length=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ph = log["phase"]
        for i in range(1, len(ph)):
            if ph[i] != ph[i - 1] and ph[i] in ("close", "lift", "hold"):
                ax.axvline(t[i], color="#cccccc", lw=0.7)
    axes[-1].set_xlabel("time (s)", fontsize=8)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    bb0, bb1 = axes[0].get_window_extent(), axes[-1].get_window_extent()
    x0p, x1p = bb0.x0, bb0.x1
    ytop, ybot = img.shape[0] - bb0.y1, img.shape[0] - bb1.y0
    plt.close(fig)
    return img, (t[0], t[-1], x0p, x1p, ytop, ybot)


def skin_map(normal, shear, vmax, cell=26):
    """One pad: 7 x 5 cells (rows along the finger, proximal row at the top), colour = normal force, arrows = shear."""
    ny, nx = normal.shape
    img = np.full((ny * cell, nx * cell, 3), 245, np.uint8)
    cmap = plt.get_cmap("Blues")
    for j in range(ny):
        for i in range(nx):
            c = np.array(cmap(0.12 + 0.88 * min(1.0, normal[j, i] / max(vmax, 1e-6)))[:3]) * 255
            cv2.rectangle(img, (i * cell + 1, j * cell + 1), ((i + 1) * cell - 2, (j + 1) * cell - 2),
                          tuple(int(v) for v in c), -1)
            sx, sy = shear[j, i]
            mag = np.hypot(sx, sy)
            if mag > 0.05:
                k = min(cell * 0.45, 2.5 * mag) / max(mag, 1e-9)
                cx, cy = i * cell + cell // 2, j * cell + cell // 2
                cv2.arrowedLine(img, (cx, cy), (int(cx + k * sx), int(cy + k * sy)), (208, 59, 59), 2,
                                cv2.LINE_AA, tipLength=0.35)
    return img


def card(lines, sub=None):
    img = np.full((H, W, 3), 255, np.uint8)
    y = 330
    for i, (s, size, bold, color) in enumerate(lines):
        text(img, (W // 2, y), s, size, color, bold, anchor="mm")
        y += int(size * 1.7)
    if sub:
        text(img, (W // 2, H - 80), sub, 18, GREY, anchor="mm")
    return img


def compose(out=OUT / "sim_v2.mp4", fps=15, intro_s=4.0, outro_s=6.0):
    import imageio_ffmpeg
    res = json.loads((OUT / "results.json").read_text())
    logs = {c: load(c) for c, _, _ in COLUMNS}
    n = max(len(l["t"]) for l in logs.values())
    plots = {c: traces(logs[c], c == "v2-skin") for c, _, _ in COLUMNS}
    vmax = max(float(np.max(logs[c]["skin_normal"])) for c in ("v2-open", "v2-skin")) * 0.6
    w = imageio_ffmpeg.write_frames(str(out), (W, H), fps=fps, quality=8, macro_block_size=8)
    w.send(None)
    title = card([("Today's side lift in the MuJoCo 4 twin", 46, True, INK),
                  ("green ring binder 1.27 kg · pinch mid-spine at the spine face · lift 20 cm at 5 cm/s", 24, False, GREY),
                  ("v1: printed blade, no skin, 125 N     ·     v2: the same blade with the 0.5 mm skin", 24, False, INK),
                  ("all panels are simulation (MuJoCo 4.0.1); the last card adds the hardware outcome", 20, False, GREY)])
    for _ in range(int(intro_s * fps)):
        w.send(title)
    for k in range(n):
        img = np.full((H, W, 3), 255, np.uint8)
        text(img, (24, 22), "MuJoCo 4 twin · same scene, same approach, same pinch · only the fingertip and the grip rule differ",
             22, INK, True)
        for ci, (c, head, desc) in enumerate(COLUMNS):
            L = logs[c]
            kk = min(k, len(L["t"]) - 1)
            x0 = ci * COL
            if ci:
                cv2.line(img, (x0, 70), (x0, H - 10), (225, 225, 225), 1)
            text(img, (x0 + 20, 76), head, 24, INK, True)
            text(img, (x0 + 20, 108), desc, 17, GREY)
            fr = cv2.imread(str(OUT / f"frames_{c}" / f"{kk:05d}_side.jpg"))
            if fr is not None:
                fr = fr[60:420, :, ::-1]                      # 640 x 360 crop of the 640 x 480 render
                img[140:500, x0:x0 + 640] = fr[:, :640]
            r = res.get(c, {})
            ph = str(L["phase"][kk])
            pitch = float(L["pitch"][kk])
            if kk >= len(L["t"]) - 1 or ph in ("done", "hold"):
                held = abs(pitch) < 10 and r.get("book_lift_m", 0) > 0.15
                badge = (f"held · {abs(pitch):.0f}°" if held else f"swung {abs(pitch):.0f}°")
                cv2.rectangle(img, (x0 + 14, 150), (x0 + 210, 186), GOOD if held else BAD, -1)
                text(img, (x0 + 24, 156), badge, 20, (255, 255, 255), True)
            # skin panel
            sy0 = 512
            if c.startswith("v1"):
                cv2.rectangle(img, (x0 + 20, sy0), (x0 + 620, sy0 + 200), PANEL, -1)
                text(img, (x0 + 320, sy0 + 78), "no skin: nothing to read", 22, GREY, True, anchor="mm")
                text(img, (x0 + 320, sy0 + 112), "the grip is fixed; slip shows only as motion", 17, GREY, anchor="mm")
            else:
                for si, side in enumerate(("left", "right")):
                    m = skin_map(L["skin_normal"][kk, si], L["skin_shear"][kk, si], vmax)
                    hx = x0 + 120 + si * 230
                    img[sy0 + 12:sy0 + 12 + m.shape[0], hx:hx + m.shape[1]] = m
                    text(img, (hx + m.shape[1] // 2, sy0 + 2), f"{side} pad", 14, GREY, anchor="ma")
                text(img, (x0 + 20, sy0 + 196), "colour: normal force per cell · red: shear", 13, GREY)
            # traces + cursor
            p, (ta, tb, xa, xb, ya, yb) = plots[c]
            py0 = 728
            img[py0:py0 + p.shape[0], x0 + 20:x0 + 20 + p.shape[1]] = p
            tt = float(L["t"][kk] - L["t"][0])
            xc = int(x0 + 20 + xa + (tt - ta) / max(tb - ta, 1e-9) * (xb - xa))
            cv2.line(img, (xc, int(py0 + ya)), (xc, int(py0 + yb)), LAV, 2, cv2.LINE_AA)
            qtxt = f"   q {float(L['Q'][kk]):.2f}" if np.isfinite(L["Q"][kk]) else ""
            text(img, (x0 + 20, H - 32), f"t {tt:4.1f} s · {ph} · rotation {abs(pitch):4.1f}° · grip {float(L['grip_N'][kk]):5.1f} N{qtxt}",
                 15, INK)
        w.send(img)
    # closing card: simulation results + the hardware outcome
    rows = []
    for c, head, desc in COLUMNS:
        r = res.get(c, {})
        how = "commanded" if c.startswith("v1") else "measured by the skin"
        rows.append((f"{head}: {'held' if r.get('max_rotation_deg', 99) < 10 else 'swung'} "
                     f"{abs(r.get('final_rotation_deg', float('nan'))):.0f}°, grip {r.get('grip_N_end', float('nan')):.0f} N "
                     f"({how})", 26, False, INK))
    hw = ("hardware, printed blades without skin: all 7 side lifts today (two binders, a cereal box) rotated out or dropped",
          22, True, BAD)
    gap = ("the twin's rigid contact is optimistic: it holds v1 where the real fingers did not", 20, False, GREY)
    s2, s1 = res.get("v2-skin", {}), res.get("v2-open", {})
    qmin = float(np.nanmin(logs["v2-skin"]["Q"]))
    sk = (f"what the skin adds in the twin: q falls to {qmin:.2f} at lift-off and the grip rises to "
          f"{s2.get('grip_N_end', float('nan')):.0f} N; without feedback the same skin swings "
          f"{abs(s1.get('final_rotation_deg', float('nan'))):.0f}°", 20, False, GREY)
    end = card([("Simulation results", 40, True, INK)] + rows + [("", 12, False, INK), hw, gap, sk])
    for _ in range(int(outro_s * fps)):
        w.send(end)
    w.close()
    print("->", out)


if __name__ == "__main__":
    compose()
