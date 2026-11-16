"""Wedge-shaped books (ring binders standing on their bottom edge) from one wrist-ZED look, preferably top-down.

    segment the table plane -> tall clusters (> 8 cm) -> per cluster, the top surface (within 3 cm of its top):
      axis u = principal direction of the top outline (spine -> fore-edge), across v = z x u
      thickness profile t(s) = extent along v in bins along u, fitted with a line: the thick end is the spine
      depth D, height H (top above the table plane), spine-centre O (on the table), colour (hue of the top)
    gap(s): free space beside a book's side face toward a neighbour (where a blade must go)

Book frame: origin O at the spine centre on the table, u along the depth, v across (to the book's left when looking
from the spine), z up. Everything in the robot base frame.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from vision.camera import RGBDFrame  # noqa: E402
from vision.tabletop import _label8, fit_table_plane, robot_mask  # noqa: E402

ROI_X, ROI_Y = (0.20, 1.00), (-1.00, -0.30)
Z_TABLE_GUESS = 0.0065


@dataclass
class Book:
    color: str
    O: np.ndarray                      # spine centre on the table (base frame)
    u: np.ndarray                      # unit, spine -> fore-edge (horizontal)
    v: np.ndarray                      # unit, across (z x u)
    D: float
    H: float
    t0: float
    t1: float
    z_table: float
    top_xy: np.ndarray = field(repr=False, default=None)      # top-surface points (N, 2)
    rgb: tuple = (0, 0, 0)
    fit_rms_mm: float = float("nan")

    def to_base(self, s, a, h):
        """Book coordinates (s along u, a along v, h above the table) -> base frame."""
        return self.O + s * self.u + a * self.v + h * np.array([0.0, 0.0, 1.0])

    def to_book(self, p):
        d = np.asarray(p, float)[..., :2] - self.O[:2]
        return d @ self.u[:2], d @ self.v[:2]

    def thickness(self, s):
        return self.t0 + (self.t1 - self.t0) * np.clip(np.asarray(s, float) / self.D, 0, 1)

    @property
    def yaw(self) -> float:
        return float(np.arctan2(self.u[1], self.u[0]))

    def summary(self) -> str:
        return (f"{self.color} book: spine centre ({self.O[0]:.3f}, {self.O[1]:.3f}), axis yaw {np.degrees(self.yaw):.1f} deg, "
                f"D {1e3 * self.D:.0f} mm, H {1e3 * self.H:.0f} mm, thickness {1e3 * self.t0:.0f} -> {1e3 * self.t1:.0f} mm "
                f"(wedge half-angle {np.degrees(np.arctan((self.t0 - self.t1) / (2 * self.D))):.1f} deg), "
                f"fit rms {self.fit_rms_mm:.1f} mm, rgb {self.rgb}")

    def to_dict(self):
        return {"color": self.color, "O": self.O.tolist(), "u": self.u.tolist(), "v": self.v.tolist(), "D": self.D,
                "H": self.H, "t0": self.t0, "t1": self.t1, "z_table": self.z_table, "rgb": list(self.rgb),
                "fit_rms_mm": self.fit_rms_mm}


def colour_name(rgb) -> str:
    import colorsys
    r, g, b = (np.asarray(rgb, float) / 255.0)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hd = 360 * h
    if 75 <= hd < 190:
        return "green"
    if 190 <= hd < 290:
        return "blue"
    return "other"


def find_books(frame: RGBDFrame, min_height: float = 0.08, cell: float = 0.004) -> List[Book]:
    pts, rgb = frame.points_base(stride=1)
    box = ((pts[:, 0] > ROI_X[0]) & (pts[:, 0] < ROI_X[1]) & (pts[:, 1] > ROI_Y[0]) & (pts[:, 1] < ROI_Y[1])
           & (pts[:, 2] < 0.5) & (pts[:, 2] > Z_TABLE_GUESS - 0.06))
    pts, rgb = pts[box], rgb[box]
    T = (frame.meta or {}).get("T_base_flange")
    if T is not None and len(pts):
        keep = ~robot_mask(pts, T, 0.01)
        pts, rgb = pts[keep], rgb[keep]
    plane = fit_table_plane(pts, Z_TABLE_GUESS, 0.06)
    if plane is None:
        return []
    hz = pts[:, 2] - np.c_[pts[:, :2], np.ones(len(pts))] @ plane
    tall = hz > min_height
    p, c, h = pts[tall], rgb[tall], hz[tall]
    if len(p) < 200:
        return []
    o = np.array([ROI_X[0], ROI_Y[0]])
    ij = np.floor((p[:, :2] - o) / cell).astype(int)
    shape = tuple(ij.max(0) + 2)
    cnt = np.zeros(shape, int)
    np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1)
    lab, n = _label8(cnt >= 2)
    pl = lab[ij[:, 0], ij[:, 1]]
    books = []
    for k in range(1, n + 1):
        sel = pl == k
        if sel.sum() < 300:
            continue
        hk = h[sel]
        top = float(np.percentile(hk, 98))
        up = hk > top - 0.03
        xy = p[sel][up, :2]
        if len(xy) < 100:
            continue
        b = fit_wedge(xy, c[sel][up], top, float(plane @ [*xy.mean(0), 1.0]))
        if b is not None:
            books.append(b)
    books.sort(key=lambda b: b.O[1], reverse=True)       # left (larger y) first
    return books


def fit_wedge(xy: np.ndarray, rgb: np.ndarray, H: float, z_table: float, nbins: int = 12) -> Optional[Book]:
    m = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - m).T))
    u = V[:, np.argmax(w)]
    v = np.array([-u[1], u[0]])
    s = (xy - m) @ u
    a = (xy - m) @ v
    s_lo, s_hi = np.percentile(s, [1, 99])
    edges = np.linspace(s_lo, s_hi, nbins + 1)
    S, Tk, C = [], [], []
    for i in range(nbins):
        q = (s >= edges[i]) & (s < edges[i + 1])
        if q.sum() < 15:
            continue
        lo, hi = np.percentile(a[q], [2, 98])
        S.append(0.5 * (edges[i] + edges[i + 1]))
        Tk.append(hi - lo)
        C.append(0.5 * (hi + lo))
    if len(S) < 4:
        return None
    S, Tk, C = map(np.asarray, (S, Tk, C))
    A = np.c_[S, np.ones(len(S))]
    kt, bt = np.linalg.lstsq(A, Tk, rcond=None)[0]
    kc, bc = np.linalg.lstsq(A, C, rcond=None)[0]
    rms = float(np.sqrt(np.mean((A @ [kt, bt] - Tk) ** 2)))
    if kt > 0:                                  # thicker toward +u: the spine is at s_hi, flip
        u, v = -u, -v
        s_lo, s_hi = -s_hi, -s_lo
        kt, kc = -kt, kc                        # t(s') with s' = -s; centre offset a' = -a: c'(s') = -(kc (-s') + bc)
        bc = -bc
    D = float(s_hi - s_lo)
    t0 = float(kt * s_lo + bt)
    t1 = float(kt * s_hi + bt)
    c0 = float(kc * s_lo + bc)
    O2 = m + s_lo * u + c0 * v
    # the axis is the centre line: tilt u by the centre line's slope
    ang = np.arctan(kc)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    u2 = R @ u
    v2 = np.array([-u2[1], u2[0]])
    col = tuple(int(x) for x in np.median(rgb, 0))
    return Book(colour_name(col), np.array([O2[0], O2[1], z_table]), np.array([u2[0], u2[1], 0.0]),
                np.array([v2[0], v2[1], 0.0]), D, H, max(t0, t1), min(t0, t1), z_table, xy, col, 1e3 * rms)


def side_gap(book: Book, other: Book, s, side: int) -> np.ndarray:
    """Free width (m) beside `book`'s face on `side` (+1: +v, -1: -v) at depths s, up to `other`'s top outline."""
    s = np.atleast_1d(np.asarray(s, float))
    out = np.full(len(s), np.inf)
    if other is None or other.top_xy is None:
        return out
    so, ao = book.to_book(np.c_[other.top_xy, np.zeros(len(other.top_xy))])
    for i, si in enumerate(s):
        near = np.abs(so - si) < 0.01
        if not near.any():
            continue
        face = side * 0.5 * book.thickness(si)
        d = side * ao[near] - side * face
        d = d[d > -0.02]
        if len(d):
            out[i] = float(np.percentile(d, 2))
    return out


def draw(frame: RGBDFrame, books: List[Book], grasps=None):
    """Overlay: the fitted wedge outline (top) per book, spine marked, grasp pads if given."""
    import cv2
    img = frame.rgb.copy()
    Ti = np.linalg.inv(frame.T_base_cam)

    def px(P):
        P = np.atleast_2d(P)
        uv = frame.intr.project(P @ Ti[:3, :3].T + Ti[:3, 3])
        return np.round(uv).astype(int)
    for b in books:
        col = (60, 230, 90) if b.color == "green" else (80, 140, 255) if b.color == "blue" else (230, 230, 230)
        for hh in (b.H, 0.0):
            poly = [b.to_base(0, b.t0 / 2, hh), b.to_base(b.D, b.t1 / 2, hh), b.to_base(b.D, -b.t1 / 2, hh),
                    b.to_base(0, -b.t0 / 2, hh)]
            cv2.polylines(img, [px(np.array(poly))], True, col, 2 if hh else 1, cv2.LINE_AA)
        a, c = px(b.to_base(0, b.t0 / 2, b.H))[0], px(b.to_base(0, -b.t0 / 2, b.H))[0]
        cv2.line(img, tuple(a), tuple(c), (255, 255, 0), 4, cv2.LINE_AA)
        q = px(b.to_base(0, 0, b.H))[0]
        cv2.putText(img, f"{b.color}: {1e3 * b.t0:.0f}->{1e3 * b.t1:.0f} mm", (q[0] - 60, q[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    for name, poly, col in (grasps or []):
        cv2.polylines(img, [px(np.asarray(poly))], True, col, 2, cv2.LINE_AA)
        q = px(np.asarray(poly).mean(0))[0]
        cv2.putText(img, name, (q[0] + 8, q[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    import cv2
    f = RGBDFrame.load(sys.argv[1])
    bs = find_books(f)
    for b in bs:
        print(b.summary())
    if len(bs) >= 2:
        g = next((b for b in bs if b.color == "green"), bs[-1])
        o = next(b for b in bs if b is not g)
        side = 1 if (o.O - g.O) @ g.v > 0 else -1
        ss = np.linspace(0.02, g.D - 0.02, 9)
        print("gap beside the green book toward the other (mm):", np.round(1e3 * side_gap(g, o, ss, side)).tolist())
    out = Path(sys.argv[1]).with_name("books_overlay.jpg")
    cv2.imwrite(str(out), draw(f, bs)[..., ::-1])
    print("->", out)


def spines_from_side(frame: RGBDFrame, u_xy, x_range=(0.30, 0.62), y_range=(-0.85, -0.50), z_range=(0.04, 0.24),
                     bin_m=0.002, D=0.27, t1_ratio=0.7) -> List[Book]:
    """Books seen spine-on from a horizontal look along u (the librarian's look): the nearest surface along u per
    lateral bin gives the spine faces as plateaus; each plateau -> spine plane, width (t0), centre, top height.
    D and t1 are not visible from here (defaults: D = 0.27 m, t1 = 0.7 t0)."""
    u = np.array([u_xy[0], u_xy[1], 0.0])
    u /= np.linalg.norm(u)
    v = np.cross([0.0, 0.0, 1.0], u)
    pts, rgb = frame.points_base(stride=1)
    T = (frame.meta or {}).get("T_base_flange")
    if T is not None and len(pts):
        keep = ~robot_mask(pts, T, 0.01)
        pts, rgb = pts[keep], rgb[keep]
    sel = ((pts[:, 0] > x_range[0]) & (pts[:, 0] < x_range[1]) & (pts[:, 1] > y_range[0]) & (pts[:, 1] < y_range[1]))
    pts, rgb = pts[sel], rgb[sel]
    plane = fit_table_plane(pts, Z_TABLE_GUESS, 0.06)
    zt = float(plane @ [pts[:, 0].mean(), pts[:, 1].mean(), 1.0]) if plane is not None else Z_TABLE_GUESS
    hz = pts[:, 2] - zt
    band = (hz > z_range[0]) & (hz < z_range[1])
    p, c = pts[band], rgb[band]
    a = p[:, :2] @ v[:2]
    d = p[:, :2] @ u[:2]
    edges = np.arange(a.min(), a.max() + bin_m, bin_m)
    k = np.digitize(a, edges)
    front = np.full(len(edges) + 1, np.nan)
    for i in np.unique(k):
        q = d[k == i]
        if len(q) >= 8:
            front[i] = np.percentile(q, 5)
    # plateaus: runs of bins whose front is within 12 mm of the run's median and nearer than the background
    books, i = [], 0
    n = len(front)
    while i < n:
        if not np.isfinite(front[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and np.isfinite(front[j + 1]) and abs(front[j + 1] - np.nanmedian(front[i:j + 1])) < 0.012:
            j += 1
        width = (j - i + 1) * bin_m
        if 0.03 <= width <= 0.10:
            a0, a1 = edges[max(0, i - 1)], edges[min(len(edges) - 1, j)]
            f = float(np.nanmedian(front[i:j + 1]))
            on = (a >= a0) & (a <= a1) & (np.abs(d - f) < 0.015)
            near = (np.abs(p[:, :2] @ v[:2] - 0.5 * (a0 + a1)) < 0.5 * (a1 - a0)) & (np.abs(d - f) < 0.02)
            allp = (np.abs(pts[:, :2] @ v[:2] - 0.5 * (a0 + a1)) < 0.5 * (a1 - a0)) & (np.abs(pts[:, :2] @ u[:2] - f) < 0.02)
            H = float(np.percentile(hz[allp], 99)) if allp.sum() > 50 else float("nan")
            col = tuple(int(x) for x in np.median(c[on], 0)) if on.any() else (0, 0, 0)
            ac = 0.5 * (a0 + a1)
            O = f * u + ac * v
            t0 = a1 - a0
            books.append(Book("?", np.array([O[0], O[1], zt]), u, v, D, H, t0, t1_ratio * t0, zt, None, col))
        i = j + 1
    # name them: the darker / greener one; colour from the hue, falling back to left = blue, right = green
    for b in books:
        b.color = colour_name(b.rgb)
    if len(books) == 2 and {b.color for b in books} != {"blue", "green"}:
        left, right = sorted(books, key=lambda b: -(b.O[:2] @ v[:2]))
        left.color, right.color = "blue", "green"
    return books
