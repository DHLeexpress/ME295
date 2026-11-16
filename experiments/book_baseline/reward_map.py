"""Grasp reward map for a heavy wedge-shaped book (a ring binder standing on its bottom edge, spine toward the robot)
held by the 2F-140 with the blade v1 fingers and no skin (rigid flat pads). Simplest formulation:

  1. Free-body diagram of the lifted book, quasi-static, in the cover plane (s along the depth from the spine, h up):
       weight m g at the centre of mass (s_m, h_m); at each pad a normal force F, a friction force f and a friction
       torque tau about the jaw axis.
  2. Wedge: a rigid flat pad on a tapered cover touches only the thickest part under it, i.e. a vertical line at the
     pad's spine-side edge, s_c = max(0, s_pad - w/2), of length L (the pad's vertical overlap with the cover). The
     cover is tilted by alpha = atan((t0 - t1) / 2D), so the squeeze also pushes the book toward its spine with
     F sin(alpha) per pad.
  3. Equilibrium per pad: f = sqrt((m g / 2)^2 + (F sin alpha)^2),  tau = m g (s_m - s_c) / 2.
  4. Friction limit of a line contact (uniform pressure): force mu F, torque mu F L / 4, combined with the elliptic
     limit surface   rho = sqrt((f / mu F)^2 + (tau / (mu F L / 4))^2).   rho <= 1: the book is held.
  5. If not: f > mu F alone -> it slides out (drop). Otherwise it rotates about the jaw axis. With the centre of mass
     below the contact it swings toward hanging and sticks again where the lever has shrunk to what friction can
     carry (held, but tilted by theta). With the centre of mass above the contact (a grasp low on the book), the lever
     first GROWS as it rotates: it topples.
       reward  1 held level  |  0.5 (1 - theta / 90 deg) held but swung by theta  |  0 slides out or topples
  6. Randomized smoothing (as in Pang, Suh, Yang & Tedrake 2023, but on this one-step model): the raw reward is a
     step function of the grasp (stick / slip / topple are separate contact modes); averaging it over the things we do
     not know (mass, friction, centre of mass, grasp position error from the hand-eye calibration, actual grip force)
     gives a smooth map whose maximum is the robust grasp.

Two ways in for the blade fingers:
  top   from above, jaw across the covers: pad 51 mm along s, 71 mm down the cover (overlap L <= 60 mm: above the pad
        the blade's mounting block stands 8 mm proud and would hit the cover's top edge)
  side  horizontally from the spine (the librarian's way): pad 51 mm tall, 71 mm along s. The wedge pins the contact
        at the spine (s_c = 0) however deep the blades go: deeper, the mounting blocks meet the thick spine first.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

G = 9.81
PAD_ACROSS, PAD_ALONG = 0.051, 0.071        # blade v1 pad (the PDMS pocket's footprint), m
TOP_OVERLAP_MAX = 0.060


@dataclass
class BookModel:
    D: float = 0.27        # depth, spine -> fore-edge (m)
    H: float = 0.29        # height (m)
    t0: float = 0.063      # thickness at the spine
    t1: float = 0.045      # thickness at the fore-edge
    m: float = 1.75        # kg (prior centre; the wrist F/T measures it once lifted)
    mu: float = 0.35       # printed blade vs binder vinyl (prior centre)

    @staticmethod
    def default() -> "BookModel":
        return BookModel()

    @property
    def alpha(self) -> float:
        return float(np.arctan((self.t0 - self.t1) / (2 * self.D)))

    @property
    def com(self):
        """Uniform wedge: centroid along s is pulled toward the thick spine."""
        s = self.D * (self.t0 + 2 * self.t1) / (3 * (self.t0 + self.t1))
        return float(s), 0.5 * self.H

    def thickness(self, s):
        return self.t0 + (self.t1 - self.t0) * np.clip(np.asarray(s, float) / self.D, 0, 1)


@dataclass
class Grasp:
    approach: str          # "top" | "side"
    s: float               # pad centre along the depth from the spine (m); side: the pad's far end = insertion depth
    h: float               # pad centre height above the table (m)
    F: float = 100.0       # grip force per finger (N)

    def contact(self, book: BookModel):
        """(s_c, h_lo, h_hi): the vertical contact line on the cover."""
        if self.approach == "top":
            s_c = max(0.0, self.s - PAD_ACROSS / 2)
            h_lo, h_hi = self.h - PAD_ALONG / 2, self.h + PAD_ALONG / 2
        else:
            s_c = 0.0
            h_lo, h_hi = self.h - PAD_ACROSS / 2, self.h + PAD_ACROSS / 2
        return s_c, max(0.0, h_lo), min(book.H, h_hi)


def outcome(book: BookModel, g: Grasp, s_m=None, h_m=None):
    """Quasi-static FBD -> (reward, mode, details)."""
    s0, h0 = book.com
    s_m = s0 if s_m is None else s_m
    h_m = h0 if h_m is None else h_m
    s_c, h_lo, h_hi = g.contact(book)
    L = h_hi - h_lo
    if L < 0.005 or s_c >= book.D:
        return 0.0, "no contact", {}
    h_k = 0.5 * (h_lo + h_hi)
    W = book.m * G
    f = np.hypot(W / 2, g.F * np.sin(book.alpha))
    tau = W * (s_m - s_c) / 2
    f_cap, t_cap = book.mu * g.F, book.mu * g.F * L / 4
    rho = float(np.hypot(f / f_cap, tau / t_cap))
    d = {"rho": rho, "lever_m": float(s_m - s_c), "contact_s": s_c, "contact_h": h_k, "L": L,
         "f_ratio": float(f / f_cap), "tau_ratio": float(abs(tau) / t_cap)}
    if rho <= 1.0:
        return 1.0, "hold", d
    if f > f_cap:
        return 0.0, "slide out", d
    if h_m >= h_k:                                   # centre of mass above the contact: the lever grows -> topple
        return 0.0, "topple", d
    lever_ok = 2 * t_cap * np.sqrt(1 - (f / f_cap) ** 2) / W     # what friction carries after re-sticking
    r = np.hypot(s_m - s_c, h_k - h_m)
    psi0 = np.arctan2(abs(s_m - s_c), h_k - h_m)
    psi1 = np.arcsin(min(1.0, lever_ok / r))
    theta = float(np.degrees(max(0.0, psi0 - psi1)))
    d["swing_deg"] = theta
    return 0.5 * max(0.0, 1 - theta / 90.0), "swing", d


@dataclass
class Uncertainty:
    m_range: tuple = (1.0, 2.5)        # kg (heavy binder; replaced by the F/T measurement +-10 % once known)
    mu_range: tuple = (0.25, 0.45)
    com_sd: tuple = (0.015, 0.02)      # paper not centred (s, h), m
    pos_sd: float = 0.006              # hand-eye calibration: 6.1 mm
    F_range: tuple = (0.85, 1.05)      # actual / commanded grip force


def smoothed(book: BookModel, g: Grasp, unc: Uncertainty = Uncertainty(), samples: int = 256, seed: int = 0):
    rng = np.random.default_rng(seed)
    s0, h0 = book.com
    R = np.empty(samples)
    for k in range(samples):
        b = replace(book, m=rng.uniform(*unc.m_range), mu=rng.uniform(*unc.mu_range))
        gk = replace(g, s=g.s + rng.normal(0, unc.pos_sd), h=g.h + rng.normal(0, unc.pos_sd),
                     F=g.F * rng.uniform(*unc.F_range))
        R[k] = outcome(b, gk, s0 + rng.normal(0, unc.com_sd[0]), h0 + rng.normal(0, unc.com_sd[1]))[0]
    return float(R.mean())


def reward_map(book: BookModel, F: float = 100.0, samples: int = 128, unc: Uncertainty = Uncertainty(),
               ns: int = 28, nh: int = 24, h_min: float = 0.135):
    """Raw (nominal parameters) and smoothed maps for both approaches.
    top:  grid over the pad centre s (0..D) and the overlap L (10..60 mm)  -> h = H - L + PAD_ALONG / 2
    side: grid over the pad centre height h (h_min..H - pad/2); s does not matter (contact pinned at the spine).
          h_min 0.135: with the camera up, the gripper + ZED envelope reaches 93 mm below the tool axis; + 10 mm table
          margin + 10 mm clearance + the 6.5 mm board."""
    s_grid = np.linspace(0.0, book.D, ns)
    L_grid = np.linspace(0.010, TOP_OVERLAP_MAX, 6)
    top_raw = np.zeros((len(L_grid), ns))
    top_s = np.zeros_like(top_raw)
    for i, L in enumerate(L_grid):
        h = book.H - L + PAD_ALONG / 2
        for j, s in enumerate(s_grid):
            g = Grasp("top", s, h, F)
            top_raw[i, j] = outcome(book, g)[0]
            top_s[i, j] = smoothed(book, g, unc, samples, seed=i * 1000 + j)
    h_grid = np.linspace(h_min, book.H - PAD_ACROSS / 2, nh)
    side_raw = np.array([outcome(book, Grasp("side", PAD_ALONG, h, F))[0] for h in h_grid])
    side_s = np.array([smoothed(book, Grasp("side", PAD_ALONG, h, F), unc, samples, seed=7 + k)
                       for k, h in enumerate(h_grid)])
    return {"s": s_grid, "L": L_grid, "top_raw": top_raw, "top": top_s, "h": h_grid, "side_raw": side_raw,
            "side": side_s, "F": F}


def choose(book: BookModel, maps, gap_ok=None):
    """Success: the best smoothed top grasp at the deepest overlap (gap_ok(s) -> bool: does the blade fit beside the
    book there). Failure: the side grasp lowest on the spine (the user's 'grab the bottom of it')."""
    i = len(maps["L"]) - 1
    order = np.argsort(-maps["top"][i])
    j = next((j for j in order if gap_ok is None or gap_ok(maps["s"][j])), order[0])
    L = maps["L"][i]
    good = Grasp("top", float(maps["s"][j]), float(book.H - L + PAD_ALONG / 2), maps["F"])
    bad = Grasp("side", PAD_ALONG, float(maps["h"][0]), maps["F"])
    return good, bad


def describe(book: BookModel, g: Grasp, unc: Uncertainty = Uncertainty()):
    r, mode, d = outcome(book, g)
    return {"grasp": asdict(g), "nominal_reward": r, "mode": mode, "fbd": d,
            "smoothed_reward": smoothed(book, g, unc, 512)}


def save(path: Path, book, maps, good, bad, unc=Uncertainty()):
    out = {"book": asdict(book), "alpha_deg": float(np.degrees(book.alpha)), "com": book.com,
           "uncertainty": asdict(unc), "success": describe(book, good, unc), "failure": describe(book, bad, unc),
           "maps": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in maps.items()}}
    Path(path).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    b = BookModel.default()
    mp = reward_map(b)
    good, bad = choose(b, mp)
    for name, g in (("success", good), ("failure", bad)):
        print(name, json.dumps(describe(b, g), indent=1))


# ----------------------------------------------------------------------------------------------- the librarian's pull
# Pulling the book out along the table (as from a shelf): the table carries the weight; the pads carry the table's
# friction mu_t m g, which acts at the bottom edge, h_k below the contact centre -> torque mu_t m g h_k about the jaw
# axis. Here a LOW grasp is the good one: the opposite of lifting.
def outcome_pull(book: BookModel, g: Grasp, mu_t: float = 0.35):
    s_c, h_lo, h_hi = g.contact(book)
    L = h_hi - h_lo
    if L < 0.005:
        return 0.0, "no contact", {}
    h_k = 0.5 * (h_lo + h_hi)
    W = book.m * G
    f = np.hypot(mu_t * W / 2, g.F * np.sin(book.alpha))
    tau = mu_t * W * h_k / 2
    rho = float(np.hypot(f / (book.mu * g.F), tau / (book.mu * g.F * L / 4)))
    d = {"rho": rho, "lever_m": h_k, "tau_ratio": float(tau / (book.mu * g.F * L / 4)), "f_ratio": float(f / (book.mu * g.F))}
    return (1.0, "pulled straight", d) if rho <= 1 else (0.0, "pivots in the grip", d)


def pull_map(book: BookModel, F: float = 125.0, samples: int = 256, nh: int = 24, h_min: float = 0.135,
             mu_t_range=(0.25, 0.5), m_rel=0.1, unc: Uncertainty = Uncertainty(), seed: int = 0):
    rng = np.random.default_rng(seed)
    hs = np.linspace(h_min, book.H - PAD_ACROSS / 2, nh)
    raw = np.array([outcome_pull(book, Grasp("side", PAD_ALONG, h, F))[0] for h in hs])
    sm = []
    for h in hs:
        R = []
        for _ in range(samples):
            b = replace(book, m=book.m * rng.uniform(1 - m_rel, 1 + m_rel), mu=rng.uniform(*unc.mu_range))
            gk = Grasp("side", PAD_ALONG, h + rng.normal(0, unc.pos_sd), F * rng.uniform(*unc.F_range))
            R.append(outcome_pull(b, gk, rng.uniform(*mu_t_range))[0])
        sm.append(float(np.mean(R)))
    return {"h": hs, "pull_raw": raw, "pull": np.array(sm), "F": F}
