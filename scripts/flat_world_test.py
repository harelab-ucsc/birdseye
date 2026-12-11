#!/usr/bin/env python3
"""
Flat-world reprojection error vs. terrain slope -- publication figure.

Produces one 3-panel figure (1 m / 10 m / 20 m altitude) per image axis
(index 0 and 1), saved as a 600-dpi PNG and a vector PDF.

Same computation as the original script (Monte-Carlo pixel draws ->
ground points -> sloped-terrain height offset -> reprojection error ->
binned mean on a 45 x 45 grid), with these changes for print:

  * all three altitudes in a single figure at final print size (17 cm wide)
    with a shared y-axis, so the font sizes are what the reader sees
    (8-9 pt) instead of 20 pt text shrunk to ~5 pt;
  * 600 dpi PNG (4000+ px wide) plus a vector PDF with embedded fonts;
  * the same round contour levels in every panel (1, 3, 10, 30, 100 px)
    instead of per-panel geomspace values (110.2, 45.9, ...), so panels
    can be compared directly;
  * contour labels are placed by a collision check: every label keeps a
    minimum clearance from all other contour lines, other labels and the
    axes frame, and never leaves a short stub that reads as a minus sign;
  * geometry is vectorized (identical results, ~100x faster), so the default
    number of draws is raised to reduce Monte-Carlo noise, with a fixed seed.

Usage:
    python flat_world_test.py                      # defaults below
    python flat_world_test.py --outdir figs --draws 10000
    python flat_world_test.py --levels 0.1,0.3,1,3,10,30,100
        (sub-pixel levels have no room for inline labels near the optical
         centre; they get leader-line callouts instead)
"""
import argparse
import os

import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.ticker import MultipleLocator
from scipy.stats import binned_statistic_2d


# --------------------------------------------------------------------------
# Experiment settings (unchanged from the original script unless noted)
# --------------------------------------------------------------------------
ALTITUDES = [1.0, 10.0, 20.0]
THETAS = np.linspace(0, 45, 91)
NUM_DRAWS = 100_000          # original: 10_000 (vectorized now, so cheap)
N_THETA_BINS = 45
N_RADIUS_BINS = 45
SEED = 0
INDICES = [0, 1]             # 0: ground x-axis, 1: ground y-axis

# --------------------------------------------------------------------------
# Figure settings
# --------------------------------------------------------------------------
LEVELS = [1, 3, 10, 30, 100]  # contour levels [px], identical in every panel
FIG_WIDTH_IN = 6.7            # ~17 cm, full page width
FIG_HEIGHT_IN = 2.75
SAVE_DPI = 600
LABEL_FONTSIZE = 8            # contour labels [pt]
X_LABEL = "Terrain Average Slope [deg]"
Y_LABEL = "Distance from Center [m/m]"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "pdf.fonttype": 42,       # embed TrueType fonts (editable text in PDF)
    "ps.fonttype": 42,
})

# Axis permutation used by the original projection code
P_CAM = np.array([[0, -1, 0, 0],
                  [-1, 0, 0, 0],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=float)


# --------------------------------------------------------------------------
# Camera model / geometry (vectorized versions of the original functions)
# --------------------------------------------------------------------------
def calibUptake(sensors_yaml, sensor):
    print(f"Reading sensor parameters YAML file: {sensors_yaml}...")
    with open(sensors_yaml, "r") as f:
        data = yaml.safe_load(f)[sensor]
    res = np.array(data["resolution"], dtype=float)
    fx, fy, cx, cy = data["intrinsics"]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    dist = data["distortion_coeffs"]
    extr = np.asarray(data["T_cam_imu"], dtype=float).reshape(4, 4)
    return res, K, dist, extr


def ned_to_enu_se3(pose_ned):
    R_ned_to_enu = np.array([[0, 1, 0],
                             [1, 0, 0],
                             [0, 0, -1]])
    T_ned_to_enu = np.eye(4)
    T_ned_to_enu[:3, :3] = R_ned_to_enu
    return T_ned_to_enu @ pose_ned @ T_ned_to_enu.T


def _3Dto2D(points3d, K, T_WC):
    """(N,3) world points -> (N,2) pixel coordinates."""
    pts_h = np.column_stack((points3d, np.ones(len(points3d))))
    cam = P_CAM @ np.linalg.solve(T_WC, pts_h.T)
    proj = K @ cam[:3]
    return (proj[:2] / proj[2]).T


def _2Dto3D(pixels, K, T_WC, h):
    """(N,2) pixels -> (N,4) homogeneous ground points (same math as original)."""
    n = len(pixels)
    rays = np.linalg.solve(K, np.column_stack((pixels, np.ones(n))).T)
    rays = P_CAM @ np.vstack((rays, np.ones((1, n))))
    vec = T_WC @ rays - T_WC[:, [3]]
    unit = vec / np.linalg.norm(vec, axis=0, keepdims=True)
    corr = h / unit[2]
    return (T_WC[:, [3]] - corr * unit).T


def compute_dh(points, theta, index):
    return points[:, index] * np.tan(np.deg2rad(theta))


def error_grid(index, h, res, K, T_IC, rng, num_draws):
    """Binned mean reprojection error on a (theta, radius) grid."""
    T_WI = np.eye(4)
    T_WI[2, 3] = h                              # drone h m above origin, ENU
    T_WC = T_WI @ T_IC

    theta_all, radius_all, error_all = [], [], []
    for th in THETAS:
        uv = rng.uniform([0.0, 0.0], res, size=(num_draws, 2))
        xy = _2Dto3D(uv, K, T_WC, h)[:, :2] / h   # normalized ground coords
        dh = compute_dh(xy, th, index) * h
        flat = np.column_stack((xy * h, np.zeros(num_draws)))
        sloped = np.column_stack((xy * h, dh))
        err = np.linalg.norm(_3Dto2D(flat, K, T_WC) - _3Dto2D(sloped, K, T_WC), axis=1)
        theta_all.append(np.full(num_draws, th))
        radius_all.append(xy[:, index])
        error_all.append(err)

    stat, t_edges, r_edges, _ = binned_statistic_2d(
        np.concatenate(theta_all), np.concatenate(radius_all), np.concatenate(error_all),
        statistic="mean", bins=[N_THETA_BINS, N_RADIUS_BINS])
    t_c = 0.5 * (t_edges[:-1] + t_edges[1:])
    r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
    return t_c, r_c, stat


# --------------------------------------------------------------------------
# Collision-aware contour labelling
# --------------------------------------------------------------------------
def _resample(p, step):
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] <= step:
        return p, d
    s = np.arange(0.0, d[-1] + 1e-9, step)
    return np.column_stack((np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1]))), s


def _box_clearance(c, u, hw, hh, pts):
    """Distance from an oriented box to a point cloud; -1 if a point is inside."""
    if len(pts) == 0:
        return np.inf
    n = np.array([-u[1], u[0]])
    rel = pts - c
    a = np.abs(rel @ u) - hw
    b = np.abs(rel @ n) - hh
    if np.any((a < 0) & (b < 0)):
        return -1.0
    return float(np.hypot(np.clip(a, 0, None), np.clip(b, 0, None)).min())


def _box_outline(c, u, hw, hh, step=0.5):
    n = np.array([-u[1], u[0]])
    corners = [c - u * hw - n * hh, c + u * hw - n * hh, c + u * hw + n * hh, c - u * hw + n * hh]
    out = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        m = max(int(np.hypot(*(b - a)) / step), 2)
        out.append(a + np.linspace(0, 1, m)[:, None] * (b - a))
    return np.vstack(out)


def _count_crossings(p0, p1, seg_a, seg_b):
    if len(seg_a) == 0:
        return 0
    d, e, w = p1 - p0, seg_b - seg_a, seg_a - p0
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
    s = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
    return int(np.sum(ok & (t > 0) & (t < 1) & (s >= 0) & (s <= 1)))


class ContourLabeler:
    """Place contour labels so they never touch other lines, labels or the frame.

    All distances are in points at final print size.
      min_clear  : minimum gap between a label box and any other line/label
      min_stub   : minimum length of line left on either side of a label
      target_x   : preferred horizontal position (axes fraction), keeps
                   labels in a tidy band across panels
    Levels that have no room for an inline label get a horizontal callout
    with a thin leader line, placed to cross as few other lines as possible.
    """

    def __init__(self, ax, cs, fmt, fontsize, pad=1.2, min_clear=2.0, cap=4.0,
                 target_x=0.62, x_weight=6.0, min_stub=10.0, step=0.5):
        self.ax, self.cs, self.fmt, self.fs = ax, cs, fmt, fontsize
        self.pad, self.min_clear, self.cap = pad, min_clear, cap
        self.target_x, self.x_weight, self.min_stub = target_x, x_weight, min_stub
        ax.figure.canvas.draw()                      # freeze layout/transforms
        self.k = 72.0 / ax.figure.dpi                # display px -> pt
        self.x0, self.y0, self.x1, self.y1 = np.array(ax.bbox.extents) * self.k
        self.font = FontProperties(size=fontsize)
        self.branches = []
        for lev, segs in zip(cs.levels, cs.allsegs):
            for s in segs:
                if len(s) >= 2:
                    p, arc = _resample(ax.transData.transform(s) * self.k, step)
                    self.branches.append(dict(level=lev, pt=p, arc=arc))
        self.placed = []                             # outlines of labels/leaders

    def _size(self, level):
        ext = TextPath((0, 0), self.fmt(level), prop=self.font).get_extents()
        return ext.width / 2 + self.pad, 0.73 * self.fs / 2 + self.pad

    def _obstacles(self, exclude=None):
        pts = [b["pt"] for i, b in enumerate(self.branches) if i != exclude] + self.placed
        return np.vstack(pts) if pts else np.empty((0, 2))

    def _edge_clear(self, c, u, hw, hh):
        n = np.array([-u[1], u[0]])
        cor = np.array([c + sx * u * hw + sy * n * hh for sx in (-1, 1) for sy in (-1, 1)])
        return min(cor[:, 0].min() - self.x0, self.x1 - cor[:, 0].max(),
                   cor[:, 1].min() - self.y0, self.y1 - cor[:, 1].max())

    def _best_inline(self, bi):
        b = self.branches[bi]
        hw, hh = self._size(b["level"])
        p, arc = b["pt"], b["arc"]
        if arc[-1] < 2 * (hw + self.min_stub):
            return None
        others = self._obstacles(exclude=bi)
        best = None
        for i in range(len(p)):
            if arc[i] < hw + self.min_stub or arc[i] > arc[-1] - hw - self.min_stub:
                continue
            j0 = np.searchsorted(arc, arc[i] - hw)
            j1 = min(np.searchsorted(arc, arc[i] + hw), len(p) - 1)
            chord = p[j1] - p[j0]
            if not np.any(chord):
                continue
            u = chord / np.hypot(*chord)
            n = np.array([-u[1], u[0]])
            if np.abs((p[j0:j1 + 1] - p[i]) @ n).max() > 0.35 * hh:   # on a bend
                continue
            # own line counts as an obstacle only where it curls back
            near = (arc > arc[i] - hw - 8.0) & (arc < arc[i] + hw + 8.0)
            obs = np.vstack((others, p[~near]))
            clear = min(_box_clearance(p[i], u, hw, hh, obs), self._edge_clear(p[i], u, hw, hh))
            if clear < self.min_clear:
                continue
            xf = (p[i][0] - self.x0) / (self.x1 - self.x0)
            score = min(clear, self.cap) - self.x_weight * abs(xf - self.target_x)
            if best is None or score > best[0]:
                best = (score, p[i].copy(), u, hw, hh, clear)
        return best

    def place(self):
        report, manual, done = [], [], set()
        first = {bi: self._best_inline(bi) for bi in range(len(self.branches))}
        # hardest branches (least room) first; easier ones adapt around them
        order = sorted((bi for bi in first if first[bi] is not None), key=lambda bi: first[bi][5])
        for bi in order:
            res = self._best_inline(bi)
            if res is None:
                continue
            _, c, u, hw, hh, clear = res
            manual.append(self.ax.transData.inverted().transform(c / self.k))
            self.placed.append(_box_outline(c, u, hw, hh))
            done.add(self.branches[bi]["level"])
            report.append((float(self.branches[bi]["level"]), "inline", round(clear, 1)))
        if manual:
            self.cs.clabel(fmt={lv: self.fmt(lv) for lv in self.cs.levels}, fontsize=self.fs,
                           inline=True, inline_spacing=self.pad / self.k, manual=manual)
        for lv in self.cs.levels:
            if lv not in done and any(b["level"] == lv for b in self.branches):
                report.append((float(lv), "callout", self._callout(lv)))
        return report

    def _callout(self, level, grid=2.0, cross_weight=40.0, max_len=70.0):
        hw, hh = self._size(level)
        u = np.array([1.0, 0.0])
        obs = self._obstacles()
        anchors = np.vstack([_resample(b["pt"], 3.0)[0] for b in self.branches if b["level"] == level])
        seg_a, seg_b = [], []
        for b in self.branches:
            if b["level"] != level:
                q = _resample(b["pt"], 2.0)[0]
                seg_a.append(q[:-1]); seg_b.append(q[1:])
        seg_a = np.vstack(seg_a) if seg_a else np.empty((0, 2))
        seg_b = np.vstack(seg_b) if seg_b else np.empty((0, 2))
        best = None
        for x in np.arange(self.x0 + hw + 2, self.x1 - hw - 2, grid):
            for y in np.arange(self.y0 + hh + 2, self.y1 - hh - 2, grid):
                c = np.array([x, y])
                d = np.hypot(*(anchors - c).T)
                if d.min() > max_len or _box_clearance(c, u, hw, hh, obs) < self.min_clear + 1:
                    continue
                for ai in np.argsort(d)[:12]:
                    a = anchors[ai]
                    v = a - c
                    t = min(hw / max(abs(v[0]), 1e-9), hh / max(abs(v[1]), 1e-9), 1.0)
                    start = c + v * t
                    length = np.hypot(*(a - start))
                    if length < 4.0:
                        continue
                    cost = cross_weight * _count_crossings(start, a, seg_a, seg_b) + length
                    if best is None or cost < best[0]:
                        best = (cost, c, start, a)
        if best is None:
            return None
        _, c, start, a = best
        inv = self.ax.transData.inverted()
        self.ax.annotate(self.fmt(level), xy=inv.transform(a / self.k), xytext=inv.transform(c / self.k),
                         fontsize=self.fs, ha="center", va="center", zorder=4,
                         arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35", shrinkA=0, shrinkB=0),
                         bbox=dict(boxstyle="square,pad=0.1", fc="none", ec="none"))
        self.placed.append(_box_outline(c, u, hw, hh))
        m = max(int(np.hypot(*(a - start)) / 0.5), 2)
        self.placed.append(start + np.linspace(0, 1, m)[:, None] * (a - start))
        return f"leader {np.hypot(*(a - start)):.0f} pt"


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def fmt_level(v):
    return f"{v:g}"


def make_figure(grids, levels):
    """grids: list of (altitude, theta_centers, radius_centers, stat)."""
    # Share the y-axis only if every panel covers (almost) the same radius range;
    # otherwise a shared axis would leave large empty bands in some panels.
    lo = [g[2][0] for g in grids]
    hi = [g[2][-1] for g in grids]
    span = max(hi) - min(lo)
    share = max(max(lo) - min(lo), max(hi) - min(hi)) < 0.05 * span

    fig, axs = plt.subplots(1, len(grids), figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
                            sharey=share, dpi=300)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.165, top=0.91,
                        wspace=0.07 if share else 0.22)

    contour_sets = []
    for ax, (h, t_c, r_c, stat), tag in zip(axs, grids, "abcdefgh"):
        Theta, Radius = np.meshgrid(t_c, r_c, indexing="ij")
        cs = ax.contour(Theta, Radius, stat, levels=levels, colors="black", linewidths=0.7)
        contour_sets.append(cs)
        ax.set_title(f"({tag}) {h:g} m", pad=4)
        ax.set_xlim(t_c[0], t_c[-1])
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_minor_locator(MultipleLocator(0.05))
        ax.tick_params(which="minor", length=1.8, width=0.5)
    axs[0].set_ylabel(Y_LABEL)
    fig.supxlabel(X_LABEL, fontsize=plt.rcParams["axes.labelsize"], y=0.015)

    for ax, cs in zip(axs, contour_sets):
        report = ContourLabeler(ax, cs, fmt_level, LABEL_FONTSIZE).place()
        print("        labels:", ", ".join(f"{lv:g} ({kind})" for lv, kind, _ in report))
    return fig


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", default=os.path.join(here, "../config/birdsEyeSensorParams.yaml"))
    ap.add_argument("--sensor", default="cam0")
    ap.add_argument("--outdir", default="/home/mwmaster/catch")
    ap.add_argument("--draws", type=int, default=NUM_DRAWS, help="pixel draws per slope angle")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--levels", default=",".join(f"{v:g}" for v in LEVELS),
                    help="comma-separated contour levels in px")
    ap.add_argument("--show", action="store_true", help="also open the figures in a window")
    args = ap.parse_args()

    levels = sorted(float(v) for v in args.levels.split(","))
    os.makedirs(args.outdir, exist_ok=True)

    res, K, dist, T_cam_imu = calibUptake(args.yaml, args.sensor)
    T_IC = ned_to_enu_se3(T_cam_imu)
    rng = np.random.default_rng(args.seed)

    for index in INDICES:
        print(f"Index: {index}")
        grids = []
        for h in ALTITUDES:
            print(f"    Altitude = {h:g} m")
            grids.append((h, *error_grid(index, h, res, K, T_IC, rng, args.draws)))
        fig = make_figure(grids, levels)
        base = os.path.join(args.outdir, f"flatworld_{index}_contour")
        fig.savefig(base + ".png", dpi=SAVE_DPI)
        fig.savefig(base + ".pdf")
        print(f"    saved {base}.png ({SAVE_DPI} dpi) and {base}.pdf")
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
