#!/usr/bin/env python3
"""
Plot the trajectory map of a pose graph produced by genPoseGraphs.py.

Reads <name>.g2o (and, if present, <name>_gt.csv) and writes one PNG containing a single
map panel: the ground-truth trajectory colored by pose index, the dead-reckoned initial
guess (rigidly aligned to ground-truth pose 0), optionally an optimized solution, and
optionally the loop closures. Closures whose two poses share a position (spatial mode)
are drawn as orange dots sized by how many closures sit there; closures between
different positions (random mode) are drawn as thin orange lines.

Examples:
  python3 g2oVisual.py data/size/size5k.g2o
  python3 g2oVisual.py data/span/spanShort.g2o --out spanShort.png
  python3 g2oVisual.py data/random.g2o --no-map-loops
  python3 g2oVisual.py graph.g2o --optimized graph_optimized.g2o

Notes:
  * Random-mode closures link poses that need not be close in space, so drawing them as
    lines gives a dense tangle on large graphs. Use --no-map-loops for those graphs.
  * Closure positions are taken from the ground truth. Without a ground-truth file the
    drifted initial guess is used instead, and spatial closures will then no longer
    coincide, so they would be drawn as lines.
  * The initial guess and any optimized solution start at pose (0, 0, 0), while the ground
    truth starts at the grid center. Both are aligned by mapping their pose 0 onto
    ground-truth pose 0. This is a pose-0 alignment only, not a best-fit alignment.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def load_g2o(path):
    """Return (poses Nx3 array ordered by vertex id, edges Mx2 int array of (i, j))."""
    verts = {}
    edges = []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "VERTEX_SE2":
                verts[int(tok[1])] = (float(tok[2]), float(tok[3]), float(tok[4]))
            elif tok[0] == "EDGE_SE2":
                edges.append((int(tok[1]), int(tok[2])))
    if not verts:
        raise ValueError("no VERTEX_SE2 lines found in %s" % path)
    ids = sorted(verts)
    poses = np.array([verts[i] for i in ids], dtype=float)
    edge_arr = np.array(edges, dtype=int).reshape(-1, 2)
    return poses, edge_arr


def load_gt(path):
    """Return ground-truth poses as an Nx3 array (x, y, theta), ordered by id."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    data = np.atleast_2d(data)
    data = data[np.argsort(data[:, 0])]
    return data[:, 1:4]


def align_to_reference(poses, ref0):
    """Rigidly move a trajectory so its pose 0 coincides with ref0 = (x, y, theta).

    Returns the aligned Nx2 positions.
    """
    dth = ref0[2] - poses[0, 2]
    c, s = np.cos(dth), np.sin(dth)
    rot = np.array([[c, -s], [s, c]])
    rel = poses[:, :2] - poses[0, :2]
    return rel @ rot.T + np.asarray(ref0[:2])


def colored_line(ax, xy, cmap="viridis", lw=1.4, zorder=3):
    """Draw a polyline whose color runs with the point index. Returns the collection."""
    pts = xy.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap, linewidths=lw, zorder=zorder)
    lc.set_array(np.arange(len(segs)))
    ax.add_collection(lc)
    return lc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("g2o", help="path to the .g2o file")
    ap.add_argument("--gt", default=None,
                    help="ground-truth CSV (default: <g2o name>_gt.csv if it exists)")
    ap.add_argument("--optimized", default=None,
                    help="optional .g2o file holding optimized VERTEX_SE2 poses to overlay")
    ap.add_argument("--out", default=None, help="output PNG (default: <g2o name>_plot.png)")
    ap.add_argument("--no-map-loops", action="store_true",
                    help="do not draw loop-closure edges on the map")
    ap.add_argument("--max-loops-drawn", type=int, default=2000,
                    help="max loop edges drawn on the map; extras are randomly "
                         "subsampled (default 2000)")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    base = a.g2o[:-4] if a.g2o.endswith(".g2o") else a.g2o
    gt_path = a.gt if a.gt else base + "_gt.csv"
    out_path = a.out if a.out else base + "_plot.png"
    name = os.path.basename(base)

    init, edges = load_g2o(a.g2o)
    n = len(init)

    gt = None
    if os.path.exists(gt_path):
        gt = load_gt(gt_path)
        if len(gt) != n:
            print("warning: ground truth has %d poses but the g2o has %d; ignoring "
                  "ground truth" % (len(gt), n), file=sys.stderr)
            gt = None
    else:
        print("note: no ground-truth file at %s; plotting without it" % gt_path,
              file=sys.stderr)

    # Loop closures = edges that do not join consecutive poses.
    if len(edges) > 0:
        gap = edges[:, 1] - edges[:, 0]
        loops = edges[np.abs(gap) != 1]
    else:
        loops = np.zeros((0, 2), dtype=int)
    n_loops = len(loops)

    # Reference frame for the map: ground truth if available, else the initial guess.
    if gt is not None:
        ref_xy = gt[:, :2]
        init_xy = align_to_reference(init, gt[0])
    else:
        ref_xy = init[:, :2]
        init_xy = init[:, :2]

    opt_xy = None
    if a.optimized:
        opt, _ = load_g2o(a.optimized)
        if len(opt) != n:
            print("warning: optimized file has %d poses but the g2o has %d; ignoring it"
                  % (len(opt), n), file=sys.stderr)
        else:
            ref0 = gt[0] if gt is not None else init[0]
            opt_xy = align_to_reference(opt, ref0)

    fig, ax_map = plt.subplots(figsize=(8, 7))

    # ---------- Map ----------
    if gt is not None:
        ax_map.plot(init_xy[:, 0], init_xy[:, 1], color="0.55", lw=0.9, ls="--",
                    label="dead-reckoned initial guess", zorder=1)

    if n_loops > 0 and not a.no_map_loops:
        draw = loops
        if len(draw) > a.max_loops_drawn:
            rng = np.random.default_rng(0)
            draw = draw[rng.choice(len(draw), size=a.max_loops_drawn, replace=False)]
        p_from = ref_xy[draw[:, 0]]
        p_to = ref_xy[draw[:, 1]]
        same_spot = np.all(np.abs(p_from - p_to) < 1e-9, axis=1)

        # Closures whose two poses sit at the same position (spatial mode, same grid
        # cell) have zero length, so mark them with a dot. Dot size grows with the
        # number of closures at that position.
        if np.any(same_spot):
            cells, counts = np.unique(np.round(p_from[same_spot], 6), axis=0,
                                      return_counts=True)
            ax_map.scatter(cells[:, 0], cells[:, 1], s=30 + 25 * counts,
                           facecolors="tab:orange", edgecolors="black", linewidths=0.8,
                           zorder=6,
                           label="loop closures at revisited cell"
                            )

        # Closures between different positions (random mode) are drawn as lines.
        far = ~same_spot
        if np.any(far):
            segs = np.stack([p_from[far], p_to[far]], axis=1)
            lc_loops = LineCollection(segs, colors="tab:orange", linewidths=0.6,
                                      alpha=0.45, zorder=2)
            ax_map.add_collection(lc_loops)
            ax_map.plot([], [], color="tab:orange", lw=1.2,
                        label="loop closures between distant poses"
                        )

    lc_traj = colored_line(ax_map, ref_xy)
    ax_map.plot([], [], color="tab:blue", lw=1.6,
                label=("ground truth" if gt is not None
                       else "initial guess (color = pose index)"))

    if opt_xy is not None:
        ax_map.plot(opt_xy[:, 0], opt_xy[:, 1], color="tab:red", lw=1.0, alpha=0.9,
                    label="optimized", zorder=4)

    ax_map.scatter(ref_xy[0, 0], ref_xy[0, 1], c="green", s=50, marker="o", zorder=8,
                   label="start")
    ax_map.scatter(ref_xy[-1, 0], ref_xy[-1, 1], c="black", s=50, marker="s", zorder=8,
                   label="end")

    all_xy = [ref_xy, init_xy] + ([opt_xy] if opt_xy is not None else [])
    stacked = np.vstack(all_xy)
    pad = 0.05 * max(np.ptp(stacked[:, 0]), np.ptp(stacked[:, 1]), 1.0)
    ax_map.set_xlim(stacked[:, 0].min() - pad, stacked[:, 0].max() + pad)
    ax_map.set_ylim(stacked[:, 1].min() - pad, stacked[:, 1].max() + pad)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("x")
    ax_map.set_ylabel("y")
    ax_map.set_title("%s: %d poses, %d loop closures"
                     % (name, n, n_loops))
    ax_map.legend(loc="best", fontsize=8)
    lc_traj.set_clim(0, max(n - 2, 1))
    cbar = fig.colorbar(lc_traj, ax=ax_map, fraction=0.046, pad=0.02)
    cbar.set_label("pose index")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=a.dpi, bbox_inches="tight")
    print("wrote %s" % out_path)


if __name__ == "__main__":
    main()