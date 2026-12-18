#!/usr/bin/env python3
"""
Synthetic 2D (SE2) pose-graph generator for iSAM2 scaling studies.

Outputs (in --out-dir), for a graph named <name>:
  <name>.g2o       VERTEX_SE2 (dead-reckoned initial guess) + EDGE_SE2, edges sorted
                   by their later endpoint so they can be fed incrementally.
  <name>_gt.csv    ground truth: id,x,y,theta
  <name>_meta.json seed, parameters, realized closure rate and span statistics

Closure modes:
  spatial  closures link poses that revisit the same grid cell (M3500-like, realistic).
           Realized rate depends on how often the walk revisits cells, so check meta.json.
  random   closure from pose k to pose k - span, span ~ Uniform[min_span, max_span].
           Rate and span are controlled exactly, but the linked poses need not be
           physically close (fine for studying solver cost, less realistic).

Same seed + same arguments => identical output.

Example:
  python3 genPoseGraphs.py --num-poses 20000 --closure-rate 0.5 \
      --min-span 50 --max-span 2000 --seed 0 --out-dir data --name size20k --type size
  python3 genPoseGraphs.py --num-poses 20000 --closure-rate 0.5 \
      --min-span 4 --max-span 100 --seed 0 --out-dir data --name spanShort --type span
  python3 genPoseGraphs.py --num-poses 20000 --closure-rate 0.05 \
      --min-span 50 --max-span 2000 --seed 0 --out-dir data --name loop05 --type loop
"""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np


# ---------- SE2 helpers: pose = (x, y, theta) ----------
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def between(a, b):
    """Relative pose a^-1 * b."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2]))


def generate_trajectory(n, grid, p_turn, rng):
    """Random walk on an integer lattice, step length 1, 90-degree turns, kept in bounds."""
    x = y = grid // 2
    heading = 0  # multiples of 90 degrees
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    gt = []
    for _ in range(n):
        gt.append((float(x), float(y), wrap(heading * math.pi / 2)))
        for _attempt in range(8):  # choose a move that stays in bounds
            u = rng.random()
            h = heading
            if u < p_turn:
                h = (heading + 1) % 4
            elif u < 2 * p_turn:
                h = (heading - 1) % 4
            dx, dy = dirs[h]
            if 0 <= x + dx < grid and 0 <= y + dy < grid:
                heading, x, y = h, x + dx, y + dy
                break
        else:  # boxed in: turn around
            heading = (heading + 2) % 4
            dx, dy = dirs[heading]
            x, y = x + dx, y + dy
    return gt


def info_line(sigma_t, sigma_r):
    it, ir = 1.0 / sigma_t**2, 1.0 / sigma_r**2
    # g2o EDGE_SE2 order (row-major upper triangle): I11 I12 I13 I22 I23 I33
    return f"{it:.6f} 0 0 {it:.6f} 0 {ir:.6f}"


def noisy(meas, st, sr, rng):
    return (meas[0] + rng.normal(0, st), meas[1] + rng.normal(0, st),
            wrap(meas[2] + rng.normal(0, sr)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--num-poses", type=int, required=True)
    ap.add_argument("--closure-rate", type=float, default=0.1, help="target closures per pose")
    ap.add_argument("--closure-mode", choices=["spatial", "random"], default="spatial")
    ap.add_argument("--min-span", type=int, default=50, help="min index gap of a closure")
    ap.add_argument("--max-span", type=int, default=2000, help="max index gap of a closure")
    ap.add_argument("--grid-size", type=int, default=0,
                    help="lattice side length (default: ~sqrt(num_poses)/3, min 20)")
    ap.add_argument("--p-turn", type=float, default=0.15, help="prob. of each turn direction")
    ap.add_argument("--odom-sigma-t", type=float, default=0.05)
    ap.add_argument("--odom-sigma-r", type=float, default=0.02)
    ap.add_argument("--loop-sigma-t", type=float, default=0.05)
    ap.add_argument("--loop-sigma-r", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--name", default=None)
    ap.add_argument("--type", default=None)
    a = ap.parse_args()

    n = a.num_poses
    name = a.name or f"synth_{n}"
    setType = a.type
    out_dir = os.path.join(a.out_dir, setType) if setType else a.out_dir
    grid = a.grid_size or max(20, int(math.sqrt(n) / 3))
    rng = np.random.default_rng(a.seed)
    os.makedirs(out_dir, exist_ok=True)
    gt = generate_trajectory(n, grid, a.p_turn, rng)

    # --- odometry edges (noisy relative motion between consecutive GT poses) ---
    edges = []  # (i, j, meas, kind)
    for k in range(1, n):
        m = noisy(between(gt[k - 1], gt[k]), a.odom_sigma_t, a.odom_sigma_r, rng)
        edges.append((k - 1, k, m, "odom"))

    # --- loop closures: at most one per pose k, to an earlier pose j ---
    spans = []
    cells = defaultdict(list)
    for k in range(n):
        if a.closure_mode == "spatial":
            cell = (int(round(gt[k][0])), int(round(gt[k][1])))
            if k >= a.min_span and rng.random() < a.closure_rate:
                cand = [j for j in cells[cell] if a.min_span <= k - j <= a.max_span]
                if cand:
                    j = cand[int(rng.integers(len(cand)))]
                    m = noisy(between(gt[j], gt[k]), a.loop_sigma_t, a.loop_sigma_r, rng)
                    edges.append((j, k, m, "loop"))
                    spans.append(k - j)
            cells[cell].append(k)
        else:  # random
            if k >= a.min_span and rng.random() < a.closure_rate:
                span = int(rng.integers(a.min_span, min(a.max_span, k) + 1))
                j = k - span
                m = noisy(between(gt[j], gt[k]), a.loop_sigma_t, a.loop_sigma_r, rng)
                edges.append((j, k, m, "loop"))
                spans.append(span)

    # sort by later endpoint so the harness can feed pose k with its edges
    edges.sort(key=lambda e: (e[1], e[0]))

    # --- dead-reckoned initial guess from odometry only ---
    odom = {e[1]: e[2] for e in edges if e[3] == "odom"}
    init = [(0.0, 0.0, 0.0)]
    for k in range(1, n):
        init.append(compose(init[-1], odom[k]))

    # --- write files ---
    with open(os.path.join(out_dir, f"{name}.g2o"), "w") as f:
        for i, p in enumerate(init):
            f.write(f"VERTEX_SE2 {i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for i, j, m, kind in edges:
            st, sr = (a.odom_sigma_t, a.odom_sigma_r) if kind == "odom" else (a.loop_sigma_t, a.loop_sigma_r)
            f.write(f"EDGE_SE2 {i} {j} {m[0]:.6f} {m[1]:.6f} {m[2]:.6f} {info_line(st, sr)}\n")

    with open(os.path.join(out_dir, f"{name}_gt.csv"), "w") as f:
        f.write("id,x,y,theta\n")
        for i, p in enumerate(gt):
            f.write(f"{i},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}\n")

    sp = np.array(spans) if spans else np.array([0])
    meta = {
        "name": name, "seed": a.seed, "num_poses": n, "grid_size": grid,
        "type": setType,
        "closure_mode": a.closure_mode, "target_closure_rate": a.closure_rate,
        "num_loop_closures": len(spans),
        "realized_closure_rate": len(spans) / n,
        "min_span_arg": a.min_span, "max_span_arg": a.max_span,
        "span_min": int(sp.min()), "span_median": float(np.median(sp)),
        "span_p95": float(np.percentile(sp, 95)), "span_max": int(sp.max()),
        "odom_sigma": [a.odom_sigma_t, a.odom_sigma_r],
        "loop_sigma": [a.loop_sigma_t, a.loop_sigma_r],
    }
    with open(os.path.join(out_dir, f"{name}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()