#!/usr/bin/env python3
"""
Work done by iSAM2 per update: re-elimination, relinearization, clique size and fill-in.

Usage:
    python3 plotIsamWork.py --data-dir data/loop --out-dir plots/loop/work
    python3 plotIsamWork.py --data-dir data/span --out-dir plots/span/work
    python3 plotIsamWork.py --data-dir data/size --out-dir plots/size/work
    python3 plotIsamWork.py --data-dir data/validation --out-dir plots/validation/work

Reads, per run  <condition>_s<seed>_...  in --data-dir (the "_s<seed>" part is optional, so
a single unseeded run such as input_M3500_g2o_isam_latency.csv also works; it is treated
as seed 0):
    _isam_latency.csv   per-update latency plus relinearized / reeliminated / cliques
    _isam_tree.csv      Bayes-tree snapshots (from isam2Latency.py --tree-every)
    _meta.json          generator meta (for the realized closure rate)
Missing files are skipped. Runs that stopped early are skipped unless --include-partial.

Figures (<folder>_work_<NN>_<name>.png/.pdf):
  01_reelimination    variables re-eliminated per update vs pose (loop-closure median and
                      P95, odometry-only median)
  02_relinearization  fraction of updates that relinearize; variables relinearized per
                      relinearizing update; latency of updates with vs without relinearization
  03_tree             clique size and fill-in vs pose, from the tree snapshots
  04_latency_vs_work  per-update latency vs variables re-eliminated (all seeds pooled)
  05_latency_vs_tree  loop-closure latency near each snapshot vs the tree statistics there

Tables: <folder>_work_per_run.csv (one row per run); a per-condition summary is printed.

Conventions: lines/markers are the median over seeds and bands/bars are min-max over seeds
(no confidence intervals; with a single seed there are no bands). "Fill-in ratio" =
nnz(R) / nnz(information matrix before elimination), so 1.0 means no fill-in. "Late half" =
poses at or beyond half of the run. Re-elimination counts are GTSAM's own and are best read
as a relative measure of work, not an exact variable count.
"""
import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#7a4fd6", "#c0392b", "#16a085",
           "#7f8c8d", "#34495e", "#e84393"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
SEED_MARKERS = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
KFMT = FuncFormatter(lambda v, _: ("%gk" % (v / 1000)) if abs(v) >= 1000 else "%g" % v)
# The seed suffix is optional. The lazy condition group makes "loop05_s0" split into
# cond="loop05", seed=0 rather than swallowing "_s0" into the condition name.
RUN_RE = re.compile(r"^(?P<cond>.+?)(?:_s(?P<seed>\d+))?_isam_latency\.csv$")


def warn(msg):
    print("[warn] " + msg, file=sys.stderr)


def info(msg):
    print("[info] " + msg)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return None


def read_frame(path):
    """DataFrame from a CSV with a header row, or None if missing/empty. A half-written
    last line is skipped."""
    if not os.path.exists(path):
        return None
    d = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, invalid_raise=False))
    if d.size == 0 or d.dtype.names is None:
        return None
    return pd.DataFrame({k: d[k] for k in d.dtype.names}).astype(float)


def count_vertices(g2o_path):
    """Number of VERTEX_SE2 lines in a g2o file, or None if the file is missing."""
    if not os.path.exists(g2o_path):
        return None
    with open(g2o_path) as f:
        return sum(1 for line in f if line.startswith("VERTEX_SE2"))


def load_runs(data_dir, include_partial):
    runs = []
    for p in sorted(Path(data_dir).glob("*_isam_latency.csv")):
        m = RUN_RE.match(p.name)
        if not m:
            continue
        cond = m.group("cond")
        seeded = m.group("seed") is not None
        seed = int(m.group("seed")) if seeded else 0
        tag = "%s_s%d" % (cond, seed) if seeded else cond
        base = str(p)[:-len("_isam_latency.csv")]
        lat = read_frame(str(p))
        if lat is None:
            continue
        meta = read_json(base + "_meta.json") or {}
        n = meta.get("num_poses")
        if not n:
            n = count_vertices(base + ".g2o")       # real datasets have no meta file
        n = int(n) if n else int(lat["pose"].max() + 1)
        if lat["pose"].max() + 1 < n:
            warn("%s stopped early at pose %d of %d%s" % (
                tag, lat["pose"].max(), n,
                " (included)" if include_partial else " (skipped; use --include-partial)"))
            if not include_partial:
                continue
        for c in ("relinearized", "reeliminated", "cliques"):
            if c not in lat:
                lat[c] = np.nan
            else:
                lat.loc[lat[c] < 0, c] = np.nan      # -1 = getter not available
        lat["loop"] = lat["num_loops"] > 0
        tree = read_frame(base + "_isam_tree.csv")
        if tree is not None:
            tree = tree.drop_duplicates("pose").reset_index(drop=True)
            tree["fill_ratio"] = tree["nnz_R"] / tree["nnz_info_upper"]
        realized = meta.get("num_loop_closures")
        if realized is None:
            realized = int(lat["num_loops"].sum())
        runs.append({"cond": cond, "seed": seed, "seeded": seeded, "n": n,
                     "rate": realized / n, "lat": lat, "tree": tree})
    if not runs:
        raise ValueError("no usable *_isam_latency.csv (optionally <condition>_s<seed>_...) "
                         "in %s" % data_dir)
    return runs


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def binned_stat(x, y, edges, fn, min_count=3):
    """fn(y) per bin of x; NaN below min_count finite values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(len(edges) - 1, np.nan)
    idx = np.digitize(x, edges) - 1
    for b in range(len(edges) - 1):
        v = y[idx == b]
        v = v[np.isfinite(v)]
        if v.size >= min_count:
            out[b] = fn(v)
    return out


def band(ax, centers, curves, color, ls="-", lw=1.6, label=None, marker=None,
         show_band=True, positive_only=True):
    """Median over seeds of the per-seed curves, with a min-max band."""
    arr = np.vstack(curves)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(arr, 0) if arr.shape[0] > 1 else arr[0]
        lo, hi = np.nanmin(arr, 0), np.nanmax(arr, 0)
    ok = np.isfinite(med)
    if positive_only:
        ok &= med > 0
    if show_band and arr.shape[0] > 1:
        okb = ok & np.isfinite(lo) & np.isfinite(hi)
        ax.fill_between(centers[okb], lo[okb], hi[okb], color=color, alpha=0.18, lw=0)
    ax.plot(centers[ok], med[ok], color=color, ls=ls, lw=lw, label=label,
            marker=marker, ms=3.5)


def spearman(a, b):
    return pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank())


class Figs:
    def __init__(self, out_dir, formats, dpi, prefix):
        self.out_dir, self.formats, self.dpi, self.prefix = out_dir, formats, dpi, prefix

    def name(self, num, stem):
        return "%s_%02d_%s" % (self.prefix, num, stem)

    def save(self, fig, num, stem):
        for ext in self.formats:
            fig.savefig(self.out_dir / ("%s.%s" % (self.name(num, stem), ext)),
                        dpi=self.dpi if ext == "png" else None)
        plt.close(fig)
        info("wrote %s.{%s}" % (self.name(num, stem), ",".join(self.formats)))

    def skip(self, num, stem, reason):
        warn("skipped %s: %s" % (self.name(num, stem), reason))


def cond_legend(conds, color, label):
    return ([Line2D([], [], color=color[c], lw=2) for c in conds], [label[c] for c in conds])


def seeds_of(runs, c):
    return [r for r in runs if r["cond"] == c]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_reelimination(F, runs, conds, color, label, title):
    if not any(r["lat"]["reeliminated"].notna().any() for r in runs):
        return F.skip(1, "reelimination", "no usable 'reeliminated' column")
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for c in conds:
        rs = seeds_of(runs, c)
        edges = np.linspace(0, max(r["n"] for r in rs), 61)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for q, use_loop, ls, lw in ((50, True, "-", 1.8), (95, True, "--", 1.2),
                                    (50, False, ":", 1.4)):
            curves = []
            for r in rs:
                d = r["lat"]
                m = d["loop"].to_numpy() == use_loop
                curves.append(binned_stat(d["pose"].to_numpy()[m],
                                          d["reeliminated"].to_numpy()[m], edges,
                                          lambda v, q=q: np.percentile(v, q)))
            if any(np.isfinite(cv).any() for cv in curves):
                band(ax, centers, curves, color[c], ls, lw, show_band=(q == 50 and use_loop))
    ax.set_yscale("log")
    ax.set_xlabel("pose index")
    ax.set_ylabel("variables re-eliminated per update")
    ax.xaxis.set_major_formatter(KFMT)
    h, l = cond_legend(conds, color, label)
    h += [Line2D([], [], color=TEXT2, ls="-"), Line2D([], [], color=TEXT2, ls="--"),
          Line2D([], [], color=TEXT2, ls=":")]
    l += ["loop-closure updates: median", "loop-closure updates: P95",
          "odometry-only updates: median"]
    ax.legend(h, l, fontsize=7, loc="best", ncol=2)
    fig.suptitle("Re-elimination per update — " + title, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    F.save(fig, 1, "reelimination")


def mm_point(ax, x, vals, color, marker, label=None):
    vals = [v for v in vals if np.isfinite(v) and v > 0]
    if not vals:
        return
    if len(vals) > 1:
        ax.plot([x, x], [min(vals), max(vals)], color=color, lw=1.4, alpha=0.85)
    ax.scatter([x], [np.median(vals)], color=color, marker=marker, s=34, zorder=3,
               label=label, edgecolor="white", linewidth=0.6)


def fig_relinearization(F, runs, conds, color, label, title):
    if not any(r["lat"]["relinearized"].notna().any() for r in runs):
        return F.skip(2, "relinearization", "no usable 'relinearized' column")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9))
    a1, a2, a3 = axes
    for c in conds:
        rs = seeds_of(runs, c)
        edges = np.linspace(0, max(r["n"] for r in rs), 41)
        centers = 0.5 * (edges[:-1] + edges[1:])
        fr, per = [], []
        for r in rs:
            d = r["lat"]
            rl = d["relinearized"].to_numpy()
            pose = d["pose"].to_numpy()
            ind = np.where(np.isfinite(rl), (rl > 0).astype(float), np.nan)
            fr.append(binned_stat(pose, ind, edges, np.mean))
            pos = np.where(rl > 0, rl, np.nan)
            per.append(binned_stat(pose, pos, edges, np.median))
        band(a1, centers, fr, color[c], positive_only=False)
        if any(np.isfinite(p).any() for p in per):
            band(a2, centers, per, color[c])
    a1.set_ylabel("fraction of updates that relinearize")
    a2.set_ylabel("variables relinearized per relinearizing update")
    a2.set_yscale("log")
    for ax in (a1, a2):
        ax.set_xlabel("pose index")
        ax.xaxis.set_major_formatter(KFMT)
    a1.set_title("How often")
    a2.set_title("How much (median where > 0)")
    a1.legend(*cond_legend(conds, color, label), fontsize=7, loc="best")

    for i, c in enumerate(conds):
        yes, no = [], []
        for r in seeds_of(runs, c):
            d = r["lat"]
            late = d["pose"] >= d["pose"].max() / 2
            rl = d["relinearized"]
            yes.append(d.loc[late & (rl > 0), "latency_s"].median())
            no.append(d.loc[late & (rl == 0), "latency_s"].median())
        mm_point(a3, i - 0.08, yes, color[c], "o")
        mm_point(a3, i + 0.08, no, color[c], "s")
    a3.set_yscale("log")
    a3.set_xticks(range(len(conds)))
    a3.set_xticklabels([label[c].replace(" (", "\n(") for c in conds])
    a3.set_xlim(-0.6, len(conds) - 0.4)
    a3.grid(False, axis="x")
    a3.set_ylabel("median update latency, late half (s)")
    a3.set_title("Updates with vs without relinearization")
    a3.legend([Line2D([], [], marker="o", ls="", color=TEXT2),
               Line2D([], [], marker="s", ls="", color=TEXT2)],
              ["relinearized > 0", "relinearized = 0"], fontsize=7, loc="best")
    fig.suptitle("Relinearization — " + title, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    F.save(fig, 2, "relinearization")


def fig_tree(F, runs, conds, color, label, title):
    if not any(r["tree"] is not None for r in runs):
        return F.skip(3, "tree", "no _isam_tree.csv files (run isam2Latency.py with --tree-every)")
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True)
    panels = (("max_clique_vars", "largest clique (variables)", True),
              ("mean_clique_vars", "mean clique size (variables)", False),
              ("nnz_R", "nonzeros in R (Bayes tree)", True),
              ("fill_ratio", "fill-in ratio: nnz(R) / nnz(information matrix)", False))
    for ax, (col, ylab, logy) in zip(axes.ravel(), panels):
        for c in conds:
            rs = [r for r in seeds_of(runs, c) if r["tree"] is not None]
            if not rs:
                continue
            poses = sorted(set().union(*[set(r["tree"]["pose"].astype(int)) for r in rs]))
            curves = []
            for r in rs:
                s = r["tree"].set_index(r["tree"]["pose"].astype(int))[col]
                curves.append(s.reindex(poses).to_numpy(dtype=float))
            band(ax, np.array(poses, dtype=float), curves, color[c], marker="o",
                 positive_only=logy)
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_formatter(KFMT)
    for ax in axes[1]:
        ax.set_xlabel("pose index (tree snapshots)")
    axes[0, 0].legend(*cond_legend(conds, color, label), fontsize=7, loc="best")
    fig.suptitle("Bayes tree size and fill-in — " + title, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    F.save(fig, 3, "tree")


def fig_latency_vs_work(F, runs, conds, color, label, title):
    ok_conds = [c for c in conds
                if any((r["lat"]["reeliminated"] > 0).any() for r in seeds_of(runs, c))]
    if not ok_conds:
        return F.skip(4, "latency_vs_work", "no usable 'reeliminated' column")
    fig, axes = plt.subplots(1, len(ok_conds), figsize=(3.0 * len(ok_conds) + 0.8, 3.9),
                             sharey=True, squeeze=False)
    for ax, c in zip(axes[0], ok_conds):
        d = pd.concat([r["lat"][["reeliminated", "latency_s", "loop"]]
                       for r in seeds_of(runs, c)], ignore_index=True)
        ok = (d["reeliminated"] > 0) & (d["latency_s"] > 0)
        for m, col, lab in ((ok & ~d["loop"], "#9fc3ee", "odometry-only"),
                            (ok & d["loop"], "#f47230", "loop closure")):
            ax.scatter(d.loc[m, "reeliminated"], d.loc[m, "latency_s"], s=1.0, c=col,
                       alpha=0.25, rasterized=True, lw=0, label=lab)
        lp = ok & d["loop"]
        rho = spearman(d.loc[lp, "reeliminated"], d.loc[lp, "latency_s"]) if lp.sum() > 2 else np.nan
        info("Spearman(latency, reeliminated), loop-closure updates, %s: %.3f" % (c, rho))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("%s (rho = %.2f)" % (label[c], rho), fontsize=8.5)
        ax.set_xlabel("variables re-eliminated")
    axes[0, 0].set_ylabel("update latency (s)")
    axes[0, 0].legend(markerscale=6, fontsize=7, loc="upper left")
    fig.suptitle("Latency vs work done, all seeds pooled — " + title, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    F.save(fig, 4, "latency_vs_work")


def snapshot_points(runs, window):
    rows = []
    for r in runs:
        if r["tree"] is None:
            continue
        d = r["lat"]
        for _, t in r["tree"].iterrows():
            m = d["loop"] & (d["pose"] >= t["pose"] - window) & (d["pose"] <= t["pose"] + window)
            if m.sum() < 5:
                continue
            rows.append({"cond": r["cond"], "seed": r["seed"], "pose": t["pose"],
                         "latency": float(np.median(d.loc[m, "latency_s"])),
                         "max_clique_vars": t["max_clique_vars"], "nnz_R": t["nnz_R"],
                         "fill_ratio": t["fill_ratio"]})
    return pd.DataFrame(rows)


def fig_latency_vs_tree(F, runs, conds, color, label, title, window):
    pts = snapshot_points(runs, window)
    if pts.empty:
        return F.skip(5, "latency_vs_tree", "no tree snapshots with loop-closure updates nearby")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9), sharey=True)
    seeds = sorted(pts["seed"].unique())
    multi_seed = len(seeds) > 1
    for ax, (col, xl) in zip(axes, (("max_clique_vars", "largest clique (variables)"),
                                    ("nnz_R", "nonzeros in R"),
                                    ("fill_ratio", "fill-in ratio nnz(R) / nnz(information)"))):
        for c in conds:
            for s in seeds:
                g = pts[(pts["cond"] == c) & (pts["seed"] == s)]
                if g.empty:
                    continue
                ax.scatter(g[col], g["latency"], color=color[c], s=22, alpha=0.8,
                           marker=SEED_MARKERS[seeds.index(s) % len(SEED_MARKERS)],
                           edgecolor="white", linewidth=0.4)
        rho = spearman(pts[col], pts["latency"]) if len(pts) > 2 else np.nan
        info("Spearman(loop latency near snapshot, %s) over %d snapshots: %.3f"
             % (col, len(pts), rho))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_title("rho = %.2f" % rho, fontsize=8.5)
    axes[0].set_ylabel("median loop-closure latency within ±%d poses (s)" % window)
    h, l = cond_legend(conds, color, label)
    if multi_seed:
        h += [Line2D([], [], marker=SEED_MARKERS[i % len(SEED_MARKERS)], ls="", color=TEXT2, ms=5)
              for i in range(len(seeds))]
        l += ["seed %d" % s for s in seeds]
    axes[0].legend(h, l, fontsize=7, loc="upper left", ncol=2)
    fig.suptitle("Latency vs tree size at each snapshot — " + title, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    F.save(fig, 5, "latency_vs_tree")


# --------------------------------------------------------------------------- #
# Table
# --------------------------------------------------------------------------- #

def run_summary(r):
    d = r["lat"]
    late = d["pose"] >= d["pose"].max() / 2
    s = {"cond": r["cond"], "seed": r["seed"], "realized_rate": r["rate"]}
    for name, m in (("loop", late & d["loop"]), ("odom", late & ~d["loop"])):
        v = d.loc[m, "reeliminated"].dropna()
        s["reelim_%s_median_late" % name] = v.median() if len(v) else np.nan
        s["reelim_%s_p95_late" % name] = v.quantile(0.95) if len(v) else np.nan
    rl = d["relinearized"]
    if rl.notna().any():
        s["frac_updates_relinearizing"] = float((rl.dropna() > 0).mean())
        s["relinearized_per_relin_update"] = float(rl[rl > 0].mean()) if (rl > 0).any() else np.nan
        s["time_share_relinearizing_pct"] = 100.0 * d.loc[rl > 0, "latency_s"].sum() / d["latency_s"].sum()
        s["lat_median_relin_late_s"] = d.loc[late & (rl > 0), "latency_s"].median()
        s["lat_median_norelin_late_s"] = d.loc[late & (rl == 0), "latency_s"].median()
    if r["tree"] is not None and len(r["tree"]):
        t = r["tree"].iloc[-1]
        s.update(tree_pose=t["pose"], tree_max_clique_vars=t["max_clique_vars"],
                 tree_mean_clique_vars=t["mean_clique_vars"], tree_nnz_R=t["nnz_R"],
                 tree_fill_ratio=t["fill_ratio"])
    return s


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

STEMS = ["01_reelimination", "02_relinearization", "03_tree", "04_latency_vs_work",
         "05_latency_vs_tree"]


def run(args):
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print("error: %s is not a folder" % data_dir, file=sys.stderr)
        return 1
    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    prefix = data_dir.name + "_work"
    out_dir = Path(args.out_dir) if args.out_dir else Path("plots") / prefix
    planned = ["%s_%s.%s" % (prefix, s, e) for s in STEMS for e in formats]
    planned.append("%s_per_run.csv" % prefix)
    clash = [n for n in planned if (out_dir / n).exists()]
    if clash and not args.overwrite:
        print("error: %s already has %d of these outputs; pass --overwrite to replace them"
              % (out_dir, len(clash)), file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(data_dir, args.include_partial)
    conds = sorted({r["cond"] for r in runs},
                   key=lambda c: np.mean([r["rate"] for r in runs if r["cond"] == c]))
    color = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(conds)}
    label = {c: "%s (%.3f/pose)" % (c, np.mean([r["rate"] for r in runs if r["cond"] == c]))
             for c in conds}
    seeds = sorted({r["seed"] for r in runs})
    if any(r["seeded"] for r in runs):
        title = "%s, seed%s %s" % (data_dir.name, "s" if len(seeds) > 1 else "",
                                   ", ".join(map(str, seeds)))
    else:
        title = "%s, single run" % data_dir.name
    info("%d runs, conditions %s, seeds %s" % (len(runs), ", ".join(conds), seeds))

    F = Figs(out_dir, formats, args.dpi, prefix)
    fig_reelimination(F, runs, conds, color, label, title)
    fig_relinearization(F, runs, conds, color, label, title)
    fig_tree(F, runs, conds, color, label, title)
    fig_latency_vs_work(F, runs, conds, color, label, title)
    fig_latency_vs_tree(F, runs, conds, color, label, title, args.window)

    summ = pd.DataFrame([run_summary(r) for r in runs]).sort_values(["cond", "seed"])
    summ.to_csv(out_dir / ("%s_per_run.csv" % prefix), index=False, float_format="%.6g")
    show = [c for c in ("realized_rate", "reelim_loop_median_late", "reelim_loop_p95_late",
                        "frac_updates_relinearizing", "time_share_relinearizing_pct",
                        "tree_max_clique_vars", "tree_fill_ratio") if c in summ]
    print("\nper-condition means over seeds (late half; tree = last snapshot):")
    print(summ.drop(columns="seed").groupby("cond").mean()[show].reindex(conds)
          .to_string(float_format=lambda v: "%.4g" % v))
    info("done; outputs in %s" % out_dir.resolve())
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default=None, help="default plots/<folder>_work")
    p.add_argument("--window", type=int, default=250,
                   help="± poses around a tree snapshot for figure 05 (default 250)")
    p.add_argument("--include-partial", action="store_true")
    p.add_argument("--formats", default="png")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (FileNotFoundError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())