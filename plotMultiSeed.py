'''
Plot iSAM2 / batch results for one or more datasets, each run with several seeds.

Run with (pick the sweep that matches what you varied):
    python3 plotMultiSeed.py data/size/size5k data/size/size20k data/size/size50k \
        --out-dir plots/size/allSeeds --sweep size
    python3 plotMultiSeed.py data/loop/loop05 data/loop/loop25 data/loop/loop50 \
        --out-dir plots/loop/allSeeds --sweep rate --x-values 0.05 0.25 0.50
    python3 plotMultiSeed.py data/span/spanShort data/span/spanMedium data/span/spanLong \
        --out-dir plots/span/allSeeds --sweep span --x-values 52 500 2600

Each argument is a GROUP prefix (the g2o path without ".g2o" and without the seed
suffix). The seeds are discovered automatically: for prefix P, every base
P_s0, P_s1, ... that has files on disk is one run of the group. For each run base B:
  B_isam_latency.csv, B_isam_accuracy.csv, B_isam_progress.csv   (from isam2Latency.py)
  B.g2o, B_isam_result.g2o, B_batch_result.g2o                    (for accuracy vs batch)
  B_meta.json                                                      (marks a synthetic graph)
Missing files are skipped. You may also pass an explicit seeded base (data/loop/loop05_s1);
it is merged into its group (data/loop/loop05). A prefix with no seeded files is treated
as a single run, so old single-seed data still works.
A run counts as partial when it processed fewer poses than the graph has (from
B_meta.json, or by counting VERTEX_SE2 lines in B.g2o).

Aggregation across seeds:
  fig 1  trend lines = median over seeds of the per-seed binned statistic, band = min-max
  fig 2  mean over seeds of each per-seed statistic, error bars = std over seeds
  fig 3  bar = mean over seeds, error bar = std, dots = individual seeds
  fig 4  mean over seeds, band = min-max
  fig 5  scatter pooled over seeds, thick = pooled median, thin = per-seed medians
  fig 6  thick = median over seeds, thin = per-seed rolling medians
  fig 7  scatter pooled over seeds

Options:
  --budget-ms X              real-time budget drawn on figures 1 and 2 and used for
                             the "% over budget" column (default 100 ms).
  --acc-min-pose N           start figure 4 at pose N to skip small-prefix noise
                             (default 1000).
  --sweep {size,rate,span}   what the datasets vary; sets the x-axis of figure 2.
  --x-values V [V ...]       explicit x value per group (same order as the prefixes).
                             Overrides anything read from B_meta.json.
  --x-label TEXT             override the x-axis label of figure 2.
  --seeds S [S ...]          only use these seed numbers (default: all that are found).

Figures (PNG in --out-dir):
  1_latency_vs_pose.png      per-update latency with binned median / p95 trend lines
  2_latency_summary.png      latency percentiles vs swept parameter, loop vs odometry updates
  3_accuracy_vs_batch.png    final cost gap and position RMSE, iSAM2 vs batch
  4_accuracy_over_time.png   error / expected optimum vs pose (synthetic graphs only)
  5_latency_vs_span.png      loop-closure latency vs span, with steady-state median
  6_memory_vs_pose.png       process memory and system available memory vs pose
  7_latency_vs_work.png      latency vs number of re-eliminated variables
'''
import argparse
import glob
import json
import math
import os
import re
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
})

# 20000 -> "20k", 500 -> "500"
KFMT = FuncFormatter(lambda v, _: ("%gk" % (v / 1000)) if abs(v) >= 1000 else "%g" % v)

SEED_RE = re.compile(r"^(.*)_s(\d+)$")


# ---------- loading ----------
def load_csv(path):
    """Structured array from a CSV with a header row, or None if missing/empty.
    invalid_raise=False skips a half-written last line from a run still in progress."""
    if not os.path.exists(path):
        return None
    d = np.genfromtxt(path, delimiter=",", names=True, invalid_raise=False)
    d = np.atleast_1d(d)
    return d if d.size else None


def pretty_name(name):
    """input_M3500_g2o -> M3500; other names unchanged."""
    if name.startswith("input_"):
        name = name[len("input_"):]
    if name.endswith("_g2o"):
        name = name[:-len("_g2o")]
    return name


def load_meta(base):
    path = base + "_meta.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def first_key(meta, keys):
    """First value in meta under any of the given key names, as float, else None."""
    for k in keys:
        if k in meta:
            try:
                return float(meta[k])
            except (TypeError, ValueError):
                pass
    return None


def total_poses(base):
    """Number of poses in the full graph, or None if it cannot be determined."""
    meta = base + "_meta.json"
    if os.path.exists(meta):
        with open(meta) as f:
            return int(json.load(f)["num_poses"])
    g2o = base + ".g2o"
    if os.path.exists(g2o):
        with open(g2o) as f:
            return sum(1 for line in f if line.startswith("VERTEX_SE2"))
    return None


def load_run(base, seed):
    """One seed of one dataset."""
    lat = load_csv(base + "_isam_latency.csv")
    poses_run = int(lat["pose"].max()) + 1 if lat is not None else 0
    total = total_poses(base)
    if total:
        complete = poses_run >= total
    else:
        complete = os.path.exists(base + "_isam_result.g2o")

    meta = load_meta(base)
    rate = first_key(meta, ("effective_loop_rate", "realized_closure_rate",
                            "target_closure_rate", "loop_closure_rate", "rate"))
    lo = first_key(meta, ("span_min", "min_span", "span_lo"))
    hi = first_key(meta, ("span_max", "max_span", "span_hi"))
    span_mid = 0.5 * (lo + hi) if lo is not None and hi is not None else None

    return {
        "base": base, "seed": seed,
        "lat": lat,
        "acc": load_csv(base + "_isam_accuracy.csv"),
        "prog": load_csv(base + "_isam_progress.csv"),
        "synthetic": os.path.exists(base + "_meta.json"),
        "complete": complete, "poses_run": poses_run, "total": total,
        "rate": rate, "span_mid": span_mid,
    }


def discover_groups(args, seed_filter=None):
    """Map each argument to (group prefix, {seed: base}). Keeps argument order."""
    groups, order = {}, []

    def add(prefix, seed, base):
        if prefix not in groups:
            groups[prefix] = {}
            order.append(prefix)
        groups[prefix][seed] = base

    for arg in args:
        b = arg[:-4] if arg.endswith(".g2o") else arg
        b = b.rstrip("/")
        m = SEED_RE.match(b)
        if m:                                   # explicit seeded base
            add(m.group(1), int(m.group(2)), b)
            continue
        found = {}
        for p in glob.glob(b + "_s[0-9]*"):
            mm = re.match(re.escape(b) + r"_s(\d+)(?=_|\.|$)", p)
            if mm:
                found[int(mm.group(1))] = b + "_s" + mm.group(1)
        if found:
            for sd, base in found.items():
                add(b, sd, base)
        else:                                   # unseeded single run
            add(b, 0, b)

    out = []
    for prefix in order:
        runs = groups[prefix]
        seeds = sorted(runs)
        if seed_filter is not None:
            seeds = [s for s in seeds if s in seed_filter]
        out.append((prefix, [(s, runs[s]) for s in seeds]))
    return out


def nanmean_or_none(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def make_group(prefix, seeded_bases, color):
    runs = [load_run(b, s) for s, b in seeded_bases]
    short = pretty_name(os.path.basename(prefix))
    n = len(runs)
    n_partial = sum(1 for r in runs if not r["complete"])
    label = short
    if n > 1:
        label += " (%d seeds" % n
        label += ", %d partial)" % n_partial if n_partial else ")"
    elif n == 1 and n_partial:
        r = runs[0]
        label += " (partial: %s of %s poses)" % (
            format(r["poses_run"], ","), format(r["total"], ",") if r["total"] else "?")
    return {
        "prefix": prefix, "short": short, "label": label, "color": color,
        "runs": runs,
        "synthetic": any(r["synthetic"] for r in runs),
        "complete": n_partial == 0 and n > 0,
        "poses_run": float(np.mean([r["poses_run"] for r in runs])) if runs else 0.0,
        "rate": nanmean_or_none([r["rate"] for r in runs]),
        "span_mid": nanmean_or_none([r["span_mid"] for r in runs]),
    }


def lat_runs(g):
    return [r for r in g["runs"] if r["lat"] is not None]


def cat(runs, col, mask=None):
    """Concatenate a latency column over runs."""
    return np.concatenate([r["lat"][col] for r in runs]) if runs else np.array([])


# ---------- helpers ----------
def binned(x, y, nbins, q=50, min_count=5):
    """Percentile q of y within equal-width bins of x. Returns (bin centers, values)."""
    if x.size == 0:
        return np.array([]), np.array([])
    edges = np.linspace(x.min(), x.max() + 1e-9, nbins + 1)
    idx = np.digitize(x, edges) - 1
    cx, cy = [], []
    for b in range(nbins):
        m = idx == b
        if m.sum() >= min_count:
            cx.append(0.5 * (edges[b] + edges[b + 1]))
            cy.append(np.percentile(y[m], q))
    return np.array(cx), np.array(cy)


def binned_common(x, y, edges, q=50, min_count=5):
    """Percentile q of y in fixed bins (so different seeds line up). NaN for sparse bins."""
    nb = len(edges) - 1
    out = np.full(nb, np.nan)
    if x.size == 0:
        return out
    idx = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    for b in range(nb):
        m = idx == b
        if m.sum() >= min_count:
            out[b] = np.percentile(y[m], q)
    return out


def agg_curves(curves):
    """Median, min and max across a list of equal-length curves (NaN-aware)."""
    arr = np.vstack(curves)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)


def rolling_median(y, w=9):
    out = np.full(y.shape, np.nan)
    h = w // 2
    for i in range(y.size):
        seg = y[max(0, i - h): i + h + 1]
        seg = seg[~np.isnan(seg)]
        if seg.size:
            out[i] = np.median(seg)
    return out


def interp_to(grid, x, y):
    """Linear interpolation of y(x) onto grid, ignoring NaNs. All-NaN if nothing valid."""
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 2:
        return np.full(grid.shape, np.nan)
    order = np.argsort(x[ok])
    return np.interp(grid, x[ok][order], y[ok][order])


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return np.nan, np.nan
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def stats_of(lat, budget):
    if lat.size == 0:
        return None
    return {"count": float(lat.size), "median": np.median(lat),
            "p95": np.percentile(lat, 95), "p99": np.percentile(lat, 99),
            "max": lat.max(), "total": lat.sum(),
            "over": 100.0 * np.mean(lat > budget)}


def save(fig, out_dir, fname, rect=None):
    if rect:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


# ---------- 1. latency vs pose ----------
def plot_latency_vs_pose(groups, out_dir, budget):
    groups = [g for g in groups if lat_runs(g)]
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.6 * len(groups) + 0.8),
                             squeeze=False, sharey=True)
    for ax, g in zip(axes[:, 0], groups):
        runs = lat_runs(g)
        pose = cat(runs, "pose")
        lat = cat(runs, "latency_s")
        loop = cat(runs, "num_loops") > 0
        multi = len(runs) > 1
        a_odo, a_loop = (0.25, 0.15) if multi else (0.4, 0.25)
        ax.scatter(pose[~loop], lat[~loop], s=1.5, c="0.65", alpha=a_odo,
                   rasterized=True, label="odometry-only update")
        ax.scatter(pose[loop], lat[loop], s=1.5, c="tab:red", alpha=a_loop,
                   rasterized=True, label="loop-closure update")

        max_pose = max(r["poses_run"] for r in runs)
        nb = max(10, min(100, int(max_pose) // 100))
        edges = np.linspace(0, max_pose, nb + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

        def curves(q, want_loop):
            out = []
            for r in runs:
                d = r["lat"]
                lp = d["num_loops"] > 0
                m = lp if want_loop else ~lp
                out.append(binned_common(d["pose"][m], d["latency_s"][m], edges, q))
            return agg_curves(out)

        for q, want_loop, color, lw, ls, lab, band in (
                (50, True, "darkred", 1.8, "-", "loop-closure median", True),
                (95, True, "darkred", 1.4, "--", "loop-closure p95", False),
                (50, False, "0.25", 1.6, "-", "odometry-only median", False)):
            med, lo, hi = curves(q, want_loop)
            ok = np.isfinite(med)
            ax.plot(centers[ok], med[ok], color=color, lw=lw, ls=ls, label=lab)
            if multi and band:
                ok2 = ok & np.isfinite(lo) & np.isfinite(hi)
                ax.fill_between(centers[ok2], lo[ok2], hi[ok2], color=color, alpha=0.15,
                                linewidth=0, label="min-max over seeds")
        ax.axhline(budget, color="tab:blue", ls=":", lw=1.3,
                   label="budget (%g ms)" % (budget * 1000))
        ax.set_yscale("log")
        ax.set_title(g["label"])
        ax.set_ylabel("latency (s)")
        ax.xaxis.set_major_formatter(KFMT)
        ax.grid(True, which="major", alpha=0.3)
    axes[-1, 0].set_xlabel("pose index")

    handles = {}
    for ax in axes[:, 0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    leg = fig.legend(list(handles.values()), list(handles.keys()), loc="upper center",
                     ncol=4, markerscale=6, frameon=False)
    for lh in leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles:
        try:
            lh.set_alpha(1)
        except Exception:
            pass
    h_in = 2.6 * len(groups) + 0.8
    save(fig, out_dir, "1_latency_vs_pose.png", rect=[0, 0, 1, 1 - 0.9 / h_in])


# ---------- 2. latency summary vs swept parameter ----------
def plot_latency_summary(groups, out_dir, budget, x_key="poses_run",
                         x_label=None, x_log=None):
    groups = [g for g in groups if lat_runs(g)]
    if not groups:
        return

    def x_of(g):
        v = g.get(x_key)
        return float(v) if v is not None else float(g["poses_run"])

    groups = sorted(groups, key=x_of)

    # per-group, per-kind list of per-seed stats
    per = []
    for g in groups:
        st = {"all": [], "loop": [], "odom": []}
        for r in lat_runs(g):
            d = r["lat"]
            lat = d["latency_s"]
            loop = d["num_loops"] > 0
            st["all"].append(stats_of(lat, budget))
            st["loop"].append(stats_of(lat[loop], budget))
            st["odom"].append(stats_of(lat[~loop], budget))
        per.append(st)

    def agg(stats_list, key):
        return mean_std([s[key] for s in stats_list if s is not None])

    def pm(stats_list, key, fmt):
        m, s = agg(stats_list, key)
        if np.isnan(m):
            return "-"
        return (fmt + "+-" + fmt) % (m, s)

    print("\nLatency statistics: mean+-std over seeds of the per-seed statistic")
    print("%-34s %-14s %5s %9s %17s %17s %17s %17s %15s %13s"
          % ("dataset", "updates", "seeds", "count", "median", "p95", "p99", "max",
             "total", "%>budget"))
    names = (("all", "all"), ("loop", "loop closure"), ("odom", "odometry only"))
    for g, st in zip(groups, per):
        for key, kind in names:
            sl = st[key]
            n = sum(1 for s in sl if s is not None)
            if n == 0:
                print("%-34s %-14s %5d %s" % (g["label"][:34], kind, 0, "(no updates)"))
                continue
            print("%-34s %-14s %5d %9.0f %17s %17s %17s %17s %15s %13s"
                  % (g["label"][:34], kind, n, agg(sl, "count")[0],
                     pm(sl, "median", "%.2e"), pm(sl, "p95", "%.2e"),
                     pm(sl, "p99", "%.2e"), pm(sl, "max", "%.2e"),
                     pm(sl, "total", "%.1f"), pm(sl, "over", "%.2f")))

    # ---- choose x positions ----
    xv = np.array([x_of(g) for g in groups], dtype=float)
    numeric = len(xv) > 1 and len(np.unique(xv)) == len(xv)
    if numeric:
        x = xv
        if x_log is None:                       # auto: log if spread > 10x
            x_log = bool(xv.min() > 0 and xv.max() / xv.min() > 10)
        if x_key == "poses_run":
            ticks = ["%s%s\n%s" % (g["short"], "" if g["complete"] else "*",
                                   KFMT(g["poses_run"], None)) for g in groups]
        else:
            ticks = ["%s\n%g" % (g["short"], v) for g, v in zip(groups, xv)]
    else:                                        # categorical fallback
        x = np.arange(len(groups), dtype=float)
        x_log = False
        ticks = [g["short"] for g in groups]

    colors = {"median": "tab:blue", "p95": "tab:orange",
              "p99": "tab:green", "max": "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "loop", "Loop-closure updates"),
                           (axes[1], "odom", "Odometry-only updates")):
        for stat, marker in (("median", "o"), ("p95", "s"), ("p99", "^"), ("max", "v")):
            ms = np.array([agg(st[key], stat) for st in per])   # (n_groups, 2)
            mean, sd = ms[:, 0], ms[:, 1]
            # keep the lower error bar positive on the log axis
            lower = np.minimum(sd, 0.95 * np.where(np.isnan(mean), 0, mean))
            ax.errorbar(x, mean, yerr=[lower, np.nan_to_num(sd)], marker=marker,
                        color=colors[stat], capsize=3, label=stat)
        med = np.array([agg(st[key], "median")[0] for st in per])
        p95 = np.array([agg(st[key], "p95")[0] for st in per])
        ax.fill_between(x, med, p95, color="tab:blue", alpha=0.12, linewidth=0)

        ax.axhline(budget, color="0.3", ls=":", lw=1.3,
                   label="budget (%g ms)" % (budget * 1000))
        ax.set_yscale("log")
        if x_log:
            ax.set_xscale("log")
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks(x)
        ax.set_xticklabels(ticks)
        ax.set_xlabel(x_label or "dataset (poses processed)")
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel("update latency (s)")
    axes[0].legend(loc="lower right")

    notes = []
    max_seeds = max(len(lat_runs(g)) for g in groups)
    if max_seeds > 1:
        notes.append("markers: mean over seeds, error bars: +-1 std "
                     "(n = %s seeds)" % "/".join(str(len(lat_runs(g))) for g in groups))
    if any(not g["complete"] for g in groups):
        notes.append("* partial run")
    if notes:
        fig.text(0.5, 0.01, "   |   ".join(notes), ha="center", fontsize=9, color="0.3")
    save(fig, out_dir, "2_latency_summary.png", rect=[0, 0.04 if notes else 0, 1, 1])


# ---------- 3. final accuracy vs batch ----------
def accuracy_vs_batch(base):
    """(relative cost gap, position RMSE) of iSAM2 vs batch, or None if files are missing."""
    paths = (base + ".g2o", base + "_isam_result.g2o", base + "_batch_result.g2o")
    if not all(os.path.exists(p) for p in paths):
        return None
    import gtsam
    graph, _ = gtsam.readG2o(paths[0], False)
    graph.add(gtsam.PriorFactorPose2(
        0, gtsam.Pose2(0, 0, 0),
        gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6] * 3))))
    _, vi = gtsam.readG2o(paths[1], False)
    _, vb = gtsam.readG2o(paths[2], False)
    ci, cb = graph.error(vi), graph.error(vb)
    n = min(vi.size(), vb.size())
    sq = 0.0
    for k in range(n):
        pi, pb = vi.atPose2(k), vb.atPose2(k)
        sq += (pi.x() - pb.x()) ** 2 + (pi.y() - pb.y()) ** 2
    return (ci - cb) / cb, math.sqrt(sq / n)


def plot_accuracy_vs_batch(groups, out_dir):
    rows = []   # (group, [gaps per seed], [rmses per seed])
    for g in groups:
        gaps, rmses = [], []
        for r in g["runs"]:
            res = accuracy_vs_batch(r["base"])
            if res is not None:
                gaps.append(res[0])
                rmses.append(res[1])
        if gaps:
            rows.append((g, np.array(gaps), np.array(rmses)))
    if not rows:
        print("skipping accuracy vs batch: no dataset has both result files")
        return
    print("\n%-34s %6s %24s %24s" % ("dataset", "seeds", "cost gap (%) mean+-std",
                                     "pos RMSE mean+-std"))
    for g, gaps, rmses in rows:
        gm, gs = mean_std(100 * gaps)
        rm, rs = mean_std(rmses)
        print("%-34s %6d %14.4f+-%-8.4f %14.4g+-%-8.2g"
              % (g["short"][:34], gaps.size, gm, gs, rm, rs))

    names = [g["short"] for g, _, _ in rows]
    colors = [g["color"] for g, _, _ in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, which, ylabel, title, fmt in (
            (a1, 1, "cost gap vs batch (%)",
             "Final cost: (iSAM2 - batch) / batch", "%.2f%%"),
            (a2, 2, "position RMSE vs batch",
             "Per-pose position difference", "%.4f")):
        per_seed = [(100 * r[1] if which == 1 else r[2]) for r in rows]
        means = [mean_std(v)[0] for v in per_seed]
        stds = [mean_std(v)[1] for v in per_seed]
        bars = ax.bar(names, means, yerr=stds, capsize=4, color=colors,
                      error_kw={"lw": 1.2})
        for i, (bar, (g, _, _)) in enumerate(zip(bars, rows)):
            if not g["synthetic"]:
                bar.set_hatch("//")
            if len(per_seed[i]) > 1:           # individual seeds
                jitter = np.linspace(-0.12, 0.12, len(per_seed[i]))
                ax.scatter(i + jitter, per_seed[i], s=14, c="k", zorder=3)
        try:
            ax.bar_label(bars, fmt=fmt, fontsize=9, padding=2)
        except AttributeError:  # matplotlib < 3.4
            pass
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.margins(y=0.2)
    notes = []
    if any(len(gaps) > 1 for _, gaps, _ in rows):
        notes.append("bars: mean over seeds, error bars: +-1 std, dots: individual seeds")
    if any(not g["synthetic"] for g, _, _ in rows):
        notes.append("Hatched = real dataset (different scale and noise; "
                     "its RMSE is not comparable with the synthetic graphs)")
    if notes:
        fig.text(0.5, 0.01, "   |   ".join(notes), ha="center", fontsize=8, color="0.3",
                 wrap=True)
        save(fig, out_dir, "3_accuracy_vs_batch.png", rect=[0, 0.06, 1, 1])
    else:
        save(fig, out_dir, "3_accuracy_vs_batch.png")


# ---------- 4. accuracy over time ----------
def plot_accuracy_over_time(groups, out_dir, min_pose):
    """Normalized by the expected optimum 0.5*3*(edges - poses), which is valid only
    when the measurement noise matches the stated covariances (synthetic graphs)."""
    use = []
    for g in groups:
        runs = [r for r in g["runs"] if r["acc"] is not None and r["synthetic"]]
        if runs:
            use.append((g, runs))
    if not use:
        print("skipping accuracy over time: no synthetic dataset with an accuracy CSV")
        return
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for g, runs in use:
        series = []
        for r in runs:
            d = r["acc"]
            poses = d["pose"] + 1
            edges = d["num_factors"] - 1  # exclude the prior
            expected = 1.5 * (edges - poses)
            m = (expected > 0) & (d["pose"] >= min_pose)
            if m.any():
                series.append((d["pose"][m].astype(float), d["error"][m] / expected[m]))
        if not series:
            continue
        if len(series) == 1:
            ax.plot(series[0][0], series[0][1], marker=".", ms=5, color=g["color"],
                    label=g["label"])
            continue
        lo = max(s[0].min() for s in series)
        hi = min(s[0].max() for s in series)
        if hi <= lo:                              # no overlap: just draw each seed
            for i, (px, py) in enumerate(series):
                ax.plot(px, py, color=g["color"], lw=1, alpha=0.6,
                        label=g["label"] if i == 0 else None)
            continue
        grid = np.unique(np.concatenate([s[0] for s in series]))
        grid = grid[(grid >= lo) & (grid <= hi)]
        arr = np.vstack([interp_to(grid, px, py) for px, py in series])
        ax.plot(grid, arr.mean(axis=0), marker=".", ms=4, color=g["color"],
                label=g["label"] + ", mean")
        ax.fill_between(grid, arr.min(axis=0), arr.max(axis=0), color=g["color"],
                        alpha=0.2, linewidth=0)
    ax.axhline(1.0, color="k", lw=0.8, ls="--", label="expected optimum")
    ax.set_xlabel("pose index")
    ax.set_ylabel("error / expected optimum")
    ax.set_title("iSAM2 accuracy over time (1.0 = statistically optimal; "
                 "band: min-max over seeds)", fontsize=11)
    ax.xaxis.set_major_formatter(KFMT)
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, out_dir, "4_accuracy_over_time.png")


# ---------- 5. latency vs loop span ----------
def plot_latency_vs_span(groups, out_dir):
    use = []
    for g in groups:
        runs = [r for r in lat_runs(g) if (r["lat"]["num_loops"] > 0).any()]
        if runs:
            use.append((g, runs))
    if not use:
        return
    fig, axes = plt.subplots(1, len(use), figsize=(4.6 * len(use), 4.4), squeeze=False)
    for ax, (g, runs) in zip(axes[0], use):
        span = np.concatenate([r["lat"]["max_span"][r["lat"]["num_loops"] > 0]
                               for r in runs])
        lat = np.concatenate([r["lat"]["latency_s"][r["lat"]["num_loops"] > 0]
                              for r in runs])
        pose = np.concatenate([r["lat"]["pose"][r["lat"]["num_loops"] > 0]
                               for r in runs])
        late = np.concatenate([
            r["lat"]["pose"][r["lat"]["num_loops"] > 0] >= r["poses_run"] / 2
            for r in runs])
        sc = ax.scatter(span, lat, c=pose, s=3, alpha=0.3 if len(runs) > 1 else 0.4,
                        cmap="viridis", rasterized=True)
        edges = np.linspace(span.min(), span.max() + 1e-9, 21)
        centers = 0.5 * (edges[:-1] + edges[1:])
        # thin per-seed medians over the last half of each run
        if len(runs) > 1:
            for i, r in enumerate(runs):
                d = r["lat"]
                m = (d["num_loops"] > 0) & (d["pose"] >= r["poses_run"] / 2)
                c = binned_common(d["max_span"][m], d["latency_s"][m], edges, 50)
                ok = np.isfinite(c)
                ax.plot(centers[ok], c[ok], color="k", lw=0.8, alpha=0.5,
                        label="per-seed median" if i == 0 else None)
        cx, cy = binned(span[late], lat[late], 20, 50)
        ax.plot(cx, cy, color="k", lw=2, label="median, last half of run"
                + (" (pooled)" if len(runs) > 1 else ""))
        ax.set_yscale("log")
        ax.set_xlabel("loop-closure span (poses)")
        ax.set_title(g["label"], fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, which="major", alpha=0.3)
        cb = fig.colorbar(sc, ax=ax, format=KFMT)
        cb.set_label("pose index")
        cb.solids.set_alpha(1)
    axes[0, 0].set_ylabel("update latency (s)")
    save(fig, out_dir, "5_latency_vs_span.png")


# ---------- 6. memory vs pose ----------
def plot_memory(groups, out_dir):
    use = [(g, [r for r in g["runs"] if r["prog"] is not None]) for g in groups]
    use = [(g, runs) for g, runs in use if runs]
    if not use:
        print("skipping memory plot: no progress CSVs")
        return
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for g, runs in use:
        for ax, col in ((a1, "rss_gb"), (a2, "sys_avail_gb")):
            curves = []
            for r in runs:
                p = r["prog"]
                if col not in (p.dtype.names or ()):
                    continue
                y = p[col].astype(float)
                if np.all(np.isnan(y)):
                    continue
                x = p["pose"].astype(float)
                rm = rolling_median(y)
                curves.append((x, rm))
                if len(runs) == 1:
                    ax.plot(x, y, color=g["color"], lw=0.7, alpha=0.35)
                else:
                    ax.plot(x, rm, color=g["color"], lw=0.8, alpha=0.35)
            if not curves:
                continue
            if len(curves) == 1:
                ax.plot(curves[0][0], curves[0][1], color=g["color"], lw=2,
                        label=g["label"])
                continue
            lo = max(np.nanmin(c[0]) for c in curves)
            hi = min(np.nanmax(c[0]) for c in curves)
            if hi <= lo:
                continue
            grid = np.linspace(lo, hi, 300)
            arr = np.vstack([interp_to(grid, cx, cy) for cx, cy in curves])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(arr, axis=0)
            ax.plot(grid, med, color=g["color"], lw=2, label=g["label"])
    a1.set_ylabel("process RSS (GB)")
    a1.set_title("iSAM2 memory (thin: raw or per-seed rolling median, "
                 "thick: rolling median / median over seeds)\n"
                 "RSS understates true usage under macOS memory pressure", fontsize=10)
    a2.set_ylabel("system available (GB)")
    a2.set_xlabel("pose index")
    a2.xaxis.set_major_formatter(KFMT)
    for ax in (a1, a2):
        ax.grid(True, alpha=0.3)
    a1.legend()
    save(fig, out_dir, "6_memory_vs_pose.png")


# ---------- 7. latency vs work done ----------
def plot_latency_vs_work(groups, out_dir):
    use = []
    for g in groups:
        runs = [r for r in lat_runs(g)
                if "reeliminated" in (r["lat"].dtype.names or ())
                and (r["lat"]["reeliminated"] > 0).any()]
        if runs:
            use.append((g, runs))
    if not use:
        print("skipping latency vs work: no CSV has a reeliminated column")
        return

    def spearman(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return np.corrcoef(ra, rb)[0, 1]

    fig, axes = plt.subplots(1, len(use), figsize=(4.6 * len(use), 4.4),
                             squeeze=False, sharey=True)
    for ax, (g, runs) in zip(axes[0], use):
        work = np.concatenate([r["lat"]["reeliminated"] for r in runs])
        lat = np.concatenate([r["lat"]["latency_s"] for r in runs])
        loop = np.concatenate([r["lat"]["num_loops"] > 0 for r in runs])
        ok = work > 0
        for m, color, label in ((ok & ~loop, "0.6", "odometry-only"),
                                (ok & loop, "tab:red", "loop closure")):
            ax.scatter(work[m], lat[m], s=2, c=color,
                       alpha=0.2 if len(runs) > 1 else 0.3, rasterized=True, label=label)
        rho = spearman(work[ok], lat[ok])
        per_seed = []
        for r in runs:
            d = r["lat"]
            o = d["reeliminated"] > 0
            if o.sum() > 2:
                per_seed.append(spearman(d["reeliminated"][o], d["latency_s"][o]))
        if len(per_seed) > 1:
            print("%-24s Spearman(latency, reeliminated) = %.3f pooled, "
                  "%.3f+-%.3f over seeds" % ((g["short"], rho) + mean_std(per_seed)))
        else:
            print("%-24s Spearman(latency, reeliminated) = %.3f" % (g["short"], rho))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("variables re-eliminated per update")
        ax.set_title("%s  (rho=%.2f)" % (g["label"], rho), fontsize=10)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(markerscale=5, loc="upper left")
    axes[0, 0].set_ylabel("update latency (s)")
    save(fig, out_dir, "7_latency_vs_work.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bases", nargs="+",
                    help="dataset group prefixes without the seed suffix, "
                         "e.g. data/loop/loop05 (finds loop05_s0, loop05_s1, ...)")
    ap.add_argument("--out-dir", default="plots")
    ap.add_argument("--budget-ms", type=float, default=100.0,
                    help="real-time latency budget in ms (default 100)")
    ap.add_argument("--acc-min-pose", type=int, default=1000,
                    help="first pose shown in the accuracy-over-time plot (default 1000)")
    ap.add_argument("--sweep", choices=("size", "rate", "span"), default="size",
                    help="which parameter the datasets vary (x-axis of figure 2)")
    ap.add_argument("--x-values", type=float, nargs="+", default=None,
                    help="x value per group, same order as the prefixes "
                         "(overrides values from the meta files)")
    ap.add_argument("--x-label", default=None, help="x-axis label for figure 2")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="only use these seed numbers (default: all found)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    budget = a.budget_ms / 1000.0

    cmap = plt.get_cmap("tab10")
    found = discover_groups(a.bases, set(a.seeds) if a.seeds else None)
    groups = [make_group(prefix, seeded, cmap(i % 10))
              for i, (prefix, seeded) in enumerate(found)]
    groups = [g for g in groups if g["runs"]]
    if not groups:
        ap.error("no datasets found for the given prefixes")
    for g in groups:
        print("group %-30s seeds: %s" % (g["short"],
              ", ".join(str(r["seed"]) for r in g["runs"])))
        for r in g["runs"]:
            if r["lat"] is None:
                print("warning: no latency CSV for", r["base"])

    # figure 2: pick the x variable for the sweep
    x_key = {"size": "poses_run", "rate": "rate", "span": "span_mid"}[a.sweep]
    default_label = {"size": "dataset (poses processed)",
                     "rate": "loop-closure rate",
                     "span": "loop-closure span (poses, range midpoint)"}[a.sweep]
    x_log = {"size": None, "rate": False, "span": True}[a.sweep]
    if a.x_values is not None:
        if len(a.x_values) != len(groups):
            ap.error("--x-values needs one value per dataset group (%d given, %d groups)"
                     % (len(a.x_values), len(groups)))
        for g, v in zip(groups, a.x_values):
            g[x_key] = v
    elif a.sweep != "size" and any(g[x_key] is None for g in groups):
        print("warning: no %s found in the meta files; pass --x-values. "
              "Falling back to size/categorical x." % x_key)

    plot_latency_vs_pose(groups, a.out_dir, budget)
    plot_latency_summary(groups, a.out_dir, budget, x_key=x_key,
                         x_label=a.x_label or default_label, x_log=x_log)
    plot_accuracy_vs_batch(groups, a.out_dir)
    plot_accuracy_over_time(groups, a.out_dir, a.acc_min_pose)
    plot_latency_vs_span(groups, a.out_dir)
    plot_memory(groups, a.out_dir)
    plot_latency_vs_work(groups, a.out_dir)


if __name__ == "__main__":
    main()