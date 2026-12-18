'''
Plot iSAM2 / batch results for one or more datasets.

Run with (pick the sweep that matches what you varied):
    python3 plotResults.py data/size/size5k_s0 data/size/size20k_s0 data/size/size50k_s0 \
        --out-dir plots/size/size_s0 --sweep size
    python3 plotResults.py data/loop/loop05_s0 data/loop/loop25_s0 data/loop/loop50_s0 \
        --out-dir plots/loop/loop_s0 --sweep rate --x-values 0.05 0.25 0.50
    python3 plotResults.py data/span/spanShort_s0 data/span/spanMedium_s0 data/span/spanLong_s0 \
        --out-dir plots/span/span0 --sweep span --x-values 52 500 2600

Each argument is a dataset base path (the g2o path without ".g2o"). For base B:
  B_isam_latency.csv, B_isam_accuracy.csv, B_isam_progress.csv   (from isam2Latency.py)
  B.g2o, B_isam_result.g2o, B_batch_result.g2o                    (for accuracy vs batch)
  B_meta.json                                                      (marks a synthetic graph)
Missing files are skipped. A run counts as partial when it processed fewer poses
than the graph has (from B_meta.json, or by counting VERTEX_SE2 lines in B.g2o).

Options:
  --budget-ms X              real-time budget drawn on figures 1 and 2 and used for
                             the "% over budget" column (default 100 ms).
  --acc-min-pose N           start figure 4 at pose N to skip small-prefix noise
                             (default 1000).
  --sweep {size,rate,span}   what the datasets vary; sets the x-axis of figure 2.
  --x-values V [V ...]       explicit x value per dataset (same order as the bases).
                             Overrides anything read from B_meta.json.
  --x-label TEXT             override the x-axis label of figure 2.

Figures (PNG in --out-dir):
  1_latency_vs_pose.png      per-update latency with binned median / p95 trend lines
  2_latency_summary.png      latency percentiles vs swept parameter, loop vs odometry updates
  3_accuracy_vs_batch.png    final cost gap and position RMSE, iSAM2 vs batch
  4_accuracy_over_time.png   error / expected optimum vs pose (synthetic graphs only)
  5_latency_vs_span.png      loop-closure latency vs span, with steady-state median
  6_memory_vs_pose.png       process memory and system available memory vs pose
'''
import argparse
import json
import math
import os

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


def load_dataset(base, color):
    name = os.path.basename(base)
    lat = load_csv(base + "_isam_latency.csv")
    poses_run = int(lat["pose"].max()) + 1 if lat is not None else 0
    total = total_poses(base)
    if total:
        complete = poses_run >= total
    else:
        complete = os.path.exists(base + "_isam_result.g2o")
    short = pretty_name(name)
    if complete:
        label = short
    else:
        label = "%s (partial: %s of %s poses)" % (
            short, format(poses_run, ","), format(total, ",") if total else "?")

    # swept-parameter values, if the meta file has them (key names are guesses;
    # use --x-values if yours differ)
    meta = load_meta(base)
    rate = first_key(meta, ("effective_loop_rate", "realized_closure_rate",
                        "target_closure_rate", "loop_closure_rate", "rate"))
    lo = first_key(meta, ("span_min", "min_span", "span_lo"))
    hi = first_key(meta, ("span_max", "max_span", "span_hi"))
    span_mid = 0.5 * (lo + hi) if lo is not None and hi is not None else None

    return {
        "base": base, "name": name, "short": short, "label": label, "color": color,
        "lat": lat,
        "acc": load_csv(base + "_isam_accuracy.csv"),
        "prog": load_csv(base + "_isam_progress.csv"),
        "synthetic": os.path.exists(base + "_meta.json"),
        "complete": complete, "poses_run": poses_run, "total": total,
        "rate": rate, "span_mid": span_mid,
    }


def range_text(ranges):
    return ", ".join("%d-%d" % r for r in ranges)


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


def rolling_median(y, w=9):
    out = np.full(y.shape, np.nan)
    h = w // 2
    for i in range(y.size):
        seg = y[max(0, i - h): i + h + 1]
        seg = seg[~np.isnan(seg)]
        if seg.size:
            out[i] = np.median(seg)
    return out


def stats_of(lat):
    if lat.size == 0:
        return None
    return {"median": np.median(lat), "p95": np.percentile(lat, 95),
            "p99": np.percentile(lat, 99), "max": lat.max()}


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
def plot_latency_vs_pose(sets, out_dir, budget):
    sets = [s for s in sets if s["lat"] is not None]
    if not sets:
        return
    fig, axes = plt.subplots(len(sets), 1, figsize=(10, 2.6 * len(sets) + 0.8),
                             squeeze=False, sharey=True)
    for ax, s in zip(axes[:, 0], sets):
        d = s["lat"]
        pose, lat = d["pose"], d["latency_s"]
        loop = d["num_loops"] > 0
        ax.scatter(pose[~loop], lat[~loop], s=1.5, c="0.65", alpha=0.4,
                   rasterized=True, label="odometry-only update")
        ax.scatter(pose[loop], lat[loop], s=1.5, c="tab:red", alpha=0.25,
                   rasterized=True, label="loop-closure update")
        nb = max(10, min(100, s["poses_run"] // 100))
        cx, cy = binned(pose[loop], lat[loop], nb, 50)
        ax.plot(cx, cy, color="darkred", lw=1.8, label="loop-closure median")
        cx, cy = binned(pose[loop], lat[loop], nb, 95)
        ax.plot(cx, cy, color="darkred", lw=1.4, ls="--", label="loop-closure p95")
        cx, cy = binned(pose[~loop], lat[~loop], nb, 50)
        ax.plot(cx, cy, color="0.25", lw=1.6, label="odometry-only median")
        ax.axhline(budget, color="tab:blue", ls=":", lw=1.3,
                   label="budget (%g ms)" % (budget * 1000))
        ax.set_yscale("log")
        ax.set_title(s["label"])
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
        lh.set_alpha(1)
    save(fig, out_dir, "1_latency_vs_pose.png", rect=[0, 0, 1, 1 - 0.6 / (2.6 * len(sets) + 0.8)])


# ---------- 2. latency summary vs swept parameter ----------
def plot_latency_summary(sets, out_dir, budget, x_key="poses_run",
                         x_label=None, x_log=None):
    sets = [s for s in sets if s["lat"] is not None]
    if not sets:
        return

    def x_of(s):
        v = s.get(x_key)
        return float(v) if v is not None else float(s["poses_run"])

    # sort by the swept parameter (falls back to size where it is missing)
    sets = sorted(sets, key=x_of)

    def row(label, kind, lat):
        st = stats_of(lat)
        if st is None:
            print("%-40s %-22s %8d %s" % (label, kind, 0, "(no updates)"))
            return
        print("%-40s %-22s %8d %10.2e %10.2e %10.2e %10.2e %10.1f %9.2f"
              % (label, kind, lat.size, st["median"], st["p95"], st["p99"], st["max"],
                 lat.sum(), 100.0 * np.mean(lat > budget)))

    print("\n%-40s %-22s %8s %10s %10s %10s %10s %10s %9s"
          % ("dataset", "updates", "count", "median", "p95", "p99", "max", "total",
             "%>budget"))
    groups = {"loop": [], "odom": []}
    for s in sets:
        d = s["lat"]
        lat = d["latency_s"]
        loop = d["num_loops"] > 0
        row(s["label"], "all", lat)
        row(s["label"], "loop closure", lat[loop])
        row(s["label"], "odometry only", lat[~loop])
        groups["loop"].append(stats_of(lat[loop]))
        groups["odom"].append(stats_of(lat[~loop]))

    # ---- choose x positions ----
    xv = np.array([x_of(s) for s in sets], dtype=float)
    numeric = len(xv) > 1 and len(np.unique(xv)) == len(xv)
    if numeric:
        x = xv
        if x_log is None:                       # auto: log if spread > 10x
            x_log = bool(xv.min() > 0 and xv.max() / xv.min() > 10)
        if x_key == "poses_run":
            ticks = ["%s%s\n%s" % (s["short"], "" if s["complete"] else "*",
                                   KFMT(s["poses_run"], None)) for s in sets]
        else:
            ticks = ["%s\n%g" % (s["short"], v) for s, v in zip(sets, xv)]
    else:                                        # categorical fallback
        x = np.arange(len(sets), dtype=float)
        x_log = False
        ticks = [s["short"] for s in sets]

    colors = {"median": "tab:blue", "p95": "tab:orange",
              "p99": "tab:green", "max": "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "loop", "Loop-closure updates"),
                           (axes[1], "odom", "Odometry-only updates")):
        for stat, marker in (("median", "o"), ("p95", "s"), ("p99", "^"), ("max", "v")):
            vals = np.array([st[stat] if st else np.nan for st in groups[key]])
            ax.plot(x, vals, marker=marker, color=colors[stat], label=stat)
        # shaded median-to-p95 band
        med = np.array([st["median"] if st else np.nan for st in groups[key]])
        p95 = np.array([st["p95"] if st else np.nan for st in groups[key]])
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
    if any(not s["complete"] for s in sets):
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


def plot_accuracy_vs_batch(sets, out_dir):
    rows = []
    for s in sets:
        r = accuracy_vs_batch(s["base"])
        if r is not None:
            rows.append((s, r[0], r[1]))
    if not rows:
        print("skipping accuracy vs batch: no dataset has both result files")
        return
    print("\n%-24s %14s %14s" % ("dataset", "cost gap (%)", "pos RMSE"))
    for s, gap, rmse in rows:
        print("%-24s %14.4f %14.4g" % (s["short"], 100 * gap, rmse))

    names = [s["short"] for s, _, _ in rows]
    colors = [s["color"] for s, _, _ in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, vals, ylabel, title, fmt in (
            (a1, [100 * g for _, g, _ in rows], "cost gap vs batch (%)",
             "Final cost: (iSAM2 - batch) / batch", "%.2f%%"),
            (a2, [r for _, _, r in rows], "position RMSE vs batch",
             "Per-pose position difference", "%.4f")):
        bars = ax.bar(names, vals, color=colors)
        for bar, (s, _, _) in zip(bars, rows):
            if not s["synthetic"]:
                bar.set_hatch("//")
        try:
            ax.bar_label(bars, fmt=fmt, fontsize=9, padding=2)
        except AttributeError:  # matplotlib < 3.4
            pass
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.margins(y=0.15)
    if any(not s["synthetic"] for s, _, _ in rows):
        fig.text(0.5, 0.01, "Hatched = real dataset (different scale and noise; "
                 "its RMSE is not comparable with the synthetic graphs)",
                 ha="center", fontsize=9, color="0.3")
        save(fig, out_dir, "3_accuracy_vs_batch.png", rect=[0, 0.05, 1, 1])
    else:
        save(fig, out_dir, "3_accuracy_vs_batch.png")


# ---------- 4. accuracy over time ----------
def plot_accuracy_over_time(sets, out_dir, min_pose):
    """Normalized by the expected optimum 0.5*3*(edges - poses), which is valid only
    when the measurement noise matches the stated covariances (synthetic graphs)."""
    sets = [s for s in sets if s["acc"] is not None and s["synthetic"]]
    if not sets:
        print("skipping accuracy over time: no synthetic dataset with an accuracy CSV")
        return
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for s in sets:
        d = s["acc"]
        poses = d["pose"] + 1
        edges = d["num_factors"] - 1  # exclude the prior
        expected = 1.5 * (edges - poses)
        m = (expected > 0) & (d["pose"] >= min_pose)
        ax.plot(d["pose"][m], d["error"][m] / expected[m], marker=".", ms=5,
                color=s["color"], label=s["label"])
    ax.axhline(1.0, color="k", lw=0.8, ls="--", label="expected optimum")
    ax.set_xlabel("pose index")
    ax.set_ylabel("error / expected optimum")
    ax.set_title("iSAM2 accuracy over time (1.0 = statistically optimal)")
    ax.xaxis.set_major_formatter(KFMT)
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, out_dir, "4_accuracy_over_time.png")


# ---------- 5. latency vs loop span ----------
def plot_latency_vs_span(sets, out_dir):
    sets = [s for s in sets if s["lat"] is not None and (s["lat"]["num_loops"] > 0).any()]
    if not sets:
        return
    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 4.4), squeeze=False)
    for ax, s in zip(axes[0], sets):
        d = s["lat"]
        m = d["num_loops"] > 0
        span, lat, pose = d["max_span"][m], d["latency_s"][m], d["pose"][m]
        sc = ax.scatter(span, lat, c=pose, s=3, alpha=0.4, cmap="viridis", rasterized=True)
        late = pose >= s["poses_run"] / 2
        cx, cy = binned(span[late], lat[late], 20, 50)
        ax.plot(cx, cy, color="k", lw=2, label="median, last half of run")
        ax.set_yscale("log")
        ax.set_xlabel("loop-closure span (poses)")
        ax.set_title(s["label"], fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, which="major", alpha=0.3)
        cb = fig.colorbar(sc, ax=ax, format=KFMT)
        cb.set_label("pose index")
        cb.solids.set_alpha(1)
    axes[0, 0].set_ylabel("update latency (s)")
    save(fig, out_dir, "5_latency_vs_span.png")


# ---------- 6. memory vs pose ----------
def plot_memory(sets, out_dir):
    sets = [s for s in sets if s["prog"] is not None]
    if not sets:
        print("skipping memory plot: no progress CSVs")
        return
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for s in sets:
        p = s["prog"]
        for ax, col in ((a1, "rss_gb"), (a2, "sys_avail_gb")):
            y = p[col].astype(float)
            if np.all(np.isnan(y)):
                continue
            ax.plot(p["pose"], y, color=s["color"], lw=0.7, alpha=0.35)
            ax.plot(p["pose"], rolling_median(y), color=s["color"], lw=2, label=s["label"])
    a1.set_ylabel("process RSS (GB)")
    a1.set_title("iSAM2 memory (thin: raw, thick: rolling median)\n"
                 "RSS understates true usage under macOS memory pressure", fontsize=11)
    a2.set_ylabel("system available (GB)")
    a2.set_xlabel("pose index")
    a2.xaxis.set_major_formatter(KFMT)
    for ax in (a1, a2):
        ax.grid(True, alpha=0.3)
    a1.legend()
    save(fig, out_dir, "6_memory_vs_pose.png")


# ---------- 7. latency vs work done ----------
def plot_latency_vs_work(sets, out_dir):
    sets = [s for s in sets if s["lat"] is not None
            and "reeliminated" in (s["lat"].dtype.names or ())
            and (s["lat"]["reeliminated"] > 0).any()]
    if not sets:
        print("skipping latency vs work: no CSV has a reeliminated column")
        return

    def spearman(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return np.corrcoef(ra, rb)[0, 1]

    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 4.4),
                             squeeze=False, sharey=True)
    for ax, s in zip(axes[0], sets):
        d = s["lat"]
        ok = d["reeliminated"] > 0
        loop = d["num_loops"] > 0
        for m, color, label in ((ok & ~loop, "0.6", "odometry-only"),
                                (ok & loop, "tab:red", "loop closure")):
            ax.scatter(d["reeliminated"][m], d["latency_s"][m], s=2, c=color,
                       alpha=0.3, rasterized=True, label=label)
        rho = spearman(d["reeliminated"][ok], d["latency_s"][ok])
        print("%-24s Spearman(latency, reeliminated) = %.3f" % (s["short"], rho))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("variables re-eliminated per update")
        ax.set_title("%s  (rho=%.2f)" % (s["label"], rho), fontsize=10)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(markerscale=5, loc="upper left")
    axes[0, 0].set_ylabel("update latency (s)")
    save(fig, out_dir, "7_latency_vs_work.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bases", nargs="+", help="dataset base paths, e.g. data/size5k")
    ap.add_argument("--out-dir", default="plots")
    ap.add_argument("--budget-ms", type=float, default=100.0,
                    help="real-time latency budget in ms (default 100)")
    ap.add_argument("--acc-min-pose", type=int, default=1000,
                    help="first pose shown in the accuracy-over-time plot (default 1000)")
    ap.add_argument("--sweep", choices=("size", "rate", "span"), default="size",
                    help="which parameter the datasets vary (x-axis of figure 2)")
    ap.add_argument("--x-values", type=float, nargs="+", default=None,
                    help="x value per dataset, same order as the bases "
                         "(overrides values from the meta files)")
    ap.add_argument("--x-label", default=None, help="x-axis label for figure 2")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    budget = a.budget_ms / 1000.0

    cmap = plt.get_cmap("tab10")
    sets = [load_dataset(b[:-4] if b.endswith(".g2o") else b, cmap(i % 10))
            for i, b in enumerate(a.bases)]
    for s in sets:
        if s["lat"] is None:
            print("warning: no latency CSV for", s["base"])

    # figure 2: pick the x variable for the sweep
    x_key = {"size": "poses_run", "rate": "rate", "span": "span_mid"}[a.sweep]
    default_label = {"size": "dataset (poses processed)",
                     "rate": "loop-closure rate",
                     "span": "loop-closure span (poses, range midpoint)"}[a.sweep]
    x_log = {"size": None, "rate": False, "span": True}[a.sweep]
    if a.x_values is not None:
        if len(a.x_values) != len(sets):
            ap.error("--x-values needs one value per dataset (%d given, %d datasets)"
                     % (len(a.x_values), len(sets)))
        for s, v in zip(sets, a.x_values):
            s[x_key] = v
    elif a.sweep != "size" and any(s[x_key] is None for s in sets):
        print("warning: no %s found in the meta files; pass --x-values. "
              "Falling back to size/categorical x." % x_key)

    plot_latency_vs_pose(sets, a.out_dir, budget)
    plot_latency_summary(sets, a.out_dir, budget, x_key=x_key,
                         x_label=a.x_label or default_label, x_log=x_log)
    plot_accuracy_vs_batch(sets, a.out_dir)
    plot_accuracy_over_time(sets, a.out_dir, a.acc_min_pose)
    plot_latency_vs_span(sets, a.out_dir)
    plot_memory(sets, a.out_dir)
    plot_latency_vs_work(sets, a.out_dir)


if __name__ == "__main__":
    main()