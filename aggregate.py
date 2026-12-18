'''
Aggregate iSAM2 latency across seeds for one sweep directory.

Run with:
    python3 aggregate.py data/loop plots/loop/allSeeds
    python3 aggregate.py data/span plots/span/allSeeds
    python3 aggregate.py data/size plots/size/allSeeds

Expects files named <condition>_s<seed>_isam_latency.csv and
<condition>_s<seed>_meta.json (for example loop0.25_s3). Runs are grouped by
condition (name with the _s<seed> suffix removed).

For each complete run it takes the loop-closure updates in the last half of
the run (steady state), computes their median and p95, then plots the mean
across seeds against the mean realized closure rate. Error bars are the
min-max over seeds (not confidence intervals).

Runs that stopped early (for example by --min-free-gb) are skipped and
reported, so they are never averaged in silently.

Use it for the rate sweep. For span or size sweeps all conditions share
about the same realized rate, so change the x variable (span_min or
num_poses from the meta file) or just read the printed table.
'''
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    """Structured array from a CSV with a header row, or None if empty."""
    d = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, invalid_raise=False))
    return d if d.size else None


def save(fig, out_dir, fname, rect=None):
    if rect:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def main(type_dir, out_png, budget=0.1):
    os.makedirs(out_png, exist_ok=True)
    groups = defaultdict(list)   # condition -> [(realized rate, median, p95)]
    for lat_path in sorted(glob.glob(os.path.join(type_dir, "*_s*_isam_latency.csv"))):
        base = lat_path[:-len("_isam_latency.csv")]
        name = os.path.basename(base)
        cond = re.sub(r"_s\d+$", "", name)

        d = load(lat_path)
        if d is None:
            continue
        meta_path = base + "_meta.json"
        if not os.path.exists(meta_path):
            print("skipping %s: no meta file" % name)
            continue
        with open(meta_path) as f:
            meta = json.load(f)

        complete = d["pose"].max() + 1 >= meta["num_poses"]
        if not complete:
            print("skipping %s: stopped early at pose %d" % (name, d["pose"].max()))
            continue

        loop = d["num_loops"] > 0
        late = d["pose"] >= d["pose"].max() / 2      # steady-state window
        sel = loop & late
        if not sel.any():
            continue
        lat = d["latency_s"][sel]
        groups[cond].append((meta["realized_closure_rate"], np.median(lat),
                             np.percentile(lat, 95)))

    if not groups:
        print("no complete runs with loop-closure updates found in", type_dir)
        return

    conds = sorted(groups, key=lambda c: np.mean([r for r, _, _ in groups[c]]))
    x = np.array([np.mean([r for r, _, _ in groups[c]]) for c in conds])

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for col, idx, color in (("median", 1, "tab:blue"), ("p95", 2, "tab:orange")):
        vals = [np.array([g[idx] for g in groups[c]]) for c in conds]
        mean = np.array([v.mean() for v in vals])
        lo = mean - np.array([v.min() for v in vals])
        hi = np.array([v.max() for v in vals]) - mean
        ax.errorbar(x, mean, yerr=[lo, hi], marker="o", capsize=3, color=color, label=col)
    for c, xi in zip(conds, x):
        ax.annotate("%s (n=%d)" % (c, len(groups[c])), xy=(xi, 0.02),
                    xycoords=("data", "axes fraction"), rotation=90, fontsize=7,
                    va="bottom")
    ax.axhline(budget, color="0.3", ls=":", label="budget")
    ax.set_yscale("log")
    ax.set_xlabel("realized loop-closure rate")
    ax.set_ylabel("loop-closure update latency, last half of run (s)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, out_png, "allSeeds.png")

    print("\n%-20s %6s %10s %14s %14s" % ("condition", "seeds", "rate", "median (mean)", "p95 (mean)"))
    for c in conds:
        print("%-20s %6d %10.4f %14.2e %14.2e"
              % (c, len(groups[c]),
                 np.mean([g[0] for g in groups[c]]),
                 np.mean([g[1] for g in groups[c]]),
                 np.mean([g[2] for g in groups[c]])))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 aggregate.py <type_dir> <out_png>")
    main(sys.argv[1], sys.argv[2])