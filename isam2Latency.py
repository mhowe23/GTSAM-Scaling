'''
iSAM2 per-update latency harness for 2D (SE2) g2o pose graphs.

Feeds the graph one pose at a time: for pose k, every edge whose later
endpoint is k (the odometry edge plus any loop closures) goes into a single
isam.update() call. Only that update call is timed.

Outputs (prefix defaults to <g2o path without extension>_isam):
  <prefix>_latency.csv   pose,num_factors,num_loops,max_span,latency_s,
                         relinearized,reeliminated,cliques
  <prefix>_accuracy.csv  pose,num_factors,error            (only with --eval-every N)
  <prefix>_progress.csv  pose,rss_gb,sys_avail_gb,wall_s   (memory and wall-time log)
  <prefix>_tree.csv      pose,cliques,max_frontals,max_clique_vars,mean_clique_vars,
                         nnz_R,nnz_info_upper,fill_in      (only with --tree-every N)
  <prefix>_run.json      settings and environment of this run
  <prefix>_result.g2o    final iSAM2 estimate (only if the run completes)

The last three columns of the latency CSV come from the ISAM2Result of each update and
are read after the timed call, so they do not affect the timing:
  relinearized   variables relinearized in this update (nonzero only on relinearization
                 steps, which happen at most every --relin-skip updates)
  reeliminated   variables re-eliminated in this update (the per-update work measure)
  cliques        number of cliques in the Bayes tree after the update
A value of -1 means this GTSAM build does not expose that getter.

Tree statistics (--tree-every N) dump the Bayes tree with isam.saveGraph() every N poses
(untimed) and count clique sizes. Variables are 3-dof poses. nnz_R is the number of
nonzeros in the Bayes tree's R factor, nnz_info_upper the nonzeros in the upper triangle of
the information matrix before elimination (6 per pose + 9 per edge), and fill_in their
difference (nonzeros created by elimination). The dump can be slow and large on big trees,
so use a coarse interval (for example 2000) and try --max-poses 300 --tree-every 100 first.

Crash safety:
  * CSV rows are written as they are produced and flushed every --flush-every
    poses, so an interrupted or crashed run keeps everything up to that point.
  * --min-free-gb stops the run cleanly when system available memory drops below
    the limit, instead of letting the OS run out of memory. Needs psutil
    (included in the Pixi gtsam environment; otherwise `pip install psutil`).
  * --max-poses N processes only the first N poses.
  * Ctrl+C stops cleanly and keeps the data written so far.

Run with:
    python3 isam2Latency.py data/size/M3500_g2o.g2o
    python3 isam2Latency.py data/size/size50k.g2o --eval-every 1000 --min-free-gb 2
    python3 isam2Latency.py data/loop/loop25_s0.g2o --tree-every 2000
    caffeinate -i python3 isam2Latency.py data/size/size50k.g2o --min-free-gb 2   # keep the Mac awake

Notes:
  * eval every 100 for M3500 and 5k, eval every 500 for 20k, eval every 1000 50k
  * Full 3x3 information matrices are used (g2o order I11 I12 I13 I22 I23 I33).
  * An edge counts as odometry if |i - j| == 1, otherwise as a loop closure.
  * The prior on pose 0 matches batchSolver.py (identity, sigma 1e-6).
'''
import argparse
import csv
import json
import os
import platform
import re
import sys
import time
from collections import defaultdict

import numpy as np
import gtsam

try:
    import psutil
except ImportError:
    psutil = None


def parse_g2o(path):
    """Return ({later_idx: [(i, j, Pose2 meas, info6)]}, num_poses)."""
    by_later = defaultdict(list)
    n = 0
    with open(path) as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "VERTEX_SE2":
                n = max(n, int(tok[1]) + 1)
            elif tok[0] == "EDGE_SE2":
                i, j = int(tok[1]), int(tok[2])
                meas = gtsam.Pose2(float(tok[3]), float(tok[4]), float(tok[5]))
                info = tuple(float(t) for t in tok[6:12])
                by_later[max(i, j)].append((i, j, meas, info))
    if by_later:
        n = max(n, max(by_later) + 1)
    return by_later, n


def info_model(info, cache):
    """Gaussian noise model from the 6 upper-triangle information entries."""
    m = cache.get(info)
    if m is None:
        i11, i12, i13, i22, i23, i33 = info
        mat = np.array([[i11, i12, i13],
                        [i12, i22, i23],
                        [i13, i23, i33]])
        m = gtsam.noiseModel.Gaussian.Information(mat)
        cache[info] = m
    return m


def get_pose(isam, key):
    """Current estimate of one pose."""
    try:
        return isam.calculateEstimatePose2(key)
    except AttributeError:  # fallback for builds without the typed accessor (slow, O(n))
        return isam.calculateEstimate().atPose2(key)


def mem_stats():
    """(process memory GB, system available GB or None).

    With psutil: current RSS and system available memory.
    Without psutil: peak RSS from getrusage, and no system figure.
    """
    if psutil is not None:
        return (psutil.Process().memory_info().rss / 1e9,
                psutil.virtual_memory().available / 1e9)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1.0 if sys.platform == "darwin" else 1024.0  # bytes on macOS, KB on Linux
    return peak * scale / 1e9, None


def result_counts(res):
    """(variables relinearized, variables re-eliminated, cliques in tree) from an
    ISAM2Result; -1 for any getter this GTSAM build does not expose."""
    out = []
    for name in ("getVariablesRelinearized", "getVariablesReeliminated", "getCliques"):
        fn = getattr(res, name, None)
        try:
            out.append(int(fn()) if fn is not None else -1)
        except Exception:  # noqa: BLE001
            out.append(-1)
    return out


LABEL = re.compile(r'\[label="([^"]*)"\]')


def tree_stats(isam, dot_path):
    """Clique statistics from a graphviz dump of the Bayes tree (3-dof pose variables).
    Each node label is expected to look like 'frontals : separators'."""
    isam.saveGraph(dot_path)
    fr, sp = [], []
    with open(dot_path) as f:
        for line in f:
            m = LABEL.search(line)
            if m:
                front, _, parents = m.group(1).partition(" : ")
                fr.append(sum(1 for t in front.split(",") if t.strip()))
                sp.append(sum(1 for t in parents.split(",") if t.strip()))
    if not fr:
        raise ValueError("no cliques found in the dot dump (unexpected format)")
    fr, sp = np.array(fr), np.array(sp)
    nnz_r = int(np.sum((3 * fr) * (3 * fr + 1) // 2 + 9 * fr * sp))   # nonzeros in R
    return {"cliques": len(fr), "max_frontals": int(fr.max()),
            "max_clique_vars": int((fr + sp).max()),
            "mean_clique_vars": float((fr + sp).mean()), "nnz_r": nnz_r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("g2o")
    ap.add_argument("--relin-thresh", type=float, default=0.1)
    ap.add_argument("--relin-skip", type=int, default=10)
    ap.add_argument("--factorization", default="CHOLESKY", choices=["CHOLESKY", "QR"])
    ap.add_argument("--no-cache-linearized", action="store_true",
                    help="disable iSAM2's cache of linearized factors (saves memory, may cost time)")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="record full-graph error of the current estimate every N poses "
                         "(untimed; 0 = off)")
    ap.add_argument("--tree-every", type=int, default=0,
                    help="every N poses, dump the Bayes tree (untimed) and log clique and "
                         "fill-in statistics to <prefix>_tree.csv (0 = off)")
    ap.add_argument("--flush-every", type=int, default=100,
                    help="flush CSVs and check memory every N poses")
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="stop cleanly if system available memory falls below this (0 = off)")
    ap.add_argument("--max-poses", type=int, default=0, help="process only the first N poses")
    ap.add_argument("--out-prefix", default=None)
    a = ap.parse_args()

    prefix = a.out_prefix or (os.path.splitext(a.g2o)[0] + "_isam")
    by_later, n = parse_g2o(a.g2o)
    n_run = min(n, a.max_poses) if a.max_poses > 0 else n

    if a.min_free_gb > 0 and psutil is None:
        print("warning: psutil not installed, so the --min-free-gb guard is disabled")

    params = gtsam.ISAM2Params()
    params.setRelinearizeThreshold(a.relin_thresh)
    params.relinearizeSkip = a.relin_skip
    params.setFactorization(a.factorization)
    if a.no_cache_linearized:
        try:
            params.cacheLinearizedFactors = False
        except AttributeError:
            print("warning: this GTSAM build does not expose cacheLinearizedFactors; ignoring")
    isam = gtsam.ISAM2(params)

    # settings and environment of this run, in its own file (the generator's _meta.json
    # is never touched)
    with open(prefix + "_run.json", "w") as f:
        json.dump({
            "gtsam_version": getattr(gtsam, "__version__", "unknown"),
            "relin_thresh": a.relin_thresh, "relin_skip": a.relin_skip,
            "factorization": a.factorization,
            "cache_linearized": not a.no_cache_linearized,
            "eval_every": a.eval_every, "tree_every": a.tree_every,
            "num_poses_run": n_run, "machine": platform.platform(),
            "free_gb_at_start": mem_stats()[1],
        }, f, indent=2)

    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6] * 3))
    noise_cache = {}
    full_graph = gtsam.NonlinearFactorGraph()
    latencies = []
    stopped = None
    k = -1

    lat_f = open(prefix + "_latency.csv", "w", newline="")
    prog_f = open(prefix + "_progress.csv", "w", newline="")
    acc_f = open(prefix + "_accuracy.csv", "w", newline="") if a.eval_every else None
    tree_f = open(prefix + "_tree.csv", "w", newline="") if a.tree_every else None
    lat_w, prog_w = csv.writer(lat_f), csv.writer(prog_f)
    lat_w.writerow(["pose", "num_factors", "num_loops", "max_span", "latency_s",
                    "relinearized", "reeliminated", "cliques"])
    prog_w.writerow(["pose", "rss_gb", "sys_avail_gb", "wall_s"])
    acc_w = None
    if acc_f:
        acc_w = csv.writer(acc_f)
        acc_w.writerow(["pose", "num_factors", "error"])
    tree_w = None
    if tree_f:
        if not hasattr(isam, "saveGraph"):
            print("warning: this GTSAM build has no ISAM2.saveGraph; --tree-every ignored")
            tree_f.close()
            tree_f = None
        else:
            tree_w = csv.writer(tree_f)
            tree_w.writerow(["pose", "cliques", "max_frontals", "max_clique_vars",
                             "mean_clique_vars", "nnz_R", "nnz_info_upper", "fill_in"])

    t_start = time.perf_counter()
    try:
        for k in range(n_run):
            graph = gtsam.NonlinearFactorGraph()
            values = gtsam.Values()
            edges = by_later.get(k, [])

            if k == 0:
                graph.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(0, 0, 0), prior_noise))
                values.insert(0, gtsam.Pose2(0, 0, 0))
            else:
                # Initial guess: previous estimate composed with odometry (untimed).
                prev = get_pose(isam, k - 1)
                guess = prev
                for i, j, meas, _ in edges:
                    if i == k - 1 and j == k:
                        guess = prev.compose(meas)
                        break
                    if i == k and j == k - 1:
                        guess = prev.compose(meas.inverse())
                        break
                values.insert(k, guess)

            spans = []
            for i, j, meas, info in edges:
                graph.add(gtsam.BetweenFactorPose2(i, j, meas, info_model(info, noise_cache)))
                if abs(i - j) != 1:
                    spans.append(abs(i - j))

            full_graph.push_back(graph)

            t0 = time.perf_counter()
            res = isam.update(graph, values)
            dt = time.perf_counter() - t0
            latencies.append(dt)
            relin, reelim, ncliques = result_counts(res)   # untimed
            lat_w.writerow([k, graph.size(), len(spans), max(spans) if spans else 0, dt,
                            relin, reelim, ncliques])

            if acc_w and (k % a.eval_every == 0 or k == n_run - 1):
                acc_w.writerow([k, full_graph.size(),
                                full_graph.error(isam.calculateEstimate())])
                acc_f.flush()

            if tree_w and (k % a.tree_every == 0 or k == n_run - 1):
                try:
                    ts = tree_stats(isam, prefix + "_tree.dot")
                except Exception as exc:  # noqa: BLE001
                    print("warning: tree dump failed at pose %d (%s); disabling tree log"
                          % (k, exc))
                    tree_w = None
                else:
                    # edges = factors minus the prior; 3-dof poses
                    nnz_lam = 6 * (k + 1) + 9 * (full_graph.size() - 1)
                    tree_w.writerow([k, ts["cliques"], ts["max_frontals"],
                                     ts["max_clique_vars"], "%.2f" % ts["mean_clique_vars"],
                                     ts["nnz_r"], nnz_lam, ts["nnz_r"] - nnz_lam])
                    tree_f.flush()

            if k % a.flush_every == 0 or k == n_run - 1:
                lat_f.flush()
                rss, avail = mem_stats()
                prog_w.writerow([k, "%.3f" % rss,
                                 "" if avail is None else "%.3f" % avail,
                                 "%.1f" % (time.perf_counter() - t_start)])
                prog_f.flush()
                if k % 1000 == 0:
                    print("pose %d / %d  last update %.4fs  rss %.2f GB%s"
                          % (k, n_run, dt, rss,
                             "" if avail is None else "  free %.2f GB" % avail))
                if avail is not None and a.min_free_gb > 0 and avail < a.min_free_gb:
                    stopped = ("low memory: %.2f GB available < %.2f GB limit at pose %d"
                               % (avail, a.min_free_gb, k))
                    break
    except KeyboardInterrupt:
        stopped = "interrupted at pose %d" % k
    finally:
        lat_f.close()
        prog_f.close()
        if acc_f:
            acc_f.close()
        if tree_f:
            tree_f.close()
        if os.path.exists(prefix + "_tree.dot"):
            os.remove(prefix + "_tree.dot")

    if latencies:
        lat = np.array(latencies)
        print("\nposes run %d / %d  updates %d  timed total %.2fs  wall %.1fs"
              % (len(lat), n, len(lat), lat.sum(), time.perf_counter() - t_start))
        print("latency (s): mean %.5f  median %.5f  p95 %.5f  p99 %.5f  max %.5f"
              % (lat.mean(), np.median(lat), np.percentile(lat, 95),
                 np.percentile(lat, 99), lat.max()))

    if stopped:
        print("STOPPED EARLY (%s)." % stopped)
        print("CSVs hold every completed update; no final result file was written.")
        return

    est = isam.calculateEstimate()
    print("final full-graph error %.6g" % full_graph.error(est))
    gtsam.writeG2o(full_graph, est, prefix + "_result.g2o")
    print("wrote %s_latency.csv, %s_progress.csv, %s_result.g2o%s%s"
          % (prefix, prefix, prefix,
             ", %s_accuracy.csv" % prefix if acc_f else "",
             ", %s_tree.csv" % prefix if tree_f else ""))


if __name__ == "__main__":
    main()