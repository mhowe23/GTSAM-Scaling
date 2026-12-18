'''
Batch LM reference solver, independent of iSAM2.

The initial guess is built only from the g2o measurements via a two-stage
linear initialization (headings first, then positions)

Run with:
    python3 batchSolver.py data/size/fileName.g2o
    python3 batchSolver.py data//size/fileName.g2o --verbose

Assumes diagonal information matrices with equal x/y translation information
(as genPoseGraphs.py emits).
'''
import argparse
import math
import time
import numpy as np
import gtsam

TWO_PI = 2.0 * math.pi


def parse_g2o_edges(path):
    """Return (num_poses, [(i, j, dx, dy, dth, sigma_t, sigma_r)])."""
    n = 0
    edges = []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "VERTEX_SE2":
                n = max(n, int(tok[1]) + 1)
            elif tok[0] == "EDGE_SE2":
                i, j = int(tok[1]), int(tok[2])
                dx, dy, dth = float(tok[3]), float(tok[4]), float(tok[5])
                # upper triangle row-major: I11 I12 I13 I22 I23 I33
                i11, i33 = float(tok[6]), float(tok[11])
                edges.append((i, j, dx, dy, dth,
                              1.0 / math.sqrt(i11), 1.0 / math.sqrt(i33)))
    return n, edges


def linear_init(n, edges):
    """Two-stage linear initialization using only the edge measurements."""
    cache = {}

    def iso(dim, sigma):
        key = (dim, sigma)
        if key not in cache:
            cache[key] = gtsam.noiseModel.Isotropic.Sigma(dim, sigma)
        return cache[key]

    anchor = {1: iso(1, 1e-6), 2: iso(2, 1e-6)}

    # Odometry-chained headings, used only to pick the 2*pi branch of each
    # loop-closure heading difference.
    th0 = np.zeros(n)
    for i, j, _, _, dth, _, _ in sorted((e for e in edges if e[1] == e[0] + 1),
                                        key=lambda e: e[1]):
        th0[j] = th0[i] + dth

    # Stage 1: headings. theta_j - theta_i = dth + 2*pi*k
    g = gtsam.GaussianFactorGraph()
    g.add(0, np.eye(1), np.zeros(1), anchor[1])
    for i, j, _, _, dth, _, sr in edges:
        k = round((th0[j] - th0[i] - dth) / TWO_PI)
        g.add(i, -np.eye(1), j, np.eye(1), np.array([dth + TWO_PI * k]), iso(1, sr))
    sol = g.optimize()
    theta = np.array([sol.at(k)[0] for k in range(n)])

    # Stage 2: positions. p_j - p_i = R(theta_i) * t_ij
    g = gtsam.GaussianFactorGraph()
    g.add(0, np.eye(2), np.zeros(2), anchor[2])
    for i, j, dx, dy, _, st, _ in edges:
        c, s = math.cos(theta[i]), math.sin(theta[i])
        b = np.array([c * dx - s * dy, s * dx + c * dy])
        g.add(i, -np.eye(2), j, np.eye(2), b, iso(2, st))
    sol = g.optimize()

    init = gtsam.Values()
    for k in range(n):
        p = sol.at(k)
        init.insert(k, gtsam.Pose2(float(p[0]), float(p[1]), float(theta[k])))
    return init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("g2o")
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--rel-tol", type=float, default=1e-6)
    ap.add_argument("--abs-tol", type=float, default=1e-6)
    ap.add_argument("--verbose", action="store_true", help="print per-iteration LM summary")
    a = ap.parse_args()

    graph, _ = gtsam.readG2o(a.g2o, False)  # file's dead-reckoned values are discarded
    graph.add(gtsam.PriorFactorPose2(
        0, gtsam.Pose2(0, 0, 0),
        gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6] * 3))))

    t = time.perf_counter()
    n, edges = parse_g2o_edges(a.g2o)
    init = linear_init(n, edges)
    print("linear init: %.1fs  error %.4g" % (time.perf_counter() - t, graph.error(init)))

    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(a.max_iter)
    params.setRelativeErrorTol(a.rel_tol)
    params.setAbsoluteErrorTol(a.abs_tol)
    if a.verbose:
        params.setVerbosityLM("SUMMARY")

    e0 = graph.error(init)
    t = time.perf_counter()
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, init, params)
    result = optimizer.optimize()
    dt = time.perf_counter() - t

    nf, npose = graph.size() - 1, init.size()
    print("poses %d  factors %d" % (npose, nf))
    print("LM time %.1fs  iterations %d  error %.4g -> %.4g"
          % (dt, optimizer.iterations(), e0, graph.error(result)))
    print("expected converged error ~ 0.5*3*(factors - poses) = %.4g"
          % (1.5 * (nf - npose)))

    gtsam.writeG2o(graph, result, a.g2o.replace(".g2o", "_batch_result.g2o"))


if __name__ == "__main__":
    main()