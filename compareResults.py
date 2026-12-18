'''
Compare an iSAM2 result against the batch result for the same problem.

Run with:
    python3 compareResults.py data/fileName.g2o \
        data/size/fileName_isam_result.g2o \
        data/size/fileName_batch_result.g2o

Both results are anchored by an identity prior on pose 0, so poses are compared
directly with no alignment.
'''
import argparse
import math

import numpy as np
import gtsam


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", help="original g2o file (measurements)")
    ap.add_argument("isam_result", help="g2o written by isamLatency.py")
    ap.add_argument("batch_result", help="g2o written by batchSolver.py")
    a = ap.parse_args()

    graph, _ = gtsam.readG2o(a.problem, False)
    graph.add(gtsam.PriorFactorPose2(
        0, gtsam.Pose2(0, 0, 0),
        gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6] * 3))))

    _, vi = gtsam.readG2o(a.isam_result, False)
    _, vb = gtsam.readG2o(a.batch_result, False)
    n = min(vi.size(), vb.size())

    ei, eb = graph.error(vi), graph.error(vb)
    print("cost  iSAM2 %.6g   batch %.6g   relative gap %.3e"
          % (ei, eb, (ei - eb) / eb if eb else float("nan")))

    dt = np.zeros(n)
    dr = np.zeros(n)
    for k in range(n):
        pi, pb = vi.atPose2(k), vb.atPose2(k)
        dt[k] = math.hypot(pi.x() - pb.x(), pi.y() - pb.y())
        dr[k] = abs(wrap(pi.theta() - pb.theta()))

    print("position error (iSAM2 vs batch): RMSE %.4g  median %.4g  max %.4g (at pose %d)"
          % (math.sqrt(np.mean(dt ** 2)), np.median(dt), dt.max(), int(dt.argmax())))
    print("heading error  (iSAM2 vs batch): RMSE %.4g rad  max %.4g rad (at pose %d)"
          % (math.sqrt(np.mean(dr ** 2)), dr.max(), int(dr.argmax())))


if __name__ == "__main__":
    main()