# GTSAM-Scaling

GTSAM Scaling is a benchmarking toolkit for studying where incremental SLAM (iSAM2) breaks down against a real-time budget. It generates seeded synthetic SE(2) pose graphs, feeds them to iSAM2 one pose at a time while timing each update, solves the same graph in batch for reference, and plots latency, memory, accuracy, and per-update work (re-elimination, relinearization, clique size, fill-in) across sweeps of trajectory length, loop-closure rate, and span.
