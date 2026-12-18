# GTSAM-Scaling
Benchmarking how far GTSAM's iSAM2 scales on synthetic 2D pose graphs. Measures per-update latency, memory, and accuracy against batch optimization while varying graph size, loop-closure density, and loop-closure span, with multi-seed plots and Bayes tree fill-in analysis.

GTSAM Scaling is a benchmarking toolkit for studying where incremental SLAM (iSAM2) breaks down against a real-time budget. It generates seeded synthetic SE(2) pose graphs, feeds them to iSAM2 one pose at a time while timing each update, solves the same graph in batch for reference, and plots latency, memory, accuracy, and per-update work (re-elimination, relinearization, clique size, fill-in) across sweeps of trajectory length, loop-closure rate, and span.
