#!/usr/bin/env bash
set -u
SEEDS="0 1 2"
OUT=data
MINFREE=2

run_one () {   # type name poses rate minspan maxspan seed eval_every tree_every
  local type=$1 name=$2 n=$3 rate=$4 lo=$5 hi=$6 seed=$7 eval=$8 tree=$9
  local base=$OUT/$type/${name}_s${seed}
  if [ ! -f "${base}_isam_result.g2o" ]; then
    python3 genPoseGraphs.py --num-poses $n --closure-rate $rate --closure-mode random \
        --min-span $lo --max-span $hi --grid-size 100 --seed $seed \
        --out-dir $OUT --name ${name}_s${seed} --type $type > /dev/null
    python3 isam2Latency.py "$base.g2o" --eval-every $eval \
        --min-free-gb $MINFREE --tree-every $tree
  else
    echo "skip iSAM2 for $base"
  fi

  # batch only for completed iSAM2 runs, and only if it has not been done
  if [ -f "${base}_isam_result.g2o" ] && [ ! -f "${base}_batch_result.g2o" ]; then
    python3 batchSolver.py "$base.g2o" --verbose
  else
    echo "skip batch for $base"
  fi

  if [ -f "${base}_isam_result.g2o" ] && [ -f "${base}_batch_result.g2o" ]; then
    python3 compareResults.py "$base.g2o" "${base}_isam_result.g2o" "${base}_batch_result.g2o"
  fi
}

# odometry only, no loop closure, 20k poses, rate 0, span 4-2800
for seed in $SEEDS; do
  run_one odom odomOnly 20000 0 2 2800 $seed 500 2000
done

# density sweep, 20k poses, span 4-2800 (cheap to moderate)
for seed in $SEEDS; do
  run_one loop loop05 20000 0.05 4 2800 $seed 500 2000
  run_one loop loop25 20000 0.25 4 2800 $seed 500 2000
  run_one loop loop50 20000 0.50 4 2800 $seed 500 2000
done

# span sweep, 20k poses, rate 0.5
for seed in $SEEDS; do
  run_one span spanShort  20000 0.50 4 100 $seed 500 2000
  run_one span spanMedium 20000 0.50 400 600 $seed 500 2000
  run_one span spanLong   20000 0.50 2400 2800 $seed 500 2000
done

# size sweep, rate 0.5, span 4-2800
for seed in $SEEDS; do
  run_one size size5k 5000 0.50 4 2800 $seed 100 100
  run_one size size20k 20000 0.50 4 2800 $seed 500 2000
  run_one size size50k 50000 0.50 4 2800 $seed 1000 2000
done