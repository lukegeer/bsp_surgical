#!/usr/bin/env bash
# Iter4: precision-swap bidirectional + trajectory capture for visualization.
set -u -o pipefail
cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/iter4
mkdir -p $OUT/logs $OUT/trajectories
LOG=$OUT/run.log
: > $LOG
echo "iter4 start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

# 1. Precision-swap bidir with M=1 and M=2 on the two tasks where methods work
for task in NeedlePick GauzeRetrieve; do
  for M in 1 2; do
    OUTP=$OUT/bidir_prec_${task}_M${M}
    python scripts/eval_bidirectional.py --task $task --iql-ckpt $IQL \
      --fwd-ckpt $FWD --bwd-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --gate precision \
      --precision-bwd-steps $M --replan-every-steps 60 \
      > $OUT/logs/bidir_prec_${task}_M${M}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bidir_prec_${task}_M${M}.log | tail -1)
    echo "  bidir-prec $task M=$M $sr" | tee -a $LOG
  done
done

# 2. Trajectory capture: first 3 seeds on NeedlePick and Gauze
for task in NeedlePick GauzeRetrieve; do
  python scripts/capture_trajectories.py --task $task \
    --iql-ckpt $IQL --fwd-ckpt $FWD --bwd-ckpt $BWD \
    --out-dir $OUT/trajectories --seeds 42 43 44 --replan-every 60 \
    > $OUT/logs/traj_${task}.log 2>&1
  echo "  traj $task done" | tee -a $LOG
done

echo "iter4 end $(date)" | tee -a $LOG
