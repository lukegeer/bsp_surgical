#!/usr/bin/env bash
# Iter6: disable the desired_goal snap; let model's transport prediction drive.
set -u -o pipefail
cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/iter6
mkdir -p $OUT/logs
LOG=$OUT/run.log
: > $LOG
echo "iter6 start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

for task in NeedlePick GauzeRetrieve; do
  for replan in 0 60; do
    OUTP=$OUT/fwd_${task}_r${replan}_nosnap
    python scripts/eval_ar_subgoal.py --task $task --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $replan --no-desired-goal-snap \
      > $OUT/logs/fwd_${task}_r${replan}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_r${replan}.log | tail -1)
    echo "  fwd-nosnap $task r=$replan $sr" | tee -a $LOG

    OUTP=$OUT/bwd_${task}_r${replan}_nosnap
    python scripts/eval_backward_ar.py --task $task --iql-ckpt $IQL --reg-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $replan --no-desired-goal-snap \
      > $OUT/logs/bwd_${task}_r${replan}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_r${replan}.log | tail -1)
    echo "  bwd-nosnap $task r=$replan $sr" | tee -a $LOG
  done
done
echo "iter6 end $(date)" | tee -a $LOG

echo "--- obs-init MSE analysis ---" | tee -a $LOG
python scripts/analyze_mse_initstate.py 2>&1 | tee -a $LOG
