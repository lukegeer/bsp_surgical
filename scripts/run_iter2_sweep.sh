#!/usr/bin/env bash
# Iteration 2: sweep replan intervals {30, 45, 90} for forward on easy tasks,
# and ablate backward with prev_sub chain off.
set -u -o pipefail
cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/iter2
mkdir -p $OUT/logs
LOG=$OUT/run.log
: > $LOG
echo "iter2 start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

# Forward: sweep replan interval across 3 tasks (incl PegTransfer for hard-task check)
for task in NeedlePick GauzeRetrieve PegTransfer; do
  for r in 30 45 90; do
    OUTP=$OUT/fwd_${task}_r${r}
    python scripts/eval_ar_subgoal.py --task $task \
      --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r \
      > $OUT/logs/fwd_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_r${r}.log | tail -1)
    echo "  fwd $task r=$r $sr" | tee -a $LOG
  done
done

# Backward ablation: chain on vs chain off with replan=60
for task in NeedlePick GauzeRetrieve; do
  for chain in on off; do
    OUTP=$OUT/bwd_${task}_chain_${chain}
    python scripts/diag_bwd_chain.py --task $task \
      --iql-ckpt $IQL --bwd-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --chain $chain --replan-every-steps 60 \
      > $OUT/logs/bwd_${task}_chain_${chain}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_chain_${chain}.log | tail -1)
    echo "  bwd $task chain=$chain $sr" | tee -a $LOG
  done
done

echo "iter2 end $(date)" | tee -a $LOG
