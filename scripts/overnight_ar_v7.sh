#!/usr/bin/env bash
# Overnight: scale to 5-task dataset + retrain AR subgoal regressor.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/overnight_ar_v7
mkdir -p $OUT/logs data/wp32
LOG=$OUT/run.log
echo "start $(date)" | tee -a $LOG

# -------- 1. Collect (padded to 32-dim proprio) --------
# NeedlePick: 1000 eps, GauzeRetrieve: 1000, PegTransfer: 1000, MatchBoard: 1000, PickAndPlace: 1000
for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  echo "[collect] $task $(date)" | tee -a $LOG
  N=1000
  MS=250
  # MatchBoard / PickAndPlace oracles can run long — give more steps.
  if [ "$task" = "MatchBoard" ]; then MS=350; fi
  if [ "$task" = "PickAndPlace" ]; then MS=350; fi
  python scripts/collect_with_waypoints.py --task $task \
    --num-episodes $N --max-steps $MS \
    --out-dir data/wp32/$task >> $OUT/logs/collect_$task.log 2>&1 \
    && echo "  $task done: $(ls data/wp32/$task | wc -l) demos" >> $LOG \
    || echo "  $task FAILED" >> $LOG
done

# -------- 2. Extract unified dataset --------
echo "[extract] $(date)" | tee -a $LOG
python scripts/extract_subgoals.py \
  --in-dirs data/wp32/NeedlePick data/wp32/GauzeRetrieve data/wp32/PegTransfer \
             data/wp32/MatchBoard data/wp32/PickAndPlace \
  --out data/wp32/subgoals_v3.npz \
  >> $OUT/logs/extract.log 2>&1 \
  && tail -10 $OUT/logs/extract.log >> $LOG

# -------- 3. Train v7 AR regressor --------
echo "[train v7] $(date)" | tee -a $LOG
python scripts/train_autoregressive_subgoal.py \
  --data data/wp32/subgoals_v3.npz \
  --out-dir checkpoints/ar_subgoal/v7_5task \
  --epochs 600 --hidden 512 --batch-size 256 \
  --xyz-weight 10000 --num-workers 4 \
  >> $OUT/logs/train_v7.log 2>&1 \
  && tail -5 $OUT/logs/train_v7.log >> $LOG

# -------- 4. Eval across all 5 tasks × 3 seeds --------
CKPT=checkpoints/ar_subgoal/v7_5task/ar_subgoal.pt
if [ -f "$CKPT" ]; then
  for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    for seed in 42 100 200; do
      echo "[eval] $task seed=$seed $(date)" | tee -a $LOG
      python scripts/eval_ar_subgoal.py --task $task \
        --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
        --reg-ckpt $CKPT \
        --out-dir $OUT/eval_${task}_${seed} --num-episodes 50 \
        --regen-on-fail 2 --pos-tol 0.001 --hold-steps 8 --grasp-hold-steps 25 \
        --max-steps 350 --max-steps-per-wp 80 --seed $seed \
        >> $OUT/logs/eval_${task}_${seed}.log 2>&1 \
        && grep -E "success:" $OUT/logs/eval_${task}_${seed}.log | tail -1 >> $LOG \
        || echo "  FAILED $task s=$seed" >> $LOG
    done
  done
fi

# -------- 5. Aggregate summary --------
python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/overnight_ar_v7")
md = ["# AR subgoal regressor v7 (5-task scaled)\n",
      "| task | seed 42 | seed 100 | seed 200 | avg |",
      "|---|---|---|---|---|"]
for task in ["NeedlePick", "GauzeRetrieve", "PegTransfer", "MatchBoard", "PickAndPlace"]:
    srs = []
    for seed in [42, 100, 200]:
        p = out / f"eval_{task}_{seed}" / "results.json"
        if p.exists():
            srs.append(json.load(open(p))["success_rate"])
    if srs:
        avg = sum(srs)/len(srs)
        cells = [f"{x:.1%}" for x in srs] + ["—"]*(3-len(srs))
        md.append(f"| {task} | {cells[0]} | {cells[1]} | {cells[2]} | **{avg:.1%}** |")
(out/"SUMMARY.md").write_text("\n".join(md) + "\n")
print("wrote", out/"SUMMARY.md")
PY
echo "end $(date)" | tee -a $LOG
