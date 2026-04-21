#!/usr/bin/env bash
# Train subgoal regressor, then eval IQL+regressor matrix.
# Runs in parallel with overnight_final.sh. Outputs eval/overnight_reg/.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/overnight_reg
LOG=$OUT/run.log
mkdir -p $OUT/logs
echo "start $(date)" | tee -a $LOG

REG_OUT=checkpoints/subgoal_regressor/v1
CKPT_PICK=checkpoints/iql/pick_v2_rel/iql.pt
CKPT_REACH=checkpoints/iql/reach_v2_rel/iql.pt

# ---------- 1. Train subgoal regressor ----------
echo "[train_reg] start $(date)" | tee -a $LOG
python scripts/train_subgoal_regressor.py \
  --data-dirs  data/needle_pick_var data/needle_pick_var2 \
  --phase-dirs experiments/phases_var experiments/phases_var2 \
  --out-dir    $REG_OUT \
  --epochs 80 --batch-size 256 --num-workers 4 \
  >> $OUT/logs/train_reg.log 2>&1 \
  && echo "[train_reg] done $(date)" >> $LOG \
  || echo "[train_reg] FAILED" >> $LOG

# ---------- 2. Eval regressor-driven planner on all 3 tasks × 3 seeds ----------
if [ -f "$REG_OUT/subgoal_reg.pt" ]; then
  for task in NeedlePick GauzeRetrieve NeedleReach; do
    if [ "$task" = "NeedleReach" ]; then IQL=$CKPT_REACH; else IQL=$CKPT_PICK; fi
    for seed in 42 100 200; do
      echo "[eval_reg] $task seed=$seed" | tee -a $LOG
      python scripts/eval_iql_regressor.py --task $task \
        --iql-ckpt $IQL --reg-ckpt $REG_OUT/subgoal_reg.pt \
        --out-dir $OUT/reg_${task}_${seed} --num-episodes 50 \
        --max-steps-per-wp 80 --seed $seed \
        >> $OUT/logs/reg_${task}_${seed}.log 2>&1 \
        && tail -3 $OUT/logs/reg_${task}_${seed}.log | head -2 >> $LOG \
        || echo "[eval_reg] FAILED $task seed=$seed" >> $LOG
    done
  done
fi

# ---------- 3. Aggregate ----------
python - <<'PY' 2>&1 | tee -a $LOG
import json, glob, os
from pathlib import Path
out = Path("eval/overnight_reg")
md = ["# Learned-subgoal-regressor results\n",
      "| task | seed 42 | seed 100 | seed 200 | avg |",
      "|---|---|---|---|---|"]
for task in ["NeedleReach", "NeedlePick", "GauzeRetrieve"]:
    srs = []
    for seed in [42, 100, 200]:
        p = out / f"reg_{task}_{seed}" / "results.json"
        if p.exists():
            srs.append(json.load(open(p)).get("success_rate", 0.0))
    if srs:
        avg = sum(srs) / len(srs)
        cells = [f"{x:.1%}" for x in srs] + ["—"] * (3 - len(srs))
        md.append(f"| {task} | {cells[0]} | {cells[1]} | {cells[2]} | **{avg:.1%}** |")
(out / "SUMMARY.md").write_text("\n".join(md) + "\n")
print("wrote", out / "SUMMARY.md")
PY
echo "end $(date)" | tee -a $LOG
