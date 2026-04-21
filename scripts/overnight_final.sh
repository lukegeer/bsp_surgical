#!/usr/bin/env bash
# Overnight final-run: eval matrix, multi-task IQL, videos, summary.
# Expected runtime: ~30-45 min. Outputs under eval/overnight_final/.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/overnight_final
LOG=$OUT/run.log
mkdir -p $OUT/videos $OUT/logs
echo "start $(date)" | tee -a $LOG

CKPT_SINGLE=checkpoints/iql/pick_v2_rel/iql.pt
CKPT_MULTI=checkpoints/iql/multitask_v1/iql.pt
CKPT_REACH=checkpoints/iql/reach_v2_rel/iql.pt

# ---------- 1. Eval matrix with current IQL + rule planner ----------
for task in NeedleReach NeedlePick GauzeRetrieve; do
  if [ "$task" = "NeedleReach" ]; then CKPT=$CKPT_REACH; OBS_DIM=7; else CKPT=$CKPT_SINGLE; fi
  for seed in 42 100 200; do
    echo "[eval_single] $task seed=$seed" | tee -a $LOG
    python scripts/eval_iql.py --task $task --iql-ckpt $CKPT \
      --out-dir $OUT/single_${task}_${seed} --num-episodes 50 \
      --max-steps-per-wp 80 --pd-xyz --pd-gain 15.0 --pd-gain-roll 3.0 \
      --seed $seed --planner rule \
      >> $OUT/logs/single_${task}_${seed}.log 2>&1 \
      && tail -3 $OUT/logs/single_${task}_${seed}.log | head -2 >> $LOG \
      || echo "[eval_single] FAILED $task seed=$seed" >> $LOG
  done
done

# ---------- 2. Train multi-task IQL on combined pick + gauze demos ----------
echo "[train_multi] start $(date)" | tee -a $LOG
python scripts/train_iql.py \
  --data-dirs data/needle_pick_var data/needle_pick_var2 data/needle_pick_sd \
              data/gauze_retrieve_sd data/gauze_retrieve_p \
  --out-dir checkpoints/iql/multitask_v1 \
  --obs-dim 19 --goal-dim 4 \
  --epochs 50 --batch-size 512 --num-workers 6 \
  >> $OUT/logs/train_multi.log 2>&1 \
  && echo "[train_multi] done $(date)" >> $LOG \
  || echo "[train_multi] FAILED" >> $LOG

# ---------- 3. Eval matrix with multi-task IQL ----------
if [ -f "$CKPT_MULTI" ]; then
  for task in NeedleReach NeedlePick GauzeRetrieve; do
    OBS_DIM=19
    if [ "$task" = "NeedleReach" ]; then CKPT=$CKPT_REACH; else CKPT=$CKPT_MULTI; fi
    for seed in 42 100 200; do
      echo "[eval_multi] $task seed=$seed" | tee -a $LOG
      python scripts/eval_iql.py --task $task --iql-ckpt $CKPT \
        --out-dir $OUT/multi_${task}_${seed} --num-episodes 50 \
        --max-steps-per-wp 80 --pd-xyz --pd-gain 15.0 --pd-gain-roll 3.0 \
        --seed $seed --planner rule \
        >> $OUT/logs/multi_${task}_${seed}.log 2>&1 \
        && tail -3 $OUT/logs/multi_${task}_${seed}.log | head -2 >> $LOG \
        || echo "[eval_multi] FAILED $task seed=$seed" >> $LOG
    done
  done
fi

# ---------- 4. Render one successful rollout per task ----------
echo "[render] videos with multi-task IQL" | tee -a $LOG
if [ -f "$CKPT_MULTI" ]; then
  python scripts/render_rollout.py --iql-ckpt $CKPT_MULTI \
    --out-dir $OUT/videos --tasks NeedlePick GauzeRetrieve \
    >> $OUT/logs/render.log 2>&1 \
    || echo "[render] videos FAILED multi" >> $LOG
fi
python scripts/render_rollout.py --iql-ckpt $CKPT_REACH \
  --out-dir $OUT/videos --tasks NeedleReach \
  >> $OUT/logs/render_reach.log 2>&1 \
  || echo "[render] reach FAILED" >> $LOG

# ---------- 5. Aggregate results ----------
echo "[summary] building $OUT/SUMMARY.md" | tee -a $LOG
python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/overnight_final")
rows = []
for grp in ["single", "multi"]:
    for task in ["NeedleReach", "NeedlePick", "GauzeRetrieve"]:
        sr_list = []
        for seed in [42, 100, 200]:
            p = out / f"{grp}_{task}_{seed}" / "results.json"
            if p.exists():
                r = json.load(open(p))
                sr_list.append(r.get("success_rate", 0.0))
        if sr_list:
            avg = sum(sr_list) / len(sr_list)
            rows.append((grp, task, sr_list, avg))

md = ["# Overnight final results\n",
      "| actuator | task | seed 42 | seed 100 | seed 200 | avg |",
      "|---|---|---|---|---|---|"]
for grp, task, srs, avg in rows:
    sr_strs = [f"{sr:.1%}" if i < len(srs) else "—" for i, sr in enumerate(srs + [0]*max(0, 3-len(srs)))][:3]
    md.append(f"| {grp} | {task} | {sr_strs[0]} | {sr_strs[1]} | {sr_strs[2]} | **{avg:.1%}** |")
(out / "SUMMARY.md").write_text("\n".join(md) + "\n")
print("wrote", out / "SUMMARY.md")
PY
echo "end $(date)" | tee -a $LOG
