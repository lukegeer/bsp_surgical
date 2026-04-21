#!/usr/bin/env bash
# Overnight LBP visual-retrieval eval, runs in parallel with overnight_final.sh.
# Outputs under eval/overnight_lbp/.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/overnight_lbp
LOG=$OUT/run.log
mkdir -p $OUT/logs
echo "start $(date)" | tee -a $LOG

CKPT_PICK=checkpoints/iql/pick_v2_rel/iql.pt
CKPT_REACH=checkpoints/iql/reach_v2_rel/iql.pt

# ---------- LBP (vision-only) retrieval eval ----------
for task in NeedlePick GauzeRetrieve; do
  for seed in 42 100 200; do
    echo "[lbp] $task seed=$seed" | tee -a $LOG
    python scripts/eval_iql_visual.py --task $task --iql-ckpt $CKPT_PICK \
      --out-dir $OUT/lbp_${task}_${seed} --num-episodes 50 \
      --max-steps-per-wp 80 --seed $seed --retrieve-k 1 \
      >> $OUT/logs/lbp_${task}_${seed}.log 2>&1 \
      && tail -3 $OUT/logs/lbp_${task}_${seed}.log | head -2 >> $LOG \
      || echo "[lbp] FAILED $task seed=$seed" >> $LOG
  done
done

# ---------- also try k=5 centroid retrieval ----------
for task in NeedlePick GauzeRetrieve; do
  for seed in 42 100 200; do
    echo "[lbp-k5] $task seed=$seed" | tee -a $LOG
    python scripts/eval_iql_visual.py --task $task --iql-ckpt $CKPT_PICK \
      --out-dir $OUT/lbpk5_${task}_${seed} --num-episodes 50 \
      --max-steps-per-wp 80 --seed $seed --retrieve-k 5 \
      >> $OUT/logs/lbpk5_${task}_${seed}.log 2>&1 \
      && tail -3 $OUT/logs/lbpk5_${task}_${seed}.log | head -2 >> $LOG \
      || echo "[lbp-k5] FAILED $task seed=$seed" >> $LOG
  done
done

# ---------- Aggregate ----------
python - <<'PY' 2>&1 | tee -a $LOG
import json, glob, os
from pathlib import Path
out = Path("eval/overnight_lbp")
md = ["# LBP (vision-only) results\n",
      "| planner | task | seed 42 | seed 100 | seed 200 | avg |",
      "|---|---|---|---|---|---|"]
for prefix, label in [("lbp", "LBP-1NN"), ("lbpk5", "LBP-k5")]:
    for task in ["NeedlePick", "GauzeRetrieve"]:
        srs = []
        for seed in [42, 100, 200]:
            p = out / f"{prefix}_{task}_{seed}" / "results.json"
            if p.exists():
                srs.append(json.load(open(p)).get("success_rate", 0.0))
        if srs:
            avg = sum(srs) / len(srs)
            cells = [f"{x:.1%}" for x in srs] + ["—"] * (3 - len(srs))
            md.append(f"| {label} | {task} | {cells[0]} | {cells[1]} | {cells[2]} | **{avg:.1%}** |")
(out / "SUMMARY.md").write_text("\n".join(md) + "\n")
print("wrote", out / "SUMMARY.md")
PY
echo "end $(date)" | tee -a $LOG
