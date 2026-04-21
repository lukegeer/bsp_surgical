#!/usr/bin/env bash
# Eval held-out checkpoints with task_id_override pointing at the nearest
# trained task. This is the "zero-shot transfer" test: the model has never
# seen demos of `held`, but we tell it to plan as if it were `nearest`.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/held_out_v2
mkdir -p $OUT/logs
LOG=$OUT/run.log
echo "start $(date)" | tee -a $LOG

declare -A NEAREST
NEAREST[NeedlePick]=GauzeRetrieve
NEAREST[GauzeRetrieve]=NeedlePick
NEAREST[PegTransfer]=PickAndPlace
NEAREST[MatchBoard]=PegTransfer
NEAREST[PickAndPlace]=PegTransfer

for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  CKPT=checkpoints/ar_held_out/${held}/ar_subgoal.pt
  if [ ! -f "$CKPT" ]; then
    echo "[wait] $CKPT not yet — skipping" | tee -a $LOG
    continue
  fi
  near=${NEAREST[$held]}
  echo "[eval held=$held override=$near] $(date)" | tee -a $LOG
  for seed in 42 100 200; do
    python scripts/eval_ar_subgoal.py --task $held \
      --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
      --reg-ckpt $CKPT \
      --task-id-override $near \
      --out-dir $OUT/eval_${held}_${seed} --num-episodes 30 \
      --regen-on-fail 2 --pos-tol 0.001 --hold-steps 8 --grasp-hold-steps 25 \
      --max-steps 400 --max-steps-per-wp 80 --seed $seed \
      > $OUT/logs/eval_${held}_${seed}.log 2>&1
    echo "  seed=$seed $(grep success: $OUT/logs/eval_${held}_${seed}.log | tail -1)" >> $LOG
  done
done

python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/held_out_v2")
md = ["# Held-out zero-shot generalization (v2 with task_id_override)\n",
      "Train on 4 tasks, eval on 5th. At eval, task_id is overridden to the",
      "nearest trained task so the regressor's shared encoder can transfer.\n",
      "| held-out | s=42 | s=100 | s=200 | avg | nearest-task |",
      "|---|---|---|---|---|---|"]
NEAREST = {"NeedlePick":"GauzeRetrieve","GauzeRetrieve":"NeedlePick",
            "PegTransfer":"PickAndPlace","MatchBoard":"PegTransfer",
            "PickAndPlace":"PegTransfer"}
for task in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
    srs = []
    for s in [42, 100, 200]:
        p = out / f"eval_{task}_{s}/results.json"
        if p.exists():
            srs.append(json.load(open(p))["success_rate"])
    if srs:
        avg=sum(srs)/len(srs)
        cells=[f"{x:.1%}" for x in srs]+["—"]*(3-len(srs))
        md.append(f"| {task} | {cells[0]} | {cells[1]} | {cells[2]} | **{avg:.1%}** | {NEAREST[task]} |")
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote SUMMARY.md")
PY

echo "end $(date)" | tee -a $LOG
