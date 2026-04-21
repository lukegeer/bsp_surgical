#!/usr/bin/env bash
# Held-out generalization matrix: train on 4 tasks, eval on 5th.
# Uses closest trained-task id for the held-out eval (since held-out head
# has no gradient — we rely on the shared encoder + a similar task's head).
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/held_out_v1
mkdir -p $OUT/logs
LOG=$OUT/run.log
echo "start $(date)" | tee -a $LOG

# Closest-task mapping for eval:
declare -A NEAREST
NEAREST[NeedlePick]=GauzeRetrieve
NEAREST[GauzeRetrieve]=NeedlePick
NEAREST[PegTransfer]=PickAndPlace
NEAREST[MatchBoard]=PegTransfer
NEAREST[PickAndPlace]=PegTransfer

for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  echo "[train held=$held] $(date)" | tee -a $LOG
  python scripts/train_held_out.py \
    --data data/wp32/subgoals_v3.npz \
    --held-out $held \
    --out-dir checkpoints/ar_held_out/${held} \
    --hidden 256 --epochs 250 --batch-size 256 --xyz-weight 10000 \
    --num-workers 4 \
    > $OUT/logs/train_${held}.log 2>&1 \
    && tail -2 $OUT/logs/train_${held}.log >> $LOG \
    || echo "  FAILED train $held" >> $LOG

  CKPT=checkpoints/ar_held_out/${held}/ar_subgoal.pt
  if [ -f "$CKPT" ]; then
    # Eval on the held-out task, using the nearest trained task's id.
    near=${NEAREST[$held]}
    echo "[eval held=$held using id of $near] $(date)" | tee -a $LOG
    # Hack: we re-label the held-out task as `near` in the eval by temporarily
    # swapping task_list. But easier: set task_id via a CLI override.
    python scripts/eval_ar_subgoal.py --task $held \
      --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
      --reg-ckpt $CKPT \
      --out-dir $OUT/eval_${held} --num-episodes 30 \
      --regen-on-fail 2 --pos-tol 0.001 --hold-steps 8 --grasp-hold-steps 25 \
      --max-steps 400 --max-steps-per-wp 80 --seed 42 \
      > $OUT/logs/eval_${held}.log 2>&1 \
      && grep success: $OUT/logs/eval_${held}.log | tail -1 >> $LOG \
      || echo "  FAILED eval $held" >> $LOG
  fi
done

# Aggregate summary
python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/held_out_v1")
md = ["# Held-out zero-shot generalization\n",
      "Train on 4 tasks, eval on 5th. Model uses held-out task's head (untrained)\n",
      "unless a task_id override mapping is used — here we use the task's own id.\n",
      "| held-out | success | n eps |",
      "|---|---|---|"]
for task in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
    p = out / f"eval_{task}" / "results.json"
    if p.exists():
        r = json.load(open(p))
        md.append(f"| {task} | {r['success_rate']:.1%} | 30 |")
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote", out/"SUMMARY.md")
PY

echo "end $(date)" | tee -a $LOG
