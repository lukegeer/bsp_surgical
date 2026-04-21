#!/usr/bin/env bash
# Overnight: train + eval three planner architectures + held-one-out zero-shot.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src

OUT=eval/overnight_zeroshot
mkdir -p $OUT/logs
LOG=$OUT/run.log
echo "start $(date)" | tee -a $LOG

# ---- 1. Wait for current trainings ----
echo "[wait] forward, backward, bisection trainings" | tee -a $LOG
while [ ! -f checkpoints/ar_subgoal/v9_fwd_startobs/ar_subgoal.pt ] \
       || [ ! -f checkpoints/ar_subgoal/v9_bwd_startobs/ar_subgoal.pt ] \
       || [ ! -f checkpoints/bisection/v1/bisection.pt ]; do
  sleep 30
done
echo "[ready] all in-distribution trainings done $(date)" | tee -a $LOG

# ---- 2. Eval in-distribution on 5 tasks ----
for planner in fwd bwd bisection; do
  for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    OUTP=$OUT/indist_${planner}_${task}
    echo "[indist] $planner $task" | tee -a $LOG
    case $planner in
      fwd)
        python scripts/eval_ar_subgoal.py --task $task \
          --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
          --reg-ckpt checkpoints/ar_subgoal/v9_fwd_startobs/ar_subgoal.pt \
          --out-dir $OUTP --num-episodes 30 --seed 42 \
          > $OUT/logs/indist_${planner}_${task}.log 2>&1 ;;
      bwd)
        python scripts/eval_backward_ar.py --task $task \
          --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
          --reg-ckpt checkpoints/ar_subgoal/v9_bwd_startobs/ar_subgoal.pt \
          --out-dir $OUTP --num-episodes 30 --seed 42 \
          > $OUT/logs/indist_${planner}_${task}.log 2>&1 ;;
      bisection)
        python scripts/eval_bisection.py --task $task \
          --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
          --bis-ckpt checkpoints/bisection/v1/bisection.pt \
          --out-dir $OUTP --num-episodes 30 --target-k 7 --seed 42 \
          > $OUT/logs/indist_${planner}_${task}.log 2>&1 ;;
    esac
    grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/indist_${planner}_${task}.log | tail -1 | xargs -I{} echo "  $planner $task {}" >> $LOG
  done
done

# ---- 3. Held-one-out bisection ----
echo "[held-out bisection] starting $(date)" | tee -a $LOG
declare -A NEAREST
NEAREST[NeedlePick]=GauzeRetrieve
NEAREST[GauzeRetrieve]=NeedlePick
NEAREST[PegTransfer]=PickAndPlace
NEAREST[MatchBoard]=PegTransfer
NEAREST[PickAndPlace]=PegTransfer

for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  # Extract bisection data without this task
  DIRS=""
  for t in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    if [ "$t" != "$held" ]; then DIRS="$DIRS data/wp32/$t"; fi
  done
  python scripts/extract_bisection.py --in-dirs $DIRS \
    --out data/wp32/bisection_ho_${held}.npz --pairs-per-demo 30 \
    > $OUT/logs/extract_ho_${held}.log 2>&1

  echo "[held-out train] bisection without $held" | tee -a $LOG
  python scripts/train_bisection.py \
    --data data/wp32/bisection_ho_${held}.npz \
    --out-dir checkpoints/bisection/ho_${held} \
    --epochs 100 --hidden 512 --batch-size 512 --xyz-weight 1000 --num-workers 4 \
    > $OUT/logs/train_ho_${held}.log 2>&1

  # Eval on the held-out task with task_id override to nearest
  near=${NEAREST[$held]}
  python scripts/eval_bisection.py --task $held \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --bis-ckpt checkpoints/bisection/ho_${held}/bisection.pt \
    --task-id-override $near \
    --out-dir $OUT/ho_bisection_${held} --num-episodes 30 --target-k 7 --seed 42 \
    > $OUT/logs/ho_bisection_${held}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/ho_bisection_${held}.log | tail -1 | xargs -I{} echo "  [ho] bisection held=$held {}" >> $LOG
done

# ---- 4. Held-one-out forward (for comparison) ----
for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  # Extract forward-startobs without this task
  DIRS=""
  for t in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    if [ "$t" != "$held" ]; then DIRS="$DIRS data/wp32/$t"; fi
  done
  python scripts/extract_subgoals_forward.py --in-dirs $DIRS \
    --out data/wp32/fwd_ho_${held}.npz \
    > $OUT/logs/extract_fwd_ho_${held}.log 2>&1

  python scripts/train_autoregressive_subgoal.py \
    --data data/wp32/fwd_ho_${held}.npz \
    --out-dir checkpoints/ar_subgoal/fwd_ho_${held} \
    --epochs 300 --hidden 512 --batch-size 256 --xyz-weight 10000 --num-workers 4 \
    > $OUT/logs/train_fwd_ho_${held}.log 2>&1

  near=${NEAREST[$held]}
  python scripts/eval_ar_subgoal.py --task $held \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --reg-ckpt checkpoints/ar_subgoal/fwd_ho_${held}/ar_subgoal.pt \
    --task-id-override $near \
    --out-dir $OUT/ho_fwd_${held} --num-episodes 30 --seed 42 \
    > $OUT/logs/ho_fwd_${held}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/ho_fwd_${held}.log | tail -1 | xargs -I{} echo "  [ho] fwd held=$held {}" >> $LOG
done

# ---- 5. Aggregate summary ----
python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/overnight_zeroshot")
def _sr(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.load(open(p/"results.json"))["success_rate"]
    except: return None

md = ["# 3-Planner Comparison + Zero-Shot Held-Out\n"]
md.append("## In-distribution (30 eps/task, 1 seed)")
md.append("| task | Forward AR | Backward AR | Bisection Tree |")
md.append("|---|---|---|---|")
for t in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
    row = f"| {t} "
    for p in ["fwd","bwd","bisection"]:
        sr = _sr(out / f"indist_{p}_{t}")
        row += f"| {sr:.1%} " if sr is not None else "| — "
    row += "|"
    md.append(row)
md.append("\n## Zero-Shot Held-Out (trained on 4, eval on 5th with nearest-task override)")
md.append("| held-out | Forward AR | Bisection Tree |")
md.append("|---|---|---|")
for t in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
    row = f"| {t} "
    for p in ["fwd","bisection"]:
        sr = _sr(out / f"ho_{p}_{t}")
        row += f"| {sr:.1%} " if sr is not None else "| — "
    row += "|"
    md.append(row)
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote", out/"SUMMARY.md")
PY

echo "end $(date)" | tee -a $LOG
