#!/usr/bin/env bash
# Re-run the parts of overnight_zeroshot.sh that OOM'd:
#   - bisection in-distribution eval × 5
#   - held-out bisection (extract + train + eval) × 5
#   - held-out forward AR (extract + train + eval) × 5
# Re-aggregate SUMMARY.md at the end.
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/overnight_zeroshot
mkdir -p $OUT/logs
LOG=$OUT/rerun.log
echo "rerun start $(date)" | tee -a $LOG

# ---- 1. Bisection in-distribution ----
for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  OUTP=$OUT/indist_bisection_${task}
  echo "[indist bisection] $task" | tee -a $LOG
  python scripts/eval_bisection.py --task $task \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --bis-ckpt checkpoints/bisection/v1/bisection.pt \
    --out-dir $OUTP --num-episodes 30 --target-k 7 --seed 42 \
    > $OUT/logs/indist_bisection_${task}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/indist_bisection_${task}.log | tail -1 \
    | xargs -I{} echo "  bisection $task {}" >> $LOG
done

# ---- 2. Held-one-out bisection ----
declare -A NEAREST
NEAREST[NeedlePick]=GauzeRetrieve
NEAREST[GauzeRetrieve]=NeedlePick
NEAREST[PegTransfer]=PickAndPlace
NEAREST[MatchBoard]=PegTransfer
NEAREST[PickAndPlace]=PegTransfer

for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  DIRS=""
  for t in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    if [ "$t" != "$held" ]; then DIRS="$DIRS data/wp32/$t"; fi
  done
  echo "[ho bisection] extract held=$held" | tee -a $LOG
  python scripts/extract_bisection.py --in-dirs $DIRS \
    --out data/wp32/bisection_ho_${held}.npz --pairs-per-demo 30 \
    > $OUT/logs/extract_ho_${held}.log 2>&1

  echo "[ho bisection] train held=$held $(date)" | tee -a $LOG
  python scripts/train_bisection.py \
    --data data/wp32/bisection_ho_${held}.npz \
    --out-dir checkpoints/bisection/ho_${held} \
    --epochs 100 --hidden 512 --batch-size 512 --xyz-weight 1000 --num-workers 4 \
    > $OUT/logs/train_ho_${held}.log 2>&1

  near=${NEAREST[$held]}
  echo "[ho bisection] eval held=$held (override=$near)" | tee -a $LOG
  python scripts/eval_bisection.py --task $held \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --bis-ckpt checkpoints/bisection/ho_${held}/bisection.pt \
    --task-id-override $near \
    --out-dir $OUT/ho_bisection_${held} --num-episodes 30 --target-k 7 --seed 42 \
    > $OUT/logs/ho_bisection_${held}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/ho_bisection_${held}.log | tail -1 \
    | xargs -I{} echo "  [ho] bisection held=$held {}" >> $LOG
done

# ---- 3. Held-one-out forward AR ----
for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  DIRS=""
  for t in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    if [ "$t" != "$held" ]; then DIRS="$DIRS data/wp32/$t"; fi
  done
  echo "[ho fwd] extract held=$held" | tee -a $LOG
  python scripts/extract_subgoals_forward.py --in-dirs $DIRS \
    --out data/wp32/fwd_ho_${held}.npz \
    > $OUT/logs/extract_fwd_ho_${held}.log 2>&1

  echo "[ho fwd] train held=$held $(date)" | tee -a $LOG
  python scripts/train_autoregressive_subgoal.py \
    --data data/wp32/fwd_ho_${held}.npz \
    --out-dir checkpoints/ar_subgoal/fwd_ho_${held} \
    --epochs 300 --hidden 512 --batch-size 256 --xyz-weight 10000 --num-workers 4 \
    > $OUT/logs/train_fwd_ho_${held}.log 2>&1

  near=${NEAREST[$held]}
  echo "[ho fwd] eval held=$held (override=$near)" | tee -a $LOG
  python scripts/eval_ar_subgoal.py --task $held \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --reg-ckpt checkpoints/ar_subgoal/fwd_ho_${held}/ar_subgoal.pt \
    --task-id-override $near \
    --out-dir $OUT/ho_fwd_${held} --num-episodes 30 --seed 42 \
    > $OUT/logs/ho_fwd_${held}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/ho_fwd_${held}.log | tail -1 \
    | xargs -I{} echo "  [ho] fwd held=$held {}" >> $LOG
done

# ---- 4. Aggregate ----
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

echo "rerun end $(date)" | tee -a $LOG
