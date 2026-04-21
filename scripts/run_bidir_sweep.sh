#!/usr/bin/env bash
# Run bidirectional planner on 5 tasks with two gating strategies, plus
# resume the held-out forward-AR sweep (dropping bisection held-out).
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/overnight_zeroshot
mkdir -p $OUT/logs
LOG=$OUT/bidir.log
echo "bidir sweep start $(date)" | tee -a $LOG

# ---- 1. Bidirectional in-distribution, entropy gate ----
for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  OUTP=$OUT/indist_bidir_ent_${task}
  echo "[bidir entropy] $task" | tee -a $LOG
  python scripts/eval_bidirectional.py --task $task \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --fwd-ckpt checkpoints/ar_subgoal/v9_fwd_startobs/ar_subgoal.pt \
    --bwd-ckpt checkpoints/ar_subgoal/v9_bwd_startobs/ar_subgoal.pt \
    --out-dir $OUTP --num-episodes 30 --gate entropy --seed 42 \
    > $OUT/logs/indist_bidir_ent_${task}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/indist_bidir_ent_${task}.log | tail -1 \
    | xargs -I{} echo "  bidir-ent $task {}" >> $LOG
done

# ---- 2. Bidirectional in-distribution, alternate gate ----
for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  OUTP=$OUT/indist_bidir_alt_${task}
  echo "[bidir alt] $task" | tee -a $LOG
  python scripts/eval_bidirectional.py --task $task \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --fwd-ckpt checkpoints/ar_subgoal/v9_fwd_startobs/ar_subgoal.pt \
    --bwd-ckpt checkpoints/ar_subgoal/v9_bwd_startobs/ar_subgoal.pt \
    --out-dir $OUTP --num-episodes 30 --gate alternate --seed 42 \
    > $OUT/logs/indist_bidir_alt_${task}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/indist_bidir_alt_${task}.log | tail -1 \
    | xargs -I{} echo "  bidir-alt $task {}" >> $LOG
done

# ---- 3. Held-one-out forward AR (resume — bisection dropped) ----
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

  if [ ! -f checkpoints/ar_subgoal/fwd_ho_${held}/ar_subgoal.pt ]; then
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
  else
    echo "[ho fwd] checkpoint exists for held=$held, skipping train" | tee -a $LOG
  fi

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

# ---- 4. Held-one-out backward AR ----
for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  DIRS=""
  for t in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
    if [ "$t" != "$held" ]; then DIRS="$DIRS data/wp32/$t"; fi
  done

  if [ ! -f checkpoints/ar_subgoal/bwd_ho_${held}/ar_subgoal.pt ]; then
    echo "[ho bwd] extract held=$held" | tee -a $LOG
    python scripts/extract_subgoals_backward.py --in-dirs $DIRS \
      --out data/wp32/bwd_ho_${held}.npz \
      > $OUT/logs/extract_bwd_ho_${held}.log 2>&1

    echo "[ho bwd] train held=$held $(date)" | tee -a $LOG
    python scripts/train_autoregressive_subgoal.py \
      --data data/wp32/bwd_ho_${held}.npz \
      --out-dir checkpoints/ar_subgoal/bwd_ho_${held} \
      --epochs 300 --hidden 512 --batch-size 256 --xyz-weight 10000 --num-workers 4 \
      > $OUT/logs/train_bwd_ho_${held}.log 2>&1
  else
    echo "[ho bwd] checkpoint exists for held=$held, skipping train" | tee -a $LOG
  fi

  near=${NEAREST[$held]}
  echo "[ho bwd] eval held=$held (override=$near)" | tee -a $LOG
  python scripts/eval_backward_ar.py --task $held \
    --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
    --reg-ckpt checkpoints/ar_subgoal/bwd_ho_${held}/ar_subgoal.pt \
    --task-id-override $near \
    --out-dir $OUT/ho_bwd_${held} --num-episodes 30 --seed 42 \
    > $OUT/logs/ho_bwd_${held}.log 2>&1
  grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/ho_bwd_${held}.log | tail -1 \
    | xargs -I{} echo "  [ho] bwd held=$held {}" >> $LOG
done

# ---- 5. Held-one-out bidirectional (uses per-held fwd+bwd ckpts) ----
for held in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  near=${NEAREST[$held]}
  if [ -f checkpoints/ar_subgoal/fwd_ho_${held}/ar_subgoal.pt ] \
     && [ -f checkpoints/ar_subgoal/bwd_ho_${held}/ar_subgoal.pt ]; then
    echo "[ho bidir] eval held=$held (override=$near)" | tee -a $LOG
    python scripts/eval_bidirectional.py --task $held \
      --iql-ckpt checkpoints/iql/pick_v2_rel/iql.pt \
      --fwd-ckpt checkpoints/ar_subgoal/fwd_ho_${held}/ar_subgoal.pt \
      --bwd-ckpt checkpoints/ar_subgoal/bwd_ho_${held}/ar_subgoal.pt \
      --task-id-override $near \
      --out-dir $OUT/ho_bidir_${held} --num-episodes 30 --gate entropy --seed 42 \
      > $OUT/logs/ho_bidir_${held}.log 2>&1
    grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/ho_bidir_${held}.log | tail -1 \
      | xargs -I{} echo "  [ho] bidir held=$held {}" >> $LOG
  fi
done

# ---- 6. Aggregate ----
python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/overnight_zeroshot")
def _sr(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.load(open(p/"results.json"))["success_rate"]
    except: return None

md = ["# Forward / Backward / Bidirectional Comparison\n"]
md.append("## In-distribution (30 eps/task, seed 42)")
md.append("| task | Forward AR | Backward AR | Bidir (entropy) | Bidir (alternate) |")
md.append("|---|---|---|---|---|")
for t in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
    cols = []
    for p in ["fwd","bwd","bidir_ent","bidir_alt"]:
        sr = _sr(out / f"indist_{p}_{t}")
        cols.append(f"{sr:.1%}" if sr is not None else "—")
    md.append(f"| {t} | " + " | ".join(cols) + " |")
md.append("\n## Zero-Shot Held-Out (trained on 4, eval on 5th with nearest-task override)")
md.append("| held-out | Forward AR | Backward AR | Bidirectional |")
md.append("|---|---|---|---|")
for t in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
    cols = []
    for p in ["fwd","bwd","bidir"]:
        sr = _sr(out / f"ho_{p}_{t}")
        cols.append(f"{sr:.1%}" if sr is not None else "—")
    md.append(f"| {t} | " + " | ".join(cols) + " |")
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote", out/"SUMMARY.md")
PY

echo "bidir sweep end $(date)" | tee -a $LOG
