#!/usr/bin/env bash
# Iter5: clean ablation answering "is backward's win from the fix or direction?"
# We run forward with the same feedback-override that backward uses, on
# NeedlePick and GauzeRetrieve. Also retry the precision-swap bidir (bug fixed).
set -u -o pipefail
cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/iter5
mkdir -p $OUT/logs
LOG=$OUT/run.log
: > $LOG
echo "iter5 start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

# 1. Forward with --force-last-feedback (should be ~same as default since fwd's
#    model already predicts feedback correctly). If numbers differ much, the
#    "fix" does more than we think.
for task in NeedlePick GauzeRetrieve PegTransfer; do
  for replan in 0 60; do
    OUTP=$OUT/fwd_override_${task}_r${replan}
    python scripts/eval_ar_subgoal.py --task $task --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $replan --force-last-feedback \
      > $OUT/logs/fwd_override_${task}_r${replan}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_override_${task}_r${replan}.log | tail -1)
    echo "  fwd-override $task r=$replan $sr" | tee -a $LOG
  done
done

# 2. Precision-swap bidir (M=1, M=2) — bug fixed version
for task in NeedlePick GauzeRetrieve; do
  for M in 1 2; do
    OUTP=$OUT/bidir_prec_${task}_M${M}
    python scripts/eval_bidirectional.py --task $task --iql-ckpt $IQL \
      --fwd-ckpt $FWD --bwd-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --gate precision \
      --precision-bwd-steps $M --replan-every-steps 60 \
      > $OUT/logs/bidir_prec_${task}_M${M}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bidir_prec_${task}_M${M}.log | tail -1)
    echo "  bidir-prec $task M=$M $sr" | tee -a $LOG
  done
done

python - <<'PY' 2>&1 | tee -a $LOG
import json, numpy as np
from pathlib import Path
out = Path("eval/iter5")
def _sr(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.load(open(p/"results.json"))["success_rate"]
    except: return None

md = ["# Iter5: Forward-feedback-override ablation + precision-swap bidir\n"]
md.append("## Forward with force_last_feedback override (controls for the backward fix)")
md.append("| task | r=0 override | r=60 override |")
md.append("|---|---|---|")
for t in ["NeedlePick","GauzeRetrieve","PegTransfer"]:
    cols = []
    for r in [0, 60]:
        sr = _sr(out / f"fwd_override_{t}_r{r}")
        cols.append(f"{sr:.1%}" if sr is not None else "—")
    md.append(f"| {t} | " + " | ".join(cols) + " |")
md.append("\n## Bidirectional precision-swap (forward plan with last M subgoals replaced by backward)")
md.append("| task | M=1 | M=2 |")
md.append("|---|---|---|")
for t in ["NeedlePick","GauzeRetrieve"]:
    cols = []
    for M in [1, 2]:
        sr = _sr(out / f"bidir_prec_{t}_M{M}")
        cols.append(f"{sr:.1%}" if sr is not None else "—")
    md.append(f"| {t} | " + " | ".join(cols) + " |")
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote", out/"SUMMARY.md")
PY
echo "iter5 end $(date)" | tee -a $LOG
