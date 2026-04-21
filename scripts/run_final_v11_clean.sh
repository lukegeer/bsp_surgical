#!/usr/bin/env bash
# FINAL v11 clean: use v11 models (the ones that worked well), snap ON,
# longer grasp_hold for all tasks, original eval (no replan-skip).
set -u -o pipefail
cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/final_v11_clean
mkdir -p $OUT/logs
LOG=$OUT/run.log
: > $LOG
echo "v11 clean start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

# Easy tasks: standard pos_tol, longer grasp_hold for stability
for task in NeedlePick GauzeRetrieve; do
  for r in 0 60; do
    OUTP=$OUT/fwd_${task}_r${r}
    python scripts/eval_ar_subgoal.py --task $task --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r --pos-tol 0.003 --hold-steps 10 --grasp-hold-steps 40 \
      > $OUT/logs/fwd_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_r${r}.log | tail -1)
    echo "  fwd $task r=$r $sr" | tee -a $LOG

    OUTP=$OUT/bwd_${task}_r${r}
    python scripts/eval_backward_ar.py --task $task --iql-ckpt $IQL --reg-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r --pos-tol 0.003 --hold-steps 10 --grasp-hold-steps 40 \
      > $OUT/logs/bwd_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_r${r}.log | tail -1)
    echo "  bwd $task r=$r $sr" | tee -a $LOG

    OUTP=$OUT/bidir_${task}_r${r}
    python scripts/eval_bidirectional.py --task $task --iql-ckpt $IQL \
      --fwd-ckpt $FWD --bwd-ckpt $BWD --gate precision --precision-bwd-steps 1 \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r --pos-tol 0.003 --hold-steps 10 --grasp-hold-steps 40 \
      > $OUT/logs/bidir_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bidir_${task}_r${r}.log | tail -1)
    echo "  bidir $task r=$r $sr" | tee -a $LOG
  done
done

# Hard tasks: relaxed pos_tol + long grasp_hold
for task in PegTransfer MatchBoard PickAndPlace; do
  for r in 0 60; do
    OUTP=$OUT/fwd_${task}_r${r}
    python scripts/eval_ar_subgoal.py --task $task --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r --pos-tol 0.005 --hold-steps 15 --grasp-hold-steps 60 \
      > $OUT/logs/fwd_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_r${r}.log | tail -1)
    echo "  fwd $task r=$r $sr" | tee -a $LOG

    OUTP=$OUT/bwd_${task}_r${r}
    python scripts/eval_backward_ar.py --task $task --iql-ckpt $IQL --reg-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r --pos-tol 0.005 --hold-steps 15 --grasp-hold-steps 60 \
      > $OUT/logs/bwd_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_r${r}.log | tail -1)
    echo "  bwd $task r=$r $sr" | tee -a $LOG

    OUTP=$OUT/bidir_${task}_r${r}
    python scripts/eval_bidirectional.py --task $task --iql-ckpt $IQL \
      --fwd-ckpt $FWD --bwd-ckpt $BWD --gate precision --precision-bwd-steps 1 \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $r --pos-tol 0.005 --hold-steps 15 --grasp-hold-steps 60 \
      > $OUT/logs/bidir_${task}_r${r}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bidir_${task}_r${r}.log | tail -1)
    echo "  bidir $task r=$r $sr" | tee -a $LOG
  done
done

python - <<'PY' 2>&1 | tee -a $LOG
import json, numpy as np
from pathlib import Path
out = Path("eval/final_v11_clean")
def _sr(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.load(open(p/"results.json"))["success_rate"]
    except: return None
md = ["# FINAL v11 clean: v11 models, snap ON, longer grasp_hold, 30 eps, seed 42\n"]
for r in [0, 60]:
    md.append(f"## replan={r}")
    md.append("| task | Forward | Backward | Bidir-precision |")
    md.append("|---|---|---|---|")
    tots = {"fwd":[], "bwd":[], "bidir":[]}
    for t in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
        cols = []
        for p in ["fwd","bwd","bidir"]:
            sr = _sr(out / f"{p}_{t}_r{r}")
            cols.append(f"{sr:.1%}" if sr is not None else "—")
            if sr is not None: tots[p].append(sr)
        md.append(f"| {t} | " + " | ".join(cols) + " |")
    avg = {p: (np.mean(tots[p]) if tots[p] else None) for p in tots}
    row = ["**avg**"] + [f"**{avg[p]:.1%}**" if avg[p] is not None else "—" for p in ("fwd","bwd","bidir")]
    md.append("| " + " | ".join(row) + " |")
    md.append("")
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote", out/"SUMMARY.md")
PY
echo "v11 clean end $(date)" | tee -a $LOG
