#!/usr/bin/env bash
# Sweep: fwd / bwd / bidir × 5 tasks × replan-every-steps {0, 60}
# Uses v11_fwd_dense + v11_bwd_dense checkpoints (multi-obs trained).
set -u -o pipefail

cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/replan_sweep
mkdir -p $OUT/logs
LOG=$OUT/run.log
: > $LOG
echo "sweep start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

for task in NeedlePick GauzeRetrieve PegTransfer MatchBoard PickAndPlace; do
  for replan in 0 60; do
    tag="r${replan}"

    # Forward
    OUTP=$OUT/fwd_${task}_${tag}
    python scripts/eval_ar_subgoal.py --task $task \
      --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $replan \
      > $OUT/logs/fwd_${task}_${tag}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_${tag}.log | tail -1)
    echo "  fwd  $task replan=$replan $sr" | tee -a $LOG

    # Backward
    OUTP=$OUT/bwd_${task}_${tag}
    python scripts/eval_backward_ar.py --task $task \
      --iql-ckpt $IQL --reg-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 \
      --replan-every-steps $replan \
      > $OUT/logs/bwd_${task}_${tag}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_${tag}.log | tail -1)
    echo "  bwd  $task replan=$replan $sr" | tee -a $LOG

    # Bidirectional (entropy gate)
    OUTP=$OUT/bidir_${task}_${tag}
    python scripts/eval_bidirectional.py --task $task \
      --iql-ckpt $IQL --fwd-ckpt $FWD --bwd-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --gate entropy \
      --replan-every-steps $replan \
      > $OUT/logs/bidir_${task}_${tag}.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bidir_${task}_${tag}.log | tail -1)
    echo "  bidir $task replan=$replan $sr" | tee -a $LOG
  done
done

# Aggregate
python - <<'PY' 2>&1 | tee -a $LOG
import json, numpy as np
from pathlib import Path
out = Path("eval/replan_sweep")
def _sr(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.load(open(p/"results.json"))["success_rate"]
    except: return None

md = ["# Replan Sweep: Forward vs Backward vs Bidirectional\n"]
md.append("30 eps/task, seed 42. 'r0' = single plan; 'r60' = replan every 60 env steps.\n")
for replan, tag in [(0,"r0"), (60,"r60")]:
    md.append(f"## replan={replan}")
    md.append("| task | Forward | Backward | Bidirectional |")
    md.append("|---|---|---|---|")
    tots = {"fwd":[],"bwd":[],"bidir":[]}
    for t in ["NeedlePick","GauzeRetrieve","PegTransfer","MatchBoard","PickAndPlace"]:
        cols = []
        for p in ["fwd","bwd","bidir"]:
            sr = _sr(out / f"{p}_{t}_{tag}")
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

echo "sweep end $(date)" | tee -a $LOG
