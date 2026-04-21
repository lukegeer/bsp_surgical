#!/usr/bin/env bash
# Oracle-yaw ablation: for each planner, run with and without the oracle-yaw
# override, at r=0 and r=60. NeedlePick + PegTransfer only.
set -u -o pipefail
cd /home/lumuslungus/bsp_surgical
source /home/lumuslungus/miniconda3/bin/activate bsp
export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=eval/oracle_yaw
mkdir -p $OUT/logs
LOG=$OUT/run.log
: > $LOG
echo "oracle yaw start $(date)" | tee -a $LOG

FWD=checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt
BWD=checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt
IQL=checkpoints/iql/pick_v2_rel/iql.pt

for task in NeedlePick PegTransfer; do
  for r in 0 60; do
    # Forward: model yaw (baseline)
    OUTP=$OUT/fwd_${task}_r${r}_model
    python scripts/eval_ar_subgoal.py --task $task --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --replan-every-steps $r \
      > $OUT/logs/fwd_${task}_r${r}_model.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_r${r}_model.log | tail -1)
    echo "  fwd $task r=$r (model yaw)  $sr" | tee -a $LOG

    # Forward: oracle yaw
    OUTP=$OUT/fwd_${task}_r${r}_oracle
    python scripts/eval_ar_subgoal.py --task $task --iql-ckpt $IQL --reg-ckpt $FWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --replan-every-steps $r --oracle-yaw \
      > $OUT/logs/fwd_${task}_r${r}_oracle.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/fwd_${task}_r${r}_oracle.log | tail -1)
    echo "  fwd $task r=$r (oracle yaw) $sr" | tee -a $LOG

    # Backward: model yaw
    OUTP=$OUT/bwd_${task}_r${r}_model
    python scripts/eval_backward_ar.py --task $task --iql-ckpt $IQL --reg-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --replan-every-steps $r \
      > $OUT/logs/bwd_${task}_r${r}_model.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_r${r}_model.log | tail -1)
    echo "  bwd $task r=$r (model yaw)  $sr" | tee -a $LOG

    # Backward: oracle yaw
    OUTP=$OUT/bwd_${task}_r${r}_oracle
    python scripts/eval_backward_ar.py --task $task --iql-ckpt $IQL --reg-ckpt $BWD \
      --out-dir $OUTP --num-episodes 30 --seed 42 --replan-every-steps $r --oracle-yaw \
      > $OUT/logs/bwd_${task}_r${r}_oracle.log 2>&1
    sr=$(grep -oE "success: [0-9/]+ = [0-9.]+%" $OUT/logs/bwd_${task}_r${r}_oracle.log | tail -1)
    echo "  bwd $task r=$r (oracle yaw) $sr" | tee -a $LOG
  done
done

python - <<'PY' 2>&1 | tee -a $LOG
import json
from pathlib import Path
out = Path("eval/oracle_yaw")
def _sr(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.load(open(p/"results.json"))["success_rate"]
    except: return None

md = ["# Oracle-yaw ablation (snap ON, default hold params, v11 models)\n"]
md.append("| task | planner | r | model_yaw | oracle_yaw | delta |")
md.append("|---|---|---|---|---|---|")
for t in ["NeedlePick","PegTransfer"]:
    for p in ["fwd","bwd"]:
        for r in [0, 60]:
            m = _sr(out / f"{p}_{t}_r{r}_model")
            o = _sr(out / f"{p}_{t}_r{r}_oracle")
            delta = (o-m) if (m is not None and o is not None) else None
            md.append(f"| {t} | {p} | {r} | {f'{m:.1%}' if m is not None else '—'} | "
                       f"{f'{o:.1%}' if o is not None else '—'} | "
                       f"{f'{delta:+.1%}' if delta is not None else '—'} |")
(out/"SUMMARY.md").write_text("\n".join(md)+"\n")
print("wrote", out/"SUMMARY.md")
PY
echo "oracle yaw end $(date)" | tee -a $LOG
