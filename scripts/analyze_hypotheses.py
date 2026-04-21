"""H1-H4 analysis: why does backward beat forward?

H1: Z-bias per step_k per task (systematic offset in predicted dxyz)
H2: Plan length distribution from eval results
H3: Needle slide during approach phase (needs trajectory captures)
H4: Approach trajectory shape (z-dominance vs xy-dominance)

H1+H2 use existing val data and results.json.
H3+H4 are done in a separate script that captures trajectories.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


def _load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    task_list = list(ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=ck["obs_dim"], num_tasks=len(task_list),
                                 hidden=ck["hidden"],
                                 num_blocks=ck.get("num_blocks", 2),
                                 dropout=ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(ck["model"])
    return reg, task_list, ck["obs_dim"]


def batch_predict(reg, R, mask, d, device, batch=4096):
    idx = np.where(mask)[0]
    if len(idx) == 0: return None, None
    obs = d["obs"][idx].astype(np.float32)
    ach = d["achieved"][idx].astype(np.float32)
    des = d["desired"][idx].astype(np.float32)
    sk  = d["step_k"][idx].astype(np.int64)
    ps  = d["prev_subgoal"][idx].astype(np.float32)
    ti  = d["task_id"][idx].astype(np.int64)
    preds = np.zeros((len(idx), 7), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            j = min(i + batch, len(idx))
            if obs.shape[1] < R:
                pad = np.zeros((j-i, R - obs.shape[1]), dtype=np.float32)
                o = np.concatenate([obs[i:j], pad], axis=1)
            else:
                o = obs[i:j, :R]
            out = reg(torch.from_numpy(o).to(device),
                       torch.from_numpy(ach[i:j]).to(device),
                       torch.from_numpy(des[i:j]).to(device),
                       torch.from_numpy(sk[i:j]).to(device),
                       torch.from_numpy(ps[i:j]).to(device),
                       torch.from_numpy(ti[i:j]).to(device)).cpu().numpy()
            preds[i:j] = out
    return preds, idx


def analyze_h1(out_dir, device):
    print("=" * 60)
    print("H1: Z-BIAS PER STEP_K PER TASK")
    print("=" * 60)
    df = np.load("data/wp32/fwd_dense.npz", allow_pickle=True)
    dbw = np.load("data/wp32/bwd_dense.npz", allow_pickle=True)
    fwd, ftasks, FR = _load("checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt", device)
    bwd, btasks, BR = _load("checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt", device)
    assert ftasks == btasks
    task_list = ftasks

    # Use val split (first 5% by fixed perm)
    for direction, d, reg, R in [("fwd", df, fwd, FR), ("bwd", dbw, bwd, BR)]:
        N = len(d["obs"])
        perm = np.random.RandomState(0).permutation(N)
        n_val = max(1, N // 20)
        val_idx = perm[:n_val]
        mask = np.zeros(N, dtype=bool); mask[val_idx] = True

        preds, idx = batch_predict(reg, R, mask, d, device)
        tgt = d["sub_dxyz"][idx].astype(np.float32)
        step_k = d["step_k"][idx]
        task_id = d["task_id"][idx]

        print(f"\n{direction} dxyz bias per step_k per task (mean predicted − mean target, mm):")
        print(f"{'task':<16}", " ".join(f"k={k}" for k in range(4)))
        for ti, t in enumerate(task_list):
            row = [f"{t:<16}"]
            for k in range(4):
                m = (step_k == k) & (task_id == ti)
                if m.sum() == 0:
                    row.append("  —     ")
                else:
                    bz = (preds[m, 2] - tgt[m, 2]).mean() * 1000
                    bx = (preds[m, 0] - tgt[m, 0]).mean() * 1000
                    by = (preds[m, 1] - tgt[m, 1]).mean() * 1000
                    row.append(f"({bx:+.1f},{by:+.1f},{bz:+.1f})mm")
            print(" ".join(row))

    # Plot z-bias comparison
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5), sharey=True)
    for ti, t in enumerate(task_list):
        ax = axes[ti]
        for direction, d, reg, R, color in [("fwd", df, fwd, FR, "C0"),
                                                ("bwd", dbw, bwd, BR, "C1")]:
            N = len(d["obs"])
            perm = np.random.RandomState(0).permutation(N)
            val_idx = perm[:max(1, N // 20)]
            mask = np.zeros(N, dtype=bool); mask[val_idx] = True
            preds, idx = batch_predict(reg, R, mask, d, device)
            tgt = d["sub_dxyz"][idx].astype(np.float32)
            step_k = d["step_k"][idx]; task_id = d["task_id"][idx]
            ks = list(range(5))
            zs = []
            for k in ks:
                m = (step_k == k) & (task_id == ti)
                zs.append((preds[m, 2] - tgt[m, 2]).mean() * 1000 if m.sum() > 0 else np.nan)
            ax.plot(ks, zs, 'o-', color=color, label=direction, linewidth=2)
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(t, fontsize=10); ax.set_xlabel("step_k")
        if ti == 0: ax.set_ylabel("z-bias (mm)")
        ax.grid(alpha=0.3)
        if ti == 0: ax.legend()
    fig.suptitle("H1: Predicted-minus-oracle z bias by step_k per task", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "H1_z_bias.png", dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"wrote {out_dir/'H1_z_bias.png'}")


def analyze_h2(out_dir):
    print("\n" + "=" * 60)
    print("H2: PLAN LENGTH DISTRIBUTION")
    print("=" * 60)
    # Look at final_gain5 results for fwd and bwd, plus iter3 if available
    for tag, base in [("final_gain5", Path("eval/final_gain5"))]:
        for task in ["NeedlePick", "GauzeRetrieve"]:
            for p in ["fwd", "bwd"]:
                for r in [0, 60]:
                    results_file = base / f"{p}_{task}_r{r}" / "results.json"
                    if not results_file.exists(): continue
                    d = json.load(open(results_file))
                    plan_lens = []
                    for ep in d["per_episode"]:
                        pl = ep.get("plan_length") or ep.get("subgoals_emitted") or len(ep.get("subs", []))
                        plan_lens.append(pl)
                    if plan_lens:
                        import collections
                        dist = collections.Counter(plan_lens)
                        dist_str = " ".join(f"L={k}:{v}" for k, v in sorted(dist.items()))
                        print(f"  {p} {task} r={r}  mean={np.mean(plan_lens):.2f}  dist: {dist_str}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("eval/hypotheses"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    analyze_h1(args.out_dir, device)
    analyze_h2(args.out_dir)


if __name__ == "__main__":
    main()
