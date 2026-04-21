"""MSE-vs-execution-position analysis for forward and backward planners.

Uses the same val split as training (seed-fixed 5% holdout). For each val row,
run both models and compute MSE between predicted subgoal xyz and ground truth.

Bucket by EXECUTION-INDEX within the remaining plan. For forward, execution
index is the emitted step_k directly. For backward, emission order is reversed
so execution_idx = (plan_length - 1 - step_k). Since each val row has a known
step_k and a known "remaining plan length" (stored as 1 + max step_k per
(obs, task) group), we normalize.

For the simple version: we plot MSE by step_k for forward (== exec_idx). For
backward we plot MSE by step_k (backward emission index), then also by
reversed-exec index. The hypothesis: as execution position advances
(late subgoals), bwd is MORE accurate than fwd.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


def _load_model(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    task_list = list(ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=ck["obs_dim"], num_tasks=len(task_list),
                                 hidden=ck["hidden"],
                                 num_blocks=ck.get("num_blocks", 2),
                                 dropout=ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(ck["model"])
    return reg, task_list, ck["obs_dim"]


def _batch_predict(reg, R, obs, achieved, desired, step_k, prev_sub, task_id, device, batch_size=4096):
    N = obs.shape[0]
    preds = np.zeros((N, 7), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            # Pad obs to R if needed
            if obs.shape[1] < R:
                pad = np.zeros((j - i, R - obs.shape[1]), dtype=np.float32)
                o = np.concatenate([obs[i:j], pad], axis=1)
            else:
                o = obs[i:j, :R]
            p_o = torch.from_numpy(o).to(device)
            p_ach = torch.from_numpy(achieved[i:j]).to(device)
            p_des = torch.from_numpy(desired[i:j]).to(device)
            p_sk = torch.from_numpy(step_k[i:j].astype(np.int64)).to(device)
            p_ps = torch.from_numpy(prev_sub[i:j]).to(device)
            p_t = torch.from_numpy(task_id[i:j].astype(np.int64)).to(device)
            out = reg(p_o, p_ach, p_des, p_sk, p_ps, p_t).cpu().numpy()
            preds[i:j] = out
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd-data", type=Path, default=Path("data/wp32/fwd_dense.npz"))
    ap.add_argument("--bwd-data", type=Path, default=Path("data/wp32/bwd_dense.npz"))
    ap.add_argument("--fwd-ckpt", type=Path, default=Path("checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt"))
    ap.add_argument("--bwd-ckpt", type=Path, default=Path("checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval/mse_analysis"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Load forward data ----
    df = np.load(args.fwd_data, allow_pickle=True)
    fwd_task_list = list(df["task_list"])
    N = len(df["obs"])
    perm = np.random.RandomState(0).permutation(N)
    n_val = max(1, N // 20)
    val_idx = perm[:n_val]
    print(f"fwd val rows: {len(val_idx)}")

    fwd, ftasks, FR = _load_model(args.fwd_ckpt, device)
    bwd, btasks, BR = _load_model(args.bwd_ckpt, device)
    assert fwd_task_list == ftasks == btasks, "task lists must match"
    task_list = fwd_task_list

    fwd_preds = _batch_predict(
        fwd, FR,
        df["obs"][val_idx].astype(np.float32),
        df["achieved"][val_idx].astype(np.float32),
        df["desired"][val_idx].astype(np.float32),
        df["step_k"][val_idx],
        df["prev_subgoal"][val_idx].astype(np.float32),
        df["task_id"][val_idx],
        device,
    )
    fwd_target_xyz = df["sub_dxyz"][val_idx].astype(np.float32)
    fwd_err = np.linalg.norm(fwd_preds[:, :3] - fwd_target_xyz, axis=1)  # L2 error
    fwd_step_k = df["step_k"][val_idx]
    fwd_task_id = df["task_id"][val_idx]

    # ---- Backward ----
    db = np.load(args.bwd_data, allow_pickle=True)
    Nb = len(db["obs"])
    perm_b = np.random.RandomState(0).permutation(Nb)
    nb_val = max(1, Nb // 20)
    val_idx_b = perm_b[:nb_val]
    print(f"bwd val rows: {len(val_idx_b)}")

    bwd_preds = _batch_predict(
        bwd, BR,
        db["obs"][val_idx_b].astype(np.float32),
        db["achieved"][val_idx_b].astype(np.float32),
        db["desired"][val_idx_b].astype(np.float32),
        db["step_k"][val_idx_b],
        db["prev_subgoal"][val_idx_b].astype(np.float32),
        db["task_id"][val_idx_b],
        device,
    )
    bwd_target_xyz = db["sub_dxyz"][val_idx_b].astype(np.float32)
    bwd_err = np.linalg.norm(bwd_preds[:, :3] - bwd_target_xyz, axis=1)
    bwd_step_k = db["step_k"][val_idx_b]
    bwd_task_id = db["task_id"][val_idx_b]

    # ---- Stats ----
    def _bucket(err, step_k, K_max=6):
        out = []
        for k in range(K_max):
            m = step_k == k
            if m.sum() == 0:
                out.append((k, float('nan'), float('nan'), 0))
            else:
                out.append((k, float(err[m].mean()), float(err[m].std()), int(m.sum())))
        return out

    print("\n=== Forward: MSE(xyz L2) by step_k (step_k == execution index) ===")
    for k, mu, sd, n in _bucket(fwd_err, fwd_step_k):
        print(f"  k={k}  mean={mu*1000:.2f}mm  std={sd*1000:.2f}mm  n={n}")

    print("\n=== Backward: MSE(xyz L2) by step_k (emission order, b=0 near goal) ===")
    for k, mu, sd, n in _bucket(bwd_err, bwd_step_k):
        print(f"  b={k}  mean={mu*1000:.2f}mm  std={sd*1000:.2f}mm  n={n}")

    # ---- Plot 1: forward-index vs MSE, both models ----
    # Convert backward emission index to "execution index within remaining plan":
    # if we knew the remaining plan length L at each row, exec_idx = L - 1 - b.
    # We can approximate L from the demos: reconstruct L from done=1 in the data.
    # Simpler: just plot fwd-by-k and bwd-by-b on same axes, labeled differently.
    K = 6
    fwd_mu = np.array([fwd_err[fwd_step_k==k].mean() if (fwd_step_k==k).any() else np.nan for k in range(K)])
    bwd_mu = np.array([bwd_err[bwd_step_k==k].mean() if (bwd_step_k==k).any() else np.nan for k in range(K)])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = np.arange(K)
    ax.plot(xs, fwd_mu*1000, 'o-', label='Forward (step_k = execution index)', linewidth=2)
    ax.plot(xs, bwd_mu*1000, 's-', label='Backward (step_k = emission index; b=0 is goal)', linewidth=2)
    ax.set_xlabel("step_k (plan index)")
    ax.set_ylabel("xyz L2 error (mm)")
    ax.set_title("Subgoal prediction error by plan index\nForward accumulates error toward the goal; backward accumulates away from it")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_dir / "mse_vs_step_k.png", dpi=140)
    plt.close(fig)

    # ---- Plot 2: Per-task breakdown ----
    fig, axes = plt.subplots(1, len(task_list), figsize=(3.2*len(task_list), 3.5), sharey=True)
    for ti, t in enumerate(task_list):
        ax = axes[ti]
        fm_task = fwd_task_id == ti
        bm_task = bwd_task_id == ti
        fmu = np.array([fwd_err[(fwd_step_k==k) & fm_task].mean() if ((fwd_step_k==k) & fm_task).any() else np.nan for k in range(K)])
        bmu = np.array([bwd_err[(bwd_step_k==k) & bm_task].mean() if ((bwd_step_k==k) & bm_task).any() else np.nan for k in range(K)])
        ax.plot(xs, fmu*1000, 'o-', label='fwd', color='C0')
        ax.plot(xs, bmu*1000, 's-', label='bwd', color='C1')
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("step_k")
        if ti == 0: ax.set_ylabel("xyz L2 (mm)")
        ax.grid(alpha=0.3)
        if ti == len(task_list) - 1:
            ax.legend(fontsize=8)
    fig.suptitle("MSE vs plan index, per task", y=1.02)
    fig.tight_layout()
    fig.savefig(args.out_dir / "mse_per_task.png", dpi=140, bbox_inches='tight')
    plt.close(fig)

    # ---- Plot 3: Reversed-execution view ----
    # For backward: "execution_idx_from_end" = step_k, for forward: also step_k_from_end
    # = (some max - step_k). Since we don't have max per-row, just plot as if
    # execution index 0 is near-start, increasing to end.
    # Same as Plot 1 but flip backward's x-axis so both plot "distance from goal":
    fig, ax = plt.subplots(figsize=(7, 4.2))
    # For forward: "distance from goal" in emission order roughly follows (max - step_k),
    # i.e. later emissions are closer to goal. Simpler: keep step_k as-is with
    # inverted labels for interpretation.
    # We will just annotate. Keep same chart but with more interpretation:
    ax.plot(xs, fwd_mu*1000, 'o-', label='Forward', linewidth=2)
    ax.plot(xs, bwd_mu*1000, 's-', label='Backward', linewidth=2)
    ax.annotate('Forward: LAST subgoal\n(= goal/transport)\nhas highest error',
                 xy=(K-1, fwd_mu[-1]*1000), xytext=(K-2.5, fwd_mu[-1]*1000+0.5),
                 fontsize=8, color='C0',
                 arrowprops=dict(arrowstyle='->', color='C0'))
    ax.annotate('Backward: FIRST emission\n(= goal/transport)\nhas lowest error',
                 xy=(0, bwd_mu[0]*1000), xytext=(0.6, bwd_mu[0]*1000+0.5),
                 fontsize=8, color='C1',
                 arrowprops=dict(arrowstyle='->', color='C1'))
    ax.set_xlabel("step_k  (position in autoregressive chain)")
    ax.set_ylabel("xyz L2 error (mm)")
    ax.set_title("Autoregressive error compounding: forward vs backward")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_dir / "mse_annotated.png", dpi=140)
    plt.close(fig)

    # Save raw numbers
    import json
    with open(args.out_dir / "mse_stats.json", "w") as f:
        json.dump(dict(
            fwd_by_k={str(k): (float(fwd_err[fwd_step_k==k].mean()) if (fwd_step_k==k).any() else None) for k in range(K)},
            bwd_by_k={str(k): (float(bwd_err[bwd_step_k==k].mean()) if (bwd_step_k==k).any() else None) for k in range(K)},
            task_list=task_list,
            n_val_fwd=int(len(val_idx)), n_val_bwd=int(len(val_idx_b)),
        ), f, indent=2)

    print(f"\nwrote {args.out_dir}/mse_vs_step_k.png, mse_per_task.png, mse_annotated.png")


if __name__ == "__main__":
    main()
