"""MSE analysis restricted to start-of-demo observations only.

The full-dataset MSE averages over obs sampled at all rollout times. At r=0
eval, we only use obs_init. This script isolates predictions from obs_init.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, torch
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fwd-data", type=Path, default=Path("data/wp32/fwd_dense.npz"))
    ap.add_argument("--bwd-data", type=Path, default=Path("data/wp32/bwd_dense.npz"))
    ap.add_argument("--fwd-ckpt", type=Path, default=Path("checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt"))
    ap.add_argument("--bwd-ckpt", type=Path, default=Path("checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load datasets
    df = np.load(args.fwd_data, allow_pickle=True)
    db = np.load(args.bwd_data, allow_pickle=True)

    # "Start-of-demo" rows are identified by step_k=0 AND the obs being the
    # demo's first observation. With dense sampling every 20 steps, the first
    # sample (t=0 of each demo) is the start. But we don't have a demo-id per
    # row. Heuristic: step_k=0 and prev_subgoal all zeros. Both indicate a
    # fresh plan-build from obs_init.
    def filter_init(d):
        mask = (d["step_k"] == 0) & (np.abs(d["prev_subgoal"]).sum(axis=1) < 1e-6)
        return mask

    fmask = filter_init(df)
    bmask = filter_init(db)
    print(f"fwd init-rows: {int(fmask.sum())} / {len(fmask)}")
    print(f"bwd init-rows: {int(bmask.sum())} / {len(bmask)}")

    fwd, _, FR = _load(args.fwd_ckpt, device)
    bwd, _, BR = _load(args.bwd_ckpt, device)

    def batch_pred(reg, R, mask, data, batch=4096):
        idx = np.where(mask)[0]
        if len(idx) == 0: return None, None
        obs = data["obs"][idx].astype(np.float32)
        ach = data["achieved"][idx].astype(np.float32)
        des = data["desired"][idx].astype(np.float32)
        sk  = data["step_k"][idx].astype(np.int64)
        ps  = data["prev_subgoal"][idx].astype(np.float32)
        ti  = data["task_id"][idx].astype(np.int64)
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

    fp, fidx = batch_pred(fwd, FR, fmask, df)
    bp, bidx = batch_pred(bwd, BR, bmask, db)

    # Errors
    fwd_err = np.linalg.norm(fp[:, :3] - df["sub_dxyz"][fidx], axis=1)
    bwd_err = np.linalg.norm(bp[:, :3] - db["sub_dxyz"][bidx], axis=1)
    fwd_task = df["task_id"][fidx]
    bwd_task = db["task_id"][bidx]

    print(f"\n=== Overall start-of-demo MSE (L2, mm) ===")
    print(f"Forward  k=0 @ init: mean={fwd_err.mean()*1000:.2f}mm  median={np.median(fwd_err)*1000:.2f}mm  n={len(fwd_err)}")
    print(f"Backward b=0 @ init: mean={bwd_err.mean()*1000:.2f}mm  median={np.median(bwd_err)*1000:.2f}mm  n={len(bwd_err)}")

    print(f"\n=== By task (start-of-demo only) ===")
    task_list = list(df["task_list"])
    for ti, t in enumerate(task_list):
        fm = fwd_task == ti
        bm = bwd_task == ti
        print(f"{t:<14} fwd: {fwd_err[fm].mean()*1000:.2f}mm (n={fm.sum()})   "
               f"bwd: {bwd_err[bm].mean()*1000:.2f}mm (n={bm.sum()})")

    # Bias (mean residual vector)
    print(f"\n=== Mean residual per axis (bias) — start-of-demo ===")
    for ti, t in enumerate(task_list):
        fm = fwd_task == ti; bm = bwd_task == ti
        if fm.sum() == 0 or bm.sum() == 0: continue
        f_bias = (fp[fm, :3] - df["sub_dxyz"][fidx][fm]).mean(axis=0) * 1000
        b_bias = (bp[bm, :3] - db["sub_dxyz"][bidx][bm]).mean(axis=0) * 1000
        print(f"{t:<14} fwd bias=({f_bias[0]:+.2f},{f_bias[1]:+.2f},{f_bias[2]:+.2f})mm   "
               f"bwd bias=({b_bias[0]:+.2f},{b_bias[1]:+.2f},{b_bias[2]:+.2f})mm")


if __name__ == "__main__":
    main()
