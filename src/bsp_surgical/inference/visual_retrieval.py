"""Visual-retrieval planner and primitives: the LBP side of the pipeline.

At test time we have RGB+depth+segmentation from the simulator. We encode
the current frame with the trained RGBDSegEncoder to get z_now (128-d).
For each phase in the plan, we 1-NN retrieve the library entry whose
stored z_start is closest to z_now, then use *that entry's* stored
proprio_end to produce a Waypoint target.

This replaces the scripted primitive geometry (`GRIPPER_Z_OFFSET`, etc.)
with purely data-driven retrieval — the planner's only knowledge comes
from the visual encoder's latent distance, not hand-calibrated
constants. That's the Backward Latent Subgoal Planning narrative: the
subgoal is picked in latent space, not in workspace coordinates.

Left intentionally simple: 1-NN per phase. A stronger version (diffusion
over latents between z_now and z_goal) slots into the same interface —
see `subgoal_diffusion.py`.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bsp_surgical.inference.primitive_library import Waypoint
from bsp_surgical.models.rgbd_encoder import (
    RGBDSegEncoder, NEEDLEPICK_SEG_MAP, seg_to_onehot,
)


@dataclass
class VisualRetriever:
    """Loads a trained RGBDSegEncoder + a primitive_lib_v4-style .npz
    library. Serves per-phase 1-NN retrieval from encoded observations."""
    encoder: RGBDSegEncoder
    library: dict
    num_seg: int
    fixed_seg_map: dict | None
    device: torch.device

    @classmethod
    def load(cls, dynamics_ckpt: Path, library_npz: Path,
             device: str | torch.device = "cuda") -> "VisualRetriever":
        device = torch.device(device)
        dyn = torch.load(dynamics_ckpt, map_location=device, weights_only=False)
        num_seg = dyn["num_seg_channels"]
        feat = dyn["feature_dim"]
        fixed_map = (NEEDLEPICK_SEG_MAP if dyn.get("fixed_seg_map") == "needlepick"
                     else None)
        encoder = RGBDSegEncoder(num_seg_channels=num_seg, resolution=128,
                                 feature_dim=feat).to(device).eval()
        encoder.load_state_dict(dyn["encoder"])
        lib = dict(np.load(library_npz, allow_pickle=True))
        return cls(encoder=encoder, library=lib, num_seg=num_seg,
                   fixed_seg_map=fixed_map, device=device)

    def encode(self, rgb: np.ndarray, seg: np.ndarray,
               depth: np.ndarray) -> np.ndarray:
        rgb_t = (torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0)
                 .to(self.device) / 255.0)
        seg_t = torch.from_numpy(seg_to_onehot(seg, self.num_seg,
                                               self.fixed_seg_map)
                                  ).unsqueeze(0).to(self.device)
        dep_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            z = self.encoder(rgb_t, seg_t, dep_t).squeeze(0).cpu().numpy()
        return z

    def retrieve_phase(self, phase: str, z_now: np.ndarray, k: int = 1
                        ) -> list[dict]:
        """Return the k library entries whose stored z_start_of_ep is
        closest to z_now. Each entry is a dict with z_start, z_end,
        proprio_end, ep_name, end_idx."""
        zs = self.library[f"{phase}__z_start"]
        d = np.linalg.norm(zs - z_now[None, :], axis=-1)
        order = np.argsort(d)[:k]
        out = []
        for i in order:
            out.append({
                "z_start": zs[i],
                "z_end": self.library[f"{phase}__z_end"][i],
                "proprio_end": self.library[f"{phase}__proprio_end"][i],
                "ep_name": str(self.library[f"{phase}__ep_name"][i]),
                "end_idx": int(self.library[f"{phase}__end_idx"][i]),
                "dist": float(d[i]),
            })
        return out


# Per-phase "how to extract target_xyz from proprio_end" rules.
# proprio_end is a 19-d obs row at the phase-end frame. The interpretation:
#   [:3]    = ee base xyz  — where the gripper ended up
#   [13:16] = needle tip xyz (achieved_goal proxy)
#
# For approach/grasp, the target is where the *ee* ends up (so we can
# tell the actuator "drive the gripper here"). For lift, the target is
# where the *needle* ends up (we drive achieved_goal to desired_goal).
_PHASE_EXTRACT = {
    "approach_needle":
        dict(target_slot=slice(0, 3),  feedback="ee",        jaw=+0.5,
             min_hold=0),
    "grasp_needle":
        dict(target_slot=slice(0, 3),  feedback="ee",        jaw=-0.5,
             min_hold=10),
    "lift_to_goal":
        dict(target_slot=slice(13, 16), feedback="achieved", jaw=-0.5,
             min_hold=3),
}


def visual_waypoints(retriever: VisualRetriever,
                     plan: list[str],
                     rgb: np.ndarray, seg: np.ndarray, depth: np.ndarray,
                     obs: dict,
                     k: int = 1) -> list[Waypoint]:
    """Encode the current frame once; produce one Waypoint per phase
    via 1-NN retrieval in the library."""
    z_now = retriever.encode(rgb, seg, depth)
    out: list[Waypoint] = []
    for phase in plan:
        if phase == "lift_to_goal":
            # Lift target is *always* the env's desired_goal, not a
            # library entry — the library's demos each end at *their*
            # desired_goal, which won't match ours. So for the final
            # phase we honour the task's actual goal.
            tgt = np.asarray(obs["desired_goal"], dtype=np.float32)
            out.append(Waypoint(tgt, -0.5, feedback="achieved",
                                min_hold_steps=3))
            continue
        rule = _PHASE_EXTRACT[phase]
        hits = retriever.retrieve_phase(phase, z_now, k=k)
        props = np.stack([h["proprio_end"] for h in hits])
        target = props[:, rule["target_slot"]].mean(axis=0).astype(np.float32)
        out.append(Waypoint(
            target_xyz=target, target_jaw=rule["jaw"],
            feedback=rule["feedback"], min_hold_steps=rule["min_hold"],
        ))
    return out
