"""Primitive library: named skills that each expand to a concrete waypoint
and an execution contract (target, jaw, feedback body, min_hold_steps).

The library IS the options set the planner picks from. Each primitive
bundles what the RL actuator needs to run it:

  - target_xyz     : absolute world position the gripper body tracks
  - target_jaw     : jaw command for the execution window
  - feedback       : "ee" or "achieved" — which body's position we
                     treat as "where we are" for convergence check
  - min_hold_steps : physics-required dwell at target (e.g., grasp
                     needs ~10 sim steps for the gripper jaws to
                     actually close around the object). Part of the
                     skill contract, not an eval-level patch.

The IQL inverse executes these contracts. The planner (rule-based or
LLM) selects which primitives to invoke and in what order given the
task name.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Waypoint:
    target_xyz: np.ndarray
    target_jaw: float
    feedback: str = "ee"                  # or "achieved"
    min_hold_steps: int = 0
    target_roll: float | None = None       # gripper roll (obs[5]) target, if any
    pos_tol: float = 0.003                 # xyz arrival tolerance (m)
    roll_tol: float = 0.05                 # roll arrival tolerance (rad)

Primitive = Callable[[dict, dict], Waypoint]


def _obs_vec(obs) -> np.ndarray:
    return np.asarray(obs["observation"], dtype=np.float32)


def _desired(obs) -> np.ndarray:
    return np.asarray(obs["desired_goal"], dtype=np.float32)


def _needle_xyz(obs) -> np.ndarray:
    """NeedlePick obs[7:10] = needle body center. Falls back to achieved_goal."""
    v = _obs_vec(obs)
    if v.shape[0] >= 10:
        return v[7:10].astype(np.float32)
    return np.asarray(obs["achieved_goal"], dtype=np.float32)


# ---- primitives ---------------------------------------------------------

# Gripper base sits ~4.77 cm above needle tip when jaws are around
# the needle (calibrated from 200 oracle episodes, std=0). This is the
# fixed geometry of the tool, not a tuned hyperparameter.
GRIPPER_Z_OFFSET = 0.0477

def _target_gripper_roll(needle_yaw: float) -> float:
    """Closed-form gripper roll target for a given needle yaw, derived
    from oracle data at the jaw-close frame.

    Empirically (1000 oracle episodes), binned by needle_yaw:
        ny ∈ [+0.0, +0.5] → gr ≈ ny
        ny ∈ [-0.5, 0.0]  → gr ≈ π + ny
    i.e. target_gripper_roll = needle_yaw (mod π). The discontinuity at
    ny = 0 is a wrap, not multi-modality — jaw symmetry means roll θ and
    roll θ+π grasp the same way. The oracle consistently picks the
    representative in [0, π]."""
    return float(needle_yaw % np.pi)


def approach_needle(obs, ctx) -> Waypoint:
    """Move gripper 1 cm above the grasp position with jaws open and
    roll aligned to the needle axis. We need clearance above so roll
    can settle without the jaws sweeping through the needle."""
    achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
    tgt = achieved + np.array([0.0, 0.0, GRIPPER_Z_OFFSET + 0.01], dtype=np.float32)
    needle_yaw = float(np.asarray(obs["observation"])[18])
    return Waypoint(tgt, +0.5, feedback="ee", min_hold_steps=0,
                    target_roll=_target_gripper_roll(needle_yaw),
                    pos_tol=0.002, roll_tol=0.005)


def descend_to_grasp(obs, ctx) -> Waypoint:
    """Slowly lower the gripper from approach-above to grasp-height,
    jaws still open, roll held. Separating this from the jaw-close
    primitive prevents the descent from racing into the needle while
    the jaws are still wide."""
    achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
    tgt = achieved + np.array([0.0, 0.0, GRIPPER_Z_OFFSET], dtype=np.float32)
    needle_yaw = float(np.asarray(obs["observation"])[18])
    return Waypoint(tgt, +0.5, feedback="ee", min_hold_steps=2,
                    target_roll=_target_gripper_roll(needle_yaw),
                    pos_tol=0.001, roll_tol=0.01)


def grasp_needle(obs, ctx) -> Waypoint:
    """Close the jaw at the current gripper position (no xyz motion).
    Separated from descend_to_grasp so the jaws close AT the needle,
    not on the way down."""
    achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
    tgt = achieved + np.array([0.0, 0.0, GRIPPER_Z_OFFSET], dtype=np.float32)
    needle_yaw = float(np.asarray(obs["observation"])[18])
    return Waypoint(tgt, -0.5, feedback="ee", min_hold_steps=15,
                    target_roll=_target_gripper_roll(needle_yaw),
                    pos_tol=0.002, roll_tol=0.015)


def lift_to_goal(obs, ctx) -> Waypoint:
    """Move to the task's desired_goal while holding (jaw closed).
    Feedback is the achieved_goal because we're moving the needle.
    min_hold_steps=3 so the env's success check has a frame to fire
    after arrival."""
    return Waypoint(_desired(obs), -0.5, feedback="achieved", min_hold_steps=3)


def reach_goal(obs, ctx) -> Waypoint:
    """Plain reach: move to desired_goal, jaw untouched."""
    return Waypoint(_desired(obs), 0.0, feedback="achieved", min_hold_steps=3)


# ---- axis-agnostic object primitives (for gauze and anything with no
# meaningful yaw axis). Same shape as the needle variants but omit the
# target_roll, so the gripper keeps whatever roll it spawned with. -----

def approach_object(obs, ctx) -> Waypoint:
    """Move gripper 1 cm above the object (achieved_goal), jaws open,
    no roll alignment."""
    achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
    tgt = achieved + np.array([0.0, 0.0, GRIPPER_Z_OFFSET + 0.01], dtype=np.float32)
    return Waypoint(tgt, +0.5, feedback="ee", min_hold_steps=0,
                    pos_tol=0.002)


def descend_to_object(obs, ctx) -> Waypoint:
    """Lower gripper to object level, jaws still open."""
    achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
    tgt = achieved + np.array([0.0, 0.0, GRIPPER_Z_OFFSET], dtype=np.float32)
    return Waypoint(tgt, +0.5, feedback="ee", min_hold_steps=2,
                    pos_tol=0.001)


def grasp_object(obs, ctx) -> Waypoint:
    """Close jaws at the object."""
    achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
    tgt = achieved + np.array([0.0, 0.0, GRIPPER_Z_OFFSET], dtype=np.float32)
    return Waypoint(tgt, -0.5, feedback="ee", min_hold_steps=15,
                    pos_tol=0.002)


def lift_object(obs, ctx) -> Waypoint:
    """Lift to desired_goal, holding (jaws closed)."""
    return Waypoint(_desired(obs), -0.5, feedback="achieved", min_hold_steps=3)


REGISTRY: dict[str, Primitive] = {
    "approach_needle":   approach_needle,
    "descend_to_grasp":  descend_to_grasp,
    "grasp_needle":      grasp_needle,
    "lift_to_goal":      lift_to_goal,
    "reach_goal":        reach_goal,
    # Axis-agnostic (soft/rotation-less) variants
    "approach_object":   approach_object,
    "descend_to_object": descend_to_object,
    "grasp_object":      grasp_object,
    "lift_object":       lift_object,
}


# ---- human-readable descriptions (used in LLM prompt) ----

DESCRIPTIONS: dict[str, str] = {
    "approach_needle":
        "Move gripper to a position about 1 cm above the needle, jaw open, "
        "aligned to the needle's yaw axis. Use when the gripper is far and "
        "we need to get into position without hitting the needle.",
    "descend_to_grasp":
        "Lower the gripper from the approach pose down to needle level, "
        "jaw still open. Use after approach_needle so the jaws end up "
        "straddling the needle ready to close.",
    "grasp_needle":
        "Close the jaw while positioned at the needle. Captures the needle.",
    "lift_to_goal":
        "Move to the task's desired_goal position while keeping the jaw closed. "
        "Use after grasp_needle for pick-and-lift tasks.",
    "reach_goal":
        "Move the gripper to desired_goal without touching the jaw. Use for "
        "reach-only tasks with no manipulation.",
}
