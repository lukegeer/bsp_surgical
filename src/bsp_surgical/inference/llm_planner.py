"""Planner interface: given (task name, scene observation, library), emit
an ordered list of primitive names to execute.

Two implementations:

  RulePlanner  — deterministic, reads a tiny hand-written table. No API
                 required. Used for reproducibility and as a ground truth
                 the LLM planner must match on known tasks.
  LLMPlanner   — structured prompt to Anthropic's Claude. Falls back to
                 the rule planner if `anthropic` isn't installed or
                 ANTHROPIC_API_KEY isn't set.

Both return `list[str]` of primitive names that exist in
`bsp_surgical.inference.primitive_library.REGISTRY`.
"""
from __future__ import annotations
import os
import json
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from bsp_surgical.inference.primitive_library import (
    REGISTRY, DESCRIPTIONS,
)


# ---- planner interface --------------------------------------------------

class Planner(Protocol):
    def plan(self, task_name: str, obs: dict) -> list[str]: ...


# ---- obs summariser for LLM ---------------------------------------------

def summarise_scene(task_name: str, obs: dict) -> dict:
    """Compact, LLM-readable description of the scene."""
    v = np.asarray(obs["observation"], dtype=np.float32)
    s = {
        "task": task_name,
        "gripper_xyz": [round(float(x), 3) for x in v[:3]],
        "achieved_goal": [round(float(x), 3) for x in obs["achieved_goal"]],
        "desired_goal":  [round(float(x), 3) for x in obs["desired_goal"]],
        "gripper_open_amount": float(v[6]) if v.shape[0] > 6 else None,
    }
    return s


# ---- rule-based planner -------------------------------------------------

_RULE_TABLE = {
    "NeedleReach":   ["reach_goal"],
    "NeedlePick":    ["approach_needle", "descend_to_grasp",
                      "grasp_needle", "lift_to_goal"],
    "GauzeRetrieve": ["approach_object", "descend_to_object",
                      "grasp_object", "lift_object"],
}


@dataclass
class RulePlanner:
    def plan(self, task_name: str, obs: dict) -> list[str]:
        if task_name not in _RULE_TABLE:
            # Fall back to the pick-lift plan — most tasks involve exactly
            # that. Safer default than raising.
            return _RULE_TABLE["NeedlePick"]
        return list(_RULE_TABLE[task_name])


# ---- LLM planner --------------------------------------------------------

_SYSTEM_PROMPT = """You are the high-level planner for a surgical robot arm.

You pick an ordered sequence of primitive skills from a fixed library.
The low-level controller will execute each primitive in order.

Output ONLY a JSON array of primitive names, e.g.
  ["approach_needle", "grasp_needle", "lift_to_goal"]

No explanation, no extra keys, just the JSON array.
"""


def _build_user_prompt(task_name: str, obs: dict) -> str:
    scene = summarise_scene(task_name, obs)
    lib = "\n".join(f"- {name}: {desc}" for name, desc in DESCRIPTIONS.items())
    return (
        f"Task: {task_name}\n\n"
        f"Scene:\n{json.dumps(scene, indent=2)}\n\n"
        f"Available primitives:\n{lib}\n\n"
        f"Return the ordered plan as a JSON array of primitive names."
    )


@dataclass
class LLMPlanner:
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 200
    temperature: float = 0.0
    # Cache: (task_name, round(achieved, 2), round(desired, 2)) -> plan.
    # Saves calls when the same scene is re-planned (e.g., during a
    # multi-episode eval where only the seed differs slightly).
    _cache: dict = None

    def __post_init__(self):
        if self._cache is None:
            self._cache = {}

    def _cache_key(self, task_name: str, obs: dict) -> tuple:
        ach = tuple(round(float(x), 2) for x in obs["achieved_goal"])
        des = tuple(round(float(x), 2) for x in obs["desired_goal"])
        return (task_name, ach, des)

    def plan(self, task_name: str, obs: dict) -> list[str]:
        key = self._cache_key(task_name, obs)
        if key in self._cache:
            return list(self._cache[key])
        try:
            import anthropic
        except ImportError:
            return RulePlanner().plan(task_name, obs)
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return RulePlanner().plan(task_name, obs)
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user",
                       "content": _build_user_prompt(task_name, obs)}],
        )
        text = msg.content[0].text.strip()
        # strip optional ``` fences
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        plan = json.loads(text)
        # sanity: drop unknown primitives silently rather than crash
        plan = [p for p in plan if p in REGISTRY]
        if not plan:
            plan = RulePlanner().plan(task_name, obs)
        self._cache[key] = plan
        return list(plan)


def make_planner(kind: str = "rule", **kwargs) -> Planner:
    if kind == "rule":
        return RulePlanner()
    if kind == "llm":
        return LLMPlanner(**kwargs)
    raise ValueError(kind)
