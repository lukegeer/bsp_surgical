"""LLM-based high-level planner.

Given a task description in natural language, query the local Claude CLI
(via `claude --print`) to emit a structured plan: a sequence of phase
labels that our AR regressor can index. This is the SayCan-style layer
above our learned subgoal generator.

Cached to JSON so we don't re-query each eval episode — the plan is a
function of the task, not the episode.

Output schema (JSON per task):
  {
    "task": "<name>",
    "description": "<natural-language instruction to LLM>",
    "phases": ["approach", "descend", "grasp", "lift", "translate", "release"],
    "rationale": "<LLM's short explanation>",
    "raw_response": "<full LLM text>"
  }

Phase vocabulary is fixed (not task-specific):
  approach    — hover above the target object
  descend     — move down to grasp height
  grasp       — close the jaws at the object
  lift_up     — raise the grasped object clear of obstacles
  translate   — move laterally to the goal location (object in hand)
  descend_to_place — lower the object to the goal
  release     — open the jaws to drop the object
  reach_goal  — move end-effector to goal with no object (needle-reach)

This fixed vocabulary is the 'affordance library' of SayCan. We don't let
the LLM invent new phase names; we let it select + order from this set.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import textwrap
from pathlib import Path


PHASE_VOCAB = [
    "approach",
    "descend",
    "grasp",
    "lift_up",
    "translate",
    "descend_to_place",
    "release",
    "reach_goal",
]


TASK_DESCRIPTIONS = {
    "NeedleReach": (
        "The gripper starts at a rest position. There is a tray with a "
        "goal marker. The robot must move its end-effector to the goal "
        "position. No object to grasp. Reach the goal directly."
    ),
    "NeedlePick": (
        "A curved surgical needle lies on a tray with random orientation. "
        "The gripper must approach, descend to the needle, grasp it by "
        "closing the jaws around the needle's body, then lift the needle "
        "to a goal position above the tray."
    ),
    "GauzeRetrieve": (
        "A flat piece of gauze sits on a tray. The gripper must approach "
        "from above, descend onto the gauze, pinch it by closing the jaws, "
        "and lift it to a goal position."
    ),
    "PegTransfer": (
        "A cylindrical peg sits in a source peg-board slot. The gripper "
        "must pick the peg from the source slot, raise it to clear the "
        "peg board, translate laterally above the goal slot, then descend "
        "to place the peg into the goal slot. Jaws close during pick, "
        "stay closed during transport, open at the goal to release."
    ),
    "MatchBoard": (
        "A small block must be picked from its starting location and placed "
        "into a matching slot on a board. Pick with gripper closure, lift "
        "clear of the board, translate to match location, descend, release."
    ),
    "PickAndPlace": (
        "A cylindrical object sits on a surface. Pick it by closing the "
        "gripper, lift to a safe height, translate to the goal position, "
        "descend, release the object at the target."
    ),
}


def build_prompt(task_name: str, task_desc: str) -> str:
    vocab_str = "\n".join(f"  - {p}" for p in PHASE_VOCAB)
    return textwrap.dedent(f"""\
        You are a robotics task planner. Your job is to decompose a
        manipulation task into a sequence of motion phases, using ONLY
        the phase vocabulary below. Each phase is a high-level action that
        a low-level controller can execute.

        Phase vocabulary (use only these — do not invent new names):
        {vocab_str}

        Task name: {task_name}
        Task description: {task_desc}

        Output a JSON object with three keys:
          "phases": a list of phase names from the vocabulary, in execution
                     order. Include only the phases needed. Typical lengths
                     range from 1 (pure reach) to 7 (pick-and-place with
                     release).
          "rationale": a one-sentence explanation of why this sequence.
          "plan_length": the integer count of phases.

        Output ONLY the JSON object, no surrounding prose. Example:
        {{"phases": ["approach", "descend", "grasp", "lift_up"],
          "rationale": "Short reach-pick task.",
          "plan_length": 4}}
        """)


def call_llm(prompt: str, model: str = None) -> str:
    """Call the claude CLI in non-interactive mode."""
    cmd = ["claude", "--print"]
    if model:
        cmd.extend(["--model", model])
    result = subprocess.run(cmd, input=prompt, capture_output=True,
                              text=True, timeout=120)
    return result.stdout.strip()


def parse_llm_response(raw: str) -> dict:
    """Extract the first JSON object from the response."""
    import re
    # Strip code fences if present
    raw_stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    # Find the first {...} block
    m = re.search(r"\{.*\}", raw_stripped, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in response: {raw[:200]!r}")
    return json.loads(m.group(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASK_DESCRIPTIONS),
                    help="Tasks to generate plans for.")
    ap.add_argument("--out",   type=Path, default=Path("eval/llm_plans.json"))
    ap.add_argument("--force", action="store_true",
                    help="Re-query even if cached.")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if args.out.exists() and not args.force:
        cache = json.loads(args.out.read_text())

    for task in args.tasks:
        if task in cache and not args.force:
            print(f"[cached] {task}: {cache[task].get('phases')}")
            continue
        desc = TASK_DESCRIPTIONS.get(task)
        if desc is None:
            print(f"[skip] no description for {task}"); continue
        prompt = build_prompt(task, desc)
        print(f"[querying] {task}...")
        try:
            raw = call_llm(prompt)
            parsed = parse_llm_response(raw)
            for p in parsed.get("phases", []):
                if p not in PHASE_VOCAB:
                    print(f"  WARNING: unknown phase {p} (not in vocab)")
            cache[task] = dict(
                task=task,
                description=desc,
                phases=parsed.get("phases", []),
                rationale=parsed.get("rationale", ""),
                plan_length=parsed.get("plan_length", len(parsed.get("phases", []))),
                raw_response=raw,
            )
            print(f"  -> phases: {parsed.get('phases')}")
            print(f"  -> rationale: {parsed.get('rationale')}")
        except Exception as e:
            print(f"  ERROR on {task}: {e}")
            cache[task] = dict(task=task, error=str(e), raw_response=raw if "raw" in dir() else None)

    args.out.write_text(json.dumps(cache, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
