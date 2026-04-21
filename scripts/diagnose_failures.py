"""Inspect per-episode failure modes from an existing eval results.json.

Categorizes failures:
  - plan_unreachable: some subgoal never arrived (min_d > pos_tol at timeout)
  - arrived_but_failed: all subgoals reached but task failed
     → subdivided by whether the grasp subgoal arrived with jaw closed
  - timed_out: episode ran to max_steps without arriving at any subgoal
  - short_plan: plan had < 3 subgoals (missing approach/grasp/transport)
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def classify(ep, pos_tol=0.003):
    subs = ep.get("subs", [])
    arrived_flags = [s.get("arrived", False) for s in subs]
    n_arrived = sum(arrived_flags)
    n_subs = len(subs)
    if ep["success"]:
        return "SUCCESS"
    if n_subs == 0:
        return "empty_plan"
    if n_arrived == 0:
        return "nothing_arrived"
    if n_arrived < n_subs:
        return f"partial_arrive ({n_arrived}/{n_subs})"
    # all arrived but failed
    return f"all_arrived_but_fail (subs={n_subs})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--show-n", type=int, default=5, help="show details for N failure eps")
    args = ap.parse_args()
    d = json.load(open(args.results))
    eps = d["per_episode"]
    print(f"File: {args.results}")
    print(f"Task: {d['task']}   Success rate: {d['success_rate']:.1%}")
    print(f"N episodes: {len(eps)}")
    categories = {}
    for ep in eps:
        cat = classify(ep)
        categories.setdefault(cat, []).append(ep)
    print("\n=== Category breakdown ===")
    for cat, lst in sorted(categories.items(), key=lambda x: -len(x[1])):
        print(f"  {cat}: {len(lst)}")

    print(f"\n=== Detail of {args.show_n} failed episodes ===")
    failed = [ep for ep in eps if not ep["success"]]
    for ep in failed[:args.show_n]:
        print(f"\nEp {ep['ep']}  steps={ep['steps']}  plan_len={ep.get('plan_length', len(ep.get('subs', [])))}  subgoals_emitted={ep.get('subgoals_emitted', '?')}")
        for s in ep.get("subs", []):
            print(f"   {s}")


if __name__ == "__main__":
    main()
