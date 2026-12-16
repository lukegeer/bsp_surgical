"""Generate the three figures the presentation script flagged as 'need
to generate' so we can drop them straight into the LaTeX report:

  results_bar.png      — fwd / bwd / bidir success rates on NP + Gauze + avg
  plan_length.png      — emitted plan-length distribution by planner x task
  pd_gain_sweep.png    — NeedlePick success vs pd_gain (controller gain)

Numbers pulled from PRESENTATION_FINAL.md / eval/final_gain5/SUMMARY.md.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)


def results_bar() -> None:
    tasks = ["NeedlePick", "GauzeRetrieve", "Average"]
    fwd  = [73.3, 20.0, 19.3]
    bwd  = [90.0, 73.3, 32.7]
    bidi = [76.7, 43.3, 25.3]

    x = np.arange(len(tasks))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.bar(x - w, fwd,  w, label="Forward",       color="#cc4444")
    ax.bar(x,     bwd,  w, label="Backward",      color="#3a78b5")
    ax.bar(x + w, bidi, w, label="Bidirectional", color="#8a8a8a")
    for xi, vals in zip(x, zip(fwd, bwd, bidi)):
        for off, v in zip([-w, 0, w], vals):
            ax.text(xi + off, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(x); ax.set_xticklabels(tasks)
    ax.set_ylim(0, 105)
    ax.set_axisbelow(True); ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("Success rate by planner direction (30 episodes per cell, pd_gain=5)")
    fig.tight_layout()
    fig.savefig(OUT / "results_bar.png", dpi=180)
    plt.close(fig)


def plan_length() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    tasks = ["NeedlePick", "GauzeRetrieve"]
    fwd_modes = [3, 3]
    bwd_modes = [3, 4]
    x = np.arange(len(tasks))
    w = 0.35
    ax.bar(x - w/2, fwd_modes, w, color="#cc4444", label="Forward (modal length)")
    ax.bar(x + w/2, bwd_modes, w, color="#3a78b5", label="Backward (modal length)")
    for xi, f, b in zip(x, fwd_modes, bwd_modes):
        ax.text(xi - w/2, f + 0.05, str(f), ha="center", va="bottom", fontsize=9)
        ax.text(xi + w/2, b + 0.05, str(b), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Plan length (number of subgoals)")
    ax.set_xticks(x); ax.set_xticklabels(tasks)
    ax.set_ylim(0, 5.2)
    ax.set_axisbelow(True); ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Modal emitted plan length per planner per task (30/30 eps)")
    fig.tight_layout()
    fig.savefig(OUT / "plan_length.png", dpi=180)
    plt.close(fig)


def pd_gain() -> None:
    gains   = [3, 5, 8, 15]
    success = [60, 93, 80, 73]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    bars = ax.bar([str(g) for g in gains], success,
                  color=["#777", "#2e7d32", "#777", "#777"])
    for bar, v in zip(bars, success):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v}%",
                ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("P-controller gain  (slow ←  → fast)")
    ax.set_ylabel("NeedlePick success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_axisbelow(True); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Controller gain dominates planner direction (backward planner, NP)")
    fig.tight_layout()
    fig.savefig(OUT / "pd_gain_sweep.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    results_bar()
    plan_length()
    pd_gain()
    print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))
