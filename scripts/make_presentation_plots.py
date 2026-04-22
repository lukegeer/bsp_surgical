"""Generate the three plots referenced in PRESENTATION_FINAL.md:
  1. results_bar.png     — NP / Gauze × {Forward, Backward, Bidirectional}
  2. pd_gain_sweep.png   — pd_gain in {3,5,8,15} × fwd on NeedlePick
  3. plan_length.png     — fwd vs bwd mean plan length per task

All three use the proposal deck's color palette so the slide deck looks cohesive:
  fwd  = #A0422A (warm red-brown)
  bwd  = #4A7C6F (teal-green)
  bidir= #6E6E6E (neutral gray)
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("eval/presentation_assets"); OUT.mkdir(parents=True, exist_ok=True)
FWD = "#A0422A"; BWD = "#4A7C6F"; BIDIR = "#6E6E6E"
TITLE_COLOR = "#2A2A2A"; TEXT_COLOR = "#333333"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Calibri", "Arial"],
    "axes.edgecolor": "#6E6E6E",
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "axes.titlecolor": TITLE_COLOR,
})


def results_bar():
    tasks = ["NeedlePick", "GauzeRetrieve"]
    fwd = [73.3, 20.0]
    bwd = [90.0, 73.3]
    bidir = [76.7, 43.3]
    x = np.arange(len(tasks)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    b1 = ax.bar(x - w, fwd, w, color=FWD, label="Forward", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x,     bwd, w, color=BWD, label="Backward", edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + w, bidir, w, color=BIDIR, label="Bidirectional", edgecolor="white", linewidth=0.5)
    for bars in (b1, b2, b3):
        for r in bars:
            ax.text(r.get_x() + r.get_width()/2, r.get_height() + 1.2,
                    f"{r.get_height():.0f}%", ha="center", va="bottom",
                    fontsize=10, color=TEXT_COLOR)
    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=12)
    ax.set_ylabel("Success rate (%)", fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("30 eps/cell · seed 42 · pd_gain=5 · replan-every-60",
                 fontsize=9.5, color="#6E6E6E", pad=8)
    fig.tight_layout()
    fig.savefig(OUT/"results_bar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT/'results_bar.png'}")


def pd_gain_sweep():
    gains = [3, 5, 8, 15]
    succ = [60, 93, 80, 73]   # NeedlePick, forward, from presentation outline
    x = np.arange(len(gains))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = ["#B4B4B4", BWD, "#B4B4B4", FWD]
    bars = ax.bar(x, succ, 0.55, color=colors, edgecolor="white", linewidth=0.5)
    for r, s in zip(bars, succ):
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 1.5,
                f"{s}%", ha="center", va="bottom", fontsize=11, color=TEXT_COLOR)
    ax.set_xticks(x); ax.set_xticklabels([f"pd_gain={g}" for g in gains], fontsize=11)
    ax.set_ylabel("NeedlePick success (%)", fontsize=11)
    ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.annotate("sweet spot", xy=(1, 93), xytext=(1.1, 104),
                fontsize=10, color=BWD,
                arrowprops=dict(arrowstyle="->", color=BWD, lw=1.2))
    ax.annotate("too fast,\nneedle slides", xy=(3, 73), xytext=(2.55, 90),
                fontsize=9, color=FWD, ha="center",
                arrowprops=dict(arrowstyle="->", color=FWD, lw=1.1))
    ax.set_title("Controller hyperparameter matters more than planner direction",
                 fontsize=10, color="#6E6E6E", pad=8)
    fig.tight_layout()
    fig.savefig(OUT/"pd_gain_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT/'pd_gain_sweep.png'}")


def plan_length():
    # Mean plan length from PRESENTATION_FINAL + H2 data:
    #   NeedlePick:    fwd 3.0, bwd 3.0
    #   GauzeRetrieve: fwd 2.77 (3-step in most eps), bwd 4.0 (4-step in all 30)
    tasks = ["NeedlePick", "GauzeRetrieve"]
    fwd_mean = [3.0, 2.77]
    bwd_mean = [3.0, 4.00]
    x = np.arange(len(tasks)); w = 0.34
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    b1 = ax.bar(x - w/2, fwd_mean, w, color=FWD, label="Forward", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + w/2, bwd_mean, w, color=BWD, label="Backward", edgecolor="white", linewidth=0.5)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.08,
                    f"{r.get_height():.2f}", ha="center", va="bottom",
                    fontsize=10, color=TEXT_COLOR)
    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=12)
    ax.set_ylabel("Mean plan length (# subgoals)", fontsize=11)
    ax.set_ylim(0, 5)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.annotate("backward emits 4-step plans\non all 30 Gauze episodes",
                xy=(1.17, 4.0), xytext=(0.55, 4.6),
                fontsize=9, color=BWD,
                arrowprops=dict(arrowstyle="->", color=BWD, lw=1.1))
    fig.tight_layout()
    fig.savefig(OUT/"plan_length.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT/'plan_length.png'}")


if __name__ == "__main__":
    results_bar()
    pd_gain_sweep()
    plan_length()
