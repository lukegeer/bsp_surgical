"""Build PRESENTATION_FINAL.pptx matching the proposal-deck template style.

Design spec (mirrors slides 10-21 of the project-proposal deck):
  - 13.33 x 7.50 in (16:9)
  - Title slide: dark banner (#1A2A3A) behind a centered white title; course / university below.
  - Content slides: Garamond 30pt bold title at (0.80, 0.50); Calibri 16pt body #333333, 14pt #6E6E6E;
    footer "Backward Autoregressive Subgoal Planning — Final" 10pt #C8C8C8.
  - Accent colors: #A0422A (forward / warm), #4A7C6F (backward / teal-green), #BBCCDD (subtitle).
  - Two-column layout: text on left half, figure on right half (or below, when wider).
"""
from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

OUT = Path("PRESENTATION_FINAL.pptx")
ASSETS = Path("eval/presentation_assets")
HYP = Path("eval/hypotheses")

# Palette
DARK     = RGBColor(0x1A, 0x2A, 0x3A)   # title banner
TITLE    = RGBColor(0x2A, 0x2A, 0x2A)   # section headings
BODY     = RGBColor(0x33, 0x33, 0x33)   # body text
MUTED    = RGBColor(0x6E, 0x6E, 0x6E)   # secondary text
SUBTITLE = RGBColor(0xBB, 0xCC, 0xDD)   # subtitle on dark banner
FOOTER   = RGBColor(0xC8, 0xC8, 0xC8)   # slide footer
WHITE    = RGBColor(0xFF, 0xFF, 0xFF)
FWD      = RGBColor(0xA0, 0x42, 0x2A)   # warm — forward
BWD      = RGBColor(0x4A, 0x7C, 0x6F)   # teal — backward
DIVIDER  = RGBColor(0xC8, 0xC8, 0xC8)

FOOTER_TEXT = "Backward Autoregressive Subgoal Planning · Final · Lukas Geer"


def new_deck():
    p = Presentation()
    p.slide_width = Inches(13.33)
    p.slide_height = Inches(7.50)
    return p


def blank(p):
    # layout[6] is BLANK on the default template
    return p.slides.add_slide(p.slide_layouts[6])


def add_text(slide, text, left, top, width, height, *, font="Calibri",
             size=16, bold=False, color=BODY, align=PP_ALIGN.LEFT):
    """Add a single-paragraph text box. `text` is a plain string."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    para = tf.paragraphs[0]
    para.alignment = align
    run = para.add_run(); run.text = text
    run.font.name = font; run.font.size = Pt(size)
    run.font.bold = bold; run.font.color.rgb = color
    return tb


def add_multi(slide, items, left, top, width, height, *, font="Calibri",
              align=PP_ALIGN.LEFT):
    """Items: list of (text, size, bold, color). Each is its own paragraph."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    for i, (text, size, bold, color) in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        if text == "":
            continue
        run = para.add_run(); run.text = text
        run.font.name = font; run.font.size = Pt(size)
        run.font.bold = bold; run.font.color.rgb = color
    return tb


def add_heading(slide, text):
    add_text(slide, text, 0.80, 0.50, 11.00, 0.60,
             font="Garamond", size=30, bold=True, color=TITLE)


def add_footer(slide):
    add_text(slide, FOOTER_TEXT, 0.80, 7.05, 11.50, 0.30,
             font="Calibri", size=10, bold=False, color=FOOTER)


def add_rect(slide, left, top, width, height, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                  Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def add_divider(slide, y, left=0.80, width=11.70):
    add_rect(slide, left, y, width, 0.012, DIVIDER)


# ---- slide builders --------------------------------------------------------

def slide_title(p):
    s = blank(p)
    # Dark banner covering upper third
    add_rect(s, 0.0, 1.20, 13.33, 2.80, DARK)
    # Title (two lines)
    add_multi(s, [
        ("Backward Autoregressive Subgoal Planning", 34, True, WHITE),
        ("for Surgical Manipulation", 34, True, WHITE),
    ], 0.80, 1.55, 11.70, 1.40, align=PP_ALIGN.CENTER)
    add_text(s, "Does the direction a planner emits subgoals matter?",
             0.80, 3.15, 11.70, 0.50, size=18, color=SUBTITLE, align=PP_ALIGN.CENTER)
    # Thumbnail under banner (sized to leave room for labels below)
    try:
        s.shapes.add_picture(str(ASSETS/"thumb_title.png"),
                             Inches(5.17), Inches(4.30),
                             width=Inches(3.00))
    except Exception:
        pass
    # Course + author below thumbnail (below-image, not overlapping)
    add_text(s, "EN.601.682 Robot Learning", 0.80, 6.60, 11.70, 0.40,
             size=18, bold=True, color=TITLE, align=PP_ALIGN.CENTER)
    add_text(s, "Lukas Geer · Johns Hopkins University · Spring 2026",
             0.80, 7.00, 11.70, 0.40, size=14, color=MUTED, align=PP_ALIGN.CENTER)


def slide_problem(p):
    s = blank(p); add_heading(s, "The Problem")
    add_multi(s, [
        ("Precision-critical surgical manipulation", 20, True, TITLE),
        ("", 12, False, BODY),
        ("Approach off by 1 cm → fine.", 16, False, BODY),
        ("Grasp off by 2 mm → needle slips, task fails.", 16, True, FWD),
        ("", 12, False, BODY),
        ("The question:", 16, True, TITLE),
        ("How should a learning system allocate its prediction-error",
         16, False, BODY),
        ("budget toward the forgiving steps and away from the",
         16, False, BODY),
        ("precision-critical ones?", 16, False, BODY),
    ], 0.80, 1.30, 6.00, 5.40)
    # Two task thumbnails stacked on the right (width 3.40 → height 2.55)
    s.shapes.add_picture(str(ASSETS/"thumb_needlepick.png"),
                         Inches(7.80), Inches(1.30), width=Inches(3.40))
    add_text(s, "NeedlePick", 7.80, 3.90, 3.40, 0.30,
             size=13, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    s.shapes.add_picture(str(ASSETS/"thumb_gauze.png"),
                         Inches(7.80), Inches(4.30), width=Inches(3.40))
    add_text(s, "GauzeRetrieve", 7.80, 6.90, 3.40, 0.30,
             size=13, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    add_footer(s)


def slide_prior(p):
    s = blank(p); add_heading(s, "Prior Work")
    # Left: LBP
    add_text(s, "Latent Backward Planning (LBP)",
             0.80, 1.30, 7.00, 0.40, size=20, bold=True, color=TITLE)
    add_text(s, "Liu et al., ICML 2025",
             0.80, 1.72, 5.00, 0.30, size=14, color=MUTED)
    add_multi(s, [
        ("Recursive backward subgoal generation in latent space.",
         16, False, BODY),
        ("Argues: errors compound in the emission direction →",
         16, False, BODY),
        ("emit toward the goal so errors decay toward it.",
         16, False, BODY),
        ("SOTA on LIBERO-LONG.", 14, False, MUTED),
    ], 0.80, 2.10, 6.50, 1.60)
    add_divider(s, 3.90)
    add_text(s, "SurgicAI",
             0.80, 4.15, 7.00, 0.40, size=20, bold=True, color=TITLE)
    add_text(s, "Wu et al., NeurIPS 2024 Datasets & Benchmarks",
             0.80, 4.57, 5.00, 0.30, size=14, color=MUTED)
    add_multi(s, [
        ("Hierarchical surgical RL benchmark platform.",
         16, False, BODY),
        ("Defines the task landscape; different contribution.",
         14, False, MUTED),
    ], 0.80, 4.95, 6.50, 1.10)

    # Right column: this work
    add_text(s, "This work",
             7.60, 1.30, 5.00, 0.40, size=20, bold=True, color=BWD)
    add_multi(s, [
        ("Empirical probe of LBP's direction claim in state-space",
         16, False, BODY),
        ("(no VAE latent confound), on SurRoL manipulation tasks.",
         16, False, BODY),
        ("", 12, False, BODY),
        ("Autoregressive subgoal regressor, forward vs backward",
         16, True, TITLE),
        ("training, controller-level evaluation.",
         16, True, TITLE),
        ("", 12, False, BODY),
        ("Question: does direction *actually* help here, and if so, why?",
         15, False, MUTED),
    ], 7.60, 1.75, 5.30, 4.50)

    add_text(s, "[1] Liu et al. ICML 2025.   [2] Wu et al. NeurIPS 2024 D&B.",
             0.80, 6.70, 11.50, 0.30, size=10, color=FOOTER)
    add_footer(s)


def slide_architecture(p):
    s = blank(p); add_heading(s, "Architecture")
    # Left: regressor
    add_text(s, "1.  Subgoal regressor",
             0.80, 1.25, 6.00, 0.40, size=20, bold=True, color=TITLE)
    add_text(s, "8.5M-param residual MLP · 4 blocks · hidden=1024 · dropout 0.1",
             0.80, 1.68, 6.50, 0.30, size=13, color=MUTED)
    add_multi(s, [
        ("Inputs:", 16, True, BODY),
        ("   proprio (32-d) · achieved_goal (3-d) · desired_goal (3-d)",
         14, False, MUTED),
        ("   step_k (1-d) · prev_subgoal (5-d) · task_id (5-d one-hot)",
         14, False, MUTED),
        ("", 10, False, BODY),
        ("Outputs:", 16, True, BODY),
        ("   dx, dy, dz  (subgoal delta)", 14, False, MUTED),
        ("   yaw         (gripper roll)", 14, False, MUTED),
        ("   jaw         (open / close)", 14, False, MUTED),
        ("   done_flag, feedback_flag", 14, False, MUTED),
    ], 0.80, 2.10, 6.50, 3.80)

    # Right: P-controller
    add_text(s, "2.  P-controller (hand-coded)",
             7.00, 1.25, 5.80, 0.40, size=20, bold=True, color=TITLE)
    add_multi(s, [
        ("action_xyz = clip( gain · (target − current), ±1 )",
         16, True, BODY),
        ("", 10, False, BODY),
        ("Yaw: proportional.", 14, False, MUTED),
        ("Jaw: binary from emitted subgoal.", 14, False, MUTED),
        ("", 10, False, BODY),
        ("Hand-coded beats a trained IQL actuator here —",
         14, False, MUTED),
        ("revisited in the ablation slide.", 14, False, MUTED),
    ], 7.00, 2.10, 5.80, 3.20)

    add_divider(s, 5.90)
    add_text(s,
             "Same architecture, same hyperparameters, same checkpoints for Forward and Backward.",
             0.80, 6.10, 11.70, 0.40, size=16, bold=True, color=TITLE,
             align=PP_ALIGN.CENTER)
    add_text(s, "The only thing that changes is the order of subgoals in the training targets.",
             0.80, 6.50, 11.70, 0.35, size=14, color=MUTED,
             align=PP_ALIGN.CENTER)
    add_footer(s)


def slide_training(p):
    s = blank(p); add_heading(s, "Training Data: Same Demos, Two Views")
    # Left: forward
    add_text(s, "Forward",
             0.80, 1.30, 5.00, 0.40, size=22, bold=True, color=FWD)
    add_multi(s, [
        ("emit subgoals  now → goal", 16, True, BODY),
        ("   (approach, grasp, transport)", 14, False, MUTED),
        ("", 10, False, BODY),
        ("Loss target = (s₀, s₁, …, s_{N-1})",
         14, False, MUTED),
        ("", 10, False, BODY),
        ("Each prediction conditions on the",
         14, False, MUTED),
        ("prior predicted subgoal → errors",
         14, False, MUTED),
        ("compound *toward* the goal.", 14, True, FWD),
    ], 0.80, 1.80, 5.50, 3.00)
    # Right: backward
    add_text(s, "Backward",
             7.00, 1.30, 5.00, 0.40, size=22, bold=True, color=BWD)
    add_multi(s, [
        ("emit subgoals  goal → now", 16, True, BODY),
        ("   (transport, grasp, approach)", 14, False, MUTED),
        ("", 10, False, BODY),
        ("Loss target = (s_{N-1}, …, s₁, s₀)",
         14, False, MUTED),
        ("", 10, False, BODY),
        ("Transport prediction is first in the",
         14, False, MUTED),
        ("chain — anchored, zero compound error.",
         14, False, MUTED),
        ("Approach becomes last.", 14, True, BWD),
    ], 7.00, 1.80, 5.50, 3.00)

    # Bottom: training specifics
    add_divider(s, 5.20)
    add_multi(s, [
        ("12,500 scripted-oracle demos per task × 5 SurRoL tasks.",
         16, False, BODY),
        ("Dense sampling every 20 env steps → ~100k training rows per direction.",
         16, False, BODY),
        ("Weighted smooth-L1 on xyz (w=10k), smooth-L1 on yaw, BCE on binary flags.",
         14, False, MUTED),
        ("Both models converge to val MSE ≈ 2e-5 — sub-millimeter on labeled data.",
         14, True, MUTED),
    ], 0.80, 5.40, 11.70, 1.40)
    add_footer(s)


def slide_why_backward(p):
    s = blank(p); add_heading(s, "Why Backward Might Help")
    add_text(s,
             "Autoregressive error compounds in the emission direction.",
             0.80, 1.20, 11.70, 0.40, size=16, bold=True, color=TITLE)

    # Forward diagram
    add_text(s, "Forward subgoal generation",
             0.80, 1.85, 6.00, 0.40, size=18, bold=True, color=FWD)
    add_text(s, "now → s₁ → s₂ → goal",
             0.80, 2.30, 5.50, 0.50, size=18, bold=True, color=BODY)
    add_multi(s, [
        ("Errors accumulate toward the goal.", 14, False, MUTED),
        ("Transport prediction is least accurate.", 14, False, MUTED),
    ], 0.80, 2.90, 5.50, 0.90)

    add_divider(s, 4.00)

    # Backward diagram
    add_text(s, "Backward subgoal generation (ours)",
             0.80, 4.20, 6.00, 0.40, size=18, bold=True, color=BWD)
    add_text(s, "goal → s₂ → s₁ → now",
             0.80, 4.65, 5.50, 0.50, size=18, bold=True, color=BODY)
    add_multi(s, [
        ("Transport prediction is the anchored first step.",
         14, False, MUTED),
        ("Approach prediction absorbs the compound error.",
         14, False, MUTED),
    ], 0.80, 5.25, 5.50, 0.90)

    # Right column: allocation argument
    add_multi(s, [
        ("Error budget allocation", 20, True, TITLE),
        ("", 12, False, BODY),
        ("Transport:  sub-centimeter tolerance",
         16, True, FWD),
        ("   → grasp/insertion/release precision",
         14, False, MUTED),
        ("", 8, False, BODY),
        ("Approach:  centimeter-scale tolerance",
         16, True, BWD),
        ("   → just get the gripper 'near' the object",
         14, False, MUTED),
        ("", 12, False, BODY),
        ("Backward puts compound error on the",
         16, True, TITLE),
        ("step that can absorb it.",
         16, True, TITLE),
        ("", 12, False, BODY),
        ("That's the theoretical story.  The empirical",
         14, False, MUTED),
        ("story turns out to be more subtle.",
         14, True, MUTED),
    ], 7.00, 1.30, 6.00, 5.60)
    add_footer(s)


def slide_results(p):
    s = blank(p); add_heading(s, "Headline Results")
    # Chart on the left
    s.shapes.add_picture(str(ASSETS/"results_bar.png"),
                         Inches(0.60), Inches(1.30), width=Inches(7.70))
    # Key numbers on the right
    add_multi(s, [
        ("Setup", 18, True, TITLE),
        ("30 episodes / cell · seed 42",
         14, False, MUTED),
        ("pd_gain = 5 · replan-every-60",
         14, False, MUTED),
        ("", 12, False, BODY),
        ("NeedlePick", 18, True, TITLE),
        ("   Forward:        73.3%", 16, False, FWD),
        ("   Backward:     90.0%", 16, True, BWD),
        ("   Bidirectional: 76.7%", 16, False, MUTED),
        ("   gap:  +17 pp", 14, True, BWD),
        ("", 10, False, BODY),
        ("GauzeRetrieve", 18, True, TITLE),
        ("   Forward:        20.0%", 16, False, FWD),
        ("   Backward:     73.3%", 16, True, BWD),
        ("   Bidirectional: 43.3%", 16, False, MUTED),
        ("   gap:  +53 pp", 14, True, BWD),
        ("", 10, False, BODY),
        ("Backward wins on both.", 16, True, TITLE),
        ("The rest of the talk: *why*.", 16, True, TITLE),
    ], 8.60, 1.30, 4.60, 5.70)
    add_footer(s)


def slide_h1_zbias(p):
    s = blank(p); add_heading(s, "Analysis 1 — Z-bias of the approach prediction")
    s.shapes.add_picture(str(HYP/"H1_z_bias.png"),
                         Inches(0.60), Inches(1.20), width=Inches(8.40))
    add_multi(s, [
        ("Hypothesis", 18, True, TITLE),
        ("Backward aims *above* the object;", 15, False, BODY),
        ("forward aims *into* the object.", 15, False, BODY),
        ("", 10, False, BODY),
        ("Measure", 16, True, TITLE),
        ("mean( z_pred − z_oracle ) per step_k",
         13, False, MUTED),
        ("", 10, False, BODY),
        ("NeedlePick approach", 15, True, TITLE),
        ("   fwd:  −1.5 mm  (below needle)",
         15, True, FWD),
        ("   bwd:  −0.2 mm  (on target)",
         15, True, BWD),
        ("", 10, False, BODY),
        ("Consequence", 15, True, TITLE),
        ("Light contact during descent →",
         13, False, MUTED),
        ("needle slides → stale grasp target →",
         13, False, MUTED),
        ("grasp misses.", 13, True, FWD),
    ], 9.20, 1.30, 4.00, 6.10)
    add_footer(s)


def slide_h2_slide(p):
    s = blank(p); add_heading(s, "Analysis 2 — Object slide during approach")
    s.shapes.add_picture(str(HYP/"H3_H4_NeedlePick.png"),
                         Inches(0.40), Inches(1.20), width=Inches(6.30))
    s.shapes.add_picture(str(HYP/"H3_H4_GauzeRetrieve.png"),
                         Inches(6.80), Inches(1.20), width=Inches(6.30))
    add_multi(s, [
        ("If z-bias causes gripper-object contact, we should *measure* the object sliding.",
         16, True, TITLE),
        ("", 10, False, BODY),
        ("15 eps × planner × task — track displacement during the approach phase only.",
         14, False, MUTED),
    ], 0.80, 5.20, 11.80, 0.80)

    # Numbers row
    add_multi(s, [
        ("NeedlePick", 16, True, TITLE),
        ("   fwd mean slide: 14.1 mm", 14, True, FWD),
        ("   bwd mean slide:  7.2 mm  (2× less)",
         14, True, BWD),
    ], 0.80, 6.05, 5.80, 1.00)
    add_multi(s, [
        ("GauzeRetrieve", 16, True, TITLE),
        ("   fwd median slide: 41 mm  (pushed across tray)",
         14, True, FWD),
        ("   bwd median slide:  0.1 mm  (no contact)",
         14, True, BWD),
    ], 6.80, 6.05, 6.20, 1.00)
    add_footer(s)


def slide_h3_plans(p):
    s = blank(p); add_heading(s, "Analysis 3 — Plan granularity")
    s.shapes.add_picture(str(ASSETS/"plan_length.png"),
                         Inches(0.60), Inches(1.30), width=Inches(7.00))
    add_multi(s, [
        ("Gauze: different plan shapes", 18, True, TITLE),
        ("", 10, False, BODY),
        ("Forward emits 3-step plans:",
         15, True, FWD),
        ("   approach · grasp · lift", 14, False, MUTED),
        ("", 8, False, BODY),
        ("Backward emits 4-step plans",
         15, True, BWD),
        ("on all 30/30 episodes:", 14, False, MUTED),
        ("   pre-approach · approach · grasp · lift",
         14, False, MUTED),
        ("", 10, False, BODY),
        ("Two smaller z-steps → smaller",
         15, False, BODY),
        ("impulse contact during descent.",
         15, True, TITLE),
        ("", 10, False, BODY),
        ("Mechanisms per task:", 15, True, TITLE),
        ("   NeedlePick → z-bias", 14, False, MUTED),
        ("   Gauze        → plan granularity", 14, False, MUTED),
        ("Same root cause: avoid contact",
         14, True, BWD),
        ("during descent.", 14, True, BWD),
    ], 8.00, 1.30, 5.10, 5.80)
    add_footer(s)


def slide_ablations(p):
    s = blank(p); add_heading(s, "Ablations — ruling out alternative explanations")
    # chart top-right
    s.shapes.add_picture(str(ASSETS/"pd_gain_sweep.png"),
                         Inches(7.40), Inches(1.30), width=Inches(5.70))
    # table on left
    rows = [
        ("Ablation", "Result", "Takeaway"),
        ("Oracle yaw override",
         "fwd NP +3 pp,  bwd NP −13 pp",
         "Yaw is not the bottleneck."),
        ("Disable desired-goal snap",
         "bwd NP  70% → 37%",
         "Goal-snap masks transport-prediction error."),
        ("pd_gain sweep (NP)",
         "15 → 73%,  8 → 80%,  5 → 93%,  3 → 60%",
         "Slow approach is the #1 lever."),
        ("Learned IQL actuator",
         "93% → 7%",
         "Hand-coded P-controller > learned actuator here."),
    ]
    y = 1.30
    col_x = [0.80, 3.30, 6.10]
    col_w = [2.35, 2.70, 4.15]
    # But we want chart on the right; shrink table to left half only
    col_x = [0.80, 2.55, 4.90]
    col_w = [1.70, 2.30, 2.40]
    # Header
    for (txt, x, w) in zip(rows[0], col_x, col_w):
        add_text(s, txt, x, y, w, 0.40, size=13, bold=True, color=TITLE)
    y += 0.42
    add_divider(s, y, left=0.80, width=6.35)
    y += 0.10
    for r in rows[1:]:
        for (txt, x, w) in zip(r, col_x, col_w):
            add_text(s, txt, x, y, w, 0.80, size=12, bold=False, color=BODY)
        y += 0.80
        add_divider(s, y-0.08, left=0.80, width=6.35)

    add_text(s, "Controller tuning matters more than any planner choice.",
             0.80, 6.35, 11.70, 0.40,
             size=16, bold=True, color=TITLE)
    add_footer(s)


def slide_findings(p):
    s = blank(p); add_heading(s, "Findings + Future Work")
    add_text(s, "Backward planning helps — but not for the reason LBP predicts.",
             0.80, 1.20, 11.70, 0.45,
             size=20, bold=True, color=BWD)

    add_multi(s, [
        ("Findings", 18, True, TITLE),
        ("", 6, False, BODY),
        ("1.  Backward beats forward by +17 to +53 pp on surgical pick-and-lift.",
         15, False, BODY),
        ("2.  Mechanism is avoiding gripper-object contact during descent —",
         15, False, BODY),
        ("     not goal-step prediction accuracy (the goal-snap masks that).",
         13, False, MUTED),
        ("3.  Controller tuning (pd_gain) matters more than planner direction.",
         15, False, BODY),
        ("4.  A hand-coded P-controller beats a learned IQL actuator in this regime.",
         15, False, BODY),
    ], 0.80, 1.75, 11.70, 2.30)

    add_divider(s, 4.30)
    add_multi(s, [
        ("Future work", 18, True, TITLE),
        ("", 6, False, BODY),
        ("Multi-seed retraining to separate a lucky approach-bias",
         15, False, BODY),
        ("from a consistent direction effect.", 13, False, MUTED),
        ("Object-geometry conditioning to extend to contact-rich tasks",
         15, False, BODY),
        ("   (peg transfer, match board, suturing).",
         13, False, MUTED),
        ("Evaluation on SurgicAI's suturing benchmark.",
         15, False, BODY),
    ], 0.80, 4.50, 11.70, 2.20)
    add_footer(s)


# ---- main ------------------------------------------------------------------

def main():
    p = new_deck()
    slide_title(p)
    slide_problem(p)
    slide_prior(p)
    slide_architecture(p)
    slide_training(p)
    slide_why_backward(p)
    slide_results(p)
    slide_h1_zbias(p)
    slide_h2_slide(p)
    slide_h3_plans(p)
    slide_ablations(p)
    slide_findings(p)
    p.save(str(OUT))
    print(f"wrote {OUT}  ({len(p.slides)} slides)")


if __name__ == "__main__":
    main()
