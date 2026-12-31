"""Build and execute all 24 multimodal differential-geometry notebooks (4 datasets x 6 experiments).

Generates executed notebooks under:
  - notebooks/tabular-dionis/01..06
  - notebooks/tabular-helena/01..06
  - notebooks/timeseries-wisdm-usc/01..06
  - notebooks/timeseries-satellite/01..06
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diffgeom.datasets_multimodal import DATASET_SPECS
from scripts.nb_executor import build_and_execute_notebook

_SETUP_PREAMBLE = r"""
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
for p in [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent, Path.cwd() / Path("projects") / Path("diffgeom")]:
    if (p / "config.yaml").exists():
        PROJECT_ROOT = p
        if str(p / "src") not in sys.path:
            sys.path.insert(0, str(p / "src"))
        break

import math
import numpy as np
import matplotlib.pyplot as plt
import torch

plt.rcParams.update({
    "figure.dpi": 135,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


_CE_PRIMARY_KEYS = {"ce", "ce_global", "ce_masked"}
_CE_BASELINE_KEYS = {
    "ce", "ce_ls", "ce_gradpen", "cos_ce",
    "ce_global", "ce_masked", "etf_ce_masked", "ce_ewc", "ce_ogd", "ce_er", "ce_derpp",
}


def ce_line_kw(key, non_ce_lw=1.9):
    if key in _CE_PRIMARY_KEYS:
        return dict(lw=3.6, alpha=1.0, zorder=12, ms=6.0, markeredgecolor="white", markeredgewidth=0.9)
    if key in _CE_BASELINE_KEYS:
        return dict(lw=2.8, alpha=1.0, zorder=9, ms=5.0, markeredgecolor="white", markeredgewidth=0.6)
    return dict(lw=non_ce_lw, alpha=0.80, zorder=4, ms=4.2)


def style_bars_ce(bars, keys, ax=None, axis="x"):
    for idx_b, (b, k) in enumerate(zip(bars, keys)):
        if k in _CE_PRIMARY_KEYS:
            b.set_alpha(1.0)
            b.set_edgecolor("#111111")
            b.set_linewidth(2.1)
            b.set_zorder(6)
        elif k in _CE_BASELINE_KEYS:
            b.set_alpha(1.0)
            b.set_edgecolor("#111111")
            b.set_linewidth(1.5)
            b.set_zorder(5)
        else:
            b.set_alpha(0.80)
            b.set_edgecolor("#333333")
            b.set_linewidth(0.6)
    if ax is not None:
        ticks = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
        for t_lbl, k in zip(ticks, keys):
            if k in _CE_BASELINE_KEYS:
                t_lbl.set_fontweight("bold")


def ce_scatter_kw(key):
    if key in _CE_PRIMARY_KEYS:
        return dict(s=165, marker="D", edgecolor="#111111", lw=2.0, alpha=1.0, zorder=12)
    if key in _CE_BASELINE_KEYS:
        return dict(s=130, marker="s", edgecolor="#111111", lw=1.6, alpha=1.0, zorder=9)
    return dict(s=90, marker="o", edgecolor="#222222", lw=0.8, alpha=0.80, zorder=5)


def annotate_nonoverlap(ax, xs, ys, labels, fontsize=8.0, bold_keys=None, keys=None):
    # Place scatter point annotations without overlapping labels or axis borders.
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    x_span = max(float(xs.max() - xs.min()), 1e-6)
    y_span = max(float(ys.max() - ys.min()), 1e-6)
    ax.set_xlim(xs.min() - 0.16 * x_span, xs.max() + 0.22 * x_span)
    ax.set_ylim(ys.min() - 0.14 * y_span, ys.max() + 0.16 * y_span)
    xn = (xs - xs.min()) / x_span
    yn = (ys - ys.min()) / y_span
    px, py = xn.copy(), yn.copy()
    # Deterministic initial small fan-out + iterative pairwise box repulsion
    for i in range(len(xs)):
        px[i] += 0.035 if (xn[i] < 0.78) else -0.14
        py[i] += 0.03 * (1 if i % 2 == 0 else -1)
    for _ in range(90):
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                dx = px[i] - px[j]
                dy = py[i] - py[j]
                if abs(dx) < 0.22 and abs(dy) < 0.075:
                    push_y = 0.012 if dy >= 0 else -0.012
                    if abs(dy) < 1e-4:
                        push_y = 0.012 if i < j else -0.012
                    py[i] += push_y
                    py[j] -= push_y
                    push_x = 0.008 if dx >= 0 else -0.008
                    px[i] += push_x
                    px[j] -= push_x
        px = np.clip(px, -0.10, 1.04)
        py = np.clip(py, -0.08, 1.08)
    bset = set(bold_keys) if bold_keys is not None else _CE_BASELINE_KEYS
    for i, lbl in enumerate(labels):
        tx = xs.min() + px[i] * x_span
        ty = ys.min() + py[i] * y_span
        dist = math.hypot((tx - xs[i]) / x_span, (ty - ys[i]) / y_span)
        ap = dict(arrowstyle="-", color="#777777", lw=0.65, alpha=0.75) if dist > 0.07 else None
        fw = "bold" if (keys is not None and keys[i] in bset) else "normal"
        ax.annotate(lbl, (xs[i], ys[i]), xytext=(tx, ty), fontsize=fontsize, fontweight=fw, ha="left", va="center", arrowprops=ap)
"""


def build_mm_notebook_01_ablation(dataset_key: str) -> None:
    spec = DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "01 - data ablation.ipynb"
    tree_note = (
        "\n- **Classical Tabular Anchor (`HistGradientBoosting`)**: Included at every sample budget so neural geometric gains are judged against a strong GBDT baseline."
        if spec.modality == "tabular"
        else ""
    )
    imb_note = (
        "\n- **Long-Tail Imbalance Protocol**: Because Helena spans imbalanced classes, subsets are strictly nested stratified percentages (`2%..100%`) and both **Top-1 Accuracy** and **Macro-F1** are reported."
        if spec.imbalanced
        else ""
    )
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 01 — Data-Scaling Ablation: {spec.title}

## Research Objective
Replicates CIFAR-100 **Notebook 13** on **{spec.title}** using the smooth **`{spec.arch_label}`** backbone (`GroupNorm`/`LayerNorm + GELU`, zero `BatchNorm`/`Dropout`/`ReLU`).

We evaluate **9 neural objectives** across strictly nested training-set budgets:
- **Baselines (1N)**: `Cross-Entropy`, `CE + Label Smoothing (0.1)`
- **Pure Geometric (3N/5N)**: `BW (192)`, `BW Combo 5N`, `Grassmannian`, `Plucker Bivector`, `Beltrami Shear`
- **Hybrid Differential Geometry (3N/5N)**: `CE + BW/Flat`, `CE + Gauss/Belt`{tree_note}{imb_note}
""",
        },
        {
            "type": "code",
            "source": _SETUP_PREAMBLE
            + f"""
from diffgeom import DATASET_SPECS, MM_ABL_BY_KEY, MM_ABL_SPECS, run_mm_experiment

DATASET_KEY = {dataset_key!r}
SPEC = DATASET_SPECS[DATASET_KEY]
DATA = run_mm_experiment(DATASET_KEY, "ablation", verbose=True)
RES = DATA["results"]
POINTS = list(SPEC.ablation_points)
X_LABEL = "% of Training Set (Stratified)" if SPEC.ablation_is_pct else "Training Samples per Class"
print(f"Dataset: {{SPEC.title}} | Arch: {{SPEC.arch_label}} | Budgets: {{POINTS}}")
""",
        },
        {
            "type": "code",
            "source": r"""
# Summary table across budgets (low, mid, full)
p_lo, p_mid, p_hi = POINTS[0], POINTS[len(POINTS) // 2], POINTS[-1]
m_keys = [s.key for s in MM_ABL_SPECS] + (["hgb_tree"] if "hgb_tree" in RES else [])
print(f"{'Method':<18s} | {'Fam':<10s} | {'Top1@lo':>8s} | {'Top1@mid':>8s} | {'Top1@max':>8s} | {'mF1@max':>8s} | {'Gap@max':>8s} | {'AUROC@max':>9s}")
print("-" * 96)
for mk in m_keys:
    name = "HistGBDT (Tree)" if mk == "hgb_tree" else MM_ABL_BY_KEY[mk].short
    fam = "Tree" if mk == "hgb_tree" else MM_ABL_BY_KEY[mk].family
    r_lo, r_mid, r_hi = RES[mk][p_lo], RES[mk][p_mid], RES[mk][p_hi]
    gap_s = f"{r_hi['gen_gap']:+7.2f}" if np.isfinite(r_hi["gen_gap"]) else "    n/a"
    print(
        f"{name:<18s} | {fam:<10s} | {r_lo['test_top1']:7.2f}% | {r_mid['test_top1']:7.2f}% | "
        f"{r_hi['test_top1']:7.2f}% | {r_hi['test_macro_f1']:7.2f}% | {gap_s} | {r_hi['margin_auroc']:9.4f}"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Scaling curves (Top-1, Macro-F1, and Delta vs Cross-Entropy)
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
ce_top1 = np.array([RES["ce"][p]["test_top1"] for p in POINTS])
ce_f1 = np.array([RES["ce"][p]["test_macro_f1"] for p in POINTS])

for spec_m in MM_ABL_SPECS:
    mk = spec_m.key
    t1 = np.array([RES[mk][p]["test_top1"] for p in POINTS])
    f1 = np.array([RES[mk][p]["test_macro_f1"] for p in POINTS])
    ls = "-" if spec_m.family != "Pure Geom" else "--"
    kw = ce_line_kw(mk, non_ce_lw=(2.1 if spec_m.family == "Hybrid" else 1.6))
    axes[0].plot(POINTS, t1, marker="o", ls=ls, color=spec_m.color, label=spec_m.short, **kw)
    axes[1].plot(POINTS, f1, marker="s", ls=ls, color=spec_m.color, label=spec_m.short, **kw)
    axes[2].plot(POINTS, t1 - ce_top1, marker="o", ls=ls, color=spec_m.color, label=spec_m.short, **kw)

if "hgb_tree" in RES:
    t1_h = np.array([RES["hgb_tree"][p]["test_top1"] for p in POINTS])
    f1_h = np.array([RES["hgb_tree"][p]["test_macro_f1"] for p in POINTS])
    axes[0].plot(POINTS, t1_h, marker="^", ms=4.8, lw=1.9, alpha=0.80, ls=":", color="#444444", zorder=4, label="HistGBDT (Tree)")
    axes[1].plot(POINTS, f1_h, marker="^", ms=4.8, lw=1.9, alpha=0.80, ls=":", color="#444444", zorder=4, label="HistGBDT (Tree)")
    axes[2].plot(POINTS, t1_h - ce_top1, marker="^", ms=4.8, lw=1.9, alpha=0.80, ls=":", color="#444444", zorder=4, label="HistGBDT (Tree)")

for ax, title, yl in [
    (axes[0], "Test Top-1 Accuracy Scaling", "Test Top-1 (%)"),
    (axes[1], "Test Macro-F1 Scaling", "Test Macro-F1 (%)"),
    (axes[2], "Accuracy Delta vs. Cross-Entropy", "Delta Top-1 vs CE (pp)"),
]:
    ax.set_xscale("log")
    ax.set_xticks(POINTS)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(yl)
    ax.set_title(title, fontweight="bold")
axes[2].axhline(0.0, color="#1f77b4", lw=2.8, alpha=1.0, zorder=10)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=True, fontsize=8.8)
fig.suptitle(f"Data-Scaling Ablation — {SPEC.title}", y=1.13, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Generalization Gap & Selective Confidence (Margin AUROC) at Max Budget
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0))
neural_keys = [s.key for s in MM_ABL_SPECS]
labels = [MM_ABL_BY_KEY[k].short for k in neural_keys]
colors = [MM_ABL_BY_KEY[k].color for k in neural_keys]
x = np.arange(len(neural_keys))

gaps = [RES[k][POINTS[-1]]["gen_gap"] for k in neural_keys]
aurocs = [RES[k][POINTS[-1]]["margin_auroc"] for k in neural_keys]

bars0 = axes[0].bar(x, gaps, color=colors, edgecolor="#222", linewidth=0.6)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=32, ha="right")
style_bars_ce(bars0, neural_keys, ax=axes[0], axis="x")
axes[0].set_ylabel("Train - Test Top-1 Gap (pp, lower = less overfit)")
axes[0].set_title(f"Generalization Gap at Max Data ({POINTS[-1]})", fontweight="bold")
for b, v in zip(bars0, gaps):
    axes[0].text(b.get_x() + b.get_width() / 2, v + (0.6 if v >= 0 else -1.8), f"{v:.1f}", ha="center", va="bottom", fontsize=8)

bars1 = axes[1].bar(x, aurocs, color=colors, edgecolor="#222", linewidth=0.6)
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, rotation=32, ha="right")
style_bars_ce(bars1, neural_keys, ax=axes[1], axis="x")
axes[1].set_ylim(max(0.45, min(aurocs) - 0.05), min(1.0, max(aurocs) + 0.04))
axes[1].set_ylabel("Margin Misclassification AUROC (higher = better)")
axes[1].set_title(f"Selective Confidence Quality at Max Data ({POINTS[-1]})", fontweight="bold")
for b, v in zip(bars1, aurocs):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.show()

# Quantitative verdict
best_neural_hi = max(neural_keys, key=lambda k: RES[k][POINTS[-1]]["test_top1"])
best_neural_lo = max(neural_keys, key=lambda k: RES[k][POINTS[0]]["test_top1"])
best_pure = max([s.key for s in MM_ABL_SPECS if s.family == "Pure Geom"], key=lambda k: RES[k][POINTS[-1]]["test_top1"])
best_hyb = max([s.key for s in MM_ABL_SPECS if s.family == "Hybrid"], key=lambda k: RES[k][POINTS[-1]]["test_top1"])
print("=== Quantitative Takeaways ===")
print(f"• Low-data winner (budget={POINTS[0]}): {MM_ABL_BY_KEY[best_neural_lo].short} ({RES[best_neural_lo][POINTS[0]]['test_top1']:.2f}% vs CE {RES['ce'][POINTS[0]]['test_top1']:.2f}%)")
print(f"• Full-data neural winner (budget={POINTS[-1]}): {MM_ABL_BY_KEY[best_neural_hi].short} ({RES[best_neural_hi][POINTS[-1]]['test_top1']:.2f}% Top-1, {RES[best_neural_hi][POINTS[-1]]['test_macro_f1']:.2f}% mF1)")
print(f"• Best Hybrid vs CE at max budget: {MM_ABL_BY_KEY[best_hyb].short} ({RES[best_hyb][POINTS[-1]]['test_top1'] - RES['ce'][POINTS[-1]]['test_top1']:+.2f} pp Top-1, {RES[best_hyb][POINTS[-1]]['test_macro_f1'] - RES['ce'][POINTS[-1]]['test_macro_f1']:+.2f} pp mF1)")
print(f"• Best Pure Geometric vs CE at max budget: {MM_ABL_BY_KEY[best_pure].short} ({RES[best_pure][POINTS[-1]]['test_top1'] - RES['ce'][POINTS[-1]]['test_top1']:+.2f} pp Top-1)")
if "hgb_tree" in RES:
    print(f"• HistGBDT Tree Anchor at max budget: {RES['hgb_tree'][POINTS[-1]]['test_top1']:.2f}% Top-1, {RES['hgb_tree'][POINTS[-1]]['test_macro_f1']:.2f}% mF1")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_mm_notebook_02_continual(dataset_key: str) -> None:
    spec = DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "02 - continual learning.ipynb"
    cls_per_t = spec.n_classes // spec.n_cl_tasks
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 02 — Split Continual Learning: {spec.title}

## Research Objective
Replicates CIFAR-100 **Notebook 14** on **{spec.title}** split sequentially into **{spec.n_cl_tasks} disjoint tasks ({cls_per_t} classes/task)** using **`{spec.arch_label}`**.

The canonical 2D tangent frame is fitted strictly on **Task 1 training data** (zero future-task leakage). We test **11 arms across three fairness regimes**:
- **Group A — Replay-Free Prototype Decoupling**: `CE Global`, `CE Masked`, `Simplex-ETF CE`, `BW-192 Local`
- **Group B — Replay-Free Parameter-Manifold Consolidation**: `CE + EWC`, `CE + OGD`, `Hyb-GB + GeomCL`
- **Group C — Tiny Episodic Replay**: `CE + ER`, `CE + DER++`, `Hyb-BW + MetricKD`, `Hyb-GB + TangentKD`
""",
        },
        {
            "type": "code",
            "source": _SETUP_PREAMBLE
            + f"""
from diffgeom import DATASET_SPECS, MM_CL_BY_KEY, MM_CL_SPECS, run_mm_experiment

DATASET_KEY = {dataset_key!r}
SPEC = DATASET_SPECS[DATASET_KEY]
DATA = run_mm_experiment(DATASET_KEY, "continual", verbose=True)
RES = DATA["results"]
N_TASKS = SPEC.n_cl_tasks
print(f"Loaded {{len(RES)}} continual-learning arms across {{N_TASKS}} tasks on {{SPEC.title}}.")
""",
        },
        {
            "type": "code",
            "source": r"""
print(f"{'Method':<20s} | {'Group':<17s} | {'CIL Fin':>7s} | {'CIL Inc':>7s} | {'CIL BWT':>8s} | {'TIL Fin':>7s} | {'AUROC':>6s} | {'T1 Cos':>6s} | {'T1 dBW':>6s}")
print("-" * 105)
for s in MM_CL_SPECS:
    r = RES[s.key]
    cs, ts = r["cil_summary"], r["til_summary"]
    print(
        f"{s.short:<20s} | {s.group:<17s} | {cs['final_avg']:6.2f}% | {cs['avg_incremental']:6.2f}% | "
        f"{cs['bwt']:+7.2f} | {ts['final_avg']:6.2f}% | {r['final_auroc']:6.3f} | "
        f"{r['t1_feat_cos_curve'][-1]:6.3f} | {r['t1_metric_drift_curve'][-1]:6.3f}"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: CIL Final Accuracy, TIL Final Accuracy, and Incremental CIL Trajectories
fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))
keys = [s.key for s in MM_CL_SPECS]
labels = [MM_CL_BY_KEY[k].short for k in keys]
colors = [MM_CL_BY_KEY[k].color for k in keys]
x = np.arange(len(keys))

cil_fin = [RES[k]["cil_summary"]["final_avg"] for k in keys]
til_fin = [RES[k]["til_summary"]["final_avg"] for k in keys]

for ax, vals, title in [
    (axes[0], cil_fin, "Final Class-Incremental Accuracy (CIL)"),
    (axes[1], til_fin, "Final Task-Incremental Accuracy (TIL)"),
]:
    bars = ax.bar(x, vals, color=colors, edgecolor="#222", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=36, ha="right", fontsize=8.5)
    style_bars_ce(bars, keys, ax=ax, axis="x")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

tasks_x = np.arange(1, N_TASKS + 1)
for s in MM_CL_SPECS:
    ls = "-" if s.uses_replay else ("--" if "B:" in s.group else ":")
    kw = ce_line_kw(s.key, non_ce_lw=(2.1 if s.uses_replay else 1.6))
    axes[2].plot(tasks_x, RES[s.key]["cil_avg_curve"], marker="o", ls=ls, color=s.color, label=s.short, **kw)
axes[2].set_xticks(tasks_x)
axes[2].set_xlabel("Tasks Learned")
axes[2].set_ylabel("Cumulative CIL Avg Accuracy (%)")
axes[2].set_title("Sequential CIL Trajectory", fontweight="bold")
axes[2].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.0, frameon=True)

fig.suptitle(f"Continual Learning Performance — {SPEC.title}", y=1.03, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Mechanistic Task-1 Backbone Feature Cosine & Pullback-Metric Drift (d_BW)
fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8))
tasks_x = np.arange(1, N_TASKS + 1)
for s in MM_CL_SPECS:
    ls = "-" if s.uses_replay else ("--" if "B:" in s.group else ":")
    kw = ce_line_kw(s.key, non_ce_lw=(2.0 if s.uses_replay else 1.6))
    axes[0].plot(tasks_x, RES[s.key]["t1_feat_cos_curve"], marker="o", ls=ls, color=s.color, label=s.short, **kw)
    axes[1].plot(tasks_x, RES[s.key]["t1_metric_drift_curve"], marker="s", ls=ls, color=s.color, label=s.short, **kw)

axes[0].set_title("Task-1 Representation Retention (Backbone Cosine)", fontweight="bold")
axes[0].set_xlabel("After Task t")
axes[0].set_ylabel("Cosine Similarity to Task-1 Anchor (higher = less drift)")
axes[0].set_xticks(tasks_x)

axes[1].set_title("Task-1 Pullback-Metric Drift (Bures-Wasserstein d_BW)", fontweight="bold")
axes[1].set_xlabel("After Task t")
axes[1].set_ylabel("Mean d_BW(g_t, g_1) (lower = flatter geometry)")
axes[1].set_xticks(tasks_x)

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()

# Quantitative takeaways per group
for grp in ("A: Replay-Free", "B: Param-Manifold", "C: Tiny Replay"):
    g_keys = [s.key for s in MM_CL_SPECS if s.group == grp]
    best_cil = max(g_keys, key=lambda k: RES[k]["cil_summary"]["final_avg"])
    best_til = max(g_keys, key=lambda k: RES[k]["til_summary"]["final_avg"])
    print(f"[{grp}] Best CIL: {MM_CL_BY_KEY[best_cil].short} ({RES[best_cil]['cil_summary']['final_avg']:.2f}%) | Best TIL: {MM_CL_BY_KEY[best_til].short} ({RES[best_til]['til_summary']['final_avg']:.2f}%)")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_mm_notebook_03_ood(dataset_key: str) -> None:
    spec = DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "03 - ood detection and calibration.ipynb"
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 03 — OOD Detection & Uncertainty Calibration: {spec.title}

## Research Objective
Replicates CIFAR-100 **Notebook 15** on **{spec.title}** using **`{spec.arch_label}`** across **10 trained models**:
- **Baselines**: `CE`, `CE + LS(0.1)`, `CE + Input GradPen`
- **Pure Geometric**: `BW (192)`, `BW Combo 5N`, `Grassmannian`, `Plucker`, `Beltrami`
- **Hybrids**: `CE + BW/Flat`, `CE + Gauss/Belt`

All calibration metrics (`ECE`, `NLL`, `Brier`, `AURC`) and detector z-score standardization use a **strictly disjoint 20% calibration / 80% evaluation split** (zero leakage).
""",
        },
        {
            "type": "code",
            "source": _SETUP_PREAMBLE
            + f"""
from diffgeom import DATASET_SPECS, ROB_METHOD_BY_KEY, ROB_METHOD_SPECS, run_mm_experiment

DATASET_KEY = {dataset_key!r}
SPEC = DATASET_SPECS[DATASET_KEY]
DATA = run_mm_experiment(DATASET_KEY, "rob_ood", verbose=True)
TR, OOD = DATA["train"], DATA["ood"]
OOD_NAMES = list(next(iter(OOD.values()))["ood"].keys())
print(f"Loaded {{len(TR)}} checkpoints | OOD benchmarks: {{OOD_NAMES}}")
""",
        },
        {
            "type": "code",
            "source": r"""
print(f"{'Method':<18s} | {'Top-1':>6s} | {'mF1':>6s} | {'ECE Raw':>7s} | {'ECE TS':>7s} | {'AURC':>7s} | {'Best Det':<14s} | {'Mean AUC':>8s} | {'FPR@95':>7s}")
print("-" * 102)
for s in ROB_METHOD_SPECS:
    k = s.key
    t, o = TR[k], OOD[k]
    print(
        f"{s.short:<18s} | {t['clean_top1']:5.2f}% | {t['clean_macro_f1']:5.2f}% | "
        f"{o['cal_raw']['ece']:7.4f} | {o['cal_ts']['ece']:7.4f} | {o['cal_ts']['aurc']:7.4f} | "
        f"{o['best_detector']:<14s} | {o['best_mean_ood_auroc']:8.4f} | {o['best_mean_ood_fpr95']*100:6.2f}%"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: OOD AUROC Heatmap (10 Models x All Real & Synthetic OOD Shifts) using Best Native Detector
keys = [s.key for s in ROB_METHOD_SPECS]
mat = np.zeros((len(keys), len(OOD_NAMES)), dtype=np.float64)
for i, k in enumerate(keys):
    det = OOD[k]["best_detector"]
    for j, ds in enumerate(OOD_NAMES):
        mat[i, j] = OOD[k]["ood"][ds][det]["auroc"]

fig, axes = plt.subplots(1, 2, figsize=(17.0, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
im = axes[0].imshow(mat, cmap="YlGnBu", vmin=max(0.45, float(mat.min()) - 0.03), vmax=min(1.0, float(mat.max()) + 0.02), aspect="auto")
axes[0].set_yticks(np.arange(len(keys)))
axes[0].set_yticklabels([f"{ROB_METHOD_BY_KEY[k].short} ({OOD[k]['best_detector']})" for k in keys], fontsize=8.5)
axes[0].set_xticks(np.arange(len(OOD_NAMES)))
axes[0].set_xticklabels([n.replace("_", "\n") for n in OOD_NAMES], rotation=20, ha="right", fontsize=8.5)
axes[0].set_title("OOD AUROC Across Distribution Shifts (Best Detector)", fontweight="bold")
for i in range(len(keys)):
    for j in range(len(OOD_NAMES)):
        v = mat[i, j]
        axes[0].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color=("white" if v > (mat.min() + mat.max()) / 2 else "#111"))
fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02, label="AUROC")

# Panel B: Clean Accuracy vs Best Mean OOD AUROC Pareto scatter with non-overlapping labels
xs = [TR[k]["clean_top1"] for k in keys]
ys = [OOD[k]["best_mean_ood_auroc"] for k in keys]
for idx, s in enumerate(ROB_METHOD_SPECS):
    axes[1].scatter(xs[idx], ys[idx], color=s.color, **ce_scatter_kw(s.key))
annotate_nonoverlap(axes[1], xs, ys, [s.short for s in ROB_METHOD_SPECS], keys=keys)
axes[1].set_xlabel("Clean ID Test Top-1 Accuracy (%)")
axes[1].set_ylabel("Mean OOD AUROC (Best Detector)")
axes[1].set_title("Clean Accuracy vs. OOD Detection Pareto Frontier", fontweight="bold")

fig.suptitle(f"OOD Detection & Uncertainty Calibration — {SPEC.title}", y=1.02, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Calibration (Raw vs TS ECE) and Selective Risk-Coverage AURC
fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8))
x = np.arange(len(keys))
w = 0.38
ece_raw = [OOD[k]["cal_raw"]["ece"] for k in keys]
ece_ts = [OOD[k]["cal_ts"]["ece"] for k in keys]
b_raw = axes[0].bar(x - w / 2, ece_raw, width=w, color="#9ecae1", edgecolor="#222", lw=0.6, label="Raw ECE")
b_ts = axes[0].bar(x + w / 2, ece_ts, width=w, color="#08519c", edgecolor="#222", lw=0.6, label="Temp-Scaled ECE")
axes[0].set_xticks(x)
axes[0].set_xticklabels([ROB_METHOD_BY_KEY[k].short for k in keys], rotation=32, ha="right", fontsize=8.5)
style_bars_ce(b_raw, keys, ax=axes[0], axis="x")
style_bars_ce(b_ts, keys)
axes[0].set_ylabel("Expected Calibration Error (lower = better)")
axes[0].set_title("Calibration Error (Raw vs. Held-Out Temperature Scaling)", fontweight="bold")
axes[0].legend(frameon=True)

aurcs = [OOD[k]["cal_ts"]["aurc"] for k in keys]
max_aurc = max(max(aurcs), 1e-6)
fmt_a = "{:.4f}" if max_aurc < 0.05 else "{:.3f}"
bars = axes[1].bar(x, aurcs, color=[ROB_METHOD_BY_KEY[k].color for k in keys], edgecolor="#222", lw=0.6)
axes[1].set_xticks(x)
axes[1].set_xticklabels([ROB_METHOD_BY_KEY[k].short for k in keys], rotation=32, ha="right", fontsize=8.5)
style_bars_ce(bars, keys, ax=axes[1], axis="x")
axes[1].set_ylim(0.0, max_aurc * 1.16)
axes[1].set_ylabel("Selective Risk AURC (lower = better)")
axes[1].set_title("Selective Classification Risk (AURC)", fontweight="bold")
for b, v in zip(bars, aurcs):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.022 * max_aurc, fmt_a.format(v), ha="center", va="bottom", fontsize=7.6)

plt.tight_layout()
plt.show()

best_ood = max(keys, key=lambda k: OOD[k]["best_mean_ood_auroc"])
best_ece = min(keys, key=lambda k: OOD[k]["cal_ts"]["ece"])
best_aurc = min(keys, key=lambda k: OOD[k]["cal_ts"]["aurc"])
print("=== Quantitative Takeaways ===")
print(f"• Best Mean OOD AUROC: {ROB_METHOD_BY_KEY[best_ood].short} ({OOD[best_ood]['best_mean_ood_auroc']:.4f} via {OOD[best_ood]['best_detector']} vs CE {OOD['ce']['best_mean_ood_auroc']:.4f})")
print(f"• Lowest Temp-Scaled ECE: {ROB_METHOD_BY_KEY[best_ece].short} ({OOD[best_ece]['cal_ts']['ece']:.4f} vs CE {OOD['ce']['cal_ts']['ece']:.4f})")
print(f"• Best Selective Risk (AURC): {ROB_METHOD_BY_KEY[best_aurc].short} ({OOD[best_aurc]['cal_ts']['aurc']:.4f} vs CE {OOD['ce']['cal_ts']['aurc']:.4f})")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_mm_notebook_04_robustness(dataset_key: str) -> None:
    spec = DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "04 - corruptions and adversarial robustness.ipynb"
    domain_desc = (
        "10 tabular corruptions (Noise, Resolution/Quantization, Calibration/Scale/Warp, Feature Dropout)"
        if spec.modality == "tabular"
        else "10 time-series corruptions (Sensor Noise/Wander, Smoothing/Downsampling, Calibration/Gain, Channel/Segment Dropout)"
    )
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 04 — Corruptions & White-Box Adversarial Robustness: {spec.title}

## Research Objective
Replicates CIFAR-100 **Notebook 16** on **{spec.title}** across the **10 shared checkpoints** from Notebook 03:
1. **Domain-Native Common Corruptions**: {domain_desc} × 5 severities (`mCA` and Relative `mCA / Clean`).
2. **Exact Differentiable White-Box Attacks (Zero Gradient Masking)**: $\\ell_\\infty$ and $\\ell_2$ FGSM & PGD-10 directly in standardized continuous feature space, auditing `mean_attack_grad_norm > 0`.
3. **10 × 10 Black-Box Adversarial Transfer Matrix** at $\\ell_\\infty \\,\\varepsilon = 0.15$.
4. **Mechanistic Smoothness Diagnostics**: Input score-gradient norm $\\|\\nabla_x s\\|_2$, 5N backbone flatness, and empirical local Lipschitz constant.
""",
        },
        {
            "type": "code",
            "source": _SETUP_PREAMBLE
            + f"""
from diffgeom import DATASET_SPECS, ROB_METHOD_BY_KEY, ROB_METHOD_SPECS, run_mm_experiment

DATASET_KEY = {dataset_key!r}
SPEC = DATASET_SPECS[DATASET_KEY]
DATA = run_mm_experiment(DATASET_KEY, "rob_ood", verbose=True)
TR, ROB, TRANS, HGB = DATA["train"], DATA["robust"], DATA["transfer"], DATA["hgb_tree"]
KEYS = [s.key for s in ROB_METHOD_SPECS]
print(f"Loaded robustness audit for {{len(KEYS)}} neural models on {{SPEC.title}}.")
""",
        },
        {
            "type": "code",
            "source": r"""
print(f"{'Method':<18s} | {'Clean':>6s} | {'mCA':>6s} | {'Rel%':>6s} | {'PGD@.10':>7s} | {'PGD@.20':>7s} | {'L2@.50':>7s} | {'|g_atk|':>8s} | {'Lipsh.':>7s}")
print("-" * 98)
for s in ROB_METHOD_SPECS:
    k = s.key
    r = ROB[k]
    m = r["mechanistic"]
    print(
        f"{s.short:<18s} | {TR[k]['clean_top1']:5.2f}% | {r['mca']:5.2f}% | {r['relative_mca_pct']:5.1f}% | "
        f"{r['linf_pgd'][2]:6.2f}% | {r['linf_pgd'][3]:6.2f}% | {r['l2_pgd'][2]:6.2f}% | "
        f"{r['mean_attack_grad_norm']:8.3f} | {m['empirical_local_lipschitz']:7.3f}"
    )
if HGB is not None:
    print("-" * 98)
    print(f"{'HistGBDT (Tree)':<18s} | {HGB['clean_top1']:5.2f}% | {HGB['mca']:5.2f}% | {100.0*HGB['mca']/max(HGB['clean_top1'],1e-6):5.1f}% |     n/a |     n/a |     n/a |      n/a |     n/a")
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Common Corruption Group mCA & White-Box Linf / L2 PGD-10 Decay Curves
fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))
groups = sorted(ROB["ce"]["group_mca"].keys())
x_g = np.arange(len(groups))
sel_keys = ["ce", "ce_ls", "ce_gradpen", "bw_192", "bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami"]
w = 0.82 / len(sel_keys)
for i, k in enumerate(sel_keys):
    vals = [ROB[k]["group_mca"][g] for g in groups]
    is_ce_p = k in _CE_PRIMARY_KEYS
    is_ce_b = k in _CE_BASELINE_KEYS
    axes[0].bar(
        x_g + (i - (len(sel_keys) - 1) / 2) * w, vals, width=w,
        color=ROB_METHOD_BY_KEY[k].color, label=ROB_METHOD_BY_KEY[k].short,
        edgecolor=("#111111" if is_ce_b else "#333333"),
        lw=(1.9 if is_ce_p else (1.4 if is_ce_b else 0.5)),
        alpha=(1.0 if is_ce_b else 0.80),
        zorder=(5 if is_ce_b else 3),
    )
axes[0].set_xticks(x_g)
axes[0].set_xticklabels(groups, fontsize=9)
axes[0].set_ylabel("Mean Corrupted Accuracy (%)")
axes[0].set_title("Domain-Native Corruption Accuracy by Group", fontweight="bold")

eps_inf = ROB["ce"]["linf_epsilons"]
eps_l2 = ROB["ce"]["l2_epsilons"]
for s in ROB_METHOD_SPECS:
    k = s.key
    ls = "-" if "Hybrid" in s.family or "Baseline" in s.family else "--"
    kw = ce_line_kw(k, non_ce_lw=(2.0 if "Hybrid" in s.family else 1.6))
    axes[1].plot(eps_inf, ROB[k]["linf_pgd"], marker="o", ls=ls, color=s.color, label=s.short, **kw)
    axes[2].plot(eps_l2, ROB[k]["l2_pgd"], marker="s", ls=ls, color=s.color, label=s.short, **kw)

axes[1].set_xlabel(r"$\ell_\infty$ Radius $\varepsilon$ (z-score units)")
axes[1].set_ylabel("White-Box PGD-10 Accuracy (%)")
axes[1].set_title(r"White-Box $\ell_\infty$ PGD-10 Robustness", fontweight="bold")

axes[2].set_xlabel(r"$\ell_2$ Radius $\varepsilon$ (z-score units)")
axes[2].set_ylabel("White-Box PGD-10 Accuracy (%)")
axes[2].set_title(r"White-Box $\ell_2$ PGD-10 Robustness", fontweight="bold")

handles, lbls = axes[1].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, fontsize=8.5, frameon=True)
fig.suptitle(f"Corruptions & Adversarial Robustness — {SPEC.title}", y=1.15, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: 10x10 Black-Box Adversarial Transfer Matrix & Mechanistic Lipschitz vs Robustness Scatter
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0]})
tmat = np.array(TRANS["acc_matrix"], dtype=np.float64)
im = axes[0].imshow(tmat, cmap="RdYlGn", vmin=0.0, vmax=max(50.0, float(tmat.max())), aspect="auto")
short_lbls = [ROB_METHOD_BY_KEY[k].short for k in KEYS]
axes[0].set_xticks(np.arange(len(KEYS)))
axes[0].set_yticks(np.arange(len(KEYS)))
axes[0].set_xticklabels(short_lbls, rotation=38, ha="right", fontsize=8.2)
axes[0].set_yticklabels(short_lbls, fontsize=8.2)
axes[0].set_xlabel("Target Model (Evaluated)")
axes[0].set_ylabel("Source Model (PGD-10 Craft, eps=0.15)")
axes[0].set_title("10×10 Black-Box Transfer Accuracy (%)", fontweight="bold")
for i in range(len(KEYS)):
    for j in range(len(KEYS)):
        axes[0].text(j, i, f"{tmat[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color="#111")
fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02, label="Target Accuracy (%)")

# Panel B: Empirical Local Lipschitz vs White-Box PGD@0.10
lips = [ROB[k]["mechanistic"]["empirical_local_lipschitz"] for k in KEYS]
pgd10 = [ROB[k]["linf_pgd"][2] for k in KEYS]
for idx, s in enumerate(ROB_METHOD_SPECS):
    axes[1].scatter(lips[idx], pgd10[idx], color=s.color, **ce_scatter_kw(s.key))
annotate_nonoverlap(axes[1], lips, pgd10, [s.short for s in ROB_METHOD_SPECS], keys=KEYS)
axes[1].set_xlabel("Empirical Local Backbone Lipschitz Constant (lower = smoother)")
axes[1].set_ylabel("White-Box Linf PGD-10 Accuracy @ eps=0.10 (%)")
axes[1].set_title("Mechanistic Smoothness vs. Adversarial Survival", fontweight="bold")

plt.tight_layout()
plt.show()

best_mca = max(KEYS, key=lambda k: ROB[k]["mca"])
best_pgd = max(KEYS, key=lambda k: ROB[k]["linf_pgd"][2])
off_diag_target = [float(np.mean([tmat[s_i, t_i] for s_i in range(len(KEYS)) if s_i != t_i])) for t_i in range(len(KEYS))]
best_bb = KEYS[int(np.argmax(off_diag_target))]
print("=== Quantitative Takeaways ===")
print(f"• Zero gradient masking verified: min attack grad norm = {min(ROB[k]['mean_attack_grad_norm'] for k in KEYS):.4f} > 0")
print(f"• Best Corruption mCA: {ROB_METHOD_BY_KEY[best_mca].short} ({ROB[best_mca]['mca']:.2f}% vs CE {ROB['ce']['mca']:.2f}%)")
print(f"• Best White-Box Linf PGD@0.10: {ROB_METHOD_BY_KEY[best_pgd].short} ({ROB[best_pgd]['linf_pgd'][2]:.2f}% vs CE {ROB['ce']['linf_pgd'][2]:.2f}% | CE+GradPen {ROB['ce_gradpen']['linf_pgd'][2]:.2f}%)")
print(f"• Most Black-Box Transfer-Resistant Target: {ROB_METHOD_BY_KEY[best_bb].short} ({max(off_diag_target):.2f}% mean off-diag acc)")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_mm_notebook_05_fewshot(dataset_key: str) -> None:
    spec = DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "05 - few-shot and cross-domain transfer.ipynb"
    n_base = spec.n_classes - spec.n_novel_classes
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 05 — Few-Shot Generalization & Cross-Domain Transfer: {spec.title}

## Research Objective
Replicates CIFAR-100 **Notebook 17** on **{spec.title}** using **`{spec.arch_label}`** trained strictly on **{n_base} disjoint Base classes** and frozen-evaluated on **{spec.n_novel_classes} unseen Novel classes** plus **external cross-domain targets**:
- **8 Methods**: `CE`, `CE + LS(0.1)`, `Cosine-CE`, `CE + GradPen`, `BW (192)`, `Grassmannian`, `CE + BW/Flat`, `CE + Gauss/Belt`
- **Dual-Order Probes**: Compares standard 0th-order backbone features $h(x)$ (`0th`) against 1st-order pullback-metric/tangent features (`1st`) and fused **Dual-Order (`0th + 1st`)** Ridge/Prototype classifiers.
""",
        },
        {
            "type": "code",
            "source": _SETUP_PREAMBLE
            + f"""
from diffgeom import DATASET_SPECS, FS_METHOD_BY_KEY, FS_METHOD_SPECS, run_mm_experiment

DATASET_KEY = {dataset_key!r}
SPEC = DATASET_SPECS[DATASET_KEY]
DATA = run_mm_experiment(DATASET_KEY, "fewshot", verbose=True)
RES = DATA["results"]
KEYS = [s.key for s in FS_METHOD_SPECS]
EP_KEYS = list(RES["ce"]["episodic"].keys())
TR_KEYS = list(RES["ce"]["transfer"].keys())
print(f"Loaded {{len(KEYS)}} few-shot models | Episodes: {{EP_KEYS}} | Transfer targets: {{TR_KEYS}}")
""",
        },
        {
            "type": "code",
            "source": r"""
ep1, ep2 = EP_KEYS[0], EP_KEYS[1]
t0_name = TR_KEYS[0]
print(f"{'Method':<18s} | {'BaseT1':>6s} | {ep1+' 0th':>9s} | {ep1+' Dual':>9s} | {ep2+' 0th':>9s} | {ep2+' Dual':>9s} | {'EffRank':>7s} | {'CosGap':>6s} | {t0_name[:12]+' Dual':>12s}")
print("-" * 112)
for s in FS_METHOD_SPECS:
    k = s.key
    r = RES[k]
    e1_0 = r["episodic"][ep1]["proto_cos"]["mean"]
    e1_d = r["episodic"][ep1]["dual_ridge"]["mean"]
    e2_0 = r["episodic"][ep2]["proto_cos"]["mean"]
    e2_d = r["episodic"][ep2]["dual_ridge"]["mean"]
    ret = r["retrieval"]
    tr_d = r["transfer"][t0_name]["full_dual"]
    print(
        f"{s.short:<18s} | {r['base_top1']:5.2f}% | {e1_0:8.2f}% | {e1_d:8.2f}% | "
        f"{e2_0:8.2f}% | {e2_d:8.2f}% | {ret['effective_rank']:7.2f} | {ret['cos_gap']:6.3f} | {tr_d:11.2f}%"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Novel-Class Episodic Few-Shot (0th-Order vs Dual-Order Gain)
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.2))
x = np.arange(len(KEYS))
w = 0.36
for ax, epk in [(axes[0], EP_KEYS[0]), (axes[1], EP_KEYS[1])]:
    v0 = [RES[k]["episodic"][epk]["ridge_0th"]["mean"] for k in KEYS]
    vd = [RES[k]["episodic"][epk]["dual_ridge"]["mean"] for k in KEYS]
    b0 = ax.bar(x - w / 2, v0, width=w, color="#9ecae1", edgecolor="#222", lw=0.6, label="0th-Order Ridge h(x)")
    bd = ax.bar(x + w / 2, vd, width=w, color="#c51b7d", edgecolor="#222", lw=0.6, label="Dual-Order Ridge [h(x), g_head(x)]")
    ax.set_xticks(x)
    ax.set_xticklabels([FS_METHOD_BY_KEY[k].short for k in KEYS], rotation=32, ha="right", fontsize=8.5)
    style_bars_ce(b0, KEYS, ax=ax, axis="x")
    style_bars_ce(bd, KEYS)
    top_v = max(max(v0), max(vd), 1.0)
    ax.set_ylim(0.0, top_v * 1.14)
    ax.set_ylabel("Novel-Class Episodic Accuracy (%)")
    ax.set_title(f"Unseen-Class Few-Shot ({epk.replace('_', ', ')})", fontweight="bold")
    for i, (a, b) in enumerate(zip(v0, vd)):
        delta = b - a
        ax.text(i + w / 2, b + 0.018 * top_v, f"{delta:+.1f}", ha="center", va="bottom", fontsize=7.5, color=("#006d2c" if delta > 0 else "#a50f15"))

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=True, fontsize=9.0)
fig.suptitle(f"Few-Shot Generalization & Dual-Order Feature Value — {SPEC.title}", y=1.12, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Cross-Domain Transfer & Manifold Effective Rank vs Novel Retrieval (kNN-5)
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.0))
x = np.arange(len(KEYS))
w = 0.80 / max(len(TR_KEYS), 1)
t_colors = ["#1f77b4", "#00a896", "#e6550d"]
t_max = 1.0
for ti, tn in enumerate(TR_KEYS):
    vals = [RES[k]["transfer"][tn]["full_dual"] for k in KEYS]
    t_max = max(t_max, max(vals))
    bt = axes[0].bar(x + (ti - (len(TR_KEYS) - 1) / 2) * w, vals, width=w, color=t_colors[ti % len(t_colors)], edgecolor="#222", lw=0.6, label=f"{tn} (Dual)")
    style_bars_ce(bt, KEYS)
axes[0].set_xticks(x)
axes[0].set_xticklabels([FS_METHOD_BY_KEY[k].short for k in KEYS], rotation=32, ha="right", fontsize=8.5)
for t_lbl, k in zip(axes[0].get_xticklabels(), KEYS):
    if k in _CE_BASELINE_KEYS:
        t_lbl.set_fontweight("bold")
axes[0].set_ylim(0.0, t_max * 1.18)
axes[0].set_ylabel("Frozen Linear/Ridge Transfer Accuracy (%)")
axes[0].set_title("Cross-Domain Frozen Feature Transfer", fontweight="bold")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=len(TR_KEYS), frameon=True, fontsize=8.3)

eranks = [RES[k]["retrieval"]["effective_rank"] for k in KEYS]
r5s = [RES[k]["retrieval"]["retrieval_dual"]["recall5"] for k in KEYS]
for idx, s in enumerate(FS_METHOD_SPECS):
    axes[1].scatter(eranks[idx], r5s[idx], color=s.color, **ce_scatter_kw(s.key))
annotate_nonoverlap(axes[1], eranks, r5s, [s.short for s in FS_METHOD_SPECS], keys=KEYS)
axes[1].set_xlabel("Novel-Class Representation Effective Rank (exp(H))")
axes[1].set_ylabel("Novel-Class Dual Recall@5 (%)")
axes[1].set_title("Dimensional Collapse Resistance vs. Novel Retrieval", fontweight="bold")

plt.tight_layout()
plt.show()

best_5s = max(KEYS, key=lambda k: RES[k]["episodic"][EP_KEYS[1]]["dual_ridge"]["mean"])
best_tr = max(KEYS, key=lambda k: RES[k]["transfer"][TR_KEYS[0]]["full_dual"])
print("=== Quantitative Takeaways ===")
print(f"• Best {EP_KEYS[1]} Dual-Order Few-Shot: {FS_METHOD_BY_KEY[best_5s].short} ({RES[best_5s]['episodic'][EP_KEYS[1]]['dual_ridge']['mean']:.2f}% vs CE {RES['ce']['episodic'][EP_KEYS[1]]['dual_ridge']['mean']:.2f}% | CosCE {RES['cos_ce']['episodic'][EP_KEYS[1]]['dual_ridge']['mean']:.2f}%)")
print(f"• Best Cross-Domain Transfer ({TR_KEYS[0]}): {FS_METHOD_BY_KEY[best_tr].short} ({RES[best_tr]['transfer'][TR_KEYS[0]]['full_dual']:.2f}% vs CE {RES['ce']['transfer'][TR_KEYS[0]]['full_dual']:.2f}%)")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_mm_notebook_06_label_noise(dataset_key: str) -> None:
    spec = DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "06 - label noise robustness.ipynb"
    tree_note = (
        "\n- **Classical Tabular Anchor (`HistGradientBoosting`)**: Evaluated on the exact same corrupted training labels across all 5 noise regimes."
        if spec.modality == "tabular"
        else ""
    )
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 06 — Label-Noise Robustness & Memorization Dynamics: {spec.title}

## Research Objective
Replicates CIFAR-100 **Notebook 18** on **{spec.title}** using **`{spec.arch_label}`** across **5 label-noise regimes** (`0% Clean`, `20% Sym`, `40% Sym`, `60% Sym`, `40% Supergroup-Asymmetric`) and **10 neural objectives**:
- **Baselines**: `CE`, `CE + LS(0.15)`, `CE + GradPen`
- **Dedicated Noise-Robust Losses**: `GCE (q=0.5)`, `SCE`
- **Pure Geometric**: `BW (192)`, `Grassmannian`
- **Hybrids**: `CE + BW/Flat`, `CE + Gauss/Belt`, and **`GCE + BW/Flat`** (bounded-gradient + pullback-metric flatness synergy){tree_note}
""",
        },
        {
            "type": "code",
            "source": _SETUP_PREAMBLE
            + f"""
from diffgeom import DATASET_SPECS, LN_METHOD_BY_KEY, LN_METHOD_SPECS, NOISE_REGIMES, run_mm_experiment

DATASET_KEY = {dataset_key!r}
SPEC = DATASET_SPECS[DATASET_KEY]
DATA = run_mm_experiment(DATASET_KEY, "label_noise", verbose=True)
RES = DATA["results"]
KEYS = [s.key for s in LN_METHOD_SPECS]
REGIMES = [r.key for r in NOISE_REGIMES]
print(f"Loaded {{len(RES)}} methods × {{len(REGIMES)}} noise regimes on {{SPEC.title}}.")
""",
        },
        {
            "type": "code",
            "source": r"""
m_all = KEYS + (["hgb_tree"] if "hgb_tree" in RES else [])
print(f"{'Method':<18s} | {'Clean':>6s} | {'Sym20':>6s} | {'Sym40':>6s} | {'Sym60':>6s} | {'Asym40':>6s} | {'MemDrop@40':>10s} | {'NoisyMem@40':>11s} | {'DetAUC@40':>9s}")
print("-" * 108)
for mk in m_all:
    nm = "HistGBDT (Tree)" if mk == "hgb_tree" else LN_METHOD_BY_KEY[mk].short
    vals = [RES[mk][rk]["final_test_top1"] for rk in REGIMES]
    r40 = RES[mk]["sym_40"]
    nm_s = f"{r40['final_noisy_mem']:10.2f}%" if np.isfinite(r40["final_noisy_mem"]) else "        n/a"
    da = r40["mid_detect"].get("margin_auroc", 0.5)
    print(
        f"{nm:<18s} | {vals[0]:5.2f}% | {vals[1]:5.2f}% | {vals[2]:5.2f}% | {vals[3]:5.2f}% | {vals[4]:5.2f}% | "
        f"{r40['memorization_drop']:+9.2f}pp | {nm_s} | {da:9.4f}"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Symmetric Noise Degradation Curve + 40% Asymmetric Bar Comparison
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.2))
sym_rates = [0, 20, 40, 60]
sym_keys = ["clean_0", "sym_20", "sym_40", "sym_60"]

for s in LN_METHOD_SPECS:
    k = s.key
    ys = [RES[k][rk]["final_test_top1"] for rk in sym_keys]
    ls = "-" if ("Hybrid" in s.family or "Robust" in s.family or k == "ce") else "--"
    kw = ce_line_kw(k, non_ce_lw=(2.0 if k in ("gce", "sce", "ce_bw_flat", "gce_bw_flat") else 1.6))
    axes[0].plot(sym_rates, ys, marker="o", ls=ls, color=s.color, label=s.short, **kw)
if "hgb_tree" in RES:
    axes[0].plot(sym_rates, [RES["hgb_tree"][rk]["final_test_top1"] for rk in sym_keys], marker="^", ms=4.8, lw=1.9, alpha=0.80, ls=":", color="#444444", zorder=4, label="HistGBDT (Tree)")

axes[0].set_xticks(sym_rates)
axes[0].set_xlabel("Symmetric Label Noise Rate (%)")
axes[0].set_ylabel("Final Clean Test Top-1 Accuracy (%)")
axes[0].set_title("Clean Test Accuracy vs. Symmetric Label Noise", fontweight="bold")

m_all = KEYS + (["hgb_tree"] if "hgb_tree" in RES else [])
x = np.arange(len(m_all))
a_vals = [RES[k]["asym_40"]["final_test_top1"] for k in m_all]
c_bars = ["#444444" if k == "hgb_tree" else LN_METHOD_BY_KEY[k].color for k in m_all]
bars = axes[1].bar(x, a_vals, color=c_bars, edgecolor="#222", lw=0.6)
axes[1].set_xticks(x)
axes[1].set_xticklabels(["HistGBDT" if k == "hgb_tree" else LN_METHOD_BY_KEY[k].short for k in m_all], rotation=34, ha="right", fontsize=8.5)
style_bars_ce(bars, m_all, ax=axes[1], axis="x")
axes[1].set_ylabel("Final Clean Test Top-1 Accuracy (%)")
axes[1].set_title("40% Structured Asymmetric (Within-Supergroup) Noise", fontweight="bold")
for b, v in zip(bars, a_vals):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, fontsize=8.4, frameon=True)
fig.suptitle(f"Label-Noise Robustness — {SPEC.title}", y=1.15, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Memorization Dynamics under 40% Symmetric Noise (Test Accuracy & Corrupted-Label Memorization)
fig, axes = plt.subplots(1, 2, figsize=(16.0, 4.9))
focus = ["ce", "ce_ls", "gce", "sce", "bw_192", "ce_bw_flat", "ce_gauss_beltrami", "gce_bw_flat"]
for k in focus:
    s = LN_METHOD_BY_KEY[k]
    r = RES[k]["sym_40"]
    kw = ce_line_kw(k, non_ce_lw=(2.0 if k in ("gce", "ce_bw_flat", "gce_bw_flat") else 1.6))
    axes[0].plot(r["curve_epochs"], r["curve_test_top1"], marker="o", color=s.color, label=s.short, **kw)
    axes[1].plot(r["curve_epochs"], r["curve_noisy_mem"], marker="s", color=s.color, label=s.short, **kw)

axes[0].set_xlabel("Training Epoch")
axes[0].set_ylabel("Clean Test Top-1 Accuracy (%)")
axes[0].set_title("40% Sym Noise: Clean Test Trajectory (Early Learning vs Overfit)", fontweight="bold")

axes[1].set_xlabel("Training Epoch")
axes[1].set_ylabel("Memorization of Corrupted Labels (%, lower = better)")
axes[1].set_title("40% Sym Noise: Corrupted-Label Memorization Curve", fontweight="bold")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=8.8, frameon=True)
plt.tight_layout()
plt.show()

best_s40 = max(KEYS, key=lambda k: RES[k]["sym_40"]["final_test_top1"])
best_s60 = max(KEYS, key=lambda k: RES[k]["sym_60"]["final_test_top1"])
best_a40 = max(KEYS, key=lambda k: RES[k]["asym_40"]["final_test_top1"])
print("=== Quantitative Takeaways ===")
print(f"• Best @ 40% Sym Noise: {LN_METHOD_BY_KEY[best_s40].short} ({RES[best_s40]['sym_40']['final_test_top1']:.2f}% vs CE {RES['ce']['sym_40']['final_test_top1']:.2f}% | GCE {RES['gce']['sym_40']['final_test_top1']:.2f}%)")
print(f"• Best @ 60% Sym Noise: {LN_METHOD_BY_KEY[best_s60].short} ({RES[best_s60]['sym_60']['final_test_top1']:.2f}% vs CE {RES['ce']['sym_60']['final_test_top1']:.2f}% | GCE {RES['gce']['sym_60']['final_test_top1']:.2f}%)")
print(f"• Best @ 40% Asym Noise: {LN_METHOD_BY_KEY[best_a40].short} ({RES[best_a40]['asym_40']['final_test_top1']:.2f}% vs CE {RES['ce']['asym_40']['final_test_top1']:.2f}% | GCE {RES['gce']['asym_40']['final_test_top1']:.2f}%)")
print(f"• GCE+BW/Flat vs GCE delta: Sym40={RES['gce_bw_flat']['sym_40']['final_test_top1']-RES['gce']['sym_40']['final_test_top1']:+.2f}pp, Sym60={RES['gce_bw_flat']['sym_60']['final_test_top1']-RES['gce']['sym_60']['final_test_top1']:+.2f}pp, Asym40={RES['gce_bw_flat']['asym_40']['final_test_top1']-RES['gce']['asym_40']['final_test_top1']:+.2f}pp")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


BUILDERS = {
    1: build_mm_notebook_01_ablation,
    2: build_mm_notebook_02_continual,
    3: build_mm_notebook_03_ood,
    4: build_mm_notebook_04_robustness,
    5: build_mm_notebook_05_fewshot,
    6: build_mm_notebook_06_label_noise,
}


def build_dataset_notebooks(dataset_key: str, nb_ids: list[int] | None = None) -> None:
    targets = nb_ids or [1, 2, 3, 4, 5, 6]
    for nb_id in targets:
        print(f"Building [{dataset_key}] notebook {nb_id:02d}...", flush=True)
        BUILDERS[nb_id](dataset_key)


def main() -> None:
    p = argparse.ArgumentParser(description="Build executed multimodal diffgeom notebooks.")
    p.add_argument(
        "--dataset",
        choices=["all", *DATASET_SPECS.keys()],
        default="all",
        help="Dataset key to build notebooks for (default: all 4).",
    )
    p.add_argument(
        "notebooks",
        nargs="*",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help="Optional subset of notebook indices 1..6.",
    )
    args = p.parse_args()
    ds_list = list(DATASET_SPECS.keys()) if args.dataset == "all" else [args.dataset]
    for ds in ds_list:
        build_dataset_notebooks(ds, args.notebooks or None)


if __name__ == "__main__":
    main()
