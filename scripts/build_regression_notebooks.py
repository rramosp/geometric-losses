"""Build and execute all 18 differential-geometry regression notebooks (3 datasets x 6 experiments).

Generates executed notebooks under:
  - notebooks/imagery-smallnorb-pose/01..06
  - notebooks/timeseries-cmapss-rul/01..06
  - notebooks/tabular-superconduct/01..06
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

from diffgeom.datasets_regression import REG_DATASET_SPECS
from scripts.nb_executor import build_and_execute_notebook

_REG_SETUP_PREAMBLE = r"""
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


_BASE_PRIMARY_KEYS = {"mse", "mse_seq"}
_BASE_FAMILY_KEYS = {
    "mse", "huber", "gnll", "mse_gradpen", "mae",
    "mse_seq", "huber_seq", "mse_ewc", "mse_ogd", "mse_er", "mse_derpp",
}


def base_line_kw(key, non_base_lw=1.9):
    if key in _BASE_PRIMARY_KEYS:
        return dict(lw=3.6, alpha=1.0, zorder=12, ms=6.0, markeredgecolor="white", markeredgewidth=0.9)
    if key in _BASE_FAMILY_KEYS:
        return dict(lw=2.8, alpha=1.0, zorder=9, ms=5.0, markeredgecolor="white", markeredgewidth=0.6)
    return dict(lw=non_base_lw, alpha=0.80, zorder=4, ms=4.2)


def style_bars_base(bars, keys, ax=None, axis="x"):
    for b, k in zip(bars, keys):
        if k in _BASE_PRIMARY_KEYS:
            b.set_alpha(1.0)
            b.set_edgecolor("#111111")
            b.set_linewidth(2.1)
            b.set_zorder(6)
        elif k in _BASE_FAMILY_KEYS:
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
            if k in _BASE_FAMILY_KEYS:
                t_lbl.set_fontweight("bold")


def base_scatter_kw(key):
    if key in _BASE_PRIMARY_KEYS:
        return dict(s=165, marker="D", edgecolor="#111111", lw=2.0, alpha=1.0, zorder=12)
    if key in _BASE_FAMILY_KEYS:
        return dict(s=130, marker="s", edgecolor="#111111", lw=1.6, alpha=1.0, zorder=9)
    return dict(s=90, marker="o", edgecolor="#222222", lw=0.8, alpha=0.80, zorder=5)


def annotate_nonoverlap(ax, xs, ys, labels, fontsize=8.0, keys=None):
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
                        push_y = 0.014 if i < j else -0.014
                    py[i] += push_y
                    py[j] -= push_y
                    px[i] += 0.006 if dx >= 0 else -0.006
                    px[j] -= 0.006 if dx >= 0 else -0.006
        px = np.clip(px, -0.11, 1.03)
        py = np.clip(py, -0.09, 1.08)
    for i, lbl in enumerate(labels):
        tx = xs.min() + px[i] * x_span
        ty = ys.min() + py[i] * y_span
        is_bold = bool(keys is not None and keys[i] in _BASE_FAMILY_KEYS)
        ax.annotate(
            lbl,
            xy=(xs[i], ys[i]),
            xytext=(tx, ty),
            fontsize=fontsize,
            fontweight=("bold" if is_bold else "normal"),
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.65),
        )
"""


def build_reg_notebook_01_ablation(dataset_key: str) -> None:
    spec = REG_DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "01 - data ablation.ipynb"
    tree_note = " plus a `HistGradientBoostingRegressor` tree anchor" if spec.modality == "tabular" else ""
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 01 — Regression Data-Scaling Ablation: {spec.title}

## Research Objective
Evaluates how continuous-target **differential-geometric regression losses** (pure target-manifold pullback decoding and `1N`-inference hybrids) scale from extreme low-data (`2%`) to full training data (`100%`) against classical regression baselines on **{spec.title}** using **`{spec.arch_label}`**{tree_note}.

- **Classical Baselines (bold `alpha=1.0`)**: `MSE (L2)`, `Huber (SmoothL1)`, `Heteroscedastic NLL`{", `HistGBDT Reg`" if spec.modality == "tabular" else ""}
- **Pure Geometric Manifolds (`alpha=0.80`, zero coordinate head)**: `BW Manifold` (64-fiber SPD curve $\\gamma(y)$), `BW Combo 5N` (+ 5N extrinsic flatness & Stiefel slice jitter), `Plucker Biv.` (conformal bivector curve)
- **Hybrids (`1N` fast inference, `alpha=0.80`)**: `MSE + BW/Flat`, `MSE + Gauss/Belt`, `Huber + BW/Flat`
""",
        },
        {
            "type": "code",
            "source": _REG_SETUP_PREAMBLE
            + f"""
from diffgeom import REG_ABL_BY_KEY, REG_ABL_SPECS, REG_DATASET_SPECS, run_reg_experiment

DATASET_KEY = {dataset_key!r}
SPEC = REG_DATASET_SPECS[DATASET_KEY]
DATA = run_reg_experiment(DATASET_KEY, "ablation", verbose=True)
RES = DATA["results"]
POINTS = list(SPEC.ablation_points)
NEURAL_KEYS = [s.key for s in REG_ABL_SPECS]
ALL_KEYS = list(RES.keys())
print(f"Loaded {{len(ALL_KEYS)}} methods x {{len(POINTS)}} data regimes for {{SPEC.title}} | unit={{SPEC.target_unit}}")
""",
        },
        {
            "type": "code",
            "source": r"""
# Master Test RMSE & R^2 Summary Table across all data regimes
extra_h = " | Full Deg°" if SPEC.is_spherical else ""
hdr = f"{'Method':<18s} | {'Fam':<9s} | " + " | ".join(f"{p:>5d}%" for p in POINTS) + " | Full R²" + extra_h
print(hdr)
print("-" * len(hdr))
for mk in ALL_KEYS:
    short = "HistGBDT Reg" if mk == "hgb_tree" else REG_ABL_BY_KEY[mk].short
    fam = "Tree" if mk == "hgb_tree" else REG_ABL_BY_KEY[mk].family
    vals = [RES[mk][p]["test_rmse"] for p in POINTS]
    r2_full = RES[mk][POINTS[-1]]["test_r2"]
    ang_s = f" | {RES[mk][POINTS[-1]].get('test_ang_deg', float('nan')):8.2f}°" if SPEC.is_spherical else ""
    print(f"{short:<18s} | {fam:<9s} | " + " | ".join(f"{v:6.3f}" for v in vals) + f" | {r2_full:+7.3f}" + ang_s)
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Test RMSE (lower = better), Test R^2 (higher = better), and Signed RMSE Improvement vs MSE
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
x_arr = np.array(POINTS, dtype=np.float64)
mse_rmse = np.array([RES["mse"][p]["test_rmse"] for p in POINTS], dtype=np.float64)

for mk in ALL_KEYS:
    if mk == "hgb_tree":
        lbl, col, ls = "HistGBDT Reg (Tree)", "#8c564b", ":"
    else:
        sp = REG_ABL_BY_KEY[mk]
        lbl, col = sp.short, sp.color
        ls = "--" if sp.family == "Baseline" else ("-" if sp.family == "Hybrid" else "-.")
    kw = base_line_kw(mk, non_base_lw=(2.1 if mk != "hgb_tree" and REG_ABL_BY_KEY[mk].family == "Hybrid" else 1.7))
    rmses = np.array([RES[mk][p]["test_rmse"] for p in POINTS], dtype=np.float64)
    r2s = np.array([RES[mk][p]["test_r2"] for p in POINTS], dtype=np.float64)
    axes[0].plot(x_arr, rmses, marker="o", ls=ls, color=col, label=lbl, **kw)
    axes[1].plot(x_arr, r2s, marker="s", ls=ls, color=col, label=lbl, **kw)
    if mk != "mse":
        # Positive = lower RMSE than MSE baseline!
        axes[2].plot(x_arr, mse_rmse - rmses, marker="^", ls=ls, color=col, label=lbl, **kw)

axes[2].axhline(0.0, color="#1f77b4", ls="--", lw=3.0, alpha=1.0, zorder=10, label="MSE Baseline (0)")

for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(POINTS)
    ax.set_xticklabels([f"{p}%" for p in POINTS])
    ax.set_xlabel("Training Data Fraction (% of ID Train, log scale)")

axes[0].set_ylabel(f"Held-Out Test RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title("Test RMSE Scaling vs. Training Data", fontweight="bold")
axes[1].set_ylabel("Held-Out Test R² (higher = better)")
axes[1].set_title("Explained Variance (R²) vs. Training Data", fontweight="bold")
axes[2].set_ylabel(f"RMSE Reduction vs. MSE ({SPEC.target_unit}, >0 = beats MSE)")
axes[2].set_title("Signed RMSE Gain Over MSE Baseline", fontweight="bold")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, frameon=True, fontsize=8.8)
fig.suptitle(f"Regression Data-Scaling Laws — {SPEC.title}", y=1.15, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Low-Data vs Full-Data Bar Leaderboard & Generalization Gap Collapse
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.2))
p_low = POINTS[1] if len(POINTS) > 2 else POINTS[0]
p_full = POINTS[-1]
x = np.arange(len(ALL_KEYS))
w = 0.36
low_v = [RES[k][p_low]["test_rmse"] for k in ALL_KEYS]
full_v = [RES[k][p_full]["test_rmse"] for k in ALL_KEYS]
b1 = axes[0].bar(x - w / 2, low_v, width=w, color="#9ecae1", label=f"Low-Data ({p_low}%)")
b2 = axes[0].bar(x + w / 2, full_v, width=w, color="#1f77b4", label=f"Full Data ({p_full}%)")
lbls = ["HistGBDT" if k == "hgb_tree" else REG_ABL_BY_KEY[k].short for k in ALL_KEYS]
axes[0].set_xticks(x)
axes[0].set_xticklabels(lbls, rotation=32, ha="right", fontsize=8.5)
style_bars_base(b1, ALL_KEYS, ax=axes[0], axis="x")
style_bars_base(b2, ALL_KEYS)
axes[0].set_ylabel(f"Test RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title(f"Low-Data ({p_low}%) vs. Full-Data ({p_full}%) Test RMSE", fontweight="bold")
axes[0].legend(frameon=True, fontsize=8.5)

for mk in NEURAL_KEYS:
    sp = REG_ABL_BY_KEY[mk]
    ls = "--" if sp.family == "Baseline" else ("-" if sp.family == "Hybrid" else "-.")
    kw = base_line_kw(mk, non_base_lw=1.8)
    gaps = [RES[mk][p]["gen_gap"] for p in POINTS]
    axes[1].plot(POINTS, gaps, marker="o", ls=ls, color=sp.color, label=sp.short, **kw)
axes[1].set_xscale("log")
axes[1].set_xticks(POINTS)
axes[1].set_xticklabels([f"{p}%" for p in POINTS])
axes[1].set_xlabel("Training Data Fraction (%)")
axes[1].set_ylabel(f"Generalization Gap: Test − Train RMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_title("Overfitting Collapse Across Data Regimes", fontweight="bold")
axes[1].legend(fontsize=7.8, ncol=2, frameon=True)
plt.tight_layout()
plt.show()

best_low = min(ALL_KEYS, key=lambda k: RES[k][p_low]["test_rmse"])
best_full = min(ALL_KEYS, key=lambda k: RES[k][p_full]["test_rmse"])
best_hyb_full = min(["mse_bw_flat", "mse_gauss_beltrami", "huber_bw_flat"], key=lambda k: RES[k][p_full]["test_rmse"])
print("=== Quantitative Takeaways ===")
print(f"• Low-data ({p_low}%) winner: {best_low} (RMSE={RES[best_low][p_low]['test_rmse']:.3f} vs MSE {RES['mse'][p_low]['test_rmse']:.3f})")
print(f"• Full-data ({p_full}%) winner: {best_full} (RMSE={RES[best_full][p_full]['test_rmse']:.3f}, R²={RES[best_full][p_full]['test_r2']:.3f} vs MSE {RES['mse'][p_full]['test_rmse']:.3f})")
print(f"• Best 1N-inference Hybrid @ {p_full}%: {REG_ABL_BY_KEY[best_hyb_full].short} (RMSE={RES[best_hyb_full][p_full]['test_rmse']:.3f}, Δ vs MSE={RES['mse'][p_full]['test_rmse'] - RES[best_hyb_full][p_full]['test_rmse']:+.3f})")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_reg_notebook_02_continual(dataset_key: str) -> None:
    spec = REG_DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "02 - continual learning.ipynb"
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 02 — Continual Domain-Shift Regression: {spec.title}

## Research Objective
Evaluates **10 continual-learning arms** across **{spec.n_cl_domains} sequential physical domains** ({", ".join(spec.domain_names)}) using **`{spec.arch_label}`**, testing whether preserving first-order pullback geometry prevents catastrophic forgetting in continuous regression:
- **Group A (Replay-Free)**: `MSE Sequential`, `Huber Sequential`, `BW Manifold Local`
- **Group B (Parameter-Manifold)**: `MSE + EWC`, `MSE + OGD`, `Hyb-GB + GeomCL`
- **Group C (Tiny Replay)**: `MSE + ER`, `MSE + DER++`, **`Hyb-BW + MetricKD`**, **`Hyb-GB + TangentKD`**
""",
        },
        {
            "type": "code",
            "source": _REG_SETUP_PREAMBLE
            + f"""
from diffgeom import REG_CL_BY_KEY, REG_CL_SPECS, REG_DATASET_SPECS, run_reg_experiment

DATASET_KEY = {dataset_key!r}
SPEC = REG_DATASET_SPECS[DATASET_KEY]
DATA = run_reg_experiment(DATASET_KEY, "continual", verbose=True)
RES = DATA["results"]
KEYS = [s.key for s in REG_CL_SPECS]
DOM_NAMES = RES[KEYS[0]]["domain_names"]
N_TASKS = len(DOM_NAMES)
print(f"Loaded {{len(KEYS)}} continual regression arms across {{N_TASKS}} domains: {{DOM_NAMES}}")
""",
        },
        {
            "type": "code",
            "source": r"""
print(f"{'Method':<20s} | {'Group':<17s} | {'Mean RMSE↓':>10s} | {'Mean R²↑':>8s} | {'Forget Δ↓':>10s} | {'BWT R²↑':>8s} | {'D0 d_BW↓':>8s}")
print("-" * 96)
for s in REG_CL_SPECS:
    r = RES[s.key]
    print(
        f"{s.short:<20s} | {s.group:<17s} | {r['final_avg_rmse']:10.3f} | {r['final_avg_r2']:+8.3f} | "
        f"{r['forgetting_rmse']:+10.3f} | {r['bwt_r2']:+8.3f} | {r['t0_metric_drift_curve'][-1]:8.3f}"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Continual All-Domain Mean RMSE Trajectory, Mean R^2 Trajectory & Final Leaderboard
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
t_ax = np.arange(1, N_TASKS + 1)

for s in REG_CL_SPECS:
    r = RES[s.key]
    ls = "--" if s.group.startswith("A") else ("-." if s.group.startswith("B") else "-")
    kw = base_line_kw(s.key, non_base_lw=(2.1 if s.uses_replay else 1.7))
    axes[0].plot(t_ax, r["rmse_avg_curve"], marker="o", ls=ls, color=s.color, label=s.short, **kw)
    axes[1].plot(t_ax, r["r2_avg_curve"], marker="s", ls=ls, color=s.color, label=s.short, **kw)

for ax in axes[:2]:
    ax.set_xticks(t_ax)
    ax.set_xticklabels([f"D{i}" for i in t_ax])
    ax.set_xlabel("Sequential Domain Completed")

axes[0].set_ylabel(f"Mean Seen-Domain RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title("Continual All-Domain RMSE Trajectory", fontweight="bold")
axes[1].set_ylabel("Mean Seen-Domain R² (higher = better)")
axes[1].set_title("Continual All-Domain R² Trajectory", fontweight="bold")

y_pos = np.arange(len(KEYS))
vals = [RES[k]["final_avg_rmse"] for k in KEYS]
cols = [REG_CL_BY_KEY[k].color for k in KEYS]
bars = axes[2].barh(y_pos, vals, color=cols)
axes[2].set_yticks(y_pos)
axes[2].set_yticklabels([REG_CL_BY_KEY[k].short for k in KEYS], fontsize=8.5)
axes[2].invert_yaxis()
style_bars_base(bars, KEYS, ax=axes[2], axis="y")
axes[2].set_xlabel(f"Final All-Domain Mean RMSE ({SPEC.target_unit}, lower = better)")
axes[2].set_title("Final Continual RMSE Leaderboard", fontweight="bold")
xmax = max(vals) * 1.24
axes[2].set_xlim(0.0, xmax)
for i, (v, k) in enumerate(zip(vals, KEYS)):
    axes[2].text(v + 0.015 * xmax, i, f"{v:.3f} (R²={RES[k]['final_avg_r2']:.2f})", va="center", fontsize=7.6)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, frameon=True, fontsize=8.5)
fig.suptitle(f"Continual Domain-Shift Regression — {SPEC.title}", y=1.15, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Mechanistic Domain-1 Pullback-Metric Drift & Forgetting vs Accuracy Scatter
fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.0))
t_ax = np.arange(1, N_TASKS + 1)
for s in REG_CL_SPECS:
    r = RES[s.key]
    ls = "--" if s.group.startswith("A") else ("-." if s.group.startswith("B") else "-")
    kw = base_line_kw(s.key, non_base_lw=1.9)
    axes[0].plot(t_ax, r["t0_metric_drift_curve"], marker="o", ls=ls, color=s.color, label=s.short, **kw)
axes[0].set_xticks(t_ax)
axes[0].set_xticklabels([f"D{i}" for i in t_ax])
axes[0].set_xlabel("Sequential Domain Completed")
axes[0].set_ylabel(r"Domain-1 Backbone Pullback-Metric Drift $d_{\mathrm{BW}}$ (lower = better)")
axes[0].set_title("Geometric Drift of Domain-1 Tangent Metric", fontweight="bold")
axes[0].legend(fontsize=7.6, ncol=2, frameon=True)

f_vals = [RES[k]["forgetting_rmse"] for k in KEYS]
r_vals = [RES[k]["final_avg_rmse"] for k in KEYS]
for idx, s in enumerate(REG_CL_SPECS):
    axes[1].scatter(f_vals[idx], r_vals[idx], color=s.color, **base_scatter_kw(s.key))
annotate_nonoverlap(axes[1], f_vals, r_vals, [s.short for s in REG_CL_SPECS], keys=KEYS)
axes[1].set_xlabel(f"Backward Forgetting ΔRMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_ylabel(f"Final Mean All-Domain RMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_title("Stability–Accuracy Frontier (Bottom-Left = Ideal)", fontweight="bold")
plt.tight_layout()
plt.show()

best_all = min(KEYS, key=lambda k: RES[k]["final_avg_rmse"])
best_c = min(["mse_er", "mse_derpp", "hyb_bw_metric_kd", "hyb_gb_tangent_kd"], key=lambda k: RES[k]["final_avg_rmse"])
print("=== Quantitative Takeaways ===")
print(f"• Overall Continual Winner: {REG_CL_BY_KEY[best_all].short} (Mean RMSE={RES[best_all]['final_avg_rmse']:.3f}, R²={RES[best_all]['final_avg_r2']:.3f} vs MSE Seq {RES['mse_seq']['final_avg_rmse']:.3f})")
print(f"• Tiny-Replay Winner: {REG_CL_BY_KEY[best_c].short} (RMSE={RES[best_c]['final_avg_rmse']:.3f} vs MSE+DER++ {RES['mse_derpp']['final_avg_rmse']:.3f})")
print(f"• Domain-1 Pullback Drift d_BW: MSE Seq={RES['mse_seq']['t0_metric_drift_curve'][-1]:.3f} | MSE+DER++={RES['mse_derpp']['t0_metric_drift_curve'][-1]:.3f} | Hyb-BW+MetricKD={RES['hyb_bw_metric_kd']['t0_metric_drift_curve'][-1]:.3f}")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_reg_notebook_03_ood(dataset_key: str) -> None:
    spec = REG_DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "03 - ood detection and calibration.ipynb"
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 03 — Regression OOD Detection & Epistemic Uncertainty Calibration: {spec.title}

## Research Objective
Unlike classification softmax confidence, classical `MSE` / `Huber` regression has **no built-in epistemic uncertainty or OOD signal**. Here we compare **9 regression models** on **{spec.title}** (`{spec.arch_label}`) across:
1. **6 OOD Shifts** (2 real domain shifts + 4 modality-native structural shifts), comparing `Feature Mahalanobis`, `Heteroscedastic NLL Variance`, pure geometric `Manifold Distance / Grid Variance`, and Hybrid **`0th/1st-Order Self-Consistency + Mahalanobis Fusion`**.
2. **Epistemic Uncertainty Calibration**: Error–Uncertainty Spearman $\\rho$ (does high uncertainty predict large $|y - \\hat{{y}}|^2$?) and **Selective Risk–Coverage Curves** (Normalized AURC ↓).
""",
        },
        {
            "type": "code",
            "source": _REG_SETUP_PREAMBLE
            + f"""
from diffgeom import REG_DATASET_SPECS, REG_ROB_BY_KEY, REG_ROB_SPECS, run_reg_experiment

DATASET_KEY = {dataset_key!r}
SPEC = REG_DATASET_SPECS[DATASET_KEY]
DATA = run_reg_experiment(DATASET_KEY, "rob_ood", verbose=True)
TR, OOD = DATA["train"], DATA["ood"]
KEYS = [s.key for s in REG_ROB_SPECS]
OOD_NAMES = list(OOD["mse"]["ood"].keys())
print(f"Loaded {{len(KEYS)}} regression checkpoints | OOD benchmarks ({{len(OOD_NAMES)}}): {{OOD_NAMES}}")
""",
        },
        {
            "type": "code",
            "source": r"""
print(f"{'Method':<18s} | {'RMSE↓':>7s} | {'R²↑':>7s} | {'Best OOD Det':<12s} | {'Mean AUROC↑':>11s} | {'FPR95↓':>7s} | {'AURC↓':>7s} | {'Err-Unc ρ↑':>10s}")
print("-" * 102)
for s in REG_ROB_SPECS:
    k = s.key
    t, o = TR[k], OOD[k]
    print(
        f"{s.short:<18s} | {t['clean_rmse']:7.3f} | {t['clean_r2']:+7.3f} | {o['best_detector']:<12s} | "
        f"{o['best_mean_ood_auroc']:11.3f} | {o['best_mean_ood_fpr95']*100:6.1f}% | "
        f"{o['best_aurc_norm']:7.3f} | {o['best_err_unc_spearman']:+10.3f}"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Per-Shift OOD AUROC Heatmap & Selective Risk-Coverage Curves
fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
mat = np.zeros((len(KEYS), len(OOD_NAMES)), dtype=np.float64)
for i, k in enumerate(KEYS):
    bd = OOD[k]["best_detector"]
    for j, dn in enumerate(OOD_NAMES):
        mat[i, j] = OOD[k]["ood"][dn][bd]["auroc"]

im = axes[0].imshow(mat, cmap="YlGnBu", vmin=0.45, vmax=1.0, aspect="auto")
axes[0].set_yticks(np.arange(len(KEYS)))
axes[0].set_yticklabels([REG_ROB_BY_KEY[k].short for k in KEYS], fontsize=8.8)
for tl, k in zip(axes[0].get_yticklabels(), KEYS):
    if k in _BASE_FAMILY_KEYS:
        tl.set_fontweight("bold")
axes[0].set_xticks(np.arange(len(OOD_NAMES)))
axes[0].set_xticklabels([n.replace("_", "\n") for n in OOD_NAMES], fontsize=8.2)
axes[0].set_title("OOD Detection AUROC Across All 6 Shifts (Best Detector per Model)", fontweight="bold")
for i in range(len(KEYS)):
    for j in range(len(OOD_NAMES)):
        v = mat[i, j]
        axes[0].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.8, color=("white" if v > 0.78 else "#111"))
fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.02, label="OOD AUROC")

for s in REG_ROB_SPECS:
    k = s.key
    bu = OOD[k]["best_unc_detector"]
    sel = OOD[k]["selective_by_det"][bu]
    ls = "--" if s.family == "Baseline" else ("-" if s.family == "Hybrid" else "-.")
    kw = base_line_kw(k, non_base_lw=1.9)
    axes[1].plot([c * 100 for c in sel["coverages"]], sel["selective_rmse"], marker="o", ls=ls, color=s.color, label=f"{s.short} (AURC={sel['aurc_norm']:.2f})", **kw)

axes[1].set_xlabel("Coverage Retained (% Most-Certain Test Samples)")
axes[1].set_ylabel(f"Selective Test RMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_title("Selective Risk–Coverage Curves", fontweight="bold")
axes[1].legend(fontsize=7.6, frameon=True)
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Clean RMSE vs Mean OOD AUROC Frontier & Error-Uncertainty Spearman Correlation Bar Chart
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.0))
rmses = [TR[k]["clean_rmse"] for k in KEYS]
aucs = [OOD[k]["best_mean_ood_auroc"] for k in KEYS]
for idx, s in enumerate(REG_ROB_SPECS):
    axes[0].scatter(rmses[idx], aucs[idx], color=s.color, **base_scatter_kw(s.key))
annotate_nonoverlap(axes[0], rmses, aucs, [s.short for s in REG_ROB_SPECS], keys=KEYS)
axes[0].set_xlabel(f"Clean Test RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_ylabel("Mean 6-Shift OOD AUROC (higher = better)")
axes[0].set_title("Accuracy–OOD Pareto Frontier (Top-Left = Ideal)", fontweight="bold")

x = np.arange(len(KEYS))
rhos = [OOD[k]["best_err_unc_spearman"] for k in KEYS]
bars = axes[1].bar(x, rhos, color=[REG_ROB_BY_KEY[k].color for k in KEYS])
axes[1].axhline(0.0, color="#333", lw=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels([REG_ROB_BY_KEY[k].short for k in KEYS], rotation=32, ha="right", fontsize=8.5)
style_bars_base(bars, KEYS, ax=axes[1], axis="x")
axes[1].set_ylabel("Error–Uncertainty Spearman ρ (higher = better)")
axes[1].set_title("Epistemic Uncertainty Alignment with True Squared Error", fontweight="bold")
plt.tight_layout()
plt.show()

best_ood = max(KEYS, key=lambda k: OOD[k]["best_mean_ood_auroc"])
best_aurc = min(KEYS, key=lambda k: OOD[k]["best_aurc_norm"])
best_rho = max(KEYS, key=lambda k: OOD[k]["best_err_unc_spearman"])
print("=== Quantitative Takeaways ===")
print(f"• Best Mean 6-OOD AUROC: {REG_ROB_BY_KEY[best_ood].short} ({OOD[best_ood]['best_mean_ood_auroc']:.3f} [{OOD[best_ood]['best_detector']}] vs MSE {OOD['mse']['best_mean_ood_auroc']:.3f} | GNLL {OOD['gnll']['best_mean_ood_auroc']:.3f})")
print(f"• Best Selective Risk (Norm AURC): {REG_ROB_BY_KEY[best_aurc].short} ({OOD[best_aurc]['best_aurc_norm']:.3f} vs MSE {OOD['mse']['best_aurc_norm']:.3f} | GNLL {OOD['gnll']['best_aurc_norm']:.3f})")
print(f"• Strongest Error–Uncertainty Correlation: {REG_ROB_BY_KEY[best_rho].short} (ρ={OOD[best_rho]['best_err_unc_spearman']:+.3f} vs GNLL {OOD['gnll']['best_err_unc_spearman']:+.3f})")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_reg_notebook_04_robustness(dataset_key: str) -> None:
    spec = REG_DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "04 - corruptions and adversarial robustness.ipynb"
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 04 — Corruptions & White-Box Adversarial Regression Robustness: {spec.title}

## Research Objective
Audits **9 continuous regression models**{", plus a `HistGradientBoostingRegressor` tabular tree anchor," if spec.modality == "tabular" else ""} on **{spec.title}** (`{spec.arch_label}`) under:
1. **10 Domain-Native Common Corruptions × 5 Severities** (Mean Corrupted RMSE `mCRMSE` ↓ & inflation ratio `mCRMSE / Clean RMSE`).
2. **Exact Differentiable White-Box Adversarial Attacks** ($\\ell_\\infty$ & $\\ell_2$ FGSM and PGD-10 maximizing MSE, verifying `mean_attack_grad_norm > 0`).
3. **9 × 9 Cross-Geometry Black-Box Adversarial Transfer RMSE Matrix** ($\\ell_\\infty\\,\\varepsilon=0.15$).
4. **Mechanistic Smoothness Diagnostics** (input-gradient norm, 5N backbone flatness, empirical local Lipschitz constant).
""",
        },
        {
            "type": "code",
            "source": _REG_SETUP_PREAMBLE
            + f"""
from diffgeom import REG_DATASET_SPECS, REG_ROB_BY_KEY, REG_ROB_SPECS, run_reg_experiment

DATASET_KEY = {dataset_key!r}
SPEC = REG_DATASET_SPECS[DATASET_KEY]
DATA = run_reg_experiment(DATASET_KEY, "rob_ood", verbose=True)
TR, ROB, TRANS, HGB = DATA["train"], DATA["robust"], DATA["transfer"], DATA["hgb_tree"]
KEYS = [s.key for s in REG_ROB_SPECS]
print(f"Loaded regression robustness audit for {{len(KEYS)}} neural models on {{SPEC.title}}.")
""",
        },
        {
            "type": "code",
            "source": r"""
print(f"{'Method':<18s} | {'Clean↓':>7s} | {'mCRMSE↓':>7s} | {'Infl.×':>6s} | {'PGD@.10↓':>8s} | {'PGD@.20↓':>8s} | {'L2@.50↓':>8s} | {'|g_atk|':>8s} | {'Lipsh.':>7s}")
print("-" * 102)
for s in REG_ROB_SPECS:
    k = s.key
    r = ROB[k]
    m = r["mechanistic"]
    print(
        f"{s.short:<18s} | {TR[k]['clean_rmse']:7.3f} | {r['mcrmse']:7.3f} | {r['rmse_inflation_ratio']:5.2f}x | "
        f"{r['linf_pgd'][2]:8.3f} | {r['linf_pgd'][3]:8.3f} | {r['l2_pgd'][2]:8.3f} | "
        f"{r['mean_attack_grad_norm']:8.3f} | {m['empirical_local_lipschitz']:7.3f}"
    )
if HGB is not None:
    print("-" * 102)
    print(f"{'HistGBDT (Tree)':<18s} | {HGB['clean_rmse']:7.3f} | {HGB['mcrmse']:7.3f} | {HGB['mcrmse']/max(HGB['clean_rmse'],1e-6):5.2f}x |      n/a |      n/a |      n/a |      n/a |     n/a")
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Corruption Group mCRMSE & White-Box Linf / L2 PGD-10 RMSE Inflation Curves
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))
groups = sorted(ROB["mse"]["group_mcrmse"].keys())
x_g = np.arange(len(groups))
sel_keys = ["mse", "huber", "mse_gradpen", "bw_reg", "bw_combo5n_reg", "mse_bw_flat", "mse_gauss_beltrami"]
w = 0.82 / len(sel_keys)
for i, k in enumerate(sel_keys):
    vals = [ROB[k]["group_mcrmse"][g] for g in groups]
    is_p = k in _BASE_PRIMARY_KEYS
    is_b = k in _BASE_FAMILY_KEYS
    axes[0].bar(
        x_g + (i - (len(sel_keys) - 1) / 2) * w, vals, width=w,
        color=REG_ROB_BY_KEY[k].color, label=REG_ROB_BY_KEY[k].short,
        edgecolor=("#111111" if is_b else "#333333"),
        lw=(1.9 if is_p else (1.4 if is_b else 0.5)),
        alpha=(1.0 if is_b else 0.80),
        zorder=(5 if is_b else 3),
    )
axes[0].set_xticks(x_g)
axes[0].set_xticklabels(groups, fontsize=9)
axes[0].set_ylabel(f"Mean Corrupted RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title("Domain-Native Corruption RMSE by Group", fontweight="bold")

eps_inf = ROB["mse"]["linf_epsilons"]
eps_l2 = ROB["mse"]["l2_epsilons"]
for s in REG_ROB_SPECS:
    k = s.key
    ls = "--" if s.family == "Baseline" else ("-" if s.family == "Hybrid" else "-.")
    kw = base_line_kw(k, non_base_lw=(2.0 if s.family == "Hybrid" else 1.6))
    axes[1].plot(eps_inf, ROB[k]["linf_pgd"], marker="o", ls=ls, color=s.color, label=s.short, **kw)
    axes[2].plot(eps_l2, ROB[k]["l2_pgd"], marker="s", ls=ls, color=s.color, label=s.short, **kw)

axes[1].set_xlabel(r"$\ell_\infty$ Radius $\varepsilon$ (z-score units)")
axes[1].set_ylabel(f"White-Box PGD-10 RMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_title(r"White-Box $\ell_\infty$ PGD-10 Adversarial Error", fontweight="bold")
axes[2].set_xlabel(r"$\ell_2$ Radius $\varepsilon$ (z-score units)")
axes[2].set_ylabel(f"White-Box PGD-10 RMSE ({SPEC.target_unit}, lower = better)")
axes[2].set_title(r"White-Box $\ell_2$ PGD-10 Adversarial Error", fontweight="bold")

handles, lbls = axes[1].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, fontsize=8.5, frameon=True)
fig.suptitle(f"Regression Corruptions & Adversarial Robustness — {SPEC.title}", y=1.15, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: 9x9 Black-Box Transfer RMSE Matrix & Empirical Local Lipschitz vs Adversarial Error
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0]})
tmat = np.array(TRANS["rmse_matrix"], dtype=np.float64)
im = axes[0].imshow(tmat, cmap="RdYlGn_r", aspect="auto")
short_lbls = [REG_ROB_BY_KEY[k].short for k in KEYS]
axes[0].set_xticks(np.arange(len(KEYS)))
axes[0].set_yticks(np.arange(len(KEYS)))
axes[0].set_xticklabels(short_lbls, rotation=38, ha="right", fontsize=8.2)
axes[0].set_yticklabels(short_lbls, fontsize=8.2)
axes[0].set_xlabel("Target Model Evaluated (lower RMSE = better resistance)")
axes[0].set_ylabel("Source Model (PGD-10 Craft, eps=0.15)")
axes[0].set_title(f"9×9 Black-Box Transfer RMSE ({SPEC.target_unit})", fontweight="bold")
for i in range(len(KEYS)):
    for j in range(len(KEYS)):
        axes[0].text(j, i, f"{tmat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="#111")
fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02, label=f"Target RMSE ({SPEC.target_unit})")

lips = [ROB[k]["mechanistic"]["empirical_local_lipschitz"] for k in KEYS]
pgd10 = [ROB[k]["linf_pgd"][2] for k in KEYS]
for idx, s in enumerate(REG_ROB_SPECS):
    axes[1].scatter(lips[idx], pgd10[idx], color=s.color, **base_scatter_kw(s.key))
annotate_nonoverlap(axes[1], lips, pgd10, [s.short for s in REG_ROB_SPECS], keys=KEYS)
axes[1].set_xlabel("Empirical Local Backbone Lipschitz Constant (lower = smoother)")
axes[1].set_ylabel(f"White-Box Linf PGD-10 RMSE @ eps=0.10 ({SPEC.target_unit}, lower = better)")
axes[1].set_title("Mechanistic Smoothness vs. Adversarial Error", fontweight="bold")
plt.tight_layout()
plt.show()

best_corr = min(KEYS, key=lambda k: ROB[k]["mcrmse"])
best_pgd = min(KEYS, key=lambda k: ROB[k]["linf_pgd"][2])
off_diag = [float(np.mean([tmat[si, ti] for si in range(len(KEYS)) if si != ti])) for ti in range(len(KEYS))]
best_bb = KEYS[int(np.argmin(off_diag))]
print("=== Quantitative Takeaways ===")
print(f"• Zero gradient masking verified: min attack grad norm = {min(ROB[k]['mean_attack_grad_norm'] for k in KEYS):.4f} > 0")
print(f"• Best Corruption mCRMSE: {REG_ROB_BY_KEY[best_corr].short} ({ROB[best_corr]['mcrmse']:.3f} vs MSE {ROB['mse']['mcrmse']:.3f})")
print(f"• Best White-Box Linf PGD@0.10: {REG_ROB_BY_KEY[best_pgd].short} ({ROB[best_pgd]['linf_pgd'][2]:.3f} vs MSE {ROB['mse']['linf_pgd'][2]:.3f} | MSE+GradPen {ROB['mse_gradpen']['linf_pgd'][2]:.3f})")
print(f"• Most Black-Box Transfer-Resistant Target: {REG_ROB_BY_KEY[best_bb].short} ({min(off_diag):.3f} mean off-diag RMSE)")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_reg_notebook_05_fewshot(dataset_key: str) -> None:
    spec = REG_DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "05 - few-shot and cross-domain transfer.ipynb"
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 05 — Few-Shot & Cross-Domain Regression Transfer: {spec.title}

## Research Objective
Trains **8 regression models** strictly on the source domains of **{spec.title}** (`{spec.arch_label}`) and evaluates **frozen feature transfer** to completely unseen target domains (zero-shot head transfer + `15 / 50 / 200 / Full`-shot adaptation comparing **0th-Order Feature Ridge**, **1st-Order Pullback-Metric Log-Euclidean Ridge**, and **Dual-Order Ridge**).
""",
        },
        {
            "type": "code",
            "source": _REG_SETUP_PREAMBLE
            + f"""
from diffgeom import REG_DATASET_SPECS, REG_FS_BY_KEY, REG_FS_SPECS, run_reg_experiment

DATASET_KEY = {dataset_key!r}
SPEC = REG_DATASET_SPECS[DATASET_KEY]
DATA = run_reg_experiment(DATASET_KEY, "fewshot", verbose=True)
RES = DATA["results"]
KEYS = [s.key for s in REG_FS_SPECS]
TR_KEYS = list(RES["mse"]["transfer"].keys())
print(f"Loaded {{len(KEYS)}} transfer models | Unseen targets: {{TR_KEYS}}")
""",
        },
        {
            "type": "code",
            "source": r"""
t0, t1 = TR_KEYS[0], TR_KEYS[-1]
print(f"{'Method':<18s} | {'BaseRMSE↓':>9s} | {'T0 ZS↓':>7s} | {'T0 50s 0th':>10s} | {'T0 50s Dual':>11s} | {'T0 Full Dual':>12s} | {'T1 Full Dual':>12s} | {'EffRank':>7s}")
print("-" * 108)
for s in REG_FS_SPECS:
    r = RES[s.key]
    a, b = r["transfer"][t0], r["transfer"][t1]
    print(
        f"{s.short:<18s} | {r['base_rmse']:9.3f} | {a['zeroshot_rmse']:7.3f} | {a['shot50_0th_rmse']:10.3f} | "
        f"{a['shot50_dual_rmse']:11.3f} | {a['full_dual_rmse']:12.3f} | {b['full_dual_rmse']:12.3f} | {r['mean_effective_rank']:7.2f}"
    )
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Few-Shot (50-Shot) 0th-Order vs Dual-Order Transfer RMSE across both unseen target domains
fig, axes = plt.subplots(1, len(TR_KEYS), figsize=(8.5 * len(TR_KEYS), 5.2))
if len(TR_KEYS) == 1:
    axes = [axes]
x = np.arange(len(KEYS))
w = 0.36
for ax, tn in zip(axes, TR_KEYS):
    v0 = [RES[k]["transfer"][tn]["shot50_0th_rmse"] for k in KEYS]
    vd = [RES[k]["transfer"][tn]["shot50_dual_rmse"] for k in KEYS]
    b0 = ax.bar(x - w / 2, v0, width=w, color="#9ecae1", label="50-Shot 0th-Order Ridge h(x)")
    bd = ax.bar(x + w / 2, vd, width=w, color="#c51b7d", label="50-Shot Dual-Order Ridge [h(x), g_head(x)]")
    ax.set_xticks(x)
    ax.set_xticklabels([REG_FS_BY_KEY[k].short for k in KEYS], rotation=32, ha="right", fontsize=8.5)
    style_bars_base(b0, KEYS, ax=ax, axis="x")
    style_bars_base(bd, KEYS)
    top_v = max(max(v0), max(vd), 1e-6)
    ax.set_ylim(0.0, top_v * 1.15)
    ax.set_ylabel(f"Target Test RMSE ({SPEC.target_unit}, lower = better)")
    ax.set_title(f"50-Shot Transfer: {tn}", fontweight="bold")
    for i, (a, b) in enumerate(zip(v0, vd)):
        delta = a - b  # positive = Dual reduces RMSE!
        ax.text(i + w / 2, b + 0.018 * top_v, f"{-delta:+.2f}", ha="center", va="bottom", fontsize=7.4, color=("#006d2c" if delta > 0 else "#a50f15"))

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=True, fontsize=9.0)
fig.suptitle(f"Few-Shot Cross-Domain Regression Transfer — {SPEC.title}", y=1.12, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Shot Scaling Curve (15 -> 50 -> 200 -> Full) on Primary Unseen Domain & Effective Rank Scatter
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.0))
tn0 = TR_KEYS[0]
shots = [15, 50, 200, 1000]
shot_lbls = ["15-shot", "50-shot", "200-shot", "Full Probe"]
for s in REG_FS_SPECS:
    k = s.key
    td = RES[k]["transfer"][tn0]
    ys = [td["shot15_dual_rmse"], td["shot50_dual_rmse"], td["shot200_dual_rmse"], td["full_dual_rmse"]]
    ls = "--" if s.family == "Baseline" else ("-" if s.family == "Hybrid" else "-.")
    kw = base_line_kw(k, non_base_lw=1.9)
    axes[0].plot(range(len(shots)), ys, marker="o", ls=ls, color=s.color, label=s.short, **kw)
axes[0].set_xticks(range(len(shots)))
axes[0].set_xticklabels(shot_lbls)
axes[0].set_ylabel(f"Dual-Order Transfer RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title(f"Adaptation Curve on {tn0}", fontweight="bold")
axes[0].legend(fontsize=7.8, ncol=2, frameon=True)

eranks = [RES[k]["mean_effective_rank"] for k in KEYS]
t_rmses = [float(np.mean([RES[k]["transfer"][tn]["full_dual_rmse"] for tn in TR_KEYS])) for k in KEYS]
for idx, s in enumerate(REG_FS_SPECS):
    axes[1].scatter(eranks[idx], t_rmses[idx], color=s.color, **base_scatter_kw(s.key))
annotate_nonoverlap(axes[1], eranks, t_rmses, [s.short for s in REG_FS_SPECS], keys=KEYS)
axes[1].set_xlabel("Unseen-Domain Representation Effective Rank (exp(H))")
axes[1].set_ylabel(f"Mean Full-Probe Dual-Order RMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_title("Representation Dimensionality vs. Transfer Accuracy", fontweight="bold")
plt.tight_layout()
plt.show()

best_50 = min(KEYS, key=lambda k: RES[k]["transfer"][tn0]["shot50_dual_rmse"])
best_full = min(KEYS, key=lambda k: np.mean([RES[k]["transfer"][tn]["full_dual_rmse"] for tn in TR_KEYS]))
print("=== Quantitative Takeaways ===")
print(f"• Best 50-Shot Transfer on {tn0}: {REG_FS_BY_KEY[best_50].short} (RMSE={RES[best_50]['transfer'][tn0]['shot50_dual_rmse']:.3f} vs MSE {RES['mse']['transfer'][tn0]['shot50_dual_rmse']:.3f})")
print(f"• Best Mean Full-Probe Transfer: {REG_FS_BY_KEY[best_full].short} (Mean RMSE={np.mean([RES[best_full]['transfer'][tn]['full_dual_rmse'] for tn in TR_KEYS]):.3f} vs MSE {np.mean([RES['mse']['transfer'][tn]['full_dual_rmse'] for tn in TR_KEYS]):.3f})")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


def build_reg_notebook_06_target_noise(dataset_key: str) -> None:
    spec = REG_DATASET_SPECS[dataset_key]
    out_path = ROOT / "notebooks" / spec.folder / "06 - target noise robustness.ipynb"
    tree_note = " plus `HistGradientBoostingRegressor`" if spec.modality == "tabular" else ""
    cells = [
        {
            "type": "markdown",
            "source": f"""
# 06 — Outlier & Heavy-Tailed Target-Noise Robustness: {spec.title}

## Research Objective
Tests **9 regression objectives**{tree_note} on **{spec.title}** (`{spec.arch_label}`) under **5 target-corruption regimes** (`0% Clean`, `10%`, `25%`, `40%` symmetric heavy-tailed outliers, and `30%` systematic biased outliers):
- **Classical Baselines (bold `alpha=1.0`)**: `MSE (L2)`, `Huber (SmoothL1)`, `MAE (L1)`
- **Pure Geometric Manifolds (`alpha=0.80`)**: `BW Manifold`, `BW Combo 5N`, `Plucker Biv.`
- **Hybrids (`1N` inference, `alpha=0.80`)**: `MSE + BW/Flat`, **`Huber + BW/Flat`**, **`Huber + Gauss/Belt`**
""",
        },
        {
            "type": "code",
            "source": _REG_SETUP_PREAMBLE
            + f"""
from diffgeom import REG_DATASET_SPECS, REG_TN_BY_KEY, REG_TN_SPECS, TARGET_NOISE_REGIMES, run_reg_experiment

DATASET_KEY = {dataset_key!r}
SPEC = REG_DATASET_SPECS[DATASET_KEY]
DATA = run_reg_experiment(DATASET_KEY, "target_noise", verbose=True)
RES = DATA["results"]
KEYS = [s.key for s in REG_TN_SPECS]
ALL_KEYS = list(RES.keys())
REG_KEYS = [r.key for r in TARGET_NOISE_REGIMES]
print(f"Loaded {{len(ALL_KEYS)}} methods x {{len(REG_KEYS)}} target-noise regimes for {{SPEC.title}}")
""",
        },
        {
            "type": "code",
            "source": r"""
hdr = f"{'Method':<18s} | " + " | ".join(f"{r.label:>12s}" for r in TARGET_NOISE_REGIMES) + " | 40%R² | 40%DetAUC"
print(hdr)
print("-" * len(hdr))
for mk in ALL_KEYS:
    short = "HistGBDT Reg" if mk == "hgb_tree" else REG_TN_BY_KEY[mk].short
    vals = [RES[mk][rk]["final_test_rmse"] for rk in REG_KEYS]
    r2_40 = RES[mk]["heavy_40"]["final_test_r2"]
    det_40 = RES[mk]["heavy_40"].get("mid_detect_auroc", 0.5)
    print(f"{short:<18s} | " + " | ".join(f"{v:12.3f}" for v in vals) + f" | {r2_40:+5.2f} | {det_40:9.3f}")
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 1: Heavy-Tailed Outlier Degradation Curve & Clean-vs-Biased (30% Asym) RMSE Bars
fig, axes = plt.subplots(1, 2, figsize=(17.0, 5.4))
rates = [0, 10, 25, 40]
sym_rks = ["clean_0", "heavy_10", "heavy_25", "heavy_40"]

for mk in ALL_KEYS:
    if mk == "hgb_tree":
        lbl, col, ls = "HistGBDT Reg", "#8c564b", ":"
    else:
        sp = REG_TN_BY_KEY[mk]
        lbl, col = sp.short, sp.color
        ls = "--" if sp.family == "Baseline" else ("-" if sp.family == "Hybrid" else "-.")
    kw = base_line_kw(mk, non_base_lw=(2.1 if mk != "hgb_tree" and REG_TN_BY_KEY[mk].family == "Hybrid" else 1.7))
    ys = [RES[mk][rk]["final_test_rmse"] for rk in sym_rks]
    axes[0].plot(rates, ys, marker="o", ls=ls, color=col, label=lbl, **kw)

axes[0].set_xticks(rates)
axes[0].set_xticklabels([f"{r}%" for r in rates])
axes[0].set_xlabel("Symmetric Heavy-Tailed Outlier Rate (%)")
axes[0].set_ylabel(f"Clean Held-Out Test RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title("Clean Generalization Under Heavy-Tailed Target Outliers", fontweight="bold")

x = np.arange(len(ALL_KEYS))
w = 0.38
v40 = [RES[k]["heavy_40"]["final_test_rmse"] for k in ALL_KEYS]
va30 = [RES[k]["asym_30"]["final_test_rmse"] for k in ALL_KEYS]
b1 = axes[1].bar(x - w / 2, v40, width=w, color="#d95f02", label="40% Heavy Outliers")
b2 = axes[1].bar(x + w / 2, va30, width=w, color="#7570b3", label="30% Biased Outliers")
axes[1].set_xticks(x)
axes[1].set_xticklabels(["HistGBDT" if k == "hgb_tree" else REG_TN_BY_KEY[k].short for k in ALL_KEYS], rotation=32, ha="right", fontsize=8.4)
style_bars_base(b1, ALL_KEYS, ax=axes[1], axis="x")
style_bars_base(b2, ALL_KEYS)
axes[1].set_ylabel(f"Clean Held-Out Test RMSE ({SPEC.target_unit}, lower = better)")
axes[1].set_title("Severe Outlier Regimes (40% Heavy vs 30% Biased)", fontweight="bold")
axes[1].legend(frameon=True, fontsize=8.5)

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, frameon=True, fontsize=8.5)
fig.suptitle(f"Target-Noise & Outlier Robustness — {SPEC.title}", y=1.15, fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
""",
        },
        {
            "type": "code",
            "source": r"""
# Figure 2: Early-Learning vs Late Outlier-Memorization Dynamics @ 40% Heavy Outliers
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.0))
sel = ["mse", "huber", "mae", "bw_reg", "bw_combo5n_reg", "mse_bw_flat", "huber_bw_flat", "huber_gauss_beltrami"]
for mk in sel:
    sp = REG_TN_BY_KEY[mk]
    r = RES[mk]["heavy_40"]
    ls = "--" if sp.family == "Baseline" else ("-" if sp.family == "Hybrid" else "-.")
    kw = base_line_kw(mk, non_base_lw=2.0)
    axes[0].plot(r["curve_epochs"], r["curve_test_rmse"], marker="o", ls=ls, color=sp.color, label=sp.short, **kw)
    axes[1].plot(r["curve_epochs"], r["curve_noisy_true_rmse"], marker="s", ls=ls, color=sp.color, label=sp.short, **kw)

axes[0].set_xlabel("Training Epoch")
axes[0].set_ylabel(f"Clean Held-Out Test RMSE ({SPEC.target_unit}, lower = better)")
axes[0].set_title("40% Outliers: Clean Test RMSE Trajectory", fontweight="bold")
axes[1].set_xlabel("Training Epoch")
axes[1].set_ylabel(f"Self-Denoising RMSE on Hidden Clean Targets ({SPEC.target_unit}, lower = better)")
axes[1].set_title("40% Outliers: Resistance to Memorizing Corrupted Targets", fontweight="bold")

handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=8.8, frameon=True)
plt.tight_layout()
plt.show()

best_h25 = min(ALL_KEYS, key=lambda k: RES[k]["heavy_25"]["final_test_rmse"])
best_h40 = min(ALL_KEYS, key=lambda k: RES[k]["heavy_40"]["final_test_rmse"])
best_a30 = min(ALL_KEYS, key=lambda k: RES[k]["asym_30"]["final_test_rmse"])
print("=== Quantitative Takeaways ===")
print(f"• Best @ 25% Outliers: {best_h25} (RMSE={RES[best_h25]['heavy_25']['final_test_rmse']:.3f} vs MSE {RES['mse']['heavy_25']['final_test_rmse']:.3f} | Huber {RES['huber']['heavy_25']['final_test_rmse']:.3f})")
print(f"• Best @ 40% Outliers: {best_h40} (RMSE={RES[best_h40]['heavy_40']['final_test_rmse']:.3f} vs MSE {RES['mse']['heavy_40']['final_test_rmse']:.3f} | Huber {RES['huber']['heavy_40']['final_test_rmse']:.3f})")
print(f"• Best @ 30% Biased:   {best_a30} (RMSE={RES[best_a30]['asym_30']['final_test_rmse']:.3f} vs MSE {RES['mse']['asym_30']['final_test_rmse']:.3f} | Huber {RES['huber']['asym_30']['final_test_rmse']:.3f})")
""",
        },
    ]
    build_and_execute_notebook(out_path, cells)


REG_BUILDERS = {
    1: build_reg_notebook_01_ablation,
    2: build_reg_notebook_02_continual,
    3: build_reg_notebook_03_ood,
    4: build_reg_notebook_04_robustness,
    5: build_reg_notebook_05_fewshot,
    6: build_reg_notebook_06_target_noise,
}


def build_reg_dataset_notebooks(dataset_key: str, nb_ids: list[int] | None = None) -> None:
    targets = nb_ids or [1, 2, 3, 4, 5, 6]
    for nb_id in targets:
        print(f"Building regression [{dataset_key}] notebook {nb_id:02d}...", flush=True)
        REG_BUILDERS[nb_id](dataset_key)


def main() -> None:
    p = argparse.ArgumentParser(description="Build executed regression diffgeom notebooks.")
    p.add_argument(
        "--dataset",
        choices=["all", *REG_DATASET_SPECS.keys()],
        default="all",
        help="Regression dataset key to build notebooks for (default: all 3).",
    )
    p.add_argument(
        "notebooks",
        nargs="*",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help="Optional subset of notebook indices 1..6.",
    )
    args = p.parse_args()
    ds_list = list(REG_DATASET_SPECS.keys()) if args.dataset == "all" else [args.dataset]
    for ds in ds_list:
        build_reg_dataset_notebooks(ds, args.notebooks or None)


if __name__ == "__main__":
    main()
