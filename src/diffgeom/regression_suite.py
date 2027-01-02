"""Unified 6-experiment differential-geometry regression engine across imagery, time-series, and tabular modalities.

Mirrors the multimodal classification suite (Notebooks 01-06) for continuous scalar and spherical targets:
  - 01: Data-scaling ablation (RMSE, MAE, R^2, angular error, scaling elasticity)
  - 02: Continual domain-shift regression (EWC, OGD, ER, DER++, Pullback-Metric KD, Tangent-Plane KD)
  - 03: OOD detection & epistemic uncertainty calibration (Mahalanobis, Heteroscedastic NLL, 0th/1st-order Aux-Geom)
  - 04: Domain-native 10x5 corruptions, white-box FGSM/PGD adversarial regression & 9x9 black-box transfer
  - 05: Zero-shot & few-shot cross-domain regression transfer (0th-order vs 1st-order pullback vs Dual-Order Ridge)
  - 06: Heavy-tailed & asymmetric outlier target-noise robustness (MSE, Huber, MAE, Pure Geom, Huber+BW/Flat)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .continual import _append_orthonormal_basis
from .datasets_multimodal import (
    IMAGE_CORRUPTION_GROUPS,
    IMAGE_CORRUPTIONS,
    TABULAR_CORRUPTION_GROUPS,
    TABULAR_CORRUPTIONS,
    TS_CORRUPTION_GROUPS,
    TS_CORRUPTIONS,
    apply_modality_corruption,
    build_modality_synthetic_ood,
)
from .datasets_regression import REG_DATASET_SPECS, load_regression_dataset
from .fewshot import _sym2_log_vec
from .geometry import (
    _sym2_inv_sqrt_analytic,
    compute_beltrami_coeff,
    compute_bures_wasserstein_dist_sq,
    compute_bures_wasserstein_matched_dist_sq,
    compute_canonical_2frame,
    compute_grassmann_chordal_dist_sq,
    compute_pca_tangent_basis,
    compute_poincare_dist_sq,
    sample_stiefel_2frame,
)
from .models_multimodal import build_modality_model
from .robustness import compute_ood_metrics

# ---------------------------------------------------------------------------
# Regression Method & Noise-Regime Registries
# ---------------------------------------------------------------------------

REG_BW_FIBERS = 64        # 2*64 = 128 aux/pure output dims
REG_PLUCKER_DIM = 16      # C(16, 2) = 120 bivector dims
REG_GRASS_DIM = 16        # Gr(2, 16)
REG_BELT_FIBERS = 16      # 4*16 = 64 dims
REG_N_ANCHORS = 64        # continuous target-manifold anchor grid size


@dataclass(frozen=True)
class RegMethodSpec:
    key: str
    short: str
    family: str
    stencil: str
    color: str


REG_ABL_SPECS: tuple[RegMethodSpec, ...] = (
    RegMethodSpec("mse", "MSE (L2)", "Baseline", "1N", "#1f77b4"),
    RegMethodSpec("huber", "Huber (SmoothL1)", "Baseline", "1N", "#6baed6"),
    RegMethodSpec("gnll", "Heterosc. NLL", "Baseline", "1N", "#525252"),
    RegMethodSpec("bw_reg", "BW Manifold", "Pure Geom", "3N", "#e6550d"),
    RegMethodSpec("bw_combo5n_reg", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    RegMethodSpec("plucker_reg", "Plucker Biv.", "Pure Geom", "3N", "#17becf"),
    RegMethodSpec("mse_bw_flat", "MSE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    RegMethodSpec("mse_gauss_beltrami", "MSE + Gauss/Belt", "Hybrid", "3N", "#00a896"),
    RegMethodSpec("huber_bw_flat", "Huber + BW/Flat", "Hybrid", "5N", "#7a5195"),
)
REG_ABL_BY_KEY = {s.key: s for s in REG_ABL_SPECS}

REG_ROB_SPECS: tuple[RegMethodSpec, ...] = (
    RegMethodSpec("mse", "MSE (L2)", "Baseline", "1N", "#1f77b4"),
    RegMethodSpec("huber", "Huber (SmoothL1)", "Baseline", "1N", "#6baed6"),
    RegMethodSpec("gnll", "Heterosc. NLL", "Baseline", "1N", "#525252"),
    RegMethodSpec("mse_gradpen", "MSE + GradPen", "Baseline", "2N*", "#252525"),
    RegMethodSpec("bw_reg", "BW Manifold", "Pure Geom", "3N", "#e6550d"),
    RegMethodSpec("bw_combo5n_reg", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    RegMethodSpec("plucker_reg", "Plucker Biv.", "Pure Geom", "3N", "#17becf"),
    RegMethodSpec("mse_bw_flat", "MSE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    RegMethodSpec("mse_gauss_beltrami", "MSE + Gauss/Belt", "Hybrid", "3N", "#00a896"),
)
REG_ROB_BY_KEY = {s.key: s for s in REG_ROB_SPECS}

REG_FS_SPECS: tuple[RegMethodSpec, ...] = (
    RegMethodSpec("mse", "MSE (L2)", "Baseline", "1N", "#1f77b4"),
    RegMethodSpec("huber", "Huber (SmoothL1)", "Baseline", "1N", "#6baed6"),
    RegMethodSpec("gnll", "Heterosc. NLL", "Baseline", "1N", "#525252"),
    RegMethodSpec("mse_gradpen", "MSE + GradPen", "Baseline", "2N*", "#252525"),
    RegMethodSpec("bw_reg", "BW Manifold", "Pure Geom", "3N", "#e6550d"),
    RegMethodSpec("bw_combo5n_reg", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    RegMethodSpec("mse_bw_flat", "MSE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    RegMethodSpec("mse_gauss_beltrami", "MSE + Gauss/Belt", "Hybrid", "3N", "#00a896"),
)
REG_FS_BY_KEY = {s.key: s for s in REG_FS_SPECS}

REG_TN_SPECS: tuple[RegMethodSpec, ...] = (
    RegMethodSpec("mse", "MSE (L2)", "Baseline", "1N", "#1f77b4"),
    RegMethodSpec("huber", "Huber (SmoothL1)", "Baseline", "1N", "#6baed6"),
    RegMethodSpec("mae", "MAE (L1)", "Baseline", "1N", "#525252"),
    RegMethodSpec("bw_reg", "BW Manifold", "Pure Geom", "3N", "#e6550d"),
    RegMethodSpec("bw_combo5n_reg", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    RegMethodSpec("plucker_reg", "Plucker Biv.", "Pure Geom", "3N", "#17becf"),
    RegMethodSpec("mse_bw_flat", "MSE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    RegMethodSpec("huber_bw_flat", "Huber + BW/Flat", "Hybrid", "5N", "#7a5195"),
    RegMethodSpec("huber_gauss_beltrami", "Huber + Gauss/Belt", "Hybrid", "3N", "#00a896"),
)
REG_TN_BY_KEY = {s.key: s for s in REG_TN_SPECS}


@dataclass(frozen=True)
class RegCLMethodSpec:
    key: str
    short: str
    group: str
    uses_replay: bool
    stencil: str
    color: str


REG_CL_SPECS: tuple[RegCLMethodSpec, ...] = (
    RegCLMethodSpec("mse_seq", "MSE Sequential", "A: Replay-Free", False, "1N", "#1f77b4"),
    RegCLMethodSpec("huber_seq", "Huber Sequential", "A: Replay-Free", False, "1N", "#6baed6"),
    RegCLMethodSpec("bw_local", "BW Manifold Local", "A: Replay-Free", False, "3N", "#e6550d"),
    RegCLMethodSpec("mse_ewc", "MSE + EWC", "B: Param-Manifold", False, "1N", "#2ca02c"),
    RegCLMethodSpec("mse_ogd", "MSE + OGD", "B: Param-Manifold", False, "1N", "#74c476"),
    RegCLMethodSpec("hyb_gb_geom_cl", "Hyb-GB + GeomCL", "B: Param-Manifold", False, "3N", "#3182bd"),
    RegCLMethodSpec("mse_er", "MSE + ER", "C: Tiny Replay", True, "1N", "#ff7f0e"),
    RegCLMethodSpec("mse_derpp", "MSE + DER++", "C: Tiny Replay", True, "1N", "#8c564b"),
    RegCLMethodSpec("hyb_bw_metric_kd", "Hyb-BW + MetricKD", "C: Tiny Replay", True, "5N", "#c51b7d"),
    RegCLMethodSpec("hyb_gb_tangent_kd", "Hyb-GB + TangentKD", "C: Tiny Replay", True, "3N", "#00a896"),
)
REG_CL_BY_KEY = {s.key: s for s in REG_CL_SPECS}


@dataclass(frozen=True)
class TargetNoiseRegime:
    key: str
    label: str
    mode: str   # "clean" | "heavy" | "asym"
    rate: float


TARGET_NOISE_REGIMES: tuple[TargetNoiseRegime, ...] = (
    TargetNoiseRegime("clean_0", "0% Clean", "clean", 0.0),
    TargetNoiseRegime("heavy_10", "10% Outliers", "heavy", 0.10),
    TargetNoiseRegime("heavy_25", "25% Outliers", "heavy", 0.25),
    TargetNoiseRegime("heavy_40", "40% Outliers", "heavy", 0.40),
    TargetNoiseRegime("asym_30", "30% Biased", "asym", 0.30),
)
TARGET_NOISE_BY_KEY = {r.key: r for r in TARGET_NOISE_REGIMES}

# Per-architecture calibrated smoothness weights for regression
_REG_GRADPEN_LAMBDA: dict[str, float] = {
    "image_2dcnn": 1.00,
    "image_2dcnn_spatial": 1.00,
    "image_2dcnn_tiny": 1.00,
    "tabular_resnet_plr": 0.05,
    "tabular_resnet_plr_tiny": 0.05,
    "ts_patchtst": 0.15,
    "ts_patchtst_tiny": 0.15,
    "ts_1dcnn": 0.30,
    "ts_1dcnn_tiny": 0.30,
    "ts_1dcnn_long": 0.30,
    "ts_1dcnn_long_tiny": 0.30,
}
_REG_HYBRID_FLAT_WEIGHT: dict[str, float] = {
    "image_2dcnn": 0.03,
    "image_2dcnn_spatial": 0.03,
    "image_2dcnn_tiny": 0.03,
    "tabular_resnet_plr": 0.002,
    "tabular_resnet_plr_tiny": 0.002,
    "ts_patchtst": 0.015,
    "ts_patchtst_tiny": 0.015,
    "ts_1dcnn": 0.003,
    "ts_1dcnn_tiny": 0.003,
    "ts_1dcnn_long": 0.004,
    "ts_1dcnn_long_tiny": 0.004,
}
_REG_COMBO5N_FLAT_WEIGHT: dict[str, float] = {
    "image_2dcnn": 0.25,
    "image_2dcnn_spatial": 0.25,
    "image_2dcnn_tiny": 0.25,
    "tabular_resnet_plr": 0.05,
    "tabular_resnet_plr_tiny": 0.05,
    "ts_patchtst": 0.20,
    "ts_patchtst_tiny": 0.20,
    "ts_1dcnn": 0.06,
    "ts_1dcnn_tiny": 0.06,
    "ts_1dcnn_long": 0.08,
    "ts_1dcnn_long_tiny": 0.08,
}

REG_LINF_EPSILONS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.35)
REG_L2_EPSILONS: tuple[float, ...] = (0.0, 0.25, 0.50, 1.00, 2.00)


# ---------------------------------------------------------------------------
# Continuous Target-Manifold Geometry: SPD Curves, Plucker & Gauss-Map Grids
# ---------------------------------------------------------------------------


def _sym2_exp_analytic(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact C^infty matrix exponential of symmetric 2x2 matrices [[a, b], [b, c]] -> Sym^+_2."""
    m = 0.5 * (a + c)
    d = 0.5 * (a - c)
    r = torch.sqrt(d * d + b * b + 1e-12)
    em = torch.exp(torch.clamp(m, -4.0, 4.0))
    ch = torch.cosh(torch.clamp(r, 0.0, 4.0))
    sh_r = torch.sinh(torch.clamp(r, 0.0, 4.0)) / r
    g00 = em * (ch + d * sh_r)
    g01 = em * (b * sh_r)
    g11 = em * (ch - d * sh_r)
    row0 = torch.stack([g00, g01], dim=-1)
    row1 = torch.stack([g01, g11], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def _plucker_bivector_from_J(J: torch.Tensor) -> torch.Tensor:
    """Convert (..., D, 2) tangent frames into unit Plucker bivectors in Lambda^2(R^D)."""
    d_l = J.shape[-2]
    idx = torch.triu_indices(d_l, d_l, offset=1, device=J.device)
    i_idx, j_idx = idx[0], idx[1]
    biv = J[..., i_idx, 0] * J[..., j_idx, 1] - J[..., j_idx, 0] * J[..., i_idx, 1]
    return biv / torch.clamp(biv.norm(dim=-1, keepdim=True), min=1e-8)


def _s1_closed_bw_loop(
    u: torch.Tensor,
    harm: torch.Tensor,
    phase: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Exact C^infty, SO(2)-equivariant closed geodesic loop S^1 -> (Sym^+_2)^K with det G_k(theta) = 1.

    Uses exact Chebyshev trigonometric polynomials of u = (cos theta, sin theta) in S^1 so there is
    zero atan2 branch-cut discontinuity at 0 deg == 360 deg:
      G_k(theta) = cosh(alpha_k) I_2 + sinh(alpha_k) [[cos(m_k*theta + phi_k), sin(...)], [sin(...), -cos(...)]].
    """
    u_n = F.normalize(u, p=2, dim=-1)
    c1 = u_n[..., 0:1]
    s1 = u_n[..., 1:2]
    c2 = c1 * c1 - s1 * s1
    s2 = 2.0 * c1 * s1
    c3 = 4.0 * c1 * c1 * c1 - 3.0 * c1
    s3 = 3.0 * s1 - 4.0 * s1 * s1 * s1
    c_all = torch.cat([c1, c2, c3], dim=-1)
    s_all = torch.cat([s1, s2, s3], dim=-1)
    h_idx = (harm.to(device=u.device) - 1).long()
    cm = c_all[..., h_idx]
    sm = s_all[..., h_idx]
    cp = torch.cos(phase.to(device=u.device, dtype=u.dtype))
    sp = torch.sin(phase.to(device=u.device, dtype=u.dtype))
    c_tot = cm * cp - sm * sp
    s_tot = sm * cp + cm * sp
    ch = torch.cosh(alpha.to(device=u.device, dtype=u.dtype))
    sh = torch.sinh(alpha.to(device=u.device, dtype=u.dtype))
    g00 = ch + sh * c_tot
    g01 = sh * s_tot
    g11 = ch - sh * c_tot
    row0 = torch.stack([g00, g01], dim=-1)
    row1 = torch.stack([g01, g11], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def build_regression_manifold_anchors(
    target_dim: int,
    is_spherical: bool,
    n_anchors: int = REG_N_ANCHORS,
    dtype: torch.dtype = torch.float32,
    seed: int = 17,
) -> dict[str, torch.Tensor]:
    """Build smooth continuous target anchor grid U and injective SPD/Plucker/Grassmann/Beltrami manifold curves."""
    is_s1 = bool(is_spherical and target_dim == 2)
    if is_s1:
        # Exact 72-point uniform circle S^1 (every 5 deg) with SO(2)-equivariant closed SPD loop
        n_s1 = 72
        theta = torch.linspace(0.0, 2.0 * math.pi, n_s1 + 1, dtype=torch.float64)[:-1]
        anchors = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1).to(dtype=dtype)
        sigma_u = 0.24
    elif is_spherical and target_dim == 3:
        # Fibonacci lattice spanning upper SmallNORB camera hemisphere z in [sin(20 deg), sin(80 deg)]
        idx = torch.arange(n_anchors, dtype=torch.float64) + 0.5
        z_lo, z_hi = math.sin(math.radians(20.0)), math.sin(math.radians(80.0))
        z = z_lo + (z_hi - z_lo) * (idx / float(n_anchors))
        phi = 2.0 * math.pi * idx / ((1.0 + math.sqrt(5.0)) / 2.0)
        r_xy = torch.sqrt(torch.clamp(1.0 - z * z, min=1e-8))
        anchors = torch.stack([r_xy * torch.cos(phi), r_xy * torch.sin(phi), z], dim=-1).to(dtype=dtype)
        sigma_u = 0.30
    else:
        # Scalar (or Euclidean) standardized target grid covering [-3.2, 3.2]
        if target_dim == 1:
            anchors = torch.linspace(-3.2, 3.2, n_anchors, dtype=dtype).unsqueeze(-1)
            sigma_u = 0.22
        else:
            gen_u = torch.Generator().manual_seed(seed)
            anchors = torch.randn((n_anchors, target_dim), generator=gen_u, dtype=dtype) * 1.4
            sigma_u = 0.45

    gen = torch.Generator().manual_seed(seed)
    # 1) Bures-Wasserstein SPD curve: exact closed SO(2)-equivariant loop on S^1 or Fourier Sym^+_2 curve on R^d / S^2
    if is_s1:
        harm_list = [1] * 32 + [2] * 20 + [3] * (REG_BW_FIBERS - 52)
        s1_harm = torch.tensor(harm_list, dtype=torch.long)
        s1_phase = torch.linspace(0.0, 2.0 * math.pi, REG_BW_FIBERS + 1, dtype=dtype)[:-1]
        s1_alpha = torch.tensor([0.85 if m == 1 else (0.70 if m == 2 else 0.55) for m in harm_list], dtype=dtype)
        w_bw = torch.zeros((target_dim, 1), dtype=dtype)
        b_bw = torch.zeros((1,), dtype=dtype)

        def _u_to_bw(u: torch.Tensor) -> torch.Tensor:
            return _s1_closed_bw_loop(u, s1_harm, s1_phase, s1_alpha)
    else:
        s1_harm = torch.zeros((0,), dtype=torch.long)
        s1_phase = torch.zeros((0,), dtype=dtype)
        s1_alpha = torch.zeros((0,), dtype=dtype)
        n_freq_bw = (3 * REG_BW_FIBERS) // 2
        w_bw = torch.randn((target_dim, n_freq_bw), generator=gen, dtype=dtype) * 0.85
        b_bw = torch.rand((n_freq_bw,), generator=gen, dtype=dtype) * (2.0 * math.pi)

        def _u_to_bw(u: torch.Tensor) -> torch.Tensor:
            proj = u @ w_bw + b_bw  # (..., n_freq_bw)
            feat = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)  # (..., 3*K)
            abc = feat.reshape(*u.shape[:-1], REG_BW_FIBERS, 3) * 0.65
            return _sym2_exp_analytic(abc[..., 0], abc[..., 1], abc[..., 2])

    # 2) Plucker & Grassmann curve in Gr(2, D=16) via smooth Fourier 2-frames (automatically 2pi-periodic on S^1)
    w_gr = torch.randn((target_dim, REG_GRASS_DIM * 2), generator=gen, dtype=dtype) * (1.15 if is_s1 else 0.85)
    b_gr = torch.rand((REG_GRASS_DIM * 2,), generator=gen, dtype=dtype) * (2.0 * math.pi)

    def _u_to_frame2(u: torch.Tensor) -> torch.Tensor:
        proj = u @ w_gr + b_gr
        v1 = torch.cos(proj).reshape(*u.shape[:-1], REG_GRASS_DIM, 2)
        v2 = torch.sin(proj).reshape(*u.shape[:-1], REG_GRASS_DIM, 2)
        raw = v1 + 0.5 * v2
        # Gram-Schmidt orthonormalization into exact Gr(2, 16)
        e1 = raw[..., 0] / torch.clamp(raw[..., 0].norm(dim=-1, keepdim=True), min=1e-8)
        r2 = raw[..., 1] - (raw[..., 1] * e1).sum(dim=-1, keepdim=True) * e1
        e2 = r2 / torch.clamp(r2.norm(dim=-1, keepdim=True), min=1e-8)
        return torch.stack([e1, e2], dim=-1)

    # 3) Beltrami Poincare-disk curve (16 fibers in D; automatically 2pi-periodic on S^1)
    w_be = torch.randn((target_dim, REG_BELT_FIBERS), generator=gen, dtype=dtype) * (1.15 if is_s1 else 0.90)
    b_be = torch.rand((REG_BELT_FIBERS,), generator=gen, dtype=dtype) * (2.0 * math.pi)

    def _u_to_belt(u: torch.Tensor) -> torch.Tensor:
        proj = u @ w_be + b_be
        return 0.55 * torch.stack([torch.cos(proj), torch.sin(proj)], dim=-1)

    frames_a = _u_to_frame2(anchors)
    return {
        "anchors": anchors,
        "sigma_u": torch.tensor(sigma_u, dtype=dtype),
        "is_s1": torch.tensor(1 if is_s1 else 0, dtype=torch.long),
        "s1_harm": s1_harm,
        "s1_phase": s1_phase,
        "s1_alpha": s1_alpha,
        "bw_anchors": _u_to_bw(anchors),                 # (M, K, 2, 2)
        "grass_anchors": frames_a,                       # (M, 16, 2)
        "plucker_anchors": _plucker_bivector_from_J(frames_a),  # (M, 120)
        "belt_anchors": _u_to_belt(anchors),             # (M, 16, 2)
        "w_bw": w_bw,
        "b_bw": b_bw,
        "w_gr": w_gr,
        "b_gr": b_gr,
        "w_be": w_be,
        "b_be": b_be,
    }


def _targets_to_bw_spd(u: torch.Tensor, man: dict[str, torch.Tensor]) -> torch.Tensor:
    if int(man.get("is_s1", torch.tensor(0)).item()) == 1:
        return _s1_closed_bw_loop(u, man["s1_harm"], man["s1_phase"], man["s1_alpha"])
    proj = u @ man["w_bw"].to(u.device, u.dtype) + man["b_bw"].to(u.device, u.dtype)
    feat = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
    abc = feat.reshape(*u.shape[:-1], REG_BW_FIBERS, 3) * 0.65
    return _sym2_exp_analytic(abc[..., 0], abc[..., 1], abc[..., 2])


def _soft_target_dist(y_norm: torch.Tensor, man: dict[str, torch.Tensor]) -> torch.Tensor:
    anchors = man["anchors"].to(y_norm.device, y_norm.dtype)
    sig = float(man["sigma_u"].item())
    d2 = (y_norm.unsqueeze(1) - anchors.unsqueeze(0)).pow(2).sum(dim=-1)  # (N, M)
    return torch.softmax(-d2 / (2.0 * sig * sig), dim=-1)


# ---------------------------------------------------------------------------
# Helpers: Output Dimensions, Normalization, Metrics, Tree Anchor
# ---------------------------------------------------------------------------


def _reg_out_dim(method_key: str, target_dim: int) -> int:
    if method_key in ("mse", "huber", "mae", "mse_gradpen", "mse_seq", "huber_seq", "mse_ewc", "mse_ogd", "mse_er", "mse_derpp"):
        return target_dim
    if method_key == "gnll":
        return 2 * target_dim
    if method_key in ("bw_reg", "bw_combo5n_reg", "bw_local"):
        return 2 * REG_BW_FIBERS
    if method_key == "plucker_reg":
        return REG_PLUCKER_DIM
    if method_key in ("mse_bw_flat", "huber_bw_flat", "hyb_bw_metric_kd"):
        return target_dim + 2 * REG_BW_FIBERS
    if method_key in ("mse_gauss_beltrami", "huber_gauss_beltrami", "hyb_gb_geom_cl", "hyb_gb_tangent_kd"):
        return target_dim + REG_GRASS_DIM + 4 * REG_BELT_FIBERS
    raise ValueError(f"Unknown regression method_key: {method_key}")


def _backbone_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [p for n, p in model.named_parameters() if not n.startswith("head.")]


def _project_backbone_step_reg(model: torch.nn.Module, prev_bb: list[torch.Tensor], ogd_Q: torch.Tensor) -> None:
    with torch.no_grad():
        fps = _backbone_params(model)
        delta = torch.cat([(p.detach() - p0).reshape(-1) for p, p0 in zip(fps, prev_bb, strict=True)])
        delta_p = delta - ogd_Q @ (ogd_Q.T @ delta)
        off = 0
        for p, p0 in zip(fps, prev_bb, strict=True):
            nel = p.numel()
            p.copy_(p0 + delta_p[off : off + nel].reshape_as(p))
            off += nel


def _make_reg_frame_and_pca(X: torch.Tensor, need_pca: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    d0 = int(math.prod(X.shape[1:]))
    f2 = compute_canonical_2frame(X) * math.sqrt(float(d0))
    pca_b = compute_pca_tangent_basis(X, rank=min(32, d0)) if need_pca else None
    return f2, pca_b


def _extract_backbone_metric_fibers_reg(model: torch.nn.Module, X: torch.Tensor, frame_2d: torch.Tensor, h: float = 1e-3, batch_size: int = 256) -> torch.Tensor:
    qd = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *X.shape[1:])
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)[None, None]
    out = []
    for i in range(0, X.shape[0], batch_size):
        xb = X[i : i + batch_size]
        nb = xb.shape[0]
        H3 = model.features(torch.cat([xb, xb + h * qd[0], xb + h * qd[1]], dim=0)).reshape(3, nb, -1)
        kf = H3.shape[-1] // 2
        J = torch.stack([(H3[1, :, : 2 * kf] - H3[0, :, : 2 * kf]) / h, (H3[2, :, : 2 * kf] - H3[0, :, : 2 * kf]) / h], dim=-1)
        Jf = J.reshape(nb, kf, 2, 2)
        out.append(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2)
    return torch.cat(out, dim=0)


def _norm_y(y: torch.Tensor, y_mean: torch.Tensor, y_std: torch.Tensor) -> torch.Tensor:
    return (y - y_mean.to(y.device, y.dtype)) / y_std.to(y.device, y.dtype)


def _denorm_y(y_n: torch.Tensor, y_mean: torch.Tensor, y_std: torch.Tensor, is_spherical: bool) -> torch.Tensor:
    if is_spherical:
        return F.normalize(y_n, p=2, dim=-1)
    return y_n * y_std.to(y_n.device, y_n.dtype) + y_mean.to(y_n.device, y_n.dtype)


def compute_reg_metrics(
    y_pred_real: torch.Tensor,
    y_true_real: torch.Tensor,
    is_spherical: bool = False,
) -> dict[str, float]:
    """Compute RMSE, MAE, R^2, and (for S^2 spherical pose) geodesic angular error in degrees."""
    yp = y_pred_real.detach().cpu().to(torch.float64)
    yt = y_true_real.detach().cpu().to(torch.float64)
    if is_spherical:
        yp = F.normalize(yp, p=2, dim=-1)
        yt = F.normalize(yt, p=2, dim=-1)
    diff = yp - yt
    mse = float(diff.pow(2).mean().item())
    rmse = math.sqrt(max(mse, 0.0))
    mae = float(diff.abs().mean().item())
    ss_res = float(diff.pow(2).sum().item())
    ss_tot = float((yt - yt.mean(dim=0, keepdim=True)).pow(2).sum().item())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    out = {"rmse": rmse, "mae": mae, "r2": float(r2)}
    if is_spherical:
        cos_a = torch.clamp((yp * yt).sum(dim=-1), -1.0, 1.0)
        ang_deg = torch.rad2deg(torch.acos(cos_a))
        out["ang_err_deg"] = float(ang_deg.mean().item())
        out["ang_median_deg"] = float(ang_deg.median().item())
    return out


# ---------------------------------------------------------------------------
# Differentiable Prediction, Loss Dispatch & Native Uncertainty Extraction
# ---------------------------------------------------------------------------


def differentiable_reg_predict(
    method_key: str,
    model: torch.nn.Module,
    xb: torch.Tensor,
    frame_2d: torch.Tensor,
    man: dict[str, torch.Tensor],
    target_dim: int,
    is_spherical: bool,
    fd_step: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return differentiable normalized prediction ``y_hat_norm`` and optional native uncertainty scalar."""
    anchors = man["anchors"].to(xb.device, xb.dtype)
    if method_key in ("mse", "huber", "mae", "mse_gradpen", "mse_seq", "huber_seq", "mse_ewc", "mse_ogd", "mse_er", "mse_derpp"):
        z = model(xb)
        return (F.normalize(z, p=2, dim=-1) if is_spherical else z), None
    if method_key == "gnll":
        z = model(xb)
        mu = z[:, :target_dim]
        log_var = torch.clamp(z[:, target_dim:], -6.0, 4.0)
        var = torch.exp(log_var).mean(dim=-1)
        return (F.normalize(mu, p=2, dim=-1) if is_spherical else mu), var
    if method_key in ("mse_bw_flat", "huber_bw_flat", "mse_gauss_beltrami", "huber_gauss_beltrami", "hyb_bw_metric_kd", "hyb_gb_geom_cl", "hyb_gb_tangent_kd"):
        z = model(xb)[:, :target_dim]
        return (F.normalize(z, p=2, dim=-1) if is_spherical else z), None

    # Pure geometric 3N first-order pullback decoding (zero coordinate head!)
    qd = frame_2d.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *xb.shape[1:])
    nb = xb.shape[0]
    Z3 = model(torch.cat([xb, xb + fd_step * qd[0], xb + fd_step * qd[1]], dim=0)).reshape(3, nb, -1)
    J = torch.stack([(Z3[1] - Z3[0]) / fd_step, (Z3[2] - Z3[0]) / fd_step], dim=-1)
    eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)

    if method_key in ("bw_reg", "bw_combo5n_reg", "bw_local"):
        bw_a = man["bw_anchors"].to(xb.device, xb.dtype)
        Jf = J.reshape(nb, REG_BW_FIBERS, 2, 2)
        gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
        d2 = compute_bures_wasserstein_dist_sq(gf, bw_a) / float(REG_BW_FIBERS)  # (N, M)
        logits = -6.0 * d2
        probs = torch.softmax(logits, dim=-1)
        y_hat = probs @ anchors
        if is_spherical:
            y_hat = F.normalize(y_hat, p=2, dim=-1)
        pred_var = (probs * (anchors.unsqueeze(0) - y_hat.unsqueeze(1)).pow(2).sum(dim=-1)).sum(dim=-1)
        min_d2 = d2.min(dim=-1).values
        return y_hat, pred_var + 0.5 * min_d2

    if method_key == "plucker_reg":
        pl_a = man["plucker_anchors"].to(xb.device, xb.dtype)
        biv = _plucker_bivector_from_J(J)  # (N, 120)
        cos_sim = biv @ pl_a.T  # (N, M)
        d2 = torch.clamp(1.0 - cos_sim * cos_sim, min=0.0)
        logits = -18.0 * d2
        probs = torch.softmax(logits, dim=-1)
        y_hat = probs @ anchors
        if is_spherical:
            y_hat = F.normalize(y_hat, p=2, dim=-1)
        pred_var = (probs * (anchors.unsqueeze(0) - y_hat.unsqueeze(1)).pow(2).sum(dim=-1)).sum(dim=-1)
        min_d2 = d2.min(dim=-1).values
        return y_hat, pred_var + 0.5 * min_d2

    raise ValueError(f"Unknown differentiable_reg_predict method: {method_key}")


def _batched_reg_predict(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    man: dict[str, torch.Tensor],
    target_dim: int,
    is_spherical: bool,
    eval_bs: int = 512,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    preds, uncs = [], []
    with torch.no_grad():
        for i in range(0, X.shape[0], eval_bs):
            yp, un = differentiable_reg_predict(method_key, model, X[i : i + eval_bs], frame_2d, man, target_dim, is_spherical)
            preds.append(yp.cpu())
            if un is not None:
                uncs.append(un.cpu())
    return torch.cat(preds, dim=0), (torch.cat(uncs, dim=0) if uncs else None)


def _aux_geom_reg_uncertainty(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    man: dict[str, torch.Tensor],
    target_dim: int,
    is_spherical: bool,
    fd_step: float = 1e-3,
    eval_bs: int = 512,
) -> torch.Tensor | None:
    """0th-order vs 1st-order manifold self-consistency distance (higher = MORE OOD / MORE uncertain)."""
    if method_key not in ("mse_bw_flat", "huber_bw_flat", "mse_gauss_beltrami", "huber_gauss_beltrami"):
        return None
    qd = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *X.shape[1:])
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)
    bw_a = man["bw_anchors"].to(X.device, X.dtype)
    gr_a = man["grass_anchors"].to(X.device, X.dtype)
    be_a = man["belt_anchors"].to(X.device, X.dtype)
    anchors = man["anchors"].to(X.device, X.dtype)
    parts = []
    with torch.no_grad():
        for i in range(0, X.shape[0], eval_bs):
            xb = X[i : i + eval_bs]
            nb = xb.shape[0]
            Z3 = model(torch.cat([xb, xb + fd_step * qd[0], xb + fd_step * qd[1]], dim=0)).reshape(3, nb, -1)
            y_hat = Z3[0, :, :target_dim]
            if is_spherical:
                y_hat = F.normalize(y_hat, p=2, dim=-1)
            J_aux = torch.stack([(Z3[1, :, target_dim:] - Z3[0, :, target_dim:]) / fd_step, (Z3[2, :, target_dim:] - Z3[0, :, target_dim:]) / fd_step], dim=-1)
            if method_key in ("mse_bw_flat", "huber_bw_flat"):
                Jf = J_aux.reshape(nb, REG_BW_FIBERS, 2, 2)
                gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
                # Combine off-manifold distance + 0th/1st self-consistency distance d_BW(g_aux(x), G*(y_hat))
                g_hat = _targets_to_bw_spd(y_hat, man)
                d_self = compute_bures_wasserstein_matched_dist_sq(gf, g_hat) / float(REG_BW_FIBERS)
                d_min = compute_bures_wasserstein_dist_sq(gf, bw_a).min(dim=-1).values / float(REG_BW_FIBERS)
                parts.append((0.6 * d_self + 0.4 * d_min).cpu())
            else:
                J_g = J_aux[:, :REG_GRASS_DIM, :]
                J_b = J_aux[:, REG_GRASS_DIM:, :]
                gg = torch.einsum("nmi,nmj->nij", J_g, J_g) + 1e-6 * eye2[None]
                U_g = torch.einsum("nmi,nij->nmj", J_g, _sym2_inv_sqrt_analytic(gg, eps=1e-8))
                d_gr = compute_grassmann_chordal_dist_sq(U_g, gr_a)  # (N, M)
                J_bf = J_b.reshape(nb, REG_BELT_FIBERS, 4, 2)
                g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
                d_be = compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), be_a) / float(REG_BELT_FIBERS)
                # Weighted inconsistency with closest anchor to y_hat + min off-manifold distance
                nn_m = (y_hat.unsqueeze(1) - anchors.unsqueeze(0)).pow(2).sum(dim=-1).argmin(dim=-1)
                d_tot = d_gr + 0.15 * d_be
                d_self = d_tot.gather(1, nn_m.unsqueeze(1)).squeeze(1)
                d_min = d_tot.min(dim=-1).values
                parts.append((0.6 * d_self + 0.4 * d_min).cpu())
    return torch.cat(parts, dim=0)


def _compute_reg_loss(
    method_key: str,
    model: torch.nn.Module,
    xb: torch.Tensor,
    yb_norm: torch.Tensor,
    frame_2d: torch.Tensor,
    man: dict[str, torch.Tensor],
    pca_b: torch.Tensor | None,
    target_dim: int,
    is_spherical: bool,
    reg_gen: torch.Generator | None,
    arch: str = "tabular_resnet_plr",
) -> torch.Tensor:
    anchors = man["anchors"].to(xb.device, xb.dtype)
    q_soft = _soft_target_dist(yb_norm, man)  # (N, M)
    eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)

    if method_key in ("mse", "mse_seq", "mse_ewc", "mse_ogd", "mse_er", "mse_derpp"):
        return F.mse_loss(model(xb), yb_norm)

    if method_key in ("huber", "huber_seq"):
        return F.smooth_l1_loss(model(xb), yb_norm, beta=0.8)

    if method_key == "mae":
        return F.l1_loss(model(xb), yb_norm)

    if method_key == "gnll":
        z = model(xb)
        mu = z[:, :target_dim]
        log_var = torch.clamp(z[:, target_dim:], -6.0, 4.0)
        nll = 0.5 * (torch.exp(-log_var) * (yb_norm - mu).pow(2) + log_var).mean()
        return nll + 0.1 * F.mse_loss(mu, yb_norm)

    if method_key == "mse_gradpen":
        xr = xb.detach().clone().requires_grad_(True)
        yp = model(xr)
        l_mse = F.mse_loss(yp, yb_norm)
        # Input-Jacobian smoothness penalty via Rademacher probe (works cleanly for both d_y=1 and d_y=3)
        v = torch.randn_like(yp)
        gx = torch.autograd.grad((yp * v).sum(), xr, create_graph=True)[0]
        l_gp = gx.reshape(xb.shape[0], -1).pow(2).sum(dim=-1).mean() / float(target_dim)
        lam = _REG_GRADPEN_LAMBDA.get(arch, 0.15)
        return l_mse + lam * l_gp

    if method_key in ("bw_reg", "bw_local"):
        nb = xb.shape[0]
        qd = frame_2d.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *xb.shape[1:])
        h = 1e-3
        Z3 = model(torch.cat([xb, xb + h * qd[0], xb + h * qd[1]], dim=0)).reshape(3, nb, -1)
        J = torch.stack([(Z3[1] - Z3[0]) / h, (Z3[2] - Z3[0]) / h], dim=-1)
        Jf = J.reshape(nb, REG_BW_FIBERS, 2, 2)
        gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
        bw_a = man["bw_anchors"].to(xb.device, xb.dtype)
        d2 = compute_bures_wasserstein_dist_sq(gf, bw_a) / float(REG_BW_FIBERS)
        log_p = F.log_softmax(-6.0 * d2, dim=-1)
        l_kl = -(q_soft * log_p).sum(dim=-1).mean()
        probs = log_p.exp()
        y_hat = probs @ anchors
        if is_spherical:
            y_hat = F.normalize(y_hat, p=2, dim=-1)
        g_tgt = _targets_to_bw_spd(yb_norm, man)
        l_anc = compute_bures_wasserstein_matched_dist_sq(gf, g_tgt).mean() / float(REG_BW_FIBERS)
        return F.smooth_l1_loss(y_hat, yb_norm, beta=0.8) + 0.35 * l_kl + 0.15 * l_anc

    if method_key == "bw_combo5n_reg":
        nb = xb.shape[0]
        q_cur = sample_stiefel_2frame(frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=reg_gen)
        qd = q_cur.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *xb.shape[1:])
        h_f = 2e-2
        Z5 = model(torch.cat([xb, xb + h_f * qd[0], xb - h_f * qd[0], xb + h_f * qd[1], xb - h_f * qd[1]], dim=0)).reshape(5, nb, -1)
        z0, zp1, zm1, zp2, zm2 = Z5[0], Z5[1], Z5[2], Z5[3], Z5[4]
        J = torch.stack([(zp1 - zm1) / (2.0 * h_f), (zp2 - zm2) / (2.0 * h_f)], dim=-1)
        Jf = J.reshape(nb, REG_BW_FIBERS, 2, 2)
        gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
        bw_a = man["bw_anchors"].to(xb.device, xb.dtype)
        d2 = compute_bures_wasserstein_dist_sq(gf, bw_a) / float(REG_BW_FIBERS)
        log_p = F.log_softmax(-6.0 * d2, dim=-1)
        l_kl = -(q_soft * log_p).sum(dim=-1).mean()
        y_hat = log_p.exp() @ anchors
        if is_spherical:
            y_hat = F.normalize(y_hat, p=2, dim=-1)
        g_tgt = _targets_to_bw_spd(yb_norm, man)
        l_anc = compute_bures_wasserstein_matched_dist_sq(gf, g_tgt).mean() / float(REG_BW_FIBERS)
        h11 = (zp1 - 2.0 * z0 + zm1) / (h_f * h_f)
        h22 = (zp2 - 2.0 * z0 + zm2) / (h_f * h_f)
        l_flat = 0.5 * (h11.pow(2).mean() + h22.pow(2).mean())
        fw = _REG_COMBO5N_FLAT_WEIGHT.get(arch, 0.10)
        return F.smooth_l1_loss(y_hat, yb_norm, beta=0.8) + 0.35 * l_kl + 0.15 * l_anc + fw * l_flat

    if method_key == "plucker_reg":
        nb = xb.shape[0]
        qd = frame_2d.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *xb.shape[1:])
        h = 1e-3
        Z3 = model(torch.cat([xb, xb + h * qd[0], xb + h * qd[1]], dim=0)).reshape(3, nb, -1)
        J = torch.stack([(Z3[1] - Z3[0]) / h, (Z3[2] - Z3[0]) / h], dim=-1)
        biv = _plucker_bivector_from_J(J)
        pl_a = man["plucker_anchors"].to(xb.device, xb.dtype)
        cos_s = biv @ pl_a.T
        d2 = torch.clamp(1.0 - cos_s * cos_s, min=0.0)
        log_p = F.log_softmax(-18.0 * d2, dim=-1)
        l_kl = -(q_soft * log_p).sum(dim=-1).mean()
        y_hat = log_p.exp() @ anchors
        if is_spherical:
            y_hat = F.normalize(y_hat, p=2, dim=-1)
        gg = torch.einsum("nmi,nmj->nij", J, J) + 1e-6 * eye2[None]
        det_g = torch.clamp(gg[:, 0, 0] * gg[:, 1, 1] - gg[:, 0, 1] * gg[:, 1, 0], min=1e-8)
        return F.smooth_l1_loss(y_hat, yb_norm, beta=0.8) + 0.35 * l_kl + 0.002 * (torch.log(det_g) ** 2).mean()

    if method_key in ("mse_bw_flat", "huber_bw_flat", "hyb_bw_metric_kd"):
        nb = xb.shape[0]
        q_cur = sample_stiefel_2frame(frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=reg_gen)
        qd = q_cur.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *xb.shape[1:])
        h_f = 2e-2
        Z5 = model(torch.cat([xb, xb + h_f * qd[0], xb - h_f * qd[0], xb + h_f * qd[1], xb - h_f * qd[1]], dim=0)).reshape(5, nb, -1)
        z0, zp1, zm1, zp2, zm2 = Z5[0], Z5[1], Z5[2], Z5[3], Z5[4]
        yp = z0[:, :target_dim]
        l_main = F.smooth_l1_loss(yp, yb_norm, beta=0.8) if method_key == "huber_bw_flat" else F.mse_loss(yp, yb_norm)

        J_aux = torch.stack([(zp1[:, target_dim:] - zm1[:, target_dim:]) / (2.0 * h_f), (zp2[:, target_dim:] - zm2[:, target_dim:]) / (2.0 * h_f)], dim=-1)
        Jf = J_aux.reshape(nb, REG_BW_FIBERS, 2, 2)
        gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
        bw_a = man["bw_anchors"].to(xb.device, xb.dtype)
        d2 = compute_bures_wasserstein_dist_sq(gf, bw_a) / float(REG_BW_FIBERS)
        l_kl = -(q_soft * F.log_softmax(-6.0 * d2, dim=-1)).sum(dim=-1).mean()
        g_tgt = _targets_to_bw_spd(yb_norm, man)
        l_anc = compute_bures_wasserstein_matched_dist_sq(gf, g_tgt).mean() / float(REG_BW_FIBERS)
        h11 = (zp1[:, target_dim:] - 2.0 * z0[:, target_dim:] + zm1[:, target_dim:]) / (h_f * h_f)
        h22 = (zp2[:, target_dim:] - 2.0 * z0[:, target_dim:] + zm2[:, target_dim:]) / (h_f * h_f)
        l_flat = 0.5 * (h11.pow(2).mean() + h22.pow(2).mean())
        fw = _REG_HYBRID_FLAT_WEIGHT.get(arch, 0.01)
        return l_main + 0.12 * (l_kl + 0.5 * l_anc) + fw * l_flat

    if method_key in ("mse_gauss_beltrami", "huber_gauss_beltrami", "hyb_gb_geom_cl", "hyb_gb_tangent_kd"):
        nb = xb.shape[0]
        q_cur = sample_stiefel_2frame(frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=reg_gen)
        qd = q_cur.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *xb.shape[1:])
        h = 1e-3
        Z3 = model(torch.cat([xb, xb + h * qd[0], xb + h * qd[1]], dim=0)).reshape(3, nb, -1)
        yp = Z3[0, :, :target_dim]
        l_main = F.smooth_l1_loss(yp, yb_norm, beta=0.8) if method_key == "huber_gauss_beltrami" else F.mse_loss(yp, yb_norm)

        J_aux = torch.stack([(Z3[1, :, target_dim:] - Z3[0, :, target_dim:]) / h, (Z3[2, :, target_dim:] - Z3[0, :, target_dim:]) / h], dim=-1)
        J_g = J_aux[:, :REG_GRASS_DIM, :]
        J_b = J_aux[:, REG_GRASS_DIM:, :]
        gg = torch.einsum("nmi,nmj->nij", J_g, J_g) + 1e-6 * eye2[None]
        U_g = torch.einsum("nmi,nij->nmj", J_g, _sym2_inv_sqrt_analytic(gg, eps=1e-8))
        d2_gr = compute_grassmann_chordal_dist_sq(U_g, man["grass_anchors"].to(xb.device, xb.dtype))
        l_gr = -(q_soft * F.log_softmax(-10.0 * d2_gr, dim=-1)).sum(dim=-1).mean()
        J_bf = J_b.reshape(nb, REG_BELT_FIBERS, 4, 2)
        g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
        d2_be = compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), man["belt_anchors"].to(xb.device, xb.dtype)) / float(REG_BELT_FIBERS)
        l_be = -(q_soft * F.log_softmax(-4.0 * d2_be, dim=-1)).sum(dim=-1).mean()
        return l_main + 0.14 * (0.5 * l_gr + 0.5 * l_be)

    raise ValueError(f"Unknown regression loss method: {method_key}")


def _train_reg_model_epochs(
    method_key: str,
    arch: str,
    X_tr: torch.Tensor,
    y_tr_norm: torch.Tensor,
    frame_2d: torch.Tensor,
    man: dict[str, torch.Tensor],
    pca_b: torch.Tensor | None,
    target_dim: int,
    is_spherical: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = 7,
    eval_cb: Any = None,
    ckpt_epochs: set[int] | None = None,
) -> tuple[torch.nn.Module, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dim = _reg_out_dim(method_key, target_dim)
    model = build_modality_model(arch, tuple(X_tr.shape[1:]), out_dim=out_dim, seed=seed, dtype=X_tr.dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)
    bs_eff = min(batch_size, X_tr.shape[0])

    t0 = time.perf_counter()
    last_loss = float("nan")
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(X_tr.shape[0], generator=g_perm)
        ep_loss = 0.0
        nb = 0
        for i in range(0, X_tr.shape[0], bs_eff):
            idx_b = perm[i : i + bs_eff]
            xb, yb = X_tr[idx_b], y_tr_norm[idx_b]
            opt.zero_grad(set_to_none=True)
            loss = _compute_reg_loss(method_key, model, xb, yb, frame_2d, man, pca_b, target_dim, is_spherical, g_reg, arch=arch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        last_loss = ep_loss / max(nb, 1)
        if eval_cb is not None and ckpt_epochs is not None and ep in ckpt_epochs:
            model.eval()
            eval_cb(ep, model)
    return model, last_loss, time.perf_counter() - t0


def _fit_eval_hgb_regressor(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    seed: int = 7,
) -> tuple[Any, torch.Tensor]:
    from sklearn.ensemble import HistGradientBoostingRegressor

    reg = HistGradientBoostingRegressor(
        max_iter=180, max_depth=8, learning_rate=0.08, l2_regularization=1.0, random_state=seed
    )
    reg.fit(X_tr.cpu().numpy(), y_tr.cpu().numpy().reshape(-1))
    pred = reg.predict(X_te.cpu().numpy()).astype(np.float32).reshape(-1, 1)
    return reg, torch.from_numpy(pred)


def _fit_mahalanobis_reg(model: torch.nn.Module, X_tr: torch.Tensor, max_samples: int = 10000) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-distribution regularized precision matrix in backbone feature space (continuous-target OOD)."""
    model.eval()
    n_use = min(max_samples, X_tr.shape[0])
    hs = []
    with torch.no_grad():
        for i in range(0, n_use, 512):
            hs.append(model.features(X_tr[i : i + 512]).cpu().to(torch.float64))
    H = torch.cat(hs, dim=0)
    mu = H.mean(dim=0)
    Hc = H - mu
    cov = (Hc.T @ Hc) / max(H.shape[0] - 1, 1)
    d = cov.shape[0]
    cov = cov + (0.02 * float(torch.trace(cov).item()) / max(d, 1) + 1e-4) * torch.eye(d, dtype=torch.float64)
    prec = torch.linalg.pinv(cov)
    return mu, prec


def _mahalanobis_reg_id_score(model: torch.nn.Module, X: torch.Tensor, mu: torch.Tensor, prec: torch.Tensor) -> np.ndarray:
    """Negative Mahalanobis distance (higher = more ID, matching compute_ood_metrics convention)."""
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, X.shape[0], 512):
            h = model.features(X[i : i + 512]).cpu().to(torch.float64) - mu
            d2 = ((h @ prec) * h).sum(dim=-1)
            parts.append((-d2).numpy())
    return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# Experiment 1: Regression Data-Scaling Ablation
# ---------------------------------------------------------------------------


def build_nested_reg_subsets(n_total: int, points_pct: tuple[int, ...], seed: int = 42) -> dict[int, np.ndarray]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)
    return {int(p): perm[: max(32, min(n_total, round(n_total * float(p) / 100.0)))] for p in sorted(points_pct)}


def run_single_reg_ablation(
    dataset_key: str,
    method_key: str,
    point: int,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
    data_seed: int = 42,
) -> dict[str, Any]:
    spec = REG_DATASET_SPECS[dataset_key]
    X_tr_all, y_tr_all = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]

    subsets = build_nested_reg_subsets(X_tr_all.shape[0], spec.ablation_points, seed=data_seed)
    idx = torch.as_tensor(subsets[point], dtype=torch.long)
    X_sub, y_sub = X_tr_all[idx], y_tr_all[idx]

    if method_key == "hgb_tree":
        t0 = time.perf_counter()
        _, yp_te = _fit_eval_hgb_regressor(X_sub, y_sub, X_te, seed=seed)
        tm = compute_reg_metrics(yp_te, y_te, is_spherical=spec.is_spherical)
        return {
            "method": "hgb_tree",
            "point": int(point),
            "n_train": int(X_sub.shape[0]),
            "test_rmse": tm["rmse"],
            "test_mae": tm["mae"],
            "test_r2": tm["r2"],
            "train_rmse": float("nan"),
            "gen_gap": float("nan"),
            "train_time_s": time.perf_counter() - t0,
        }

    y_sub_n = _norm_y(y_sub, y_mean, y_std)
    base_ep = spec.epochs if epochs_override is None else int(epochs_override)
    bs_eff = min(spec.batch_size, X_sub.shape[0])
    steps_per_ep = math.ceil(X_sub.shape[0] / bs_eff)
    min_steps = 300 if epochs_override is None else 1
    epochs = max(base_ep, min(100, math.ceil(min_steps / max(steps_per_ep, 1))))

    need_pca = method_key in ("bw_combo5n_reg", "mse_bw_flat", "huber_bw_flat", "mse_gauss_beltrami", "huber_gauss_beltrami")
    frame_2d, pca_b = _make_reg_frame_and_pca(X_sub, need_pca=need_pca)
    man = build_regression_manifold_anchors(spec.target_dim, spec.is_spherical, dtype=X_sub.dtype)
    arch = spec.arch if arch_override is None else arch_override

    model, last_loss, dt = _train_reg_model_epochs(
        method_key, arch, X_sub, y_sub_n, frame_2d, man, pca_b,
        target_dim=spec.target_dim, is_spherical=spec.is_spherical,
        epochs=epochs, batch_size=spec.batch_size, lr=spec.lr, seed=seed,
    )
    model.eval()
    yp_te_n, _ = _batched_reg_predict(method_key, model, X_te, frame_2d, man, spec.target_dim, spec.is_spherical)
    yp_tr_n, _ = _batched_reg_predict(method_key, model, X_sub[: min(3000, X_sub.shape[0])], frame_2d, man, spec.target_dim, spec.is_spherical)
    tm = compute_reg_metrics(_denorm_y(yp_te_n, y_mean, y_std, spec.is_spherical), y_te, is_spherical=spec.is_spherical)
    trm = compute_reg_metrics(_denorm_y(yp_tr_n, y_mean, y_std, spec.is_spherical), y_sub[: min(3000, X_sub.shape[0])], is_spherical=spec.is_spherical)
    res = {
        "method": method_key,
        "point": int(point),
        "n_train": int(X_sub.shape[0]),
        "epochs": int(epochs),
        "test_rmse": tm["rmse"],
        "test_mae": tm["mae"],
        "test_r2": tm["r2"],
        "train_rmse": trm["rmse"],
        "gen_gap": float(tm["rmse"] - trm["rmse"]),
        "final_loss": float(last_loss),
        "train_time_s": float(dt),
    }
    if spec.is_spherical:
        res["test_ang_deg"] = tm["ang_err_deg"]
    return res


# ---------------------------------------------------------------------------
# Experiment 2: Continual Domain-Shift Regression
# ---------------------------------------------------------------------------


def run_single_reg_continual(
    dataset_key: str,
    method_key: str,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Sequential domain-shift regression across physical domains (categories, engine regimes, stoichiometries)."""
    spec = REG_DATASET_SPECS[dataset_key]
    domains = bundle["cl_domains"]
    n_tasks = len(domains)
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    epochs_per_task = spec.cl_epochs_per_task if epochs_override is None else int(epochs_override)
    arch = spec.arch if arch_override is None else arch_override

    # Canonical 2D frame strictly on Domain 0 (zero future-domain leakage!)
    need_pca = method_key in ("hyb_gb_geom_cl", "hyb_bw_metric_kd", "hyb_gb_tangent_kd")
    frame_2d, pca_b = _make_reg_frame_and_pca(domains[0]["X_train"], need_pca=need_pca)
    man = build_regression_manifold_anchors(spec.target_dim, spec.is_spherical, dtype=domains[0]["X_train"].dtype)

    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dim = _reg_out_dim(method_key, spec.target_dim)
    model = build_modality_model(arch, tuple(domains[0]["X_train"].shape[1:]), out_dim=out_dim, seed=seed, dtype=domains[0]["X_train"].dtype)

    X_t0_probe = domains[0]["X_test"][: min(400, domains[0]["X_test"].shape[0])]
    ref_h0: torch.Tensor | None = None
    ref_g0: torch.Tensor | None = None

    rmse_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    r2_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    t0_cos_curve: list[float] = []
    t0_dbw_curve: list[float] = []

    ewc_anchor: list[torch.Tensor] | None = None
    ewc_fim: list[torch.Tensor] | None = None
    ogd_basis: torch.Tensor | None = None
    buf_x: list[torch.Tensor] = []
    buf_y: list[torch.Tensor] = []
    buf_pred: list[torch.Tensor] = []
    buf_geom: list[torch.Tensor] = []
    replay_per_domain = 90  # ~1.5-2.5% tiny exemplar buffer per domain

    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)
    eye2 = torch.eye(2, dtype=domains[0]["X_train"].dtype)
    t_start = time.perf_counter()

    for t in range(n_tasks):
        Xt = domains[t]["X_train"]
        yt_n = _norm_y(domains[t]["y_train"], y_mean, y_std)
        opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs_per_task, 1))
        bs_eff = min(spec.batch_size, Xt.shape[0])

        Xb_cat = torch.cat(buf_x, dim=0) if buf_x else None
        yb_cat = torch.cat(buf_y, dim=0) if buf_y else None
        pb_cat = torch.cat(buf_pred, dim=0) if buf_pred else None
        gb_cat = torch.cat(buf_geom, dim=0) if buf_geom else None

        for _ep in range(epochs_per_task):
            model.train()
            perm = torch.randperm(Xt.shape[0], generator=g_perm)
            for i in range(0, Xt.shape[0], bs_eff):
                xb, yb = Xt[perm[i : i + bs_eff]], yt_n[perm[i : i + bs_eff]]
                prev_bb = [p.detach().clone() for p in _backbone_params(model)] if ogd_basis is not None else None
                opt.zero_grad(set_to_none=True)

                loss = _compute_reg_loss(
                    method_key, model, xb, yb, frame_2d, man, pca_b,
                    spec.target_dim, spec.is_spherical, g_reg, arch=arch,
                )

                # Replay + Distillation (Group C)
                if Xb_cat is not None and yb_cat is not None and method_key in ("mse_er", "mse_derpp", "hyb_bw_metric_kd", "hyb_gb_tangent_kd"):
                    rb_i = torch.randint(0, Xb_cat.shape[0], (min(128, Xb_cat.shape[0]),), generator=g_perm)
                    xr, yr = Xb_cat[rb_i], yb_cat[rb_i]
                    zr = model(xr)[:, : spec.target_dim]
                    if spec.is_spherical:
                        zr = F.normalize(zr, p=2, dim=-1)
                    loss = loss + 0.6 * F.mse_loss(zr, yr)
                    if pb_cat is not None and method_key in ("mse_derpp", "hyb_bw_metric_kd", "hyb_gb_tangent_kd"):
                        loss = loss + 0.35 * F.mse_loss(zr, pb_cat[rb_i])
                    if gb_cat is not None and method_key == "hyb_bw_metric_kd":
                        g_cur = _extract_backbone_metric_fibers_reg(model, xr, frame_2d)
                        loss = loss + compute_bures_wasserstein_matched_dist_sq(g_cur, gb_cat[rb_i]).mean() / float(g_cur.shape[1])
                    elif gb_cat is not None and method_key == "hyb_gb_tangent_kd":
                        qd_c = frame_2d.to(dtype=xr.dtype).T.reshape(2, *xr.shape[1:])
                        H3 = model.features(torch.cat([xr, xr + 1e-3 * qd_c[0], xr + 1e-3 * qd_c[1]], dim=0)).reshape(3, xr.shape[0], -1)
                        Jb = torch.stack([(H3[1] - H3[0]) / 1e-3, (H3[2] - H3[0]) / 1e-3], dim=-1)
                        gb = torch.einsum("nmi,nmj->nij", Jb, Jb) + 1e-6 * eye2[None]
                        U_c = torch.einsum("nmi,nij->nmj", Jb, _sym2_inv_sqrt_analytic(gb, eps=1e-8))
                        ov = torch.einsum("nmi,nmj->nij", U_c, gb_cat[rb_i])
                        loss = loss + 0.5 * (2.0 - ov.pow(2).sum(dim=(-1, -2))).clamp(min=0.0).mean()

                if ewc_anchor is not None and ewc_fim is not None:
                    ewc_p = sum((f * (p - p0).pow(2)).sum() for p, p0, f in zip(_backbone_params(model), ewc_anchor, ewc_fim, strict=True))
                    loss = loss + 200.0 * ewc_p

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                if ogd_basis is not None and prev_bb is not None:
                    _project_backbone_step_reg(model, prev_bb, ogd_basis)
            sched.step()

        model.eval()
        for tau in range(t + 1):
            yp_n, _ = _batched_reg_predict(method_key, model, domains[tau]["X_test"], frame_2d, man, spec.target_dim, spec.is_spherical)
            tm = compute_reg_metrics(_denorm_y(yp_n, y_mean, y_std, spec.is_spherical), domains[tau]["y_test"], is_spherical=spec.is_spherical)
            rmse_mat[t, tau] = tm["rmse"]
            r2_mat[t, tau] = tm["r2"]

        with torch.no_grad():
            h0 = F.normalize(model.features(X_t0_probe), p=2, dim=-1).cpu()
            g0 = _extract_backbone_metric_fibers_reg(model, X_t0_probe, frame_2d).cpu()
            if ref_h0 is None:
                ref_h0, ref_g0 = h0, g0
            assert ref_g0 is not None
            t0_cos_curve.append(float((h0 * ref_h0).sum(dim=-1).mean().item()))
            t0_dbw_curve.append(float(torch.sqrt(compute_bures_wasserstein_matched_dist_sq(g0, ref_g0).clamp(min=0.0)).mean().item()))

        # Update EWC / OGD / Replay buffers for future tasks
        if t < n_tasks - 1:
            if method_key in ("mse_ewc", "hyb_gb_geom_cl"):
                n_f = min(400, Xt.shape[0])
                fim_cur = [torch.zeros_like(p) for p in _backbone_params(model)]
                for j in range(0, n_f, 64):
                    model.zero_grad(set_to_none=True)
                    xb_f, yb_f = Xt[j : j + 64], yt_n[j : j + 64]
                    zf = model(xb_f)[:, : spec.target_dim]
                    if spec.is_spherical:
                        zf = F.normalize(zf, p=2, dim=-1)
                    F.mse_loss(zf, yb_f).backward()
                    for acc_f, p in zip(fim_cur, _backbone_params(model), strict=True):
                        if p.grad is not None:
                            acc_f.add_(p.grad.detach().pow(2) * (xb_f.shape[0] / float(n_f)))
                ewc_anchor = [p.detach().clone() for p in _backbone_params(model)]
                ewc_fim = fim_cur if ewc_fim is None else [a + b for a, b in zip(ewc_fim, fim_cur, strict=True)]

            if method_key in ("mse_ogd", "hyb_gb_geom_cl"):
                vecs = []
                for j in range(min(12, Xt.shape[0])):
                    model.zero_grad(set_to_none=True)
                    xj = Xt[j : j + 1]
                    model(xj)[0, : spec.target_dim].sum().backward()
                    g_vec = torch.cat([
                        p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel())
                        for p in _backbone_params(model)
                    ])
                    vecs.append(g_vec)
                ogd_basis = _append_orthonormal_basis(ogd_basis, vecs)[:, : min(64, 12 * (t + 1))]

            if method_key in ("mse_er", "mse_derpp", "hyb_bw_metric_kd", "hyb_gb_tangent_kd"):
                rng_b = np.random.RandomState(seed + 37 * t)
                pick = torch.as_tensor(rng_b.choice(Xt.shape[0], size=min(replay_per_domain, Xt.shape[0]), replace=False), dtype=torch.long)
                xb_s, yb_s = Xt[pick], yt_n[pick]
                buf_x.append(xb_s)
                buf_y.append(yb_s)
                with torch.no_grad():
                    zp = model(xb_s)[:, : spec.target_dim]
                    if spec.is_spherical:
                        zp = F.normalize(zp, p=2, dim=-1)
                    buf_pred.append(zp.detach().cpu())
                    if method_key == "hyb_bw_metric_kd":
                        buf_geom.append(_extract_backbone_metric_fibers_reg(model, xb_s, frame_2d).detach().cpu())
                    elif method_key == "hyb_gb_tangent_kd":
                        qd = frame_2d.to(dtype=xb_s.dtype).T.reshape(2, *xb_s.shape[1:])
                        H3 = model.features(torch.cat([xb_s, xb_s + 1e-3 * qd[0], xb_s + 1e-3 * qd[1]], dim=0)).reshape(3, xb_s.shape[0], -1)
                        Jb = torch.stack([(H3[1] - H3[0]) / 1e-3, (H3[2] - H3[0]) / 1e-3], dim=-1)
                        gb = torch.einsum("nmi,nmj->nij", Jb, Jb) + 1e-6 * eye2[None]
                        Ub = torch.einsum("nmi,nij->nmj", Jb, _sym2_inv_sqrt_analytic(gb, eps=1e-8))
                        buf_geom.append(Ub.detach().cpu())

    # Summary: lower final RMSE = better; positive forgetting = RMSE INCREASE on earlier domains (lower = better)
    final_avg_rmse = float(np.mean(rmse_mat[-1, :]))
    final_avg_r2 = float(np.mean(r2_mat[-1, :]))
    forgetting_rmse = float(np.mean([rmse_mat[-1, tau] - float(np.min(rmse_mat[tau:, tau])) for tau in range(n_tasks - 1)])) if n_tasks > 1 else 0.0
    bwt_r2 = float(np.mean([r2_mat[-1, tau] - r2_mat[tau, tau] for tau in range(n_tasks - 1)])) if n_tasks > 1 else 0.0

    return {
        "method": method_key,
        "domain_names": [d["name"] for d in domains],
        "rmse_matrix": rmse_mat.tolist(),
        "r2_matrix": r2_mat.tolist(),
        "rmse_avg_curve": [float(np.mean(rmse_mat[i, : i + 1])) for i in range(n_tasks)],
        "r2_avg_curve": [float(np.mean(r2_mat[i, : i + 1])) for i in range(n_tasks)],
        "final_avg_rmse": final_avg_rmse,
        "final_avg_r2": final_avg_r2,
        "forgetting_rmse": forgetting_rmse,
        "bwt_r2": bwt_r2,
        "t0_feat_cos_curve": t0_cos_curve,
        "t0_metric_drift_curve": t0_dbw_curve,
        "train_time_s": time.perf_counter() - t_start,
    }


# ---------------------------------------------------------------------------
# Experiments 3 & 4: Shared Checkpoints + OOD/Uncertainty + Corruptions/Adv/Transfer
# ---------------------------------------------------------------------------


def run_whitebox_reg_attack(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    y_true_real: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    frame_2d: torch.Tensor,
    man: dict[str, torch.Tensor],
    target_dim: int,
    is_spherical: bool,
    norm: str,
    eps: float,
    steps: int = 10,
    batch_size: int = 128,
) -> tuple[float, float, torch.Tensor]:
    """Differentiable white-box FGSM/PGD maximizing regression MSE directly in standardized feature space."""
    if eps <= 0.0:
        yp_n, _ = _batched_reg_predict(method_key, model, X, frame_2d, man, target_dim, is_spherical)
        tm = compute_reg_metrics(_denorm_y(yp_n, y_mean, y_std, is_spherical), y_true_real, is_spherical=is_spherical)
        return tm["rmse"], 0.0, X.clone()

    y_true_n = _norm_y(y_true_real, y_mean, y_std)
    step_sz = eps if steps == 1 else (2.5 * eps / float(steps))
    adv_parts, grad_norms, pred_parts = [], [], []
    model.eval()
    for i in range(0, X.shape[0], batch_size):
        xb = X[i : i + batch_size].detach()
        yb = y_true_n[i : i + batch_size]
        delta = torch.zeros_like(xb)
        for st in range(steps):
            delta.requires_grad_(True)
            yp, _ = differentiable_reg_predict(method_key, model, xb + delta, frame_2d, man, target_dim, is_spherical)
            loss = F.mse_loss(yp, yb)
            g = torch.autograd.grad(loss, delta)[0]
            if st == 0:
                grad_norms.append(float(g.reshape(g.shape[0], -1).norm(dim=-1).mean().item()))
            with torch.no_grad():
                if norm == "linf":
                    delta = torch.clamp(delta + step_sz * g.sign(), -eps, eps)
                else:
                    gf = g.reshape(g.shape[0], -1)
                    gn = torch.clamp(gf.norm(dim=-1, keepdim=True), min=1e-12)
                    delta = delta + step_sz * (gf / gn).reshape_as(delta)
                    df = delta.reshape(delta.shape[0], -1)
                    dn = torch.clamp(df.norm(dim=-1, keepdim=True), min=1e-12)
                    delta = (df * torch.clamp(eps / dn, max=1.0)).reshape_as(delta)
            delta = delta.detach()
        xa = (xb + delta).detach()
        adv_parts.append(xa.cpu())
        with torch.no_grad():
            yp_a, _ = differentiable_reg_predict(method_key, model, xa, frame_2d, man, target_dim, is_spherical)
            pred_parts.append(yp_a.cpu())
    yp_all = _denorm_y(torch.cat(pred_parts, dim=0), y_mean, y_std, is_spherical)
    tm = compute_reg_metrics(yp_all, y_true_real, is_spherical=is_spherical)
    return tm["rmse"], float(np.mean(grad_norms)), torch.cat(adv_parts, dim=0)


def _selective_risk_coverage_reg(sq_err: np.ndarray, unc_score: np.ndarray) -> dict[str, Any]:
    """Evaluate RMSE at 20..100% coverage sorted by increasing uncertainty (lower AURC & positive Spearman = better)."""
    order = np.argsort(unc_score)
    se_ord = sq_err[order]
    n = len(se_ord)
    covs = [0.2, 0.4, 0.6, 0.8, 1.0]
    rmses = [math.sqrt(float(np.mean(se_ord[: max(1, round(c * n))]))) for c in covs]
    # Continuous AURC normalized by full-coverage RMSE (lower = better selective uncertainty!)
    full_rmse = max(rmses[-1], 1e-8)
    grid = np.linspace(0.1, 1.0, 20)
    r_grid = [math.sqrt(float(np.mean(se_ord[: max(1, round(c * n))]))) / full_rmse for c in grid]
    aurc_norm = float(np.trapezoid(r_grid, grid) / 0.9)
    rho = float(spearmanr(unc_score, sq_err).statistic) if (np.std(unc_score) > 1e-12 and np.std(sq_err) > 1e-12) else 0.0
    if math.isnan(rho):
        rho = 0.0
    return {"coverages": covs, "selective_rmse": rmses, "aurc_norm": aurc_norm, "err_unc_spearman": rho}


def run_single_reg_rob_ood(
    dataset_key: str,
    method_key: str,
    bundle: dict[str, Any],
    ckpt_path: Path,
    adv_save_path: Path | None = None,
    arch_override: str | None = None,
    epochs_override: int | None = None,
    n_adv: int = 800,
    n_corr: int = 1600,
    pgd_steps: int = 10,
    seed: int = 7,
    data_seed: int = 42,
) -> dict[str, Any]:
    """Train/save 1 regression checkpoint and audit OOD, epistemic uncertainty, corruptions & adversarial attacks."""
    spec = REG_DATASET_SPECS[dataset_key]
    X_tr, y_tr = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    y_tr_n = _norm_y(y_tr, y_mean, y_std)

    need_pca = method_key in ("bw_combo5n_reg", "mse_bw_flat", "huber_bw_flat", "mse_gauss_beltrami", "huber_gauss_beltrami")
    frame_2d, pca_b = _make_reg_frame_and_pca(X_tr, need_pca=need_pca)
    man = build_regression_manifold_anchors(spec.target_dim, spec.is_spherical, dtype=X_tr.dtype)
    arch = spec.arch if arch_override is None else arch_override
    epochs = spec.epochs if epochs_override is None else int(epochs_override)

    model, last_loss, dt = _train_reg_model_epochs(
        method_key, arch, X_tr, y_tr_n, frame_2d, man, pca_b,
        target_dim=spec.target_dim, is_spherical=spec.is_spherical,
        epochs=epochs, batch_size=spec.batch_size, lr=spec.lr, seed=seed,
    )
    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"state_dict": model.state_dict(), "out_dim": _reg_out_dim(method_key, spec.target_dim), "arch": arch}, tmp_pt)
    os.replace(tmp_pt, ckpt_path)

    # 1. Clean test predictions + epistemic uncertainty & OOD detection (zero-leakage 20%/80% calibration split)
    yp_id_n, unc_native_id = _batched_reg_predict(method_key, model, X_te, frame_2d, man, spec.target_dim, spec.is_spherical)
    yp_id_real = _denorm_y(yp_id_n, y_mean, y_std, spec.is_spherical)
    clean_m = compute_reg_metrics(yp_id_real, y_te, is_spherical=spec.is_spherical)
    aux_unc_id = _aux_geom_reg_uncertainty(method_key, model, X_te, frame_2d, man, spec.target_dim, spec.is_spherical)

    mu_m, prec_m = _fit_mahalanobis_reg(model, X_tr)
    maha_id = _mahalanobis_reg_id_score(model, X_te, mu_m, prec_m)  # higher = ID

    rng = np.random.RandomState(data_seed)
    perm = rng.permutation(X_te.shape[0])
    n_cal = max(1, X_te.shape[0] // 5)
    cal_i, eval_i = perm[:n_cal], perm[n_cal:]

    def _build_id_scores(maha_s: np.ndarray, unc_nat: torch.Tensor | None, aux_u: torch.Tensor | None, ref: dict[str, tuple[float, float]] | None = None) -> dict[str, np.ndarray]:
        # Convention: higher score = MORE ID (negate uncertainty!)
        out: dict[str, np.ndarray] = {"mahalanobis": maha_s}
        if unc_nat is not None:
            out["pred_unc"] = -unc_nat.numpy().astype(np.float64)
        if aux_u is not None:
            out["aux_geom"] = -aux_u.numpy().astype(np.float64)
        if ref is not None:
            zm = (maha_s - ref["maha"][0]) / ref["maha"][1]
            if "aux_geom" in out and "aux" in ref:
                za = (out["aux_geom"] - ref["aux"][0]) / ref["aux"][1]
                out["hybrid_fuse"] = 0.5 * zm + 0.5 * za
            elif "pred_unc" in out and "pred" in ref:
                zp = (out["pred_unc"] - ref["pred"][0]) / ref["pred"][1]
                out["hybrid_fuse"] = 0.5 * zm + 0.5 * zp
        return out

    ref_stats = {"maha": (float(maha_id[cal_i].mean()), float(maha_id[cal_i].std() + 1e-6))}
    if aux_unc_id is not None:
        au_c = -aux_unc_id.numpy()[cal_i]
        ref_stats["aux"] = (float(au_c.mean()), float(au_c.std() + 1e-6))
    if unc_native_id is not None:
        un_c = -unc_native_id.numpy()[cal_i]
        ref_stats["pred"] = (float(un_c.mean()), float(un_c.std() + 1e-6))

    id_eval_sc = _build_id_scores(
        maha_id[eval_i],
        unc_native_id[torch.as_tensor(eval_i)] if unc_native_id is not None else None,
        aux_unc_id[torch.as_tensor(eval_i)] if aux_unc_id is not None else None,
        ref=ref_stats,
    )

    # Selective Risk-Coverage & Error-Uncertainty Spearman across available uncertainty estimators
    sq_err_eval = (yp_id_real[torch.as_tensor(eval_i)] - y_te[torch.as_tensor(eval_i)]).pow(2).mean(dim=-1).numpy()
    sel_by_det = {d: _selective_risk_coverage_reg(sq_err_eval, -sc) for d, sc in id_eval_sc.items()}
    best_unc_det = min(sel_by_det.keys(), key=lambda d: sel_by_det[d]["aurc_norm"])

    ood_sets = {
        **bundle["ood_real"],
        **build_modality_synthetic_ood(X_te, modality=spec.modality, n_per_set=min(2000, X_te.shape[0]), seed=data_seed),
    }
    ood_res: dict[str, dict[str, dict[str, float]]] = {}
    for ds_name, X_o in ood_sets.items():
        _, unc_o = _batched_reg_predict(method_key, model, X_o, frame_2d, man, spec.target_dim, spec.is_spherical)
        aux_o = _aux_geom_reg_uncertainty(method_key, model, X_o, frame_2d, man, spec.target_dim, spec.is_spherical)
        mh_o = _mahalanobis_reg_id_score(model, X_o, mu_m, prec_m)
        o_sc = _build_id_scores(mh_o, unc_o, aux_o, ref=ref_stats)
        ood_res[ds_name] = {d: compute_ood_metrics(id_eval_sc[d], o_sc[d]) for d in id_eval_sc}

    det_names = list(id_eval_sc.keys())
    mean_auc = {d: float(np.mean([ood_res[ds][d]["auroc"] for ds in ood_res])) for d in det_names}
    mean_fpr = {d: float(np.mean([ood_res[ds][d]["fpr95"] for ds in ood_res])) for d in det_names}
    best_det = max(det_names, key=lambda d: mean_auc[d])

    # 2. White-box Linf & L2 FGSM / PGD-10 + saved eps=0.15 PGD examples for 9x9 transfer
    rng_s = np.random.RandomState(data_seed + 5)
    idx_a = torch.as_tensor(rng_s.choice(X_te.shape[0], size=min(n_adv, X_te.shape[0]), replace=False), dtype=torch.long)
    idx_c = torch.as_tensor(rng_s.choice(X_te.shape[0], size=min(n_corr, X_te.shape[0]), replace=False), dtype=torch.long)
    X_a, y_a = X_te[idx_a], y_te[idx_a]
    X_c, y_c = X_te[idx_c], y_te[idx_c]

    linf_fgsm, linf_pgd, g_norms = [], [], []
    for eps in REG_LINF_EPSILONS:
        rf, gf, _ = run_whitebox_reg_attack(method_key, model, X_a, y_a, y_mean, y_std, frame_2d, man, spec.target_dim, spec.is_spherical, "linf", eps, steps=1)
        rp, gp, _ = run_whitebox_reg_attack(method_key, model, X_a, y_a, y_mean, y_std, frame_2d, man, spec.target_dim, spec.is_spherical, "linf", eps, steps=pgd_steps)
        linf_fgsm.append(rf)
        linf_pgd.append(rp)
        if eps > 0:
            g_norms.append(gp if gp > 0 else gf)
    if adv_save_path is not None:
        _, _, xa_tr = run_whitebox_reg_attack(method_key, model, X_a, y_a, y_mean, y_std, frame_2d, man, spec.target_dim, spec.is_spherical, "linf", 0.15, steps=pgd_steps)
        adv_save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_a = adv_save_path.with_suffix(".pt.tmp")
        torch.save({"X_adv": xa_tr, "y": y_a.cpu()}, tmp_a)
        os.replace(tmp_a, adv_save_path)

    l2_fgsm, l2_pgd = [], []
    for eps in REG_L2_EPSILONS:
        rf, _, _ = run_whitebox_reg_attack(method_key, model, X_a, y_a, y_mean, y_std, frame_2d, man, spec.target_dim, spec.is_spherical, "l2", eps, steps=1)
        rp, _, _ = run_whitebox_reg_attack(method_key, model, X_a, y_a, y_mean, y_std, frame_2d, man, spec.target_dim, spec.is_spherical, "l2", eps, steps=pgd_steps)
        l2_fgsm.append(rf)
        l2_pgd.append(rp)

    # 3. Domain-native 10 x 5 Common Corruptions (RMSE & R^2)
    if spec.modality == "tabular":
        corr_names, corr_groups = TABULAR_CORRUPTIONS, TABULAR_CORRUPTION_GROUPS
    elif spec.modality == "imagery":
        corr_names, corr_groups = IMAGE_CORRUPTIONS, IMAGE_CORRUPTION_GROUPS
    else:
        corr_names, corr_groups = TS_CORRUPTIONS, TS_CORRUPTION_GROUPS

    yp_cl_n, _ = _batched_reg_predict(method_key, model, X_c, frame_2d, man, spec.target_dim, spec.is_spherical)
    clean_c_rmse = compute_reg_metrics(_denorm_y(yp_cl_n, y_mean, y_std, spec.is_spherical), y_c, is_spherical=spec.is_spherical)["rmse"]
    corruptions: dict[str, list[float]] = {}
    for cn in corr_names:
        s_rmses = []
        for sev in range(1, 6):
            X_p = apply_modality_corruption(X_c, spec.modality, cn, severity=sev, seed=data_seed)
            yp_p, _ = _batched_reg_predict(method_key, model, X_p, frame_2d, man, spec.target_dim, spec.is_spherical)
            s_rmses.append(compute_reg_metrics(_denorm_y(yp_p, y_mean, y_std, spec.is_spherical), y_c, is_spherical=spec.is_spherical)["rmse"])
        corruptions[cn] = s_rmses
    mcrmse = float(np.mean([v for vals in corruptions.values() for v in vals]))
    grp_mcrmse = {
        g: float(np.mean([v for cn, vals in corruptions.items() if corr_groups[cn] == g for v in vals]))
        for g in sorted(set(corr_groups.values()))
    }

    # 4. Mechanistic smoothness (input pred-grad norm, 5N backbone flatness, local Lipschitz)
    X_pr = X_te[: min(400, X_te.shape[0])]
    sg_norms = []
    for i in range(0, X_pr.shape[0], 64):
        xb = X_pr[i : i + 64].detach().clone().requires_grad_(True)
        yp, _ = differentiable_reg_predict(method_key, model, xb, frame_2d, man, spec.target_dim, spec.is_spherical)
        gx = torch.autograd.grad(yp.sum(), xb)[0]
        sg_norms.append(gx.reshape(gx.shape[0], -1).norm(dim=-1).detach().cpu())
    h_f = 2e-2
    qd = frame_2d.to(dtype=X_pr.dtype).T.reshape(2, *X_pr.shape[1:])
    with torch.no_grad():
        H5 = model.features(torch.cat([X_pr, X_pr + h_f * qd[0], X_pr - h_f * qd[0], X_pr + h_f * qd[1], X_pr - h_f * qd[1]], dim=0)).reshape(5, X_pr.shape[0], -1)
        h11 = (H5[1] - 2.0 * H5[0] + H5[2]) / (h_f * h_f)
        h22 = (H5[3] - 2.0 * H5[0] + H5[4]) / (h_f * h_f)
        bb_flat = float((0.5 * (h11.pow(2).mean(dim=-1) + h22.pow(2).mean(dim=-1))).mean().item())
        h_base = H5[0]
        gen_l = torch.Generator().manual_seed(data_seed)
        lip_max = torch.zeros(X_pr.shape[0])
        for _ in range(8):
            nz = torch.randn(X_pr.shape, generator=gen_l, dtype=X_pr.dtype)
            nn_ = nz.reshape(X_pr.shape[0], -1).norm(dim=-1, keepdim=True).clamp(min=1e-12)
            dl = (nz.reshape(X_pr.shape[0], -1) / nn_ * 0.25).reshape_as(X_pr)
            hp = model.features(X_pr + dl)
            lip_max = torch.maximum(lip_max, (hp - h_base).norm(dim=-1) / 0.25)

    return {
        "train": {
            "method": method_key,
            "clean_rmse": clean_m["rmse"],
            "clean_mae": clean_m["mae"],
            "clean_r2": clean_m["r2"],
            **({"clean_ang_deg": clean_m["ang_err_deg"]} if spec.is_spherical else {}),
            "final_loss": float(last_loss),
            "train_time_s": float(dt),
        },
        "ood": {
            "method": method_key,
            "ood": ood_res,
            "detector_names": det_names,
            "mean_auroc_by_det": mean_auc,
            "mean_fpr95_by_det": mean_fpr,
            "best_detector": best_det,
            "best_mean_ood_auroc": mean_auc[best_det],
            "best_mean_ood_fpr95": mean_fpr[best_det],
            "selective_by_det": sel_by_det,
            "best_unc_detector": best_unc_det,
            "best_aurc_norm": sel_by_det[best_unc_det]["aurc_norm"],
            "best_err_unc_spearman": sel_by_det[best_unc_det]["err_unc_spearman"],
        },
        "robust": {
            "method": method_key,
            "linf_epsilons": list(REG_LINF_EPSILONS),
            "linf_fgsm": linf_fgsm,
            "linf_pgd": linf_pgd,
            "mean_attack_grad_norm": float(np.mean(g_norms)) if g_norms else 0.0,
            "l2_epsilons": list(REG_L2_EPSILONS),
            "l2_fgsm": l2_fgsm,
            "l2_pgd": l2_pgd,
            "clean_corr_subset_rmse": clean_c_rmse,
            "corruptions": corruptions,
            "mcrmse": mcrmse,
            "rmse_inflation_ratio": mcrmse / max(clean_c_rmse, 1e-6),
            "group_mcrmse": grp_mcrmse,
            "mechanistic": {
                "score_grad_norm": float(torch.cat(sg_norms).mean().item()),
                "backbone_flatness": bb_flat,
                "empirical_local_lipschitz": float(lip_max.mean().item()),
            },
        },
    }


# ---------------------------------------------------------------------------
# Experiment 5: Few-Shot & Cross-Domain Regression Transfer (0th vs 1st vs Dual)
# ---------------------------------------------------------------------------


def _ridge_reg_predict(X_sup: torch.Tensor, y_sup: torch.Tensor, X_qry: torch.Tensor, reg_lambda: float = 2.0) -> torch.Tensor:
    """Closed-form Ridge regression with bias column (supports scalar and multi-output targets)."""
    ones_s = torch.ones((X_sup.shape[0], 1), dtype=torch.float64)
    ones_q = torch.ones((X_qry.shape[0], 1), dtype=torch.float64)
    Xs = torch.cat([X_sup.to(torch.float64), ones_s], dim=-1)
    Xq = torch.cat([X_qry.to(torch.float64), ones_q], dim=-1)
    ys = y_sup.to(torch.float64)
    d = Xs.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    eye[-1, -1] = 0.0  # unpenalized intercept
    A = Xs.T @ Xs + float(reg_lambda) * eye
    B = Xs.T @ ys
    W = torch.linalg.solve(A, B)
    return (Xq @ W).to(torch.float32)


def _extract_dual_reg_features(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    target_dim: int,
    fd_step: float = 1e-3,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    model.eval()
    qd = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *X.shape[1:])
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)
    h_parts, g_parts = [], []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            xb = X[i : i + batch_size]
            nb = xb.shape[0]
            H3 = model.features(torch.cat([xb, xb + fd_step * qd[0], xb + fd_step * qd[1]], dim=0)).reshape(3, nb, -1)
            h_parts.append(H3[0].cpu())
            J_bb = torch.stack([(H3[1] - H3[0]) / fd_step, (H3[2] - H3[0]) / fd_step], dim=-1)
            k_bb = J_bb.shape[1] // 2
            Jf_bb = J_bb[:, : 2 * k_bb, :].reshape(nb, k_bb, 2, 2)
            g_bb = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf_bb, Jf_bb) + 1e-5 * eye2[None, None]).reshape(nb, -1)

            Z3 = model.head(H3.reshape(3 * nb, -1)).reshape(3, nb, -1)
            J_hd = torch.stack([(Z3[1] - Z3[0]) / fd_step, (Z3[2] - Z3[0]) / fd_step], dim=-1)
            if method_key in ("bw_reg", "bw_combo5n_reg"):
                kf = J_hd.shape[1] // 2
                Jf = J_hd.reshape(nb, kf, 2, 2)
                gh = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]).reshape(nb, -1)
            elif method_key in ("mse_bw_flat", "huber_bw_flat"):
                Ja = J_hd[:, target_dim:, :]
                kf = Ja.shape[1] // 2
                Jf = Ja.reshape(nb, kf, 2, 2)
                gh = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]).reshape(nb, -1)
            elif method_key in ("mse_gauss_beltrami", "huber_gauss_beltrami"):
                Jg = J_hd[:, target_dim : target_dim + REG_GRASS_DIM, :]
                kf = Jg.shape[1] // 2
                Jf = Jg[:, : 2 * kf, :].reshape(nb, kf, 2, 2)
                gh = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]).reshape(nb, -1)
            else:
                gh = g_bb
            g_parts.append(gh.cpu())
    h_raw = torch.cat(h_parts, dim=0).to(torch.float32)
    g_raw = torch.cat(g_parts, dim=0).to(torch.float32)
    h_n = F.normalize(h_raw, p=2, dim=-1)
    g_n = F.normalize(g_raw, p=2, dim=-1)
    dual = F.normalize(torch.cat([h_n, 0.7 * g_n], dim=-1), p=2, dim=-1)
    return {"h_raw": h_raw, "h_norm": h_n, "g_norm": g_n, "dual": dual}


def _effective_rank(H: torch.Tensor) -> float:
    Hc = H.to(torch.float64) - H.to(torch.float64).mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Hc)
    p = (sv.pow(2) / torch.clamp(sv.pow(2).sum(), min=1e-12)).clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def run_single_reg_fewshot(
    dataset_key: str,
    method_key: str,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Train on base domains and evaluate zero-shot + few-shot (10/25/50/200/Full) transfer on unseen domains."""
    spec = REG_DATASET_SPECS[dataset_key]
    Xb_tr, yb_tr, Xb_te, yb_te = bundle["fewshot_base"]
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    yb_tr_n = _norm_y(yb_tr, y_mean, y_std)

    need_pca = method_key in ("bw_combo5n_reg", "mse_bw_flat", "huber_bw_flat", "mse_gauss_beltrami", "huber_gauss_beltrami")
    frame_2d, pca_b = _make_reg_frame_and_pca(Xb_tr, need_pca=need_pca)
    man = build_regression_manifold_anchors(spec.target_dim, spec.is_spherical, dtype=Xb_tr.dtype)
    arch = spec.arch if arch_override is None else arch_override
    epochs = spec.epochs if epochs_override is None else int(epochs_override)

    model, last_loss, dt = _train_reg_model_epochs(
        method_key, arch, Xb_tr, yb_tr_n, frame_2d, man, pca_b,
        target_dim=spec.target_dim, is_spherical=spec.is_spherical,
        epochs=epochs, batch_size=spec.batch_size, lr=spec.lr, seed=seed,
    )
    model.eval()
    yp_b_n, _ = _batched_reg_predict(method_key, model, Xb_te, frame_2d, man, spec.target_dim, spec.is_spherical)
    base_m = compute_reg_metrics(_denorm_y(yp_b_n, y_mean, y_std, spec.is_spherical), yb_te, is_spherical=spec.is_spherical)

    transfer_res: dict[str, dict[str, Any]] = {}
    eranks = []
    for ds_name, (Xt_tr, yt_tr, Xt_te, yt_te) in bundle["transfer"].items():
        # Zero-shot direct head transfer
        yp_zs_n, _ = _batched_reg_predict(method_key, model, Xt_te, frame_2d, man, spec.target_dim, spec.is_spherical)
        zs_m = compute_reg_metrics(_denorm_y(yp_zs_n, y_mean, y_std, spec.is_spherical), yt_te, is_spherical=spec.is_spherical)

        ft_tr = _extract_dual_reg_features(method_key, model, Xt_tr, frame_2d, spec.target_dim)
        ft_te = _extract_dual_reg_features(method_key, model, Xt_te, frame_2d, spec.target_dim)
        er = _effective_rank(ft_te["h_raw"])
        eranks.append(er)

        yt_tr_n = _norm_y(yt_tr, y_mean, y_std)
        d_out: dict[str, Any] = {
            "zeroshot_rmse": zs_m["rmse"],
            "zeroshot_r2": zs_m["r2"],
            "effective_rank": er,
        }
        for fk, tag in (("h_norm", "0th"), ("g_norm", "1st"), ("dual", "dual")):
            yp_f = _ridge_reg_predict(ft_tr[fk], yt_tr_n, ft_te[fk], reg_lambda=2.0)
            fm = compute_reg_metrics(_denorm_y(yp_f, y_mean, y_std, spec.is_spherical), yt_te, is_spherical=spec.is_spherical)
            d_out[f"full_{tag}_rmse"] = fm["rmse"]
            d_out[f"full_{tag}_r2"] = fm["r2"]

        for k_sh, n_dr in ((15, 10), (50, 8), (200, 5)):
            rng_k = np.random.RandomState(split_seed + 97 * k_sh)
            r0s, r1s, rds = [], [], []
            for _ in range(n_dr):
                si = torch.as_tensor(rng_k.choice(Xt_tr.shape[0], size=min(k_sh, Xt_tr.shape[0]), replace=False), dtype=torch.long)
                for fk, acc_l in (("h_norm", r0s), ("g_norm", r1s), ("dual", rds)):
                    yp_k = _ridge_reg_predict(ft_tr[fk][si], yt_tr_n[si], ft_te[fk], reg_lambda=1.5)
                    acc_l.append(compute_reg_metrics(_denorm_y(yp_k, y_mean, y_std, spec.is_spherical), yt_te, is_spherical=spec.is_spherical)["rmse"])
            d_out[f"shot{k_sh}_0th_rmse"] = float(np.mean(r0s))
            d_out[f"shot{k_sh}_1st_rmse"] = float(np.mean(r1s))
            d_out[f"shot{k_sh}_dual_rmse"] = float(np.mean(rds))
        transfer_res[ds_name] = d_out

    return {
        "method": method_key,
        "base_rmse": base_m["rmse"],
        "base_r2": base_m["r2"],
        "mean_effective_rank": float(np.mean(eranks)) if eranks else 0.0,
        "transfer": transfer_res,
        "final_loss": float(last_loss),
        "train_time_s": float(dt),
    }


# ---------------------------------------------------------------------------
# Experiment 6: Heavy-Tailed & Biased Target-Noise Robustness
# ---------------------------------------------------------------------------


def inject_target_noise(
    y_norm: torch.Tensor,
    mode: str,
    rate: float,
    is_spherical: bool,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Corrupt a fraction ``rate`` of normalized training targets with heavy-tailed or biased outliers."""
    n = y_norm.shape[0]
    if mode == "clean" or rate <= 0.0:
        return y_norm.clone(), torch.ones(n, dtype=torch.bool)
    rng = np.random.RandomState(seed)
    corrupt_mask = torch.as_tensor(rng.rand(n) < rate, dtype=torch.bool)
    is_clean = ~corrupt_mask
    y_out = y_norm.clone()
    n_c = int(corrupt_mask.sum().item())
    if n_c == 0:
        return y_out, is_clean

    if is_spherical:
        if mode == "heavy":
            # Random uniform sphere direction (severe 90-180 deg pose label corruption)
            v = torch.tensor(rng.randn(n_c, y_norm.shape[1]), dtype=y_norm.dtype)
            y_out[corrupt_mask] = F.normalize(v, p=2, dim=-1)
        else:
            # Systematic 120-deg rotation bias on S^1 (2D) or around z-axis on S^2 (3D)
            ang = math.radians(120.0)
            ca, sa = math.cos(ang), math.sin(ang)
            yc = y_norm[corrupt_mask]
            x_r = ca * yc[:, 0] - sa * yc[:, 1]
            y_r = sa * yc[:, 0] + ca * yc[:, 1]
            if y_norm.shape[1] == 2:
                y_out[corrupt_mask] = F.normalize(torch.stack([x_r, y_r], dim=-1), p=2, dim=-1)
            else:
                y_out[corrupt_mask] = F.normalize(torch.stack([x_r, y_r, yc[:, 2]], dim=-1), p=2, dim=-1)
    else:
        if mode == "heavy":
            # Symmetric heavy-tailed outliers (+/- 3.5 to 5.5 sigma)
            signs = torch.tensor(rng.choice([-1.0, 1.0], size=(n_c, y_norm.shape[1])), dtype=y_norm.dtype)
            mag = torch.tensor(rng.uniform(3.2, 5.5, size=(n_c, y_norm.shape[1])), dtype=y_norm.dtype)
            y_out[corrupt_mask] = y_norm[corrupt_mask] + signs * mag
        else:
            # Systematic upward bias (+3.0 to +4.8 sigma, e.g. faulty sensor/annotation drift)
            mag = torch.tensor(rng.uniform(3.0, 4.8, size=(n_c, y_norm.shape[1])), dtype=y_norm.dtype)
            y_out[corrupt_mask] = y_norm[corrupt_mask] + mag
    return y_out, is_clean


def run_single_reg_target_noise(
    dataset_key: str,
    method_key: str,
    regime_key: str,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
    noise_seed: int = 42,
) -> dict[str, Any]:
    """Train one regression model under outlier target noise with memorization & outlier-detection diagnostics."""
    spec = REG_DATASET_SPECS[dataset_key]
    regime = TARGET_NOISE_BY_KEY[regime_key]
    X_tr, y_tr_clean = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    y_mean, y_std = bundle["y_mean"], bundle["y_std"]
    y_tr_clean_n = _norm_y(y_tr_clean, y_mean, y_std)
    y_tr_noisy_n, is_clean = inject_target_noise(y_tr_clean_n, regime.mode, regime.rate, spec.is_spherical, seed=noise_seed)
    y_tr_noisy_real = _denorm_y(y_tr_noisy_n, y_mean, y_std, spec.is_spherical)

    if method_key == "hgb_tree":
        t0 = time.perf_counter()
        _, yp_te = _fit_eval_hgb_regressor(X_tr, y_tr_noisy_real, X_te, seed=seed)
        tm = compute_reg_metrics(yp_te, y_te, is_spherical=spec.is_spherical)
        return {
            "method": "hgb_tree",
            "regime": regime_key,
            "final_test_rmse": tm["rmse"],
            "final_test_r2": tm["r2"],
            "best_test_rmse": tm["rmse"],
            "best_epoch": 1,
            "memorization_degradation": 0.0,
            "final_noisy_true_rmse": float("nan"),
            "mid_detect_auroc": 0.5,
            "train_time_s": time.perf_counter() - t0,
        }

    need_pca = method_key in ("bw_combo5n_reg", "mse_bw_flat", "huber_bw_flat", "mse_gauss_beltrami", "huber_gauss_beltrami")
    frame_2d, pca_b = _make_reg_frame_and_pca(X_tr, need_pca=need_pca)
    man = build_regression_manifold_anchors(spec.target_dim, spec.is_spherical, dtype=X_tr.dtype)
    arch = spec.arch if arch_override is None else arch_override
    epochs = spec.epochs if epochs_override is None else int(epochs_override)

    rng_p = np.random.RandomState(noise_seed + 13)
    n_pr = min(3500, X_tr.shape[0])
    pr_i = torch.as_tensor(rng_p.choice(X_tr.shape[0], size=n_pr, replace=False), dtype=torch.long)
    X_pr, y_pr_cl, y_pr_no, is_cl_pr = X_tr[pr_i], y_tr_clean[pr_i], y_tr_noisy_real[pr_i], is_clean[pr_i]

    ckpt_list = sorted({min(max(1, e), epochs) for e in (1, 3, 5, 8, 12, 16, 20, epochs)})
    mid_ep = min(ckpt_list, key=lambda e: abs(e - max(1, epochs // 2)))

    c_ep, c_te_rmse, c_te_r2, c_no_fit, c_no_true = [], [], [], [], []
    mid_det_auroc = 0.5
    fin_det_auroc = 0.5

    def _on_ckpt(ep: int, mdl: torch.nn.Module) -> None:
        nonlocal mid_det_auroc, fin_det_auroc
        yp_te_n, _ = _batched_reg_predict(method_key, mdl, X_te, frame_2d, man, spec.target_dim, spec.is_spherical)
        tm = compute_reg_metrics(_denorm_y(yp_te_n, y_mean, y_std, spec.is_spherical), y_te, is_spherical=spec.is_spherical)
        yp_pr_n, _ = _batched_reg_predict(method_key, mdl, X_pr, frame_2d, man, spec.target_dim, spec.is_spherical)
        yp_pr_r = _denorm_y(yp_pr_n, y_mean, y_std, spec.is_spherical)
        nm = ~is_cl_pr
        if nm.any():
            no_fit = compute_reg_metrics(yp_pr_r[nm], y_pr_no[nm], is_spherical=spec.is_spherical)["rmse"]
            no_true = compute_reg_metrics(yp_pr_r[nm], y_pr_cl[nm], is_spherical=spec.is_spherical)["rmse"]
        else:
            no_fit = compute_reg_metrics(yp_pr_r, y_pr_cl, is_spherical=spec.is_spherical)["rmse"]
            no_true = no_fit
        c_ep.append(ep)
        c_te_rmse.append(tm["rmse"])
        c_te_r2.append(tm["r2"])
        c_no_fit.append(no_fit)
        c_no_true.append(no_true)
        if ep in (mid_ep, epochs) and nm.any() and is_cl_pr.any():
            # Outlier detection AUROC: large residual against noisy label -> corrupted label!
            resid = (yp_pr_r - y_pr_no).pow(2).mean(dim=-1).numpy()
            auc_r = float(roc_auc_score((~is_cl_pr).numpy().astype(np.int32), resid))
            if ep == mid_ep:
                mid_det_auroc = auc_r
            if ep == epochs:
                fin_det_auroc = auc_r

    _, last_loss, dt = _train_reg_model_epochs(
        method_key, arch, X_tr, y_tr_noisy_n, frame_2d, man, pca_b,
        target_dim=spec.target_dim, is_spherical=spec.is_spherical,
        epochs=epochs, batch_size=spec.batch_size, lr=spec.lr, seed=seed,
        eval_cb=_on_ckpt, ckpt_epochs=set(ckpt_list),
    )
    best_i = int(np.argmin(c_te_rmse))
    return {
        "method": method_key,
        "regime": regime_key,
        "actual_noise_rate": float((~is_clean).float().mean().item()),
        "final_test_rmse": float(c_te_rmse[-1]),
        "final_test_r2": float(c_te_r2[-1]),
        "best_test_rmse": float(c_te_rmse[best_i]),
        "best_epoch": int(c_ep[best_i]),
        "memorization_degradation": float(c_te_rmse[-1] - c_te_rmse[best_i]),
        "final_noisy_fit_rmse": float(c_no_fit[-1]),
        "final_noisy_true_rmse": float(c_no_true[-1]),
        "mid_detect_auroc": float(mid_det_auroc),
        "final_detect_auroc": float(fin_det_auroc),
        "curve_epochs": c_ep,
        "curve_test_rmse": c_te_rmse,
        "curve_noisy_fit_rmse": c_no_fit,
        "curve_noisy_true_rmse": c_no_true,
        "final_loss": float(last_loss),
        "train_time_s": float(dt),
    }


# ---------------------------------------------------------------------------
# Parallel LPT Orchestrator & Cache Loader for Any Regression Dataset & Experiment
# ---------------------------------------------------------------------------


def _reg_cache_root(dataset_key: str, exp_name: str, cfg: dict[str, Any]) -> Path:
    sig = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    root = Path.home() / ".cache" / "diffgeom" / "regression" / dataset_key / f"{exp_name}_{sig}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _dispatch_reg_jobs(
    jobs: list[tuple[float, str, list[str], Path]],
    core_budget: int = 48,
    verbose: bool = True,
    header: str = "",
) -> None:
    if not jobs:
        return
    jobs.sort(key=lambda x: x[0], reverse=True)
    pkg_src = str(Path(__file__).resolve().parents[1])
    base_env = os.environ.copy()
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{pkg_src}{os.pathsep}{existing_pp}" if existing_pp else pkg_src
    base_env["KMP_BLOCKTIME"] = "0"

    if verbose and header:
        print(f"  {header}: scheduling {len(jobs)} jobs (LPT, core_budget={core_budget})", flush=True)

    active: list[tuple[subprocess.Popen[str], str, int]] = []
    used = 0
    done = 0
    total = len(jobs)
    t0 = time.perf_counter()
    queue = list(jobs)

    while queue or active:
        launched = True
        while launched and queue:
            launched = False
            for idx, (cost, label, args_cli, _out_p) in enumerate(queue):
                req_thr = min(6, core_budget) if (cost >= 4.5 and core_budget >= 6) else min(4, core_budget)
                if active and (used + req_thr > core_budget):
                    if (core_budget - used) >= 4 and cost < 4.5:
                        req_thr = core_budget - used
                    else:
                        continue
                else:
                    req_thr = min(req_thr, core_budget - used) if active else min(req_thr, core_budget)
                queue.pop(idx)
                env = base_env.copy()
                env["OMP_NUM_THREADS"] = str(req_thr)
                env["MKL_NUM_THREADS"] = str(req_thr)
                env["OPENBLAS_NUM_THREADS"] = str(req_thr)
                cmd = [sys.executable, "-m", "diffgeom.regression_suite", *args_cli, "--threads", str(req_thr)]
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                active.append((proc, label, req_thr))
                used += req_thr
                launched = True
                break

        still: list[tuple[subprocess.Popen[str], str, int]] = []
        any_done = False
        for proc, label, req_thr in active:
            rc = proc.poll()
            if rc is None:
                still.append((proc, label, req_thr))
                continue
            any_done = True
            used -= req_thr
            out_s, err_s = proc.communicate()
            if rc != 0:
                for p_r, *_ in still:
                    p_r.terminate()
                raise RuntimeError(f"Regression worker failed [{label}] (rc={rc}):\n{out_s}\n{err_s}")
            done += 1
            if verbose and (done == total or done % max(1, total // 10) == 0 or total <= 15):
                print(f"    [{done:2d}/{total:2d} | {(time.perf_counter()-t0)/60.0:5.1f}m] done: {label}", flush=True)
        active = still
        if not any_done and active:
            time.sleep(0.35)


def run_reg_experiment(
    dataset_key: str,
    exp_name: str,
    max_cores: int | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run or load any of the 6 regression benchmarks (48-core LPT parallelized & cached)."""
    spec = REG_DATASET_SPECS[dataset_key]
    load_regression_dataset(dataset_key, seed=42)
    core_budget = min(os.cpu_count() or 8, 48) if max_cores is None else max(1, int(max_cores))
    cfg = {"dataset": dataset_key, "exp": exp_name, "arch": spec.arch, "epochs": spec.epochs, "v": 1}
    c_root = _reg_cache_root(dataset_key, exp_name, cfg)

    cost_map = {"5N": 5.2, "3N": 3.0, "2N*": 2.4, "1N": 1.0}
    jobs: list[tuple[float, str, list[str], Path]] = []

    if exp_name == "ablation":
        m_keys = [s.key for s in REG_ABL_SPECS] + (["hgb_tree"] if spec.modality == "tabular" else [])
        for mk in m_keys:
            c_m = 1.0 if mk == "hgb_tree" else cost_map.get(REG_ABL_BY_KEY[mk].stencil, 3.0)
            for pt in spec.ablation_points:
                out_p = c_root / f"{mk}__{pt}.json"
                if not (use_cache and out_p.exists()):
                    jobs.append((c_m * float(pt), f"{mk}@p={pt}%", ["--dataset", dataset_key, "--exp", "ablation", "--method", mk, "--point", str(pt), "--out", str(out_p)], out_p))
        _dispatch_reg_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [01 ablation]")
        res = {mk: {pt: json.loads((c_root / f"{mk}__{pt}.json").read_text()) for pt in spec.ablation_points} for mk in m_keys}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    if exp_name == "continual":
        for s in REG_CL_SPECS:
            out_p = c_root / f"{s.key}.json"
            if not (use_cache and out_p.exists()):
                jobs.append((cost_map.get(s.stencil, 3.0), s.key, ["--dataset", dataset_key, "--exp", "continual", "--method", s.key, "--out", str(out_p)], out_p))
        _dispatch_reg_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [02 continual]")
        res = {s.key: json.loads((c_root / f"{s.key}.json").read_text()) for s in REG_CL_SPECS}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    if exp_name == "rob_ood":
        ckpt_dir = c_root / "checkpoints"
        adv_dir = c_root / "adv_examples"
        for s in REG_ROB_SPECS:
            out_p = c_root / f"{s.key}.json"
            ckpt_p = ckpt_dir / f"{s.key}.pt"
            adv_p = adv_dir / f"{s.key}_pgd.pt"
            if not (use_cache and out_p.exists() and ckpt_p.exists() and adv_p.exists()):
                jobs.append((cost_map.get(s.stencil, 3.0), s.key, ["--dataset", dataset_key, "--exp", "rob_ood", "--method", s.key, "--out", str(out_p), "--ckpt", str(ckpt_p), "--adv", str(adv_p)], out_p))
        _dispatch_reg_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [03-04 rob_ood]")

        # Compute 9x9 black-box adversarial transfer RMSE matrix
        t_path = c_root / "transfer_matrix.json"
        keys = [s.key for s in REG_ROB_SPECS]
        if use_cache and t_path.exists():
            transfer = json.loads(t_path.read_text())
        else:
            bundle = load_regression_dataset(dataset_key, seed=42)
            X_tr = bundle["X_train"]
            y_mean, y_std = bundle["y_mean"], bundle["y_std"]
            frame_2d, _ = _make_reg_frame_and_pca(X_tr, need_pca=False)
            man = build_regression_manifold_anchors(spec.target_dim, spec.is_spherical, dtype=X_tr.dtype)
            adv_bank = {k: torch.load(adv_dir / f"{k}_pgd.pt", weights_only=True) for k in keys}
            t_mat = np.zeros((len(keys), len(keys)), dtype=np.float64)
            for ti, tk in enumerate(keys):
                ck = torch.load(ckpt_dir / f"{tk}.pt", weights_only=True)
                mdl = build_modality_model(ck["arch"], tuple(X_tr.shape[1:]), out_dim=int(ck["out_dim"]), seed=7)
                mdl.load_state_dict(ck["state_dict"])
                mdl.eval()
                for si, sk in enumerate(keys):
                    yp_n, _ = _batched_reg_predict(tk, mdl, adv_bank[sk]["X_adv"], frame_2d, man, spec.target_dim, spec.is_spherical)
                    t_mat[si, ti] = compute_reg_metrics(_denorm_y(yp_n, y_mean, y_std, spec.is_spherical), adv_bank[sk]["y"], is_spherical=spec.is_spherical)["rmse"]
            transfer = {"keys": keys, "eps": 0.15, "rmse_matrix": t_mat.tolist()}
            tmp_t = t_path.with_suffix(".json.tmp")
            tmp_t.write_text(json.dumps(transfer, indent=1), encoding="utf-8")
            os.replace(tmp_t, t_path)

        hgb_path = c_root / "hgb_tree.json"
        hgb_res = None
        if spec.modality == "tabular":
            if use_cache and hgb_path.exists():
                hgb_res = json.loads(hgb_path.read_text())
            else:
                bundle = load_regression_dataset(dataset_key, seed=42)
                reg, yp_te = _fit_eval_hgb_regressor(bundle["X_train"], bundle["y_train"], bundle["X_test"])
                cm = compute_reg_metrics(yp_te, bundle["y_test"], is_spherical=False)
                rng_s = np.random.RandomState(47)
                idx_c = torch.as_tensor(rng_s.choice(bundle["X_test"].shape[0], size=min(1600, bundle["X_test"].shape[0]), replace=False), dtype=torch.long)
                Xc, yc = bundle["X_test"][idx_c], bundle["y_test"][idx_c]
                corrs = {}
                for cn in TABULAR_CORRUPTIONS:
                    corrs[cn] = [
                        compute_reg_metrics(torch.from_numpy(reg.predict(apply_modality_corruption(Xc, "tabular", cn, sev, seed=42).numpy()).astype(np.float32).reshape(-1, 1)), yc, is_spherical=False)["rmse"]
                        for sev in range(1, 6)
                    ]
                hgb_res = {"clean_rmse": cm["rmse"], "clean_r2": cm["r2"], "mcrmse": float(np.mean([v for vs in corrs.values() for v in vs])), "corruptions": corrs}
                hgb_path.write_text(json.dumps(hgb_res, indent=1), encoding="utf-8")

        loaded = {k: json.loads((c_root / f"{k}.json").read_text()) for k in keys}
        return {
            "dataset": dataset_key,
            "spec": asdict(spec),
            "train": {k: loaded[k]["train"] for k in keys},
            "ood": {k: loaded[k]["ood"] for k in keys},
            "robust": {k: loaded[k]["robust"] for k in keys},
            "transfer": transfer,
            "hgb_tree": hgb_res,
        }

    if exp_name == "fewshot":
        for s in REG_FS_SPECS:
            out_p = c_root / f"{s.key}.json"
            if not (use_cache and out_p.exists()):
                jobs.append((cost_map.get(s.stencil, 3.0), s.key, ["--dataset", dataset_key, "--exp", "fewshot", "--method", s.key, "--out", str(out_p)], out_p))
        _dispatch_reg_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [05 fewshot]")
        res = {s.key: json.loads((c_root / f"{s.key}.json").read_text()) for s in REG_FS_SPECS}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    if exp_name == "target_noise":
        m_keys = [s.key for s in REG_TN_SPECS] + (["hgb_tree"] if spec.modality == "tabular" else [])
        for mk in m_keys:
            c_m = 1.0 if mk == "hgb_tree" else cost_map.get(REG_TN_BY_KEY[mk].stencil, 3.0)
            for rg in TARGET_NOISE_REGIMES:
                out_p = c_root / f"{mk}__{rg.key}.json"
                if not (use_cache and out_p.exists()):
                    jobs.append((c_m, f"{mk}/{rg.key}", ["--dataset", dataset_key, "--exp", "target_noise", "--method", mk, "--regime", rg.key, "--out", str(out_p)], out_p))
        _dispatch_reg_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [06 target_noise]")
        res = {mk: {rg.key: json.loads((c_root / f"{mk}__{rg.key}.json").read_text()) for rg in TARGET_NOISE_REGIMES} for mk in m_keys}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    raise ValueError(f"Unknown regression exp_name: {exp_name}")


def _worker_main() -> None:
    p = argparse.ArgumentParser(description="Regression benchmark single-job worker.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--exp", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--point", type=int, default=100)
    p.add_argument("--regime", type=str, default="clean_0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--adv", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    bundle = load_regression_dataset(args.dataset, seed=42)
    if args.exp == "ablation":
        res = run_single_reg_ablation(args.dataset, args.method, args.point, bundle)
    elif args.exp == "continual":
        res = run_single_reg_continual(args.dataset, args.method, bundle)
    elif args.exp == "rob_ood":
        assert args.ckpt is not None
        res = run_single_reg_rob_ood(args.dataset, args.method, bundle, ckpt_path=args.ckpt, adv_save_path=args.adv)
    elif args.exp == "fewshot":
        res = run_single_reg_fewshot(args.dataset, args.method, bundle)
    elif args.exp == "target_noise":
        res = run_single_reg_target_noise(args.dataset, args.method, args.regime, bundle)
    else:
        raise ValueError(f"Unknown regression exp: {args.exp}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.replace(tmp, args.out)


if __name__ == "__main__":
    _worker_main()
