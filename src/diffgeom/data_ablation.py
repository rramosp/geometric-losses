"""CIFAR-100 training-data scaling ablation runner across Cross-Entropy and all geometric losses."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .geometry import (
    SimpleCifarCNN,
    _compute_beltrami_for_prototypes,
    anisotropy_margin_loss,
    beltrami_shear_loss,
    build_beltrami_prototypes,
    build_bures_wasserstein_prototypes,
    build_grassmann_prototypes,
    build_log_fiber_prototypes,
    build_plucker_prototypes,
    bures_wasserstein_loss,
    compute_2d_slice_curvature,
    compute_2d_slice_jacobian,
    compute_2d_slice_metric,
    compute_bures_wasserstein_dist_sq,
    compute_canonical_2frame,
    compute_gauss_map_frame,
    compute_grassmann_chordal_dist_sq,
    compute_pca_tangent_basis,
    compute_plucker_bivector_cos,
    compute_poincare_dist_sq,
    compute_spectral_eccentricity,
    curvature_margin_loss,
    discrete_gauss_turning_loss,
    fiber_hyperboloid_coords,
    fit_grassmann_class_centroids,
    get_cifar100_dataset,
    grassmann_gauss_map_loss,
    hybrid_ce_bw_flatness_loss,
    hybrid_ce_gauss_beltrami_loss,
    hyperboloid_dewitt_dist_sq,
    log_fiber_dewitt_loss,
    plucker_bivector_loss,
    spectral_eccentricity_loss,
    volume_contrastive_loss,
)

SAMPLES_PER_CLASS_DEFAULT: tuple[int, ...] = (2, 5, 10, 25, 50, 100, 250, 500)
C_CLASSES_CIFAR100 = 100
D0_CIFAR100 = 3 * 32 * 32

# Hyperparameters matching Notebooks 11 & 12 identically
BAND_MARGIN = 0.05
ECC_BASE_OFFSET = 0.10
CURV_CLIP = 15.0
BW_SCALE = 0.40
BW_TEMP_BASE = 20.0
BW_ANCHOR_BASE = 0.64
BW_FIBERS_BASE = 16
BW_FIBERS_WIDE = 96
DW_FIBERS = 16
BELT_FIBERS = 16


@dataclass(frozen=True)
class MethodSpec:
    """Metadata for a single CIFAR-100 training objective in the data scaling ablation."""

    key: str
    label: str
    short: str
    family: str
    out_dim: int
    color: str
    stencil: str


METHOD_SPECS: tuple[MethodSpec, ...] = (
    MethodSpec("ce", "1. Cross-Entropy Baseline", "Cross-Entropy", "Baseline", 100, "#1f77b4", "1N"),
    MethodSpec("curv", "2. Gaussian Curvature (1D)", "Gaussian Curv.", "1D Scalar", 16, "#8c564b", "7N"),
    MethodSpec("vol", "3. Volume-Element (1D)", "Volume-Elem.", "1D Scalar", 16, "#2ca02c", "3N"),
    MethodSpec("aniso", "4. Metric Anisotropy (1D)", "Anisotropy", "1D Scalar", 16, "#ff7f0e", "3N"),
    MethodSpec("ecc", "5. Spectral Eccentricity (1D)", "Spectral Ecc.", "1D Scalar", 16, "#bcbd22", "3N"),
    MethodSpec("bw", "6. Bures-Wasserstein (d_L=32)", "BW (32)", "Manifold", 2 * BW_FIBERS_BASE, "#9467bd", "3N"),
    MethodSpec("bw_192", "7. Bures-Wasserstein (d_L=192)", "BW (192)", "Manifold", 2 * BW_FIBERS_WIDE, "#e6550d", "3N"),
    MethodSpec("bw_combo5n", "8. BW Combo 5N (d_L=192)", "BW Combo 5N", "Manifold", 2 * BW_FIBERS_WIDE, "#111111", "5N"),
    MethodSpec("dewitt", "9. Hyperboloid DeWitt (16-fib)", "DeWitt SPD", "Manifold", 2 * DW_FIBERS, "#e377c2", "3N"),
    MethodSpec("beltrami", "10. Beltrami Shear (16-fib)", "Beltrami Shear", "Manifold", 4 * BELT_FIBERS, "#393b79", "3N"),
    MethodSpec("grass", "11. Grassmannian Gauss Map", "Grassmannian", "Manifold", 2 * C_CLASSES_CIFAR100, "#d62728", "3N"),
    MethodSpec("plucker", "12. Plucker Bivector", "Plucker Biv.", "Manifold", 2 * C_CLASSES_CIFAR100, "#17becf", "3N"),
    MethodSpec("turning", "13. Discrete Gauss Turning", "Gauss Turning", "Manifold", 2 * C_CLASSES_CIFAR100, "#006d2c", "3N"),
    MethodSpec(
        "ce_bw_flat",
        "14. Hybrid CE + BW/Flatness",
        "CE + BW/Flat",
        "Hybrid",
        C_CLASSES_CIFAR100 + 2 * BW_FIBERS_WIDE,
        "#c51b7d",
        "5N",
    ),
    MethodSpec(
        "ce_gauss_beltrami",
        "15. Hybrid CE + Gauss/Beltrami",
        "CE + Gauss/Belt",
        "Hybrid",
        3 * C_CLASSES_CIFAR100 + 4 * BELT_FIBERS,
        "#00a896",
        "3N",
    ),
)

METHOD_BY_KEY: dict[str, MethodSpec] = {spec.key: spec for spec in METHOD_SPECS}

_STENCIL_MULT: dict[str, float] = {
    "1N": 0.35,
    "3N": 1.00,
    "5N": 1.65,
    "7N": 2.35,
}


def build_nested_cifar100_indices(
    y_train: torch.Tensor | np.ndarray,
    samples_per_class: Sequence[int] = SAMPLES_PER_CLASS_DEFAULT,
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Construct strictly nested, class-balanced training index subsets for CIFAR-100.

    Each smaller per-class regime is an exact subset of every larger regime (eliminating subset
    sampling jitter across the scaling curve), and every class 0..C-1 appears exactly n_pc times.
    """
    y_np = y_train.detach().cpu().numpy() if isinstance(y_train, torch.Tensor) else np.asarray(y_train)
    n_classes = int(y_np.max()) + 1
    rng = np.random.RandomState(seed)

    per_class_order: list[np.ndarray] = []
    min_avail = len(y_np)
    for c in range(n_classes):
        idx_c = np.flatnonzero(y_np == c)
        rng.shuffle(idx_c)
        per_class_order.append(idx_c)
        min_avail = min(min_avail, len(idx_c))

    subsets: dict[int, np.ndarray] = {}
    for n_pc in sorted({int(k) for k in samples_per_class}):
        if n_pc < 1 or n_pc > min_avail:
            raise ValueError(
                f"samples_per_class={n_pc} out of valid range [1, {min_avail}] for dataset with {n_classes} classes."
            )
        chosen = np.concatenate([per_class_order[c][:n_pc] for c in range(n_classes)])
        rng_shuf = np.random.RandomState(seed + 1009 * n_pc)
        rng_shuf.shuffle(chosen)
        subsets[n_pc] = chosen
    return subsets


def compute_ablation_schedule(
    n_per_class: int,
    n_classes: int = C_CLASSES_CIFAR100,
    max_batch_size: int = 256,
    base_epochs: int = 30,
    min_opt_steps: int = 600,
) -> dict[str, int]:
    """Compute adaptive epochs and batch size ensuring >= min_opt_steps at small N and base_epochs at large N."""
    n_train = int(n_per_class) * int(n_classes)
    batch_size = min(int(max_batch_size), n_train)
    steps_per_epoch = math.ceil(n_train / batch_size)
    epochs = max(int(base_epochs), math.ceil(int(min_opt_steps) / steps_per_epoch))
    total_steps = epochs * steps_per_epoch
    return {
        "n_per_class": int(n_per_class),
        "n_train": n_train,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "total_steps": total_steps,
    }


def compute_slice_principal_angles(Q_a: torch.Tensor, Q_b: torch.Tensor) -> tuple[float, float, float]:
    """Return principal angles (theta_1_deg, theta_2_deg) and Grassmann chordal distance between two 2-frames."""
    with torch.no_grad():
        Qa, _ = torch.linalg.qr(Q_a.to(dtype=torch.float64))
        Qb, _ = torch.linalg.qr(Q_b.to(dtype=torch.float64))
        sv = torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0)
        theta1 = math.degrees(math.acos(float(sv[0].item())))
        theta2 = math.degrees(math.acos(float(sv[1].item())))
        chord = math.sqrt(max(0.0, 2.0 - float((sv * sv).sum().item())))
        return theta1, theta2, chord


def build_all_prototypes(
    n_classes: int = C_CLASSES_CIFAR100,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Build deterministic geometric manifold prototypes shared across all dataset sizes."""
    protos_bw32 = build_bures_wasserstein_prototypes(
        n_classes, scale=BW_SCALE, n_fibers=BW_FIBERS_BASE, metric_mode="euclidean", seed=0, dtype=dtype
    )
    protos_bw192 = build_bures_wasserstein_prototypes(
        n_classes, scale=BW_SCALE, n_fibers=BW_FIBERS_WIDE, metric_mode="euclidean", seed=0, dtype=dtype
    )
    dw_fibers, protos_dw_s, protos_dw_u = build_log_fiber_prototypes(
        n_classes, tau=0.45, graph_margin=0.25, n_fibers=DW_FIBERS, seed=0, dtype=dtype
    )
    protos_belt = build_beltrami_prototypes(
        n_classes, radius=0.55, n_fibers=BELT_FIBERS, seed=0, dtype=dtype
    )
    protos_grass = build_grassmann_prototypes(
        n_classes, output_dim=2 * n_classes, graph_embed=False, seed=0, dtype=dtype
    )
    protos_plucker = build_plucker_prototypes(
        n_classes, output_dim=2 * n_classes, graph_embed=False, seed=0, dtype=dtype
    )
    band_centers = 2.0 * BAND_MARGIN * (torch.arange(n_classes, dtype=dtype) - 0.5 * (n_classes - 1))
    ecc_centers = ECC_BASE_OFFSET + 2.0 * BAND_MARGIN * torch.arange(n_classes, dtype=dtype)
    return {
        "bw": protos_bw32,
        "bw_192": protos_bw192,
        "dw_fibers": dw_fibers,
        "dw_s": protos_dw_s,
        "dw_u": protos_dw_u,
        "beltrami": protos_belt,
        "grass": protos_grass,
        "plucker": protos_plucker,
        "band_centers": band_centers,
        "ecc_centers": ecc_centers,
    }


def compute_objective_loss(
    kind: str,
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    pca_basis_32: torch.Tensor | None = None,
    use_fd: bool = True,
    fd_step: float = 1e-3,
    fd_curv_step: float = 2e-2,
    n_classes: int = C_CLASSES_CIFAR100,
    reg_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Evaluate training loss for any of the 15 CIFAR-100 objectives (CE, 12 geometric, 2 hybrids)."""
    if kind == "ce":
        return nn.CrossEntropyLoss()(model(xb), yb)
    if kind == "curv":
        g, K = compute_2d_slice_curvature(model, xb, frame_2d=frame_2d, use_fd=use_fd, h=fd_curv_step)
        return curvature_margin_loss(
            K, yb, g, margin=BAND_MARGIN, lambda_vol=0.005, lambda_iso=0.002, k_clip=CURV_CLIP, n_classes=n_classes
        )[0]
    if kind == "vol":
        g = compute_2d_slice_metric(
            model, xb, frame_2d=frame_2d, metric_mode="euclidean", eps=1e-6, use_fd=use_fd, h=fd_step
        )
        return volume_contrastive_loss(g, yb, margin=BAND_MARGIN, lambda_iso=0.002, n_classes=n_classes)[0]
    if kind == "aniso":
        g = compute_2d_slice_metric(model, xb, frame_2d=frame_2d, metric_mode="graph", use_fd=use_fd, h=fd_step)
        return anisotropy_margin_loss(g, yb, margin=BAND_MARGIN, lambda_vol=0.002, n_classes=n_classes)[0]
    if kind == "ecc":
        return spectral_eccentricity_loss(
            model,
            xb,
            yb,
            frame_2d=frame_2d,
            metric_mode="euclidean",
            use_fd=use_fd,
            h=fd_step,
            margin=BAND_MARGIN,
            base_offset=ECC_BASE_OFFSET,
            lambda_vol=0.002,
            n_classes=n_classes,
        )[0]
    if kind == "bw":
        return bures_wasserstein_loss(
            model,
            xb,
            yb,
            protos["bw"],
            frame_2d=frame_2d,
            metric_mode="euclidean",
            use_fd=use_fd,
            h=fd_step,
            temperature=5.0,
            anchor_weight=0.05,
        )[0]
    if kind == "bw_192":
        t_96 = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
        a_96 = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
        return bures_wasserstein_loss(
            model,
            xb,
            yb,
            protos["bw_192"],
            frame_2d=frame_2d,
            metric_mode="euclidean",
            use_fd=use_fd,
            h=fd_step,
            temperature=t_96,
            anchor_weight=a_96,
        )[0]
    if kind == "bw_combo5n":
        t_96 = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
        a_96 = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
        return bures_wasserstein_loss(
            model,
            xb,
            yb,
            protos["bw_192"],
            frame_2d=frame_2d,
            metric_mode="euclidean",
            use_fd=use_fd,
            h=fd_step,
            temperature=t_96,
            anchor_weight=a_96,
            flatness_weight=1.50,
            h_flat=2e-2,
            slice_jitter=0.15,
            pca_basis=pca_basis_32,
            random_slice_sign=True,
            label_smoothing=0.10,
            barycenter_weight=0.25,
            generator=reg_generator,
        )[0]
    if kind == "dewitt":
        return log_fiber_dewitt_loss(
            model,
            xb,
            yb,
            protos["dw_fibers"],
            frame_2d,
            protos["dw_s"],
            protos["dw_u"],
            m_neg=n_classes - 1,
            temperature=1.0,
            anchor_weight=0.05,
            h=fd_step,
            use_fd=use_fd,
            metric_mode="graph",
        )[0]
    if kind == "beltrami":
        return beltrami_shear_loss(
            model,
            xb,
            yb,
            protos["beltrami"],
            frame_2d=frame_2d,
            use_fd=use_fd,
            h=fd_step,
            temperature=0.40,
            anchor_weight=0.02,
            lambda_reg=0.001,
        )[0]
    if kind == "grass":
        return grassmann_gauss_map_loss(
            model,
            xb,
            yb,
            protos["grass"],
            frame_2d=frame_2d,
            graph_embed=False,
            use_fd=use_fd,
            h=fd_step,
            temperature=14.0,
            anchor_weight=0.10,
            lambda_reg=0.001,
        )[0]
    if kind == "plucker":
        return plucker_bivector_loss(
            model,
            xb,
            yb,
            protos["plucker"],
            frame_2d=frame_2d,
            graph_embed=False,
            use_fd=use_fd,
            h=fd_step,
            temperature=14.0,
            anchor_weight=0.10,
            lambda_reg=0.001,
        )[0]
    if kind == "turning":
        return discrete_gauss_turning_loss(
            model,
            xb,
            yb,
            frame_2d=frame_2d,
            graph_embed=False,
            use_fd=use_fd,
            h=fd_step,
            temperature=12.0,
            flat_weight=0.25,
            lambda_reg=0.001,
        )[0]
    if kind == "ce_bw_flat":
        t_96 = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
        a_96 = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
        return hybrid_ce_bw_flatness_loss(
            model,
            xb,
            yb,
            protos["bw_192"],
            n_classes=n_classes,
            frame_2d=frame_2d,
            metric_mode="euclidean",
            use_fd=use_fd,
            h_flat=2e-2,
            bw_weight=0.20,
            flatness_weight=0.05,
            temperature=t_96,
            anchor_weight=a_96,
            label_smoothing=0.10,
            barycenter_weight=0.0,
            slice_jitter=0.15,
            pca_basis=pca_basis_32,
            random_slice_sign=True,
            generator=reg_generator,
        )[0]
    if kind == "ce_gauss_beltrami":
        return hybrid_ce_gauss_beltrami_loss(
            model,
            xb,
            yb,
            protos["grass"],
            protos["beltrami"],
            n_classes=n_classes,
            frame_2d=frame_2d,
            use_fd=use_fd,
            h=fd_step,
            geom_weight=0.35,
            grass_temp=14.0,
            grass_anchor=0.10,
            beltrami_temp=0.40,
            beltrami_anchor=0.02,
            lambda_reg=0.001,
            slice_jitter=0.15,
            pca_basis=pca_basis_32,
            random_slice_sign=True,
            generator=reg_generator,
        )[0]
    raise ValueError(f"Unknown objective key: {kind}")


def predict_objective_scores(
    kind: str,
    model: nn.Module,
    xb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    use_fd: bool = True,
    fd_step: float = 1e-3,
    fd_curv_step: float = 2e-2,
    turning_centroids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return (N, C) higher-is-better class similarity/logit scores for Top-1/Top-5/margin evaluation."""
    with torch.no_grad():
        if kind == "ce":
            return model(xb)
        if kind in ("ce_bw_flat", "ce_gauss_beltrami"):
            n_cls = int(protos["band_centers"].shape[0])
            return model(xb)[:, :n_cls]
        if kind == "curv":
            _, K = compute_2d_slice_curvature(model, xb, frame_2d=frame_2d, use_fd=use_fd, h=fd_curv_step)
            K_b = CURV_CLIP * torch.tanh(K / CURV_CLIP)
            return -torch.abs(K_b[:, None] - protos["band_centers"][None, :])
        if kind == "vol":
            g = compute_2d_slice_metric(
                model, xb, frame_2d=frame_2d, metric_mode="euclidean", eps=1e-6, use_fd=use_fd, h=fd_step
            )
            lv = 0.5 * torch.log(torch.clamp(torch.linalg.det(g), min=1e-8))
            return -torch.abs(lv[:, None] - protos["band_centers"][None, :])
        if kind == "aniso":
            g = compute_2d_slice_metric(model, xb, frame_2d=frame_2d, metric_mode="graph", use_fd=use_fd, h=fd_step)
            lr_ = torch.log(torch.clamp(g[:, 0, 0], min=1e-8) / torch.clamp(g[:, 1, 1], min=1e-8))
            return -torch.abs(lr_[:, None] - protos["band_centers"][None, :])
        if kind == "ecc":
            g = compute_2d_slice_metric(
                model, xb, frame_2d=frame_2d, metric_mode="euclidean", eps=1e-6, use_fd=use_fd, h=fd_step
            )
            psi_ecc = compute_spectral_eccentricity(g)
            return -torch.abs(psi_ecc[:, None] - protos["ecc_centers"][None, :])
        if kind in ("bw", "bw_192", "bw_combo5n"):
            p_key = "bw" if kind == "bw" else "bw_192"
            p_bw = protos[p_key]
            k_fib = int(p_bw.shape[1])
            J_Q = compute_2d_slice_jacobian(model, xb, frame_2d=frame_2d, use_fd=use_fd, h=fd_step)
            J_f = J_Q.reshape(xb.shape[0], k_fib, 2, 2)
            eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)[None, None, :, :]
            g_fib = torch.einsum("nkai,nkaj->nkij", J_f, J_f) + 1e-6 * eye2
            return -compute_bures_wasserstein_dist_sq(g_fib, p_bw)
        if kind == "dewitt":
            s_g, u_g = fiber_hyperboloid_coords(
                model, xb, protos["dw_fibers"], frame_2d, h=fd_step, metric_mode="graph", use_fd=use_fd
            )
            return -hyperboloid_dewitt_dist_sq(
                s_g[:, None, :], u_g[:, None, :, :], protos["dw_s"][None, :, :], protos["dw_u"][None, :, :, :]
            )
        if kind == "beltrami":
            mu, _ = _compute_beltrami_for_prototypes(
                model, xb, protos["beltrami"], frame_2d=frame_2d, use_fd=use_fd, h=fd_step
            )
            return -compute_poincare_dist_sq(mu, protos["beltrami"])
        if kind == "grass":
            U, _ = compute_gauss_map_frame(model, xb, frame_2d=frame_2d, graph_embed=False, use_fd=use_fd, h=fd_step)
            return -compute_grassmann_chordal_dist_sq(U, protos["grass"])
        if kind == "plucker":
            J_Q = compute_2d_slice_jacobian(model, xb, frame_2d=frame_2d, use_fd=use_fd, h=fd_step)
            return compute_plucker_bivector_cos(J_Q, protos["plucker"])
        if kind == "turning":
            if turning_centroids is None:
                raise ValueError("turning_centroids must be provided for Discrete Gauss Turning evaluation.")
            U, _ = compute_gauss_map_frame(model, xb, frame_2d=frame_2d, graph_embed=False, use_fd=use_fd, h=fd_step)
            return -compute_grassmann_chordal_dist_sq(U, turning_centroids)
        raise ValueError(f"Unknown objective key: {kind}")


def evaluate_objective_metrics(
    kind: str,
    model: nn.Module,
    X_in: torch.Tensor,
    y_in: torch.Tensor,
    fine_to_coarse: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    use_fd: bool = True,
    fd_step: float = 1e-3,
    fd_curv_step: float = 2e-2,
    eval_bs: int = 256,
    turning_centroids: torch.Tensor | None = None,
    compute_detailed: bool = True,
) -> dict[str, Any]:
    """Compute Top-1, Top-5, 20-Superclass accuracy, per-superclass breakdown, and margin AUROC."""
    scores_list = []
    with torch.no_grad():
        for i in range(0, X_in.shape[0], eval_bs):
            scores_list.append(
                predict_objective_scores(
                    kind,
                    model,
                    X_in[i : i + eval_bs],
                    frame_2d=frame_2d,
                    protos=protos,
                    use_fd=use_fd,
                    fd_step=fd_step,
                    fd_curv_step=fd_curv_step,
                    turning_centroids=turning_centroids,
                )
            )
    scores = torch.cat(scores_list, dim=0)
    top1_preds = scores.argmax(dim=-1)
    correct_mask = top1_preds == y_in
    top1 = correct_mask.float().mean().item() * 100.0
    k_top = min(5, int(scores.shape[1]))
    top5_idx = torch.topk(scores, k=k_top, dim=-1).indices
    top5 = (top5_idx == y_in[:, None]).any(dim=-1).float().mean().item() * 100.0
    y_coarse = fine_to_coarse[y_in]
    p_coarse = fine_to_coarse[top1_preds]
    coarse_acc = (p_coarse == y_coarse).float().mean().item() * 100.0

    out: dict[str, Any] = {
        "top1": top1,
        "top5": top5,
        "coarse": coarse_acc,
    }
    if compute_detailed:
        n_coarse = int(fine_to_coarse.max().item()) + 1
        super_accs = []
        for sc in range(n_coarse):
            m_sc = y_coarse == sc
            super_accs.append((p_coarse[m_sc] == sc).float().mean().item() * 100.0 if m_sc.any() else 0.0)
        top2 = torch.topk(scores, k=2, dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).cpu().numpy()
        corr_np = correct_mask.cpu().numpy()
        if corr_np.any() and (~corr_np).any():
            auroc = float(roc_auc_score(corr_np.astype(np.int32), margins))
            m_ok = float(margins[corr_np].mean())
            m_err = float(margins[~corr_np].mean())
        else:
            auroc = 0.5
            m_ok = float(margins.mean()) if corr_np.any() else 0.0
            m_err = float(margins.mean()) if (~corr_np).any() else 0.0
        out["superclass_accs"] = super_accs
        out["margin_auroc"] = auroc
        out["margin_correct_mean"] = m_ok
        out["margin_incorrect_mean"] = m_err
    return out


def train_and_eval_single_run(
    method_key: str,
    n_per_class: int,
    X_train_full: torch.Tensor,
    y_train_full: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    fine_to_coarse: torch.Tensor,
    subset_indices: np.ndarray,
    protos: dict[str, Any] | None = None,
    channels: tuple[int, int, int] = (24, 48, 96),
    max_batch_size: int = 256,
    base_epochs: int = 30,
    min_opt_steps: int = 600,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    use_fd: bool = True,
    fd_step: float = 1e-3,
    fd_curv_step: float = 2e-2,
    seed: int = 7,
    n_checkpoints: int = 6,
) -> dict[str, Any]:
    """Train and evaluate one (method_key, n_per_class) CIFAR-100 configuration deterministically."""
    spec = METHOD_BY_KEY[method_key]
    n_classes = int(y_train_full.max().item()) + 1
    if protos is None:
        protos = build_all_prototypes(n_classes=n_classes, dtype=X_train_full.dtype)

    if method_key == "ce":
        out_dim_eff = n_classes
    elif method_key in ("grass", "plucker", "turning"):
        out_dim_eff = 2 * n_classes
    elif method_key == "ce_bw_flat":
        out_dim_eff = n_classes + 2 * BW_FIBERS_WIDE
    elif method_key == "ce_gauss_beltrami":
        out_dim_eff = 3 * n_classes + 4 * BELT_FIBERS
    else:
        out_dim_eff = spec.out_dim

    idx_t = torch.as_tensor(subset_indices, dtype=torch.long)
    X_tr = X_train_full[idx_t]
    y_tr = y_train_full[idx_t]
    sched_cfg = compute_ablation_schedule(
        n_per_class=n_per_class,
        n_classes=n_classes,
        max_batch_size=max_batch_size,
        base_epochs=base_epochs,
        min_opt_steps=min_opt_steps,
    )
    epochs = sched_cfg["epochs"]
    batch_size = sched_cfg["batch_size"]
    steps_per_epoch = sched_cfg["steps_per_epoch"]

    # Zero-leakage canonical 2D PCA tangent slice & 32-dim PCA basis fit strictly on X_tr
    d0 = math.prod(X_tr.shape[1:])
    q0_unit = compute_canonical_2frame(X_tr)
    frame_2d = q0_unit * math.sqrt(float(d0))
    pca_basis_32 = (
        compute_pca_tangent_basis(X_tr, rank=32)
        if method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami")
        else None
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleCifarCNN(out_dim=out_dim_eff, channels=channels, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)

    if n_checkpoints <= 1 or epochs == 1:
        ckpt_epochs = {epochs - 1}
    else:
        ckpt_epochs = set(np.linspace(0, epochs - 1, num=min(n_checkpoints, epochs), dtype=int).tolist())
        ckpt_epochs.add(epochs - 1)

    curve_epochs: list[int] = []
    curve_steps: list[int] = []
    curve_loss: list[float] = []
    curve_test_top1: list[float] = []

    X_te_mid = X_test[: min(2000, X_test.shape[0])]
    y_te_mid = y_test[: min(2000, y_test.shape[0])]

    t_train_start = time.perf_counter()
    last_ep_loss = float("nan")
    for ep in range(epochs):
        perm = torch.randperm(X_tr.shape[0], generator=g_perm)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, X_tr.shape[0], batch_size):
            idx_b = perm[i : i + batch_size]
            xb, yb = X_tr[idx_b], y_tr[idx_b]
            flip_mask = torch.rand(xb.shape[0], generator=g_perm) < 0.5
            if flip_mask.any():
                xb = xb.clone()
                xb[flip_mask] = torch.flip(xb[flip_mask], dims=[-1])
            opt.zero_grad(set_to_none=True)
            loss = compute_objective_loss(
                method_key,
                model,
                xb,
                yb,
                frame_2d=frame_2d,
                protos=protos,
                pca_basis_32=pca_basis_32,
                use_fd=use_fd,
                fd_step=fd_step,
                fd_curv_step=fd_curv_step,
                n_classes=n_classes,
                reg_generator=g_reg,
            )
            loss.backward()
            if method_key == "curv":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        lr_sched.step()
        last_ep_loss = ep_loss / max(n_batches, 1)

        if ep in ckpt_epochs:
            c_mid = None
            if method_key == "turning":
                n_ref = min(X_tr.shape[0], 2500)
                c_mid = fit_grassmann_class_centroids(
                    model, X_tr[:n_ref], y_tr[:n_ref], n_classes, frame_2d=frame_2d, graph_embed=False, use_fd=use_fd, h=fd_step
                )
            mid_m = evaluate_objective_metrics(
                method_key,
                model,
                X_te_mid,
                y_te_mid,
                fine_to_coarse,
                frame_2d=frame_2d,
                protos=protos,
                use_fd=use_fd,
                fd_step=fd_step,
                fd_curv_step=fd_curv_step,
                turning_centroids=c_mid,
                compute_detailed=False,
            )
            curve_epochs.append(ep + 1)
            curve_steps.append((ep + 1) * steps_per_epoch)
            curve_loss.append(last_ep_loss)
            curve_test_top1.append(mid_m["top1"])

    train_time_s = time.perf_counter() - t_train_start

    t_eval_start = time.perf_counter()
    c_final = None
    if method_key == "turning":
        c_final = fit_grassmann_class_centroids(
            model, X_tr, y_tr, n_classes, frame_2d=frame_2d, graph_embed=False, use_fd=use_fd, h=fd_step
        )
    te_metrics = evaluate_objective_metrics(
        method_key,
        model,
        X_test,
        y_test,
        fine_to_coarse,
        frame_2d=frame_2d,
        protos=protos,
        use_fd=use_fd,
        fd_step=fd_step,
        fd_curv_step=fd_curv_step,
        turning_centroids=c_final,
        compute_detailed=True,
    )
    n_tr_eval = min(X_tr.shape[0], 2000)
    tr_metrics = evaluate_objective_metrics(
        method_key,
        model,
        X_tr[:n_tr_eval],
        y_tr[:n_tr_eval],
        fine_to_coarse,
        frame_2d=frame_2d,
        protos=protos,
        use_fd=use_fd,
        fd_step=fd_step,
        fd_curv_step=fd_curv_step,
        turning_centroids=c_final,
        compute_detailed=False,
    )
    eval_time_s = time.perf_counter() - t_eval_start

    return {
        "method": method_key,
        "label": spec.label,
        "short": spec.short,
        "family": spec.family,
        "stencil": spec.stencil,
        "out_dim": out_dim_eff,
        "params": int(sum(p.numel() for p in model.parameters())),
        "n_per_class": int(n_per_class),
        "n_train": int(X_tr.shape[0]),
        "n_test": int(X_test.shape[0]),
        "batch_size": batch_size,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": sched_cfg["total_steps"],
        "train_top1": float(tr_metrics["top1"]),
        "test_top1": float(te_metrics["top1"]),
        "test_top5": float(te_metrics["top5"]),
        "test_coarse": float(te_metrics["coarse"]),
        "gen_gap": float(tr_metrics["top1"] - te_metrics["top1"]),
        "superclass_accs": [float(v) for v in te_metrics["superclass_accs"]],
        "margin_auroc": float(te_metrics["margin_auroc"]),
        "margin_correct_mean": float(te_metrics["margin_correct_mean"]),
        "margin_incorrect_mean": float(te_metrics["margin_incorrect_mean"]),
        "final_loss": float(last_ep_loss),
        "curve_epochs": curve_epochs,
        "curve_steps": curve_steps,
        "curve_loss": curve_loss,
        "curve_test_top1": curve_test_top1,
        "train_time_s": float(train_time_s),
        "eval_time_s": float(eval_time_s),
    }


def _config_signature(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _estimate_job_cost(method_key: str, sched_cfg: dict[str, int]) -> float:
    st_mult = _STENCIL_MULT[METHOD_BY_KEY[method_key].stencil]
    return float(sched_cfg["total_steps"]) * st_mult * (float(sched_cfg["batch_size"]) / 256.0)


def _select_job_threads(est_cost: float, max_cores: int) -> int:
    """Assign 8 threads to the two giant n=500 stragglers (curv/5N) and 4 threads to all other jobs."""
    if max_cores <= 4:
        return max(1, max_cores)
    if est_cost >= 9000.0:
        return min(8, max_cores)
    return min(4, max_cores)


def run_cifar100_data_ablation(
    samples_per_class: Sequence[int] = SAMPLES_PER_CLASS_DEFAULT,
    method_keys: Sequence[str] | None = None,
    n_test: int | None = None,
    channels: tuple[int, int, int] = (24, 48, 96),
    max_batch_size: int = 256,
    base_epochs: int = 30,
    min_opt_steps: int = 600,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    use_fd: bool = True,
    fd_step: float = 1e-3,
    fd_curv_step: float = 2e-2,
    seed: int = 7,
    data_seed: int = 42,
    parallel: bool = True,
    max_cores: int | None = None,
    max_concurrent: int | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Execute the full CIFAR-100 data ablation grid across methods x samples_per_class.

    Uses an isolated-subprocess core-budget scheduler (Longest-Processing-Time-First) when
    parallel=True to avoid PyTorch OpenMP fork deadlocks and minimize L3-cache thrashing.
    """
    keys = [spec.key for spec in METHOD_SPECS] if method_keys is None else list(method_keys)
    n_list = [int(n) for n in samples_per_class]

    run_cfg = {
        "channels": list(channels),
        "max_batch_size": int(max_batch_size),
        "base_epochs": int(base_epochs),
        "min_opt_steps": int(min_opt_steps),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "use_fd": bool(use_fd),
        "fd_step": float(fd_step),
        "fd_curv_step": float(fd_curv_step),
        "seed": int(seed),
        "data_seed": int(data_seed),
        "n_test": None if n_test is None else int(n_test),
        "version": 1,
    }
    sig = _config_signature(run_cfg)
    c_root = (
        Path.home() / ".cache" / "diffgeom" / "data_ablation" / sig
        if cache_dir is None
        else Path(cache_dir) / sig
    )
    c_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[int, dict[str, Any]]] = {k: {} for k in keys}
    pending_jobs: list[tuple[float, str, int, Path]] = []

    for m_key in keys:
        for n_pc in n_list:
            out_path = c_root / f"{m_key}_n{n_pc}.json"
            if use_cache and out_path.exists():
                results[m_key][n_pc] = json.loads(out_path.read_text(encoding="utf-8"))
            else:
                sched = compute_ablation_schedule(
                    n_per_class=n_pc,
                    n_classes=C_CLASSES_CIFAR100,
                    max_batch_size=max_batch_size,
                    base_epochs=base_epochs,
                    min_opt_steps=min_opt_steps,
                )
                pending_jobs.append((_estimate_job_cost(m_key, sched), m_key, n_pc, out_path))

    total_jobs = len(keys) * len(n_list)
    cached_count = total_jobs - len(pending_jobs)
    if verbose:
        print(
            f"CIFAR-100 Data Ablation [{sig}]: {total_jobs} total runs "
            f"({len(keys)} methods x {len(n_list)} data sizes) | cached={cached_count}, to_run={len(pending_jobs)}",
            flush=True,
        )

    if not pending_jobs:
        return results

    # Ensure CIFAR-100 archive is downloaded/cached once before spawning workers
    X_tr_full, y_tr_full, X_te, y_te, meta = get_cifar100_dataset(
        n_train=None, n_test=n_test, seed=data_seed, dtype=torch.float32, return_meta=True
    )

    if not parallel or len(pending_jobs) == 1:
        subsets = build_nested_cifar100_indices(y_tr_full, samples_per_class=n_list, seed=data_seed)
        protos = build_all_prototypes(n_classes=C_CLASSES_CIFAR100, dtype=torch.float32)
        for idx_j, (_, m_key, n_pc, out_path) in enumerate(pending_jobs, start=1):
            res = train_and_eval_single_run(
                method_key=m_key,
                n_per_class=n_pc,
                X_train_full=X_tr_full,
                y_train_full=y_tr_full,
                X_test=X_te,
                y_test=y_te,
                fine_to_coarse=meta["fine_to_coarse"],
                subset_indices=subsets[n_pc],
                protos=protos,
                channels=channels,
                max_batch_size=max_batch_size,
                base_epochs=base_epochs,
                min_opt_steps=min_opt_steps,
                lr=lr,
                weight_decay=weight_decay,
                use_fd=use_fd,
                fd_step=fd_step,
                fd_curv_step=fd_curv_step,
                seed=seed,
            )
            tmp_p = out_path.with_suffix(".json.tmp")
            tmp_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
            os.replace(tmp_p, out_path)
            results[m_key][n_pc] = res
            if verbose:
                print(
                    f"  [{cached_count + idx_j:3d}/{total_jobs}] {m_key:<10s} n={n_pc:3d} -> "
                    f"TeTop1={res['test_top1']:5.2f}% TeTop5={res['test_top5']:5.2f}% "
                    f"20-Sup={res['test_coarse']:5.2f}% ({res['train_time_s']:.1f}s)",
                    flush=True,
                )
        return results

    # Release large tensors in orchestrator before launching worker subprocesses
    del X_tr_full, y_tr_full, X_te, y_te, meta

    # Longest-Processing-Time-First (LPT) ordering minimizes makespan
    pending_jobs.sort(key=lambda item: item[0], reverse=True)
    cpu_cnt = os.cpu_count() or 8
    core_budget = min(cpu_cnt, 48) if max_cores is None else max(1, int(max_cores))
    # 12 concurrent workers x 4 threads saturates 32-core / 64-thread CPUs cleanly without L3 thrashing
    worker_cap = max(1, min(12, core_budget // 4)) if max_concurrent is None else max(1, int(max_concurrent))

    cfg_path = c_root / "run_config.json"
    cfg_path.write_text(json.dumps({**run_cfg, "samples_per_class": n_list}, indent=1), encoding="utf-8")

    # Build PYTHONPATH so worker subprocesses always find src/diffgeom even outside editable installs
    pkg_src = str(Path(__file__).resolve().parents[1])
    base_env = os.environ.copy()
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{pkg_src}{os.pathsep}{existing_pp}" if existing_pp else pkg_src
    base_env["KMP_BLOCKTIME"] = "0"

    active: list[tuple[subprocess.Popen[str], str, int, int, Path]] = []
    used_cores = 0
    done_count = cached_count
    t_wall0 = time.perf_counter()

    if verbose:
        print(
            f"  Scheduling {len(pending_jobs)} jobs (LPT) | core_budget={core_budget}, max_concurrent={worker_cap}",
            flush=True,
        )

    queue = list(pending_jobs)
    while queue or active:
        # Launch next fitting jobs from queue
        launched = True
        while launched and queue and len(active) < worker_cap:
            launched = False
            for q_idx, (est_c, m_key, n_pc, out_path) in enumerate(queue):
                req_thr = _select_job_threads(est_c, core_budget)
                # If no jobs are running, always allow launch clamped to core_budget
                if active and (used_cores + req_thr > core_budget):
                    # Check if a smaller thread fit is still viable when remaining cores >= 4
                    if (core_budget - used_cores) >= 4 and est_c < 9000.0:
                        req_thr = core_budget - used_cores
                    else:
                        continue
                else:
                    req_thr = min(req_thr, core_budget - used_cores) if active else min(req_thr, core_budget)

                queue.pop(q_idx)
                env = base_env.copy()
                env["OMP_NUM_THREADS"] = str(req_thr)
                env["MKL_NUM_THREADS"] = str(req_thr)
                env["OPENBLAS_NUM_THREADS"] = str(req_thr)
                cmd = [
                    sys.executable,
                    "-m",
                    "diffgeom.data_ablation",
                    "--config",
                    str(cfg_path),
                    "--method",
                    m_key,
                    "--n-per-class",
                    str(n_pc),
                    "--output",
                    str(out_path),
                    "--threads",
                    str(req_thr),
                ]
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                active.append((proc, m_key, n_pc, req_thr, out_path))
                used_cores += req_thr
                launched = True
                break

        # Poll active workers
        still_active: list[tuple[subprocess.Popen[str], str, int, int, Path]] = []
        any_done = False
        for proc, m_key, n_pc, req_thr, out_path in active:
            rc = proc.poll()
            if rc is None:
                still_active.append((proc, m_key, n_pc, req_thr, out_path))
                continue
            any_done = True
            used_cores -= req_thr
            out_s, err_s = proc.communicate()
            if rc != 0:
                for p_rem, *_ in still_active:
                    p_rem.terminate()
                raise RuntimeError(
                    f"Worker failed for ({m_key}, n={n_pc}) with exit code {rc}.\n"
                    f"STDOUT:\n{out_s}\nSTDERR:\n{err_s}"
                )
            res = json.loads(out_path.read_text(encoding="utf-8"))
            results[m_key][n_pc] = res
            done_count += 1
            if verbose:
                elap = (time.perf_counter() - t_wall0) / 60.0
                print(
                    f"  [{done_count:3d}/{total_jobs} | {elap:5.1f}m] {m_key:<10s} n={n_pc:3d} (thr={req_thr:2d}) -> "
                    f"Tr={res['train_top1']:5.1f}% Te1={res['test_top1']:5.2f}% Te5={res['test_top5']:5.2f}% "
                    f"20S={res['test_coarse']:5.2f}% ({res['train_time_s']:.1f}s)",
                    flush=True,
                )
        active = still_active
        if not any_done and active:
            time.sleep(0.4)

    if verbose:
        print(f"Completed all {total_jobs} runs in {(time.perf_counter() - t_wall0) / 60.0:.2f} min.", flush=True)
    return results


def _worker_cli() -> None:
    parser = argparse.ArgumentParser(description="Single-job CIFAR-100 data ablation worker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--n-per-class", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    X_tr_full, y_tr_full, X_te, y_te, meta = get_cifar100_dataset(
        n_train=None, n_test=cfg["n_test"], seed=cfg["data_seed"], dtype=torch.float32, return_meta=True
    )
    subsets = build_nested_cifar100_indices(
        y_tr_full, samples_per_class=cfg["samples_per_class"], seed=cfg["data_seed"]
    )
    res = train_and_eval_single_run(
        method_key=args.method,
        n_per_class=args.n_per_class,
        X_train_full=X_tr_full,
        y_train_full=y_tr_full,
        X_test=X_te,
        y_test=y_te,
        fine_to_coarse=meta["fine_to_coarse"],
        subset_indices=subsets[args.n_per_class],
        channels=tuple(cfg["channels"]),
        max_batch_size=cfg["max_batch_size"],
        base_epochs=cfg["base_epochs"],
        min_opt_steps=cfg["min_opt_steps"],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        use_fd=cfg["use_fd"],
        fd_step=cfg["fd_step"],
        fd_curv_step=cfg["fd_curv_step"],
        seed=cfg["seed"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = args.output.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.replace(tmp_p, args.output)


def method_specs_as_dicts() -> list[dict[str, Any]]:
    """Export METHOD_SPECS as plain dictionaries for serialization/table rendering."""
    return [asdict(s) for s in METHOD_SPECS]


if __name__ == "__main__":
    _worker_cli()
