"""Unified 6-experiment multimodal benchmark engine replicating CIFAR-100 Notebooks 13-18 on tabular & time-series."""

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
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from .continual import (
    _append_orthonormal_basis,
    build_simplex_etf_prototypes,
    build_split_cifar100_tasks,
    compute_cl_summary_metrics,
)
from .data_ablation import (
    BELT_FIBERS,
    BW_ANCHOR_BASE,
    BW_FIBERS_WIDE,
    BW_TEMP_BASE,
    build_all_prototypes,
    compute_objective_loss,
    predict_objective_scores,
)
from .datasets_multimodal import (
    DATASET_SPECS,
    IMAGE_CORRUPTION_GROUPS,
    IMAGE_CORRUPTIONS,
    TABULAR_CORRUPTION_GROUPS,
    TABULAR_CORRUPTIONS,
    TS_CORRUPTION_GROUPS,
    TS_CORRUPTIONS,
    apply_modality_corruption,
    build_modality_synthetic_ood,
    load_multimodal_dataset,
)
from .fewshot import (
    FS_METHOD_SPECS,
    _cos_ce_logits,
    _filter_and_remap,
    _sym2_log_vec,
    evaluate_episodic_fewshot,
    evaluate_retrieval_and_manifold_quality,
)
from .geometry import (
    _sym2_inv_sqrt_analytic,
    bures_wasserstein_loss,
    bures_wasserstein_loss_from_metric,
    compute_beltrami_coeff,
    compute_bures_wasserstein_dist_sq,
    compute_bures_wasserstein_matched_dist_sq,
    compute_canonical_2frame,
    compute_grassmann_chordal_dist_sq,
    compute_pca_tangent_basis,
    compute_poincare_dist_sq,
    hybrid_ce_bw_flatness_loss,
    sample_stiefel_2frame,
)
from .label_noise import (
    GCE_Q_DEFAULT,
    LN_METHOD_BY_KEY,
    LN_METHOD_SPECS,
    NOISE_REGIME_BY_KEY,
    NOISE_REGIMES,
    _noise_detection_auroc,
    generalized_cross_entropy_loss,
    inject_label_noise,
    symmetric_cross_entropy_loss,
)
from .models_multimodal import build_modality_model
from .robustness import (
    ROB_METHOD_SPECS,
    _extract_ood_score_dict,
    _fit_mahalanobis_params,
    _mahalanobis_id_score,
    compute_ece_and_calibration,
    compute_ood_metrics,
    differentiable_decision_scores,
    fit_temperature_scaler,
)

# ---------------------------------------------------------------------------
# Experiment Method Registries (concise high-signal sets mirroring NB 13-18)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MMAblMethodSpec:
    key: str
    short: str
    family: str
    stencil: str
    color: str


MM_ABL_SPECS: tuple[MMAblMethodSpec, ...] = (
    MMAblMethodSpec("ce", "Cross-Entropy", "Baseline", "1N", "#1f77b4"),
    MMAblMethodSpec("ce_ls", "CE + LS(0.1)", "Baseline", "1N", "#6baed6"),
    MMAblMethodSpec("bw_192", "BW (192)", "Pure Geom", "3N", "#e6550d"),
    MMAblMethodSpec("bw_combo5n", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    MMAblMethodSpec("grass", "Grassmannian", "Pure Geom", "3N", "#d62728"),
    MMAblMethodSpec("plucker", "Plucker Biv.", "Pure Geom", "3N", "#17becf"),
    MMAblMethodSpec("beltrami", "Beltrami Shear", "Pure Geom", "3N", "#393b79"),
    MMAblMethodSpec("ce_bw_flat", "CE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    MMAblMethodSpec("ce_gauss_beltrami", "CE + Gauss/Belt", "Hybrid", "3N", "#00a896"),
)
MM_ABL_BY_KEY = {s.key: s for s in MM_ABL_SPECS}


@dataclass(frozen=True)
class MMCLMethodSpec:
    key: str
    short: str
    group: str
    uses_replay: bool
    stencil: str
    color: str


MM_CL_SPECS: tuple[MMCLMethodSpec, ...] = (
    MMCLMethodSpec("ce_global", "CE Global", "A: Replay-Free", False, "1N", "#1f77b4"),
    MMCLMethodSpec("ce_masked", "CE Masked", "A: Replay-Free", False, "1N", "#6baed6"),
    MMCLMethodSpec("etf_ce_masked", "Simplex-ETF CE", "A: Replay-Free", False, "1N", "#9e9ac8"),
    MMCLMethodSpec("bw192_local", "BW-192 Local", "A: Replay-Free", False, "3N", "#e6550d"),
    MMCLMethodSpec("ce_ewc", "CE + EWC", "B: Param-Manifold", False, "1N", "#2ca02c"),
    MMCLMethodSpec("ce_ogd", "CE + OGD", "B: Param-Manifold", False, "1N", "#74c476"),
    MMCLMethodSpec("hybrid_gb_geom_ogd", "Hyb-GB + GeomCL", "B: Param-Manifold", False, "3N", "#3182bd"),
    MMCLMethodSpec("ce_er", "CE + ER", "C: Tiny Replay", True, "1N", "#ff7f0e"),
    MMCLMethodSpec("ce_derpp", "CE + DER++", "C: Tiny Replay", True, "1N", "#8c564b"),
    MMCLMethodSpec("hybrid_bw_metric_kd", "Hyb-BW + MetricKD", "C: Tiny Replay", True, "5N", "#c51b7d"),
    MMCLMethodSpec("hybrid_gb_tangent_kd", "Hyb-GB + TangentKD", "C: Tiny Replay", True, "3N", "#00a896"),
)
MM_CL_BY_KEY = {s.key: s for s in MM_CL_SPECS}

# Calibrated input-gradient penalty and 5N flatness scales per smooth architecture
# (keeps init regularizer terms in the ~0.2-0.5 balanced ratio of CIFAR-100 SimpleCifarCNN)
_GRADPEN_LAMBDA_BY_ARCH: dict[str, float] = {
    "image_2dcnn": 1.00,
    "image_2dcnn_tiny": 1.00,
    "tabular_resnet_plr": 0.08,
    "tabular_resnet_plr_tiny": 0.08,
    "ts_1dcnn": 0.50,
    "ts_1dcnn_tiny": 0.50,
    "ts_1dcnn_long": 0.50,
    "ts_1dcnn_long_tiny": 0.50,
    "ts_patchtst": 0.20,
    "ts_patchtst_tiny": 0.20,
}
_HYBRID_FLAT_WEIGHT_BY_ARCH: dict[str, float] = {
    "image_2dcnn": 0.05,
    "image_2dcnn_tiny": 0.05,
    "tabular_resnet_plr": 0.003,
    "tabular_resnet_plr_tiny": 0.003,
    "ts_1dcnn": 0.004,
    "ts_1dcnn_tiny": 0.004,
    "ts_1dcnn_long": 0.005,
    "ts_1dcnn_long_tiny": 0.005,
    "ts_patchtst": 0.015,
    "ts_patchtst_tiny": 0.015,
}
_COMBO5N_FLAT_WEIGHT_BY_ARCH: dict[str, float] = {
    "image_2dcnn": 0.50,
    "image_2dcnn_tiny": 0.50,
    "tabular_resnet_plr": 0.08,
    "tabular_resnet_plr_tiny": 0.08,
    "ts_1dcnn": 0.10,
    "ts_1dcnn_tiny": 0.10,
    "ts_1dcnn_long": 0.12,
    "ts_1dcnn_long_tiny": 0.12,
    "ts_patchtst": 0.35,
    "ts_patchtst_tiny": 0.35,
}

# Standardized white-box perturbation radii (in z-score feature units)
MM_LINF_EPSILONS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.35)
MM_L2_EPSILONS: tuple[float, ...] = (0.0, 0.25, 0.50, 1.00, 2.00)


# ---------------------------------------------------------------------------
# Shared Helpers (Model Width, Loss Dispatch, Scoring, Tree Anchor)
# ---------------------------------------------------------------------------


def _backbone_param_list(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return all backbone parameters (everything outside ``head.*``), architecture-agnostic."""
    return [p for name, p in model.named_parameters() if not name.startswith("head.")]


def _project_backbone_step_mm(
    model: torch.nn.Module,
    prev_feat_params: list[torch.Tensor],
    ogd_Q: torch.Tensor,
) -> None:
    """Project the realized AdamW backbone step onto the orthogonal complement of ``ogd_Q``."""
    with torch.no_grad():
        feat_params = _backbone_param_list(model)
        delta = torch.cat([(p.detach() - p0).reshape(-1) for p, p0 in zip(feat_params, prev_feat_params, strict=True)])
        delta_proj = delta - ogd_Q @ (ogd_Q.T @ delta)
        off = 0
        for p, p0 in zip(feat_params, prev_feat_params, strict=True):
            n_el = p.numel()
            p.copy_(p0 + delta_proj[off : off + n_el].reshape_as(p))
            off += n_el


def _extract_backbone_metric_fibers(
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    h: float = 1e-3,
    batch_size: int = 256,
) -> torch.Tensor:
    """Differentiable or eval-mode fibered 2D pullback metric g_feat(x) of shape (N, feat_dim//2, 2, 2)."""
    in_shape = X.shape[1:]
    q_dirs = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *in_shape)
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)[None, None, :, :]
    chunks = []
    for i in range(0, X.shape[0], batch_size):
        xb = X[i : i + batch_size]
        nb = xb.shape[0]
        X_3N = torch.cat([xb, xb + h * q_dirs[0], xb + h * q_dirs[1]], dim=0)
        H = model.features(X_3N).reshape(3, nb, -1)
        h0 = H[0]
        k_fib = h0.shape[-1] // 2
        J = torch.stack(
            [(H[1, :, : 2 * k_fib] - h0[:, : 2 * k_fib]) / h, (H[2, :, : 2 * k_fib] - h0[:, : 2 * k_fib]) / h],
            dim=-1,
        )
        Jf = J.reshape(nb, k_fib, 2, 2)
        chunks.append(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2)
    return torch.cat(chunks, dim=0)


def _method_out_dim(method_key: str, n_classes: int) -> int:
    if method_key in ("ce", "ce_ls", "ce_gradpen", "cos_ce", "gce", "sce", "ce_global", "ce_masked", "ce_ewc", "ce_ogd", "ce_er", "ce_derpp"):
        return n_classes
    if method_key == "etf_ce_masked":
        return n_classes  # head unused; features compared against fixed ETF
    if method_key in ("bw_192", "bw_combo5n", "bw192_local"):
        return 2 * BW_FIBERS_WIDE
    if method_key in ("grass", "plucker"):
        return 2 * n_classes
    if method_key == "beltrami":
        return 4 * BELT_FIBERS
    if method_key in ("ce_bw_flat", "gce_bw_flat", "hybrid_bw_metric_kd"):
        return n_classes + 2 * BW_FIBERS_WIDE
    if method_key in ("ce_gauss_beltrami", "hybrid_gb_geom_ogd", "hybrid_gb_tangent_kd"):
        return 3 * n_classes + 4 * BELT_FIBERS
    raise ValueError(f"Unknown multimodal method key: {method_key}")


def _make_frame_and_pca(X: torch.Tensor, need_pca: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    d0 = int(math.prod(X.shape[1:]))
    frame_2d = compute_canonical_2frame(X) * math.sqrt(float(d0))
    pca_b = compute_pca_tangent_basis(X, rank=min(32, d0)) if need_pca else None
    return frame_2d, pca_b


def _compute_mm_loss(
    method_key: str,
    model: torch.nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    pca_b: torch.Tensor | None,
    n_classes: int,
    reg_gen: torch.Generator | None,
    arch: str = "tabular_resnet_plr",
    ls_eps: float = 0.10,
) -> torch.Tensor:
    if method_key == "ce_ls":
        return F.cross_entropy(model(xb), yb, label_smoothing=ls_eps)
    if method_key == "cos_ce":
        return F.cross_entropy(_cos_ce_logits(model, xb), yb)
    if method_key == "ce_gradpen":
        xb_req = xb.detach().clone().requires_grad_(True)
        l_ce = F.cross_entropy(model(xb_req), yb)
        gx = torch.autograd.grad(l_ce, xb_req, create_graph=True)[0] * float(xb.shape[0])
        l_gp = gx.reshape(xb.shape[0], -1).pow(2).sum(dim=-1).mean()
        lam = _GRADPEN_LAMBDA_BY_ARCH.get(arch, 0.20)
        return l_ce + lam * l_gp
    if method_key == "gce":
        return generalized_cross_entropy_loss(model(xb), yb, q=GCE_Q_DEFAULT)
    if method_key == "sce":
        a, b = (6.0, 0.1) if n_classes >= 50 else (1.0, 0.5)
        return symmetric_cross_entropy_loss(model(xb), yb, alpha=a, beta=b)
    if method_key == "gce_bw_flat":
        nb = xb.shape[0]
        q_cur = sample_stiefel_2frame(frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=reg_gen)
        in_shape = xb.shape[1:]
        q_dirs = q_cur.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *in_shape)
        h_f = 2e-2
        X_5N = torch.cat([xb, xb + h_f * q_dirs[0], xb - h_f * q_dirs[0], xb + h_f * q_dirs[1], xb - h_f * q_dirs[1]], dim=0)
        Z = model(X_5N).reshape(5, nb, -1)
        z0, zp1, zm1, zp2, zm2 = Z[0], Z[1], Z[2], Z[3], Z[4]
        loss_gce = generalized_cross_entropy_loss(z0[:, :n_classes], yb, q=GCE_Q_DEFAULT)
        d1 = (zp1[:, n_classes:] - zm1[:, n_classes:]) / (2.0 * h_f)
        d2 = (zp2[:, n_classes:] - zm2[:, n_classes:]) / (2.0 * h_f)
        J_bw = torch.stack([d1, d2], dim=-1)
        h11 = (zp1[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm1[:, n_classes:]) / (h_f * h_f)
        h22 = (zp2[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm2[:, n_classes:]) / (h_f * h_f)
        flat_loss = 0.5 * (h11.pow(2).mean() + h22.pow(2).mean())
        p_bw = protos["bw_192"]
        k_fib = int(p_bw.shape[1])
        J_f = J_bw.reshape(nb, k_fib, 2, 2)
        eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)[None, None]
        g_fib = torch.einsum("nkai,nkaj->nkij", J_f, J_f) + 1e-6 * eye2
        t_96 = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
        a_96 = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
        loss_bw, _ = bures_wasserstein_loss_from_metric(
            g_fib, yb, p_bw, temperature=t_96, anchor_weight=a_96, label_smoothing=0.10, barycenter_weight=0.0
        )
        gce_scale = float(n_classes) ** float(GCE_Q_DEFAULT)
        fw = _HYBRID_FLAT_WEIGHT_BY_ARCH.get(arch, 0.01)
        return gce_scale * loss_gce + 0.20 * loss_bw + fw * flat_loss
    if method_key == "ce_bw_flat":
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
            use_fd=True,
            h_flat=2e-2,
            bw_weight=0.20,
            flatness_weight=_HYBRID_FLAT_WEIGHT_BY_ARCH.get(arch, 0.01),
            temperature=t_96,
            anchor_weight=a_96,
            label_smoothing=0.10,
            barycenter_weight=0.0,
            slice_jitter=0.15,
            pca_basis=pca_b,
            random_slice_sign=True,
            generator=reg_gen,
        )[0]
    if method_key == "bw_combo5n":
        t_96 = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
        a_96 = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
        return bures_wasserstein_loss(
            model,
            xb,
            yb,
            protos["bw_192"],
            frame_2d=frame_2d,
            metric_mode="euclidean",
            use_fd=True,
            h=1e-3,
            temperature=t_96,
            anchor_weight=a_96,
            flatness_weight=_COMBO5N_FLAT_WEIGHT_BY_ARCH.get(arch, 0.15),
            h_flat=2e-2,
            slice_jitter=0.15,
            pca_basis=pca_b,
            random_slice_sign=True,
            label_smoothing=0.10,
            barycenter_weight=0.25,
            generator=reg_gen,
        )[0]
    return compute_objective_loss(
        method_key,
        model,
        xb,
        yb,
        frame_2d=frame_2d,
        protos=protos,
        pca_basis_32=pca_b,
        use_fd=True,
        fd_step=1e-3,
        fd_curv_step=2e-2,
        n_classes=n_classes,
        reg_generator=reg_gen,
    )


def _batched_scores(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    eval_bs: int = 512,
) -> torch.Tensor:
    pred_key = (
        "ce"
        if method_key in ("ce", "ce_ls", "ce_gradpen", "gce", "sce")
        else ("ce_bw_flat" if method_key == "gce_bw_flat" else method_key)
    )
    parts = []
    with torch.no_grad():
        for i in range(0, X.shape[0], eval_bs):
            xb = X[i : i + eval_bs]
            if method_key == "cos_ce":
                parts.append(_cos_ce_logits(model, xb).cpu())
            else:
                parts.append(predict_objective_scores(pred_key, model, xb, frame_2d=frame_2d, protos=protos).cpu())
    return torch.cat(parts, dim=0)


def _aux_geom_score_mm(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    n_classes: int,
    fd_step: float = 1e-3,
    eval_bs: int = 512,
) -> torch.Tensor | None:
    if method_key not in ("ce_bw_flat", "gce_bw_flat", "ce_gauss_beltrami"):
        return None
    parts = []
    in_shape = X.shape[1:]
    q_dirs = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *in_shape)
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)
    with torch.no_grad():
        for i in range(0, X.shape[0], eval_bs):
            xb = X[i : i + eval_bs]
            nb = xb.shape[0]
            X_3N = torch.cat([xb, xb + fd_step * q_dirs[0], xb + fd_step * q_dirs[1]], dim=0)
            Z = model(X_3N).reshape(3, nb, -1)
            J_all = torch.stack([(Z[1] - Z[0]) / fd_step, (Z[2] - Z[0]) / fd_step], dim=-1)
            if method_key in ("ce_bw_flat", "gce_bw_flat"):
                p_bw = protos["bw_192"]
                k_fib = int(p_bw.shape[1])
                Jf = J_all[:, n_classes:, :].reshape(nb, k_fib, 2, 2)
                gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
                parts.append((-compute_bures_wasserstein_dist_sq(gf, p_bw)).max(dim=-1).values.cpu())
            else:
                J_gr = J_all[:, n_classes : 3 * n_classes, :]
                J_be = J_all[:, 3 * n_classes :, :]
                g_gr = torch.einsum("nmi,nmj->nij", J_gr, J_gr) + 1e-6 * eye2[None]
                U = torch.einsum("nmi,nij->nmj", J_gr, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                s_gr = (-compute_grassmann_chordal_dist_sq(U, protos["grass"])).max(dim=-1).values
                J_bf = J_be.reshape(nb, BELT_FIBERS, 4, 2)
                g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
                s_be = (-compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), protos["beltrami"])).max(dim=-1).values
                parts.append((7.0 * s_gr + 0.20 * s_be).cpu())
    return torch.cat(parts, dim=0)


def _eval_cls_metrics(scores: torch.Tensor, y_true: torch.Tensor) -> dict[str, float]:
    preds = scores.argmax(dim=-1)
    y_cpu = y_true.cpu()
    top1 = float((preds == y_cpu).float().mean().item() * 100.0)
    k5 = min(5, scores.shape[1])
    top5 = float((torch.topk(scores, k=k5, dim=-1).indices == y_cpu[:, None]).any(dim=-1).float().mean().item() * 100.0)
    mf1 = float(f1_score(y_cpu.numpy(), preds.numpy(), average="macro", zero_division=0) * 100.0)
    top2 = torch.topk(scores.to(torch.float32), k=min(2, scores.shape[1]), dim=-1).values
    margins = (top2[:, 0] - top2[:, 1]) if top2.shape[1] >= 2 else top2[:, 0]
    corr = (preds == y_cpu).numpy().astype(np.int32)
    auroc = float(roc_auc_score(corr, margins.numpy())) if (corr.any() and (corr == 0).any()) else 0.5
    return {"top1": top1, "top5": top5, "macro_f1": mf1, "margin_auroc": auroc}


def _train_model_epochs(
    method_key: str,
    arch: str,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    n_classes: int,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    pca_b: torch.Tensor | None,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    modality: str,
    seed: int,
    ls_eps: float = 0.10,
    eval_cb: Any = None,
    ckpt_epochs: set[int] | None = None,
) -> tuple[torch.nn.Module, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dim = _method_out_dim(method_key, n_classes)
    model = build_modality_model(arch, tuple(X_tr.shape[1:]), out_dim=out_dim, seed=seed, dtype=X_tr.dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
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
            xb, yb = X_tr[idx_b], y_tr[idx_b]
            opt.zero_grad(set_to_none=True)
            loss = _compute_mm_loss(
                method_key,
                model,
                xb,
                yb,
                frame_2d,
                protos,
                pca_b,
                n_classes=n_classes,
                reg_gen=g_reg,
                arch=arch,
                ls_eps=ls_eps,
            )
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        last_loss = ep_loss / max(nb, 1)
        if eval_cb is not None and ckpt_epochs is not None and ep in ckpt_epochs:
            model.eval()
            eval_cb(ep, model)
    return model, last_loss, time.perf_counter() - t0


def _fit_eval_hgb_tree(X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor, seed: int = 7) -> Any:
    """Fit classical sklearn HistGradientBoostingClassifier anchor on tabular data."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_iter=150, max_depth=8, learning_rate=0.08, l2_regularization=1.0, random_state=seed
    )
    clf.fit(X_tr.cpu().numpy(), y_tr.cpu().numpy())
    probs = clf.predict_proba(X_te.cpu().numpy())
    # Align probability columns if a class was absent in tiny subsets
    n_cls = int(max(y_tr.max().item(), y_te.max().item())) + 1
    full_p = np.zeros((len(y_te), n_cls), dtype=np.float32)
    full_p[:, clf.classes_] = probs
    return clf, torch.tensor(full_p, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Experiment 1: Data-Scaling Ablation (Mirrors Notebook 13)
# ---------------------------------------------------------------------------


def build_nested_multimodal_subsets(
    y_train: torch.Tensor,
    points: Sequence[int],
    is_pct: bool,
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Build strictly nested subsets (either exact n/class balanced or stratified % for imbalanced datasets)."""
    y_np = y_train.cpu().numpy()
    n_cls = int(y_np.max()) + 1
    rng = np.random.RandomState(seed)
    per_c = []
    for c in range(n_cls):
        ic = np.flatnonzero(y_np == c)
        rng.shuffle(ic)
        per_c.append(ic)

    out: dict[int, np.ndarray] = {}
    for pt in sorted({int(p) for p in points}):
        parts = []
        for c in range(n_cls):
            ic = per_c[c]
            if len(ic) == 0:
                continue
            if is_pct:
                take = max(1, min(len(ic), round(len(ic) * float(pt) / 100.0)))
            else:
                take = min(len(ic), pt)
            parts.append(ic[:take])
        chosen = np.concatenate(parts)
        rng_s = np.random.RandomState(seed + 1009 * pt)
        rng_s.shuffle(chosen)
        out[pt] = chosen
    return out


def run_single_mm_ablation(
    dataset_key: str,
    method_key: str,
    point: int,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
    data_seed: int = 42,
) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_key]
    X_tr_all, y_tr_all = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    n_classes = int(y_tr_all.max().item()) + 1

    subsets = build_nested_multimodal_subsets(y_tr_all, spec.ablation_points, is_pct=spec.ablation_is_pct, seed=data_seed)
    idx = subsets[point]
    X_sub, y_sub = X_tr_all[torch.as_tensor(idx, dtype=torch.long)], y_tr_all[torch.as_tensor(idx, dtype=torch.long)]

    if method_key == "hgb_tree":
        t0 = time.perf_counter()
        _, probs = _fit_eval_hgb_tree(X_sub, y_sub, X_te, y_te, seed=seed)
        te_m = _eval_cls_metrics(torch.log(probs.clamp(min=1e-7)), y_te)
        return {
            "method": "hgb_tree",
            "point": int(point),
            "n_train": len(y_sub),
            "test_top1": te_m["top1"],
            "test_top5": te_m["top5"],
            "test_macro_f1": te_m["macro_f1"],
            "train_top1": float("nan"),
            "gen_gap": float("nan"),
            "margin_auroc": te_m["margin_auroc"],
            "train_time_s": time.perf_counter() - t0,
        }

    base_ep = spec.epochs if epochs_override is None else int(epochs_override)
    bs_eff = min(spec.batch_size, len(y_sub))
    steps_per_ep = math.ceil(len(y_sub) / bs_eff)
    min_steps = 300 if epochs_override is None else 1
    epochs = max(base_ep, min(120, math.ceil(min_steps / max(steps_per_ep, 1))))

    frame_2d, pca_b = _make_frame_and_pca(X_sub, need_pca=(method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami")))
    protos = build_all_prototypes(n_classes=n_classes, dtype=X_sub.dtype)

    model, last_loss, dt = _train_model_epochs(
        method_key=method_key,
        arch=spec.arch if arch_override is None else arch_override,
        X_tr=X_sub,
        y_tr=y_sub,
        n_classes=n_classes,
        frame_2d=frame_2d,
        protos=protos,
        pca_b=pca_b,
        epochs=epochs,
        batch_size=spec.batch_size,
        lr=spec.lr,
        weight_decay=1e-4,
        modality=spec.modality,
        seed=seed,
    )
    model.eval()
    sc_te = _batched_scores(method_key, model, X_te, frame_2d, protos)
    te_m = _eval_cls_metrics(sc_te, y_te)
    sc_tr = _batched_scores(method_key, model, X_sub[: min(4000, len(y_sub))], frame_2d, protos)
    tr_top1 = float((sc_tr.argmax(-1) == y_sub[: min(4000, len(y_sub))]).float().mean().item() * 100.0)
    return {
        "method": method_key,
        "point": int(point),
        "n_train": len(y_sub),
        "epochs": int(epochs),
        "train_top1": tr_top1,
        "test_top1": te_m["top1"],
        "test_top5": te_m["top5"],
        "test_macro_f1": te_m["macro_f1"],
        "gen_gap": tr_top1 - te_m["top1"],
        "margin_auroc": te_m["margin_auroc"],
        "final_loss": float(last_loss),
        "train_time_s": float(dt),
    }


# ---------------------------------------------------------------------------
# Experiment 2: Split Continual Learning (Mirrors Notebook 14)
# ---------------------------------------------------------------------------


def run_single_mm_continual(
    dataset_key: str,
    method_key: str,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
    task_seed: int = 42,
) -> dict[str, Any]:
    """Run one Split Continual Learning arm on any tabular or time-series dataset."""
    spec = DATASET_SPECS[dataset_key]
    X_tr, y_tr_raw = bundle["X_train"], bundle["y_train"]
    X_te, y_te_raw = bundle["X_test"], bundle["y_test"]
    n_classes = int(y_tr_raw.max().item()) + 1
    n_tasks = spec.n_cl_tasks
    epochs_per_task = spec.cl_epochs_per_task if epochs_override is None else int(epochs_override)
    exemplars_per_class = 5 if n_classes >= 50 else 15

    # Build contiguous task class bounds (handles both divisible and non-divisible n_classes, e.g. 11 / 5)
    if n_classes % n_tasks == 0:
        _, inv_map = build_split_cifar100_tasks(n_classes=n_classes, n_tasks=n_tasks, seed=task_seed)
        c_per = n_classes // n_tasks
        task_bounds = [(t * c_per, (t + 1) * c_per) for t in range(n_tasks)]
    else:
        rng_t = np.random.RandomState(task_seed)
        perm_c = rng_t.permutation(n_classes).tolist()
        inv_map = [0] * n_classes
        for new_i, orig_c in enumerate(perm_c):
            inv_map[orig_c] = new_i
        base_sz, rem = divmod(n_classes, n_tasks)
        task_bounds = []
        cur_c = 0
        for t in range(n_tasks):
            sz = base_sz + (1 if t >= n_tasks - rem else 0)
            task_bounds.append((cur_c, cur_c + sz))
            cur_c += sz
    inv_t = torch.as_tensor(inv_map, dtype=torch.long)
    y_tr = inv_t[y_tr_raw]
    y_te = inv_t[y_te_raw]

    # Build canonical 2D slice strictly on Task 1 training data (zero future-task leakage!)
    t1_hi = task_bounds[0][1]
    t1_mask = y_tr < t1_hi
    frame_2d, pca_b = _make_frame_and_pca(X_tr[t1_mask], need_pca=(method_key in ("hybrid_gb_geom_ogd", "hybrid_bw_metric_kd", "hybrid_gb_tangent_kd")))
    protos = build_all_prototypes(n_classes=n_classes, dtype=X_tr.dtype)

    arch = spec.arch if arch_override is None else arch_override
    out_dim = _method_out_dim(method_key, n_classes)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_modality_model(arch, tuple(X_tr.shape[1:]), out_dim=out_dim, seed=seed, dtype=X_tr.dtype)
    feat_dim = int(model.feat_dim)
    etf_protos = build_simplex_etf_prototypes(n_classes=n_classes, feat_dim=feat_dim, seed=0, dtype=X_tr.dtype) if method_key == "etf_ce_masked" else None

    # Task-1 mechanistic drift probe subset
    t1_te_idx = torch.nonzero(y_te < t1_hi, as_tuple=False).squeeze(-1)[: min(400, int((y_te < t1_hi).sum().item()))]
    X_t1_probe = X_te[t1_te_idx]
    ref_h1: torch.Tensor | None = None
    ref_g1: torch.Tensor | None = None

    cil_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    til_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    auroc_curve: list[float] = []
    t1_cos_curve: list[float] = []
    t1_dbw_curve: list[float] = []

    # Continual-learning state (EWC / OGD / Replay buffers)
    ewc_anchor: list[torch.Tensor] | None = None
    ewc_fim: list[torch.Tensor] | None = None
    ogd_basis: torch.Tensor | None = None
    buf_x: list[torch.Tensor] = []
    buf_y: list[torch.Tensor] = []
    buf_logits: list[torch.Tensor] = []
    buf_geom: list[torch.Tensor] = []

    def _cl_scores(X_in: torch.Tensor) -> torch.Tensor:
        if method_key == "etf_ce_masked":
            assert etf_protos is not None
            parts = []
            with torch.no_grad():
                for j in range(0, X_in.shape[0], 512):
                    h = F.normalize(model.features(X_in[j : j + 512]), p=2, dim=-1)
                    parts.append((12.0 * (h @ etf_protos.T)).cpu())
            return torch.cat(parts, dim=0)
        pkey = "bw_192" if method_key == "bw192_local" else (
            "ce_bw_flat" if method_key == "hybrid_bw_metric_kd" else (
                "ce_gauss_beltrami" if method_key in ("hybrid_gb_geom_ogd", "hybrid_gb_tangent_kd") else "ce"
            )
        )
        return _batched_scores(pkey, model, X_in, frame_2d, protos)

    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)
    t0 = time.perf_counter()

    for t in range(n_tasks):
        lo_c, hi_c = task_bounds[t]
        m_tr = (y_tr >= lo_c) & (y_tr < hi_c)
        Xt, yt = X_tr[m_tr], y_tr[m_tr]
        opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs_per_task, 1))
        bs_eff = min(spec.batch_size, Xt.shape[0])

        X_buf_t = torch.cat(buf_x, dim=0) if buf_x else None
        y_buf_t = torch.cat(buf_y, dim=0) if buf_y else None
        z_buf_t = torch.cat(buf_logits, dim=0) if buf_logits else None
        g_buf_t = torch.cat(buf_geom, dim=0) if buf_geom else None

        for _ep in range(epochs_per_task):
            model.train()
            perm = torch.randperm(Xt.shape[0], generator=g_perm)
            for i in range(0, Xt.shape[0], bs_eff):
                xb, yb = Xt[perm[i : i + bs_eff]], yt[perm[i : i + bs_eff]]
                prev_bb = [p.detach().clone() for p in _backbone_param_list(model)] if ogd_basis is not None else None
                opt.zero_grad(set_to_none=True)

                # Primary current-task loss
                if method_key == "ce_global":
                    loss = F.cross_entropy(model(xb)[:, :hi_c], yb)
                elif method_key in ("ce_masked", "ce_ewc", "ce_ogd"):
                    loss = F.cross_entropy(model(xb)[:, lo_c:hi_c], yb - lo_c)
                elif method_key == "etf_ce_masked":
                    assert etf_protos is not None
                    h = F.normalize(model.features(xb), p=2, dim=-1)
                    sc = 12.0 * (h @ etf_protos[lo_c:hi_c].T)
                    loss = F.cross_entropy(sc, yb - lo_c)
                elif method_key == "bw192_local":
                    p_loc = protos["bw_192"][lo_c:hi_c]
                    k_f = int(p_loc.shape[1])
                    in_s = xb.shape[1:]
                    qd = frame_2d.to(dtype=xb.dtype).T.reshape(2, *in_s)
                    Z3 = model(torch.cat([xb, xb + 1e-3 * qd[0], xb + 1e-3 * qd[1]], dim=0)).reshape(3, xb.shape[0], -1)
                    J3 = torch.stack([(Z3[1] - Z3[0]) / 1e-3, (Z3[2] - Z3[0]) / 1e-3], dim=-1)
                    Jf = J3.reshape(xb.shape[0], k_f, 2, 2)
                    gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * torch.eye(2)[None, None]
                    loss, _ = bures_wasserstein_loss_from_metric(
                        gf, yb - lo_c, p_loc, temperature=BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE)), anchor_weight=BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
                    )
                elif method_key == "hybrid_gb_geom_ogd":
                    frame_eff = sample_stiefel_2frame(
                        frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=g_reg
                    )
                    qd = frame_eff.to(dtype=xb.dtype).T.reshape(2, *xb.shape[1:])
                    Z3 = model(torch.cat([xb, xb + 1e-3 * qd[0], xb + 1e-3 * qd[1]], dim=0)).reshape(3, xb.shape[0], -1)
                    l_ce = F.cross_entropy(Z3[0, :, lo_c:hi_c], yb - lo_c)
                    J_all = torch.stack([(Z3[1] - Z3[0]) / 1e-3, (Z3[2] - Z3[0]) / 1e-3], dim=-1)
                    J_g = J_all[:, n_classes : 3 * n_classes]
                    J_b = J_all[:, 3 * n_classes :]
                    eye2 = torch.eye(2, dtype=xb.dtype)
                    g_gr = torch.einsum("nmi,nmj->nij", J_g, J_g) + 1e-6 * eye2[None]
                    U_gr = torch.einsum("nmi,nij->nmj", J_g, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                    d2_gr = compute_grassmann_chordal_dist_sq(U_gr, protos["grass"][lo_c:hi_c])
                    det_gr = torch.clamp(g_gr[:, 0, 0] * g_gr[:, 1, 1] - g_gr[:, 0, 1] * g_gr[:, 1, 0], min=1e-8)
                    l_gr = (
                        F.cross_entropy(-0.5 * 14.0 * d2_gr, yb - lo_c)
                        + 0.10 * d2_gr.gather(1, (yb - lo_c).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_gr) ** 2).mean()
                    )
                    J_bf = J_b.reshape(xb.shape[0], BELT_FIBERS, 4, 2)
                    g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
                    d2_be = compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), protos["beltrami"][lo_c:hi_c])
                    det_bf = torch.clamp(g_bf[..., 0, 0] * g_bf[..., 1, 1] - g_bf[..., 0, 1] * g_bf[..., 1, 0], min=1e-8)
                    l_be = (
                        F.cross_entropy(-0.5 * 0.40 * d2_be, yb - lo_c)
                        + 0.02 * d2_be.gather(1, (yb - lo_c).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_bf) ** 2).mean()
                    )
                    loss = l_ce + 0.35 * (0.5 * l_gr + 0.5 * l_be)
                elif method_key in ("ce_er", "ce_derpp"):
                    loss = F.cross_entropy(model(xb)[:, :hi_c], yb)
                    if X_buf_t is not None and y_buf_t is not None:
                        rb_i = torch.randint(0, X_buf_t.shape[0], (min(128, X_buf_t.shape[0]),), generator=g_perm)
                        xr, yr = X_buf_t[rb_i], y_buf_t[rb_i]
                        zr = model(xr)
                        loss = loss + 0.5 * F.cross_entropy(zr[:, :hi_c], yr)
                        if method_key == "ce_derpp" and z_buf_t is not None:
                            loss = loss + 0.25 * F.mse_loss(zr[:, :lo_c], z_buf_t[rb_i][:, :lo_c])
                elif method_key == "hybrid_bw_metric_kd":
                    frame_eff = sample_stiefel_2frame(
                        frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=g_reg
                    )
                    qd = frame_eff.to(dtype=xb.dtype).T.reshape(2, *xb.shape[1:])
                    h_f = 2e-2
                    Z5 = model(torch.cat([xb, xb + h_f * qd[0], xb - h_f * qd[0], xb + h_f * qd[1], xb - h_f * qd[1]], dim=0)).reshape(5, xb.shape[0], -1)
                    z0, zp1, zm1, zp2, zm2 = Z5[0], Z5[1], Z5[2], Z5[3], Z5[4]
                    l_ce = F.cross_entropy(z0[:, :hi_c], yb)
                    J_bw = torch.stack(
                        [(zp1[:, n_classes:] - zm1[:, n_classes:]) / (2.0 * h_f), (zp2[:, n_classes:] - zm2[:, n_classes:]) / (2.0 * h_f)],
                        dim=-1,
                    ).reshape(xb.shape[0], BW_FIBERS_WIDE, 2, 2)
                    g_fib = torch.einsum("nkai,nkaj->nkij", J_bw, J_bw) + 1e-6 * torch.eye(2, dtype=xb.dtype)[None, None]
                    l_bw, _ = bures_wasserstein_loss_from_metric(
                        g_fib,
                        yb - lo_c,
                        protos["bw_192"][lo_c:hi_c],
                        temperature=BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE)),
                        anchor_weight=BW_ANCHOR_BASE / float(BW_FIBERS_WIDE),
                        label_smoothing=0.10,
                    )
                    h11 = (zp1[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm1[:, n_classes:]) / (h_f * h_f)
                    h22 = (zp2[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm2[:, n_classes:]) / (h_f * h_f)
                    fw = _HYBRID_FLAT_WEIGHT_BY_ARCH.get(arch, 0.01)
                    loss = l_ce + 0.20 * l_bw + fw * 0.5 * (h11.pow(2).mean() + h22.pow(2).mean())
                    if X_buf_t is not None and y_buf_t is not None:
                        rb_i = torch.randint(0, X_buf_t.shape[0], (min(128, X_buf_t.shape[0]),), generator=g_perm)
                        xr, yr = X_buf_t[rb_i], y_buf_t[rb_i]
                        zr = model(xr)
                        loss = loss + 0.5 * F.cross_entropy(zr[:, :hi_c], yr)
                        if z_buf_t is not None:
                            loss = loss + 0.25 * F.mse_loss(zr[:, :lo_c], z_buf_t[rb_i][:, :lo_c])
                        if g_buf_t is not None:
                            g_cur = _extract_backbone_metric_fibers(model, xr, frame_2d)
                            loss = loss + compute_bures_wasserstein_matched_dist_sq(g_cur, g_buf_t[rb_i]).mean() / float(g_cur.shape[1])
                elif method_key == "hybrid_gb_tangent_kd":
                    frame_eff = sample_stiefel_2frame(
                        frame_2d, pca_basis=pca_b, slice_jitter=0.15, random_sign=True, generator=g_reg
                    )
                    qd = frame_eff.to(dtype=xb.dtype).T.reshape(2, *xb.shape[1:])
                    Z3 = model(torch.cat([xb, xb + 1e-3 * qd[0], xb + 1e-3 * qd[1]], dim=0)).reshape(3, xb.shape[0], -1)
                    l_ce = F.cross_entropy(Z3[0, :, :hi_c], yb)
                    J_all = torch.stack([(Z3[1] - Z3[0]) / 1e-3, (Z3[2] - Z3[0]) / 1e-3], dim=-1)
                    J_g = J_all[:, n_classes : 3 * n_classes]
                    J_b = J_all[:, 3 * n_classes :]
                    eye2 = torch.eye(2, dtype=xb.dtype)
                    g_gr = torch.einsum("nmi,nmj->nij", J_g, J_g) + 1e-6 * eye2[None]
                    U_gr = torch.einsum("nmi,nij->nmj", J_g, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                    d2_gr = compute_grassmann_chordal_dist_sq(U_gr, protos["grass"][lo_c:hi_c])
                    det_gr = torch.clamp(g_gr[:, 0, 0] * g_gr[:, 1, 1] - g_gr[:, 0, 1] * g_gr[:, 1, 0], min=1e-8)
                    l_gr = (
                        F.cross_entropy(-0.5 * 14.0 * d2_gr, yb - lo_c)
                        + 0.10 * d2_gr.gather(1, (yb - lo_c).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_gr) ** 2).mean()
                    )
                    J_bf = J_b.reshape(xb.shape[0], BELT_FIBERS, 4, 2)
                    g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
                    d2_be = compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), protos["beltrami"][lo_c:hi_c])
                    det_bf = torch.clamp(g_bf[..., 0, 0] * g_bf[..., 1, 1] - g_bf[..., 0, 1] * g_bf[..., 1, 0], min=1e-8)
                    l_be = (
                        F.cross_entropy(-0.5 * 0.40 * d2_be, yb - lo_c)
                        + 0.02 * d2_be.gather(1, (yb - lo_c).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_bf) ** 2).mean()
                    )
                    loss = l_ce + 0.35 * (0.5 * l_gr + 0.5 * l_be)
                    if X_buf_t is not None and y_buf_t is not None:
                        rb_i = torch.randint(0, X_buf_t.shape[0], (min(128, X_buf_t.shape[0]),), generator=g_perm)
                        xr, yr = X_buf_t[rb_i], y_buf_t[rb_i]
                        qd_c = frame_2d.to(dtype=xr.dtype).T.reshape(2, *xr.shape[1:])
                        H3 = model.features(torch.cat([xr, xr + 1e-3 * qd_c[0], xr + 1e-3 * qd_c[1]], dim=0)).reshape(3, xr.shape[0], -1)
                        zr = model.head(H3[0])
                        loss = loss + 0.5 * F.cross_entropy(zr[:, :hi_c], yr)
                        if z_buf_t is not None:
                            loss = loss + 0.25 * F.mse_loss(zr[:, :lo_c], z_buf_t[rb_i][:, :lo_c])
                        if g_buf_t is not None:
                            J_b2 = torch.stack([(H3[1] - H3[0]) / 1e-3, (H3[2] - H3[0]) / 1e-3], dim=-1)
                            gb = torch.einsum("nmi,nmj->nij", J_b2, J_b2) + 1e-6 * eye2[None]
                            U_c = torch.einsum("nmi,nij->nmj", J_b2, _sym2_inv_sqrt_analytic(gb, eps=1e-8))
                            ov = torch.einsum("nmi,nmj->nij", U_c, g_buf_t[rb_i])
                            loss = loss + 0.5 * (2.0 - ov.pow(2).sum(dim=(-1, -2))).clamp(min=0.0).mean()
                else:
                    raise ValueError(f"Unknown CL arm: {method_key}")

                # EWC consolidation penalty
                if ewc_anchor is not None and ewc_fim is not None:
                    ewc_p = sum((f * (p - p0).pow(2)).sum() for p, p0, f in zip(_backbone_param_list(model), ewc_anchor, ewc_fim, strict=True))
                    loss = loss + 200.0 * ewc_p

                loss.backward()
                opt.step()
                if ogd_basis is not None and prev_bb is not None:
                    _project_backbone_step_mm(model, prev_bb, ogd_basis)
            sched.step()

        # Post-task evaluation across all seen tasks 0..t
        model.eval()
        sc_te = _cl_scores(X_te)
        seen_m = y_te < hi_c
        sc_seen = sc_te[seen_m, :hi_c]
        y_seen = y_te[seen_m]
        auroc_curve.append(_eval_cls_metrics(sc_seen, y_seen)["margin_auroc"])
        for tau in range(t + 1):
            t_lo, t_hi = task_bounds[tau]
            m_tau = (y_te >= t_lo) & (y_te < t_hi)
            y_tau = y_te[m_tau]
            cil_mat[t, tau] = float((sc_te[m_tau, :hi_c].argmax(-1) == y_tau).float().mean().item() * 100.0)
            til_mat[t, tau] = float((sc_te[m_tau, t_lo:t_hi].argmax(-1) == (y_tau - t_lo)).float().mean().item() * 100.0)

        # Mechanistic Task-1 backbone feature cosine & d_BW drift
        with torch.no_grad():
            h1 = F.normalize(model.features(X_t1_probe), p=2, dim=-1).cpu()
            g1 = _extract_backbone_metric_fibers(model, X_t1_probe, frame_2d).cpu()
            if ref_h1 is None:
                ref_h1, ref_g1 = h1, g1
            assert ref_g1 is not None
            t1_cos_curve.append(float((h1 * ref_h1).sum(dim=-1).mean().item()))
            t1_dbw_curve.append(float(torch.sqrt(compute_bures_wasserstein_matched_dist_sq(g1, ref_g1).clamp(min=0.0)).mean().item()))

        # Update EWC / OGD / Replay buffers for future tasks
        if t < n_tasks - 1:
            if method_key in ("ce_ewc", "hybrid_gb_geom_ogd"):
                n_f = min(400, Xt.shape[0])
                fim_cur = [torch.zeros_like(p) for p in _backbone_param_list(model)]
                for j in range(0, n_f, 64):
                    model.zero_grad(set_to_none=True)
                    xb_f, yb_f = Xt[j : j + 64], yt[j : j + 64]
                    lf = F.cross_entropy(model(xb_f)[:, lo_c:hi_c], yb_f - lo_c)
                    lf.backward()
                    for acc_f, p in zip(fim_cur, _backbone_param_list(model), strict=True):
                        if p.grad is not None:
                            acc_f.add_(p.grad.detach().pow(2) * (xb_f.shape[0] / float(n_f)))
                ewc_anchor = [p.detach().clone() for p in _backbone_param_list(model)]
                ewc_fim = fim_cur if ewc_fim is None else [a + b for a, b in zip(ewc_fim, fim_cur, strict=True)]

            if method_key in ("ce_ogd", "hybrid_gb_geom_ogd"):
                vecs = []
                n_ogd = min(12, Xt.shape[0])
                for j in range(n_ogd):
                    model.zero_grad(set_to_none=True)
                    xj, yj = Xt[j : j + 1], yt[j : j + 1]
                    sc_j = model(xj)[0, lo_c:hi_c]
                    sc_j[int((yj - lo_c).item())].backward()
                    g_vec = torch.cat([
                        p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel())
                        for p in _backbone_param_list(model)
                    ])
                    vecs.append(g_vec)
                ogd_basis = _append_orthonormal_basis(ogd_basis, vecs)[:, : min(64, 12 * (t + 1))]

            if method_key in ("ce_er", "ce_derpp", "hybrid_bw_metric_kd", "hybrid_gb_tangent_kd"):
                rng_b = np.random.RandomState(seed + 37 * t)
                sel_x, sel_y = [], []
                yt_np = yt.cpu().numpy()
                for c in range(lo_c, hi_c):
                    ic = np.flatnonzero(yt_np == c)
                    if len(ic) == 0:
                        continue
                    pick = rng_b.choice(ic, size=min(exemplars_per_class, len(ic)), replace=False)
                    sel_x.append(Xt[torch.as_tensor(pick, dtype=torch.long)])
                    sel_y.append(yt[torch.as_tensor(pick, dtype=torch.long)])
                xb_s = torch.cat(sel_x, dim=0)
                yb_s = torch.cat(sel_y, dim=0)
                buf_x.append(xb_s)
                buf_y.append(yb_s)
                with torch.no_grad():
                    buf_logits.append(model(xb_s)[:, :n_classes].detach().cpu())
                    if method_key == "hybrid_bw_metric_kd":
                        buf_geom.append(_extract_backbone_metric_fibers(model, xb_s, frame_2d).detach().cpu())
                    elif method_key == "hybrid_gb_tangent_kd":
                        qd = frame_2d.to(dtype=xb_s.dtype).T.reshape(2, *xb_s.shape[1:])
                        H3 = model.features(torch.cat([xb_s, xb_s + 1e-3 * qd[0], xb_s + 1e-3 * qd[1]], dim=0)).reshape(3, xb_s.shape[0], -1)
                        Jb = torch.stack([(H3[1] - H3[0]) / 1e-3, (H3[2] - H3[0]) / 1e-3], dim=-1)
                        gb = torch.einsum("nmi,nmj->nij", Jb, Jb) + 1e-6 * torch.eye(2)[None]
                        Ub = torch.einsum("nmi,nij->nmj", Jb, _sym2_inv_sqrt_analytic(gb, eps=1e-8))
                        buf_geom.append(Ub.detach().cpu())

    cil_sum = compute_cl_summary_metrics(cil_mat.tolist())
    til_sum = compute_cl_summary_metrics(til_mat.tolist())
    return {
        "method": method_key,
        "cil_matrix": cil_mat.tolist(),
        "til_matrix": til_mat.tolist(),
        "cil_avg_curve": [float(np.mean(cil_mat[i, : i + 1])) for i in range(n_tasks)],
        "til_avg_curve": [float(np.mean(til_mat[i, : i + 1])) for i in range(n_tasks)],
        "cil_summary": cil_sum,
        "til_summary": til_sum,
        "auroc_curve": auroc_curve,
        "final_auroc": float(auroc_curve[-1]),
        "t1_feat_cos_curve": t1_cos_curve,
        "t1_metric_drift_curve": t1_dbw_curve,
        "train_time_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Experiments 3 & 4: Shared 10-Model Checkpoint + OOD/Cal + Corruptions/Adv/Transfer
# ---------------------------------------------------------------------------


def run_whitebox_attack_standardized(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    norm: str,
    eps: float,
    steps: int = 10,
    n_classes: int = 100,
    batch_size: int = 128,
) -> tuple[float, float, torch.Tensor]:
    """Differentiable white-box FGSM/PGD directly in standardized continuous feature space (no image clamping)."""
    if eps <= 0.0:
        sc = _batched_scores(method_key, model, X, frame_2d, protos)
        return float((sc.argmax(-1) == y.cpu()).float().mean().item() * 100.0), 0.0, X.clone()

    step_sz = eps if steps == 1 else (2.5 * eps / float(steps))
    adv_parts, grad_norms = [], []
    correct_tot = 0
    model.eval()
    for i in range(0, X.shape[0], batch_size):
        xb = X[i : i + batch_size].detach()
        yb = y[i : i + batch_size]
        delta = torch.zeros_like(xb)
        for st in range(steps):
            delta.requires_grad_(True)
            sc = differentiable_decision_scores(method_key, model, xb + delta, frame_2d=frame_2d, protos=protos, n_classes=n_classes)
            if method_key in ("plucker", "grass"):
                loss = F.cross_entropy(14.0 * sc, yb)
            elif method_key in ("bw_192", "bw_combo5n"):
                loss = F.cross_entropy(2.0 * sc, yb)
            elif method_key == "beltrami":
                loss = F.cross_entropy(0.4 * sc, yb)
            else:
                loss = F.cross_entropy(sc, yb)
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
            sc_a = differentiable_decision_scores(method_key, model, xa, frame_2d=frame_2d, protos=protos, n_classes=n_classes)
            correct_tot += int((sc_a.argmax(-1) == yb).sum().item())
    return 100.0 * float(correct_tot) / float(X.shape[0]), float(np.mean(grad_norms)), torch.cat(adv_parts, dim=0)


def run_single_mm_rob_ood(
    dataset_key: str,
    method_key: str,
    bundle: dict[str, Any],
    ckpt_path: Path,
    adv_save_path: Path | None = None,
    arch_override: str | None = None,
    epochs_override: int | None = None,
    n_adv: int = 1000,
    n_corr: int = 2000,
    pgd_steps: int = 10,
    seed: int = 7,
    data_seed: int = 42,
) -> dict[str, Any]:
    """Train/save 1 checkpoint and compute full OOD/calibration + corruptions/white-box adversarial/smoothness."""
    spec = DATASET_SPECS[dataset_key]
    X_tr, y_tr = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    n_classes = int(y_tr.max().item()) + 1
    frame_2d, pca_b = _make_frame_and_pca(X_tr, need_pca=(method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami")))
    protos = build_all_prototypes(n_classes=n_classes, dtype=X_tr.dtype)
    arch = spec.arch if arch_override is None else arch_override
    epochs = spec.epochs if epochs_override is None else int(epochs_override)

    model, last_loss, dt = _train_model_epochs(
        method_key=method_key,
        arch=arch,
        X_tr=X_tr,
        y_tr=y_tr,
        n_classes=n_classes,
        frame_2d=frame_2d,
        protos=protos,
        pca_b=pca_b,
        epochs=epochs,
        batch_size=spec.batch_size,
        lr=spec.lr,
        weight_decay=1e-4,
        modality=spec.modality,
        seed=seed,
    )
    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"state_dict": model.state_dict(), "out_dim": _method_out_dim(method_key, n_classes), "arch": arch, "protos_bw192": protos["bw_192"].cpu()}, tmp_pt)
    os.replace(tmp_pt, ckpt_path)

    # 1. Clean metrics + Zero-leakage 20%/80% Calibration & OOD
    sc_id = _batched_scores(method_key, model, X_te, frame_2d, protos)
    aux_id = _aux_geom_score_mm(method_key, model, X_te, frame_2d, protos, n_classes)
    clean_m = _eval_cls_metrics(sc_id, y_te)

    rng = np.random.RandomState(data_seed)
    perm = rng.permutation(X_te.shape[0])
    n_cal = max(1, X_te.shape[0] // 5)
    cal_idx = torch.as_tensor(perm[:n_cal], dtype=torch.long)
    eval_idx = torch.as_tensor(perm[n_cal:], dtype=torch.long)

    temp_star = fit_temperature_scaler(sc_id[cal_idx], y_te[cal_idx])
    cal_raw = compute_ece_and_calibration(sc_id[eval_idx], y_te[eval_idx], temperature=1.0)
    cal_ts = compute_ece_and_calibration(sc_id[eval_idx], y_te[eval_idx], temperature=temp_star)

    means, prec = _fit_mahalanobis_params(model, X_tr, y_tr, n_classes=n_classes, max_samples=12000)
    maha_id = _mahalanobis_id_score(model, X_te, means, prec)

    cal_raw_sc = _extract_ood_score_dict(sc_id[cal_idx], temp_star, maha_id[cal_idx.numpy()], aux_id[cal_idx] if aux_id is not None else None)
    id_ref_stats = {"energy": (float(cal_raw_sc["energy"].mean()), float(cal_raw_sc["energy"].std() + 1e-6))}
    if "aux_geom" in cal_raw_sc:
        id_ref_stats["aux_geom"] = (float(cal_raw_sc["aux_geom"].mean()), float(cal_raw_sc["aux_geom"].std() + 1e-6))
    id_eval_sc = _extract_ood_score_dict(sc_id[eval_idx], temp_star, maha_id[eval_idx.numpy()], aux_id[eval_idx] if aux_id is not None else None, id_ref_stats)

    ood_sets = {
        **bundle["ood_real"],
        **build_modality_synthetic_ood(X_te, modality=spec.modality, n_per_set=min(2000, X_te.shape[0]), seed=data_seed),
    }
    ood_res: dict[str, dict[str, dict[str, float]]] = {}
    for ds_name, X_o in ood_sets.items():
        sc_o = _batched_scores(method_key, model, X_o, frame_2d, protos)
        aux_o = _aux_geom_score_mm(method_key, model, X_o, frame_2d, protos, n_classes)
        mh_o = _mahalanobis_id_score(model, X_o, means, prec)
        o_sc = _extract_ood_score_dict(sc_o, temp_star, mh_o, aux_o, id_ref_stats)
        ood_res[ds_name] = {d: compute_ood_metrics(id_eval_sc[d], o_sc[d]) for d in id_eval_sc}

    det_names = list(id_eval_sc.keys())
    mean_auc_by_det = {d: float(np.mean([ood_res[ds][d]["auroc"] for ds in ood_res])) for d in det_names}
    mean_fpr_by_det = {d: float(np.mean([ood_res[ds][d]["fpr95"] for ds in ood_res])) for d in det_names}
    best_det = max(det_names, key=lambda d: mean_auc_by_det[d])

    # 2. White-box Linf & L2 FGSM / PGD-10 + saved eps=0.15 PGD examples for 10x10 transfer
    n_a = min(n_adv, X_te.shape[0])
    n_c = min(n_corr, X_te.shape[0])
    rng_s = np.random.RandomState(data_seed + 5)
    idx_a = torch.as_tensor(rng_s.choice(X_te.shape[0], size=n_a, replace=False), dtype=torch.long)
    idx_c = torch.as_tensor(rng_s.choice(X_te.shape[0], size=n_c, replace=False), dtype=torch.long)
    X_a, y_a = X_te[idx_a], y_te[idx_a]
    X_c, y_c = X_te[idx_c], y_te[idx_c]

    linf_fgsm, linf_pgd, g_norms = [], [], []
    for eps in MM_LINF_EPSILONS:
        af, gf, _ = run_whitebox_attack_standardized(method_key, model, X_a, y_a, frame_2d, protos, "linf", eps, steps=1, n_classes=n_classes)
        ap, gp, _ = run_whitebox_attack_standardized(method_key, model, X_a, y_a, frame_2d, protos, "linf", eps, steps=pgd_steps, n_classes=n_classes)
        linf_fgsm.append(af)
        linf_pgd.append(ap)
        if eps > 0:
            g_norms.append(gp if gp > 0 else gf)
    if adv_save_path is not None:
        _, _, xa_tr = run_whitebox_attack_standardized(method_key, model, X_a, y_a, frame_2d, protos, "linf", 0.15, steps=pgd_steps, n_classes=n_classes)
        adv_save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_a = adv_save_path.with_suffix(".pt.tmp")
        torch.save({"X_adv": xa_tr, "y": y_a.cpu()}, tmp_a)
        os.replace(tmp_a, adv_save_path)

    l2_fgsm, l2_pgd = [], []
    for eps in MM_L2_EPSILONS:
        af, _, _ = run_whitebox_attack_standardized(method_key, model, X_a, y_a, frame_2d, protos, "l2", eps, steps=1, n_classes=n_classes)
        ap, _, _ = run_whitebox_attack_standardized(method_key, model, X_a, y_a, frame_2d, protos, "l2", eps, steps=pgd_steps, n_classes=n_classes)
        l2_fgsm.append(af)
        l2_pgd.append(ap)

    # 3. Domain-native 10 x 5 Common Corruptions
    if spec.modality == "tabular":
        corr_names, corr_groups = TABULAR_CORRUPTIONS, TABULAR_CORRUPTION_GROUPS
    elif spec.modality == "imagery":
        corr_names, corr_groups = IMAGE_CORRUPTIONS, IMAGE_CORRUPTION_GROUPS
    else:
        corr_names, corr_groups = TS_CORRUPTIONS, TS_CORRUPTION_GROUPS
    sc_cl_c = _batched_scores(method_key, model, X_c, frame_2d, protos)
    clean_corr_acc = float((sc_cl_c.argmax(-1) == y_c.cpu()).float().mean().item() * 100.0)
    corruptions: dict[str, list[float]] = {}
    for cn in corr_names:
        s_accs = []
        for sev in range(1, 6):
            X_pert = apply_modality_corruption(X_c, spec.modality, cn, severity=sev, seed=data_seed)
            sc_p = _batched_scores(method_key, model, X_pert, frame_2d, protos)
            s_accs.append(float((sc_p.argmax(-1) == y_c.cpu()).float().mean().item() * 100.0))
        corruptions[cn] = s_accs
    mca = float(np.mean([v for vals in corruptions.values() for v in vals]))
    grp_mca = {
        g: float(np.mean([v for cn, vals in corruptions.items() if corr_groups[cn] == g for v in vals]))
        for g in sorted(set(corr_groups.values()))
    }

    # 4. Mechanistic Smoothness (input score-grad norm, 5N backbone flatness, local Lipschitz)
    X_pr = X_te[: min(400, X_te.shape[0])]
    sg_norms = []
    for i in range(0, X_pr.shape[0], 64):
        xb = X_pr[i : i + 64].detach().clone().requires_grad_(True)
        sc = differentiable_decision_scores(method_key, model, xb, frame_2d, protos, n_classes=n_classes)
        gx = torch.autograd.grad(sc.max(dim=-1).values.sum(), xb)[0]
        sg_norms.append(gx.reshape(gx.shape[0], -1).norm(dim=-1).detach().cpu())
    h_f = 2e-2
    qd = frame_2d.to(dtype=X_pr.dtype).T.reshape(2, *X_pr.shape[1:])
    with torch.no_grad():
        X_5N = torch.cat([X_pr, X_pr + h_f * qd[0], X_pr - h_f * qd[0], X_pr + h_f * qd[1], X_pr - h_f * qd[1]], dim=0)
        H5 = model.features(X_5N).reshape(5, X_pr.shape[0], -1)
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
            "clean_top1": clean_m["top1"],
            "clean_top5": clean_m["top5"],
            "clean_macro_f1": clean_m["macro_f1"],
            "final_loss": float(last_loss),
            "train_time_s": float(dt),
        },
        "ood": {
            "method": method_key,
            "temp_star": temp_star,
            "cal_raw": cal_raw,
            "cal_ts": cal_ts,
            "ood": ood_res,
            "detector_names": det_names,
            "mean_auroc_by_det": mean_auc_by_det,
            "mean_fpr95_by_det": mean_fpr_by_det,
            "best_detector": best_det,
            "best_mean_ood_auroc": mean_auc_by_det[best_det],
            "best_mean_ood_fpr95": mean_fpr_by_det[best_det],
        },
        "robust": {
            "method": method_key,
            "linf_epsilons": list(MM_LINF_EPSILONS),
            "linf_fgsm": linf_fgsm,
            "linf_pgd": linf_pgd,
            "mean_attack_grad_norm": float(np.mean(g_norms)) if g_norms else 0.0,
            "l2_epsilons": list(MM_L2_EPSILONS),
            "l2_fgsm": l2_fgsm,
            "l2_pgd": l2_pgd,
            "clean_corr_subset_acc": clean_corr_acc,
            "corruptions": corruptions,
            "mca": mca,
            "relative_mca_pct": 100.0 * mca / max(clean_corr_acc, 1e-6),
            "group_mca": grp_mca,
            "mechanistic": {
                "score_grad_norm": float(torch.cat(sg_norms).mean().item()),
                "backbone_flatness": bb_flat,
                "empirical_local_lipschitz": float(lip_max.mean().item()),
            },
        },
    }


# ---------------------------------------------------------------------------
# Experiment 5: Unseen-Class Few-Shot & Cross-Domain Transfer (Mirrors NB 17)
# ---------------------------------------------------------------------------


def _extract_dual_features_mm(
    method_key: str,
    model: torch.nn.Module,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    n_base: int,
    fd_step: float = 1e-3,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    model.eval()
    in_shape = X.shape[1:]
    q_dirs = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *in_shape)
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)
    h_parts, g_parts = [], []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            xb = X[i : i + batch_size]
            nb = xb.shape[0]
            X_3N = torch.cat([xb, xb + fd_step * q_dirs[0], xb + fd_step * q_dirs[1]], dim=0)
            H3 = model.features(X_3N).reshape(3, nb, -1)
            h_parts.append(H3[0].cpu())
            J_bb = torch.stack([(H3[1] - H3[0]) / fd_step, (H3[2] - H3[0]) / fd_step], dim=-1)
            k_bb = J_bb.shape[1] // 2
            Jf_bb = J_bb[:, : 2 * k_bb, :].reshape(nb, k_bb, 2, 2)
            g_bb = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf_bb, Jf_bb) + 1e-5 * eye2[None, None]).reshape(nb, -1)

            Z3 = model.head(H3.reshape(3 * nb, -1)).reshape(3, nb, -1)
            J_hd = torch.stack([(Z3[1] - Z3[0]) / fd_step, (Z3[2] - Z3[0]) / fd_step], dim=-1)
            if method_key in ("bw_192", "bw_combo5n"):
                kf = J_hd.shape[1] // 2
                Jf = J_hd.reshape(nb, kf, 2, 2)
                gh = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]).reshape(nb, -1)
            elif method_key == "ce_bw_flat":
                Ja = J_hd[:, n_base:, :]
                kf = Ja.shape[1] // 2
                Jf = Ja.reshape(nb, kf, 2, 2)
                gh = _sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]).reshape(nb, -1)
            elif method_key in ("grass", "ce_gauss_beltrami"):
                Jg = J_hd if method_key == "grass" else J_hd[:, n_base : 3 * n_base, :]
                gg = torch.einsum("nmi,nmj->nij", Jg, Jg) + 1e-6 * eye2[None]
                U = torch.einsum("nmi,nij->nmj", Jg, _sym2_inv_sqrt_analytic(gg, eps=1e-8))
                kf = Jg.shape[1] // 2
                Jf = Jg[:, : 2 * kf, :].reshape(nb, kf, 2, 2)
                gh = torch.cat([_sym2_log_vec(torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]).reshape(nb, -1), U.pow(2).sum(dim=-1)], dim=-1)
            else:
                gh = g_bb
            g_parts.append(gh.cpu())

    h_raw = torch.cat(h_parts, dim=0).to(torch.float32)
    g_raw = torch.cat(g_parts, dim=0).to(torch.float32)
    h_cos = F.normalize(h_raw, p=2, dim=-1)
    g_norm = F.normalize(g_raw, p=2, dim=-1)
    dual = F.normalize(torch.cat([h_cos, 0.7 * g_norm], dim=-1), p=2, dim=-1)
    return {"h_raw": h_raw, "h_cos": h_cos, "g_head": g_norm, "dual": dual}


def run_single_mm_fewshot(
    dataset_key: str,
    method_key: str,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    n_episodes: int = 500,
    seed: int = 7,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Train on disjoint Base classes and evaluate unseen Novel few-shot episodes, retrieval & cross-domain transfer."""
    from .fewshot import _ridge_predict

    spec = DATASET_SPECS[dataset_key]
    X_tr, y_tr = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    n_classes = int(y_tr.max().item()) + 1
    n_novel = spec.n_novel_classes
    n_base = n_classes - n_novel

    rng = np.random.RandomState(split_seed)
    c_perm = rng.permutation(n_classes)
    novel_cls = sorted(c_perm[:n_novel].tolist())
    base_cls = sorted(c_perm[n_novel:].tolist())
    base_map = {c: i for i, c in enumerate(base_cls)}
    novel_map = {c: i for i, c in enumerate(novel_cls)}

    Xb_tr, yb_tr = _filter_and_remap(X_tr, y_tr, base_map)
    Xb_te, yb_te = _filter_and_remap(X_te, y_te, base_map)
    Xn_tr, yn_tr = _filter_and_remap(X_tr, y_tr, novel_map)
    Xn_te, yn_te = _filter_and_remap(X_te, y_te, novel_map)
    Xn_ep = torch.cat([Xn_tr, Xn_te], dim=0)
    yn_ep = torch.cat([yn_tr, yn_te], dim=0)

    frame_2d, pca_b = _make_frame_and_pca(Xb_tr, need_pca=(method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami")))
    protos = build_all_prototypes(n_classes=n_base, dtype=Xb_tr.dtype)
    arch = spec.arch if arch_override is None else arch_override
    epochs = spec.epochs if epochs_override is None else int(epochs_override)

    model, last_loss, dt = _train_model_epochs(
        method_key=method_key,
        arch=arch,
        X_tr=Xb_tr,
        y_tr=yb_tr,
        n_classes=n_base,
        frame_2d=frame_2d,
        protos=protos,
        pca_b=pca_b,
        epochs=epochs,
        batch_size=spec.batch_size,
        lr=spec.lr,
        weight_decay=1e-4,
        modality=spec.modality,
        seed=seed,
    )
    model.eval()
    sc_b = _batched_scores(method_key, model, Xb_te, frame_2d, protos)
    base_top1 = float((sc_b.argmax(-1) == yb_te).float().mean().item() * 100.0)

    f_ep = _extract_dual_features_mm(method_key, model, Xn_ep, frame_2d, n_base=n_base)
    f_ret = _extract_dual_features_mm(method_key, model, Xn_te[: min(2000, Xn_te.shape[0])], frame_2d, n_base=n_base)
    n_way = min(5, n_novel)
    ep_specs = (
        ((n_way, 1, 15), (n_way, 5, 15), (n_way, 10, 15), (min(n_novel, 20), 5, 15))
        if n_novel >= 6
        else ((n_way, 1, 15), (n_way, 5, 15), (n_way, 10, 15), (n_way, 20, 15))
    )
    episodic = evaluate_episodic_fewshot(f_ep, yn_ep, episodes=ep_specs, n_episodes=n_episodes, seed=split_seed)
    retrieval = evaluate_retrieval_and_manifold_quality(f_ret, yn_te[: min(2000, Xn_te.shape[0])])

    # Cross-domain transfer onto bundle["transfer"]
    transfer_res: dict[str, dict[str, float]] = {}
    for ds_name, (Xt_tr, yt_tr, Xt_te, yt_te) in bundle["transfer"].items():
        ft_tr = _extract_dual_features_mm(method_key, model, Xt_tr, frame_2d, n_base=n_base)
        ft_te = _extract_dual_features_mm(method_key, model, Xt_te, frame_2d, n_base=n_base)
        nc_t = int(yt_tr.max().item()) + 1
        sc_0 = _ridge_predict(ft_tr["h_cos"], yt_tr, ft_te["h_cos"], n_way=nc_t, reg_lambda=2.0)
        sc_1 = _ridge_predict(ft_tr["g_head"], yt_tr, ft_te["g_head"], n_way=nc_t, reg_lambda=2.0)
        sc_d = _ridge_predict(ft_tr["dual"], yt_tr, ft_te["dual"], n_way=nc_t, reg_lambda=2.0)
        d_out = {
            "full_0th": float((sc_0.argmax(-1) == yt_te).float().mean().item() * 100.0),
            "full_1st": float((sc_1.argmax(-1) == yt_te).float().mean().item() * 100.0),
            "full_dual": float((sc_d.argmax(-1) == yt_te).float().mean().item() * 100.0),
        }
        yt_np = yt_tr.cpu().numpy()
        for k_sh, n_dr in ((10, 8), (50, 4)):
            a0s, ads = [], []
            rng_k = np.random.RandomState(split_seed + 97 * k_sh)
            for _ in range(n_dr):
                picks = [rng_k.choice(np.flatnonzero(yt_np == c), size=min(k_sh, int((yt_np == c).sum())), replace=False) for c in range(nc_t) if (yt_np == c).any()]
                si = torch.as_tensor(np.concatenate(picks), dtype=torch.long)
                s0 = _ridge_predict(ft_tr["h_cos"][si], yt_tr[si], ft_te["h_cos"], n_way=nc_t, reg_lambda=1.0)
                sd = _ridge_predict(ft_tr["dual"][si], yt_tr[si], ft_te["dual"], n_way=nc_t, reg_lambda=1.0)
                a0s.append(float((s0.argmax(-1) == yt_te).float().mean().item() * 100.0))
                ads.append(float((sd.argmax(-1) == yt_te).float().mean().item() * 100.0))
            d_out[f"shot{k_sh}_0th"] = float(np.mean(a0s))
            d_out[f"shot{k_sh}_dual"] = float(np.mean(ads))
        transfer_res[ds_name] = d_out

    return {
        "method": method_key,
        "base_top1": base_top1,
        "n_base": n_base,
        "n_novel": n_novel,
        "episodic": episodic,
        "retrieval": retrieval,
        "transfer": transfer_res,
        "final_loss": float(last_loss),
        "train_time_s": float(dt),
    }


# ---------------------------------------------------------------------------
# Experiment 6: Label-Noise Robustness (Mirrors Notebook 18)
# ---------------------------------------------------------------------------


def run_single_mm_label_noise(
    dataset_key: str,
    method_key: str,
    regime_key: str,
    bundle: dict[str, Any],
    arch_override: str | None = None,
    epochs_override: int | None = None,
    seed: int = 7,
    noise_seed: int = 42,
) -> dict[str, Any]:
    """Train one model under symmetric or supergroup-asymmetric label noise with memorization & detection curves."""
    spec = DATASET_SPECS[dataset_key]
    regime = NOISE_REGIME_BY_KEY[regime_key]
    X_tr, y_tr_clean = bundle["X_train"], bundle["y_train"]
    X_te, y_te = bundle["X_test"], bundle["y_test"]
    f2c = bundle["fine_to_coarse"]
    n_classes = int(y_tr_clean.max().item()) + 1

    y_tr_noisy, is_clean = inject_label_noise(y_tr_clean, f2c, mode=regime.mode, rate=regime.rate, seed=noise_seed)

    if method_key == "hgb_tree":
        t0 = time.perf_counter()
        _, probs = _fit_eval_hgb_tree(X_tr, y_tr_noisy, X_te, y_te, seed=seed)
        te_m = _eval_cls_metrics(torch.log(probs.clamp(min=1e-7)), y_te)
        return {
            "method": "hgb_tree",
            "regime": regime_key,
            "final_test_top1": te_m["top1"],
            "final_test_macro_f1": te_m["macro_f1"],
            "peak_test_top1": te_m["top1"],
            "peak_epoch": 1,
            "memorization_drop": 0.0,
            "final_noisy_mem": float("nan"),
            "final_noisy_true_acc": float("nan"),
            "mid_detect": {"margin_auroc": 0.5},
            "train_time_s": time.perf_counter() - t0,
        }

    frame_2d, pca_b = _make_frame_and_pca(X_tr, need_pca=(method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami", "gce_bw_flat")))
    protos = build_all_prototypes(n_classes=n_classes, dtype=X_tr.dtype)
    epochs = spec.epochs if epochs_override is None else int(epochs_override)
    arch = spec.arch if arch_override is None else arch_override

    rng_p = np.random.RandomState(noise_seed + 13)
    n_pr = min(4000, X_tr.shape[0])
    pr_idx = torch.as_tensor(rng_p.choice(X_tr.shape[0], size=n_pr, replace=False), dtype=torch.long)
    X_pr, y_pr_cl, y_pr_no, is_cl_pr = X_tr[pr_idx], y_tr_clean[pr_idx], y_tr_noisy[pr_idx], is_clean[pr_idx]

    ckpt_list = sorted({min(max(1, e), epochs) for e in (1, 3, 5, 8, 12, 16, 20, epochs)})
    mid_ep = min(ckpt_list, key=lambda e: abs(e - max(1, epochs // 2)))

    c_ep, c_te, c_f1, c_cl, c_mem, c_true = [], [], [], [], [], []
    mid_det: dict[str, float] = {}
    fin_det: dict[str, float] = {}

    def _on_ckpt(ep: int, mdl: torch.nn.Module) -> None:
        sc_te = _batched_scores(method_key, mdl, X_te, frame_2d, protos)
        tm = _eval_cls_metrics(sc_te, y_te)
        sc_pr = _batched_scores(method_key, mdl, X_pr, frame_2d, protos)
        pr_p = sc_pr.argmax(-1)
        cl_a = float((pr_p[is_cl_pr] == y_pr_cl[is_cl_pr]).float().mean().item() * 100.0) if is_cl_pr.any() else 0.0
        nm = ~is_cl_pr
        n_mem = float((pr_p[nm] == y_pr_no[nm]).float().mean().item() * 100.0) if nm.any() else 0.0
        n_tr = float((pr_p[nm] == y_pr_cl[nm]).float().mean().item() * 100.0) if nm.any() else cl_a
        c_ep.append(ep)
        c_te.append(tm["top1"])
        c_f1.append(tm["macro_f1"])
        c_cl.append(cl_a)
        c_mem.append(n_mem)
        c_true.append(n_tr)
        if ep in (mid_ep, epochs):
            aux_p = _aux_geom_score_mm(method_key, mdl, X_pr, frame_2d, protos, n_classes)
            det = _noise_detection_auroc(sc_pr, y_pr_no, is_cl_pr, aux_scores=aux_p)
            if ep == mid_ep:
                mid_det.update(det)
            if ep == epochs:
                fin_det.update(det)

    _, last_loss, dt = _train_model_epochs(
        method_key=method_key,
        arch=arch,
        X_tr=X_tr,
        y_tr=y_tr_noisy,
        n_classes=n_classes,
        frame_2d=frame_2d,
        protos=protos,
        pca_b=pca_b,
        epochs=epochs,
        batch_size=spec.batch_size,
        lr=spec.lr,
        weight_decay=1e-4,
        modality=spec.modality,
        seed=seed,
        ls_eps=0.15,
        eval_cb=_on_ckpt,
        ckpt_epochs=set(ckpt_list),
    )
    pk_i = int(np.argmax(c_te))
    return {
        "method": method_key,
        "regime": regime_key,
        "actual_noise_rate": float((~is_clean).float().mean().item()),
        "final_test_top1": float(c_te[-1]),
        "final_test_macro_f1": float(c_f1[-1]),
        "peak_test_top1": float(c_te[pk_i]),
        "peak_epoch": int(c_ep[pk_i]),
        "memorization_drop": float(c_te[pk_i] - c_te[-1]),
        "final_noisy_mem": float(c_mem[-1]),
        "final_noisy_true_acc": float(c_true[-1]),
        "mid_detect": mid_det,
        "final_detect": fin_det,
        "curve_epochs": c_ep,
        "curve_test_top1": c_te,
        "curve_noisy_mem": c_mem,
        "curve_noisy_true_acc": c_true,
        "final_loss": float(last_loss),
        "train_time_s": float(dt),
    }


# ---------------------------------------------------------------------------
# Parallel LPT Orchestrator & Cache Loader for Any Dataset & Experiment
# ---------------------------------------------------------------------------


def _mm_cache_root(dataset_key: str, exp_name: str, cfg: dict[str, Any]) -> Path:
    sig = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    root = Path.home() / ".cache" / "diffgeom" / "multimodal" / dataset_key / f"{exp_name}_{sig}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _dispatch_parallel_jobs(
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
                cmd = [sys.executable, "-m", "diffgeom.multimodal_suite", *args_cli, "--threads", str(req_thr)]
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
                raise RuntimeError(f"Multimodal worker failed [{label}] (rc={rc}):\n{out_s}\n{err_s}")
            done += 1
            if verbose and (done == total or done % max(1, total // 10) == 0 or total <= 15):
                print(f"    [{done:2d}/{total:2d} | {(time.perf_counter()-t0)/60.0:5.1f}m] done: {label}", flush=True)
        active = still
        if not any_done and active:
            time.sleep(0.35)


def run_mm_experiment(
    dataset_key: str,
    exp_name: str,
    max_cores: int | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run or load any of the 6 replicated benchmarks for a multimodal dataset (48-core parallelized & cached)."""
    spec = DATASET_SPECS[dataset_key]
    load_multimodal_dataset(dataset_key, seed=42)  # ensure prepared cache exists once before spawning workers
    core_budget = min(os.cpu_count() or 8, 48) if max_cores is None else max(1, int(max_cores))
    cfg = {"dataset": dataset_key, "exp": exp_name, "arch": spec.arch, "epochs": spec.epochs, "v": 1}
    c_root = _mm_cache_root(dataset_key, exp_name, cfg)

    cost_map = {"5N": 5.2, "3N": 3.0, "2N*": 2.4, "1N": 1.0}
    jobs: list[tuple[float, str, list[str], Path]] = []

    if exp_name == "ablation":
        m_keys = [s.key for s in MM_ABL_SPECS] + (["hgb_tree"] if spec.modality == "tabular" else [])
        for mk in m_keys:
            c_m = 1.0 if mk == "hgb_tree" else cost_map.get(MM_ABL_BY_KEY[mk].stencil, 3.0)
            for pt in spec.ablation_points:
                out_p = c_root / f"{mk}__{pt}.json"
                if not (use_cache and out_p.exists()):
                    jobs.append((c_m * float(pt), f"{mk}@p={pt}", ["--dataset", dataset_key, "--exp", "ablation", "--method", mk, "--point", str(pt), "--out", str(out_p)], out_p))
        _dispatch_parallel_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [01 ablation]")
        res = {mk: {pt: json.loads((c_root / f"{mk}__{pt}.json").read_text()) for pt in spec.ablation_points} for mk in m_keys}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    if exp_name == "continual":
        for s in MM_CL_SPECS:
            out_p = c_root / f"{s.key}.json"
            if not (use_cache and out_p.exists()):
                jobs.append((cost_map.get(s.stencil, 3.0), s.key, ["--dataset", dataset_key, "--exp", "continual", "--method", s.key, "--out", str(out_p)], out_p))
        _dispatch_parallel_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [02 continual]")
        res = {s.key: json.loads((c_root / f"{s.key}.json").read_text()) for s in MM_CL_SPECS}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    if exp_name == "rob_ood":
        ckpt_dir = c_root / "checkpoints"
        adv_dir = c_root / "adv_examples"
        for s in ROB_METHOD_SPECS:
            out_p = c_root / f"{s.key}.json"
            ckpt_p = ckpt_dir / f"{s.key}.pt"
            adv_p = adv_dir / f"{s.key}_pgd.pt"
            if not (use_cache and out_p.exists() and ckpt_p.exists() and adv_p.exists()):
                jobs.append((cost_map.get(s.stencil, 3.0), s.key, ["--dataset", dataset_key, "--exp", "rob_ood", "--method", s.key, "--out", str(out_p), "--ckpt", str(ckpt_p), "--adv", str(adv_p)], out_p))
        _dispatch_parallel_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [03-04 rob_ood]")

        # Compute 10x10 black-box adversarial transfer matrix (cached)
        t_path = c_root / "transfer_matrix.json"
        keys = [s.key for s in ROB_METHOD_SPECS]
        if use_cache and t_path.exists():
            transfer = json.loads(t_path.read_text())
        else:
            bundle = load_multimodal_dataset(dataset_key, seed=42)
            X_tr = bundle["X_train"]
            n_cls = int(bundle["y_train"].max().item()) + 1
            frame_2d, _ = _make_frame_and_pca(X_tr, need_pca=False)
            protos = build_all_prototypes(n_classes=n_cls, dtype=X_tr.dtype)
            adv_bank = {k: torch.load(adv_dir / f"{k}_pgd.pt", weights_only=True) for k in keys}
            t_mat = np.zeros((len(keys), len(keys)), dtype=np.float64)
            for ti, tk in enumerate(keys):
                ck = torch.load(ckpt_dir / f"{tk}.pt", weights_only=True)
                mdl = build_modality_model(ck["arch"], tuple(X_tr.shape[1:]), out_dim=int(ck["out_dim"]), seed=7)
                mdl.load_state_dict(ck["state_dict"])
                mdl.eval()
                p_tgt = {**protos, "bw_192": ck["protos_bw192"]} if "protos_bw192" in ck else protos
                for si, sk in enumerate(keys):
                    sc = _batched_scores(tk, mdl, adv_bank[sk]["X_adv"], frame_2d, p_tgt)
                    t_mat[si, ti] = float((sc.argmax(-1) == adv_bank[sk]["y"]).float().mean().item() * 100.0)
            transfer = {"keys": keys, "eps": 0.15, "acc_matrix": t_mat.tolist()}
            tmp_t = t_path.with_suffix(".json.tmp")
            tmp_t.write_text(json.dumps(transfer, indent=1), encoding="utf-8")
            os.replace(tmp_t, t_path)

        # Optional tabular tree anchor on clean + corruptions
        hgb_path = c_root / "hgb_tree.json"
        hgb_res = None
        if spec.modality == "tabular":
            if use_cache and hgb_path.exists():
                hgb_res = json.loads(hgb_path.read_text())
            else:
                bundle = load_multimodal_dataset(dataset_key, seed=42)
                clf, probs = _fit_eval_hgb_tree(bundle["X_train"], bundle["y_train"], bundle["X_test"], bundle["y_test"])
                cm = _eval_cls_metrics(torch.log(probs.clamp(min=1e-7)), bundle["y_test"])
                rng_s = np.random.RandomState(47)
                idx_c = torch.as_tensor(rng_s.choice(bundle["X_test"].shape[0], size=min(2000, bundle["X_test"].shape[0]), replace=False), dtype=torch.long)
                Xc, yc = bundle["X_test"][idx_c], bundle["y_test"][idx_c]
                corrs = {}
                for cn in TABULAR_CORRUPTIONS:
                    corrs[cn] = [
                        float((clf.predict(apply_modality_corruption(Xc, "tabular", cn, sev, seed=42).numpy()) == yc.numpy()).mean() * 100.0)
                        for sev in range(1, 6)
                    ]
                hgb_res = {"clean_top1": cm["top1"], "clean_macro_f1": cm["macro_f1"], "mca": float(np.mean([v for vs in corrs.values() for v in vs])), "corruptions": corrs}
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
        for s in FS_METHOD_SPECS:
            out_p = c_root / f"{s.key}.json"
            if not (use_cache and out_p.exists()):
                jobs.append((cost_map.get(s.stencil, 3.0), s.key, ["--dataset", dataset_key, "--exp", "fewshot", "--method", s.key, "--out", str(out_p)], out_p))
        _dispatch_parallel_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [05 fewshot]")
        res = {s.key: json.loads((c_root / f"{s.key}.json").read_text()) for s in FS_METHOD_SPECS}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    if exp_name == "label_noise":
        m_keys = [s.key for s in LN_METHOD_SPECS] + (["hgb_tree"] if spec.modality == "tabular" else [])
        for mk in m_keys:
            c_m = 1.0 if mk == "hgb_tree" else cost_map.get(LN_METHOD_BY_KEY[mk].stencil, 3.0)
            for rg in NOISE_REGIMES:
                out_p = c_root / f"{mk}__{rg.key}.json"
                if not (use_cache and out_p.exists()):
                    jobs.append((c_m, f"{mk}/{rg.key}", ["--dataset", dataset_key, "--exp", "label_noise", "--method", mk, "--regime", rg.key, "--out", str(out_p)], out_p))
        _dispatch_parallel_jobs(jobs, core_budget=core_budget, verbose=verbose, header=f"{dataset_key} [06 label_noise]")
        res = {mk: {rg.key: json.loads((c_root / f"{mk}__{rg.key}.json").read_text()) for rg in NOISE_REGIMES} for mk in m_keys}
        return {"dataset": dataset_key, "spec": asdict(spec), "results": res}

    raise ValueError(f"Unknown exp_name: {exp_name}")


def _worker_main() -> None:
    p = argparse.ArgumentParser(description="Multimodal benchmark single-job worker.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--exp", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--point", type=int, default=0)
    p.add_argument("--regime", type=str, default="clean_0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--adv", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    bundle = load_multimodal_dataset(args.dataset, seed=42)
    if args.exp == "ablation":
        res = run_single_mm_ablation(args.dataset, args.method, args.point, bundle)
    elif args.exp == "continual":
        res = run_single_mm_continual(args.dataset, args.method, bundle)
    elif args.exp == "rob_ood":
        assert args.ckpt is not None
        res = run_single_mm_rob_ood(args.dataset, args.method, bundle, ckpt_path=args.ckpt, adv_save_path=args.adv)
    elif args.exp == "fewshot":
        res = run_single_mm_fewshot(args.dataset, args.method, bundle)
    elif args.exp == "label_noise":
        res = run_single_mm_label_noise(args.dataset, args.method, args.regime, bundle)
    else:
        raise ValueError(f"Unknown exp: {args.exp}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.replace(tmp, args.out)


if __name__ == "__main__":
    _worker_main()
