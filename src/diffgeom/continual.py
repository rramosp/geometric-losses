"""Split CIFAR-100 Continual Learning benchmark across Cross-Entropy, Geometric Manifolds, and Hybrid Tangent-Bundle Distillation."""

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
from sklearn.metrics import roc_auc_score
from torch import nn

from .data_ablation import (
    BELT_FIBERS,
    BW_ANCHOR_BASE,
    BW_FIBERS_WIDE,
    BW_SCALE,
    BW_TEMP_BASE,
)
from .geometry import (
    SimpleCifarCNN,
    _sym2_inv_sqrt_analytic,
    build_beltrami_prototypes,
    build_bures_wasserstein_prototypes,
    build_grassmann_prototypes,
    bures_wasserstein_loss_from_metric,
    compute_beltrami_coeff,
    compute_bures_wasserstein_dist_sq,
    compute_bures_wasserstein_matched_dist_sq,
    compute_canonical_2frame,
    compute_grassmann_chordal_dist_sq,
    compute_pca_tangent_basis,
    compute_poincare_dist_sq,
    get_cifar100_dataset,
    sample_stiefel_2frame,
)

CL_N_TASKS_DEFAULT = 5
CL_CLASSES_PER_TASK_DEFAULT = 20
CL_EPOCHS_PER_TASK_DEFAULT = 12
CL_EXEMPLARS_PER_CLASS_DEFAULT = 5
CL_EWC_LAMBDA_DEFAULT = 400.0


@dataclass(frozen=True)
class CLMethodSpec:
    """Metadata for a single continual-learning experimental arm on Split CIFAR-100."""

    key: str
    label: str
    short: str
    group: str
    uses_replay: bool
    stencil: str
    color: str


CL_METHOD_SPECS: tuple[CLMethodSpec, ...] = (
    # Group A: Replay-Free Prototype Decoupling (Zero Consolidation)
    CLMethodSpec("ce_global", "1. CE Global Softmax (No Defense)", "CE Global", "A: Replay-Free", False, "1N", "#7f7f7f"),
    CLMethodSpec("ce_masked", "2. CE Task-Masked Softmax", "CE Masked", "A: Replay-Free", False, "1N", "#1f77b4"),
    CLMethodSpec("etf_ce_masked", "3. Fixed Simplex-ETF Cosine CE", "ETF-CE (0th)", "A: Replay-Free", False, "1N", "#6baed6"),
    CLMethodSpec("bw192_local", "4. Pure BW-192 (Fixed 99-Simplex)", "BW-192 Local", "A: Replay-Free", False, "3N", "#e6550d"),
    CLMethodSpec("grass_local", "5. Pure Grassmannian Gr(2,200)", "Grass. Local", "A: Replay-Free", False, "3N", "#d62728"),
    # Group B: Replay-Free Parameter-Manifold Consolidation & Orthogonal Projection
    CLMethodSpec("ce_ewc", "6. Masked CE + Classical EWC", "CE + EWC", "B: Param-Manifold", False, "1N", "#9467bd"),
    CLMethodSpec("ce_ogd", "7. Masked CE + Exact-Step OGD", "CE + OGD", "B: Param-Manifold", False, "1N", "#8c564b"),
    CLMethodSpec(
        "bw192_geom_ewc_ogd",
        "8. BW-192 + Geom-EWC & Metric-OGD",
        "BW + Geom-CL",
        "B: Param-Manifold",
        False,
        "3N",
        "#ff7f0e",
    ),
    CLMethodSpec(
        "hybrid_gb_geom_ogd",
        "9. Hybrid CE+Gauss/Belt + Geom-EWC/OGD",
        "Hyb-GB + Geom-CL",
        "B: Param-Manifold",
        False,
        "3N",
        "#17becf",
    ),
    # Group C: Tiny-Buffer Experience Replay (5 exemplars/class = 1% data)
    CLMethodSpec("ce_er", "10. CE + Experience Replay (5/cls)", "CE + ER", "C: Tiny Replay (1%)", True, "1N", "#2ca02c"),
    CLMethodSpec("ce_derpp", "11. CE + DER++ Logit KD (5/cls)", "CE + DER++", "C: Tiny Replay (1%)", True, "1N", "#006d2c"),
    CLMethodSpec(
        "hybrid_bw_metric_kd",
        "12. Hybrid CE+BW/Flat + Pullback-Metric KD",
        "Hyb-BW + MetricKD",
        "C: Tiny Replay (1%)",
        True,
        "5N",
        "#c51b7d",
    ),
    CLMethodSpec(
        "hybrid_gb_tangent_kd",
        "13. Hybrid CE+Gauss/Belt + Tangent-Plane KD",
        "Hyb-GB + TangentKD",
        "C: Tiny Replay (1%)",
        True,
        "3N",
        "#00a896",
    ),
)

CL_METHOD_BY_KEY: dict[str, CLMethodSpec] = {s.key: s for s in CL_METHOD_SPECS}

_CL_COST_MULT: dict[str, float] = {
    "ce_global": 1.0,
    "ce_masked": 1.0,
    "etf_ce_masked": 1.0,
    "ce_ewc": 1.15,
    "ce_ogd": 1.15,
    "ce_er": 1.35,
    "ce_derpp": 1.45,
    "bw192_local": 2.8,
    "grass_local": 2.8,
    "bw192_geom_ewc_ogd": 3.1,
    "hybrid_gb_geom_ogd": 3.2,
    "hybrid_gb_tangent_kd": 3.8,
    "hybrid_bw_metric_kd": 5.2,
}


def build_split_cifar100_tasks(
    n_classes: int = 100,
    n_tasks: int = CL_N_TASKS_DEFAULT,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic Split CIFAR-100 task class permutation and inverse label map.

    Returns ``(class_order, inv_label_map)`` where ``inv_label_map[raw_y]`` maps raw class IDs
    into contiguous task blocks ``[0..K-1], [K..2K-1], ..., [(T-1)K..TK-1]``.
    """
    if n_classes % n_tasks != 0:
        raise ValueError(f"n_classes={n_classes} must be divisible by n_tasks={n_tasks}")
    rng = np.random.RandomState(seed)
    class_order = rng.permutation(n_classes).astype(np.int64)
    inv_map = np.empty(n_classes, dtype=np.int64)
    inv_map[class_order] = np.arange(n_classes, dtype=np.int64)
    return class_order, inv_map


def build_simplex_etf_prototypes(
    n_classes: int,
    feat_dim: int,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build fixed unit-norm maximally dispersed Simplex-ETF prototypes of shape (n_classes, feat_dim)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if feat_dim >= n_classes:
        Q, _ = torch.linalg.qr(torch.randn(feat_dim, n_classes, generator=gen, dtype=dtype))
        eye = torch.eye(n_classes, dtype=dtype)
        ones = torch.ones(n_classes, n_classes, dtype=dtype) / float(n_classes)
        W = math.sqrt(n_classes / float(max(n_classes - 1, 1))) * (Q @ (eye - ones))
        return F.normalize(W.T, dim=-1)

    # When feat_dim < n_classes (e.g., 96 < 100), pack unit prototypes uniformly on S^{feat_dim-1}
    W = F.normalize(torch.randn(n_classes, feat_dim, generator=gen, dtype=dtype), dim=-1)
    M = W.clone().detach().requires_grad_(True)
    eye = torch.eye(n_classes, dtype=dtype)
    with torch.enable_grad():
        opt = torch.optim.Adam([M], lr=0.05)
        for _ in range(240):
            opt.zero_grad()
            Mn = F.normalize(M, dim=-1)
            G = Mn @ Mn.T
            pot = (torch.exp(6.0 * G) * (1.0 - eye)).sum()
            pot.backward()
            opt.step()
    return F.normalize(M.detach(), dim=-1)


def compute_cl_summary_metrics(acc_matrix: Sequence[Sequence[float]]) -> dict[str, float]:
    """Compute standard continual-learning summary metrics from a lower-triangular T x T matrix R[t][tau]."""
    T = len(acc_matrix)
    final_row = [float(acc_matrix[T - 1][tau]) for tau in range(T)]
    final_avg = float(np.mean(final_row))
    diag = [float(acc_matrix[t][t]) for t in range(T)]
    avg_inc = float(np.mean([float(np.mean(acc_matrix[t][: t + 1])) for t in range(T)]))
    if T > 1:
        bwt = float(np.mean([final_row[tau] - diag[tau] for tau in range(T - 1)]))
        forgetting = float(
            np.mean([max(float(acc_matrix[t][tau]) for t in range(tau, T - 1)) - final_row[tau] for tau in range(T - 1)])
        )
        old_retention = float(np.mean(final_row[:-1]))
    else:
        bwt = 0.0
        forgetting = 0.0
        old_retention = final_row[0]
    plasticity = float(np.mean(diag))
    return {
        "final_avg": final_avg,
        "avg_incremental": avg_inc,
        "bwt": bwt,
        "forgetting": forgetting,
        "plasticity": plasticity,
        "old_retention": old_retention,
        "final_new_task": final_row[-1],
    }


def _backbone_feature_and_metric(
    model: SimpleCifarCNN,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    h: float = 1e-3,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute universal backbone features h(x) (N, c3) and fibered 2D pullback metric g_feat(x) (N, c3//2, 2, 2)."""
    feats_list = []
    g_list = []
    in_shape = X.shape[1:]
    q_dirs = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *in_shape)
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)[None, None, :, :]
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            xb = X[i : i + batch_size]
            nb = xb.shape[0]
            X_3N = torch.cat([xb, xb + h * q_dirs[0], xb + h * q_dirs[1]], dim=0)
            H = model.features(X_3N).reshape(3, nb, -1)
            h0 = H[0]
            c_dim = h0.shape[-1]
            k_fib = c_dim // 2
            J = torch.stack([(H[1, :, : 2 * k_fib] - h0[:, : 2 * k_fib]) / h, (H[2, :, : 2 * k_fib] - h0[:, : 2 * k_fib]) / h], dim=-1)
            Jf = J.reshape(nb, k_fib, 2, 2)
            gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2
            feats_list.append(F.normalize(h0, dim=-1).cpu())
            g_list.append(gf.cpu())
    return torch.cat(feats_list, dim=0), torch.cat(g_list, dim=0)


def _append_orthonormal_basis(existing_Q: torch.Tensor | None, new_vecs: list[torch.Tensor]) -> torch.Tensor:
    """Append parameter-gradient vectors to an orthonormal basis Q (P, k) via reduced QR with rank filtering."""
    cols = [v / torch.clamp(v.norm(), min=1e-8) for v in new_vecs if v.norm().item() > 1e-8]
    if not cols:
        if existing_Q is None:
            raise ValueError("Cannot construct empty OGD basis.")
        return existing_Q
    V_new = torch.stack(cols, dim=1)
    M = V_new if existing_Q is None else torch.cat([existing_Q, V_new], dim=1)
    Q, R = torch.linalg.qr(M, mode="reduced")
    diag_r = torch.abs(torch.diag(R))
    keep = diag_r > (1e-5 * max(float(diag_r.max().item()), 1e-12))
    return Q[:, keep].contiguous()


def _project_backbone_step(
    model: SimpleCifarCNN,
    prev_feat_params: list[torch.Tensor],
    ogd_Q: torch.Tensor,
) -> None:
    """Project the realized AdamW parameter step delta_theta onto the exact orthogonal complement of ogd_Q."""
    with torch.no_grad():
        feat_params = list(model.features.parameters())
        delta = torch.cat([(p.detach() - p0).reshape(-1) for p, p0 in zip(feat_params, prev_feat_params, strict=True)])
        delta_proj = delta - ogd_Q @ (ogd_Q.T @ delta)
        off = 0
        for p, p0 in zip(feat_params, prev_feat_params, strict=True):
            n_el = p.numel()
            p.copy_(p0 + delta_proj[off : off + n_el].reshape_as(p))
            off += n_el


def _score_cl_model(
    kind: str,
    model: SimpleCifarCNN,
    X_in: torch.Tensor,
    n_seen: int,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    h_step: float = 1e-3,
    eval_bs: int = 256,
) -> torch.Tensor:
    """Compute (N, n_seen) higher-is-better class similarity/logit scores for CIL & TIL evaluation."""
    eye2 = torch.eye(2, dtype=X_in.dtype, device=X_in.device)
    in_shape = X_in.shape[1:]
    q_dirs = frame_2d.to(dtype=X_in.dtype, device=X_in.device).T.reshape(2, *in_shape)
    out_chunks = []
    with torch.no_grad():
        for i in range(0, X_in.shape[0], eval_bs):
            xb = X_in[i : i + eval_bs]
            nb = xb.shape[0]
            if kind == "etf_ce_masked":
                h_n = F.normalize(model.features(xb), dim=-1)
                out_chunks.append(14.0 * (h_n @ protos["etf"][:n_seen].T))
            elif kind in ("bw192_local", "bw192_geom_ewc_ogd"):
                X_3N = torch.cat([xb, xb + h_step * q_dirs[0], xb + h_step * q_dirs[1]], dim=0)
                Z = model(X_3N).reshape(3, nb, -1)
                J = torch.stack([(Z[1] - Z[0]) / h_step, (Z[2] - Z[0]) / h_step], dim=-1)
                Jf = J.reshape(nb, BW_FIBERS_WIDE, 2, 2)
                gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
                out_chunks.append(-compute_bures_wasserstein_dist_sq(gf, protos["bw_192"][:n_seen]))
            elif kind == "grass_local":
                X_3N = torch.cat([xb, xb + h_step * q_dirs[0], xb + h_step * q_dirs[1]], dim=0)
                Z = model(X_3N).reshape(3, nb, -1)
                J = torch.stack([(Z[1] - Z[0]) / h_step, (Z[2] - Z[0]) / h_step], dim=-1)
                g_gr = torch.einsum("nmi,nmj->nij", J, J) + 1e-6 * eye2[None]
                U = torch.einsum("nmi,nij->nmj", J, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                out_chunks.append(-compute_grassmann_chordal_dist_sq(U, protos["grass"][:n_seen]))
            else:
                # 1N CE logits (all CE arms + all Hybrid arms retain exact 1N inference speed!)
                out_chunks.append(model(xb)[:, :n_seen])
    return torch.cat(out_chunks, dim=0)


def train_and_eval_cl_arm(
    method_key: str,
    X_train: torch.Tensor,
    y_train_raw: torch.Tensor,
    X_test: torch.Tensor,
    y_test_raw: torch.Tensor,
    n_tasks: int = CL_N_TASKS_DEFAULT,
    epochs_per_task: int = CL_EPOCHS_PER_TASK_DEFAULT,
    batch_size: int = 256,
    replay_batch_size: int = 128,
    exemplars_per_class: int = CL_EXEMPLARS_PER_CLASS_DEFAULT,
    ewc_lambda: float = CL_EWC_LAMBDA_DEFAULT,
    channels: tuple[int, int, int] = (24, 48, 96),
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    fd_step: float = 1e-3,
    h_flat: float = 2e-2,
    seed: int = 7,
    task_seed: int = 42,
) -> dict[str, Any]:
    """Run one full T-task Split CIFAR-100 continual-learning arm end-to-end deterministically."""
    spec = CL_METHOD_BY_KEY[method_key]
    n_classes = int(y_train_raw.max().item()) + 1
    cls_per_task = n_classes // n_tasks
    _, inv_map = build_split_cifar100_tasks(n_classes=n_classes, n_tasks=n_tasks, seed=task_seed)
    y_tr_m = torch.as_tensor(inv_map[y_train_raw.detach().cpu().numpy()], dtype=torch.long)
    y_te_m = torch.as_tensor(inv_map[y_test_raw.detach().cpu().numpy()], dtype=torch.long)

    # Zero-leakage 2D PCA tangent frame & 32-dim PCA basis fit strictly on Task 1 training data
    t1_tr_idx = torch.nonzero(y_tr_m < cls_per_task, as_tuple=False).squeeze(-1)
    d0 = math.prod(X_train.shape[1:])
    frame_2d = compute_canonical_2frame(X_train[t1_tr_idx]) * math.sqrt(float(d0))
    pca_basis_32 = compute_pca_tangent_basis(X_train[t1_tr_idx], rank=32)

    # Pre-allocated fixed manifold prototypes (shared across all tasks with zero drift)
    c3 = int(channels[-1])
    protos: dict[str, Any] = {
        "etf": build_simplex_etf_prototypes(n_classes, c3, seed=0, dtype=X_train.dtype),
        "bw_192": build_bures_wasserstein_prototypes(
            n_classes, scale=BW_SCALE, n_fibers=BW_FIBERS_WIDE, metric_mode="euclidean", seed=0, dtype=X_train.dtype
        ),
        "grass": build_grassmann_prototypes(
            n_classes, output_dim=2 * n_classes, graph_embed=False, seed=0, dtype=X_train.dtype
        ),
        "beltrami": build_beltrami_prototypes(
            n_classes, radius=0.55, n_fibers=BELT_FIBERS, seed=0, dtype=X_train.dtype
        ),
    }

    if method_key in ("ce_global", "ce_masked", "ce_ewc", "ce_ogd", "ce_er", "ce_derpp"):
        out_dim = n_classes
    elif method_key == "etf_ce_masked":
        out_dim = c3
    elif method_key in ("bw192_local", "bw192_geom_ewc_ogd"):
        out_dim = 2 * BW_FIBERS_WIDE
    elif method_key == "grass_local":
        out_dim = 2 * n_classes
    elif method_key == "hybrid_bw_metric_kd":
        out_dim = n_classes + 2 * BW_FIBERS_WIDE
    elif method_key in ("hybrid_gb_geom_ogd", "hybrid_gb_tangent_kd"):
        out_dim = 3 * n_classes + 4 * BELT_FIBERS
    else:
        raise ValueError(f"Unknown continual learning method: {method_key}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleCifarCNN(out_dim=out_dim, channels=channels, seed=seed)
    if method_key == "etf_ce_masked":
        model.head = nn.Identity()

    n_params = int(sum(p.numel() for p in model.parameters()))
    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)
    eye2 = torch.eye(2, dtype=X_train.dtype)
    in_shape = X_train.shape[1:]
    q_can = frame_2d.T.reshape(2, *in_shape)

    t_bw = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
    a_bw = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)

    # Consolidation state (Group B) & tiny episodic buffer (Group C)
    ewc_fisher: dict[str, torch.Tensor] | None = None
    ewc_star: dict[str, torch.Tensor] | None = None
    ogd_Q: torch.Tensor | None = None
    buf_X: list[torch.Tensor] = []
    buf_y: list[torch.Tensor] = []
    buf_logits: list[torch.Tensor] = []
    buf_geom1: list[torch.Tensor] = []
    buf_geom2: list[torch.Tensor] = []

    # Task-1 probe subset for mechanistic backbone representation & pullback-metric drift tracking
    t1_te_idx = torch.nonzero(y_te_m < cls_per_task, as_tuple=False).squeeze(-1)
    X_t1_probe = X_test[t1_te_idx[: min(512, t1_te_idx.shape[0])]]
    ref_t1_feats: torch.Tensor | None = None
    ref_t1_gfeat: torch.Tensor | None = None

    cil_matrix: list[list[float]] = []
    til_matrix: list[list[float]] = []
    cil_avg_curve: list[float] = []
    til_avg_curve: list[float] = []
    auroc_curve: list[float] = []
    t1_feat_cos_curve: list[float] = []
    t1_metric_drift_curve: list[float] = []
    task_train_times: list[float] = []

    t_total0 = time.perf_counter()
    for task_id in range(n_tasks):
        c0 = task_id * cls_per_task
        c1 = c0 + cls_per_task
        tr_idx = torch.nonzero((y_tr_m >= c0) & (y_tr_m < c1), as_tuple=False).squeeze(-1)
        Xt, yt = X_train[tr_idx], y_tr_m[tr_idx]

        # Fresh optimizer + cosine schedule per sequential task (standard CL protocol)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs_per_task, 1))
        bs_eff = min(batch_size, Xt.shape[0])

        t_task0 = time.perf_counter()
        for _ep in range(epochs_per_task):
            perm = torch.randperm(Xt.shape[0], generator=g_perm)
            for i in range(0, Xt.shape[0], bs_eff):
                idx_b = perm[i : i + bs_eff]
                xb, yb = Xt[idx_b], yt[idx_b]
                fl = torch.rand(xb.shape[0], generator=g_perm) < 0.5
                if fl.any():
                    xb = xb.clone()
                    xb[fl] = torch.flip(xb[fl], dims=[-1])

                opt.zero_grad(set_to_none=True)
                nb = xb.shape[0]

                # --- Primary task loss ---
                if method_key == "ce_global":
                    loss = F.cross_entropy(model(xb)[:, :c1], yb)
                elif method_key in ("ce_masked", "ce_ewc", "ce_ogd"):
                    loss = F.cross_entropy(model(xb)[:, c0:c1], yb - c0)
                elif method_key == "etf_ce_masked":
                    h_n = F.normalize(model.features(xb), dim=-1)
                    logits = 14.0 * (h_n @ protos["etf"][c0:c1].T)
                    loss = F.cross_entropy(logits, yb - c0)
                elif method_key in ("bw192_local", "bw192_geom_ewc_ogd"):
                    X_3N = torch.cat([xb, xb + fd_step * q_can[0], xb + fd_step * q_can[1]], dim=0)
                    Z = model(X_3N).reshape(3, nb, out_dim)
                    J = torch.stack([(Z[1] - Z[0]) / fd_step, (Z[2] - Z[0]) / fd_step], dim=-1)
                    Jf = J.reshape(nb, BW_FIBERS_WIDE, 2, 2)
                    g_fib = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
                    loss, _ = bures_wasserstein_loss_from_metric(
                        g_fib, yb - c0, protos["bw_192"][c0:c1], temperature=t_bw, anchor_weight=a_bw
                    )
                elif method_key == "grass_local":
                    X_3N = torch.cat([xb, xb + fd_step * q_can[0], xb + fd_step * q_can[1]], dim=0)
                    Z = model(X_3N).reshape(3, nb, out_dim)
                    J = torch.stack([(Z[1] - Z[0]) / fd_step, (Z[2] - Z[0]) / fd_step], dim=-1)
                    g_gr = torch.einsum("nmi,nmj->nij", J, J) + 1e-6 * eye2[None]
                    U = torch.einsum("nmi,nij->nmj", J, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                    d2_gr = compute_grassmann_chordal_dist_sq(U, protos["grass"][c0:c1])
                    det_gr = torch.clamp(g_gr[:, 0, 0] * g_gr[:, 1, 1] - g_gr[:, 0, 1] * g_gr[:, 1, 0], min=1e-8)
                    loss = (
                        F.cross_entropy(-0.5 * 14.0 * d2_gr, yb - c0)
                        + 0.10 * d2_gr.gather(1, (yb - c0).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_gr) ** 2).mean()
                    )
                elif method_key == "hybrid_gb_geom_ogd":
                    frame_eff = sample_stiefel_2frame(
                        frame_2d, pca_basis=pca_basis_32, slice_jitter=0.15, random_sign=True, generator=g_reg
                    )
                    q_dirs = frame_eff.T.reshape(2, *in_shape)
                    X_3N = torch.cat([xb, xb + fd_step * q_dirs[0], xb + fd_step * q_dirs[1]], dim=0)
                    Z = model(X_3N).reshape(3, nb, out_dim)
                    loss_ce = F.cross_entropy(Z[0, :, c0:c1], yb - c0)
                    J_all = torch.stack([(Z[1] - Z[0]) / fd_step, (Z[2] - Z[0]) / fd_step], dim=-1)
                    J_g = J_all[:, n_classes : 3 * n_classes]
                    J_b = J_all[:, 3 * n_classes :]
                    g_gr = torch.einsum("nmi,nmj->nij", J_g, J_g) + 1e-6 * eye2[None]
                    U_gr = torch.einsum("nmi,nij->nmj", J_g, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                    d2_gr = compute_grassmann_chordal_dist_sq(U_gr, protos["grass"][c0:c1])
                    det_gr = torch.clamp(g_gr[:, 0, 0] * g_gr[:, 1, 1] - g_gr[:, 0, 1] * g_gr[:, 1, 0], min=1e-8)
                    l_gr = (
                        F.cross_entropy(-0.5 * 14.0 * d2_gr, yb - c0)
                        + 0.10 * d2_gr.gather(1, (yb - c0).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_gr) ** 2).mean()
                    )
                    J_bf = J_b.reshape(nb, BELT_FIBERS, 4, 2)
                    g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
                    d2_be = compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), protos["beltrami"][c0:c1])
                    det_bf = torch.clamp(g_bf[..., 0, 0] * g_bf[..., 1, 1] - g_bf[..., 0, 1] * g_bf[..., 1, 0], min=1e-8)
                    l_be = (
                        F.cross_entropy(-0.5 * 0.40 * d2_be, yb - c0)
                        + 0.02 * d2_be.gather(1, (yb - c0).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_bf) ** 2).mean()
                    )
                    loss = loss_ce + 0.35 * (0.5 * l_gr + 0.5 * l_be)
                elif method_key in ("ce_er", "ce_derpp"):
                    loss = F.cross_entropy(model(xb)[:, :c1], yb)
                    if buf_X:
                        bx = torch.cat(buf_X, dim=0)
                        by = torch.cat(buf_y, dim=0)
                        r_idx = torch.randint(0, bx.shape[0], (min(replay_batch_size, bx.shape[0]),), generator=g_perm)
                        xr, yr = bx[r_idx], by[r_idx]
                        flr = torch.rand(xr.shape[0], generator=g_perm) < 0.5
                        if flr.any():
                            xr = xr.clone()
                            xr[flr] = torch.flip(xr[flr], dims=[-1])
                        zr = model(xr)
                        loss = loss + 0.5 * F.cross_entropy(zr[:, :c1], yr)
                        if method_key == "ce_derpp":
                            bl = torch.cat(buf_logits, dim=0)[r_idx]
                            loss = loss + 0.25 * F.mse_loss(zr[:, :c0], bl[:, :c0])
                elif method_key == "hybrid_bw_metric_kd":
                    frame_eff = sample_stiefel_2frame(
                        frame_2d, pca_basis=pca_basis_32, slice_jitter=0.15, random_sign=True, generator=g_reg
                    )
                    q_dirs = frame_eff.T.reshape(2, *in_shape)
                    s1, s2 = h_flat * q_dirs[0], h_flat * q_dirs[1]
                    X_5N = torch.cat([xb, xb + s1, xb - s1, xb + s2, xb - s2], dim=0)
                    Z = model(X_5N).reshape(5, nb, out_dim)
                    z0, zp1, zm1, zp2, zm2 = Z[0], Z[1], Z[2], Z[3], Z[4]
                    loss_ce = F.cross_entropy(z0[:, :c1], yb)
                    J_bw = torch.stack(
                        [(zp1[:, n_classes:] - zm1[:, n_classes:]) / (2.0 * h_flat), (zp2[:, n_classes:] - zm2[:, n_classes:]) / (2.0 * h_flat)],
                        dim=-1,
                    ).reshape(nb, BW_FIBERS_WIDE, 2, 2)
                    g_fib = torch.einsum("nkai,nkaj->nkij", J_bw, J_bw) + 1e-6 * eye2[None, None]
                    loss_bw, _ = bures_wasserstein_loss_from_metric(
                        g_fib, yb - c0, protos["bw_192"][c0:c1], temperature=t_bw, anchor_weight=a_bw, label_smoothing=0.10
                    )
                    h11 = (zp1[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm1[:, n_classes:]) / (h_flat * h_flat)
                    h22 = (zp2[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm2[:, n_classes:]) / (h_flat * h_flat)
                    loss = loss_ce + 0.20 * loss_bw + 0.05 * 0.5 * (h11.pow(2).mean() + h22.pow(2).mean())

                    if buf_X:
                        bx = torch.cat(buf_X, dim=0)
                        by = torch.cat(buf_y, dim=0)
                        bl = torch.cat(buf_logits, dim=0)
                        bg = torch.cat(buf_geom1, dim=0)
                        r_idx = torch.randint(0, bx.shape[0], (min(replay_batch_size, bx.shape[0]),), generator=g_perm)
                        xr, yr, lr_old, gr_old = bx[r_idx], by[r_idx], bl[r_idx], bg[r_idx]
                        nr = xr.shape[0]
                        Xr_3N = torch.cat([xr, xr + fd_step * q_can[0], xr + fd_step * q_can[1]], dim=0)
                        Zr = model(Xr_3N).reshape(3, nr, out_dim)
                        Jr = torch.stack(
                            [(Zr[1, :, n_classes:] - Zr[0, :, n_classes:]) / fd_step, (Zr[2, :, n_classes:] - Zr[0, :, n_classes:]) / fd_step],
                            dim=-1,
                        ).reshape(nr, BW_FIBERS_WIDE, 2, 2)
                        gr_cur = torch.einsum("nkai,nkaj->nkij", Jr, Jr) + 1e-6 * eye2[None, None]
                        loss_mkd = compute_bures_wasserstein_matched_dist_sq(gr_cur, gr_old).mean() / float(BW_FIBERS_WIDE)
                        loss = (
                            loss
                            + 0.5 * F.cross_entropy(Zr[0, :, :c1], yr)
                            + 0.25 * F.mse_loss(Zr[0, :, :c0], lr_old[:, :c0])
                            + 1.0 * loss_mkd
                        )
                elif method_key == "hybrid_gb_tangent_kd":
                    frame_eff = sample_stiefel_2frame(
                        frame_2d, pca_basis=pca_basis_32, slice_jitter=0.15, random_sign=True, generator=g_reg
                    )
                    q_dirs = frame_eff.T.reshape(2, *in_shape)
                    X_3N = torch.cat([xb, xb + fd_step * q_dirs[0], xb + fd_step * q_dirs[1]], dim=0)
                    Z = model(X_3N).reshape(3, nb, out_dim)
                    loss_ce = F.cross_entropy(Z[0, :, :c1], yb)
                    J_all = torch.stack([(Z[1] - Z[0]) / fd_step, (Z[2] - Z[0]) / fd_step], dim=-1)
                    J_g = J_all[:, n_classes : 3 * n_classes]
                    J_b = J_all[:, 3 * n_classes :]
                    g_gr = torch.einsum("nmi,nmj->nij", J_g, J_g) + 1e-6 * eye2[None]
                    U_gr = torch.einsum("nmi,nij->nmj", J_g, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
                    d2_gr = compute_grassmann_chordal_dist_sq(U_gr, protos["grass"][c0:c1])
                    det_gr = torch.clamp(g_gr[:, 0, 0] * g_gr[:, 1, 1] - g_gr[:, 0, 1] * g_gr[:, 1, 0], min=1e-8)
                    l_gr = (
                        F.cross_entropy(-0.5 * 14.0 * d2_gr, yb - c0)
                        + 0.10 * d2_gr.gather(1, (yb - c0).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_gr) ** 2).mean()
                    )
                    J_bf = J_b.reshape(nb, BELT_FIBERS, 4, 2)
                    g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
                    d2_be = compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), protos["beltrami"][c0:c1])
                    det_bf = torch.clamp(g_bf[..., 0, 0] * g_bf[..., 1, 1] - g_bf[..., 0, 1] * g_bf[..., 1, 0], min=1e-8)
                    l_be = (
                        F.cross_entropy(-0.5 * 0.40 * d2_be, yb - c0)
                        + 0.02 * d2_be.gather(1, (yb - c0).unsqueeze(1)).mean()
                        + 0.001 * (torch.log(det_bf) ** 2).mean()
                    )
                    loss = loss_ce + 0.35 * (0.5 * l_gr + 0.5 * l_be)

                    if buf_X:
                        bx = torch.cat(buf_X, dim=0)
                        by = torch.cat(buf_y, dim=0)
                        bl = torch.cat(buf_logits, dim=0)
                        bu = torch.cat(buf_geom1, dim=0)
                        bmu = torch.cat(buf_geom2, dim=0)
                        r_idx = torch.randint(0, bx.shape[0], (min(replay_batch_size, bx.shape[0]),), generator=g_perm)
                        xr, yr, lr_old, ur_old, mur_old = bx[r_idx], by[r_idx], bl[r_idx], bu[r_idx], bmu[r_idx]
                        nr = xr.shape[0]
                        Xr_3N = torch.cat([xr, xr + fd_step * q_can[0], xr + fd_step * q_can[1]], dim=0)
                        Zr = model(Xr_3N).reshape(3, nr, out_dim)
                        Jr = torch.stack([(Zr[1] - Zr[0]) / fd_step, (Zr[2] - Zr[0]) / fd_step], dim=-1)
                        Jrg = Jr[:, n_classes : 3 * n_classes]
                        Jrb = Jr[:, 3 * n_classes :]
                        gr_g = torch.einsum("nmi,nmj->nij", Jrg, Jrg) + 1e-6 * eye2[None]
                        Ur = torch.einsum("nmi,nij->nmj", Jrg, _sym2_inv_sqrt_analytic(gr_g, eps=1e-8))
                        ov = torch.einsum("nmi,nmj->nij", Ur, ur_old)
                        loss_gr_kd = torch.clamp(2.0 - (ov * ov).sum(dim=(1, 2)), min=0.0).mean()
                        Jrb_f = Jrb.reshape(nr, BELT_FIBERS, 4, 2)
                        gr_b = torch.einsum("nkai,nkaj->nkij", Jrb_f, Jrb_f) + 1e-6 * eye2[None, None]
                        mur = compute_beltrami_coeff(gr_b)
                        loss_be_kd = (mur - mur_old).pow(2).sum(dim=-1).mean()
                        loss = (
                            loss
                            + 0.5 * F.cross_entropy(Zr[0, :, :c1], yr)
                            + 0.25 * F.mse_loss(Zr[0, :, :c0], lr_old[:, :c0])
                            + 1.0 * (loss_gr_kd + loss_be_kd)
                        )

                # --- Group B: Diagonal Fisher / Riemannian Parameter-FIM EWC penalty ---
                if method_key in ("ce_ewc", "bw192_geom_ewc_ogd", "hybrid_gb_geom_ogd") and ewc_fisher is not None and ewc_star is not None:
                    pen = torch.zeros((), dtype=X_train.dtype)
                    for name_p, p in model.named_parameters():
                        pen = pen + (ewc_fisher[name_p] * (p - ewc_star[name_p]).pow(2)).sum()
                    loss = loss + float(ewc_lambda) * pen

                # --- Group B: Exact-step Orthogonal Gradient Projection on backbone ---
                if method_key in ("ce_ogd", "bw192_geom_ewc_ogd", "hybrid_gb_geom_ogd") and ogd_Q is not None:
                    prev_feat = [p.detach().clone() for p in model.features.parameters()]
                    loss.backward()
                    opt.step()
                    _project_backbone_step(model, prev_feat, ogd_Q)
                else:
                    loss.backward()
                    opt.step()
            lr_sched.step()
        task_train_times.append(time.perf_counter() - t_task0)

        # --- Post-task consolidation (Group B) ---
        if method_key in ("ce_ewc", "bw192_geom_ewc_ogd", "hybrid_gb_geom_ogd") and task_id < n_tasks - 1:
            fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
            n_f_max = min(1024, Xt.shape[0])
            n_seen_f = 0
            f_bs = min(128, n_f_max)
            for j in range(0, n_f_max, f_bs):
                xb_f, yb_f = Xt[j : j + f_bs], yt[j : j + f_bs]
                nf = xb_f.shape[0]
                model.zero_grad(set_to_none=True)
                if method_key == "ce_ewc":
                    l_f = F.cross_entropy(model(xb_f)[:, c0:c1], yb_f - c0)
                elif method_key == "bw192_geom_ewc_ogd":
                    X_3N = torch.cat([xb_f, xb_f + fd_step * q_can[0], xb_f + fd_step * q_can[1]], dim=0)
                    Zf = model(X_3N).reshape(3, nf, out_dim)
                    Jf = torch.stack([(Zf[1] - Zf[0]) / fd_step, (Zf[2] - Zf[0]) / fd_step], dim=-1).reshape(nf, BW_FIBERS_WIDE, 2, 2)
                    gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-6 * eye2[None, None]
                    l_f, _ = bures_wasserstein_loss_from_metric(
                        gf, yb_f - c0, protos["bw_192"][c0:c1], temperature=t_bw, anchor_weight=a_bw
                    )
                else:
                    X_3N = torch.cat([xb_f, xb_f + fd_step * q_can[0], xb_f + fd_step * q_can[1]], dim=0)
                    Zf = model(X_3N).reshape(3, nf, out_dim)
                    l_ce_f = F.cross_entropy(Zf[0, :, c0:c1], yb_f - c0)
                    Jf = torch.stack([(Zf[1] - Zf[0]) / fd_step, (Zf[2] - Zf[0]) / fd_step], dim=-1)
                    Jfg, Jfb = Jf[:, n_classes : 3 * n_classes], Jf[:, 3 * n_classes :]
                    gg = torch.einsum("nmi,nmj->nij", Jfg, Jfg) + 1e-6 * eye2[None]
                    Uf = torch.einsum("nmi,nij->nmj", Jfg, _sym2_inv_sqrt_analytic(gg, eps=1e-8))
                    d2g = compute_grassmann_chordal_dist_sq(Uf, protos["grass"][c0:c1])
                    l_gr_f = F.cross_entropy(-0.5 * 14.0 * d2g, yb_f - c0)
                    Jfb_f = Jfb.reshape(nf, BELT_FIBERS, 4, 2)
                    gb = torch.einsum("nkai,nkaj->nkij", Jfb_f, Jfb_f) + 1e-6 * eye2[None, None]
                    d2b = compute_poincare_dist_sq(compute_beltrami_coeff(gb), protos["beltrami"][c0:c1])
                    l_be_f = F.cross_entropy(-0.5 * 0.40 * d2b, yb_f - c0)
                    l_f = l_ce_f + 0.35 * (0.5 * l_gr_f + 0.5 * l_be_f)
                l_f.backward()
                for n_p, p in model.named_parameters():
                    if p.grad is not None:
                        fisher[n_p] += p.grad.detach().pow(2) * float(nf)
                n_seen_f += nf
            for n_p in fisher:
                fisher[n_p] /= float(max(n_seen_f, 1))
            ewc_fisher = fisher if ewc_fisher is None else {n_p: ewc_fisher[n_p] + fisher[n_p] for n_p in fisher}
            ewc_star = {n_p: p.detach().clone() for n_p, p in model.named_parameters()}

        if method_key in ("ce_ogd", "bw192_geom_ewc_ogd", "hybrid_gb_geom_ogd") and task_id < n_tasks - 1:
            vecs: list[torch.Tensor] = []
            for cls_id in range(c0, c1):
                c_idx = torch.nonzero(yt == cls_id, as_tuple=False).squeeze(-1)[:16]
                if c_idx.numel() == 0:
                    continue
                xc = Xt[c_idx]
                nc = xc.shape[0]
                model.zero_grad(set_to_none=True)
                if method_key == "ce_ogd":
                    model(xc)[:, cls_id].mean().backward()
                elif method_key == "bw192_geom_ewc_ogd":
                    X_3N = torch.cat([xc, xc + fd_step * q_can[0], xc + fd_step * q_can[1]], dim=0)
                    Zc = model(X_3N).reshape(3, nc, out_dim)
                    Jc = torch.stack([(Zc[1] - Zc[0]) / fd_step, (Zc[2] - Zc[0]) / fd_step], dim=-1).reshape(nc, BW_FIBERS_WIDE, 2, 2)
                    gc = torch.einsum("nkai,nkaj->nkij", Jc, Jc) + 1e-6 * eye2[None, None]
                    p_target = protos["bw_192"][cls_id : cls_id + 1].expand(nc, -1, -1, -1)
                    compute_bures_wasserstein_matched_dist_sq(gc, p_target).mean().backward()
                else:
                    X_3N = torch.cat([xc, xc + fd_step * q_can[0], xc + fd_step * q_can[1]], dim=0)
                    Zc = model(X_3N).reshape(3, nc, out_dim)
                    Jc = torch.stack([(Zc[1] - Zc[0]) / fd_step, (Zc[2] - Zc[0]) / fd_step], dim=-1)
                    Jcg = Jc[:, n_classes : 3 * n_classes]
                    gg = torch.einsum("nmi,nmj->nij", Jcg, Jcg) + 1e-6 * eye2[None]
                    Uc = torch.einsum("nmi,nij->nmj", Jcg, _sym2_inv_sqrt_analytic(gg, eps=1e-8))
                    d2g = compute_grassmann_chordal_dist_sq(Uc, protos["grass"][cls_id : cls_id + 1]).mean()
                    (Zc[0, :, cls_id].mean() - 0.5 * d2g).backward()
                v = torch.cat([p.grad.detach().reshape(-1) for p in model.features.parameters() if p.grad is not None])
                vecs.append(v)
            ogd_Q = _append_orthonormal_basis(ogd_Q, vecs)

        # --- Post-task episodic buffer capture (Group C, strictly <= exemplars_per_class per class) ---
        if spec.uses_replay and task_id < n_tasks - 1:
            sel_parts = []
            for cls_id in range(c0, c1):
                c_idx = torch.nonzero(yt == cls_id, as_tuple=False).squeeze(-1)[:exemplars_per_class]
                if c_idx.numel() > 0:
                    sel_parts.append(c_idx)
            sel_idx = torch.cat(sel_parts, dim=0)
            xs, ys = Xt[sel_idx].clone(), yt[sel_idx].clone()
            with torch.no_grad():
                buf_X.append(xs)
                buf_y.append(ys)
                if method_key == "ce_derpp":
                    buf_logits.append(model(xs).clone())
                elif method_key == "hybrid_bw_metric_kd":
                    Xs_3N = torch.cat([xs, xs + fd_step * q_can[0], xs + fd_step * q_can[1]], dim=0)
                    Zs = model(Xs_3N).reshape(3, xs.shape[0], out_dim)
                    Js = torch.stack(
                        [(Zs[1, :, n_classes:] - Zs[0, :, n_classes:]) / fd_step, (Zs[2, :, n_classes:] - Zs[0, :, n_classes:]) / fd_step],
                        dim=-1,
                    ).reshape(xs.shape[0], BW_FIBERS_WIDE, 2, 2)
                    gs = torch.einsum("nkai,nkaj->nkij", Js, Js) + 1e-6 * eye2[None, None]
                    buf_logits.append(Zs[0, :, :n_classes].clone())
                    buf_geom1.append(gs.clone())
                elif method_key == "hybrid_gb_tangent_kd":
                    Xs_3N = torch.cat([xs, xs + fd_step * q_can[0], xs + fd_step * q_can[1]], dim=0)
                    Zs = model(Xs_3N).reshape(3, xs.shape[0], out_dim)
                    Js = torch.stack([(Zs[1] - Zs[0]) / fd_step, (Zs[2] - Zs[0]) / fd_step], dim=-1)
                    Jsg, Jsb = Js[:, n_classes : 3 * n_classes], Js[:, 3 * n_classes :]
                    gg = torch.einsum("nmi,nmj->nij", Jsg, Jsg) + 1e-6 * eye2[None]
                    Us = torch.einsum("nmi,nij->nmj", Jsg, _sym2_inv_sqrt_analytic(gg, eps=1e-8))
                    Jsb_f = Jsb.reshape(xs.shape[0], BELT_FIBERS, 4, 2)
                    gb = torch.einsum("nkai,nkaj->nkij", Jsb_f, Jsb_f) + 1e-6 * eye2[None, None]
                    mus = compute_beltrami_coeff(gb)
                    buf_logits.append(Zs[0, :, :n_classes].clone())
                    buf_geom1.append(Us.clone())
                    buf_geom2.append(mus.clone())

        # --- Post-task evaluation on ALL seen classes (CIL + TIL + Margin AUROC + Task-1 Drift) ---
        seen_mask = y_te_m < c1
        X_ev, y_ev = X_test[seen_mask], y_te_m[seen_mask]
        scores = _score_cl_model(method_key, model, X_ev, n_seen=c1, frame_2d=frame_2d, protos=protos, h_step=fd_step)
        cil_row: list[float] = []
        til_row: list[float] = []
        for tau in range(n_tasks):
            if tau <= task_id:
                tm = (y_ev >= tau * cls_per_task) & (y_ev < (tau + 1) * cls_per_task)
                cil_acc = (scores[tm].argmax(dim=-1) == y_ev[tm]).float().mean().item() * 100.0
                til_preds = scores[tm, tau * cls_per_task : (tau + 1) * cls_per_task].argmax(dim=-1) + tau * cls_per_task
                til_acc = (til_preds == y_ev[tm]).float().mean().item() * 100.0
                cil_row.append(float(cil_acc))
                til_row.append(float(til_acc))
            else:
                cil_row.append(0.0)
                til_row.append(0.0)
        cil_matrix.append(cil_row)
        til_matrix.append(til_row)
        cil_avg_curve.append(float(np.mean(cil_row[: task_id + 1])))
        til_avg_curve.append(float(np.mean(til_row[: task_id + 1])))

        corr_all = (scores.argmax(dim=-1) == y_ev).cpu().numpy()
        top2 = torch.topk(scores, k=min(2, c1), dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).cpu().numpy() if top2.shape[1] >= 2 else np.zeros(len(corr_all))
        auroc = float(roc_auc_score(corr_all.astype(np.int32), margins)) if (corr_all.any() and (~corr_all).any()) else 0.5
        auroc_curve.append(auroc)

        # Universal Task-1 backbone feature cosine retention & pullback-metric drift
        cur_t1_feats, cur_t1_gfeat = _backbone_feature_and_metric(model, X_t1_probe, frame_2d=frame_2d, h=fd_step)
        if ref_t1_feats is None or ref_t1_gfeat is None:
            ref_t1_feats = cur_t1_feats
            ref_t1_gfeat = cur_t1_gfeat
            t1_feat_cos_curve.append(1.0)
            t1_metric_drift_curve.append(0.0)
        else:
            cos_sim = float((cur_t1_feats * ref_t1_feats).sum(dim=-1).mean().item())
            k_fib_f = cur_t1_gfeat.shape[1]
            bw_drift = float(
                torch.sqrt(torch.clamp(compute_bures_wasserstein_matched_dist_sq(cur_t1_gfeat, ref_t1_gfeat) / float(k_fib_f), min=0.0))
                .mean()
                .item()
            )
            t1_feat_cos_curve.append(cos_sim)
            t1_metric_drift_curve.append(bw_drift)

    total_time_s = time.perf_counter() - t_total0
    cil_summary = compute_cl_summary_metrics(cil_matrix)
    til_summary = compute_cl_summary_metrics(til_matrix)
    return {
        "method": method_key,
        "label": spec.label,
        "short": spec.short,
        "group": spec.group,
        "uses_replay": spec.uses_replay,
        "stencil": spec.stencil,
        "out_dim": out_dim,
        "params": n_params,
        "n_tasks": n_tasks,
        "cls_per_task": cls_per_task,
        "epochs_per_task": epochs_per_task,
        "exemplars_per_class": exemplars_per_class if spec.uses_replay else 0,
        "cil_matrix": cil_matrix,
        "til_matrix": til_matrix,
        "cil_avg_curve": cil_avg_curve,
        "til_avg_curve": til_avg_curve,
        "cil_summary": cil_summary,
        "til_summary": til_summary,
        "auroc_curve": auroc_curve,
        "final_auroc": auroc_curve[-1],
        "t1_feat_cos_curve": t1_feat_cos_curve,
        "t1_metric_drift_curve": t1_metric_drift_curve,
        "task_train_times_s": task_train_times,
        "total_time_s": float(total_time_s),
    }


def _cl_config_signature(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def run_split_cifar100_continual(
    method_keys: Sequence[str] | None = None,
    n_tasks: int = CL_N_TASKS_DEFAULT,
    epochs_per_task: int = CL_EPOCHS_PER_TASK_DEFAULT,
    batch_size: int = 256,
    replay_batch_size: int = 128,
    exemplars_per_class: int = CL_EXEMPLARS_PER_CLASS_DEFAULT,
    ewc_lambda: float = CL_EWC_LAMBDA_DEFAULT,
    channels: tuple[int, int, int] = (24, 48, 96),
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    fd_step: float = 1e-3,
    h_flat: float = 2e-2,
    seed: int = 7,
    task_seed: int = 42,
    n_test: int | None = None,
    parallel: bool = True,
    max_cores: int | None = None,
    max_concurrent: int | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all Split CIFAR-100 continual-learning arms via LPT-scheduled isolated subprocesses with atomic JSON caching."""
    keys = [s.key for s in CL_METHOD_SPECS] if method_keys is None else list(method_keys)
    run_cfg = {
        "n_tasks": int(n_tasks),
        "epochs_per_task": int(epochs_per_task),
        "batch_size": int(batch_size),
        "replay_batch_size": int(replay_batch_size),
        "exemplars_per_class": int(exemplars_per_class),
        "ewc_lambda": float(ewc_lambda),
        "channels": list(channels),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "fd_step": float(fd_step),
        "h_flat": float(h_flat),
        "seed": int(seed),
        "task_seed": int(task_seed),
        "n_test": None if n_test is None else int(n_test),
        "version": 1,
    }
    sig = _cl_config_signature(run_cfg)
    c_root = (
        Path.home() / ".cache" / "diffgeom" / "continual" / sig
        if cache_dir is None
        else Path(cache_dir) / sig
    )
    c_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[float, str, Path]] = []
    for k in keys:
        out_p = c_root / f"{k}.json"
        if use_cache and out_p.exists():
            results[k] = json.loads(out_p.read_text(encoding="utf-8"))
        else:
            pending.append((_CL_COST_MULT.get(k, 2.0), k, out_p))

    total_jobs = len(keys)
    cached_count = total_jobs - len(pending)
    if verbose:
        print(
            f"Split CIFAR-100 Continual Learning [{sig}]: {total_jobs} arms "
            f"({n_tasks} tasks x {epochs_per_task} ep) | cached={cached_count}, to_run={len(pending)}",
            flush=True,
        )
    if not pending:
        return results

    # Ensure CIFAR-100 archive is downloaded/cached once before spawning workers
    X_tr, y_tr, X_te, y_te, _ = get_cifar100_dataset(
        n_train=None, n_test=n_test, seed=task_seed, dtype=torch.float32, return_meta=True
    )

    if not parallel or len(pending) == 1:
        for idx_j, (_, m_key, out_p) in enumerate(pending, start=1):
            res = train_and_eval_cl_arm(
                method_key=m_key,
                X_train=X_tr,
                y_train_raw=y_tr,
                X_test=X_te,
                y_test_raw=y_te,
                n_tasks=n_tasks,
                epochs_per_task=epochs_per_task,
                batch_size=batch_size,
                replay_batch_size=replay_batch_size,
                exemplars_per_class=exemplars_per_class,
                ewc_lambda=ewc_lambda,
                channels=channels,
                lr=lr,
                weight_decay=weight_decay,
                fd_step=fd_step,
                h_flat=h_flat,
                seed=seed,
                task_seed=task_seed,
            )
            tmp_p = out_p.with_suffix(".json.tmp")
            tmp_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
            os.replace(tmp_p, out_p)
            results[m_key] = res
            if verbose:
                print(
                    f"  [{cached_count + idx_j:2d}/{total_jobs}] {m_key:<22s} -> "
                    f"CIL={res['cil_summary']['final_avg']:5.2f}% (BWT={res['cil_summary']['bwt']:+6.2f}) | "
                    f"TIL={res['til_summary']['final_avg']:5.2f}% (BWT={res['til_summary']['bwt']:+6.2f}) | "
                    f"AUC={res['final_auroc']:.3f} ({res['total_time_s']:.1f}s)",
                    flush=True,
                )
        return results

    del X_tr, y_tr, X_te, y_te
    pending.sort(key=lambda item: item[0], reverse=True)
    cpu_cnt = os.cpu_count() or 8
    core_budget = min(cpu_cnt, 48) if max_cores is None else max(1, int(max_cores))
    worker_cap = max(1, min(12, core_budget // 4)) if max_concurrent is None else max(1, int(max_concurrent))

    cfg_path = c_root / "run_config.json"
    cfg_path.write_text(json.dumps(run_cfg, indent=1), encoding="utf-8")

    pkg_src = str(Path(__file__).resolve().parents[1])
    base_env = os.environ.copy()
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{pkg_src}{os.pathsep}{existing_pp}" if existing_pp else pkg_src
    base_env["KMP_BLOCKTIME"] = "0"

    active: list[tuple[subprocess.Popen[str], str, int, Path]] = []
    used_cores = 0
    done_count = cached_count
    t_wall0 = time.perf_counter()

    if verbose:
        print(
            f"  Scheduling {len(pending)} CL arms (LPT) | core_budget={core_budget}, max_concurrent={worker_cap}",
            flush=True,
        )

    queue = list(pending)
    while queue or active:
        launched = True
        while launched and queue and len(active) < worker_cap:
            launched = False
            for q_idx, (est_c, m_key, out_p) in enumerate(queue):
                req_thr = min(8, core_budget) if (est_c >= 4.5 and core_budget >= 8) else min(4, core_budget)
                if active and (used_cores + req_thr > core_budget):
                    if (core_budget - used_cores) >= 4 and est_c < 4.5:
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
                    "diffgeom.continual",
                    "--config",
                    str(cfg_path),
                    "--method",
                    m_key,
                    "--output",
                    str(out_p),
                    "--threads",
                    str(req_thr),
                ]
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                active.append((proc, m_key, req_thr, out_p))
                used_cores += req_thr
                launched = True
                break

        still_active: list[tuple[subprocess.Popen[str], str, int, Path]] = []
        any_done = False
        for proc, m_key, req_thr, out_p in active:
            rc = proc.poll()
            if rc is None:
                still_active.append((proc, m_key, req_thr, out_p))
                continue
            any_done = True
            used_cores -= req_thr
            out_s, err_s = proc.communicate()
            if rc != 0:
                for p_rem, *_ in still_active:
                    p_rem.terminate()
                raise RuntimeError(
                    f"CL worker failed for {m_key} with exit code {rc}.\nSTDOUT:\n{out_s}\nSTDERR:\n{err_s}"
                )
            res = json.loads(out_p.read_text(encoding="utf-8"))
            results[m_key] = res
            done_count += 1
            if verbose:
                elap = (time.perf_counter() - t_wall0) / 60.0
                print(
                    f"  [{done_count:2d}/{total_jobs} | {elap:5.1f}m] {m_key:<22s} (thr={req_thr:2d}) -> "
                    f"CIL={res['cil_summary']['final_avg']:5.2f}% (BWT={res['cil_summary']['bwt']:+6.2f}) | "
                    f"TIL={res['til_summary']['final_avg']:5.2f}% (BWT={res['til_summary']['bwt']:+6.2f}) | "
                    f"AUC={res['final_auroc']:.3f} ({res['total_time_s']:.1f}s)",
                    flush=True,
                )
        active = still_active
        if not any_done and active:
            time.sleep(0.4)

    if verbose:
        print(f"Completed all {total_jobs} CL arms in {(time.perf_counter() - t_wall0) / 60.0:.2f} min.", flush=True)
    return results


def _worker_cli() -> None:
    parser = argparse.ArgumentParser(description="Single-arm Split CIFAR-100 continual learning worker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    X_tr, y_tr, X_te, y_te, _ = get_cifar100_dataset(
        n_train=None, n_test=cfg["n_test"], seed=cfg["task_seed"], dtype=torch.float32, return_meta=True
    )
    res = train_and_eval_cl_arm(
        method_key=args.method,
        X_train=X_tr,
        y_train_raw=y_tr,
        X_test=X_te,
        y_test_raw=y_te,
        n_tasks=cfg["n_tasks"],
        epochs_per_task=cfg["epochs_per_task"],
        batch_size=cfg["batch_size"],
        replay_batch_size=cfg["replay_batch_size"],
        exemplars_per_class=cfg["exemplars_per_class"],
        ewc_lambda=cfg["ewc_lambda"],
        channels=tuple(cfg["channels"]),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        fd_step=cfg["fd_step"],
        h_flat=cfg["h_flat"],
        seed=cfg["seed"],
        task_seed=cfg["task_seed"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = args.output.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.replace(tmp_p, args.output)


def cl_method_specs_as_dicts() -> list[dict[str, Any]]:
    """Export CL_METHOD_SPECS as plain dictionaries."""
    return [asdict(s) for s in CL_METHOD_SPECS]


if __name__ == "__main__":
    _worker_cli()
