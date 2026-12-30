"""CIFAR-100 superclass-disjoint few-shot learning, zero-shot retrieval, and cross-domain transfer suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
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

from .data_ablation import (
    BELT_FIBERS,
    BW_FIBERS_WIDE,
    build_all_prototypes,
    compute_objective_loss,
)
from .geometry import (
    SimpleCifarCNN,
    _sym2_inv_sqrt_analytic,
    compute_canonical_2frame,
    compute_pca_tangent_basis,
    get_cifar100_dataset,
)
from .robustness import from_pixel_space, get_svhn_test_dataset

N_BASE_SUPERCLASSES = 16
N_BASE_CLASSES = 80
N_NOVEL_CLASSES = 20
COS_CE_SCALE_DEFAULT = 16.0


@dataclass(frozen=True)
class FewShotMethodSpec:
    """Metadata for a model in the superclass-disjoint few-shot & transfer benchmark."""

    key: str
    label: str
    short: str
    family: str
    stencil: str
    color: str


FS_METHOD_SPECS: tuple[FewShotMethodSpec, ...] = (
    # Classical & Metric-Learning Baselines (3)
    FewShotMethodSpec("ce", "1. Cross-Entropy Baseline", "Cross-Entropy", "Baseline", "1N", "#1f77b4"),
    FewShotMethodSpec("ce_ls", "2. CE + Label Smoothing (0.10)", "CE + LS(0.1)", "Baseline", "1N", "#6baed6"),
    FewShotMethodSpec("cos_ce", "3. Cosine-Norm CE (s=16)", "Cosine-CE", "Baseline", "1N", "#4a4a4a"),
    # Pure High-DOF Geometric Manifolds (3)
    FewShotMethodSpec("bw_192", "4. Pure BW-192 (96-fib SPD)", "BW (192)", "Pure Geom", "3N", "#e6550d"),
    FewShotMethodSpec("bw_combo5n", "5. Pure BW Combo 5N (d_L=192)", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    FewShotMethodSpec("grass", "6. Pure Grassmannian Gr(2,160)", "Grassmannian", "Pure Geom", "3N", "#d62728"),
    # Hybrid CE + Geometric Auxiliary (2)
    FewShotMethodSpec("ce_bw_flat", "7. Hybrid CE + BW/Flatness", "CE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    FewShotMethodSpec("ce_gauss_beltrami", "8. Hybrid CE + Gauss/Beltrami", "CE + Gauss/Belt", "Hybrid", "3N", "#00a896"),
)

FS_METHOD_BY_KEY: dict[str, FewShotMethodSpec] = {s.key: s for s in FS_METHOD_SPECS}

_FS_TRAIN_COST: dict[str, float] = {
    "ce": 1.0,
    "ce_ls": 1.0,
    "cos_ce": 1.05,
    "bw_192": 3.0,
    "grass": 3.0,
    "ce_gauss_beltrami": 3.2,
    "bw_combo5n": 5.0,
    "ce_bw_flat": 5.2,
}


def build_superclass_fewshot_split(
    fine_to_coarse: torch.Tensor | np.ndarray,
    n_novel_superclasses: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition CIFAR-100 classes strictly by superclass into disjoint Base (80) and Novel (20) classes."""
    f2c = fine_to_coarse.detach().cpu().numpy() if isinstance(fine_to_coarse, torch.Tensor) else np.asarray(fine_to_coarse)
    n_coarse = int(f2c.max()) + 1
    rng = np.random.RandomState(seed)
    coarse_perm = rng.permutation(n_coarse)
    novel_coarse = sorted(coarse_perm[:n_novel_superclasses].tolist())
    base_coarse = sorted(coarse_perm[n_novel_superclasses:].tolist())

    novel_coarse_set = set(novel_coarse)
    base_classes = sorted([c for c in range(len(f2c)) if int(f2c[c]) not in novel_coarse_set])
    novel_classes = sorted([c for c in range(len(f2c)) if int(f2c[c]) in novel_coarse_set])

    base_map = {orig: i for i, orig in enumerate(base_classes)}
    novel_map = {orig: i for i, orig in enumerate(novel_classes)}
    return {
        "base_coarse": base_coarse,
        "novel_coarse": novel_coarse,
        "base_classes": base_classes,
        "novel_classes": novel_classes,
        "base_map": base_map,
        "novel_map": novel_map,
    }


def _filter_and_remap(
    X: torch.Tensor,
    y: torch.Tensor,
    class_map: dict[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    y_np = y.cpu().numpy()
    keep = np.array([int(v) in class_map for v in y_np], dtype=bool)
    idx = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long)
    y_new = torch.tensor([class_map[int(v)] for v in y_np[keep]], dtype=torch.long)
    return X[idx], y_new


def _fs_out_dim(method_key: str, n_base: int) -> int:
    if method_key in ("ce", "ce_ls", "cos_ce"):
        return n_base
    if method_key in ("bw_192", "bw_combo5n"):
        return 2 * BW_FIBERS_WIDE
    if method_key == "grass":
        return 2 * n_base
    if method_key == "ce_bw_flat":
        return n_base + 2 * BW_FIBERS_WIDE
    if method_key == "ce_gauss_beltrami":
        return 3 * n_base + 4 * BELT_FIBERS
    raise ValueError(f"Unknown few-shot method: {method_key}")


def _cos_ce_logits(model: SimpleCifarCNN, xb: torch.Tensor, scale: float = COS_CE_SCALE_DEFAULT) -> torch.Tensor:
    feat = F.normalize(model.features(xb), p=2, dim=-1)
    w_norm = F.normalize(model.head.weight, p=2, dim=-1)
    return float(scale) * (feat @ w_norm.T)


def _compute_fs_loss(
    method_key: str,
    model: SimpleCifarCNN,
    xb: torch.Tensor,
    yb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    pca_basis_32: torch.Tensor | None,
    n_base: int,
    reg_generator: torch.Generator | None,
) -> torch.Tensor:
    if method_key == "ce_ls":
        return F.cross_entropy(model(xb), yb, label_smoothing=0.10)
    if method_key == "cos_ce":
        return F.cross_entropy(_cos_ce_logits(model, xb), yb)
    return compute_objective_loss(
        method_key,
        model,
        xb,
        yb,
        frame_2d=frame_2d,
        protos=protos,
        pca_basis_32=pca_basis_32,
        use_fd=True,
        fd_step=1e-3,
        fd_curv_step=2e-2,
        n_classes=n_base,
        reg_generator=reg_generator,
    )


def _sym2_log_vec(g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Closed-form Log-Euclidean vectorization of 2x2 SPD tensors (..., 2, 2) -> (..., 3)."""
    a = g[..., 0, 0]
    b = g[..., 0, 1]
    d = g[..., 1, 1]
    tr = a + d
    diff = a - d
    disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * b * b, min=1e-12))
    lam1 = torch.clamp(0.5 * (tr + disc), min=eps)
    lam2 = torch.clamp(0.5 * (tr - disc), min=eps)
    l1 = torch.log(lam1)
    l2 = torch.log(lam2)
    # Eigenvector corresponding to lam1: (b, lam1 - a) or (1, 0) when b ~ 0
    # Use analytic spectral formula: log(G) = c0 * I + c1 * (G - 0.5*tr*I)
    c0 = 0.5 * (l1 + l2)
    c1 = torch.where(disc > 1e-6, (l1 - l2) / disc, 1.0 / torch.clamp(0.5 * tr, min=eps))
    lg00 = c0 + 0.5 * c1 * diff
    lg11 = c0 - 0.5 * c1 * diff
    lg01 = c1 * b
    return torch.stack([lg00, math.sqrt(2.0) * lg01, lg11], dim=-1)


def extract_dual_order_features(
    method_key: str,
    model: SimpleCifarCNN,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    n_base: int = N_BASE_CLASSES,
    fd_step: float = 1e-3,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Extract 0th-order backbone embeddings AND 1st-order Riemannian pullback descriptors (zero labels used).

    Returns L2-normalized tensors on CPU:
      - ``h_raw``: (N, d_feat) raw backbone features (for Effective Rank & Fisher Ratio)
      - ``h_cos``: (N, d_feat) L2-normalized 0th-order backbone embeddings
      - ``g_bb``:  (N, 3*(d_feat//2)) L2-normalized Log-Euclidean SPD pullback descriptor of the shared backbone
      - ``g_head``: (N, D_g) L2-normalized head-level Riemannian pullback descriptor (SPD or Grassmann projection)
    """
    model.eval()
    in_shape = X.shape[1:]
    q_dirs = frame_2d.to(dtype=X.dtype, device=X.device).T.reshape(2, *in_shape)
    eye2 = torch.eye(2, dtype=X.dtype, device=X.device)

    h_raw_parts = []
    g_bb_parts = []
    g_head_parts = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            xb = X[i : i + batch_size]
            nb = xb.shape[0]
            X_3N = torch.cat([xb, xb + fd_step * q_dirs[0], xb + fd_step * q_dirs[1]], dim=0)
            H_3 = model.features(X_3N).reshape(3, nb, -1)
            h0 = H_3[0]
            h_raw_parts.append(h0.cpu())

            # Universal 1st-order backbone pullback metric: group d_feat channels into (d_feat//2) 2x2 SPD fibers
            J_bb = torch.stack([(H_3[1] - H_3[0]) / fd_step, (H_3[2] - H_3[0]) / fd_step], dim=-1)  # (B, d, 2)
            k_bb = J_bb.shape[1] // 2
            J_bb_f = J_bb[:, : 2 * k_bb, :].reshape(nb, k_bb, 2, 2)
            g_bb = torch.einsum("nkai,nkaj->nkij", J_bb_f, J_bb_f) + 1e-5 * eye2[None, None]
            g_bb_vec = _sym2_log_vec(g_bb).reshape(nb, -1)
            g_bb_parts.append(g_bb_vec.cpu())

            # Head-level 1st-order Riemannian pullback descriptor tailored to each model's manifold
            Z_3 = model.head(H_3.reshape(3 * nb, -1)).reshape(3, nb, -1)
            J_hd = torch.stack([(Z_3[1] - Z_3[0]) / fd_step, (Z_3[2] - Z_3[0]) / fd_step], dim=-1)
            if method_key in ("bw_192", "bw_combo5n"):
                k_f = J_hd.shape[1] // 2
                Jf = J_hd.reshape(nb, k_f, 2, 2)
                gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]
                gh_vec = _sym2_log_vec(gf).reshape(nb, -1)
            elif method_key == "ce_bw_flat":
                J_aux = J_hd[:, n_base:, :]
                k_f = J_aux.shape[1] // 2
                Jf = J_aux.reshape(nb, k_f, 2, 2)
                gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]
                gh_vec = _sym2_log_vec(gf).reshape(nb, -1)
            elif method_key in ("grass", "ce_gauss_beltrami"):
                J_gr = J_hd if method_key == "grass" else J_hd[:, n_base : 3 * n_base, :]
                g_gr = torch.einsum("nmi,nmj->nij", J_gr, J_gr) + 1e-6 * eye2[None]
                U = torch.einsum("nmi,nij->nmj", J_gr, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))  # (B, 2*n_base, 2)
                # Use Grassmann Plucker-like invariant descriptor: flatten U@U^T diagonal & top projections -> exact U_i^T U_j norm^2
                # Even cleaner: store U directly? For fast cosine/ridge vector ops, take top-64 SVD or exact Gram kernel!
                # Actually U has dim (2*n_base, 2), so we store flattened U U^T? 160x160=25k too big;
                # instead store exact Gram-invariant 2x2 fiber metrics on J_gr (80 fibers -> 240 dims) + unit U norms!
                k_f = J_gr.shape[1] // 2
                Jf = J_gr[:, : 2 * k_f, :].reshape(nb, k_f, 2, 2)
                gf = torch.einsum("nkai,nkaj->nkij", Jf, Jf) + 1e-5 * eye2[None, None]
                gh_vec = torch.cat([_sym2_log_vec(gf).reshape(nb, -1), U.pow(2).sum(dim=-1)], dim=-1)
            else:
                gh_vec = g_bb_vec
            g_head_parts.append(gh_vec.cpu())

    h_raw = torch.cat(h_raw_parts, dim=0).to(torch.float32)
    g_bb_raw = torch.cat(g_bb_parts, dim=0).to(torch.float32)
    g_head_raw = torch.cat(g_head_parts, dim=0).to(torch.float32)

    # Center Log-Euclidean vectors around global zero-mean? Keep pure per-sample L2-normalized descriptors (zero transductive leakage!)
    h_cos = F.normalize(h_raw, p=2, dim=-1)
    g_bb_norm = F.normalize(g_bb_raw, p=2, dim=-1)
    g_head_norm = F.normalize(g_head_raw, p=2, dim=-1)
    # Dual-order concatenation [h_cos, 0.7 * g_head_norm] (normalized -> zero hyperparameters tuned on novel classes!)
    dual_norm = F.normalize(torch.cat([h_cos, 0.7 * g_head_norm], dim=-1), p=2, dim=-1)
    return {
        "h_raw": h_raw,
        "h_cos": h_cos,
        "g_bb": g_bb_norm,
        "g_head": g_head_norm,
        "dual": dual_norm,
    }


def _ridge_predict(
    X_sup: torch.Tensor,
    y_sup: torch.Tensor,
    X_qry: torch.Tensor,
    n_way: int,
    reg_lambda: float = 1.0,
) -> torch.Tensor:
    """Closed-form L2-regularized multi-class ridge classifier (dual Woodbury when N_sup < D)."""
    n_s, d = X_sup.shape
    Y_oh = F.one_hot(y_sup, num_classes=n_way).to(X_sup.dtype)
    if n_s <= d:
        K = X_sup @ X_sup.T + float(reg_lambda) * torch.eye(n_s, dtype=X_sup.dtype)
        alpha = torch.linalg.solve(K, Y_oh)
        return (X_qry @ X_sup.T) @ alpha
    A = X_sup.T @ X_sup + float(reg_lambda) * torch.eye(d, dtype=X_sup.dtype)
    W = torch.linalg.solve(A, X_sup.T @ Y_oh)
    return X_qry @ W


def evaluate_episodic_fewshot(
    feats: dict[str, torch.Tensor],
    y_novel: torch.Tensor,
    episodes: Sequence[tuple[int, int, int]] = (
        (5, 1, 15),
        (5, 5, 15),
        (5, 10, 15),
        (20, 5, 15),
    ),
    n_episodes: int = 600,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate 0th-order ProtoNet, 0th-order Ridge, 1st-order Pullback Proto, and Dual-Order Fusion across episodes."""
    y_np = y_novel.cpu().numpy()
    n_total_cls = int(y_np.max()) + 1
    by_cls = [np.flatnonzero(y_np == c) for c in range(n_total_cls)]

    h_cos = feats["h_cos"]
    g_head = feats["g_head"]
    dual = feats["dual"]

    results: dict[str, dict[str, dict[str, float]]] = {}
    for n_way, k_shot, n_qry in episodes:
        min_avail = min(len(idx) for idx in by_cls)
        if n_way > n_total_cls or min_avail <= k_shot:
            continue
        n_q_eff = min(n_qry, max(1, min_avail - k_shot))
        ep_key = f"{n_way}w_{k_shot}s"
        rng = np.random.RandomState(seed + 1000 * n_way + 17 * k_shot)
        accs: dict[str, list[float]] = {
            "proto_cos": [],
            "ridge_0th": [],
            "geom_pullback": [],
            "dual_proto": [],
            "dual_ridge": [],
        }

        for _ in range(n_episodes):
            chosen_cls = rng.choice(n_total_cls, size=n_way, replace=False)
            sup_idx_list = []
            qry_idx_list = []
            for c_orig in chosen_cls:
                pool = by_cls[c_orig]
                pick = rng.choice(pool, size=k_shot + n_q_eff, replace=False)
                sup_idx_list.append(pick[:k_shot])
                qry_idx_list.append(pick[k_shot:])
            sup_idx = torch.as_tensor(np.concatenate(sup_idx_list), dtype=torch.long)
            qry_idx = torch.as_tensor(np.concatenate(qry_idx_list), dtype=torch.long)
            y_sup = torch.arange(n_way, dtype=torch.long).repeat_interleave(k_shot)
            y_qry = torch.arange(n_way, dtype=torch.long).repeat_interleave(n_q_eff)

            # 1. 0th-order Cosine ProtoNet
            hs = h_cos[sup_idx].reshape(n_way, k_shot, -1).mean(dim=1)
            hs = F.normalize(hs, p=2, dim=-1)
            sc_p0 = h_cos[qry_idx] @ hs.T
            accs["proto_cos"].append(float((sc_p0.argmax(dim=-1) == y_qry).float().mean().item() * 100.0))

            # 2. 0th-order Ridge Probe (strong classical linear few-shot readout)
            sc_r0 = _ridge_predict(h_cos[sup_idx], y_sup, h_cos[qry_idx], n_way=n_way, reg_lambda=0.5)
            accs["ridge_0th"].append(float((sc_r0.argmax(dim=-1) == y_qry).float().mean().item() * 100.0))

            # 3. 1st-order Riemannian Pullback-Metric Prototype (Log-Euclidean SPD / Grassmann)
            gs = g_head[sup_idx].reshape(n_way, k_shot, -1).mean(dim=1)
            gs = F.normalize(gs, p=2, dim=-1)
            sc_g1 = g_head[qry_idx] @ gs.T
            accs["geom_pullback"].append(float((sc_g1.argmax(dim=-1) == y_qry).float().mean().item() * 100.0))

            # 4. Dual-order Prototype (0th-order Cosine + 1st-order Pullback)
            ds = dual[sup_idx].reshape(n_way, k_shot, -1).mean(dim=1)
            ds = F.normalize(ds, p=2, dim=-1)
            sc_dp = dual[qry_idx] @ ds.T
            accs["dual_proto"].append(float((sc_dp.argmax(dim=-1) == y_qry).float().mean().item() * 100.0))

            # 5. Dual-order Ridge Probe
            sc_dr = _ridge_predict(dual[sup_idx], y_sup, dual[qry_idx], n_way=n_way, reg_lambda=0.5)
            accs["dual_ridge"].append(float((sc_dr.argmax(dim=-1) == y_qry).float().mean().item() * 100.0))

        results[ep_key] = {}
        for m_name, vals in accs.items():
            arr = np.asarray(vals, dtype=np.float64)
            ci95 = float(1.96 * arr.std(ddof=1) / math.sqrt(max(len(arr), 1))) if len(arr) > 1 else 0.0
            results[ep_key][m_name] = {"mean": float(arr.mean()), "ci95": ci95}
    return results


def evaluate_retrieval_and_manifold_quality(
    feats: dict[str, torch.Tensor],
    y_novel: torch.Tensor,
) -> dict[str, Any]:
    """Compute zero-shot Recall@1, Recall@5, mAP@10 and manifold geometry diagnostics on unseen novel classes."""
    n = int(y_novel.shape[0])
    y = y_novel.cpu()
    n_cls = int(y.max().item()) + 1

    def _retrieval_for(emb: torch.Tensor) -> dict[str, float]:
        sim = emb @ emb.T
        sim.fill_diagonal_(-1e9)
        top10_idx = torch.topk(sim, k=min(10, max(n - 1, 1)), dim=-1).indices
        matches = (y[top10_idx] == y[:, None]).to(torch.float32)
        r1 = float(matches[:, 0].mean().item() * 100.0)
        r5 = float((matches[:, : min(5, matches.shape[1])].sum(dim=-1) > 0).float().mean().item() * 100.0)
        # mAP@10
        ks = torch.arange(1, matches.shape[1] + 1, dtype=torch.float32)[None, :]
        cum_m = torch.cumsum(matches, dim=-1)
        prec_at_k = cum_m / ks
        denom = torch.clamp(matches.sum(dim=-1), min=1.0)
        ap10 = (prec_at_k * matches).sum(dim=-1) / denom
        map10 = float(ap10.mean().item() * 100.0)
        return {"recall1": r1, "recall5": r5, "map10": map10}

    # Manifold quality on raw & cosine backbone features
    h_raw = feats["h_raw"]
    h_c = h_raw - h_raw.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(h_c)
    p = (sv * sv) / torch.clamp((sv * sv).sum(), min=1e-12)
    p = p[p > 1e-12]
    eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())

    # Fisher scatter ratio tr(S_B) / tr(S_W) on L2-normalized embeddings
    h_cos = feats["h_cos"]
    global_mu = h_cos.mean(dim=0)
    sb_tr = 0.0
    sw_tr = 0.0
    class_mus = []
    for c in range(n_cls):
        mc = y == c
        if mc.any():
            fc = h_cos[mc]
            mu_c = fc.mean(dim=0)
            class_mus.append(F.normalize(mu_c, p=2, dim=0))
            sb_tr += float(fc.shape[0]) * float((mu_c - global_mu).pow(2).sum().item())
            sw_tr += float((fc - mu_c).pow(2).sum().item())
    fisher_ratio = sb_tr / max(sw_tr, 1e-8)

    sim_all = h_cos @ h_cos.T
    same_mask = (y[:, None] == y[None, :]) & (~torch.eye(n, dtype=torch.bool))
    diff_mask = y[:, None] != y[None, :]
    intra_cos = float(sim_all[same_mask].mean().item()) if same_mask.any() else 0.0
    inter_cos = float(sim_all[diff_mask].mean().item()) if diff_mask.any() else 0.0

    return {
        "retrieval_0th": _retrieval_for(feats["h_cos"]),
        "retrieval_1st": _retrieval_for(feats["g_head"]),
        "retrieval_dual": _retrieval_for(feats["dual"]),
        "effective_rank": eff_rank,
        "fisher_ratio": float(fisher_ratio),
        "intra_cos": intra_cos,
        "inter_cos": inter_cos,
        "cos_gap": intra_cos - inter_cos,
    }


def load_cross_domain_transfer_datasets(
    n_train: int = 2000,
    n_test: int = 3000,
    seed: int = 42,
    data_dir: str | Path | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load class-balanced CIFAR-10 and SVHN train/test transfer splits (CIFAR-100 normalized, zero download)."""
    root = Path.home() / ".cache" / "diffgeom" if data_dir is None else Path(data_dir)
    c10_dir = root / "cifar-10-batches-py"

    # 1. CIFAR-10 (from local cache created by robustness suite)
    xs_tr, ys_tr = [], []
    for b_i in range(1, 6):
        with open(c10_dir / f"data_batch_{b_i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs_tr.append(d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
        ys_tr.append(np.asarray(d[b"labels"], dtype=np.int64))
    X_c10_tr_all = np.concatenate(xs_tr, axis=0)
    y_c10_tr_all = np.concatenate(ys_tr, axis=0)

    with open(c10_dir / "test_batch", "rb") as f:
        d_te = pickle.load(f, encoding="bytes")
    X_c10_te_all = d_te[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_c10_te_all = np.asarray(d_te[b"labels"], dtype=np.int64)

    def _balanced_take(X_arr: np.ndarray, y_arr: np.ndarray, n_keep: int, rng_s: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.RandomState(rng_s)
        n_c = int(y_arr.max()) + 1
        per_c = max(1, n_keep // n_c)
        idxs = []
        for c in range(n_c):
            ic = np.flatnonzero(y_arr == c)
            rng.shuffle(ic)
            idxs.append(ic[:per_c])
        idx = np.concatenate(idxs)
        rng.shuffle(idx)
        return from_pixel_space(torch.tensor(X_arr[idx], dtype=torch.float32)), torch.tensor(y_arr[idx], dtype=torch.long)

    c10_tr_x, c10_tr_y = _balanced_take(X_c10_tr_all, y_c10_tr_all, n_train, seed)
    c10_te_x, c10_te_y = _balanced_take(X_c10_te_all, y_c10_te_all, n_test, seed + 1)

    # 2. SVHN (disjoint train/test split from cached test_32x32.mat, 26,032 images)
    import scipy.io

    svhn_mat_path = root / "svhn" / "test_32x32.mat"
    if not svhn_mat_path.exists():
        get_svhn_test_dataset(data_dir=data_dir, n_test=100, seed=seed)
    mat = scipy.io.loadmat(str(svhn_mat_path))
    X_sv_all = np.transpose(mat["X"], (3, 2, 0, 1)).astype(np.float32) / 255.0
    y_sv_all = (mat["y"].reshape(-1).astype(np.int64)) % 10  # SVHN maps digit 0 -> 10

    rng_sv = np.random.RandomState(seed + 7)
    sv_tr_idx, sv_te_idx = [], []
    per_tr = max(1, n_train // 10)
    per_te = max(1, n_test // 10)
    for c in range(10):
        ic = np.flatnonzero(y_sv_all == c)
        rng_sv.shuffle(ic)
        sv_tr_idx.append(ic[:per_tr])
        sv_te_idx.append(ic[per_tr : per_tr + per_te])
    sv_tr_i = np.concatenate(sv_tr_idx)
    sv_te_i = np.concatenate(sv_te_idx)
    rng_sv.shuffle(sv_tr_i)
    rng_sv.shuffle(sv_te_i)

    sv_tr_x = from_pixel_space(torch.tensor(X_sv_all[sv_tr_i], dtype=torch.float32))
    sv_tr_y = torch.tensor(y_sv_all[sv_tr_i], dtype=torch.long)
    sv_te_x = from_pixel_space(torch.tensor(X_sv_all[sv_te_i], dtype=torch.float32))
    sv_te_y = torch.tensor(y_sv_all[sv_te_i], dtype=torch.long)

    return {
        "cifar10": (c10_tr_x, c10_tr_y, c10_te_x, c10_te_y),
        "svhn": (sv_tr_x, sv_tr_y, sv_te_x, sv_te_y),
    }


def evaluate_cross_domain_transfer(
    method_key: str,
    model: SimpleCifarCNN,
    transfer_datasets: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    frame_2d: torch.Tensor,
    n_base: int = N_BASE_CLASSES,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate frozen base-model transfer to CIFAR-10 and SVHN at 10-shot, 50-shot, and full linear probe."""
    out: dict[str, dict[str, float]] = {}
    for ds_name, (X_tr, y_tr, X_te, y_te) in transfer_datasets.items():
        f_tr = extract_dual_order_features(method_key, model, X_tr, frame_2d, n_base=n_base)
        f_te = extract_dual_order_features(method_key, model, X_te, frame_2d, n_base=n_base)
        n_cls = int(y_tr.max().item()) + 1
        y_tr_np = y_tr.cpu().numpy()

        # Select ridge lambda on a 20% validation split of X_tr (zero test leakage)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(X_tr.shape[0])
        n_v = max(n_cls, X_tr.shape[0] // 5)
        v_idx = torch.as_tensor(perm[:n_v], dtype=torch.long)
        t_idx = torch.as_tensor(perm[n_v:], dtype=torch.long)

        def _fit_best_lam(
            emb_tr: torch.Tensor,
            _t_idx: torch.Tensor = t_idx,
            _v_idx: torch.Tensor = v_idx,
            _y_tr: torch.Tensor = y_tr,
            _n_cls: int = n_cls,
        ) -> float:
            best_l, best_a = 1.0, -1.0
            for lam in (0.1, 0.5, 2.0, 10.0, 50.0):
                sc = _ridge_predict(emb_tr[_t_idx], _y_tr[_t_idx], emb_tr[_v_idx], n_way=_n_cls, reg_lambda=lam)
                a = float((sc.argmax(-1) == _y_tr[_v_idx]).float().mean().item())
                if a > best_a:
                    best_a, best_l = a, lam
            return best_l

        lam_0 = _fit_best_lam(f_tr["h_cos"])
        lam_d = _fit_best_lam(f_tr["dual"])
        sc_full_0 = _ridge_predict(f_tr["h_cos"], y_tr, f_te["h_cos"], n_way=n_cls, reg_lambda=lam_0)
        sc_full_d = _ridge_predict(f_tr["dual"], y_tr, f_te["dual"], n_way=n_cls, reg_lambda=lam_d)
        sc_full_1 = _ridge_predict(f_tr["g_head"], y_tr, f_te["g_head"], n_way=n_cls, reg_lambda=1.0)

        ds_res: dict[str, float] = {
            "full_0th": float((sc_full_0.argmax(-1) == y_te).float().mean().item() * 100.0),
            "full_1st": float((sc_full_1.argmax(-1) == y_te).float().mean().item() * 100.0),
            "full_dual": float((sc_full_d.argmax(-1) == y_te).float().mean().item() * 100.0),
        }

        # Few-shot target transfer: 10-shot/class (10 draws) & 50-shot/class (5 draws)
        for k_sh, n_draws in ((10, 10), (50, 5)):
            a0_list, ad_list = [], []
            rng_k = np.random.RandomState(seed + 97 * k_sh)
            for _ in range(n_draws):
                picks = []
                for c in range(n_cls):
                    ic = np.flatnonzero(y_tr_np == c)
                    if len(ic) == 0:
                        continue
                    picks.append(rng_k.choice(ic, size=min(k_sh, len(ic)), replace=False))
                s_idx = torch.as_tensor(np.concatenate(picks), dtype=torch.long)
                s0 = _ridge_predict(f_tr["h_cos"][s_idx], y_tr[s_idx], f_te["h_cos"], n_way=n_cls, reg_lambda=1.0)
                sd = _ridge_predict(f_tr["dual"][s_idx], y_tr[s_idx], f_te["dual"], n_way=n_cls, reg_lambda=1.0)
                a0_list.append(float((s0.argmax(-1) == y_te).float().mean().item() * 100.0))
                ad_list.append(float((sd.argmax(-1) == y_te).float().mean().item() * 100.0))
            ds_res[f"shot{k_sh}_0th"] = float(np.mean(a0_list))
            ds_res[f"shot{k_sh}_dual"] = float(np.mean(ad_list))
        out[ds_name] = ds_res
    return out


def train_and_eval_fewshot_model(
    method_key: str,
    X_base_tr: torch.Tensor,
    y_base_tr: torch.Tensor,
    X_base_te: torch.Tensor,
    y_base_te: torch.Tensor,
    X_novel_ep: torch.Tensor,
    y_novel_ep: torch.Tensor,
    X_novel_ret: torch.Tensor,
    y_novel_ret: torch.Tensor,
    transfer_datasets: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    channels: tuple[int, int, int] = (24, 48, 96),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    n_episodes: int = 600,
    seed: int = 7,
    eval_seed: int = 42,
) -> dict[str, Any]:
    """Train one model on base classes and evaluate episodic few-shot, retrieval, manifold rank, and transfer."""
    n_base = int(y_base_tr.max().item()) + 1
    out_dim = _fs_out_dim(method_key, n_base=n_base)
    protos = build_all_prototypes(n_classes=n_base, dtype=X_base_tr.dtype)
    frame_2d = compute_canonical_2frame(X_base_tr) * math.sqrt(float(math.prod(X_base_tr.shape[1:])))
    pca_basis_32 = (
        compute_pca_tangent_basis(X_base_tr, rank=32)
        if method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami")
        else None
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleCifarCNN(out_dim=out_dim, channels=channels, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)
    bs_eff = min(batch_size, X_base_tr.shape[0])

    t0 = time.perf_counter()
    last_loss = float("nan")
    for _ep in range(epochs):
        perm = torch.randperm(X_base_tr.shape[0], generator=g_perm)
        ep_loss = 0.0
        nb_cnt = 0
        for i in range(0, X_base_tr.shape[0], bs_eff):
            idx_b = perm[i : i + bs_eff]
            xb, yb = X_base_tr[idx_b], y_base_tr[idx_b]
            fl = torch.rand(xb.shape[0], generator=g_perm) < 0.5
            if fl.any():
                xb = xb.clone()
                xb[fl] = torch.flip(xb[fl], dims=[-1])
            opt.zero_grad(set_to_none=True)
            loss = _compute_fs_loss(
                method_key, model, xb, yb, frame_2d, protos, pca_basis_32, n_base=n_base, reg_generator=g_reg
            )
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            nb_cnt += 1
        sched.step()
        last_loss = ep_loss / max(nb_cnt, 1)
    train_time_s = time.perf_counter() - t0

    # Evaluate held-out Base-80 accuracy (via native decision rule for sanity check)
    model.eval()
    base_correct = 0
    with torch.no_grad():
        from .data_ablation import predict_objective_scores

        pred_key = "ce" if method_key in ("ce", "ce_ls") else method_key
        for i in range(0, X_base_te.shape[0], 256):
            xb = X_base_te[i : i + 256]
            yb = y_base_te[i : i + 256]
            if method_key == "cos_ce":
                sc = _cos_ce_logits(model, xb)
            else:
                sc = predict_objective_scores(pred_key, model, xb, frame_2d=frame_2d, protos=protos)
            base_correct += int((sc.argmax(-1) == yb).sum().item())
    base_top1 = 100.0 * float(base_correct) / float(X_base_te.shape[0])

    # Extract dual-order features on unseen novel classes
    feats_ep = extract_dual_order_features(method_key, model, X_novel_ep, frame_2d, n_base=n_base)
    feats_ret = extract_dual_order_features(method_key, model, X_novel_ret, frame_2d, n_base=n_base)

    episodic = evaluate_episodic_fewshot(feats_ep, y_novel_ep, n_episodes=n_episodes, seed=eval_seed)
    retrieval = evaluate_retrieval_and_manifold_quality(feats_ret, y_novel_ret)
    transfer = (
        evaluate_cross_domain_transfer(method_key, model, transfer_datasets, frame_2d, n_base=n_base, seed=eval_seed)
        if transfer_datasets is not None
        else {}
    )

    spec = FS_METHOD_BY_KEY[method_key]
    return {
        "method": method_key,
        "label": spec.label,
        "short": spec.short,
        "family": spec.family,
        "stencil": spec.stencil,
        "out_dim": out_dim,
        "base_top1": base_top1,
        "final_loss": float(last_loss),
        "train_time_s": float(train_time_s),
        "episodic": episodic,
        "retrieval": retrieval,
        "transfer": transfer,
    }


def _fs_config_signature(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def run_fewshot_and_transfer_suite(
    method_keys: Sequence[str] | None = None,
    channels: tuple[int, int, int] = (24, 48, 96),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    n_episodes: int = 600,
    seed: int = 7,
    split_seed: int = 42,
    parallel: bool = True,
    max_cores: int | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run or load the complete 8-model superclass-disjoint few-shot & cross-domain transfer suite."""
    keys = [s.key for s in FS_METHOD_SPECS] if method_keys is None else list(method_keys)
    run_cfg = {
        "channels": list(channels),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "n_episodes": int(n_episodes),
        "seed": int(seed),
        "split_seed": int(split_seed),
        "version": 1,
    }
    sig = _fs_config_signature(run_cfg)
    c_root = (
        Path.home() / ".cache" / "diffgeom" / "fewshot" / sig
        if cache_dir is None
        else Path(cache_dir) / sig
    )
    c_root.mkdir(parents=True, exist_ok=True)
    cfg_path = c_root / "run_config.json"
    cfg_path.write_text(json.dumps(run_cfg, indent=1), encoding="utf-8")

    pending = [
        (_FS_TRAIN_COST.get(k, 3.0), k)
        for k in keys
        if not (use_cache and (c_root / f"{k}.json").exists())
    ]
    if verbose:
        print(
            f"CIFAR-100 Superclass-Disjoint Few-Shot & Transfer Suite [{sig}]: "
            f"{len(keys)} models (80 base / 20 novel, {epochs} ep) | cached={len(keys) - len(pending)}, to_run={len(pending)}",
            flush=True,
        )

    if pending:
        pending.sort(key=lambda item: item[0], reverse=True)
        cpu_cnt = os.cpu_count() or 8
        core_budget = min(cpu_cnt, 48) if max_cores is None else max(1, int(max_cores))
        pkg_src = str(Path(__file__).resolve().parents[1])
        base_env = os.environ.copy()
        existing_pp = base_env.get("PYTHONPATH", "")
        base_env["PYTHONPATH"] = f"{pkg_src}{os.pathsep}{existing_pp}" if existing_pp else pkg_src
        base_env["KMP_BLOCKTIME"] = "0"

        if not parallel:
            for _, m_key in pending:
                _run_fs_worker(cfg_path, c_root, m_key, threads=min(8, core_budget))
        else:
            # Allocate all 8 models in a single balanced 48-core wave (2x8 + 4x6 + 2x4 = 48)
            thr_by_cost = lambda c: (8 if c >= 4.5 else (6 if c >= 2.5 else 4))
            active: list[tuple[subprocess.Popen[str], str, int]] = []
            used_cores = 0
            done_cnt = len(keys) - len(pending)
            t_wall0 = time.perf_counter()
            queue = list(pending)
            if verbose:
                print(f"  Scheduling {len(queue)} workers (LPT) | core_budget={core_budget}", flush=True)
            while queue or active:
                launched = True
                while launched and queue:
                    launched = False
                    for q_idx, (est_c, m_key) in enumerate(queue):
                        req_thr = min(thr_by_cost(est_c), core_budget)
                        if active and (used_cores + req_thr > core_budget):
                            if (core_budget - used_cores) >= 4:
                                req_thr = core_budget - used_cores
                            else:
                                continue
                        queue.pop(q_idx)
                        env = base_env.copy()
                        env["OMP_NUM_THREADS"] = str(req_thr)
                        env["MKL_NUM_THREADS"] = str(req_thr)
                        env["OPENBLAS_NUM_THREADS"] = str(req_thr)
                        cmd = [
                            sys.executable,
                            "-m",
                            "diffgeom.fewshot",
                            "--config",
                            str(cfg_path),
                            "--cache-root",
                            str(c_root),
                            "--method",
                            m_key,
                            "--threads",
                            str(req_thr),
                        ]
                        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                        active.append((proc, m_key, req_thr))
                        used_cores += req_thr
                        launched = True
                        break

                still_active: list[tuple[subprocess.Popen[str], str, int]] = []
                any_done = False
                for proc, m_key, req_thr in active:
                    rc = proc.poll()
                    if rc is None:
                        still_active.append((proc, m_key, req_thr))
                        continue
                    any_done = True
                    used_cores -= req_thr
                    out_s, err_s = proc.communicate()
                    if rc != 0:
                        for p_r, *_ in still_active:
                            p_r.terminate()
                        raise RuntimeError(f"Few-shot worker failed for {m_key} (rc={rc}):\n{out_s}\n{err_s}")
                    done_cnt += 1
                    if verbose:
                        r = json.loads((c_root / f"{m_key}.json").read_text(encoding="utf-8"))
                        elap = (time.perf_counter() - t_wall0) / 60.0
                        ep5 = r["episodic"]["5w_5s"]
                        print(
                            f"  [{done_cnt:2d}/{len(keys)} | {elap:5.1f}m] {m_key:<18s} (thr={req_thr}) -> "
                            f"Base80={r['base_top1']:5.2f}% | 5w5s Proto={ep5['proto_cos']['mean']:5.2f}% "
                            f"Dual={ep5['dual_ridge']['mean']:5.2f}% | C10_Lin={r['transfer']['cifar10']['full_0th']:5.2f}%",
                            flush=True,
                        )
                active = still_active
                if not any_done and active:
                    time.sleep(0.5)

    _, _, _, _, meta = get_cifar100_dataset(n_train=100, n_test=100, seed=split_seed, dtype=torch.float32, return_meta=True)
    split = build_superclass_fewshot_split(meta["fine_to_coarse"], n_novel_superclasses=4, seed=split_seed)
    return {
        "signature": sig,
        "config": run_cfg,
        "novel_superclasses": [meta["coarse_names"][c] for c in split["novel_coarse"]],
        "results": {k: json.loads((c_root / f"{k}.json").read_text(encoding="utf-8")) for k in keys},
    }


def _run_fs_worker(cfg_path: Path, c_root: Path, method_key: str, threads: int = 4) -> None:
    torch.set_num_threads(max(1, int(threads)))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    X_tr, y_tr, X_te, y_te, meta = get_cifar100_dataset(
        n_train=None, n_test=None, seed=cfg["split_seed"], dtype=torch.float32, return_meta=True
    )
    split = build_superclass_fewshot_split(meta["fine_to_coarse"], n_novel_superclasses=4, seed=cfg["split_seed"])
    X_b_tr, y_b_tr = _filter_and_remap(X_tr, y_tr, split["base_map"])
    X_b_te, y_b_te = _filter_and_remap(X_te, y_te, split["base_map"])
    X_n_tr, y_n_tr = _filter_and_remap(X_tr, y_tr, split["novel_map"])
    X_n_te, y_n_te = _filter_and_remap(X_te, y_te, split["novel_map"])
    X_n_all = torch.cat([X_n_tr, X_n_te], dim=0)
    y_n_all = torch.cat([y_n_tr, y_n_te], dim=0)

    transfer_ds = load_cross_domain_transfer_datasets(n_train=2000, n_test=3000, seed=cfg["split_seed"])
    res = train_and_eval_fewshot_model(
        method_key=method_key,
        X_base_tr=X_b_tr,
        y_base_tr=y_b_tr,
        X_base_te=X_b_te,
        y_base_te=y_b_te,
        X_novel_ep=X_n_all,
        y_novel_ep=y_n_all,
        X_novel_ret=X_n_te,
        y_novel_ret=y_n_te,
        transfer_datasets=transfer_ds,
        channels=tuple(cfg["channels"]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        n_episodes=cfg["n_episodes"],
        seed=cfg["seed"],
        eval_seed=cfg["split_seed"],
    )
    out_p = c_root / f"{method_key}.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.replace(tmp_p, out_p)


def fs_method_specs_as_dicts() -> list[dict[str, Any]]:
    """Export FS_METHOD_SPECS as plain dictionaries."""
    return [asdict(s) for s in FS_METHOD_SPECS]


def _worker_cli() -> None:
    parser = argparse.ArgumentParser(description="Single-model CIFAR-100 few-shot & transfer worker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    _run_fs_worker(args.config, args.cache_root, args.method, threads=args.threads)


if __name__ == "__main__":
    _worker_cli()
