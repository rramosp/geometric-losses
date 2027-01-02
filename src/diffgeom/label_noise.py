"""CIFAR-100 symmetric & superclass-asymmetric label-noise robustness and memorization resistance suite."""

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

from .data_ablation import (
    BELT_FIBERS,
    BW_ANCHOR_BASE,
    BW_FIBERS_WIDE,
    BW_TEMP_BASE,
    build_all_prototypes,
    build_nested_cifar100_indices,
    compute_objective_loss,
    predict_objective_scores,
)
from .geometry import (
    SimpleCifarCNN,
    bures_wasserstein_loss_from_metric,
    compute_canonical_2frame,
    compute_pca_tangent_basis,
    get_cifar100_dataset,
    sample_stiefel_2frame,
)
from .robustness import _auxiliary_geom_ood_score

LN_SAMPLES_PER_CLASS_DEFAULT = 250  # 25,000 train / 10,000 clean test
GCE_Q_DEFAULT = 0.5
SCE_ALPHA_DEFAULT = 6.0  # Wang et al. (ICCV 2019) CIFAR-100 setting
SCE_BETA_DEFAULT = 0.1


@dataclass(frozen=True)
class NoiseRegimeSpec:
    """Specification of a label-corruption regime."""

    key: str
    label: str
    short: str
    mode: str  # "clean" | "symmetric" | "asymmetric_superclass"
    rate: float


NOISE_REGIMES: tuple[NoiseRegimeSpec, ...] = (
    NoiseRegimeSpec("clean_0", "Clean (0% Noise)", "0% Clean", "clean", 0.0),
    NoiseRegimeSpec("sym_20", "Symmetric 20% Noise", "20% Sym", "symmetric", 0.20),
    NoiseRegimeSpec("sym_40", "Symmetric 40% Noise", "40% Sym", "symmetric", 0.40),
    NoiseRegimeSpec("sym_60", "Symmetric 60% Noise", "60% Sym", "symmetric", 0.60),
    NoiseRegimeSpec("asym_40", "Superclass-Asym 40% Noise", "40% Asym", "asymmetric_superclass", 0.40),
)

HUMAN_NOISE_REGIME = NoiseRegimeSpec(
    "human_cifar100n", "CIFAR-100N Real Human Noise (40.2%)", "40% Human", "human_cifar100n", 0.402
)

NOISE_REGIME_BY_KEY: dict[str, NoiseRegimeSpec] = {
    **{r.key: r for r in NOISE_REGIMES},
    HUMAN_NOISE_REGIME.key: HUMAN_NOISE_REGIME,
}


def load_cifar100n_human_labels(cache_dir: str | Path | None = None) -> dict[str, torch.Tensor]:
    """Download (if needed) and load the official UCSC CIFAR-100N human AMT noisy labels (50,000 train)."""
    import urllib.request

    root = Path.home() / ".cache" / "diffgeom" / "raw" if cache_dir is None else Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    pt_path = root / "CIFAR-100_human.pt"
    if not pt_path.exists():
        url = "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt"
        tmp = pt_path.with_suffix(".pt.tmp")
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            tmp.write_bytes(resp.read())
        os.replace(tmp, pt_path)
    raw = torch.load(pt_path, weights_only=False)
    return {
        "clean_label": torch.as_tensor(raw["clean_label"], dtype=torch.long),
        "noisy_label": torch.as_tensor(raw["noisy_label"], dtype=torch.long),
        "clean_coarse_label": torch.as_tensor(raw["clean_coarse_label"], dtype=torch.long),
        "noisy_coarse_label": torch.as_tensor(raw["noisy_coarse_label"], dtype=torch.long),
    }


@dataclass(frozen=True)
class LNMethodSpec:
    """Metadata for a model in the CIFAR-100 label-noise benchmark."""

    key: str
    label: str
    short: str
    family: str
    stencil: str
    color: str


LN_METHOD_SPECS: tuple[LNMethodSpec, ...] = (
    # Classical & Noise-Robust Baselines (4)
    LNMethodSpec("ce", "1. Cross-Entropy Baseline", "Cross-Entropy", "Baseline", "1N", "#1f77b4"),
    LNMethodSpec("ce_ls", "2. CE + Label Smoothing (0.15)", "CE + LS(0.15)", "Baseline", "1N", "#6baed6"),
    LNMethodSpec("gce", "3. Generalized CE (GCE, q=0.5)", "GCE (q=0.5)", "Classical NR", "1N", "#2ca02c"),
    LNMethodSpec("sce", "4. Symmetric CE (SCE, 6.0/0.1)", "SCE (6.0/0.1)", "Classical NR", "1N", "#555555"),
    # Pure High-DOF Geometric Manifolds (3)
    LNMethodSpec("bw_192", "5. Pure BW-192 (96-fib SPD)", "BW (192)", "Pure Geom", "3N", "#e6550d"),
    LNMethodSpec("bw_combo5n", "6. Pure BW Combo 5N (d_L=192)", "BW Combo 5N", "Pure Geom", "5N", "#111111"),
    LNMethodSpec("plucker", "7. Pure Plucker Bivector", "Plucker Biv.", "Pure Geom", "3N", "#17becf"),
    # Hybrid CE/GCE + Geometric Auxiliary (3, all 1N inference)
    LNMethodSpec("ce_bw_flat", "8. Hybrid CE + BW/Flatness", "CE + BW/Flat", "Hybrid", "5N", "#c51b7d"),
    LNMethodSpec("ce_gauss_beltrami", "9. Hybrid CE + Gauss/Beltrami", "CE + Gauss/Belt", "Hybrid", "3N", "#00a896"),
    LNMethodSpec("gce_bw_flat", "10. Hybrid GCE + BW/Flatness", "GCE + BW/Flat", "Hybrid NR", "5N", "#9467bd"),
)

LN_METHOD_BY_KEY: dict[str, LNMethodSpec] = {s.key: s for s in LN_METHOD_SPECS}

_LN_COST_MULT: dict[str, float] = {
    "ce": 1.0,
    "ce_ls": 1.0,
    "gce": 1.05,
    "sce": 1.05,
    "bw_192": 3.0,
    "plucker": 3.0,
    "ce_gauss_beltrami": 3.2,
    "bw_combo5n": 5.0,
    "ce_bw_flat": 5.2,
    "gce_bw_flat": 5.2,
}


def inject_label_noise(
    y_clean: torch.Tensor,
    fine_to_coarse: torch.Tensor | np.ndarray,
    mode: str,
    rate: float,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically corrupt training labels according to symmetric or within-superclass asymmetric noise.

    Returns ``(y_noisy, is_clean_mask)`` where ``is_clean_mask[i]`` is True iff ``y_noisy[i] == y_clean[i]``.
    """
    y_np = y_clean.detach().cpu().numpy().copy()
    n = len(y_np)
    if mode == "clean" or rate <= 0.0:
        return torch.tensor(y_np, dtype=torch.long), torch.ones(n, dtype=torch.bool)

    f2c = fine_to_coarse.detach().cpu().numpy() if isinstance(fine_to_coarse, torch.Tensor) else np.asarray(fine_to_coarse)
    n_classes = int(max(y_np.max(), len(f2c) - 1)) + 1
    rng = np.random.RandomState(seed)

    # Class-balanced selection of corrupted indices so exact flip rate holds cleanly
    flip_mask = np.zeros(n, dtype=bool)
    for c in range(n_classes):
        ic = np.flatnonzero(y_np == c)
        if len(ic) == 0:
            continue
        k_flip = round(float(rate) * len(ic))
        if k_flip > 0:
            chosen = rng.choice(ic, size=min(k_flip, len(ic)), replace=False)
            flip_mask[chosen] = True

    if mode == "symmetric":
        for idx in np.flatnonzero(flip_mask):
            orig = int(y_np[idx])
            cand = int(rng.randint(0, n_classes - 1))
            y_np[idx] = cand if cand < orig else cand + 1
    elif mode == "asymmetric_superclass":
        coarse_to_fines: dict[int, list[int]] = {}
        for f_i, c_i in enumerate(f2c):
            coarse_to_fines.setdefault(int(c_i), []).append(f_i)
        for idx in np.flatnonzero(flip_mask):
            orig = int(y_np[idx])
            siblings = [f for f in coarse_to_fines[int(f2c[orig])] if f != orig]
            if siblings:
                y_np[idx] = int(siblings[rng.randint(0, len(siblings))])
            else:
                cand = int(rng.randint(0, n_classes - 1))
                y_np[idx] = cand if cand < orig else cand + 1
    else:
        raise ValueError(f"Unknown noise mode: {mode}")

    y_noisy = torch.tensor(y_np, dtype=torch.long)
    is_clean = y_noisy == y_clean.cpu()
    return y_noisy, is_clean


def generalized_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    q: float = GCE_Q_DEFAULT,
) -> torch.Tensor:
    """Bounded Generalized Cross-Entropy (Zhang & Sabuncu, NeurIPS 2018): mean((1 - p_y^q) / q)."""
    probs = F.softmax(logits, dim=-1)
    p_y = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-7, max=1.0)
    return ((1.0 - p_y.pow(float(q))) / float(q)).mean()


def symmetric_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = SCE_ALPHA_DEFAULT,
    beta: float = SCE_BETA_DEFAULT,
) -> torch.Tensor:
    """Symmetric Cross-Entropy (Wang et al., ICCV 2019): alpha * CE(p, q) + beta * RCE(p, q)."""
    n_cls = logits.shape[1]
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=-1).clamp(min=1e-7, max=1.0)
    y_oh = F.one_hot(targets, num_classes=n_cls).to(logits.dtype).clamp(min=1e-4)
    rce = -(probs * torch.log(y_oh)).sum(dim=-1).mean()
    return float(alpha) * ce + float(beta) * rce


def hybrid_gce_bw_flatness_loss(
    model: SimpleCifarCNN,
    xb: torch.Tensor,
    yb: torch.Tensor,
    protos_bw: torch.Tensor,
    n_classes: int,
    frame_2d: torch.Tensor,
    pca_basis_32: torch.Tensor | None = None,
    q_gce: float = GCE_Q_DEFAULT,
    gce_scale: float = 10.0,
    bw_weight: float = 0.20,
    flatness_weight: float = 0.05,
    h_flat: float = 2e-2,
    reg_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Hybrid bounded GCE (0th-order) + 5N Bures-Wasserstein & directional pullback flatness (1st/2nd-order).

    ``gce_scale=10.0`` balances GCE(q=0.5)'s ~10x smaller initial backbone gradient norm on 100 classes
    against the auxiliary BW and 5N flatness terms (matching CE + BW/Flat gradient ratios).
    """
    nb = xb.shape[0]
    q_cur = sample_stiefel_2frame(
        frame_2d, pca_basis=pca_basis_32, slice_jitter=0.15, random_sign=True, generator=reg_generator
    )
    in_shape = xb.shape[1:]
    q_dirs = q_cur.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *in_shape)
    s1 = h_flat * q_dirs[0]
    s2 = h_flat * q_dirs[1]
    X_5N = torch.cat([xb, xb + s1, xb - s1, xb + s2, xb - s2], dim=0)
    Z_all = model(X_5N).reshape(5, nb, -1)
    z0, zp1, zm1, zp2, zm2 = Z_all[0], Z_all[1], Z_all[2], Z_all[3], Z_all[4]

    logits = z0[:, :n_classes]
    loss_gce = generalized_cross_entropy_loss(logits, yb, q=q_gce)

    d1_bw = (zp1[:, n_classes:] - zm1[:, n_classes:]) / (2.0 * h_flat)
    d2_bw = (zp2[:, n_classes:] - zm2[:, n_classes:]) / (2.0 * h_flat)
    J_bw = torch.stack([d1_bw, d2_bw], dim=-1)
    h11_bw = (zp1[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm1[:, n_classes:]) / (h_flat * h_flat)
    h22_bw = (zp2[:, n_classes:] - 2.0 * z0[:, n_classes:] + zm2[:, n_classes:]) / (h_flat * h_flat)
    flat_loss = 0.5 * (h11_bw.pow(2).mean() + h22_bw.pow(2).mean())

    k_fib = int(protos_bw.shape[1])
    J_f = J_bw.reshape(nb, k_fib, 2, 2)
    eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)[None, None]
    g_fib = torch.einsum("nkai,nkaj->nkij", J_f, J_f) + 1e-6 * eye2
    t_96 = BW_TEMP_BASE / math.sqrt(float(BW_FIBERS_WIDE))
    a_96 = BW_ANCHOR_BASE / float(BW_FIBERS_WIDE)
    loss_bw, _ = bures_wasserstein_loss_from_metric(
        g_fib, yb, protos_bw, temperature=t_96, anchor_weight=a_96, label_smoothing=0.10, barycenter_weight=0.0
    )
    return float(gce_scale) * loss_gce + float(bw_weight) * loss_bw + float(flatness_weight) * flat_loss


def _ln_out_dim(method_key: str, n_classes: int) -> int:
    if method_key in ("ce", "ce_ls", "gce", "sce"):
        return n_classes
    if method_key in ("bw_192", "bw_combo5n"):
        return 2 * BW_FIBERS_WIDE
    if method_key == "plucker":
        return 2 * n_classes
    if method_key in ("ce_bw_flat", "gce_bw_flat"):
        return n_classes + 2 * BW_FIBERS_WIDE
    if method_key == "ce_gauss_beltrami":
        return 3 * n_classes + 4 * BELT_FIBERS
    raise ValueError(f"Unknown label-noise method: {method_key}")


def _compute_ln_loss(
    method_key: str,
    model: SimpleCifarCNN,
    xb: torch.Tensor,
    yb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    pca_basis_32: torch.Tensor | None,
    n_classes: int,
    reg_generator: torch.Generator | None,
) -> torch.Tensor:
    if method_key == "ce_ls":
        return F.cross_entropy(model(xb), yb, label_smoothing=0.15)
    if method_key == "gce":
        return generalized_cross_entropy_loss(model(xb), yb, q=GCE_Q_DEFAULT)
    if method_key == "sce":
        return symmetric_cross_entropy_loss(model(xb), yb, alpha=SCE_ALPHA_DEFAULT, beta=SCE_BETA_DEFAULT)
    if method_key == "gce_bw_flat":
        return hybrid_gce_bw_flatness_loss(
            model,
            xb,
            yb,
            protos["bw_192"],
            n_classes=n_classes,
            frame_2d=frame_2d,
            pca_basis_32=pca_basis_32,
            reg_generator=reg_generator,
        )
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
        n_classes=n_classes,
        reg_generator=reg_generator,
    )


def _batched_ln_scores(
    method_key: str,
    model: SimpleCifarCNN,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    eval_bs: int = 256,
) -> torch.Tensor:
    pred_key = "ce" if method_key in ("ce", "ce_ls", "gce", "sce") else ("ce_bw_flat" if method_key == "gce_bw_flat" else method_key)
    parts = []
    with torch.no_grad():
        for i in range(0, X.shape[0], eval_bs):
            parts.append(predict_objective_scores(pred_key, model, X[i : i + eval_bs], frame_2d=frame_2d, protos=protos).cpu())
    return torch.cat(parts, dim=0)


def _noise_detection_auroc(
    scores: torch.Tensor,
    y_noisy: torch.Tensor,
    is_clean: torch.Tensor,
    aux_scores: torch.Tensor | None = None,
) -> dict[str, float]:
    """Measure how accurately per-sample assigned-label score & margin identify clean vs. corrupted training samples."""
    clean_np = is_clean.cpu().numpy().astype(np.int32)
    if clean_np.all() or (not clean_np.any()):
        return {"assigned_score_auroc": 0.5, "margin_auroc": 0.5, "aux_geom_auroc": 0.5}

    sc = scores.to(torch.float32)
    yn = y_noisy.cpu()
    # Normalized assigned probability (equivalent to Small-Loss detector for CE & probabilistic ranking for geom)
    probs = F.softmax(sc, dim=-1)
    p_assigned = probs.gather(dim=-1, index=yn.unsqueeze(-1)).squeeze(-1).numpy()
    s_assigned = sc.gather(dim=-1, index=yn.unsqueeze(-1)).squeeze(-1)
    # Margin of assigned class vs highest competing class
    sc_mask = sc.clone()
    sc_mask.scatter_(1, yn.unsqueeze(-1), -1e9)
    max_other = sc_mask.max(dim=-1).values
    margin_assigned = (s_assigned - max_other).numpy()

    out = {
        "assigned_score_auroc": float(roc_auc_score(clean_np, p_assigned)),
        "margin_auroc": float(roc_auc_score(clean_np, margin_assigned)),
    }
    if aux_scores is not None:
        out["aux_geom_auroc"] = float(roc_auc_score(clean_np, aux_scores.cpu().numpy()))
    return out


def train_and_eval_label_noise_run(
    method_key: str,
    regime_key: str,
    X_train: torch.Tensor,
    y_train_clean: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    fine_to_coarse: torch.Tensor,
    channels: tuple[int, int, int] = (24, 48, 96),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    checkpoint_epochs: Sequence[int] = (1, 3, 5, 8, 12, 16, 20, 25, 30),
    seed: int = 7,
    noise_seed: int = 42,
    y_train_noisy_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Train one model under a specified label-noise regime and record memorization curves & detection AUROC."""
    regime = NOISE_REGIME_BY_KEY[regime_key]
    n_classes = int(y_train_clean.max().item()) + 1
    if y_train_noisy_override is not None:
        y_train_noisy = y_train_noisy_override.to(dtype=torch.long).cpu()
        is_clean = y_train_noisy == y_train_clean.cpu()
    else:
        y_train_noisy, is_clean = inject_label_noise(
            y_train_clean, fine_to_coarse, mode=regime.mode, rate=regime.rate, seed=noise_seed
        )
    out_dim = _ln_out_dim(method_key, n_classes=n_classes)
    protos = build_all_prototypes(n_classes=n_classes, dtype=X_train.dtype)
    frame_2d = compute_canonical_2frame(X_train) * math.sqrt(float(math.prod(X_train.shape[1:])))
    pca_basis_32 = (
        compute_pca_tangent_basis(X_train, rank=32)
        if method_key in ("bw_combo5n", "ce_bw_flat", "ce_gauss_beltrami", "gce_bw_flat")
        else None
    )

    # Probe subset of training data (4,000 samples) for fast epoch-by-epoch memorization tracking
    rng_p = np.random.RandomState(noise_seed + 13)
    n_probe = min(4000, X_train.shape[0])
    probe_idx = torch.as_tensor(rng_p.choice(X_train.shape[0], size=n_probe, replace=False), dtype=torch.long)
    X_pr = X_train[probe_idx]
    y_pr_clean = y_train_clean[probe_idx]
    y_pr_noisy = y_train_noisy[probe_idx]
    is_cl_pr = is_clean[probe_idx]

    ckpt_set = sorted({min(max(1, int(e)), epochs) for e in checkpoint_epochs} | {epochs})
    mid_ep = min(ckpt_set, key=lambda e: abs(e - max(1, epochs // 2)))

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SimpleCifarCNN(out_dim=out_dim, channels=channels, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    g_perm = torch.Generator().manual_seed(seed)
    g_reg = torch.Generator().manual_seed(123)
    bs_eff = min(batch_size, X_train.shape[0])

    curve_epochs: list[int] = []
    curve_test_top1: list[float] = []
    curve_train_clean_acc: list[float] = []
    curve_noisy_mem: list[float] = []
    curve_noisy_true_acc: list[float] = []
    mid_detect: dict[str, float] = {}
    final_detect: dict[str, float] = {}

    t0 = time.perf_counter()
    last_loss = float("nan")
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(X_train.shape[0], generator=g_perm)
        ep_loss = 0.0
        nb_cnt = 0
        for i in range(0, X_train.shape[0], bs_eff):
            idx_b = perm[i : i + bs_eff]
            xb, yb = X_train[idx_b], y_train_noisy[idx_b]
            fl = torch.rand(xb.shape[0], generator=g_perm) < 0.5
            if fl.any():
                xb = xb.clone()
                xb[fl] = torch.flip(xb[fl], dims=[-1])
            opt.zero_grad(set_to_none=True)
            loss = _compute_ln_loss(
                method_key, model, xb, yb, frame_2d, protos, pca_basis_32, n_classes=n_classes, reg_generator=g_reg
            )
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            nb_cnt += 1
        sched.step()
        last_loss = ep_loss / max(nb_cnt, 1)

        if ep in ckpt_set:
            model.eval()
            sc_te = _batched_ln_scores(method_key, model, X_test, frame_2d, protos)
            te_acc = float((sc_te.argmax(-1) == y_test.cpu()).float().mean().item() * 100.0)

            sc_pr = _batched_ln_scores(method_key, model, X_pr, frame_2d, protos)
            pr_preds = sc_pr.argmax(-1)
            cl_acc = float((pr_preds[is_cl_pr] == y_pr_clean[is_cl_pr]).float().mean().item() * 100.0) if is_cl_pr.any() else 0.0
            noisy_m = ~is_cl_pr
            if noisy_m.any():
                n_mem = float((pr_preds[noisy_m] == y_pr_noisy[noisy_m]).float().mean().item() * 100.0)
                n_true = float((pr_preds[noisy_m] == y_pr_clean[noisy_m]).float().mean().item() * 100.0)
            else:
                n_mem = 0.0
                n_true = cl_acc

            curve_epochs.append(ep)
            curve_test_top1.append(te_acc)
            curve_train_clean_acc.append(cl_acc)
            curve_noisy_mem.append(n_mem)
            curve_noisy_true_acc.append(n_true)

            if ep in (mid_ep, epochs):
                aux_key = "ce_bw_flat" if method_key == "gce_bw_flat" else method_key
                aux_pr = None
                if aux_key in ("ce_bw_flat", "ce_gauss_beltrami"):
                    aux_chunks = [
                        _auxiliary_geom_ood_score(aux_key, model, X_pr[j : j + 256], frame_2d, protos, n_classes=n_classes)
                        for j in range(0, X_pr.shape[0], 256)
                    ]
                    aux_pr = torch.cat([c for c in aux_chunks if c is not None], dim=0)
                det = _noise_detection_auroc(sc_pr, y_pr_noisy, is_cl_pr, aux_scores=aux_pr)
                if ep == mid_ep:
                    mid_detect = det
                if ep == epochs:
                    final_detect = det

    train_time_s = time.perf_counter() - t0
    peak_idx = int(np.argmax(curve_test_top1))
    peak_test = float(curve_test_top1[peak_idx])
    final_test = float(curve_test_top1[-1])
    spec = LN_METHOD_BY_KEY[method_key]
    return {
        "method": method_key,
        "label": spec.label,
        "short": spec.short,
        "family": spec.family,
        "regime": regime_key,
        "actual_noise_rate": float((~is_clean).float().mean().item()),
        "final_test_top1": final_test,
        "peak_test_top1": peak_test,
        "peak_epoch": int(curve_epochs[peak_idx]),
        "memorization_drop": peak_test - final_test,
        "final_train_clean_acc": float(curve_train_clean_acc[-1]),
        "final_noisy_mem": float(curve_noisy_mem[-1]),
        "final_noisy_true_acc": float(curve_noisy_true_acc[-1]),
        "mid_detect": mid_detect,
        "final_detect": final_detect,
        "curve_epochs": curve_epochs,
        "curve_test_top1": curve_test_top1,
        "curve_train_clean_acc": curve_train_clean_acc,
        "curve_noisy_mem": curve_noisy_mem,
        "curve_noisy_true_acc": curve_noisy_true_acc,
        "final_loss": float(last_loss),
        "train_time_s": float(train_time_s),
    }


def _ln_config_signature(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def run_label_noise_suite(
    method_keys: Sequence[str] | None = None,
    regime_keys: Sequence[str] | None = None,
    samples_per_class: int = LN_SAMPLES_PER_CLASS_DEFAULT,
    channels: tuple[int, int, int] = (24, 48, 96),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 7,
    noise_seed: int = 42,
    parallel: bool = True,
    max_cores: int | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run or load the complete 10-model x 5-regime CIFAR-100 label-noise robustness sweep."""
    m_keys = [s.key for s in LN_METHOD_SPECS] if method_keys is None else list(method_keys)
    r_keys = [r.key for r in NOISE_REGIMES] if regime_keys is None else list(regime_keys)
    run_cfg = {
        "samples_per_class": int(samples_per_class),
        "channels": list(channels),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "noise_seed": int(noise_seed),
        "version": 1,
    }
    sig = _ln_config_signature(run_cfg)
    c_root = (
        Path.home() / ".cache" / "diffgeom" / "label_noise" / sig
        if cache_dir is None
        else Path(cache_dir) / sig
    )
    c_root.mkdir(parents=True, exist_ok=True)
    cfg_path = c_root / "run_config.json"
    cfg_path.write_text(json.dumps(run_cfg, indent=1), encoding="utf-8")

    pending = [
        (_LN_COST_MULT.get(mk, 3.0), mk, rk)
        for mk in m_keys
        for rk in r_keys
        if not (use_cache and (c_root / f"{mk}__{rk}.json").exists())
    ]
    total_jobs = len(m_keys) * len(r_keys)
    if verbose:
        print(
            f"CIFAR-100 Label-Noise Suite [{sig}]: {len(m_keys)} models x {len(r_keys)} regimes "
            f"({samples_per_class}/cls = {100*samples_per_class:,} train, {epochs} ep) | "
            f"cached={total_jobs - len(pending)}, to_run={len(pending)}",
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
            for _, mk, rk in pending:
                _run_ln_worker(cfg_path, c_root, mk, rk, threads=min(8, core_budget))
        else:
            active: list[tuple[subprocess.Popen[str], str, str, int]] = []
            used_cores = 0
            done_cnt = total_jobs - len(pending)
            t_wall0 = time.perf_counter()
            queue = list(pending)
            if verbose:
                print(f"  Scheduling {len(queue)} label-noise runs (LPT) | core_budget={core_budget}", flush=True)
            while queue or active:
                launched = True
                while launched and queue:
                    launched = False
                    for q_idx, (est_c, mk, rk) in enumerate(queue):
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
                            "diffgeom.label_noise",
                            "--config",
                            str(cfg_path),
                            "--cache-root",
                            str(c_root),
                            "--method",
                            mk,
                            "--regime",
                            rk,
                            "--threads",
                            str(req_thr),
                        ]
                        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                        active.append((proc, mk, rk, req_thr))
                        used_cores += req_thr
                        launched = True
                        break

                still_active: list[tuple[subprocess.Popen[str], str, str, int]] = []
                any_done = False
                for proc, mk, rk, req_thr in active:
                    rc = proc.poll()
                    if rc is None:
                        still_active.append((proc, mk, rk, req_thr))
                        continue
                    any_done = True
                    used_cores -= req_thr
                    out_s, err_s = proc.communicate()
                    if rc != 0:
                        for p_r, *_ in still_active:
                            p_r.terminate()
                        raise RuntimeError(f"Label-noise worker failed for {mk}/{rk} (rc={rc}):\n{out_s}\n{err_s}")
                    done_cnt += 1
                    if verbose:
                        r = json.loads((c_root / f"{mk}__{rk}.json").read_text(encoding="utf-8"))
                        elap = (time.perf_counter() - t_wall0) / 60.0
                        print(
                            f"  [{done_cnt:2d}/{total_jobs} | {elap:5.1f}m] {mk:<17s} | {rk:<8s} (thr={req_thr}) -> "
                            f"Final={r['final_test_top1']:5.2f}% (Peak={r['peak_test_top1']:5.2f}% @ep{r['peak_epoch']:2d}) | "
                            f"NoisyMem={r['final_noisy_mem']:5.1f}% | DetAUC={r['mid_detect'].get('margin_auroc', 0.5):.3f}",
                            flush=True,
                        )
                active = still_active
                if not any_done and active:
                    time.sleep(0.5)

    results: dict[str, dict[str, Any]] = {mk: {} for mk in m_keys}
    for mk in m_keys:
        for rk in r_keys:
            results[mk][rk] = json.loads((c_root / f"{mk}__{rk}.json").read_text(encoding="utf-8"))

    return {
        "signature": sig,
        "config": run_cfg,
        "results": results,
    }


def _run_ln_worker(cfg_path: Path, c_root: Path, method_key: str, regime_key: str, threads: int = 4) -> None:
    torch.set_num_threads(max(1, int(threads)))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    X_tr_all, y_tr_all, X_te, y_te, meta = get_cifar100_dataset(
        n_train=None, n_test=None, seed=cfg["noise_seed"], dtype=torch.float32, return_meta=True
    )
    n_pc = int(cfg["samples_per_class"])
    sub_idx_t: torch.Tensor | None = None
    if n_pc < 500:
        sub_idx = build_nested_cifar100_indices(y_tr_all, samples_per_class=[n_pc], seed=cfg["noise_seed"])[n_pc]
        sub_idx_t = torch.as_tensor(sub_idx, dtype=torch.long)
        X_tr = X_tr_all[sub_idx_t]
        y_tr = y_tr_all[sub_idx_t]
    else:
        X_tr, y_tr = X_tr_all, y_tr_all

    y_noisy_override: torch.Tensor | None = None
    if regime_key == "human_cifar100n":
        c100n = load_cifar100n_human_labels()
        if not torch.equal(c100n["clean_label"], y_tr_all.cpu()):
            raise RuntimeError("CIFAR-100N clean_label order mismatch against canonical CIFAR-100 train labels!")
        y_noisy_all = c100n["noisy_label"]
        y_noisy_override = y_noisy_all[sub_idx_t] if sub_idx_t is not None else y_noisy_all

    res = train_and_eval_label_noise_run(
        method_key=method_key,
        regime_key=regime_key,
        X_train=X_tr,
        y_train_clean=y_tr,
        X_test=X_te,
        y_test=y_te,
        fine_to_coarse=meta["fine_to_coarse"],
        channels=tuple(cfg["channels"]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        seed=cfg["seed"],
        noise_seed=cfg["noise_seed"],
        y_train_noisy_override=y_noisy_override,
    )
    out_p = c_root / f"{method_key}__{regime_key}.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.replace(tmp_p, out_p)


def ln_method_specs_as_dicts() -> list[dict[str, Any]]:
    """Export LN_METHOD_SPECS as plain dictionaries."""
    return [asdict(s) for s in LN_METHOD_SPECS]


def _worker_cli() -> None:
    parser = argparse.ArgumentParser(description="Single-run CIFAR-100 label-noise worker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--regime", type=str, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    _run_ln_worker(args.config, args.cache_root, args.method, args.regime, threads=args.threads)


if __name__ == "__main__":
    _worker_cli()
