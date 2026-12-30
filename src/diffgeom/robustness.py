"""CIFAR-100 OOD detection, confidence calibration, common corruptions, and zero-shot adversarial robustness suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import tarfile
import time
import urllib.request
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
    BW_FIBERS_WIDE,
    build_all_prototypes,
    compute_objective_loss,
    predict_objective_scores,
)
from .geometry import (
    SimpleCifarCNN,
    _compute_beltrami_for_prototypes,
    _sym2_inv_sqrt_analytic,
    compute_2d_slice_jacobian,
    compute_beltrami_coeff,
    compute_bures_wasserstein_dist_sq,
    compute_canonical_2frame,
    compute_gauss_map_frame,
    compute_grassmann_chordal_dist_sq,
    compute_pca_tangent_basis,
    compute_plucker_bivector_cos,
    compute_poincare_dist_sq,
    get_cifar100_dataset,
)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
C_CLASSES_CIFAR100 = 100
GRADPEN_LAMBDA_DEFAULT = 1.0


@dataclass(frozen=True)
class RobMethodSpec:
    """Metadata for a model in the CIFAR-100 OOD, calibration, corruption, and adversarial suite."""

    key: str
    label: str
    short: str
    family: str
    stencil: str
    infer_stencil: str
    color: str


ROB_METHOD_SPECS: tuple[RobMethodSpec, ...] = (
    # Classical Baselines (3)
    RobMethodSpec("ce", "1. Cross-Entropy Baseline", "Cross-Entropy", "Baseline", "1N", "1N", "#1f77b4"),
    RobMethodSpec("ce_ls", "2. CE + Label Smoothing (0.10)", "CE + LS(0.1)", "Baseline", "1N", "1N", "#6baed6"),
    RobMethodSpec("ce_gradpen", "3. CE + Input-Gradient Penalty", "CE + GradPen", "Baseline", "2N*", "1N", "#4a4a4a"),
    # Pure High-DOF Geometric Manifolds (5)
    RobMethodSpec("bw_192", "4. Pure BW-192 (96-fib SPD)", "BW (192)", "Pure Geom", "3N", "3N", "#e6550d"),
    RobMethodSpec("bw_combo5n", "5. Pure BW Combo 5N (d_L=192)", "BW Combo 5N", "Pure Geom", "5N", "3N", "#111111"),
    RobMethodSpec("grass", "6. Pure Grassmannian Gr(2,200)", "Grassmannian", "Pure Geom", "3N", "3N", "#d62728"),
    RobMethodSpec("plucker", "7. Pure Plucker Bivector", "Plucker Biv.", "Pure Geom", "3N", "3N", "#17becf"),
    RobMethodSpec("beltrami", "8. Pure Beltrami Shear (16-fib)", "Beltrami Shear", "Pure Geom", "3N", "3N", "#393b79"),
    # Hybrid CE + Geometric Auxiliary (2)
    RobMethodSpec("ce_bw_flat", "9. Hybrid CE + BW/Flatness", "CE + BW/Flat", "Hybrid", "5N", "1N", "#c51b7d"),
    RobMethodSpec("ce_gauss_beltrami", "10. Hybrid CE + Gauss/Beltrami", "CE + Gauss/Belt", "Hybrid", "3N", "1N", "#00a896"),
)

ROB_METHOD_BY_KEY: dict[str, RobMethodSpec] = {s.key: s for s in ROB_METHOD_SPECS}

_ROB_TRAIN_COST: dict[str, float] = {
    "ce": 1.0,
    "ce_ls": 1.0,
    "ce_gradpen": 2.4,
    "bw_192": 3.0,
    "grass": 3.0,
    "plucker": 3.0,
    "beltrami": 3.0,
    "ce_gauss_beltrami": 3.2,
    "bw_combo5n": 5.0,
    "ce_bw_flat": 5.2,
}

CORRUPTION_NAMES: tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "gaussian_blur",
    "box_blur",
    "contrast",
    "brightness",
    "gamma",
    "channel_gain",
    "pixelate",
)

CORRUPTION_GROUPS: dict[str, str] = {
    "gaussian_noise": "Noise",
    "shot_noise": "Noise",
    "impulse_noise": "Noise",
    "gaussian_blur": "Blur",
    "box_blur": "Blur",
    "contrast": "Photometric",
    "brightness": "Photometric",
    "gamma": "Photometric",
    "channel_gain": "Photometric",
    "pixelate": "Spatial",
}

OOD_DATASET_NAMES: tuple[str, ...] = (
    "cifar10",
    "svhn",
    "rotated_90_180",
    "jigsaw_4x4",
    "gaussian_noise",
    "smooth_sine",
)

LINF_EPSILONS_DEFAULT: tuple[float, ...] = (0.0, 1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0)
L2_EPSILONS_DEFAULT: tuple[float, ...] = (0.0, 0.25, 0.50, 1.00, 2.00)


def _mean_std_tensors(dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(CIFAR100_MEAN, dtype=dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD, dtype=dtype, device=device).view(1, 3, 1, 1)
    return mean, std


def to_pixel_space(X_norm: torch.Tensor) -> torch.Tensor:
    """Convert CIFAR-100 standardized tensor (N, 3, 32, 32) back to [0, 1] pixel space."""
    mean, std = _mean_std_tensors(X_norm.dtype, X_norm.device)
    return torch.clamp(X_norm * std + mean, 0.0, 1.0)


def from_pixel_space(X_pix: torch.Tensor) -> torch.Tensor:
    """Normalize [0, 1] pixel tensor (N, 3, 32, 32) with CIFAR-100 channel statistics."""
    mean, std = _mean_std_tensors(X_pix.dtype, X_pix.device)
    return (X_pix - mean) / std


def get_cifar10_test_dataset(
    data_dir: str | Path | None = None,
    n_test: int | None = 5000,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Download (if needed) and load CIFAR-10 test images normalized with CIFAR-100 statistics (Near-OOD)."""
    root = Path.home() / ".cache" / "diffgeom" if data_dir is None else Path(data_dir)
    extracted = root / "cifar-10-batches-py"
    tar_path = root / "cifar-10-python.tar.gz"
    if not (extracted / "test_batch").exists():
        root.mkdir(parents=True, exist_ok=True)
        url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        if not tar_path.exists():
            urllib.request.urlretrieve(url, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(root, filter="data")

    with open(extracted / "test_batch", "rb") as f:
        te_dict = pickle.load(f, encoding="bytes")
    x_te = te_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    if n_test is not None and n_test < len(x_te):
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(x_te), size=int(n_test), replace=False)
        x_te = x_te[idx]
    return from_pixel_space(torch.tensor(x_te, dtype=dtype))


def get_svhn_test_dataset(
    data_dir: str | Path | None = None,
    n_test: int | None = 5000,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Download (if needed) and load SVHN test images normalized with CIFAR-100 statistics (Far-OOD)."""
    import scipy.io

    root = Path.home() / ".cache" / "diffgeom" / "svhn" if data_dir is None else Path(data_dir) / "svhn"
    mat_path = root / "test_32x32.mat"
    if not mat_path.exists():
        root.mkdir(parents=True, exist_ok=True)
        url = "http://ufldl.stanford.edu/housenumbers/test_32x32.mat"
        urllib.request.urlretrieve(url, mat_path)
    mat = scipy.io.loadmat(str(mat_path))
    # SVHN mat['X'] has shape (32, 32, 3, N) uint8 -> (N, 3, 32, 32) float32 in [0, 1]
    x_te = np.transpose(mat["X"], (3, 2, 0, 1)).astype(np.float32) / 255.0
    if n_test is not None and n_test < len(x_te):
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(x_te), size=int(n_test), replace=False)
        x_te = x_te[idx]
    return from_pixel_space(torch.tensor(x_te, dtype=dtype))


def build_synthetic_ood_sets(
    X_id_test: torch.Tensor,
    n_per_set: int = 2000,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Construct controlled OOD distributions from CIFAR-100 test images & smooth/noise priors."""
    rng = np.random.RandomState(seed)
    n_use = min(int(n_per_set), X_id_test.shape[0])
    idx = rng.choice(X_id_test.shape[0], size=n_use, replace=False)
    x_sub = X_id_test[idx].clone()

    # 1. Rotated 90° / 180° (semantic content kept, canonical orientation broken)
    x_rot = x_sub.clone()
    half = n_use // 2
    x_rot[:half] = torch.rot90(x_sub[:half], k=1, dims=(-2, -1))
    x_rot[half:] = torch.rot90(x_sub[half:], k=2, dims=(-2, -1))

    # 2. 4x4 Patch-Shuffled Jigsaw (identical per-image pixel histogram, destroyed spatial layout)
    x_jig = x_sub.clone()
    patches = x_jig.unfold(2, 8, 8).unfold(3, 8, 8).contiguous().view(n_use, 3, 16, 8, 8)
    for i in range(n_use):
        p_ord = torch.as_tensor(rng.permutation(16), dtype=torch.long)
        patches[i] = patches[i, :, p_ord]
    x_jig = patches.view(n_use, 3, 4, 4, 8, 8).permute(0, 1, 2, 4, 3, 5).contiguous().view(n_use, 3, 32, 32)

    # 3. Gaussian Noise in [0, 1] pixel space -> CIFAR-100 normalized
    g_gen = torch.Generator().manual_seed(seed + 11)
    x_gn_pix = torch.clamp(0.5 + 0.25 * torch.randn((n_use, 3, 32, 32), generator=g_gen, dtype=X_id_test.dtype), 0.0, 1.0)
    x_gn = from_pixel_space(x_gn_pix)

    # 4. Smooth low-frequency sinusoidal textures (smooth off-manifold inputs)
    grid = torch.linspace(0.0, 2.0 * math.pi, 32, dtype=X_id_test.dtype)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    freqs = torch.tensor(rng.uniform(1.0, 5.0, size=(n_use, 3, 2)), dtype=X_id_test.dtype)
    phases = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(n_use, 3, 1, 1)), dtype=X_id_test.dtype)
    wave = torch.sin(freqs[:, :, 0, None, None] * xx[None, None] + freqs[:, :, 1, None, None] * yy[None, None] + phases)
    x_sine = from_pixel_space(0.5 + 0.45 * wave)

    return {
        "rotated_90_180": x_rot,
        "jigsaw_4x4": x_jig,
        "gaussian_noise": x_gn,
        "smooth_sine": x_sine,
    }


def apply_corruption(
    X_norm: torch.Tensor,
    corruption: str,
    severity: int,
    seed: int = 42,
) -> torch.Tensor:
    """Apply deterministic CIFAR-100-C style corruption at severity 1..5 in pixel space and re-normalize."""
    if severity < 1 or severity > 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    s_idx = severity - 1
    x_pix = to_pixel_space(X_norm)
    _n_b, _, h_img, w_img = x_pix.shape
    gen = torch.Generator(device=x_pix.device).manual_seed(seed + 101 * severity)

    if corruption == "gaussian_noise":
        sigma = (0.04, 0.08, 0.12, 0.16, 0.22)[s_idx]
        out_pix = torch.clamp(x_pix + sigma * torch.randn(x_pix.shape, generator=gen, dtype=x_pix.dtype, device=x_pix.device), 0.0, 1.0)
    elif corruption == "shot_noise":
        lam = (250.0, 120.0, 60.0, 30.0, 15.0)[s_idx]
        # Differentiable-free Poisson-approximated heteroscedastic shot noise
        std_s = torch.sqrt(torch.clamp(x_pix, min=1e-4) / lam)
        out_pix = torch.clamp(x_pix + std_s * torch.randn(x_pix.shape, generator=gen, dtype=x_pix.dtype, device=x_pix.device), 0.0, 1.0)
    elif corruption == "impulse_noise":
        prob = (0.015, 0.035, 0.06, 0.10, 0.15)[s_idx]
        u = torch.rand(x_pix.shape, generator=gen, dtype=x_pix.dtype, device=x_pix.device)
        out_pix = x_pix.clone()
        out_pix[u < 0.5 * prob] = 0.0
        out_pix[(u >= 0.5 * prob) & (u < prob)] = 1.0
    elif corruption == "gaussian_blur":
        sigma = (0.5, 0.85, 1.2, 1.6, 2.2)[s_idx]
        k = 5 if severity <= 3 else 7
        coords = torch.arange(k, dtype=x_pix.dtype, device=x_pix.device) - (k - 1) / 2.0
        g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        g1d = g1d / g1d.sum()
        g2d = (g1d[:, None] * g1d[None, :]).view(1, 1, k, k).expand(3, 1, k, k)
        out_pix = F.conv2d(F.pad(x_pix, (k // 2, k // 2, k // 2, k // 2), mode="reflect"), g2d, groups=3)
    elif corruption == "box_blur":
        k = (3, 3, 5, 5, 7)[s_idx]
        reps = (1, 2, 1, 2, 1)[s_idx]
        ker = torch.ones((3, 1, k, k), dtype=x_pix.dtype, device=x_pix.device) / float(k * k)
        out_pix = x_pix
        for _ in range(reps):
            out_pix = F.conv2d(F.pad(out_pix, (k // 2, k // 2, k // 2, k // 2), mode="reflect"), ker, groups=3)
    elif corruption == "contrast":
        fac = (0.70, 0.52, 0.38, 0.25, 0.15)[s_idx]
        ch_mean = x_pix.mean(dim=(-2, -1), keepdim=True)
        out_pix = torch.clamp((x_pix - ch_mean) * fac + ch_mean, 0.0, 1.0)
    elif corruption == "brightness":
        delta = (0.08, 0.16, 0.24, 0.32, 0.42)[s_idx]
        out_pix = torch.clamp(x_pix + delta, 0.0, 1.0)
    elif corruption == "gamma":
        gam = (1.35, 1.75, 2.25, 2.90, 3.80)[s_idx]
        out_pix = torch.clamp(torch.clamp(x_pix, min=1e-5).pow(gam), 0.0, 1.0)
    elif corruption == "channel_gain":
        # Per-channel multiplicative gain imbalance (simulates sensor/spectral calibration drift)
        spread = (0.18, 0.35, 0.52, 0.70, 0.85)[s_idx]
        gains = torch.tensor([1.0 + spread, 1.0 - 0.5 * spread, max(0.10, 1.0 - spread)], dtype=x_pix.dtype, device=x_pix.device)
        out_pix = torch.clamp(x_pix * gains.view(1, 3, 1, 1), 0.0, 1.0)
    elif corruption == "pixelate":
        sz = (24, 18, 14, 10, 7)[s_idx]
        down = F.interpolate(x_pix, size=(sz, sz), mode="bilinear", align_corners=False)
        out_pix = F.interpolate(down, size=(h_img, w_img), mode="nearest")
    else:
        raise ValueError(f"Unknown corruption: {corruption}")

    return from_pixel_space(out_pix)


def _model_out_dim(method_key: str, n_classes: int = C_CLASSES_CIFAR100) -> int:
    if method_key in ("ce", "ce_ls", "ce_gradpen"):
        return n_classes
    if method_key in ("bw_192", "bw_combo5n"):
        return 2 * BW_FIBERS_WIDE
    if method_key in ("grass", "plucker"):
        return 2 * n_classes
    if method_key == "beltrami":
        return 4 * BELT_FIBERS
    if method_key == "ce_bw_flat":
        return n_classes + 2 * BW_FIBERS_WIDE
    if method_key == "ce_gauss_beltrami":
        return 3 * n_classes + 4 * BELT_FIBERS
    raise ValueError(f"Unknown robustness method: {method_key}")


def _compute_rob_train_loss(
    method_key: str,
    model: SimpleCifarCNN,
    xb: torch.Tensor,
    yb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    pca_basis_32: torch.Tensor | None,
    n_classes: int,
    reg_generator: torch.Generator | None,
    gradpen_lambda: float = GRADPEN_LAMBDA_DEFAULT,
) -> torch.Tensor:
    if method_key == "ce_ls":
        return F.cross_entropy(model(xb), yb, label_smoothing=0.10)
    if method_key == "ce_gradpen":
        xb_req = xb.detach().clone().requires_grad_(True)
        l_ce = F.cross_entropy(model(xb_req), yb)
        gx = torch.autograd.grad(l_ce, xb_req, create_graph=True)[0] * float(xb.shape[0])
        l_gp = gx.pow(2).sum(dim=(1, 2, 3)).mean()
        return l_ce + float(gradpen_lambda) * l_gp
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


def differentiable_decision_scores(
    method_key: str,
    model: SimpleCifarCNN,
    xb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    n_classes: int = C_CLASSES_CIFAR100,
    fd_step: float = 1e-3,
) -> torch.Tensor:
    """Return differentiable (N, C) class scores for exact white-box attacks (zero gradient masking)."""
    if method_key in ("ce", "ce_ls", "ce_gradpen"):
        return model(xb)
    if method_key in ("ce_bw_flat", "ce_gauss_beltrami"):
        return model(xb)[:, :n_classes]
    if method_key in ("bw_192", "bw_combo5n"):
        p_bw = protos["bw_192"]
        k_fib = int(p_bw.shape[1])
        J_Q = compute_2d_slice_jacobian(model, xb, frame_2d=frame_2d, use_fd=True, h=fd_step)
        J_f = J_Q.reshape(xb.shape[0], k_fib, 2, 2)
        eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)[None, None, :, :]
        g_fib = torch.einsum("nkai,nkaj->nkij", J_f, J_f) + 1e-6 * eye2
        return -compute_bures_wasserstein_dist_sq(g_fib, p_bw)
    if method_key == "beltrami":
        mu, _ = _compute_beltrami_for_prototypes(model, xb, protos["beltrami"], frame_2d=frame_2d, use_fd=True, h=fd_step)
        return -compute_poincare_dist_sq(mu, protos["beltrami"])
    if method_key == "grass":
        U, _ = compute_gauss_map_frame(model, xb, frame_2d=frame_2d, graph_embed=False, use_fd=True, h=fd_step)
        return -compute_grassmann_chordal_dist_sq(U, protos["grass"])
    if method_key == "plucker":
        J_Q = compute_2d_slice_jacobian(model, xb, frame_2d=frame_2d, use_fd=True, h=fd_step)
        return compute_plucker_bivector_cos(J_Q, protos["plucker"])
    raise ValueError(f"Unknown method_key: {method_key}")


def _auxiliary_geom_ood_score(
    method_key: str,
    model: SimpleCifarCNN,
    xb: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    n_classes: int = C_CLASSES_CIFAR100,
    fd_step: float = 1e-3,
) -> torch.Tensor | None:
    """Compute higher-is-more-ID geometric prototype proximity score from the auxiliary head of hybrid models."""
    if method_key not in ("ce_bw_flat", "ce_gauss_beltrami"):
        return None
    with torch.no_grad():
        nb = xb.shape[0]
        in_shape = xb.shape[1:]
        q_dirs = frame_2d.to(dtype=xb.dtype, device=xb.device).T.reshape(2, *in_shape)
        X_3N = torch.cat([xb, xb + fd_step * q_dirs[0], xb + fd_step * q_dirs[1]], dim=0)
        Z = model(X_3N).reshape(3, nb, -1)
        J_all = torch.stack([(Z[1] - Z[0]) / fd_step, (Z[2] - Z[0]) / fd_step], dim=-1)
        eye2 = torch.eye(2, dtype=xb.dtype, device=xb.device)
        if method_key == "ce_bw_flat":
            p_bw = protos["bw_192"]
            k_fib = int(p_bw.shape[1])
            J_f = J_all[:, n_classes:, :].reshape(nb, k_fib, 2, 2)
            g_fib = torch.einsum("nkai,nkaj->nkij", J_f, J_f) + 1e-6 * eye2[None, None]
            return (-compute_bures_wasserstein_dist_sq(g_fib, p_bw)).max(dim=-1).values
        J_gr = J_all[:, n_classes : 3 * n_classes, :]
        J_be = J_all[:, 3 * n_classes :, :]
        g_gr = torch.einsum("nmi,nmj->nij", J_gr, J_gr) + 1e-6 * eye2[None]
        U = torch.einsum("nmi,nij->nmj", J_gr, _sym2_inv_sqrt_analytic(g_gr, eps=1e-8))
        s_gr = (-compute_grassmann_chordal_dist_sq(U, protos["grass"])).max(dim=-1).values
        J_bf = J_be.reshape(nb, BELT_FIBERS, 4, 2)
        g_bf = torch.einsum("nkai,nkaj->nkij", J_bf, J_bf) + 1e-6 * eye2[None, None]
        s_be = (-compute_poincare_dist_sq(compute_beltrami_coeff(g_bf), protos["beltrami"])).max(dim=-1).values
        return 7.0 * s_gr + 0.20 * s_be


def fit_temperature_scaler(scores_val: torch.Tensor, y_val: torch.Tensor) -> float:
    """Fit positive scalar logit/score temperature T* minimizing NLL on a held-out calibration split."""
    log_t = torch.zeros((), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=60)
    sc = scores_val.detach().to(torch.float32)
    yv = y_val.detach().to(torch.long)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(min=1e-3, max=1e3)
        loss = F.cross_entropy(sc / temp, yv)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_t.detach()).clamp(min=1e-3, max=1e3).item())


def compute_ece_and_calibration(
    scores: torch.Tensor,
    y_true: torch.Tensor,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE, NLL, Brier score, Selective Risk-Coverage AURC, and Margin AUROC."""
    sc = scores.detach().to(torch.float32) / max(float(temperature), 1e-6)
    probs = F.softmax(sc, dim=-1)
    confs, preds = probs.max(dim=-1)
    correct = (preds == y_true).to(torch.float32)

    nll = float(F.cross_entropy(sc, y_true).item())
    y_oh = F.one_hot(y_true, num_classes=sc.shape[1]).to(torch.float32)
    brier = float((probs - y_oh).pow(2).sum(dim=-1).mean().item())

    # 15-bin Expected Calibration Error
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs: list[float | None] = []
    bin_confs: list[float | None] = []
    bin_counts: list[int] = []
    n_tot = float(sc.shape[0])
    for b_i in range(n_bins):
        lo, hi = float(bin_edges[b_i]), float(bin_edges[b_i + 1])
        mask = (confs >= lo) & (confs <= hi) if b_i == 0 else ((confs > lo) & (confs <= hi))
        cnt = int(mask.sum().item())
        bin_counts.append(cnt)
        if cnt > 0:
            acc_b = float(correct[mask].mean().item())
            conf_b = float(confs[mask].mean().item())
            ece += (cnt / n_tot) * abs(acc_b - conf_b)
            bin_accs.append(acc_b)
            bin_confs.append(conf_b)
        else:
            bin_accs.append(None)
            bin_confs.append(None)

    # Selective Risk-Coverage Curve (AURC) ranked by Top-1 minus Top-2 margin
    top2 = torch.topk(scores.detach().to(torch.float32), k=min(2, sc.shape[1]), dim=-1).values
    margins = (top2[:, 0] - top2[:, 1]) if top2.shape[1] >= 2 else top2[:, 0]
    corr_np = correct.cpu().numpy()
    marg_np = margins.cpu().numpy()
    margin_auroc = float(roc_auc_score(corr_np.astype(np.int32), marg_np)) if (corr_np.any() and (corr_np == 0).any()) else 0.5

    order = np.argsort(-marg_np)
    err_sorted = 1.0 - corr_np[order]
    cum_risk = np.cumsum(err_sorted) / np.arange(1, len(err_sorted) + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))
    cov_grid = [0.2, 0.4, 0.6, 0.8, 1.0]
    risk_at_cov = [float(cum_risk[max(0, round(c * len(cum_risk)) - 1)]) for c in cov_grid]

    return {
        "top1": float(correct.mean().item() * 100.0),
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "margin_auroc": margin_auroc,
        "aurc": aurc,
        "risk_at_cov": risk_at_cov,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute AUROC and FPR@95%TPR where higher scores indicate in-distribution (ID)."""
    y_bin = np.concatenate([np.ones(len(id_scores), dtype=np.int32), np.zeros(len(ood_scores), dtype=np.int32)])
    s_all = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    finite = np.isfinite(s_all)
    if not finite.all():
        s_all = np.nan_to_num(s_all, nan=0.0, posinf=1e6, neginf=-1e6)
    auroc = float(roc_auc_score(y_bin, s_all))
    # Threshold at 5th percentile of ID scores gives 95% TPR on ID
    thresh = float(np.quantile(id_scores, 0.05))
    fpr95 = float(np.mean(ood_scores >= thresh))
    return {"auroc": auroc, "fpr95": fpr95}


def _extract_backbone_features(model: SimpleCifarCNN, X: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            chunks.append(model.features(X[i : i + batch_size]).cpu())
    return torch.cat(chunks, dim=0)


def _fit_mahalanobis_params(
    model: SimpleCifarCNN,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_classes: int,
    max_samples: int = 10000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit class means (C, d) and regularized tied precision matrix (d, d) on backbone features."""
    n_use = min(int(max_samples), X_train.shape[0])
    feats = _extract_backbone_features(model, X_train[:n_use])
    ys = y_train[:n_use].cpu()
    d = feats.shape[1]
    means = torch.zeros(n_classes, d, dtype=torch.float32)
    centered_parts = []
    for c in range(n_classes):
        m_c = ys == c
        if m_c.any():
            fc = feats[m_c]
            mu_c = fc.mean(dim=0)
            means[c] = mu_c
            centered_parts.append(fc - mu_c)
    centered = torch.cat(centered_parts, dim=0)
    cov = (centered.T @ centered) / max(float(centered.shape[0]), 1.0)
    cov = cov + 1e-2 * torch.eye(d, dtype=torch.float32)
    prec = torch.linalg.pinv(cov)
    return means, prec


def _mahalanobis_id_score(
    model: SimpleCifarCNN,
    X: torch.Tensor,
    means: torch.Tensor,
    prec: torch.Tensor,
    batch_size: int = 256,
) -> np.ndarray:
    """Return negative minimum squared Mahalanobis distance (higher = more ID)."""
    scores = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            f = model.features(X[i : i + batch_size]).cpu()  # (B, d)
            diff = f[:, None, :] - means[None, :, :]  # (B, C, d)
            d2 = torch.einsum("bcd,de,bce->bc", diff, prec, diff)
            scores.append((-d2.min(dim=-1).values).numpy())
    return np.concatenate(scores, axis=0)


def _batched_scores_and_aux(
    method_key: str,
    model: SimpleCifarCNN,
    X: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    n_classes: int,
    eval_bs: int = 256,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    sc_list = []
    aux_list = []
    pred_key = "ce" if method_key in ("ce", "ce_ls", "ce_gradpen") else method_key
    with torch.no_grad():
        for i in range(0, X.shape[0], eval_bs):
            xb = X[i : i + eval_bs]
            sc_list.append(predict_objective_scores(pred_key, model, xb, frame_2d=frame_2d, protos=protos).cpu())
            aux = _auxiliary_geom_ood_score(method_key, model, xb, frame_2d=frame_2d, protos=protos, n_classes=n_classes)
            if aux is not None:
                aux_list.append(aux.cpu())
    return torch.cat(sc_list, dim=0), (torch.cat(aux_list, dim=0) if aux_list else None)


def _extract_ood_score_dict(
    scores: torch.Tensor,
    temp_cal: float,
    maha: np.ndarray,
    aux_geom: torch.Tensor | None,
    id_ref_stats: dict[str, tuple[float, float]] | None = None,
) -> dict[str, np.ndarray]:
    sc = scores.to(torch.float32)
    sc_cal = sc / max(float(temp_cal), 1e-6)
    max_logit = sc.max(dim=-1).values.numpy()
    energy = (float(temp_cal) * torch.logsumexp(sc_cal, dim=-1)).numpy()
    msp = F.softmax(sc_cal, dim=-1).max(dim=-1).values.numpy()
    top2 = torch.topk(sc, k=min(2, sc.shape[1]), dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).numpy() if top2.shape[1] >= 2 else top2[:, 0].numpy()
    out: dict[str, np.ndarray] = {
        "max_score": max_logit,
        "energy": energy,
        "msp": msp,
        "margin": margin,
        "mahalanobis": maha,
    }
    if aux_geom is not None:
        aux_np = aux_geom.numpy()
        out["aux_geom"] = aux_np
        if id_ref_stats is not None:
            e_mu, e_sd = id_ref_stats["energy"]
            a_mu, a_sd = id_ref_stats["aux_geom"]
            out["hybrid_fusion"] = 0.5 * ((energy - e_mu) / max(e_sd, 1e-6)) + 0.5 * ((aux_np - a_mu) / max(a_sd, 1e-6))
    return out


def run_whitebox_attack(
    method_key: str,
    model: SimpleCifarCNN,
    X_norm: torch.Tensor,
    y_true: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    norm: str,
    eps_pix: float,
    steps: int = 10,
    n_classes: int = C_CLASSES_CIFAR100,
    batch_size: int = 128,
) -> tuple[float, float, torch.Tensor]:
    """Run fully-differentiable white-box FGSM (steps=1) or PGD (steps>1) in pixel space [0, 1].

    Returns ``(robust_acc_pct, mean_attack_grad_norm, X_adv_norm)``.
    """
    if eps_pix <= 0.0:
        sc, _ = _batched_scores_and_aux(method_key, model, X_norm, frame_2d, protos, n_classes, eval_bs=batch_size)
        acc = float((sc.argmax(dim=-1) == y_true.cpu()).float().mean().item() * 100.0)
        return acc, 0.0, X_norm.clone()

    mean, std = _mean_std_tensors(X_norm.dtype, X_norm.device)
    adv_chunks = []
    grad_norms = []
    correct_tot = 0
    n_tot = X_norm.shape[0]
    step_size = eps_pix if steps == 1 else (2.5 * eps_pix / float(steps))

    model.eval()
    for i in range(0, n_tot, batch_size):
        xb = X_norm[i : i + batch_size]
        yb = y_true[i : i + batch_size]
        x0_pix = torch.clamp(xb * std + mean, 0.0, 1.0).detach()
        delta = torch.zeros_like(x0_pix)

        for st in range(steps):
            delta.requires_grad_(True)
            x_cur_norm = ((x0_pix + delta) - mean) / std
            sc = differentiable_decision_scores(method_key, model, x_cur_norm, frame_2d=frame_2d, protos=protos, n_classes=n_classes)
            # Scale scores moderately so cross_entropy gradient never saturates for small-range geometric scores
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
                    delta = delta + step_size * g.sign()
                    delta = torch.clamp(delta, -eps_pix, eps_pix)
                elif norm == "l2":
                    g_flat = g.reshape(g.shape[0], -1)
                    g_n = torch.clamp(g_flat.norm(dim=-1, keepdim=True), min=1e-12)
                    delta = delta + step_size * (g_flat / g_n).reshape_as(delta)
                    d_flat = delta.reshape(delta.shape[0], -1)
                    d_n = d_flat.norm(dim=-1, keepdim=True)
                    factor = torch.clamp(eps_pix / torch.clamp(d_n, min=1e-12), max=1.0)
                    delta = (d_flat * factor).reshape_as(delta)
                else:
                    raise ValueError(f"Unsupported attack norm: {norm}")
                delta = torch.clamp(x0_pix + delta, 0.0, 1.0) - x0_pix
            delta = delta.detach()

        x_adv_norm = ((x0_pix + delta) - mean) / std
        adv_chunks.append(x_adv_norm.detach().cpu())
        with torch.no_grad():
            sc_adv = differentiable_decision_scores(method_key, model, x_adv_norm, frame_2d=frame_2d, protos=protos, n_classes=n_classes)
            correct_tot += int((sc_adv.argmax(dim=-1) == yb).sum().item())

    return 100.0 * float(correct_tot) / float(n_tot), float(np.mean(grad_norms)), torch.cat(adv_chunks, dim=0)


def measure_mechanistic_smoothness(
    method_key: str,
    model: SimpleCifarCNN,
    X_probe: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    n_classes: int = C_CLASSES_CIFAR100,
    fd_step: float = 1e-3,
    h_flat: float = 2e-2,
    seed: int = 42,
) -> dict[str, float]:
    """Measure input score-gradient norm, backbone 2D-slice Jacobian norm, 5N flatness, and empirical local Lipschitz."""
    model.eval()
    nb = X_probe.shape[0]
    in_shape = X_probe.shape[1:]
    q_dirs = frame_2d.to(dtype=X_probe.dtype, device=X_probe.device).T.reshape(2, *in_shape)

    # 1. Input-space decision-score gradient norm ||grad_x s_yhat(x)||_2
    g_norms = []
    for i in range(0, nb, 64):
        xb = X_probe[i : i + 64].detach().clone().requires_grad_(True)
        sc = differentiable_decision_scores(method_key, model, xb, frame_2d=frame_2d, protos=protos, n_classes=n_classes)
        top_sc = sc.max(dim=-1).values.sum()
        gx = torch.autograd.grad(top_sc, xb)[0]
        g_norms.append(gx.reshape(gx.shape[0], -1).norm(dim=-1).detach().cpu())
    mean_score_grad_norm = float(torch.cat(g_norms).mean().item())

    # 2. Backbone 2D-slice Jacobian norm & 5N directional flatness (universal across all 10 architectures!)
    jac_norms = []
    flat_vals = []
    s1, s2 = h_flat * q_dirs[0], h_flat * q_dirs[1]
    with torch.no_grad():
        for i in range(0, nb, 128):
            xb = X_probe[i : i + 128]
            m_b = xb.shape[0]
            X_5N = torch.cat([xb, xb + s1, xb - s1, xb + s2, xb - s2], dim=0)
            H = model.features(X_5N).reshape(5, m_b, -1)
            h0, hp1, hm1, hp2, hm2 = H[0], H[1], H[2], H[3], H[4]
            d1 = (hp1 - hm1) / (2.0 * h_flat)
            d2 = (hp2 - hm2) / (2.0 * h_flat)
            jac_norms.append(torch.sqrt((d1.pow(2) + d2.pow(2)).sum(dim=-1) + 1e-12).cpu())
            h11 = (hp1 - 2.0 * h0 + hm1) / (h_flat * h_flat)
            h22 = (hp2 - 2.0 * h0 + hm2) / (h_flat * h_flat)
            flat_vals.append((0.5 * (h11.pow(2).mean(dim=-1) + h22.pow(2).mean(dim=-1))).cpu())

    # 3. Empirical local Lipschitz constant of backbone features under isotropic L2 perturbations (r = 0.25)
    gen = torch.Generator().manual_seed(seed)
    r_ball = 0.25
    lip_max = torch.zeros(nb, dtype=torch.float32)
    with torch.no_grad():
        h_base = _extract_backbone_features(model, X_probe)
        for _ in range(8):
            noise = torch.randn(X_probe.shape, generator=gen, dtype=X_probe.dtype)
            n_norm = torch.clamp(noise.reshape(nb, -1).norm(dim=-1, keepdim=True), min=1e-12)
            delta = (noise.reshape(nb, -1) / n_norm * r_ball).reshape_as(X_probe)
            h_pert = _extract_backbone_features(model, X_probe + delta)
            ratio = (h_pert - h_base).norm(dim=-1) / r_ball
            lip_max = torch.maximum(lip_max, ratio)

    return {
        "score_grad_norm": mean_score_grad_norm,
        "backbone_jac_norm": float(torch.cat(jac_norms).mean().item()),
        "backbone_flatness": float(torch.cat(flat_vals).mean().item()),
        "empirical_local_lipschitz": float(lip_max.mean().item()),
    }


def _rob_config_signature(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def train_single_robustness_checkpoint(
    method_key: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    fine_to_coarse: torch.Tensor,
    ckpt_path: Path,
    meta_path: Path,
    channels: tuple[int, int, int] = (24, 48, 96),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    gradpen_lambda: float = GRADPEN_LAMBDA_DEFAULT,
    seed: int = 7,
) -> dict[str, Any]:
    """Train one CIFAR-100 model checkpoint deterministically and save weights + clean accuracy metadata."""
    n_classes = int(y_train.max().item()) + 1
    out_dim = _model_out_dim(method_key, n_classes=n_classes)
    protos = build_all_prototypes(n_classes=n_classes, dtype=X_train.dtype)
    d0 = math.prod(X_train.shape[1:])
    frame_2d = compute_canonical_2frame(X_train) * math.sqrt(float(d0))
    pca_basis_32 = (
        compute_pca_tangent_basis(X_train, rank=32)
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
    bs_eff = min(batch_size, X_train.shape[0])

    t0 = time.perf_counter()
    last_loss = float("nan")
    for _ep in range(epochs):
        perm = torch.randperm(X_train.shape[0], generator=g_perm)
        ep_loss = 0.0
        n_b = 0
        for i in range(0, X_train.shape[0], bs_eff):
            idx_b = perm[i : i + bs_eff]
            xb, yb = X_train[idx_b], y_train[idx_b]
            fl = torch.rand(xb.shape[0], generator=g_perm) < 0.5
            if fl.any():
                xb = xb.clone()
                xb[fl] = torch.flip(xb[fl], dims=[-1])
            opt.zero_grad(set_to_none=True)
            loss = _compute_rob_train_loss(
                method_key,
                model,
                xb,
                yb,
                frame_2d=frame_2d,
                protos=protos,
                pca_basis_32=pca_basis_32,
                n_classes=n_classes,
                reg_generator=g_reg,
                gradpen_lambda=gradpen_lambda,
            )
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        last_loss = ep_loss / max(n_b, 1)
    train_time_s = time.perf_counter() - t0

    # Clean eval on full test set
    model.eval()
    sc_te, _ = _batched_scores_and_aux(method_key, model, X_test, frame_2d, protos, n_classes)
    preds = sc_te.argmax(dim=-1)
    top1 = float((preds == y_test.cpu()).float().mean().item() * 100.0)
    top5 = float((torch.topk(sc_te, k=min(5, n_classes), dim=-1).indices == y_test.cpu()[:, None]).any(dim=-1).float().mean().item() * 100.0)
    coarse = float((fine_to_coarse.cpu()[preds] == fine_to_coarse.cpu()[y_test.cpu()]).float().mean().item() * 100.0)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "out_dim": out_dim,
            "channels": list(channels),
            "protos_bw192": protos["bw_192"].cpu(),
        },
        tmp_pt,
    )
    os.replace(tmp_pt, ckpt_path)

    spec = ROB_METHOD_BY_KEY[method_key]
    meta = {
        "method": method_key,
        "label": spec.label,
        "short": spec.short,
        "family": spec.family,
        "stencil": spec.stencil,
        "infer_stencil": spec.infer_stencil,
        "out_dim": out_dim,
        "params": int(sum(p.numel() for p in model.parameters())),
        "clean_top1": top1,
        "clean_top5": top5,
        "clean_coarse": coarse,
        "final_loss": float(last_loss),
        "train_time_s": float(train_time_s),
    }
    tmp_m = meta_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    os.replace(tmp_m, meta_path)
    return meta


def evaluate_checkpoint_ood_and_calibration(
    method_key: str,
    model: SimpleCifarCNN,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_id_test: torch.Tensor,
    y_id_test: torch.Tensor,
    ood_sets: dict[str, torch.Tensor],
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one trained checkpoint across calibration (ECE/TS/NLL/Brier/AURC) and all OOD datasets."""
    model.eval()
    n_classes = int(y_train.max().item()) + 1
    sc_id, aux_id = _batched_scores_and_aux(method_key, model, X_id_test, frame_2d, protos, n_classes)

    # Zero-leakage 20%/80% split of test set for temperature scaling calibration
    rng = np.random.RandomState(seed)
    perm = rng.permutation(X_id_test.shape[0])
    n_cal = max(1, X_id_test.shape[0] // 5)
    cal_idx = torch.as_tensor(perm[:n_cal], dtype=torch.long)
    eval_idx = torch.as_tensor(perm[n_cal:], dtype=torch.long)

    temp_star = fit_temperature_scaler(sc_id[cal_idx], y_id_test[cal_idx])
    cal_raw = compute_ece_and_calibration(sc_id[eval_idx], y_id_test[eval_idx], temperature=1.0)
    cal_ts = compute_ece_and_calibration(sc_id[eval_idx], y_id_test[eval_idx], temperature=temp_star)

    # Fit Mahalanobis backbone statistics strictly on training set
    means, prec = _fit_mahalanobis_params(model, X_train, y_train, n_classes=n_classes)
    maha_id_all = _mahalanobis_id_score(model, X_id_test, means, prec)

    # Fit z-score reference stats strictly on the 20% calibration split (zero eval leakage)
    cal_idx_np = cal_idx.cpu().numpy()
    eval_idx_np = eval_idx.cpu().numpy()
    cal_scores_raw = _extract_ood_score_dict(
        sc_id[cal_idx],
        temp_cal=temp_star,
        maha=maha_id_all[cal_idx_np],
        aux_geom=aux_id[cal_idx] if aux_id is not None else None,
    )
    id_ref_stats: dict[str, tuple[float, float]] = {
        "energy": (float(cal_scores_raw["energy"].mean()), float(cal_scores_raw["energy"].std() + 1e-6)),
    }
    if "aux_geom" in cal_scores_raw:
        id_ref_stats["aux_geom"] = (
            float(cal_scores_raw["aux_geom"].mean()),
            float(cal_scores_raw["aux_geom"].std() + 1e-6),
        )
    id_scores = _extract_ood_score_dict(
        sc_id[eval_idx],
        temp_cal=temp_star,
        maha=maha_id_all[eval_idx_np],
        aux_geom=aux_id[eval_idx] if aux_id is not None else None,
        id_ref_stats=id_ref_stats,
    )

    ood_results: dict[str, dict[str, dict[str, float]]] = {}
    for ds_name, X_ood in ood_sets.items():
        sc_o, aux_o = _batched_scores_and_aux(method_key, model, X_ood, frame_2d, protos, n_classes)
        maha_o = _mahalanobis_id_score(model, X_ood, means, prec)
        o_scores = _extract_ood_score_dict(sc_o, temp_cal=temp_star, maha=maha_o, aux_geom=aux_o, id_ref_stats=id_ref_stats)
        ood_results[ds_name] = {}
        for sc_name, id_arr in id_scores.items():
            ood_results[ds_name][sc_name] = compute_ood_metrics(id_arr, o_scores[sc_name])

    # Summary: best single-detector OOD AUROC & FPR95 per dataset, plus mean across all OOD sets
    detector_names = list(id_scores.keys())
    mean_auroc_by_det = {
        det: float(np.mean([ood_results[ds][det]["auroc"] for ds in ood_results])) for det in detector_names
    }
    mean_fpr95_by_det = {
        det: float(np.mean([ood_results[ds][det]["fpr95"] for ds in ood_results])) for det in detector_names
    }
    best_det = max(detector_names, key=lambda d: mean_auroc_by_det[d])

    return {
        "method": method_key,
        "temp_star": temp_star,
        "cal_raw": cal_raw,
        "cal_ts": cal_ts,
        "ood": ood_results,
        "detector_names": detector_names,
        "mean_auroc_by_det": mean_auroc_by_det,
        "mean_fpr95_by_det": mean_fpr95_by_det,
        "best_detector": best_det,
        "best_mean_ood_auroc": mean_auroc_by_det[best_det],
        "best_mean_ood_fpr95": mean_fpr95_by_det[best_det],
    }


def evaluate_checkpoint_corruptions_and_adversarial(
    method_key: str,
    model: SimpleCifarCNN,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    frame_2d: torch.Tensor,
    protos: dict[str, Any],
    n_adv: int = 1000,
    n_corr: int = 2000,
    n_mech: int = 500,
    pgd_steps: int = 10,
    linf_epsilons: Sequence[float] = LINF_EPSILONS_DEFAULT,
    l2_epsilons: Sequence[float] = L2_EPSILONS_DEFAULT,
    seed: int = 42,
    adv_save_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate white-box FGSM/PGD-10 (Linf & L2), 10x5 common corruptions, and mechanistic smoothness."""
    model.eval()
    n_classes = int(y_test.max().item()) + 1

    def _strat_idx(n_keep: int) -> torch.Tensor:
        if n_keep >= X_test.shape[0]:
            return torch.arange(X_test.shape[0], dtype=torch.long)
        per_c = max(n_keep // n_classes, 1)
        parts = []
        y_np = y_test.cpu().numpy()
        for c in range(n_classes):
            ic = np.flatnonzero(y_np == c)
            rng_c = np.random.RandomState(seed + c)
            rng_c.shuffle(ic)
            parts.append(ic[:per_c])
        idx_a = np.concatenate(parts)
        return torch.as_tensor(idx_a[:n_keep], dtype=torch.long)

    idx_adv = _strat_idx(n_adv)
    idx_corr = _strat_idx(n_corr)
    idx_mech = _strat_idx(n_mech)
    X_adv_base, y_adv = X_test[idx_adv], y_test[idx_adv]
    X_corr_base, y_corr = X_test[idx_corr], y_test[idx_corr]
    X_mech = X_test[idx_mech]

    # 1. White-box Linf FGSM & PGD-10
    linf_fgsm: list[float] = []
    linf_pgd: list[float] = []
    linf_grad_norms: list[float] = []
    for eps in linf_epsilons:
        acc_f, gn_f, _ = run_whitebox_attack(
            method_key, model, X_adv_base, y_adv, frame_2d, protos, norm="linf", eps_pix=float(eps), steps=1, n_classes=n_classes
        )
        acc_p, gn_p, x_adv_p = run_whitebox_attack(
            method_key, model, X_adv_base, y_adv, frame_2d, protos, norm="linf", eps_pix=float(eps), steps=pgd_steps, n_classes=n_classes
        )
        linf_fgsm.append(acc_f)
        linf_pgd.append(acc_p)
        if eps > 0.0:
            linf_grad_norms.append(gn_p if gn_p > 0 else gn_f)
        if adv_save_path is not None and abs(float(eps) - 4.0 / 255.0) < 1e-6:
            adv_save_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_a = adv_save_path.with_suffix(".pt.tmp")
            torch.save({"X_adv": x_adv_p, "y": y_adv.cpu()}, tmp_a)
            os.replace(tmp_a, adv_save_path)

    # 2. White-box L2 FGSM & PGD-10
    l2_fgsm: list[float] = []
    l2_pgd: list[float] = []
    for eps in l2_epsilons:
        acc_f, _, _ = run_whitebox_attack(
            method_key, model, X_adv_base, y_adv, frame_2d, protos, norm="l2", eps_pix=float(eps), steps=1, n_classes=n_classes
        )
        acc_p, _, _ = run_whitebox_attack(
            method_key, model, X_adv_base, y_adv, frame_2d, protos, norm="l2", eps_pix=float(eps), steps=pgd_steps, n_classes=n_classes
        )
        l2_fgsm.append(acc_f)
        l2_pgd.append(acc_p)

    # 3. 10 Common Corruptions x 5 Severities
    corruptions: dict[str, list[float]] = {}
    sc_clean_c, _ = _batched_scores_and_aux(method_key, model, X_corr_base, frame_2d, protos, n_classes)
    clean_corr_acc = float((sc_clean_c.argmax(dim=-1) == y_corr.cpu()).float().mean().item() * 100.0)
    for cname in CORRUPTION_NAMES:
        sev_accs = []
        for sev in range(1, 6):
            X_c = apply_corruption(X_corr_base, cname, severity=sev, seed=seed)
            sc_c, _ = _batched_scores_and_aux(method_key, model, X_c, frame_2d, protos, n_classes)
            sev_accs.append(float((sc_c.argmax(dim=-1) == y_corr.cpu()).float().mean().item() * 100.0))
        corruptions[cname] = sev_accs

    all_c_vals = [v for vals in corruptions.values() for v in vals]
    mca = float(np.mean(all_c_vals))
    group_mca: dict[str, float] = {}
    for grp in ("Noise", "Blur", "Photometric", "Spatial"):
        g_vals = [v for cn, vals in corruptions.items() if CORRUPTION_GROUPS[cn] == grp for v in vals]
        group_mca[grp] = float(np.mean(g_vals))

    # 4. Mechanistic smoothness diagnostics
    mech = measure_mechanistic_smoothness(
        method_key, model, X_mech, frame_2d=frame_2d, protos=protos, n_classes=n_classes, seed=seed
    )

    return {
        "method": method_key,
        "linf_epsilons": [float(e) for e in linf_epsilons],
        "linf_fgsm": linf_fgsm,
        "linf_pgd": linf_pgd,
        "mean_attack_grad_norm": float(np.mean(linf_grad_norms)) if linf_grad_norms else 0.0,
        "l2_epsilons": [float(e) for e in l2_epsilons],
        "l2_fgsm": l2_fgsm,
        "l2_pgd": l2_pgd,
        "clean_corr_subset_acc": clean_corr_acc,
        "corruptions": corruptions,
        "mca": mca,
        "relative_mca_pct": 100.0 * mca / max(clean_corr_acc, 1e-6),
        "group_mca": group_mca,
        "mechanistic": mech,
    }


def run_robustness_and_ood_suite(
    method_keys: Sequence[str] | None = None,
    channels: tuple[int, int, int] = (24, 48, 96),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    gradpen_lambda: float = GRADPEN_LAMBDA_DEFAULT,
    seed: int = 7,
    data_seed: int = 42,
    n_adv: int = 1000,
    n_corr: int = 2000,
    n_ood: int = 3000,
    pgd_steps: int = 10,
    parallel: bool = True,
    max_cores: int | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train/load all 10 CIFAR-100 checkpoints and run full OOD + calibration + corruption + adversarial + transfer evals."""
    keys = [s.key for s in ROB_METHOD_SPECS] if method_keys is None else list(method_keys)
    run_cfg = {
        "channels": list(channels),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "gradpen_lambda": float(gradpen_lambda),
        "seed": int(seed),
        "data_seed": int(data_seed),
        "n_adv": int(n_adv),
        "n_corr": int(n_corr),
        "n_ood": int(n_ood),
        "pgd_steps": int(pgd_steps),
        "version": 1,
    }
    sig = _rob_config_signature(run_cfg)
    c_root = (
        Path.home() / ".cache" / "diffgeom" / "robustness" / sig
        if cache_dir is None
        else Path(cache_dir) / sig
    )
    ckpt_dir = c_root / "checkpoints"
    ood_dir = c_root / "ood"
    rob_dir = c_root / "robust"
    adv_dir = c_root / "adv_examples"
    for d in (ckpt_dir, ood_dir, rob_dir, adv_dir):
        d.mkdir(parents=True, exist_ok=True)
    cfg_path = c_root / "run_config.json"
    cfg_path.write_text(json.dumps(run_cfg, indent=1), encoding="utf-8")

    # Pre-download CIFAR-100, CIFAR-10, and SVHN once in orchestrator before spawning workers
    get_cifar100_dataset(n_train=None, n_test=None, seed=data_seed, dtype=torch.float32, return_meta=False)
    get_cifar10_test_dataset(n_test=n_ood, seed=data_seed)
    get_svhn_test_dataset(n_test=n_ood, seed=data_seed)

    pending = [
        (_ROB_TRAIN_COST.get(k, 3.0), k)
        for k in keys
        if not (
            use_cache
            and (ckpt_dir / f"{k}.pt").exists()
            and (ckpt_dir / f"{k}_train.json").exists()
            and (ood_dir / f"{k}_ood.json").exists()
            and (rob_dir / f"{k}_robust.json").exists()
            and (adv_dir / f"{k}_pgd4.pt").exists()
        )
    ]
    if verbose:
        print(
            f"CIFAR-100 OOD & Robustness Suite [{sig}]: {len(keys)} models "
            f"({epochs} ep, full 50k/10k) | cached={len(keys) - len(pending)}, to_run={len(pending)}",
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

        active: list[tuple[subprocess.Popen[str], str, int]] = []
        used_cores = 0
        done_cnt = len(keys) - len(pending)
        t_wall0 = time.perf_counter()
        queue = list(pending)

        if not parallel:
            for _, m_key in queue:
                _run_worker_inprocess(cfg_path, c_root, m_key, threads=min(8, core_budget))
                done_cnt += 1
        else:
            if verbose:
                print(f"  Scheduling {len(queue)} train+eval workers (LPT) | core_budget={core_budget}", flush=True)
            while queue or active:
                launched = True
                while launched and queue:
                    launched = False
                    for q_idx, (est_c, m_key) in enumerate(queue):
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
                            "diffgeom.robustness",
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
                        raise RuntimeError(f"Robustness worker failed for {m_key} (rc={rc}):\n{out_s}\n{err_s}")
                    done_cnt += 1
                    if verbose:
                        tm = json.loads((ckpt_dir / f"{m_key}_train.json").read_text(encoding="utf-8"))
                        om = json.loads((ood_dir / f"{m_key}_ood.json").read_text(encoding="utf-8"))
                        rm = json.loads((rob_dir / f"{m_key}_robust.json").read_text(encoding="utf-8"))
                        elap = (time.perf_counter() - t_wall0) / 60.0
                        print(
                            f"  [{done_cnt:2d}/{len(keys)} | {elap:5.1f}m] {m_key:<18s} (thr={req_thr}) -> "
                            f"Clean={tm['clean_top1']:5.2f}% | OOD_AUC={om['best_mean_ood_auroc']:.3f} ({om['best_detector']}) | "
                            f"mCA={rm['mca']:5.2f}% | PGD4={rm['linf_pgd'][3]:5.2f}%",
                            flush=True,
                        )
                active = still_active
                if not any_done and active:
                    time.sleep(0.5)

    # Assemble all results + compute 10x10 adversarial transfer matrix (fast ~20s, cached!)
    transfer_path = rob_dir / "transfer_matrix.json"
    if use_cache and transfer_path.exists():
        transfer_data = json.loads(transfer_path.read_text(encoding="utf-8"))
    else:
        if verbose:
            print("Computing 10 x 10 black-box adversarial transfer matrix (eps=4/255 PGD-10)...", flush=True)
        X_tr_all, _, _, _, _ = get_cifar100_dataset(n_train=None, n_test=None, seed=data_seed, dtype=torch.float32, return_meta=True)
        frame_2d = compute_canonical_2frame(X_tr_all) * math.sqrt(float(math.prod(X_tr_all.shape[1:])))
        protos = build_all_prototypes(n_classes=C_CLASSES_CIFAR100, dtype=torch.float32)
        del X_tr_all

        adv_bank = {k: torch.load(adv_dir / f"{k}_pgd4.pt", weights_only=True) for k in keys}
        t_mat = np.zeros((len(keys), len(keys)), dtype=np.float64)
        for ti, tgt_key in enumerate(keys):
            ck = torch.load(ckpt_dir / f"{tgt_key}.pt", weights_only=True)
            mdl = SimpleCifarCNN(out_dim=int(ck["out_dim"]), channels=tuple(ck["channels"]), seed=seed)
            mdl.load_state_dict(ck["state_dict"])
            mdl.eval()
            protos_tgt = {**protos, "bw_192": ck["protos_bw192"]} if "protos_bw192" in ck else protos
            for si, src_key in enumerate(keys):
                Xa = adv_bank[src_key]["X_adv"]
                ya = adv_bank[src_key]["y"]
                sc, _ = _batched_scores_and_aux(tgt_key, mdl, Xa, frame_2d, protos_tgt, C_CLASSES_CIFAR100)
                t_mat[si, ti] = float((sc.argmax(dim=-1) == ya).float().mean().item() * 100.0)
        transfer_data = {"keys": keys, "eps_pix": 4.0 / 255.0, "acc_matrix": t_mat.tolist()}
        tmp_t = transfer_path.with_suffix(".json.tmp")
        tmp_t.write_text(json.dumps(transfer_data, indent=1), encoding="utf-8")
        os.replace(tmp_t, transfer_path)

    return {
        "signature": sig,
        "config": run_cfg,
        "train": {k: json.loads((ckpt_dir / f"{k}_train.json").read_text(encoding="utf-8")) for k in keys},
        "ood": {k: json.loads((ood_dir / f"{k}_ood.json").read_text(encoding="utf-8")) for k in keys},
        "robust": {k: json.loads((rob_dir / f"{k}_robust.json").read_text(encoding="utf-8")) for k in keys},
        "transfer": transfer_data,
    }


def _run_worker_inprocess(cfg_path: Path, c_root: Path, method_key: str, threads: int = 4) -> None:
    torch.set_num_threads(max(1, int(threads)))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    X_tr, y_tr, X_te, y_te, meta = get_cifar100_dataset(
        n_train=None, n_test=None, seed=cfg["data_seed"], dtype=torch.float32, return_meta=True
    )
    n_classes = int(y_tr.max().item()) + 1
    frame_2d = compute_canonical_2frame(X_tr) * math.sqrt(float(math.prod(X_tr.shape[1:])))
    protos = build_all_prototypes(n_classes=n_classes, dtype=torch.float32)

    ckpt_path = c_root / "checkpoints" / f"{method_key}.pt"
    meta_path = c_root / "checkpoints" / f"{method_key}_train.json"
    if not (ckpt_path.exists() and meta_path.exists()):
        train_single_robustness_checkpoint(
            method_key=method_key,
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            fine_to_coarse=meta["fine_to_coarse"],
            ckpt_path=ckpt_path,
            meta_path=meta_path,
            channels=tuple(cfg["channels"]),
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            gradpen_lambda=cfg["gradpen_lambda"],
            seed=cfg["seed"],
        )

    ck = torch.load(ckpt_path, weights_only=True)
    model = SimpleCifarCNN(out_dim=int(ck["out_dim"]), channels=tuple(ck["channels"]), seed=cfg["seed"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    ood_path = c_root / "ood" / f"{method_key}_ood.json"
    if not ood_path.exists():
        n_ood = int(cfg["n_ood"])
        ood_sets = {
            "cifar10": get_cifar10_test_dataset(n_test=n_ood, seed=cfg["data_seed"]),
            "svhn": get_svhn_test_dataset(n_test=n_ood, seed=cfg["data_seed"]),
            **build_synthetic_ood_sets(X_te, n_per_set=min(2000, n_ood), seed=cfg["data_seed"]),
        }
        ood_res = evaluate_checkpoint_ood_and_calibration(
            method_key=method_key,
            model=model,
            X_train=X_tr,
            y_train=y_tr,
            X_id_test=X_te,
            y_id_test=y_te,
            ood_sets=ood_sets,
            frame_2d=frame_2d,
            protos=protos,
            seed=cfg["data_seed"],
        )
        tmp_o = ood_path.with_suffix(".json.tmp")
        tmp_o.write_text(json.dumps(ood_res, indent=1), encoding="utf-8")
        os.replace(tmp_o, ood_path)

    rob_path = c_root / "robust" / f"{method_key}_robust.json"
    adv_path = c_root / "adv_examples" / f"{method_key}_pgd4.pt"
    if not (rob_path.exists() and adv_path.exists()):
        rob_res = evaluate_checkpoint_corruptions_and_adversarial(
            method_key=method_key,
            model=model,
            X_test=X_te,
            y_test=y_te,
            frame_2d=frame_2d,
            protos=protos,
            n_adv=cfg["n_adv"],
            n_corr=cfg["n_corr"],
            pgd_steps=cfg["pgd_steps"],
            seed=cfg["data_seed"],
            adv_save_path=adv_path,
        )
        tmp_r = rob_path.with_suffix(".json.tmp")
        tmp_r.write_text(json.dumps(rob_res, indent=1), encoding="utf-8")
        os.replace(tmp_r, rob_path)


def _worker_cli() -> None:
    parser = argparse.ArgumentParser(description="Single-model CIFAR-100 OOD & robustness train+eval worker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    _run_worker_inprocess(args.config, args.cache_root, args.method, threads=args.threads)


def rob_method_specs_as_dicts() -> list[dict[str, Any]]:
    """Export ROB_METHOD_SPECS as plain dictionaries."""
    return [asdict(s) for s in ROB_METHOD_SPECS]


if __name__ == "__main__":
    _worker_cli()
