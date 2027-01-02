"""Multimodal dataset loaders, compact caching, domain-native corruptions, and OOD builders.

Supports four diverse non-vision benchmarks mirroring the CIFAR-100 Notebooks 13-18 protocol:
  1. ``tabular_dionis``        — OpenML Dionis (100 balanced ID classes, D=60, + unseen classes Near-OOD/Transfer)
  2. ``tabular_helena``        — OpenML Helena (100 long-tail imbalanced classes, D=27, + Dionis-27 Far-OOD)
  3. ``timeseries_wisdm_usc``  — UCI WISDM v2 Smartwatch 6-axis IMU (18 activities, subject-disjoint) + Phone & USCActivity
  4. ``timeseries_satellite``  — MONSTER Sentinel-2 S2Agri (20 balanced crops, 10x24) + rare crops Near-OOD & Tiselac Transfer
"""

from __future__ import annotations

import io
import math
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

RAW_CACHE_DIR = Path.home() / ".cache" / "diffgeom" / "raw"
PREP_CACHE_DIR = Path.home() / ".cache" / "diffgeom" / "prepared"


@dataclass(frozen=True)
class DatasetSuiteSpec:
    """High-level configuration for a multimodal benchmark dataset."""

    key: str
    folder: str
    title: str
    modality: str  # "tabular" | "timeseries"
    arch: str      # "tabular_resnet_plr" | "ts_1dcnn" | "ts_patchtst"
    arch_label: str
    n_classes: int
    n_cl_tasks: int
    n_novel_classes: int
    imbalanced: bool
    ablation_points: tuple[int, ...]  # per-class counts (balanced) or total percentages (imbalanced)
    ablation_is_pct: bool
    epochs: int
    cl_epochs_per_task: int
    batch_size: int
    lr: float


DATASET_SPECS: dict[str, DatasetSuiteSpec] = {
    "tabular_dionis": DatasetSuiteSpec(
        key="tabular_dionis",
        folder="tabular-dionis",
        title="Tabular Dionis (100 Balanced Classes, D=60)",
        modality="tabular",
        arch="tabular_resnet_plr",
        arch_label="TabularResNet + PLR",
        n_classes=100,
        n_cl_tasks=5,
        n_novel_classes=20,
        imbalanced=False,
        ablation_points=(2, 5, 10, 25, 50, 100, 300),
        ablation_is_pct=False,
        epochs=25,
        cl_epochs_per_task=15,
        batch_size=256,
        lr=2e-3,
    ),
    "tabular_helena": DatasetSuiteSpec(
        key="tabular_helena",
        folder="tabular-helena",
        title="Tabular Helena (100 Imbalanced Classes, D=27)",
        modality="tabular",
        arch="tabular_resnet_plr",
        arch_label="TabularResNet + PLR",
        n_classes=100,
        n_cl_tasks=5,
        n_novel_classes=20,
        imbalanced=True,
        ablation_points=(2, 5, 10, 25, 50, 100),  # stratified % of training set
        ablation_is_pct=True,
        epochs=25,
        cl_epochs_per_task=15,
        batch_size=256,
        lr=2e-3,
    ),
    "timeseries_wisdm_usc": DatasetSuiteSpec(
        key="timeseries_wisdm_usc",
        folder="timeseries-wisdm-usc",
        title="Time-Series WISDM Smartwatch IMU (18 Activities, 6×100) + Phone & USCActivity",
        modality="timeseries",
        arch="ts_1dcnn",
        arch_label="Dilated 1D-ResNet (GroupNorm+GELU)",
        n_classes=18,
        n_cl_tasks=6,
        n_novel_classes=6,
        imbalanced=False,
        ablation_points=(5, 15, 50, 150, 400, 800, 1200),
        ablation_is_pct=False,
        epochs=25,
        cl_epochs_per_task=15,
        batch_size=256,
        lr=2.5e-3,
    ),
    "timeseries_satellite": DatasetSuiteSpec(
        key="timeseries_satellite",
        folder="timeseries-satellite",
        title="Satellite Multi-Spectral Time Series: Sentinel-2 S2Agri (20 Crops, 10×24) + Tiselac",
        modality="timeseries",
        arch="ts_patchtst",
        arch_label="PatchTST-Lite (Smooth Pre-LN Transformer)",
        n_classes=20,
        n_cl_tasks=5,
        n_novel_classes=5,
        imbalanced=False,
        ablation_points=(5, 15, 50, 150, 400, 800, 1250),
        ablation_is_pct=False,
        epochs=25,
        cl_epochs_per_task=15,
        batch_size=256,
        lr=2e-3,
    ),
    "imagery_organamnist": DatasetSuiteSpec(
        key="imagery_organamnist",
        folder="imagery-organamnist",
        title="Biomedical CT Imagery: MedMNIST+ OrganAMNIST (11 Organs, 1×28×28) + Coronal/Sagittal",
        modality="imagery",
        arch="image_2dcnn",
        arch_label="Smooth 3-Stage 2D-CNN (GroupNorm+GELU)",
        n_classes=11,
        n_cl_tasks=5,
        n_novel_classes=5,
        imbalanced=True,
        ablation_points=(2, 5, 10, 25, 50, 100),
        ablation_is_pct=True,
        epochs=18,
        cl_epochs_per_task=10,
        batch_size=256,
        lr=2.5e-3,
    ),
    "timeseries_insectsound": DatasetSuiteSpec(
        key="timeseries_insectsound",
        folder="timeseries-insectsound",
        title="Bioacoustic Time Series: MONSTER InsectSound (10 Species, 1×600) + AudioMNIST",
        modality="timeseries",
        arch="ts_1dcnn_long",
        arch_label="Strided Dilated 1D-ResNet (GroupNorm+GELU)",
        n_classes=10,
        n_cl_tasks=5,
        n_novel_classes=5,
        imbalanced=False,
        ablation_points=(5, 15, 50, 150, 400, 1000),
        ablation_is_pct=False,
        epochs=18,
        cl_epochs_per_task=10,
        batch_size=256,
        lr=2.5e-3,
    ),
    "tabular_gas_drift": DatasetSuiteSpec(
        key="tabular_gas_drift",
        folder="tabular-gas-drift",
        title="Tabular Chemical Sensors: UCI Gas Sensor Array Drift (6 Gases, D=128, 36-Month Aging)",
        modality="tabular",
        arch="tabular_resnet_plr",
        arch_label="TabularResNet + PLR",
        n_classes=6,
        n_cl_tasks=3,
        n_novel_classes=3,
        imbalanced=True,
        ablation_points=(2, 5, 10, 25, 50, 100),
        ablation_is_pct=True,
        epochs=25,
        cl_epochs_per_task=15,
        batch_size=256,
        lr=2e-3,
    ),
    "imagery_bloodmnist": DatasetSuiteSpec(
        key="imagery_bloodmnist",
        folder="imagery-bloodmnist",
        title="RGB Optical Microscopy: MedMNIST+ BloodMNIST (8 Blood Cell Types, 3×28×28) + Stain-Shift & DermaMNIST",
        modality="imagery",
        arch="image_2dcnn",
        arch_label="Smooth 3-Stage 2D-CNN (GroupNorm+GELU)",
        n_classes=8,
        n_cl_tasks=4,
        n_novel_classes=4,
        imbalanced=True,
        ablation_points=(2, 5, 10, 25, 50, 100),
        ablation_is_pct=True,
        epochs=18,
        cl_epochs_per_task=10,
        batch_size=256,
        lr=2.5e-3,
    ),
    "imagery_eurosat": DatasetSuiteSpec(
        key="imagery_eurosat",
        folder="imagery-eurosat",
        title="Earth Observation RGB Imagery: Sentinel-2 EuroSAT (10 Land-Use Classes, 3×32×32) + Atmospheric Haze",
        modality="imagery",
        arch="image_2dcnn",
        arch_label="Smooth 3-Stage 2D-CNN (GroupNorm+GELU)",
        n_classes=10,
        n_cl_tasks=5,
        n_novel_classes=5,
        imbalanced=False,
        ablation_points=(5, 15, 50, 150, 400, 1000),
        ablation_is_pct=False,
        epochs=18,
        cl_epochs_per_task=10,
        batch_size=256,
        lr=2.5e-3,
    ),
    "imagery_insectsound_spec": DatasetSuiteSpec(
        key="imagery_insectsound_spec",
        folder="imagery-insectsound-spec",
        title="Bioacoustic 2D Spectrograms: InsectSound STFT Log-Spectrum (10 Species, 1×28×28, Causal Flip Ablation)",
        modality="imagery",
        arch="image_2dcnn",
        arch_label="Smooth 3-Stage 2D-CNN (GroupNorm+GELU)",
        n_classes=10,
        n_cl_tasks=5,
        n_novel_classes=5,
        imbalanced=False,
        ablation_points=(5, 15, 50, 150, 400, 1000),
        ablation_is_pct=False,
        epochs=18,
        cl_epochs_per_task=10,
        batch_size=256,
        lr=2.5e-3,
    ),
}

TABULAR_CORRUPTIONS: tuple[str, ...] = (
    "gaussian_noise",
    "heavy_tail_noise",
    "impulse_spike",
    "quantize_round",
    "feature_mix_blur",
    "global_scale",
    "feature_shift",
    "power_warp",
    "channel_gain",
    "feature_dropout",
)

TABULAR_CORRUPTION_GROUPS: dict[str, str] = {
    "gaussian_noise": "Noise",
    "heavy_tail_noise": "Noise",
    "impulse_spike": "Noise",
    "quantize_round": "Resolution",
    "feature_mix_blur": "Resolution",
    "global_scale": "Calibration",
    "feature_shift": "Calibration",
    "power_warp": "Calibration",
    "channel_gain": "Calibration",
    "feature_dropout": "Missingness",
}

TS_CORRUPTIONS: tuple[str, ...] = (
    "gaussian_noise",
    "impulse_spike",
    "baseline_wander",
    "gaussian_smooth",
    "temporal_downsample",
    "amplitude_scale",
    "baseline_offset",
    "power_warp",
    "channel_gain",
    "segment_dropout",
)

TS_CORRUPTION_GROUPS: dict[str, str] = {
    "gaussian_noise": "Noise",
    "impulse_spike": "Noise",
    "baseline_wander": "Noise",
    "gaussian_smooth": "Blur",
    "temporal_downsample": "Blur",
    "amplitude_scale": "Sensor Drift",
    "baseline_offset": "Sensor Drift",
    "power_warp": "Sensor Drift",
    "channel_gain": "Sensor Drift",
    "segment_dropout": "Dropout",
}

IMAGE_CORRUPTIONS: tuple[str, ...] = (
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

IMAGE_CORRUPTION_GROUPS: dict[str, str] = {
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


def _ensure_download(fname: str, url: str) -> Path:
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = RAW_CACHE_DIR / fname
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "scikit-learn"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst)
    return dst


def _parse_numeric_arff_class_first(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast streaming parser for OpenML ARFF files where column 0 is integer-like class label and rest are numeric."""
    rows_x: list[list[float]] = []
    rows_y: list[int] = []
    in_data = False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                if s.lower() == "@data":
                    in_data = True
                continue
            parts = s.split(",")
            lbl = parts[0].strip().strip("'\"")
            rows_y.append(int(float(lbl)))
            rows_x.append([float(v) for v in parts[1:]])
    X = np.asarray(rows_x, dtype=np.float32)
    y = np.asarray(rows_y, dtype=np.int64)
    # Remap sorted unique labels -> 0..C-1
    uniq = np.unique(y)
    remap = {int(v): i for i, v in enumerate(uniq)}
    y_mapped = np.array([remap[int(v)] for v in y], dtype=np.int64)
    return X, y_mapped


def _standardize_tabular(
    X_train: np.ndarray,
    *others: np.ndarray,
    clip_val: float = 10.0,
) -> tuple[np.ndarray, ...]:
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    out = [np.clip((X_train - mu) / sd, -clip_val, clip_val).astype(np.float32)]
    for arr in others:
        out.append(np.clip((arr - mu) / sd, -clip_val, clip_val).astype(np.float32))
    return tuple(out)


def _standardize_timeseries(
    X_train: np.ndarray,
    *others: np.ndarray,
    clip_val: float = 10.0,
) -> tuple[np.ndarray, ...]:
    # Per-channel mean/std across (N, T)
    mu = X_train.mean(axis=(0, 2), keepdims=True)
    sd = X_train.std(axis=(0, 2), keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    out = [np.clip((X_train - mu) / sd, -clip_val, clip_val).astype(np.float32)]
    for arr in others:
        out.append(np.clip((arr - mu) / sd, -clip_val, clip_val).astype(np.float32))
    return tuple(out)


def _make_centroid_superclasses(X_train: np.ndarray, y_train: np.ndarray, n_classes: int, n_groups: int = 20) -> np.ndarray:
    """Cluster class centroids deterministically into semantic supergroups for realistic asymmetric label noise."""
    from sklearn.cluster import KMeans

    flat = X_train.reshape(X_train.shape[0], -1)
    cents = np.zeros((n_classes, flat.shape[1]), dtype=np.float32)
    for c in range(n_classes):
        mc = y_train == c
        if mc.any():
            cents[c] = flat[mc].mean(axis=0)
    k = min(n_groups, max(2, n_classes // 4))
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    return km.fit_predict(cents).astype(np.int64)


def load_tabular_dionis(seed: int = 42) -> dict[str, Any]:
    """Load/prepare compact cached Dionis 100-class balanced tabular benchmark + unseen-class Near-OOD & Transfer."""
    PREP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PREP_CACHE_DIR / f"tabular_dionis_s{seed}_v1.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    arff_p = _ensure_download("dionis.arff", "https://openml.org/data/v1/download/19335690/dionis.arff")
    X_all, y_all = _parse_numeric_arff_class_first(arff_p)
    rng = np.random.RandomState(seed)

    # Select first 100 classes for ID (300 train + 100 test per class = 30k / 10k)
    # Classes 100..119 (20 unseen classes) -> Near-OOD & Target Transfer A; 120..129 (10 unseen) -> Target Transfer B
    tr_idx, te_idx = [], []
    for c in range(100):
        ic = np.flatnonzero(y_all == c)
        rng.shuffle(ic)
        tr_idx.append(ic[:300])
        te_idx.append(ic[300:400])
    tr_i = np.concatenate(tr_idx)
    te_i = np.concatenate(te_idx)
    rng.shuffle(tr_i)
    rng.shuffle(te_i)

    # Unseen classes 100..119 (200 per class -> 4,000 total: 2k tr / 2k te for transfer; 3k for Near-OOD)
    unseen_a_tr, unseen_a_te = [], []
    for c in range(100, 120):
        ic = np.flatnonzero(y_all == c)
        rng.shuffle(ic)
        unseen_a_tr.append(ic[:100])
        unseen_a_te.append(ic[100:250])
    ua_tr = np.concatenate(unseen_a_tr)
    ua_te = np.concatenate(unseen_a_te)
    rng.shuffle(ua_tr)
    rng.shuffle(ua_te)

    # Unseen classes 120..129 (10 classes -> 2k tr / 3k te)
    unseen_b_tr, unseen_b_te = [], []
    for c in range(120, 130):
        ic = np.flatnonzero(y_all == c)
        rng.shuffle(ic)
        unseen_b_tr.append(ic[:200])
        unseen_b_te.append(ic[200:500])
    ub_tr = np.concatenate(unseen_b_tr)
    ub_te = np.concatenate(unseen_b_te)
    rng.shuffle(ub_tr)
    rng.shuffle(ub_te)

    X_tr, X_te, X_ua_tr, X_ua_te, X_ub_tr, X_ub_te = _standardize_tabular(
        X_all[tr_i], X_all[te_i], X_all[ua_tr], X_all[ua_te], X_all[ub_tr], X_all[ub_te]
    )
    y_tr = y_all[tr_i]
    y_te = y_all[te_i]
    f2c = _make_centroid_superclasses(X_tr, y_tr, n_classes=100, n_groups=20)

    bundle = {
        "X_train": torch.tensor(X_tr, dtype=torch.float32),
        "y_train": torch.tensor(y_tr, dtype=torch.long),
        "X_test": torch.tensor(X_te, dtype=torch.float32),
        "y_test": torch.tensor(y_te, dtype=torch.long),
        "fine_to_coarse": torch.tensor(f2c, dtype=torch.long),
        "ood_real": {
            "unseen_dionis_20": torch.tensor(X_ua_te[:3000], dtype=torch.float32),
            "unseen_dionis_10": torch.tensor(X_ub_te[:3000], dtype=torch.float32),
        },
        "transfer": {
            "dionis_unseen20": (
                torch.tensor(X_ua_tr, dtype=torch.float32),
                torch.tensor(y_all[ua_tr] - 100, dtype=torch.long),
                torch.tensor(X_ua_te, dtype=torch.float32),
                torch.tensor(y_all[ua_te] - 100, dtype=torch.long),
            ),
            "dionis_unseen10": (
                torch.tensor(X_ub_tr, dtype=torch.float32),
                torch.tensor(y_all[ub_tr] - 120, dtype=torch.long),
                torch.tensor(X_ub_te, dtype=torch.float32),
                torch.tensor(y_all[ub_te] - 120, dtype=torch.long),
            ),
        },
    }
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_tabular_helena(seed: int = 42) -> dict[str, Any]:
    """Load/prepare compact cached Helena 100-class long-tail tabular benchmark + Dionis-27 Far-OOD & Transfer."""
    PREP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PREP_CACHE_DIR / f"tabular_helena_s{seed}_v1.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    arff_p = _ensure_download("helena.arff", "https://openml.org/data/v1/download/19335692/helena.arff")
    X_all, y_all = _parse_numeric_arff_class_first(arff_p)
    rng = np.random.RandomState(seed)

    # Stratified split: preserve exact long-tail proportions (~32k train / 10k test)
    tr_idx, te_idx = [], []
    for c in range(100):
        ic = np.flatnonzero(y_all == c)
        rng.shuffle(ic)
        n_te = max(20, round(0.20 * len(ic)))
        n_tr = min(len(ic) - n_te, max(60, round(0.55 * len(ic))))
        te_idx.append(ic[:n_te])
        tr_idx.append(ic[n_te : n_te + n_tr])
    tr_i = np.concatenate(tr_idx)
    te_i = np.concatenate(te_idx)
    rng.shuffle(tr_i)
    rng.shuffle(te_i)

    X_tr, X_te = _standardize_tabular(X_all[tr_i], X_all[te_i])
    y_tr = y_all[tr_i]
    y_te = y_all[te_i]
    f2c = _make_centroid_superclasses(X_tr, y_tr, n_classes=100, n_groups=20)

    # Real cross-dataset Far-OOD & Transfer companion: Dionis first 27 standardized continuous features (10 classes)
    dionis_b = load_tabular_dionis(seed=seed)
    X_d_tr, y_d_tr, X_d_te, y_d_te = dionis_b["transfer"]["dionis_unseen10"]
    X_d27_tr = X_d_tr[:, :27].clone()
    X_d27_te = X_d_te[:, :27].clone()

    # Controlled off-manifold Near-OOD: convex interpolations between distant classes
    rng_m = np.random.RandomState(seed + 19)
    n_mix = min(3000, len(X_te))
    i1 = rng_m.choice(len(X_te), size=n_mix, replace=False)
    i2 = rng_m.choice(len(X_te), size=n_mix, replace=False)
    X_mix = 0.5 * X_te[i1] + 0.5 * X_te[i2]

    bundle = {
        "X_train": torch.tensor(X_tr, dtype=torch.float32),
        "y_train": torch.tensor(y_tr, dtype=torch.long),
        "X_test": torch.tensor(X_te, dtype=torch.float32),
        "y_test": torch.tensor(y_te, dtype=torch.long),
        "fine_to_coarse": torch.tensor(f2c, dtype=torch.long),
        "ood_real": {
            "off_manifold_mix": torch.tensor(X_mix, dtype=torch.float32),
            "dionis_27_far": X_d27_te[:3000],
        },
        "transfer": {
            "dionis27_10cls": (X_d27_tr, y_d_tr, X_d27_te, y_d_te),
        },
    }
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def _parse_wisdm_device_windows(
    z_in: zipfile.ZipFile,
    device_name: str,
    win_len: int = 100,
    step: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse WISDM v2 raw accel+gyro streams for 'watch' or 'phone' into synchronized (N, 6, 100) windows."""
    act_codes = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "O", "P", "Q", "R", "S"]
    act_map = {a: i for i, a in enumerate(act_codes)}

    accel_files = sorted(n for n in z_in.namelist() if f"/raw/{device_name}/accel/" in n and n.endswith(".txt"))
    gyro_files = sorted(n for n in z_in.namelist() if f"/raw/{device_name}/gyro/" in n and n.endswith(".txt"))
    gyro_by_subj = {Path(g).stem.split("_")[1]: g for g in gyro_files}

    def _read_by_act(member: str) -> dict[str, np.ndarray]:
        per_act: dict[str, list[tuple[float, float, float]]] = {}
        raw_txt = z_in.read(member).decode("utf-8", errors="ignore")
        for line in raw_txt.splitlines():
            s = line.strip().rstrip(";")
            if not s:
                continue
            parts = s.split(",")
            if len(parts) < 6:
                continue
            act = parts[1].strip()
            if act not in act_map:
                continue
            try:
                per_act.setdefault(act, []).append((float(parts[3]), float(parts[4]), float(parts[5])))
            except ValueError:
                continue
        return {k: np.asarray(v, dtype=np.float32) for k, v in per_act.items() if len(v) >= win_len}

    xs, ys, subjs = [], [], []
    for af in accel_files:
        sid = Path(af).stem.split("_")[1]
        if sid not in gyro_by_subj:
            continue
        a_dict = _read_by_act(af)
        g_dict = _read_by_act(gyro_by_subj[sid])
        sid_int = int(sid)
        for act, a_arr in a_dict.items():
            if act not in g_dict:
                continue
            g_arr = g_dict[act]
            n_min = min(len(a_arr), len(g_arr))
            if n_min < win_len:
                continue
            comb = np.concatenate([a_arr[:n_min], g_arr[:n_min]], axis=1)  # (T, 6)
            for start in range(0, n_min - win_len + 1, step):
                seg = comb[start : start + win_len].T  # (6, 100)
                if np.isfinite(seg).all():
                    xs.append(seg)
                    ys.append(act_map[act])
                    subjs.append(sid_int)
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), np.asarray(subjs, dtype=np.int64)


def load_timeseries_wisdm_usc(seed: int = 42) -> dict[str, Any]:
    """Load/prepare subject-disjoint WISDM Smartwatch 6x100 (18 activities) + WISDM Phone & MONSTER USCActivity."""
    PREP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PREP_CACHE_DIR / f"timeseries_wisdm_usc_s{seed}_v1.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    wisdm_zip = _ensure_download(
        "wisdm_507.zip",
        "https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip",
    )
    usc_x_p = _ensure_download(
        "USCActivity_X.npy",
        "https://huggingface.co/datasets/monster-monash/USCActivity/resolve/main/USCActivity_X.npy",
    )
    usc_y_p = _ensure_download(
        "USCActivity_y.npy",
        "https://huggingface.co/datasets/monster-monash/USCActivity/resolve/main/USCActivity_y.npy",
    )

    with zipfile.ZipFile(wisdm_zip) as z_out:
        inner_bytes = z_out.read("wisdm-dataset.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as z_in:
        Xw, yw, sw = _parse_wisdm_device_windows(z_in, "watch", win_len=100, step=50)
        Xp, yp, sp = _parse_wisdm_device_windows(z_in, "phone", win_len=100, step=100)

    # Strict subject-disjoint train/test split on WISDM Smartwatch (41 train subjects / 10 unseen test subjects)
    uniq_s = np.unique(sw)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq_s)
    n_te_s = max(8, len(uniq_s) // 5)
    te_subjs = set(uniq_s[:n_te_s].tolist())
    te_mask = np.array([int(s) in te_subjs for s in sw], dtype=bool)
    tr_mask = ~te_mask

    # Balance Smartwatch train/test cleanly (cap up to 1,200/cls train, 300/cls test if larger)
    tr_idx, te_idx = [], []
    for c in range(18):
        ic_tr = np.flatnonzero(tr_mask & (yw == c))
        ic_te = np.flatnonzero(te_mask & (yw == c))
        rng.shuffle(ic_tr)
        rng.shuffle(ic_te)
        tr_idx.append(ic_tr[:1200])
        te_idx.append(ic_te[:300])
    tr_i = np.concatenate(tr_idx)
    te_i = np.concatenate(te_idx)
    rng.shuffle(tr_i)
    rng.shuffle(te_i)

    # WISDM Smartphone companion (subject-disjoint 2k train / 3k test for cross-device transfer + 3k Near-OOD)
    p_te_mask = np.array([int(s) in te_subjs for s in sp], dtype=bool)
    p_tr_i = np.flatnonzero(~p_te_mask)
    p_te_i = np.flatnonzero(p_te_mask)
    rng.shuffle(p_tr_i)
    rng.shuffle(p_te_i)
    p_tr_i = p_tr_i[:2500]
    p_te_i = p_te_i[:3000]

    # MONSTER USCActivity companion (6x100, 12 classes: balanced 2,400 train / 3,000 test)
    X_usc = np.load(usc_x_p).astype(np.float32)
    y_usc = np.load(usc_y_p).astype(np.int64)
    u_tr_parts, u_te_parts = [], []
    for c in range(12):
        ic = np.flatnonzero(y_usc == c)
        rng.shuffle(ic)
        u_tr_parts.append(ic[:200])
        u_te_parts.append(ic[200:450])
    u_tr_i = np.concatenate(u_tr_parts)
    u_te_i = np.concatenate(u_te_parts)
    rng.shuffle(u_tr_i)
    rng.shuffle(u_te_i)

    # Standardize ALL streams with Smartwatch training channel stats (zero OOD normalization shortcut!)
    X_tr, X_te, X_ph_tr, X_ph_te, X_usc_tr, X_usc_te = _standardize_timeseries(
        Xw[tr_i], Xw[te_i], Xp[p_tr_i], Xp[p_te_i], X_usc[u_tr_i], X_usc[u_te_i]
    )

    # Semantic activity supergroups for realistic asymmetric label noise & supergroup-disjoint few-shot:
    # 0=Locomotion (A,B,C), 1=Static/Desk (D,E,F,P), 2=Eating/Drinking (H,I,J,K,L), 3=Sports/ActiveHand (G,M,O,Q,R,S)
    f2c = np.array([0, 0, 0, 1, 1, 1, 3, 2, 2, 2, 2, 2, 3, 3, 1, 3, 3, 3], dtype=np.int64)

    bundle = {
        "X_train": torch.tensor(X_tr, dtype=torch.float32),
        "y_train": torch.tensor(yw[tr_i], dtype=torch.long),
        "X_test": torch.tensor(X_te, dtype=torch.float32),
        "y_test": torch.tensor(yw[te_i], dtype=torch.long),
        "fine_to_coarse": torch.tensor(f2c, dtype=torch.long),
        "ood_real": {
            "wisdm_phone_device": torch.tensor(X_ph_te[:3000], dtype=torch.float32),
            "usc_activity_far": torch.tensor(X_usc_te[:3000], dtype=torch.float32),
        },
        "transfer": {
            "wisdm_phone_18cls": (
                torch.tensor(X_ph_tr, dtype=torch.float32),
                torch.tensor(yp[p_tr_i], dtype=torch.long),
                torch.tensor(X_ph_te, dtype=torch.float32),
                torch.tensor(yp[p_te_i], dtype=torch.long),
            ),
            "usc_activity_12cls": (
                torch.tensor(X_usc_tr, dtype=torch.float32),
                torch.tensor(y_usc[u_tr_i], dtype=torch.long),
                torch.tensor(X_usc_te, dtype=torch.float32),
                torch.tensor(y_usc[u_te_i], dtype=torch.long),
            ),
        },
    }
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_timeseries_satellite(seed: int = 42) -> dict[str, Any]:
    """Load/prepare Sentinel-2 S2Agri (20 balanced crops, 10x24) + unseen rare crops Near-OOD & Tiselac Transfer."""
    PREP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PREP_CACHE_DIR / f"timeseries_satellite_s{seed}_v1.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    s2_x_p = _ensure_download(
        "S2Agri_X.npy",
        "https://huggingface.co/datasets/monster-monash/S2Agri-10pc-34/resolve/main/S2Agri-10pc-34_X.npy",
    )
    s2_y_p = _ensure_download(
        "S2Agri_y.npy",
        "https://huggingface.co/datasets/monster-monash/S2Agri-10pc-34/resolve/main/S2Agri-10pc-34_y.npy",
    )
    ti_x_p = _ensure_download(
        "Tiselac_X.npy",
        "https://huggingface.co/datasets/monster-monash/Tiselac/resolve/main/Tiselac_X.npy",
    )
    ti_y_p = _ensure_download(
        "Tiselac_y.npy",
        "https://huggingface.co/datasets/monster-monash/Tiselac/resolve/main/Tiselac_y.npy",
    )

    sx = np.load(s2_x_p, mmap_mode="r")
    sy = np.load(s2_y_p)
    u, cnt = np.unique(sy, return_counts=True)
    order = np.argsort(-cnt)
    id_classes = [int(u[i]) for i in order[:20]]    # all 20 have >= 2,518 samples!
    ood_classes = [int(u[i]) for i in order[20:]]   # 9 unseen rare crop classes -> real Near-OOD!

    rng = np.random.RandomState(seed)
    tr_parts, te_parts = [], []
    y_tr_list, y_te_list = [], []
    for new_c, orig_c in enumerate(id_classes):
        ic = np.flatnonzero(sy == orig_c)
        rng.shuffle(ic)
        tr_parts.append(np.asarray(sx[ic[:1250]], dtype=np.float32))
        te_parts.append(np.asarray(sx[ic[1250:1500]], dtype=np.float32))
        y_tr_list.append(np.full(1250, new_c, dtype=np.int64))
        y_te_list.append(np.full(250, new_c, dtype=np.int64))

    X_tr_raw = np.concatenate(tr_parts, axis=0)
    y_tr = np.concatenate(y_tr_list, axis=0)
    X_te_raw = np.concatenate(te_parts, axis=0)
    y_te = np.concatenate(y_te_list, axis=0)
    p_tr = rng.permutation(len(y_tr))
    p_te = rng.permutation(len(y_te))
    X_tr_raw, y_tr = X_tr_raw[p_tr], y_tr[p_tr]
    X_te_raw, y_te = X_te_raw[p_te], y_te[p_te]

    # Unseen rare crop classes (Near-OOD)
    ood_idx = np.flatnonzero(np.isin(sy, ood_classes))
    rng.shuffle(ood_idx)
    X_rare_raw = np.asarray(sx[ood_idx[:3000]], dtype=np.float32)

    # Tiselac (10 bands x 23 -> linearly resampled to 24 dates, 9 land-cover classes)
    tx_raw = np.load(ti_x_p).astype(np.float32)
    ty_all = np.load(ti_y_p).astype(np.int64)
    # Remap Tiselac labels to 0..8
    u_ti = np.unique(ty_all)
    ti_map = {int(v): i for i, v in enumerate(u_ti)}
    ty_all = np.array([ti_map[int(v)] for v in ty_all], dtype=np.int64)
    t_tr_idx, t_te_idx = [], []
    for c in range(len(u_ti)):
        ic = np.flatnonzero(ty_all == c)
        rng.shuffle(ic)
        t_tr_idx.append(ic[:250])
        t_te_idx.append(ic[250:550])
    t_tr_i = np.concatenate(t_tr_idx)
    t_te_i = np.concatenate(t_te_idx)
    rng.shuffle(t_tr_i)
    rng.shuffle(t_te_i)

    def _resample_23_to_24(arr: np.ndarray) -> np.ndarray:
        t = torch.tensor(arr, dtype=torch.float32)
        return F.interpolate(t, size=24, mode="linear", align_corners=True).numpy()

    X_ti_tr_raw = _resample_23_to_24(tx_raw[t_tr_i])
    X_ti_te_raw = _resample_23_to_24(tx_raw[t_te_i])

    # Log1p compression for positive optical reflectance + per-band z-scoring
    X_tr_log = np.log1p(np.maximum(X_tr_raw, 0.0))
    X_te_log = np.log1p(np.maximum(X_te_raw, 0.0))
    X_rare_log = np.log1p(np.maximum(X_rare_raw, 0.0))
    # Tiselac contains NDVI/band indices including negatives -> signed log1p
    X_ti_tr_log = np.sign(X_ti_tr_raw) * np.log1p(np.abs(X_ti_tr_raw))
    X_ti_te_log = np.sign(X_ti_te_raw) * np.log1p(np.abs(X_ti_te_raw))

    X_tr, X_te, X_rare = _standardize_timeseries(X_tr_log, X_te_log, X_rare_log)
    # For cross-sensor Tiselac: standardize with own stats for Transfer (and S2 stats for OOD? Wait: S2 vs Tiselac
    # have different sensor units, so normalize Tiselac per-band to zero-mean/unit-std so OOD tests temporal-spectral
    # dynamics rather than trivial DC unit offset!)
    X_ti_tr, X_ti_te = _standardize_timeseries(X_ti_tr_log, X_ti_te_log)

    f2c = _make_centroid_superclasses(X_tr, y_tr, n_classes=20, n_groups=5)

    bundle = {
        "X_train": torch.tensor(X_tr, dtype=torch.float32),
        "y_train": torch.tensor(y_tr, dtype=torch.long),
        "X_test": torch.tensor(X_te, dtype=torch.float32),
        "y_test": torch.tensor(y_te, dtype=torch.long),
        "fine_to_coarse": torch.tensor(f2c, dtype=torch.long),
        "ood_real": {
            "s2agri_unseen_crops": torch.tensor(X_rare, dtype=torch.float32),
            "tiselac_landsat_far": torch.tensor(X_ti_te[:3000], dtype=torch.float32),
        },
        "transfer": {
            "tiselac_9cls": (
                torch.tensor(X_ti_tr, dtype=torch.float32),
                torch.tensor(ty_all[t_tr_i], dtype=torch.long),
                torch.tensor(X_ti_te, dtype=torch.float32),
                torch.tensor(ty_all[t_te_i], dtype=torch.long),
            ),
        },
    }
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_imagery_organamnist(seed: int = 42) -> dict[str, Any]:
    """Load MedMNIST+ OrganAMNIST (Axial CT, 11 organs, 1x28x28) + Coronal/Sagittal views & PneumoniaMNIST Far-OOD."""
    cache_p = PREP_CACHE_DIR / f"imagery_organamnist_v2_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    base_url = "https://zenodo.org/records/10519652/files"
    paths = {}
    for fname in ("organamnist.npz", "organcmnist.npz", "organsmnist.npz", "pneumoniamnist.npz"):
        paths[fname] = _ensure_download(f"medmnist_{fname}", f"{base_url}/{fname}")

    def _load_med_npz(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = np.load(p)
        x_tr = d["train_images"].astype(np.float32) / 255.0
        y_tr = d["train_labels"].reshape(-1).astype(np.int64)
        x_te = d["test_images"].astype(np.float32) / 255.0
        y_te = d["test_labels"].reshape(-1).astype(np.int64)
        if x_tr.ndim == 3:
            x_tr = x_tr[:, None, :, :]
            x_te = x_te[:, None, :, :]
        return x_tr, y_tr, x_te, y_te

    xa_tr, ya_tr, xa_te, ya_te = _load_med_npz(paths["organamnist.npz"])
    xc_tr, yc_tr, xc_te, yc_te = _load_med_npz(paths["organcmnist.npz"])
    xs_tr, ys_tr, xs_te, ys_te = _load_med_npz(paths["organsmnist.npz"])
    xp_tr, _, xp_te, _ = _load_med_npz(paths["pneumoniamnist.npz"])

    rng = np.random.RandomState(seed)

    def _strat_cap(x_arr: np.ndarray, y_arr: np.ndarray, max_n: int, rng_s: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
        if len(y_arr) <= max_n:
            return x_arr, y_arr
        frac = float(max_n) / float(len(y_arr))
        picks = []
        for c in np.unique(y_arr):
            ic = np.flatnonzero(y_arr == c)
            rng_s.shuffle(ic)
            picks.append(ic[: max(1, round(len(ic) * frac))])
        idx = np.concatenate(picks)
        rng_s.shuffle(idx)
        return x_arr[idx], y_arr[idx]

    xa_tr, ya_tr = _strat_cap(xa_tr, ya_tr, 11000, rng)
    xa_te, ya_te = _strat_cap(xa_te, ya_te, 4000, rng)

    mean = float(xa_tr.mean())
    std = float(xa_tr.std()) + 1e-6

    def _norm(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mean) / std, -8.0, 8.0), dtype=torch.float32)

    xc_tr_s, yc_tr_s = _strat_cap(xc_tr, yc_tr, 3500, np.random.RandomState(seed + 1))
    xc_te_s, yc_te_s = _strat_cap(xc_te, yc_te, 2000, np.random.RandomState(seed + 2))
    xs_tr_s, ys_tr_s = _strat_cap(xs_tr, ys_tr, 3500, np.random.RandomState(seed + 3))
    xs_te_s, ys_te_s = _strat_cap(xs_te, ys_te, 2000, np.random.RandomState(seed + 4))

    xp_all = np.concatenate([xp_tr, xp_te], axis=0)
    rng_p = np.random.RandomState(seed + 5)
    xp_ood = xp_all[rng_p.choice(len(xp_all), size=min(2000, len(xp_all)), replace=False)]

    # Anatomically grouped fine->coarse supergroups:
    # 0:bladder, 1:femur-L, 2:femur-R, 3:heart, 4:kidney-L, 5:kidney-R, 6:liver, 7:lung-L, 8:lung-R, 9:pancreas, 10:spleen
    fine_to_coarse = torch.tensor([0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 0], dtype=torch.long)

    bundle = {
        "dataset_key": "imagery_organamnist",
        "X_train": _norm(xa_tr),
        "y_train": torch.tensor(ya_tr, dtype=torch.long),
        "X_test": _norm(xa_te),
        "y_test": torch.tensor(ya_te, dtype=torch.long),
        "fine_to_coarse": fine_to_coarse,
        "ood_real": {
            "organ_coronal": _norm(xc_te_s),
            "pneumonia_xray": _norm(xp_ood),
        },
        "transfer": {
            "OrganCMNIST (Coronal CT)": (
                _norm(xc_tr_s),
                torch.tensor(yc_tr_s, dtype=torch.long),
                _norm(xc_te_s),
                torch.tensor(yc_te_s, dtype=torch.long),
            ),
            "OrganSMNIST (Sagittal CT)": (
                _norm(xs_tr_s),
                torch.tensor(ys_tr_s, dtype=torch.long),
                _norm(xs_te_s),
                torch.tensor(ys_te_s, dtype=torch.long),
            ),
        },
        "meta": {
            "n_classes": 11,
            "input_shape": (1, 28, 28),
            "n_train": len(ya_tr),
            "n_test": len(ya_te),
            "source": "MedMNIST+ Zenodo 10519652 (OrganAMNIST + OrganC/OrganS + PneumoniaMNIST)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_timeseries_insectsound(seed: int = 42) -> dict[str, Any]:
    """Load MONSTER InsectSound (10 insect species, 1x600 bioacoustics) + pitch-shifted & AudioMNIST-DS transfer/OOD."""
    cache_p = PREP_CACHE_DIR / f"timeseries_insectsound_v2_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    x_in_p = _ensure_download(
        "monster_InsectSound_X.npy",
        "https://huggingface.co/datasets/monster-monash/InsectSound/resolve/main/InsectSound_X.npy",
    )
    y_in_p = _ensure_download(
        "monster_InsectSound_y.npy",
        "https://huggingface.co/datasets/monster-monash/InsectSound/resolve/main/InsectSound_y.npy",
    )
    x_au_p = _ensure_download(
        "monster_AudioMNIST-DS_X.npy",
        "https://huggingface.co/datasets/monster-monash/AudioMNIST-DS/resolve/main/AudioMNIST-DS_X.npy",
    )
    y_au_p = _ensure_download(
        "monster_AudioMNIST-DS_y.npy",
        "https://huggingface.co/datasets/monster-monash/AudioMNIST-DS/resolve/main/AudioMNIST-DS_y.npy",
    )

    X_in = np.load(x_in_p, mmap_mode="r")
    y_in = np.load(y_in_p).reshape(-1).astype(np.int64)
    n_tot = int(X_in.shape[0])
    seq_len = int(X_in.shape[-1])

    rng = np.random.RandomState(seed)
    tr_idx, te_idx, ps_tr_idx, ps_te_idx = [], [], [], []
    for c in range(10):
        ic = np.flatnonzero(y_in == c)
        rng.shuffle(ic)
        tr_idx.append(ic[:1000])
        te_idx.append(ic[1000:1400])
        ps_tr_idx.append(ic[1400:1700])
        ps_te_idx.append(ic[1700:1900])
    tr_idx_a = np.concatenate(tr_idx)
    te_idx_a = np.concatenate(te_idx)
    ps_tr_a = np.concatenate(ps_tr_idx)
    ps_te_a = np.concatenate(ps_te_idx)
    rng.shuffle(tr_idx_a)
    rng.shuffle(te_idx_a)
    rng.shuffle(ps_tr_a)
    rng.shuffle(ps_te_a)

    def _to_1ch(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 2:
            a = a[:, None, :]
        mu = a.mean(axis=-1, keepdims=True)
        sd = a.std(axis=-1, keepdims=True) + 1e-5
        return np.clip((a - mu) / sd, -10.0, 10.0)

    X_tr = torch.tensor(_to_1ch(X_in[tr_idx_a]), dtype=torch.float32)
    y_tr = torch.tensor(y_in[tr_idx_a], dtype=torch.long)
    X_te = torch.tensor(_to_1ch(X_in[te_idx_a]), dtype=torch.float32)
    y_te = torch.tensor(y_in[te_idx_a], dtype=torch.long)

    def _pitch_shift(x_t: torch.Tensor, rate: float = 1.35) -> torch.Tensor:
        t_len = x_t.shape[-1]
        short_len = max(16, round(t_len / rate))
        comp = F.interpolate(x_t, size=short_len, mode="linear", align_corners=False)
        reps = math.ceil(t_len / short_len)
        return comp.repeat(1, 1, reps)[:, :, :t_len].contiguous()

    X_ps_tr = _pitch_shift(torch.tensor(_to_1ch(X_in[ps_tr_a]), dtype=torch.float32), rate=1.35)
    y_ps_tr = torch.tensor(y_in[ps_tr_a], dtype=torch.long)
    X_ps_te = _pitch_shift(torch.tensor(_to_1ch(X_in[ps_te_a]), dtype=torch.float32), rate=1.35)
    y_ps_te = torch.tensor(y_in[ps_te_a], dtype=torch.long)

    X_au_mm = np.load(x_au_p, mmap_mode="r")
    y_au_all = np.load(y_au_p).reshape(-1).astype(np.int64)
    n_au = len(y_au_all)
    split_au = (2 * n_au) // 3
    rng_au = np.random.RandomState(seed + 19)
    au_tr_i = rng_au.choice(np.arange(split_au), size=min(3000, split_au), replace=False)
    au_te_i = rng_au.choice(np.arange(split_au, n_au), size=min(2000, n_au - split_au), replace=False)

    def _prep_audio(idx_sel: np.ndarray) -> torch.Tensor:
        raw_a = np.asarray(X_au_mm[idx_sel], dtype=np.float32)
        if raw_a.ndim == 2:
            raw_a = raw_a[:, None, :]
        t_raw = torch.tensor(raw_a, dtype=torch.float32)
        t_res = F.interpolate(t_raw, size=seq_len, mode="linear", align_corners=False)
        mu = t_res.mean(dim=-1, keepdim=True)
        sd = t_res.std(dim=-1, keepdim=True) + 1e-5
        return torch.clamp((t_res - mu) / sd, -10.0, 10.0)

    X_au_tr = _prep_audio(au_tr_i)
    y_au_tr = torch.tensor(y_au_all[au_tr_i], dtype=torch.long)
    X_au_te = _prep_audio(au_te_i)
    y_au_te = torch.tensor(y_au_all[au_te_i], dtype=torch.long)

    # Biologically authentic genus supergroups (Aedes F/M, Flies, Quinx F/M, Stigma F/M, Tarsalis F/M)
    fine_to_coarse = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=torch.long)

    bundle = {
        "dataset_key": "timeseries_insectsound",
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "fine_to_coarse": fine_to_coarse,
        "ood_real": {
            "pitch_shift_1.35x": X_ps_te,
            "audiomnist_speech": X_au_te,
        },
        "transfer": {
            "Pitch-Shifted Insects (1.35x)": (X_ps_tr, y_ps_tr, X_ps_te, y_ps_te),
            "AudioMNIST Spoken Digits": (X_au_tr, y_au_tr, X_au_te, y_au_te),
        },
        "meta": {
            "n_classes": 10,
            "input_shape": (1, seq_len),
            "n_train": len(y_tr),
            "n_test": len(y_te),
            "n_total_raw": n_tot,
            "source": "MONSTER HF InsectSound + AudioMNIST-DS",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_tabular_gas_drift(seed: int = 42) -> dict[str, Any]:
    """Load UCI 224 Gas Sensor Array Drift (128 continuous sensor features, 6 gases, 10 chronological batches)."""
    cache_p = PREP_CACHE_DIR / f"tabular_gas_drift_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    zip_p = _ensure_download(
        "uci_gas_drift_224.zip",
        "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip",
    )

    def _parse_libsvm_lines(lines: list[str], n_feat: int = 128) -> tuple[np.ndarray, np.ndarray]:
        xs = np.zeros((len(lines), n_feat), dtype=np.float32)
        ys = np.zeros(len(lines), dtype=np.int64)
        valid = 0
        for ln in lines:
            toks = ln.strip().split()
            if not toks:
                continue
            ys[valid] = int(toks[0].split(";")[0]) - 1
            for kv in toks[1:]:
                k_s, v_s = kv.split(":")
                fi = int(k_s) - 1
                if 0 <= fi < n_feat:
                    xs[valid, fi] = float(v_s)
            valid += 1
        return xs[:valid], ys[:valid]

    batches_x: dict[int, np.ndarray] = {}
    batches_y: dict[int, np.ndarray] = {}
    with zipfile.ZipFile(zip_p, "r") as zf:
        for b in range(1, 11):
            candidates = [n for n in zf.namelist() if n.endswith(f"batch{b}.dat")]
            if not candidates:
                raise FileNotFoundError(f"Missing batch{b}.dat in {zip_p}")
            lines = zf.read(candidates[0]).decode("utf-8", errors="ignore").strip().splitlines()
            batches_x[b], batches_y[b] = _parse_libsvm_lines(lines, n_feat=128)

    # ID = Batches 1..7 (Months 1-22, N=9,546, all 6 gases); stratified 75/25 train/test split
    X_17 = np.concatenate([batches_x[b] for b in range(1, 8)], axis=0)
    y_17 = np.concatenate([batches_y[b] for b in range(1, 8)], axis=0)
    rng = np.random.RandomState(seed)
    tr_i, te_i = [], []
    for c in range(6):
        ic = np.flatnonzero(y_17 == c)
        rng.shuffle(ic)
        cut = round(0.75 * len(ic))
        tr_i.append(ic[:cut])
        te_i.append(ic[cut:])
    tr_idx = np.concatenate(tr_i)
    te_idx = np.concatenate(te_i)
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    X_tr_raw, y_tr_np = X_17[tr_idx], y_17[tr_idx]
    X_te_raw, y_te_np = X_17[te_idx], y_17[te_idx]

    def _slog(a: np.ndarray) -> np.ndarray:
        return np.sign(a) * np.log1p(np.abs(a))

    X_tr_l = _slog(X_tr_raw)
    mu = X_tr_l.mean(axis=0, keepdims=True)
    sd = X_tr_l.std(axis=0, keepdims=True) + 1e-6

    def _norm(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((_slog(a) - mu) / sd, -10.0, 10.0), dtype=torch.float32)

    X_89 = np.concatenate([batches_x[8], batches_x[9]], axis=0)
    y_89 = np.concatenate([batches_y[8], batches_y[9]], axis=0)
    rng_89 = np.random.RandomState(seed + 11)
    p89 = rng_89.permutation(len(y_89))
    c89 = round(0.60 * len(y_89))

    X_10, y_10 = batches_x[10], batches_y[10]
    rng_10 = np.random.RandomState(seed + 12)
    p10 = rng_10.permutation(len(y_10))
    c10 = len(y_10) // 2

    # Far-OOD: Dionis 60D tiled to 128D (unrelated non-chemical tabular manifold)
    dionis = load_tabular_dionis(seed=seed)
    xd = dionis["X_test"][:2000]
    x_far = torch.cat([xd, xd, xd[:, :8]], dim=1).contiguous()

    # Chemical family supergroups: oxygenated volatiles {Ethanol, Acetaldehyde, Acetone} vs {Ethylene, Ammonia, Toluene}
    fine_to_coarse = torch.tensor([0, 1, 1, 0, 0, 1], dtype=torch.long)

    bundle = {
        "dataset_key": "tabular_gas_drift",
        "X_train": _norm(X_tr_raw),
        "y_train": torch.tensor(y_tr_np, dtype=torch.long),
        "X_test": _norm(X_te_raw),
        "y_test": torch.tensor(y_te_np, dtype=torch.long),
        "fine_to_coarse": fine_to_coarse,
        "ood_real": {
            "batch10_month36_drift": _norm(X_10[p10[:2000]]),
            "dionis_tabular_far": x_far,
        },
        "transfer": {
            "Batches 8-9 (Mo 23-30 Aging)": (
                _norm(X_89[p89[:c89]]),
                torch.tensor(y_89[p89[:c89]], dtype=torch.long),
                _norm(X_89[p89[c89:]]),
                torch.tensor(y_89[p89[c89:]], dtype=torch.long),
            ),
            "Batch 10 (Mo 36 Severe Drift)": (
                _norm(X_10[p10[:c10]]),
                torch.tensor(y_10[p10[:c10]], dtype=torch.long),
                _norm(X_10[p10[c10:]]),
                torch.tensor(y_10[p10[c10:]], dtype=torch.long),
            ),
        },
        "meta": {
            "n_classes": 6,
            "input_shape": (128,),
            "n_train": len(y_tr_np),
            "n_test": len(y_te_np),
            "source": "UCI 224 Gas Sensor Array Drift (Batches 1-7 ID, Batches 8-10 Temporal Aging)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_imagery_bloodmnist(seed: int = 42) -> dict[str, Any]:
    """Load MedMNIST+ BloodMNIST (RGB optical microscopy, 8 blood cell classes, 3x28x28) + Stain-Shift & DermaMNIST."""
    cache_p = PREP_CACHE_DIR / f"imagery_bloodmnist_v1_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    base_url = "https://zenodo.org/records/10519652/files"
    p_bl = _ensure_download("medmnist_bloodmnist.npz", f"{base_url}/bloodmnist.npz")
    p_de = _ensure_download("medmnist_dermamnist.npz", f"{base_url}/dermamnist.npz")

    def _load_rgb_npz(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = np.load(p)
        outs = []
        for split in ("train", "val", "test"):
            x = d[f"{split}_images"].astype(np.float32) / 255.0
            if x.ndim == 4 and x.shape[-1] == 3:
                x = np.transpose(x, (0, 3, 1, 2))
            elif x.ndim == 3:
                x = np.repeat(x[:, None, :, :], 3, axis=1)
            y = d[f"{split}_labels"].reshape(-1).astype(np.int64)
            outs.extend([x, y])
        return tuple(outs)  # type: ignore[return-value]

    xb_tr, yb_tr, xb_va, yb_va, xb_te, yb_te = _load_rgb_npz(p_bl)
    xd_tr, yd_tr, _, _, xd_te, yd_te = _load_rgb_npz(p_de)

    # Zero-leakage per-channel RGB mean/std fit strictly on BloodMNIST train
    mu = xb_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd = xb_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6

    def _norm(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mu) / sd, -8.0, 8.0), dtype=torch.float32)

    # Deterministic H&E / Wright-Giemsa lab chromatic stain-shift (cross-hospital staining variation) on val/test
    stain_mat = np.array([[0.82, 0.14, 0.04], [0.10, 0.78, 0.14], [0.06, 0.16, 0.80]], dtype=np.float32)

    def _stain_shift(arr: np.ndarray) -> np.ndarray:
        nhwc = np.transpose(arr, (0, 2, 3, 1))
        shifted = np.clip(nhwc @ stain_mat.T * 0.92 + np.array([0.05, -0.02, 0.06], dtype=np.float32), 0.0, 1.0)
        return np.transpose(shifted, (0, 3, 1, 2))

    xb_st_tr = _stain_shift(xb_va)
    xb_st_te = _stain_shift(xb_te)

    # DermaMNIST (7 clinical skin lesion classes) subsampled cleanly for transfer & biomedical OOD
    rng = np.random.RandomState(seed)
    pd_tr = rng.permutation(len(yd_tr))[: min(3500, len(yd_tr))]
    pd_te = rng.permutation(len(yd_te))[: min(2000, len(yd_te))]

    org = load_imagery_organamnist(seed=seed)
    x_org_3ch = org["X_test"][:2000].repeat(1, 3, 1, 1).contiguous()

    # Biologically authentic hematopoiesis lineages:
    # 0:basophil, 1:eosinophil, 2:erythroblast, 3:ig, 4:lymphocyte, 5:monocyte, 6:neutrophil, 7:platelet
    fine_to_coarse = torch.tensor([0, 0, 2, 0, 1, 1, 0, 2], dtype=torch.long)

    bundle = {
        "dataset_key": "imagery_bloodmnist",
        "X_train": _norm(xb_tr),
        "y_train": torch.tensor(yb_tr, dtype=torch.long),
        "X_test": _norm(xb_te),
        "y_test": torch.tensor(yb_te, dtype=torch.long),
        "fine_to_coarse": fine_to_coarse,
        "ood_real": {
            "dermamnist_lesion": _norm(xd_te[pd_te]),
            "organamnist_ct_far": x_org_3ch,
        },
        "transfer": {
            "BloodMNIST Lab Stain-Shift": (
                _norm(xb_st_tr),
                torch.tensor(yb_va, dtype=torch.long),
                _norm(xb_st_te),
                torch.tensor(yb_te, dtype=torch.long),
            ),
            "DermaMNIST Skin Lesions (7 cls)": (
                _norm(xd_tr[pd_tr]),
                torch.tensor(yd_tr[pd_tr], dtype=torch.long),
                _norm(xd_te[pd_te]),
                torch.tensor(yd_te[pd_te], dtype=torch.long),
            ),
        },
        "meta": {
            "n_classes": 8,
            "input_shape": (3, 28, 28),
            "n_train": len(yb_tr),
            "n_test": len(yb_te),
            "source": "MedMNIST+ Zenodo 10519652 (BloodMNIST RGB + Stain-Shift + DermaMNIST)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_imagery_eurosat(seed: int = 42) -> dict[str, Any]:
    """Load Sentinel-2 EuroSAT RGB (10 land-use classes, 3x32x32) + Atmospheric Haze & BloodMNIST transfer/OOD."""
    cache_p = PREP_CACHE_DIR / f"imagery_eurosat_v1_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    from PIL import Image

    zip_p = _ensure_download(
        "eurosat_rgb.zip",
        "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
    )

    by_cls: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_p, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.lower().endswith((".jpg", ".jpeg", ".png")) and "/" in name:
                cls_name = name.split("/")[-2]
                by_cls.setdefault(cls_name, []).append(name)
        cls_names = sorted(by_cls.keys())
        if len(cls_names) != 10:
            raise RuntimeError(f"Expected 10 EuroSAT classes, found {len(cls_names)}: {cls_names}")

        rng = np.random.RandomState(seed)

        def _decode_list(names_lbls: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
            xs = np.empty((len(names_lbls), 3, 32, 32), dtype=np.float32)
            ys = np.empty((len(names_lbls),), dtype=np.int64)
            for idx_i, (nm, ci) in enumerate(names_lbls):
                im = Image.open(io.BytesIO(zf.read(nm))).convert("RGB").resize((32, 32), Image.Resampling.BICUBIC)
                arr = np.asarray(im, dtype=np.float32) / 255.0
                xs[idx_i] = np.transpose(arr, (2, 0, 1))
                ys[idx_i] = ci
            return xs, ys

        # Disjoint per-class pools: 1000 ID train + 400 ID test + 300 Haze support + 200 Haze query = 1900/class
        tr_items, te_items, hz_tr_items, hz_te_items = [], [], [], []
        for ci, cn in enumerate(cls_names):
            files = list(by_cls[cn])
            rng.shuffle(files)
            tr_items.extend([(f, ci) for f in files[:1000]])
            te_items.extend([(f, ci) for f in files[1000:1400]])
            hz_tr_items.extend([(f, ci) for f in files[1400:1700]])
            hz_te_items.extend([(f, ci) for f in files[1700:1900]])
        rng.shuffle(tr_items)
        rng.shuffle(te_items)
        rng.shuffle(hz_tr_items)
        rng.shuffle(hz_te_items)

        x_tr, y_tr = _decode_list(tr_items)
        x_te, y_te = _decode_list(te_items)
        x_hz_tr, y_hz_tr = _decode_list(hz_tr_items)
        x_hz_te, y_hz_te = _decode_list(hz_te_items)

    # Zero-leakage per-channel RGB mean/std fit strictly on ID train
    mu = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd = x_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6

    def _norm(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mu) / sd, -8.0, 8.0), dtype=torch.float32)

    # Physics-motivated Sentinel-2 Rayleigh atmospheric haze + thin cloud veil radiative shift
    def _apply_haze(arr: np.ndarray) -> np.ndarray:
        t_in = torch.from_numpy(arr)
        bl = F.avg_pool2d(F.pad(t_in, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1).numpy()
        path_rad = np.array([0.52, 0.56, 0.64], dtype=np.float32)[None, :, None, None]
        return np.clip(0.62 * bl + 0.38 * path_rad, 0.0, 1.0)

    x_hz_tr_s = _apply_haze(x_hz_tr)
    x_hz_te_s = _apply_haze(x_hz_te)

    # Far-OOD & Cross-Domain Vision Transfer: BloodMNIST RGB resized 28->32
    bl = load_imagery_bloodmnist(seed=seed)
    x_bl_tr = F.interpolate(bl["X_train"][:3000], size=(32, 32), mode="bilinear", align_corners=False)
    x_bl_te = F.interpolate(bl["X_test"][:2000], size=(32, 32), mode="bilinear", align_corners=False)

    # Geographic land-cover superclasses:
    # 0:AnnualCrop, 1:Forest, 2:HerbaceousVeg, 3:Highway, 4:Industrial,
    # 5:Pasture, 6:PermanentCrop, 7:Residential, 8:River, 9:SeaLake
    fine_to_coarse = torch.tensor([0, 1, 1, 2, 2, 0, 0, 2, 3, 3], dtype=torch.long)

    bundle = {
        "dataset_key": "imagery_eurosat",
        "X_train": _norm(x_tr),
        "y_train": torch.tensor(y_tr, dtype=torch.long),
        "X_test": _norm(x_te),
        "y_test": torch.tensor(y_te, dtype=torch.long),
        "fine_to_coarse": fine_to_coarse,
        "ood_real": {
            "atmospheric_haze_shift": _norm(x_hz_te_s),
            "bloodmnist_microscopy_far": x_bl_te,
        },
        "transfer": {
            "Hazy Sentinel-2 Shift (10 cls)": (
                _norm(x_hz_tr_s),
                torch.tensor(y_hz_tr, dtype=torch.long),
                _norm(x_hz_te_s),
                torch.tensor(y_hz_te, dtype=torch.long),
            ),
            "BloodMNIST Microscopy (8 cls)": (
                x_bl_tr,
                bl["y_train"][:3000],
                x_bl_te,
                bl["y_test"][:2000],
            ),
        },
        "meta": {
            "n_classes": 10,
            "input_shape": (3, 32, 32),
            "n_train": len(y_tr),
            "n_test": len(y_te),
            "source": "Sentinel-2 EuroSAT RGB (Zenodo 7711810, 3x32x32) + Atmospheric Haze & BloodMNIST",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_imagery_insectsound_spec(seed: int = 42) -> dict[str, Any]:
    """Causal ablation: exact same MONSTER InsectSound splits mapped from raw 1D waveforms to 2D STFT log-spectrograms."""
    cache_p = PREP_CACHE_DIR / f"imagery_insectsound_spec_v1_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    from scipy.signal import stft

    # Reuse the exact prepared 1D waveforms & splits from timeseries_insectsound (zero new download, 1-to-1 sample parity!)
    ts_b = load_timeseries_insectsound(seed=seed)

    def _to_log_spec_28(x_1d: torch.Tensor) -> np.ndarray:
        arr = x_1d.cpu().numpy()[:, 0, :]  # (N, 600)
        _, _, zxx = stft(arr, nperseg=64, noverlap=44, axis=-1, boundary="zeros")
        mag = np.log1p(np.abs(zxx).astype(np.float32))  # (N, 33, 31)
        t_mag = torch.from_numpy(mag[:, None, :, :])
        t_28 = F.interpolate(t_mag, size=(28, 28), mode="bilinear", align_corners=False)
        return t_28.numpy()

    s_tr = _to_log_spec_28(ts_b["X_train"])
    s_te = _to_log_spec_28(ts_b["X_test"])
    mu = float(s_tr.mean())
    sd = float(s_tr.std()) + 1e-6

    def _norm_spec(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mu) / sd, -8.0, 8.0), dtype=torch.float32)

    ps_tr_x, ps_tr_y, ps_te_x, ps_te_y = ts_b["transfer"]["Pitch-Shifted Insects (1.35x)"]
    au_tr_x, au_tr_y, au_te_x, au_te_y = ts_b["transfer"]["AudioMNIST Spoken Digits"]
    s_ps_tr = _norm_spec(_to_log_spec_28(ps_tr_x))
    s_ps_te = _norm_spec(_to_log_spec_28(ps_te_x))
    s_au_tr = _norm_spec(_to_log_spec_28(au_tr_x))
    s_au_te = _norm_spec(_to_log_spec_28(au_te_x))

    bundle = {
        "dataset_key": "imagery_insectsound_spec",
        "X_train": _norm_spec(s_tr),
        "y_train": ts_b["y_train"].clone(),
        "X_test": _norm_spec(s_te),
        "y_test": ts_b["y_test"].clone(),
        "fine_to_coarse": ts_b["fine_to_coarse"].clone(),
        "ood_real": {
            "pitch_shift_1.35x_spec": s_ps_te,
            "audiomnist_speech_spec": s_au_te,
        },
        "transfer": {
            "Pitch-Shifted Insects (1.35x Spec)": (s_ps_tr, ps_tr_y.clone(), s_ps_te, ps_te_y.clone()),
            "AudioMNIST Spoken Digits (Spec)": (s_au_tr, au_tr_y.clone(), s_au_te, au_te_y.clone()),
        },
        "meta": {
            "n_classes": 10,
            "input_shape": (1, 28, 28),
            "n_train": int(ts_b["y_train"].shape[0]),
            "n_test": int(ts_b["y_test"].shape[0]),
            "source": "MONSTER InsectSound 1D->2D STFT Log-Spectrogram Causal Ablation (exact sample parity)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_multimodal_dataset(dataset_key: str, seed: int = 42) -> dict[str, Any]:
    """Dispatch loader for any multimodal classification benchmark dataset."""
    if dataset_key == "tabular_dionis":
        return load_tabular_dionis(seed=seed)
    if dataset_key == "tabular_helena":
        return load_tabular_helena(seed=seed)
    if dataset_key == "timeseries_wisdm_usc":
        return load_timeseries_wisdm_usc(seed=seed)
    if dataset_key == "timeseries_satellite":
        return load_timeseries_satellite(seed=seed)
    if dataset_key == "imagery_organamnist":
        return load_imagery_organamnist(seed=seed)
    if dataset_key == "timeseries_insectsound":
        return load_timeseries_insectsound(seed=seed)
    if dataset_key == "tabular_gas_drift":
        return load_tabular_gas_drift(seed=seed)
    if dataset_key == "imagery_bloodmnist":
        return load_imagery_bloodmnist(seed=seed)
    if dataset_key == "imagery_eurosat":
        return load_imagery_eurosat(seed=seed)
    if dataset_key == "imagery_insectsound_spec":
        return load_imagery_insectsound_spec(seed=seed)
    raise ValueError(f"Unknown dataset_key: {dataset_key}")


def build_modality_synthetic_ood(
    X_id_test: torch.Tensor,
    modality: str,
    n_per_set: int = 2000,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Build 4 controlled structural OOD suites tailored to tabular or multivariate time-series geometry."""
    rng = np.random.RandomState(seed)
    n_use = min(int(n_per_set), X_id_test.shape[0])
    idx = rng.choice(X_id_test.shape[0], size=n_use, replace=False)
    x_sub = X_id_test[idx].clone()
    gen = torch.Generator().manual_seed(seed + 17)

    if modality == "imagery":
        # 1. 90/180-deg rotated images
        k_rots = rng.choice([1, 2, 3], size=n_use)
        x_rot = x_sub.clone()
        for i in range(n_use):
            x_rot[i] = torch.rot90(x_sub[i], k=int(k_rots[i]), dims=(-2, -1))
        # 2. 4x4 patch jigsaw
        _, c_im, h_im, w_im = x_sub.shape
        ph, pw = max(1, h_im // 4), max(1, w_im // 4)
        nh, nw = h_im // ph, w_im // pw
        x_jig = x_sub.clone()
        if nh >= 2 and nw >= 2:
            crop = x_sub[:, :, : nh * ph, : nw * pw]
            patches = crop.unfold(2, ph, ph).unfold(3, pw, pw).contiguous().reshape(n_use, c_im, nh * nw, ph, pw)
            out_p = patches.clone()
            for i in range(n_use):
                p = torch.as_tensor(rng.permutation(nh * nw), dtype=torch.long)
                out_p[i] = patches[i, :, p, :, :]
            x_jig[:, :, : nh * ph, : nw * pw] = out_p.reshape(n_use, c_im, nh, nw, ph, pw).permute(0, 1, 2, 4, 3, 5).reshape(n_use, c_im, nh * ph, nw * pw)
        # 3. Isotropic Gaussian noise
        x_gn = torch.randn(x_sub.shape, generator=gen, dtype=x_sub.dtype)
        # 4. Smooth 2D sinusoidal wave patterns
        gy = torch.linspace(0.0, 2.0 * math.pi, h_im, dtype=x_sub.dtype).view(1, 1, h_im, 1)
        gx = torch.linspace(0.0, 2.0 * math.pi, w_im, dtype=x_sub.dtype).view(1, 1, 1, w_im)
        fy = torch.tensor(rng.uniform(1.0, 4.0, size=(n_use, c_im, 1, 1)), dtype=x_sub.dtype)
        fx = torch.tensor(rng.uniform(1.0, 4.0, size=(n_use, c_im, 1, 1)), dtype=x_sub.dtype)
        ph0 = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(n_use, c_im, 1, 1)), dtype=x_sub.dtype)
        x_sine = 1.4 * torch.sin(fy * gy + fx * gx + ph0)
        return {
            "rot90_180": x_rot,
            "jigsaw_4x4": x_jig,
            "gaussian_noise": x_gn,
            "smooth_sine": x_sine,
        }

    if modality == "tabular":
        # 1. Feature-Permutation Jigsaw (preserves marginal distribution, breaks joint correlation manifold!)
        x_perm = x_sub.clone()
        d = x_perm.shape[1]
        for j in range(d):
            p = torch.as_tensor(rng.permutation(n_use), dtype=torch.long)
            x_perm[:, j] = x_sub[p, j]
        # 2. Global sign-reflection (-x)
        x_flip = -x_sub
        # 3. Isotropic standard Gaussian N(0, 1)
        x_gn = torch.randn(x_sub.shape, generator=gen, dtype=x_sub.dtype)
        # 4. Heavy-tail / extrapolation shift N(0, 2.2^2)
        x_ext = 2.2 * torch.randn(x_sub.shape, generator=gen, dtype=x_sub.dtype)
        return {
            "feature_jigsaw": x_perm,
            "sign_flip": x_flip,
            "gaussian_noise": x_gn,
            "tail_extrap": x_ext,
        }

    # Time Series (N, C, T)
    # 1. Time-Reversed trajectories (identical amplitude distribution, reversed arrow of time)
    x_rev = torch.flip(x_sub, dims=[-1])
    # 2. 4-Segment Temporal Jigsaw (preserves per-channel stats, breaks temporal continuity)
    t_len = x_sub.shape[-1]
    n_seg = 4
    seg_w = t_len // n_seg
    x_jig = x_sub.clone()
    if seg_w >= 2:
        segs = x_sub[:, :, : n_seg * seg_w].reshape(n_use, x_sub.shape[1], n_seg, seg_w)
        out_segs = segs.clone()
        for i in range(n_use):
            p = torch.as_tensor(rng.permutation(n_seg), dtype=torch.long)
            out_segs[i] = segs[i, :, p, :]
        x_jig[:, :, : n_seg * seg_w] = out_segs.reshape(n_use, x_sub.shape[1], n_seg * seg_w)
    # 3. Gaussian White Noise N(0, 1)
    x_gn = torch.randn(x_sub.shape, generator=gen, dtype=x_sub.dtype)
    # 4. Smooth low-frequency sinusoidal waves
    t_grid = torch.linspace(0.0, 2.0 * math.pi, t_len, dtype=x_sub.dtype)
    freqs = torch.tensor(rng.uniform(1.0, 4.5, size=(n_use, x_sub.shape[1], 1)), dtype=x_sub.dtype)
    phases = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(n_use, x_sub.shape[1], 1)), dtype=x_sub.dtype)
    x_sine = 1.4 * torch.sin(freqs * t_grid[None, None, :] + phases)
    return {
        "time_reverse": x_rev,
        "segment_jigsaw": x_jig,
        "gaussian_noise": x_gn,
        "smooth_sine": x_sine,
    }


def apply_modality_corruption(
    X: torch.Tensor,
    modality: str,
    corruption: str,
    severity: int,
    seed: int = 42,
) -> torch.Tensor:
    """Apply deterministic severity 1..5 domain-native corruption to standardized tabular or time-series tensors."""
    if severity < 1 or severity > 5:
        raise ValueError(f"severity must be 1..5, got {severity}")
    s_idx = severity - 1
    gen = torch.Generator(device=X.device).manual_seed(seed + 131 * severity)

    if modality == "imagery":
        n_b, c_ch, h_im, w_im = X.shape
        if corruption == "gaussian_noise":
            sig = (0.15, 0.30, 0.50, 0.75, 1.10)[s_idx]
            return X + sig * torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)
        if corruption == "shot_noise":
            scale = (0.18, 0.34, 0.52, 0.78, 1.10)[s_idx]
            amp = torch.sqrt(X.abs() + 0.25)
            return X + scale * amp * torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)
        if corruption == "impulse_noise":
            prob = (0.02, 0.05, 0.10, 0.16, 0.25)[s_idx]
            u = torch.rand(X.shape, generator=gen, dtype=X.dtype, device=X.device)
            spikes = torch.sign(torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)) * 3.0
            return torch.where(u < prob, spikes, X)
        if corruption == "gaussian_blur":
            sig = (0.55, 0.85, 1.20, 1.65, 2.20)[s_idx]
            k = 3 if severity <= 2 else (5 if severity <= 4 else 7)
            coords = torch.arange(k, dtype=X.dtype, device=X.device) - (k - 1) / 2.0
            g1d = torch.exp(-0.5 * (coords / sig) ** 2)
            g2d = g1d[:, None] * g1d[None, :]
            g2d = (g2d / g2d.sum()).view(1, 1, k, k).expand(c_ch, 1, k, k)
            return F.conv2d(F.pad(X, (k // 2, k // 2, k // 2, k // 2), mode="reflect"), g2d, groups=c_ch)
        if corruption == "box_blur":
            k = (3, 3, 5, 5, 7)[s_idx]
            alpha = (0.45, 0.80, 0.65, 0.90, 1.00)[s_idx]
            kern = torch.full((c_ch, 1, k, k), 1.0 / (k * k), dtype=X.dtype, device=X.device)
            bl = F.conv2d(F.pad(X, (k // 2, k // 2, k // 2, k // 2), mode="reflect"), kern, groups=c_ch)
            return (1.0 - alpha) * X + alpha * bl
        if corruption == "contrast":
            fac = (0.80, 0.62, 0.45, 0.30, 0.18)[s_idx]
            mu = X.mean(dim=(-2, -1), keepdim=True)
            return mu + fac * (X - mu)
        if corruption == "brightness":
            delta = (0.25, 0.50, 0.80, 1.15, 1.55)[s_idx]
            return X + delta
        if corruption == "gamma":
            gam = (1.20, 1.45, 1.75, 2.10, 2.55)[s_idx]
            x01 = torch.clamp((X + 2.5) / 5.0, 1e-4, 1.0)
            return x01.pow(gam) * 5.0 - 2.5
        if corruption == "channel_gain":
            fac = (0.82, 0.66, 0.50, 0.35, 0.22)[s_idx]
            if c_ch == 1:
                return X * fac
            g_vec = torch.linspace(1.0 + (1.0 - fac), fac, c_ch, dtype=X.dtype, device=X.device)
            return X * g_vec.view(1, c_ch, 1, 1)
        if corruption == "pixelate":
            frac = (0.75, 0.58, 0.44, 0.32, 0.22)[s_idx]
            sh, sw = max(4, round(h_im * frac)), max(4, round(w_im * frac))
            down = F.interpolate(X, size=(sh, sw), mode="bilinear", align_corners=False)
            return F.interpolate(down, size=(h_im, w_im), mode="nearest")
        raise ValueError(f"Unknown imagery corruption: {corruption}")

    if modality == "tabular":
        n_b, d = X.shape
        if corruption == "gaussian_noise":
            sig = (0.12, 0.25, 0.42, 0.65, 0.95)[s_idx]
            return X + sig * torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)
        if corruption == "heavy_tail_noise":
            sig = (0.10, 0.22, 0.38, 0.60, 0.90)[s_idx]
            # Student-t(df=3) approximation via Z / sqrt(chi2_3 / 3)
            z = torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)
            c2 = torch.randn((n_b, d, 3), generator=gen, dtype=X.dtype, device=X.device).pow(2).mean(dim=-1).clamp(min=0.1)
            return torch.clamp(X + sig * (z / torch.sqrt(c2)), -12.0, 12.0)
        if corruption == "impulse_spike":
            prob = (0.02, 0.05, 0.10, 0.16, 0.24)[s_idx]
            u = torch.rand(X.shape, generator=gen, dtype=X.dtype, device=X.device)
            spikes = torch.sign(torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)) * 3.5
            return torch.where(u < prob, spikes, X)
        if corruption == "quantize_round":
            step = (0.25, 0.50, 0.85, 1.25, 1.80)[s_idx]
            return torch.round(X / step) * step
        if corruption == "feature_mix_blur":
            alpha = (0.10, 0.22, 0.36, 0.52, 0.70)[s_idx]
            rolled = 0.5 * (torch.roll(X, shifts=1, dims=1) + torch.roll(X, shifts=-1, dims=1))
            return (1.0 - alpha) * X + alpha * rolled
        if corruption == "global_scale":
            # Uniform multiplicative gain (direct conformal/scale-invariance test!)
            fac = (0.82, 0.68, 0.52, 0.38, 0.25)[s_idx]
            return X * fac
        if corruption == "feature_shift":
            delta = (0.20, 0.40, 0.65, 0.95, 1.30)[s_idx]
            return X + delta
        if corruption == "power_warp":
            gam = (1.18, 1.38, 1.62, 1.90, 2.25)[s_idx]
            return torch.sign(X) * (X.abs().clamp(min=1e-5).pow(gam))
        if corruption == "channel_gain":
            # Per-feature multiplicative calibration drift
            spread = (0.20, 0.38, 0.56, 0.74, 0.90)[s_idx]
            g_vec = torch.linspace(1.0 + spread, max(0.10, 1.0 - spread), d, dtype=X.dtype, device=X.device)
            return X * g_vec.unsqueeze(0)
        if corruption == "feature_dropout":
            prob = (0.06, 0.14, 0.24, 0.36, 0.50)[s_idx]
            keep = (torch.rand(X.shape, generator=gen, dtype=X.dtype, device=X.device) >= prob).to(X.dtype)
            return X * keep
        raise ValueError(f"Unknown tabular corruption: {corruption}")

    # Time Series (N, C, T)
    n_b, c_ch, t_len = X.shape
    if corruption == "gaussian_noise":
        sig = (0.12, 0.25, 0.42, 0.65, 0.95)[s_idx]
        return X + sig * torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)
    if corruption == "impulse_spike":
        prob = (0.015, 0.035, 0.07, 0.12, 0.18)[s_idx]
        u = torch.rand(X.shape, generator=gen, dtype=X.dtype, device=X.device)
        spikes = torch.sign(torch.randn(X.shape, generator=gen, dtype=X.dtype, device=X.device)) * 3.5
        return torch.where(u < prob, spikes, X)
    if corruption == "baseline_wander":
        amp = (0.25, 0.50, 0.80, 1.15, 1.55)[s_idx]
        t_grid = torch.linspace(0.0, 2.0 * math.pi, t_len, dtype=X.dtype, device=X.device)
        phase = 2.0 * math.pi * torch.rand((n_b, c_ch, 1), generator=gen, dtype=X.dtype, device=X.device)
        return X + amp * torch.sin(t_grid[None, None, :] + phase)
    if corruption == "gaussian_smooth":
        sig = (0.6, 1.0, 1.5, 2.2, 3.2)[s_idx]
        k = min(t_len if t_len % 2 == 1 else t_len - 1, 5 if severity <= 2 else (7 if severity <= 4 else 11))
        coords = torch.arange(k, dtype=X.dtype, device=X.device) - (k - 1) / 2.0
        g1d = torch.exp(-0.5 * (coords / sig) ** 2)
        g1d = (g1d / g1d.sum()).view(1, 1, k).expand(c_ch, 1, k)
        return F.conv1d(F.pad(X, (k // 2, k // 2), mode="reflect"), g1d, groups=c_ch)
    if corruption == "temporal_downsample":
        frac = (0.75, 0.55, 0.40, 0.28, 0.18)[s_idx]
        sz = max(3, round(t_len * frac))
        down = F.interpolate(X, size=sz, mode="linear", align_corners=False)
        return F.interpolate(down, size=t_len, mode="nearest")
    if corruption == "amplitude_scale":
        # Global multiplicative sensor gain (conformal test!)
        fac = (0.80, 0.64, 0.48, 0.34, 0.22)[s_idx]
        return X * fac
    if corruption == "baseline_offset":
        delta = (0.20, 0.42, 0.68, 0.98, 1.35)[s_idx]
        return X + delta
    if corruption == "power_warp":
        gam = (1.18, 1.38, 1.62, 1.90, 2.25)[s_idx]
        return torch.sign(X) * (X.abs().clamp(min=1e-5).pow(gam))
    if corruption == "channel_gain":
        spread = (0.22, 0.40, 0.58, 0.76, 0.90)[s_idx]
        g_vec = torch.linspace(1.0 + spread, max(0.10, 1.0 - spread), c_ch, dtype=X.dtype, device=X.device)
        return X * g_vec.view(1, c_ch, 1)
    if corruption == "segment_dropout":
        frac = (0.08, 0.16, 0.26, 0.38, 0.52)[s_idx]
        drop_len = max(1, round(t_len * frac))
        out = X.clone()
        starts = torch.randint(0, max(1, t_len - drop_len + 1), (n_b,), generator=gen)
        for i in range(n_b):
            st = int(starts[i].item())
            out[i, :, st : st + drop_len] = 0.0
        return out
    raise ValueError(f"Unknown time-series corruption: {corruption}")
