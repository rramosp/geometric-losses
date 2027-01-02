"""Regression benchmark dataset loaders across imagery, multivariate time-series, and tabular modalities.

Supports three continuous-target benchmarks mirroring the 6-experiment multimodal protocol:
  1. ``reg_imagery_smallnorb``  — SmallNORB Stereo 3D Camera Pose (2x32x32 -> unit S^2 direction in R^3)
  2. ``reg_ts_cmapss``          — NASA C-MAPSS Turbofan Engine RUL (24x30 -> Remaining Useful Life cycles, FD001-FD004)
  3. ``reg_tabular_superconduct`` — OpenML Superconductivity T_c (D=81 -> critical temperature in Kelvin)
"""

from __future__ import annotations

import io
import os
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .datasets_multimodal import (
    PREP_CACHE_DIR,
    _ensure_download,
    load_imagery_bloodmnist,
    load_imagery_organamnist,
    load_tabular_dionis,
    load_timeseries_satellite,
)


@dataclass(frozen=True)
class RegDatasetSpec:
    """High-level configuration for a differential-geometry regression benchmark dataset."""

    key: str
    folder: str
    title: str
    modality: str         # "imagery" | "timeseries" | "tabular"
    arch: str             # "image_2dcnn" | "ts_patchtst" | "tabular_resnet_plr"
    arch_label: str
    target_dim: int       # 1 for scalar regression, 3 for SmallNORB S^2 pose direction
    target_unit: str      # "deg" / "cycles" / "K"
    is_spherical: bool    # True for SmallNORB S^2 direction (reports both RMSE and angular error deg)
    n_cl_domains: int
    domain_names: tuple[str, ...]
    ablation_points: tuple[int, ...]  # percentage of ID training set (2..100)
    epochs: int
    cl_epochs_per_task: int
    batch_size: int
    lr: float


REG_DATASET_SPECS: dict[str, RegDatasetSpec] = {
    "reg_imagery_smallnorb": RegDatasetSpec(
        key="reg_imagery_smallnorb",
        folder="imagery-smallnorb-pose",
        title="Imagery 3D Pose Regression: SmallNORB Stereo Camera Elevation (2×32×32 → 30°–70°)",
        modality="imagery",
        arch="image_2dcnn_spatial",
        arch_label="Smooth 3-Stage 2D-CNN (2×2 Spatial Grid, GroupNorm+GELU)",
        target_dim=1,
        target_unit="deg",
        is_spherical=False,
        n_cl_domains=5,
        domain_names=("Animal", "Human", "Airplane", "Truck", "Car"),
        ablation_points=(2, 5, 10, 25, 50, 100),
        epochs=18,
        cl_epochs_per_task=10,
        batch_size=256,
        lr=2.5e-3,
    ),
    "reg_ts_cmapss": RegDatasetSpec(
        key="reg_ts_cmapss",
        folder="timeseries-cmapss-rul",
        title="Time-Series Prognostics Regression: NASA C-MAPSS Turbofan RUL (24×30, FD001–FD004)",
        modality="timeseries",
        arch="ts_patchtst",
        arch_label="PatchTST-Lite (Smooth Pre-LN Transformer)",
        target_dim=1,
        target_unit="cycles",
        is_spherical=False,
        n_cl_domains=4,
        domain_names=("FD001 (1op/1flt)", "FD003 (1op/2flt)", "FD002 (6op/1flt)", "FD004 (6op/2flt)"),
        ablation_points=(2, 5, 10, 25, 50, 100),
        epochs=20,
        cl_epochs_per_task=12,
        batch_size=256,
        lr=2e-3,
    ),
    "reg_tabular_superconduct": RegDatasetSpec(
        key="reg_tabular_superconduct",
        folder="tabular-superconduct",
        title="Tabular Physics Regression: Superconductivity Critical Temperature Tc (D=81, Kelvin)",
        modality="tabular",
        arch="tabular_resnet_plr",
        arch_label="TabularResNet + PLR",
        target_dim=1,
        target_unit="K",
        is_spherical=False,
        n_cl_domains=5,
        domain_names=("1-2 Elem", "3 Elem", "4 Elem", "5 Elem", "6+ Elem"),
        ablation_points=(2, 5, 10, 25, 50, 100),
        epochs=20,
        cl_epochs_per_task=12,
        batch_size=256,
        lr=2e-3,
    ),
    "reg_imagery_coil100": RegDatasetSpec(
        key="reg_imagery_coil100",
        folder="imagery-coil100-s1",
        title="Circular S¹ Pose Regression: COIL-100 3D Turntable Orientation (3×32×32 → S¹ 0°–355°)",
        modality="imagery",
        arch="image_2dcnn_spatial",
        arch_label="Smooth 3-Stage 2D-CNN (2×2 Spatial Grid, GroupNorm+GELU)",
        target_dim=2,
        target_unit="S¹ chord",
        is_spherical=True,
        n_cl_domains=5,
        domain_names=("Obj 01-20", "Obj 21-40", "Obj 41-60", "Obj 61-80", "Obj 81-100"),
        ablation_points=(5, 10, 20, 40, 70, 100),
        epochs=24,
        cl_epochs_per_task=14,
        batch_size=128,
        lr=3e-3,
    ),
    "reg_tabular_sarcos": RegDatasetSpec(
        key="reg_tabular_sarcos",
        folder="tabular-sarcos-dynamics",
        title="Riemannian Robotics Regression: SARCOS 7-DOF Arm Inverse Dynamics (D=21 → Torque N·m)",
        modality="tabular",
        arch="tabular_resnet_plr",
        arch_label="TabularResNet + PLR",
        target_dim=1,
        target_unit="N·m",
        is_spherical=False,
        n_cl_domains=5,
        domain_names=("Slow Q1", "Mod-Slow Q2", "Medium Q3", "Fast Q4", "Peak-Dyn Q5"),
        ablation_points=(2, 5, 10, 25, 50, 100),
        epochs=20,
        cl_epochs_per_task=12,
        batch_size=256,
        lr=2e-3,
    ),
    "reg_ts_benzene": RegDatasetSpec(
        key="reg_ts_benzene",
        folder="timeseries-benzene-drift",
        title="Chemical Sensor Drift Regression: Monash TSER BenzeneConcentration (8×60 → µg/m³)",
        modality="timeseries",
        arch="ts_patchtst",
        arch_label="PatchTST-Lite (Smooth Pre-LN Transformer)",
        target_dim=1,
        target_unit="µg/m³",
        is_spherical=False,
        n_cl_domains=4,
        domain_names=("Spring (Mar-May)", "Summer (Jun-Aug)", "Autumn (Sep-Nov)", "Winter (Dec-Feb)"),
        ablation_points=(5, 10, 20, 40, 70, 100),
        epochs=20,
        cl_epochs_per_task=12,
        batch_size=128,
        lr=2e-3,
    ),
}


# ---------------------------------------------------------------------------
# 1. SmallNORB Stereo 3D Pose Regression (Imagery)
# ---------------------------------------------------------------------------


def _parse_norb_mat(raw_bytes: bytes) -> np.ndarray:
    """Parse LeCun's binary NORB .mat tensor format (uint8 0x1E3D4C55 or int32 0x1E3D4C54)."""
    magic, ndim = struct.unpack_from("<ii", raw_bytes, 0)
    dtype_map = {
        0x1E3D4C55: np.uint8,
        0x1E3D4C54: np.int32,
        0x1E3D4C51: np.float32,
        0x1E3D4C53: np.float64,
        0x1E3D4C56: np.int16,
    }
    if magic not in dtype_map:
        raise ValueError(f"Unknown SmallNORB magic header: {hex(magic)}")
    n_dims_stored = max(3, ndim)
    dims = struct.unpack_from(f"<{n_dims_stored}i", raw_bytes, 8)[:ndim]
    offset = 8 + 4 * n_dims_stored
    arr = np.frombuffer(raw_bytes, dtype=dtype_map[magic], offset=offset)
    return arr.reshape(dims).copy()


def _norb_info_to_elev_deg(info: np.ndarray) -> np.ndarray:
    """Convert SmallNORB info[:, 1] (0..8) to canonical physical 3D camera elevation angle in degrees (30..70 deg)."""
    return (30.0 + 5.0 * info[:, 1].astype(np.float32))[:, None]


def load_reg_imagery_smallnorb(seed: int = 42) -> dict[str, Any]:
    """Load SmallNORB stereo 2x32x32 camera elevation regression dataset (unseen-instance test, 5 category domains)."""
    cache_p = PREP_CACHE_DIR / f"reg_imagery_smallnorb_v3_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    base = "https://huggingface.co/datasets/galilai-group/small-norb/resolve/main"
    tr_zip = _ensure_download("smallnorb_train.zip", f"{base}/smallnorb-train.zip")
    te_zip = _ensure_download("smallnorb_test.zip", f"{base}/smallnorb-test.zip")

    def _read_split(zp: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            dat_n = next(n for n in names if n.endswith("-dat.mat"))
            cat_n = next(n for n in names if n.endswith("-cat.mat"))
            inf_n = next(n for n in names if n.endswith("-info.mat"))
            dat = _parse_norb_mat(zf.read(dat_n))  # (24300, 2, 96, 96) uint8
            cat = _parse_norb_mat(zf.read(cat_n)).reshape(-1).astype(np.int64)
            inf = _parse_norb_mat(zf.read(inf_n))  # (24300, 4) int32
        t_dat = torch.from_numpy(dat.astype(np.float32) / 255.0)
        t_32 = F.avg_pool2d(t_dat, kernel_size=3, stride=3).numpy()
        return t_32, cat, _norb_info_to_elev_deg(inf)

    X_tr_all, cat_tr, y_tr_all = _read_split(tr_zip)
    X_te_all, cat_te, y_te_all = _read_split(te_zip)

    # Zero-leakage global mean/std on train stereo pairs
    mean = float(X_tr_all.mean())
    std = float(X_tr_all.std()) + 1e-6

    def _norm(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mean) / std, -8.0, 8.0), dtype=torch.float32)

    rng = np.random.RandomState(seed)

    def _strat_cat(x_a: np.ndarray, y_a: np.ndarray, c_a: np.ndarray, per_cat: int) -> tuple[torch.Tensor, torch.Tensor]:
        picks = []
        for c in range(5):
            ic = np.flatnonzero(c_a == c)
            rng.shuffle(ic)
            picks.append(ic[: min(per_cat, len(ic))])
        idx = np.concatenate(picks)
        rng.shuffle(idx)
        return _norm(x_a[idx]), torch.tensor(y_a[idx], dtype=torch.float32)

    # ID train/test: 10,000 train (2,000/cat) & 4,000 unseen-instance test (800/cat)
    X_tr, y_tr = _strat_cat(X_tr_all, y_tr_all, cat_tr, per_cat=2000)
    X_te, y_te = _strat_cat(X_te_all, y_te_all, cat_te, per_cat=800)

    # 5 Sequential Category Domains for Continual Domain-Shift Regression (unseen test instances per domain)
    cl_domains = []
    for c, cname in enumerate(REG_DATASET_SPECS["reg_imagery_smallnorb"].domain_names):
        itr = np.flatnonzero(cat_tr == c)
        ite = np.flatnonzero(cat_te == c)
        rng_c = np.random.RandomState(seed + 101 * c)
        rng_c.shuffle(itr)
        rng_c.shuffle(ite)
        itr = itr[:2200]
        ite = ite[:1000]
        cl_domains.append({
            "name": cname,
            "X_train": _norm(X_tr_all[itr]),
            "y_train": torch.tensor(y_tr_all[itr], dtype=torch.float32),
            "X_test": _norm(X_te_all[ite]),
            "y_test": torch.tensor(y_te_all[ite], dtype=torch.float32),
        })

    # Real OOD shifts: (1) Stereo left/right object mismatch (breaks 3D binocular geometry!) + (2) OrganAMNIST CT tiled 2ch
    rng_o = np.random.RandomState(seed + 77)
    idx_o = rng_o.choice(X_te.shape[0], size=2000, replace=False)
    perm_r = rng_o.permutation(2000)
    x_mismatch = torch.stack([X_te[idx_o, 0], X_te[idx_o[perm_r], 1]], dim=1).contiguous()
    org = load_imagery_organamnist(seed=seed)
    x_org = F.interpolate(org["X_test"][:2000], size=(32, 32), mode="bilinear", align_corners=False)
    x_org_2ch = x_org.repeat(1, 2, 1, 1).contiguous()

    # Cross-Category Few-Shot Transfer: Base = {Animal, Human, Airplane} -> Novel = {Truck}, {Car}
    base_tr_i = np.flatnonzero(cat_tr < 3)
    base_te_i = np.flatnonzero(cat_te < 3)
    rng_fs = np.random.RandomState(seed + 88)
    rng_fs.shuffle(base_tr_i)
    rng_fs.shuffle(base_te_i)
    base_tr_i = base_tr_i[:7500]
    base_te_i = base_te_i[:2500]

    transfer_targets = {}
    for c_tgt, label_t in ((3, "Unseen Category: Trucks"), (4, "Unseen Category: Cars")):
        it_tr = np.flatnonzero(cat_tr == c_tgt)
        it_te = np.flatnonzero(cat_te == c_tgt)
        rng_fs.shuffle(it_tr)
        rng_fs.shuffle(it_te)
        transfer_targets[label_t] = (
            _norm(X_tr_all[it_tr[:2500]]),
            torch.tensor(y_tr_all[it_tr[:2500]], dtype=torch.float32),
            _norm(X_te_all[it_te[:1800]]),
            torch.tensor(y_te_all[it_te[:1800]], dtype=torch.float32),
        )

    bundle = {
        "dataset_key": "reg_imagery_smallnorb",
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "y_mean": torch.tensor([float(y_tr.mean().item())], dtype=torch.float32),
        "y_std": torch.tensor([float(y_tr.std().item()) + 1e-6], dtype=torch.float32),
        "cl_domains": cl_domains,
        "ood_real": {
            "stereo_mismatch": x_mismatch,
            "organ_ct_far": x_org_2ch,
        },
        "fewshot_base": (
            _norm(X_tr_all[base_tr_i]),
            torch.tensor(y_tr_all[base_tr_i], dtype=torch.float32),
            _norm(X_te_all[base_te_i]),
            torch.tensor(y_te_all[base_te_i], dtype=torch.float32),
        ),
        "transfer": transfer_targets,
        "meta": {
            "input_shape": (2, 32, 32),
            "target_dim": 1,
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "source": "HF galilai-group/small-norb (Stereo 2x32x32 -> 3D camera elevation 30-70 deg)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


# ---------------------------------------------------------------------------
# 2. NASA C-MAPSS Turbofan Engine RUL Regression (Multivariate Time Series)
# ---------------------------------------------------------------------------


def _window_cmapss_split(
    raw_arr: np.ndarray,
    rul_end: np.ndarray | None,
    win_len: int = 30,
    rul_cap: float = 125.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice engine trajectories into (N, 24, win_len) sliding windows with exact piece-wise capped RUL."""
    xs, ys = [], []
    eng_ids = np.unique(raw_arr[:, 0]).astype(int)
    for idx_e, eid in enumerate(eng_ids):
        sub = raw_arr[raw_arr[:, 0] == eid]
        # Sort by cycle col 1
        sub = sub[np.argsort(sub[:, 1])]
        feats = sub[:, 2:26].astype(np.float32)  # 3 op settings + 21 sensors = 24 channels
        n_cyc = feats.shape[0]
        if n_cyc < win_len:
            pad = np.repeat(feats[:1], win_len - n_cyc, axis=0)
            feats = np.concatenate([pad, feats], axis=0)
            n_cyc = win_len
        r_after = 0.0 if rul_end is None else float(rul_end[idx_e])
        for end in range(win_len, n_cyc + 1):
            w = feats[end - win_len : end].T  # (24, win_len)
            rul = min(rul_cap, r_after + float(n_cyc - end))
            xs.append(w)
            ys.append(rul)
    return np.stack(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.float32)[:, None]


def load_reg_ts_cmapss(seed: int = 42, win_len: int = 30, rul_cap: float = 125.0) -> dict[str, Any]:
    """Load NASA C-MAPSS FD001..FD004 turbofan RUL trajectories (24 channels x 30 cycles -> RUL cycles)."""
    cache_p = PREP_CACHE_DIR / f"reg_ts_cmapss_v2_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    base = "https://huggingface.co/datasets/gabrieleformis/cmapss-dataset/resolve/main"
    fd_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        tr_p = _ensure_download(f"cmapss_train_{fd}.txt", f"{base}/train_{fd}.txt")
        te_p = _ensure_download(f"cmapss_test_{fd}.txt", f"{base}/test_{fd}.txt")
        ru_p = _ensure_download(f"cmapss_RUL_{fd}.txt", f"{base}/RUL_{fd}.txt")
        tr_raw = np.loadtxt(io.StringIO(tr_p.read_text(encoding="utf-8")))
        te_raw = np.loadtxt(io.StringIO(te_p.read_text(encoding="utf-8")))
        ru_raw = np.loadtxt(io.StringIO(ru_p.read_text(encoding="utf-8"))).reshape(-1)
        x_tr, y_tr = _window_cmapss_split(tr_raw, None, win_len=win_len, rul_cap=rul_cap)
        x_te, y_te = _window_cmapss_split(te_raw, ru_raw, win_len=win_len, rul_cap=rul_cap)
        fd_data[fd] = (x_tr, y_tr, x_te, y_te)

    # Primary ID = FD001 (100 train engines, 100 unseen test engines)
    x1_tr, y1_tr, x1_te, y1_te = fd_data["FD001"]
    rng = np.random.RandomState(seed)

    def _cap(xa: np.ndarray, ya: np.ndarray, max_n: int, r: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
        if len(ya) <= max_n:
            return xa, ya
        idx = r.choice(len(ya), size=max_n, replace=False)
        return xa[idx], ya[idx]

    x1_tr, y1_tr = _cap(x1_tr, y1_tr, 12000, rng)
    x1_te, y1_te = _cap(x1_te, y1_te, 3500, rng)

    # Zero-leakage per-channel scaler fit strictly on FD001 train; constant sensors get floor std=1.0
    mu = x1_tr.mean(axis=(0, 2), keepdims=True)
    sd = x1_tr.std(axis=(0, 2), keepdims=True)
    sd = np.where(sd < 1e-4, 1.0, sd)

    def _norm(xa: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((xa - mu) / sd, -10.0, 10.0), dtype=torch.float32)

    y_mean = torch.tensor([float(y1_tr.mean())], dtype=torch.float32)
    y_std = torch.tensor([float(y1_tr.std()) + 1e-6], dtype=torch.float32)

    # For Continual Learning across all 4 physical domains (FD001->FD003->FD002->FD004), use shared physical scaler
    # computed per-domain on each domain's own train sensors for multi-operating-condition FD002/FD004?
    # No: using a shared physical scale (std clipped at >= 1e-2 across FD001..FD004 train) preserves real op-cond shift!
    x_cl_ref = np.concatenate([fd_data[f][0][:3000] for f in ("FD001", "FD002", "FD003", "FD004")], axis=0)
    mu_cl = x_cl_ref.mean(axis=(0, 2), keepdims=True)
    sd_cl = np.where(x_cl_ref.std(axis=(0, 2), keepdims=True) < 1e-4, 1.0, x_cl_ref.std(axis=(0, 2), keepdims=True))

    def _norm_cl(xa: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((xa - mu_cl) / sd_cl, -10.0, 10.0), dtype=torch.float32)

    cl_order = [
        ("FD001", "FD001 (1op/1flt)"),
        ("FD003", "FD003 (1op/2flt)"),
        ("FD002", "FD002 (6op/1flt)"),
        ("FD004", "FD004 (6op/2flt)"),
    ]
    cl_domains = []
    for di, (fd, dname) in enumerate(cl_order):
        r_d = np.random.RandomState(seed + 53 * di)
        xd_tr, yd_tr = _cap(fd_data[fd][0], fd_data[fd][1], 6000, r_d)
        xd_te, yd_te = _cap(fd_data[fd][2], fd_data[fd][3], 1800, r_d)
        cl_domains.append({
            "name": dname,
            "X_train": _norm_cl(xd_tr),
            "y_train": torch.tensor(yd_tr, dtype=torch.float32),
            "X_test": _norm_cl(xd_te),
            "y_test": torch.tensor(yd_te, dtype=torch.float32),
        })

    # Real OOD shifts relative to FD001: FD003 (unseen fan fault, Near-OOD) & FD002 (6 flight regimes, Far-OOD)
    x3_tr, y3_tr, x3_te, y3_te = fd_data["FD003"]
    x2_tr, y2_tr, x2_te, y2_te = fd_data["FD002"]
    r_o = np.random.RandomState(seed + 91)
    x3_ood, _ = _cap(x3_te, y3_te, 2000, r_o)
    x2_ood, _ = _cap(x2_te, y2_te, 2000, r_o)

    x3_tr_s, y3_tr_s = _cap(x3_tr, y3_tr, 3000, np.random.RandomState(seed + 92))
    x3_te_s, y3_te_s = _cap(x3_te, y3_te, 2000, np.random.RandomState(seed + 93))
    x2_tr_s, y2_tr_s = _cap(x2_tr, y2_tr, 3000, np.random.RandomState(seed + 94))
    x2_te_s, y2_te_s = _cap(x2_te, y2_te, 2000, np.random.RandomState(seed + 95))

    bundle = {
        "dataset_key": "reg_ts_cmapss",
        "X_train": _norm(x1_tr),
        "y_train": torch.tensor(y1_tr, dtype=torch.float32),
        "X_test": _norm(x1_te),
        "y_test": torch.tensor(y1_te, dtype=torch.float32),
        "y_mean": y_mean,
        "y_std": y_std,
        "cl_domains": cl_domains,
        "ood_real": {
            "fd003_new_fault": _norm(x3_ood),
            "fd002_6ops_shift": _norm(x2_ood),
        },
        "fewshot_base": (
            _norm(x1_tr),
            torch.tensor(y1_tr, dtype=torch.float32),
            _norm(x1_te),
            torch.tensor(y1_te, dtype=torch.float32),
        ),
        "transfer": {
            "FD003 (Dual-Fault Shift)": (
                _norm(x3_tr_s),
                torch.tensor(y3_tr_s, dtype=torch.float32),
                _norm(x3_te_s),
                torch.tensor(y3_te_s, dtype=torch.float32),
            ),
            "FD002 (6-Op-Regime Shift)": (
                _norm(x2_tr_s),
                torch.tensor(y2_tr_s, dtype=torch.float32),
                _norm(x2_te_s),
                torch.tensor(y2_te_s, dtype=torch.float32),
            ),
        },
        "meta": {
            "input_shape": (24, int(win_len)),
            "target_dim": 1,
            "rul_cap": float(rul_cap),
            "n_train": len(y1_tr),
            "n_test": len(y1_te),
            "source": "NASA C-MAPSS Turbofan Engine RUL (FD001-FD004, HF gabrieleformis/cmapss-dataset)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


# ---------------------------------------------------------------------------
# 3. Superconductivity Critical Temperature Regression (Tabular Physics)
# ---------------------------------------------------------------------------


def load_reg_tabular_superconduct(seed: int = 42) -> dict[str, Any]:
    """Load OpenML 43174 Superconductivity (21,263 x 81 continuous physics features -> Tc Kelvin)."""
    cache_p = PREP_CACHE_DIR / f"reg_tabular_superconduct_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    from sklearn.datasets import fetch_openml

    ds = fetch_openml(data_id=43174, as_frame=False, parser="liac-arff")
    X_all = np.asarray(ds.data, dtype=np.float32)
    y_all = np.asarray(ds.target, dtype=np.float32).reshape(-1, 1)
    n_elem = X_all[:, 0].round().astype(np.int64)

    # Primary ID: <=5-element compounds (N=17,748), stratified by Tc deciles 75%/25%; 6+-element = real Materials Near-OOD!
    id_mask = n_elem <= 5
    X_id, y_id = X_all[id_mask], y_all[id_mask]
    X_exotic, y_exotic = X_all[~id_mask], y_all[~id_mask]

    rng = np.random.RandomState(seed)
    deciles = np.digitize(y_id[:, 0], np.quantile(y_id[:, 0], np.linspace(0.1, 0.9, 9)))
    tr_i, te_i = [], []
    for d_bin in np.unique(deciles):
        ib = np.flatnonzero(deciles == d_bin)
        rng.shuffle(ib)
        cut = round(0.75 * len(ib))
        tr_i.append(ib[:cut])
        te_i.append(ib[cut:])
    tr_idx = np.concatenate(tr_i)
    te_idx = np.concatenate(te_i)
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    X_tr_raw, y_tr_np = X_id[tr_idx], y_id[tr_idx]
    X_te_raw, y_te_np = X_id[te_idx], y_id[te_idx]

    # Signed-log + z-score scaler fit strictly on ID train (zero leakage!)
    def _slog(a: np.ndarray) -> np.ndarray:
        return np.sign(a) * np.log1p(np.abs(a))

    X_tr_l = _slog(X_tr_raw)
    mu = X_tr_l.mean(axis=0, keepdims=True)
    sd = X_tr_l.std(axis=0, keepdims=True) + 1e-6

    def _norm(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((_slog(a) - mu) / sd, -10.0, 10.0), dtype=torch.float32)

    y_mean = torch.tensor([float(y_tr_np.mean())], dtype=torch.float32)
    y_std = torch.tensor([float(y_tr_np.std()) + 1e-6], dtype=torch.float32)

    # 5 Sequential Stoichiometric Complexity Domains for Continual Regression: 1-2, 3, 4, 5, 6+ elements
    dom_masks = [
        ("1-2 Elem", n_elem <= 2),
        ("3 Elem", n_elem == 3),
        ("4 Elem", n_elem == 4),
        ("5 Elem", n_elem == 5),
        ("6+ Elem", n_elem >= 6),
    ]
    cl_domains = []
    for di, (dname, dm) in enumerate(dom_masks):
        xd, yd = X_all[dm], y_all[dm]
        rd = np.random.RandomState(seed + 41 * di)
        pd = rd.permutation(len(yd))
        cut = round(0.75 * len(yd))
        cl_domains.append({
            "name": dname,
            "X_train": _norm(xd[pd[:cut]]),
            "y_train": torch.tensor(yd[pd[:cut]], dtype=torch.float32),
            "X_test": _norm(xd[pd[cut:]]),
            "y_test": torch.tensor(yd[pd[cut:]], dtype=torch.float32),
        })

    # Real OOD shifts: Exotic 6+-element high-Tc compounds (Near-OOD) + Dionis 60->81D (Far-OOD)
    r_ex = np.random.RandomState(seed + 61)
    p_ex = r_ex.permutation(len(y_exotic))
    x_ex_ood = _norm(X_exotic[p_ex[: min(2000, len(y_exotic))]])
    dionis = load_tabular_dionis(seed=seed)
    xd = dionis["X_test"][:2000]
    x_far = torch.cat([xd, xd[:, :21]], dim=1).contiguous()

    # Few-Shot Cross-Stoichiometry Transfer: Base = <=4 elements -> Target 1: 5 elements, Target 2: 6+ elements
    b_mask = n_elem <= 4
    Xb, yb = X_all[b_mask], y_all[b_mask]
    r_fs = np.random.RandomState(seed + 71)
    pb = r_fs.permutation(len(yb))
    cb = round(0.75 * len(yb))

    X5, y5 = X_all[n_elem == 5], y_all[n_elem == 5]
    p5 = r_fs.permutation(len(y5))
    c5 = round(0.60 * len(y5))
    c6 = round(0.60 * len(y_exotic))

    bundle = {
        "dataset_key": "reg_tabular_superconduct",
        "X_train": _norm(X_tr_raw),
        "y_train": torch.tensor(y_tr_np, dtype=torch.float32),
        "X_test": _norm(X_te_raw),
        "y_test": torch.tensor(y_te_np, dtype=torch.float32),
        "y_mean": y_mean,
        "y_std": y_std,
        "cl_domains": cl_domains,
        "ood_real": {
            "exotic_6plus_elem": x_ex_ood,
            "dionis_tabular_far": x_far,
        },
        "fewshot_base": (
            _norm(Xb[pb[:cb]]),
            torch.tensor(yb[pb[:cb]], dtype=torch.float32),
            _norm(Xb[pb[cb:]]),
            torch.tensor(yb[pb[cb:]], dtype=torch.float32),
        ),
        "transfer": {
            "5-Element Compounds": (
                _norm(X5[p5[:c5]]),
                torch.tensor(y5[p5[:c5]], dtype=torch.float32),
                _norm(X5[p5[c5:]]),
                torch.tensor(y5[p5[c5:]], dtype=torch.float32),
            ),
            "Exotic 6+-Element Compounds": (
                _norm(X_exotic[p_ex[:c6]]),
                torch.tensor(y_exotic[p_ex[:c6]], dtype=torch.float32),
                _norm(X_exotic[p_ex[c6:]]),
                torch.tensor(y_exotic[p_ex[c6:]], dtype=torch.float32),
            ),
        },
        "meta": {
            "input_shape": (81,),
            "target_dim": 1,
            "n_train": len(y_tr_np),
            "n_test": len(y_te_np),
            "source": "OpenML 43174 Superconductivity Critical Temperature (21,263 x 81 -> Kelvin)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


# ---------------------------------------------------------------------------
# 4. COIL-100 Circular S^1 3D Object Turntable Pose Regression (Imagery)
# ---------------------------------------------------------------------------


def load_reg_imagery_coil100(seed: int = 42) -> dict[str, Any]:
    """Load Columbia COIL-100 (100 objects x 72 angles, 3x32x32 -> unit circle S^1 (cos theta, sin theta))."""
    cache_p = PREP_CACHE_DIR / f"reg_imagery_coil100_v1_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    import math
    import re

    from PIL import Image

    zip_p = _ensure_download(
        "coil100.zip",
        "http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip",
    )

    pat = re.compile(r"obj(\d+)__(\d+)\.png$", re.IGNORECASE)
    recs: list[tuple[int, int, str]] = []
    with zipfile.ZipFile(zip_p, "r") as zf:
        for nm in sorted(zf.namelist()):
            m = pat.search(nm)
            if m:
                recs.append((int(m.group(1)), int(m.group(2)), nm))
        recs.sort()
        n_tot = len(recs)
        X_all = np.empty((n_tot, 3, 32, 32), dtype=np.float32)
        obj_ids = np.empty((n_tot,), dtype=np.int64)
        angles_deg = np.empty((n_tot,), dtype=np.float32)
        for i, (oid, deg, nm) in enumerate(recs):
            im = Image.open(io.BytesIO(zf.read(nm))).convert("RGB").resize((32, 32), Image.Resampling.BICUBIC)
            X_all[i] = np.transpose(np.asarray(im, dtype=np.float32) / 255.0, (2, 0, 1))
            obj_ids[i] = oid
            angles_deg[i] = float(deg)

    rad = np.deg2rad(angles_deg)
    y_all = np.stack([np.cos(rad), np.sin(rad)], axis=-1).astype(np.float32)

    # Interleaved circular split per object: 20 evenly spaced unseen test angles (every ~18 deg), 52 train angles
    test_ang_set = {round(k * 72 / 20) * 5 for k in range(20)}
    is_test_ang = np.isin(angles_deg.astype(np.int64), sorted(test_ang_set))
    tr_idx = np.flatnonzero(~is_test_ang)
    te_idx = np.flatnonzero(is_test_ang)
    rng = np.random.RandomState(seed)
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    # Zero-leakage per-channel RGB standardization fit strictly on ID train
    mu = X_all[tr_idx].mean(axis=(0, 2, 3), keepdims=True)
    sd = X_all[tr_idx].std(axis=(0, 2, 3), keepdims=True) + 1e-6

    def _norm(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mu) / sd, -8.0, 8.0), dtype=torch.float32)

    X_tr = _norm(X_all[tr_idx])
    y_tr = torch.tensor(y_all[tr_idx], dtype=torch.float32)
    X_te = _norm(X_all[te_idx])
    y_te = torch.tensor(y_all[te_idx], dtype=torch.float32)

    # 5 Sequential Object Cohorts (20 objects each) for Continual S^1 Pose Regression
    cl_domains = []
    dom_names = REG_DATASET_SPECS["reg_imagery_coil100"].domain_names
    for di, dname in enumerate(dom_names):
        lo, hi = di * 20 + 1, (di + 1) * 20
        m_tr = (obj_ids >= lo) & (obj_ids <= hi) & (~is_test_ang)
        m_te = (obj_ids >= lo) & (obj_ids <= hi) & is_test_ang
        itr = np.flatnonzero(m_tr)
        ite = np.flatnonzero(m_te)
        rd = np.random.RandomState(seed + 31 * di)
        rd.shuffle(itr)
        rd.shuffle(ite)
        cl_domains.append({
            "name": dname,
            "X_train": _norm(X_all[itr]),
            "y_train": torch.tensor(y_all[itr], dtype=torch.float32),
            "X_test": _norm(X_all[ite]),
            "y_test": torch.tensor(y_all[ite], dtype=torch.float32),
        })

    # Real OOD shifts: (1) 90/270-deg image-plane rotation (breaks horizontal turntable axis!) + (2) BloodMNIST RGB Far-OOD
    rng_o = np.random.RandomState(seed + 77)
    x_inplane = X_te.clone()
    ks = rng_o.choice([1, 3], size=x_inplane.shape[0])
    for i in range(x_inplane.shape[0]):
        x_inplane[i] = torch.rot90(X_te[i], k=int(ks[i]), dims=(-2, -1))
    bl = load_imagery_bloodmnist(seed=seed)
    x_bl_32 = F.interpolate(bl["X_test"][:2000], size=(32, 32), mode="bilinear", align_corners=False)

    # Few-Shot Cross-Object Transfer: Base = Obj 1..70; Novel Cohorts A (Obj 71..75) & B (Obj 76..80)
    b_tr = np.flatnonzero((obj_ids <= 70) & (~is_test_ang))
    b_te = np.flatnonzero((obj_ids <= 70) & is_test_ang)
    rng_fs = np.random.RandomState(seed + 88)
    rng_fs.shuffle(b_tr)
    rng_fs.shuffle(b_te)

    transfer_targets = {}
    for label_t, lo, hi in (("Novel Cohort A (Obj 71-75)", 71, 75), ("Novel Cohort B (Obj 76-80)", 76, 80)):
        it_tr = np.flatnonzero((obj_ids >= lo) & (obj_ids <= hi) & (~is_test_ang))
        it_te = np.flatnonzero((obj_ids >= lo) & (obj_ids <= hi) & is_test_ang)
        rng_fs.shuffle(it_tr)
        rng_fs.shuffle(it_te)
        transfer_targets[label_t] = (
            _norm(X_all[it_tr]),
            torch.tensor(y_all[it_tr], dtype=torch.float32),
            _norm(X_all[it_te]),
            torch.tensor(y_all[it_te], dtype=torch.float32),
        )

    bundle = {
        "dataset_key": "reg_imagery_coil100",
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "y_mean": torch.zeros(2, dtype=torch.float32),
        "y_std": torch.ones(2, dtype=torch.float32),
        "cl_domains": cl_domains,
        "ood_real": {
            "inplane_rot90_270": x_inplane,
            "bloodmnist_far": x_bl_32,
        },
        "fewshot_base": (
            _norm(X_all[b_tr]),
            torch.tensor(y_all[b_tr], dtype=torch.float32),
            _norm(X_all[b_te]),
            torch.tensor(y_all[b_te], dtype=torch.float32),
        ),
        "transfer": transfer_targets,
        "meta": {
            "input_shape": (3, 32, 32),
            "target_dim": 2,
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "pi": math.pi,
            "source": "Columbia CAVE COIL-100 (100 objects x 72 views, 3x32x32 -> S^1 circular orientation)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


# ---------------------------------------------------------------------------
# 5. SARCOS 7-DOF Robot Arm Inverse Dynamics (Tabular Riemannian Mechanics)
# ---------------------------------------------------------------------------


def load_reg_tabular_sarcos(seed: int = 42) -> dict[str, Any]:
    """Load SARCOS 7-DOF anthropomorphic robot arm inverse dynamics (21D kinematics -> shoulder torque N*m)."""
    cache_p = PREP_CACHE_DIR / f"reg_tabular_sarcos_v1_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    from scipy.io import loadmat

    p_tr = _ensure_download("sarcos_inv.mat", "http://gaussianprocess.org/gpml/data/sarcos_inv.mat")
    p_te = _ensure_download("sarcos_inv_test.mat", "http://gaussianprocess.org/gpml/data/sarcos_inv_test.mat")

    m_tr = loadmat(p_tr)
    m_te = loadmat(p_te)
    arr_tr = np.asarray(next(v for k, v in m_tr.items() if not k.startswith("__")), dtype=np.float32)
    arr_te = np.asarray(next(v for k, v in m_te.items() if not k.startswith("__")), dtype=np.float32)

    X_tr_full, y_tr_full = arr_tr[:, :21], arr_tr[:, 21:22]
    X_te_raw, y_te_np = arr_te[:, :21], arr_te[:, 21:22]

    # Stratify 14,000 ID train samples across torque deciles (leaving 30,484 disjoint rows for extreme-dynamics OOD!)
    rng = np.random.RandomState(seed)
    deciles = np.digitize(y_tr_full[:, 0], np.quantile(y_tr_full[:, 0], np.linspace(0.1, 0.9, 9)))
    id_picks = []
    for d_bin in np.unique(deciles):
        ib = np.flatnonzero(deciles == d_bin)
        rng.shuffle(ib)
        id_picks.append(ib[: min(1400, len(ib))])
    id_tr_idx = np.concatenate(id_picks)
    rng.shuffle(id_tr_idx)
    unused_mask = np.ones(len(y_tr_full), dtype=bool)
    unused_mask[id_tr_idx] = False
    unused_idx = np.flatnonzero(unused_mask)

    X_tr_raw, y_tr_np = X_tr_full[id_tr_idx], y_tr_full[id_tr_idx]

    # Zero-leakage per-feature standardization strictly on ID train
    mu = X_tr_raw.mean(axis=0, keepdims=True)
    sd = X_tr_raw.std(axis=0, keepdims=True) + 1e-6

    def _norm(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((a - mu) / sd, -10.0, 10.0), dtype=torch.float32)

    y_mean = torch.tensor([float(y_tr_np.mean())], dtype=torch.float32)
    y_std = torch.tensor([float(y_tr_np.std()) + 1e-6], dtype=torch.float32)

    # 5 Sequential Kinematic Speed Regimes (joint velocity norm ||q_dot||_2 quintiles) for Continual Learning
    vel_tr = np.linalg.norm(X_tr_full[:, 7:14], axis=1)
    vel_te = np.linalg.norm(X_te_raw[:, 7:14], axis=1)
    q_edges = np.quantile(vel_tr, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q_edges[-1] += 1e-4
    dom_names = REG_DATASET_SPECS["reg_tabular_sarcos"].domain_names
    cl_domains = []
    for di, dname in enumerate(dom_names):
        m_tr = (vel_tr >= q_edges[di]) & (vel_tr < q_edges[di + 1])
        m_te = (vel_te >= q_edges[di]) & (vel_te < q_edges[di + 1])
        itr = np.flatnonzero(m_tr)
        ite = np.flatnonzero(m_te)
        rd = np.random.RandomState(seed + 43 * di)
        rd.shuffle(itr)
        rd.shuffle(ite)
        cl_domains.append({
            "name": dname,
            "X_train": _norm(X_tr_full[itr[:3500]]),
            "y_train": torch.tensor(y_tr_full[itr[:3500]], dtype=torch.float32),
            "X_test": _norm(X_te_raw[ite]),
            "y_test": torch.tensor(y_te_np[ite], dtype=torch.float32),
        })

    # Real OOD shifts: (1) Extreme kinetic-energy dynamics from unused rows + (2) Dionis 21D Far-OOD
    ke_unused = np.linalg.norm(X_tr_full[unused_idx, 7:14], axis=1) + 0.5 * np.linalg.norm(X_tr_full[unused_idx, 14:21], axis=1)
    top_ke = unused_idx[np.argsort(ke_unused)[-2000:]]
    dionis = load_tabular_dionis(seed=seed)
    x_far = dionis["X_test"][:2000, :21].contiguous()

    # Few-Shot Regime Extrapolation: Base = Low/Med speed (<=60% ||q_dot||) -> High (60-85%) & Extreme (Top 15%)
    q60, q85 = float(np.quantile(vel_tr, 0.60)), float(np.quantile(vel_tr, 0.85))
    r_fs = np.random.RandomState(seed + 71)
    b_tr = np.flatnonzero(vel_tr <= q60)
    b_te = np.flatnonzero(vel_te <= q60)
    r_fs.shuffle(b_tr)
    r_fs.shuffle(b_te)

    hi_tr = np.flatnonzero((vel_tr > q60) & (vel_tr <= q85))
    hi_te = np.flatnonzero((vel_te > q60) & (vel_te <= q85))
    ex_tr = np.flatnonzero(vel_tr > q85)
    ex_te = np.flatnonzero(vel_te > q85)
    r_fs.shuffle(hi_tr)
    r_fs.shuffle(hi_te)
    r_fs.shuffle(ex_tr)
    r_fs.shuffle(ex_te)

    bundle = {
        "dataset_key": "reg_tabular_sarcos",
        "X_train": _norm(X_tr_raw),
        "y_train": torch.tensor(y_tr_np, dtype=torch.float32),
        "X_test": _norm(X_te_raw),
        "y_test": torch.tensor(y_te_np, dtype=torch.float32),
        "y_mean": y_mean,
        "y_std": y_std,
        "cl_domains": cl_domains,
        "ood_real": {
            "extreme_dynamics_ood": _norm(X_tr_full[top_ke]),
            "dionis_tabular_far": x_far,
        },
        "fewshot_base": (
            _norm(X_tr_full[b_tr[:12000]]),
            torch.tensor(y_tr_full[b_tr[:12000]], dtype=torch.float32),
            _norm(X_te_raw[b_te]),
            torch.tensor(y_te_np[b_te], dtype=torch.float32),
        ),
        "transfer": {
            "High-Speed Dynamics (60-85%)": (
                _norm(X_tr_full[hi_tr[:3500]]),
                torch.tensor(y_tr_full[hi_tr[:3500]], dtype=torch.float32),
                _norm(X_te_raw[hi_te]),
                torch.tensor(y_te_np[hi_te], dtype=torch.float32),
            ),
            "Extreme-Speed Dynamics (Top 15%)": (
                _norm(X_tr_full[ex_tr[:3500]]),
                torch.tensor(y_tr_full[ex_tr[:3500]], dtype=torch.float32),
                _norm(X_te_raw[ex_te]),
                torch.tensor(y_te_np[ex_te], dtype=torch.float32),
            ),
        },
        "meta": {
            "input_shape": (21,),
            "target_dim": 1,
            "n_train": len(y_tr_np),
            "n_test": len(y_te_np),
            "source": "SARCOS 7-DOF Robot Arm Inverse Dynamics (gaussianprocess.org GPML, 21D -> torque N*m)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


# ---------------------------------------------------------------------------
# 6. Monash TSER BenzeneConcentration Chemical Sensor Drift (Time Series)
# ---------------------------------------------------------------------------


def _parse_benzene_ts_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse timestamped 8-channel Monash TSER BenzeneConcentration .ts file -> (X, y, start_months)."""
    import re

    val_re = re.compile(r",([^,)]+)\)")
    mon_re = re.compile(r"\(\d{4}-(\d{2})-\d{2}")
    xs, ys, months = [], [], []
    in_data = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not in_data:
                if s.lower().startswith("@data"):
                    in_data = True
                continue
            body, _, y_str = s.rpartition("):")
            if not body:
                continue
            try:
                target = float(y_str)
            except ValueError:
                continue
            ch_strs = (body + ")").split("):(")
            if len(ch_strs) != 8:
                continue
            m_match = mon_re.search(ch_strs[0])
            mon = int(m_match.group(1)) if m_match else 1
            chans = []
            ok = True
            for cs in ch_strs:
                if not cs.endswith(")"):
                    cs = cs + ")"
                vals = val_re.findall(cs)
                if len(vals) != 240:
                    ok = False
                    break
                arr = np.array([np.nan if v == "?" else float(v) for v in vals], dtype=np.float32)
                bad = ~np.isfinite(arr)
                if bad.any():
                    if bad.all():
                        ok = False
                        break
                    idx = np.arange(240)
                    arr[bad] = np.interp(idx[bad], idx[~bad], arr[~bad])
                chans.append(arr)
            if ok and np.isfinite(target):
                xs.append(np.stack(chans, axis=0))
                ys.append(target)
                months.append(mon)
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.float32)[:, None],
        np.asarray(months, dtype=np.int64),
    )


def load_reg_ts_benzene(seed: int = 42) -> dict[str, Any]:
    """Load Monash TSER BenzeneConcentration (8ch chemical+climate sensors, 60 4-hr steps -> benzene ug/m^3)."""
    cache_p = PREP_CACHE_DIR / f"reg_ts_benzene_v1_s{seed}.pt"
    if cache_p.exists():
        return torch.load(cache_p, weights_only=False)

    p_tr = _ensure_download(
        "tser_BenzeneConcentration_TRAIN.ts",
        "https://zenodo.org/records/3902673/files/BenzeneConcentration_TRAIN.ts?download=1",
    )
    p_te = _ensure_download(
        "tser_BenzeneConcentration_TEST.ts",
        "https://zenodo.org/records/3902673/files/BenzeneConcentration_TEST.ts?download=1",
    )
    x_tr_240, y_tr_np, m_tr = _parse_benzene_ts_file(p_tr)
    x_te_240, y_te_np, m_te = _parse_benzene_ts_file(p_te)

    # Anti-aliased 4x downsampling (240 hourly -> 60 4-hr blocks) for crisp PatchTST-Lite temporal tokens
    x_tr_raw = F.avg_pool1d(torch.from_numpy(x_tr_240), kernel_size=4, stride=4).numpy()
    x_te_raw = F.avg_pool1d(torch.from_numpy(x_te_240), kernel_size=4, stride=4).numpy()

    # Zero-leakage per-channel standardization fit strictly on official ID train (preserves chronological drift!)
    mu = x_tr_raw.mean(axis=(0, 2), keepdims=True)
    sd = x_tr_raw.std(axis=(0, 2), keepdims=True) + 1e-6

    def _norm(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((a - mu) / sd, -10.0, 10.0), dtype=torch.float32)

    X_tr = _norm(x_tr_raw)
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)
    X_te = _norm(x_te_raw)
    y_te = torch.tensor(y_te_np, dtype=torch.float32)
    y_mean = torch.tensor([float(y_tr_np.mean())], dtype=torch.float32)
    y_std = torch.tensor([float(y_tr_np.std()) + 1e-6], dtype=torch.float32)

    # 4 Authentic Chronological Seasons (Spring -> Summer -> Autumn -> Winter) for Continual Domain-Shift Regression
    X_all = np.concatenate([x_tr_raw, x_te_raw], axis=0)
    y_all = np.concatenate([y_tr_np, y_te_np], axis=0)
    m_all = np.concatenate([m_tr, m_te], axis=0)
    season_defs = [
        ("Spring (Mar-May)", {3, 4, 5}),
        ("Summer (Jun-Aug)", {6, 7, 8}),
        ("Autumn (Sep-Nov)", {9, 10, 11}),
        ("Winter (Dec-Feb)", {12, 1, 2}),
    ]
    cl_domains = []
    for di, (sname, mset) in enumerate(season_defs):
        idx_s = np.flatnonzero(np.isin(m_all, sorted(mset)))
        rd = np.random.RandomState(seed + 59 * di)
        rd.shuffle(idx_s)
        cut = round(0.70 * len(idx_s))
        cl_domains.append({
            "name": sname,
            "X_train": _norm(X_all[idx_s[:cut]]),
            "y_train": torch.tensor(y_all[idx_s[:cut]], dtype=torch.float32),
            "X_test": _norm(X_all[idx_s[cut:]]),
            "y_test": torch.tensor(y_all[idx_s[cut:]], dtype=torch.float32),
        })

    # Real OOD shifts: (1) Chemical-Climate sensor decoupling (mismatched T/RH/AH) + (2) Sentinel-2 satellite Far-OOD
    rng_o = np.random.RandomState(seed + 77)
    n_o = min(2000, X_te.shape[0])
    idx_o = rng_o.choice(X_te.shape[0], size=n_o, replace=False)
    perm_o = rng_o.permutation(n_o)
    x_decoupled = torch.cat([X_te[idx_o, :5, :], X_te[idx_o[perm_o], 5:8, :]], dim=1).contiguous()
    sat = load_timeseries_satellite(seed=seed)
    x_sat = F.interpolate(sat["X_test"][:n_o, :8, :], size=60, mode="linear", align_corners=False)

    # Few-Shot Seasonal Transfer: Base = Spring+Summer (Mar-Aug) -> Autumn (Sep-Nov) & Winter (Dec-Feb)
    r_fs = np.random.RandomState(seed + 83)
    ib = np.flatnonzero(np.isin(m_all, [3, 4, 5, 6, 7, 8]))
    ia = np.flatnonzero(np.isin(m_all, [9, 10, 11]))
    iw = np.flatnonzero(np.isin(m_all, [12, 1, 2]))
    r_fs.shuffle(ib)
    r_fs.shuffle(ia)
    r_fs.shuffle(iw)
    cb, ca, cw = round(0.75 * len(ib)), round(0.50 * len(ia)), round(0.50 * len(iw))

    bundle = {
        "dataset_key": "reg_ts_benzene",
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "y_mean": y_mean,
        "y_std": y_std,
        "cl_domains": cl_domains,
        "ood_real": {
            "chem_climate_decoupled": x_decoupled,
            "sentinel2_satellite_far": x_sat,
        },
        "fewshot_base": (
            _norm(X_all[ib[:cb]]),
            torch.tensor(y_all[ib[:cb]], dtype=torch.float32),
            _norm(X_all[ib[cb:]]),
            torch.tensor(y_all[ib[cb:]], dtype=torch.float32),
        ),
        "transfer": {
            "Autumn Season Shift (Sep-Nov)": (
                _norm(X_all[ia[:ca]]),
                torch.tensor(y_all[ia[:ca]], dtype=torch.float32),
                _norm(X_all[ia[ca:]]),
                torch.tensor(y_all[ia[ca:]], dtype=torch.float32),
            ),
            "Winter Season Shift (Dec-Feb)": (
                _norm(X_all[iw[:cw]]),
                torch.tensor(y_all[iw[:cw]], dtype=torch.float32),
                _norm(X_all[iw[cw:]]),
                torch.tensor(y_all[iw[cw:]], dtype=torch.float32),
            ),
        },
        "meta": {
            "input_shape": (8, 60),
            "target_dim": 1,
            "n_train": len(y_tr_np),
            "n_test": len(y_te_np),
            "source": "Monash TSER BenzeneConcentration (Zenodo 3902673, 8x60 chemical+climate -> ug/m^3)",
        },
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_p.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, cache_p)
    return bundle


def load_regression_dataset(dataset_key: str, seed: int = 42) -> dict[str, Any]:
    """Dispatch loader for any differential-geometry regression benchmark dataset."""
    if dataset_key == "reg_imagery_smallnorb":
        return load_reg_imagery_smallnorb(seed=seed)
    if dataset_key == "reg_ts_cmapss":
        return load_reg_ts_cmapss(seed=seed)
    if dataset_key == "reg_tabular_superconduct":
        return load_reg_tabular_superconduct(seed=seed)
    if dataset_key == "reg_imagery_coil100":
        return load_reg_imagery_coil100(seed=seed)
    if dataset_key == "reg_tabular_sarcos":
        return load_reg_tabular_sarcos(seed=seed)
    if dataset_key == "reg_ts_benzene":
        return load_reg_ts_benzene(seed=seed)
    raise ValueError(f"Unknown regression dataset_key: {dataset_key}")
