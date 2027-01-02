"""CLI entrypoint for building and executing the diffgeom research notebooks."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def build_notebooks_main() -> None:
    """Build and execute all (or selected) differential geometry notebooks."""
    parser = argparse.ArgumentParser(
        prog="diffgeom-build-notebooks",
        description="Build and execute differential-geometry notebooks (CIFAR-100 1..18 or multimodal 1..6).",
    )
    mm_keys = [
        "tabular_dionis",
        "tabular_helena",
        "timeseries_wisdm_usc",
        "timeseries_satellite",
        "imagery_organamnist",
        "timeseries_insectsound",
        "tabular_gas_drift",
        "imagery_bloodmnist",
        "imagery_eurosat",
        "imagery_insectsound_spec",
    ]
    reg_keys = [
        "reg_imagery_smallnorb",
        "reg_ts_cmapss",
        "reg_tabular_superconduct",
        "reg_imagery_coil100",
        "reg_tabular_sarcos",
        "reg_ts_benzene",
    ]
    parser.add_argument(
        "--dataset",
        default="cifar100",
        choices=["cifar100", *mm_keys, *reg_keys, "all_multimodal", "all_regression"],
        help="Target dataset suite (default: cifar100).",
    )
    parser.add_argument(
        "notebooks",
        nargs="*",
        type=int,
        help="Optional subset of notebook numbers (1..18 for cifar100; 1..6 for multimodal/regression datasets).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    if args.dataset == "cifar100":
        script_path = repo_root / "scripts" / "build_all_notebooks.py"
        if not script_path.exists():
            raise FileNotFoundError(f"Could not locate {script_path}")
        mod = runpy.run_path(str(script_path), run_name="diffgeom._notebook_builder")
        targets = args.notebooks or list(range(1, 20))
        for idx in targets:
            if idx < 1 or idx > 19:
                raise ValueError(f"CIFAR-100 notebook index must be in 1..19, got {idx}")
            mod[f"build_notebook_{idx:02d}"]()
    elif args.dataset == "all_regression" or args.dataset in reg_keys:
        script_path = repo_root / "scripts" / "build_regression_notebooks.py"
        if not script_path.exists():
            raise FileNotFoundError(f"Could not locate {script_path}")
        mod = runpy.run_path(str(script_path), run_name="diffgeom._regression_notebook_builder")
        targets = args.notebooks or [1, 2, 3, 4, 5, 6]
        for idx in targets:
            if idx < 1 or idx > 6:
                raise ValueError(f"Regression notebook index must be in 1..6, got {idx}")
        ds_list = reg_keys if args.dataset == "all_regression" else [args.dataset]
        for ds in ds_list:
            mod["build_reg_dataset_notebooks"](ds, targets)
    else:
        script_path = repo_root / "scripts" / "build_multimodal_notebooks.py"
        if not script_path.exists():
            raise FileNotFoundError(f"Could not locate {script_path}")
        mod = runpy.run_path(str(script_path), run_name="diffgeom._multimodal_notebook_builder")
        targets = args.notebooks or [1, 2, 3, 4, 5, 6]
        for idx in targets:
            if idx < 1 or idx > 6:
                raise ValueError(f"Multimodal notebook index must be in 1..6, got {idx}")
        ds_list = mm_keys if args.dataset == "all_multimodal" else [args.dataset]
        for ds in ds_list:
            mod["build_dataset_notebooks"](ds, targets)
