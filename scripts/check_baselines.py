"""Smoke-test model training and evaluation on a small real-data subset."""

import argparse
import copy
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_experiments import build_config, canonical_model_name, run_one
from src.utils import load_yaml, merge_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lightweight smoke checks for tabular baselines."
    )
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--datasets_config", type=str, default=str(ROOT / "configs" / "datasets.yaml")
    )
    parser.add_argument("--dataset", type=str, default="bank_marketing")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["fg_ctgan", "fg_tvae", "fg_ddpm", "ctgan", "tvae", "tabddpm"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def _smoke_overrides(args: argparse.Namespace) -> Dict:
    baselines_cfg = {
        "sdv_epochs": 1,
        "sdv_batch_size": 50,
        "ddpm_batch_size": 32,
    }
    return {
        "project": {"output_root": "outputs_smoke", "device": args.device},
        "model": {
            "z_dim": 16,
            "m_factors": 4,
            "k_max": 8,
            "k_min": 2,
            "trunk_hidden": 32,
            "trunk_layers": 2,
            "d_hidden": 32,
            "d_layers": 2,
        },
        "train": {
            "batch_size": 32,
            "steps": 2,
            "sample_rows_eval": min(128, args.rows),
            "save_checkpoint": False,
            "early_stopping": False,
            "log_every": 1,
        },
        "ctgan": {
            "epochs": 1,
            "batch_size": 50,
            "embedding_dim": 16,
            "generator_dim": [32],
            "discriminator_dim": [32],
            "pac": 5,
        },
        "vae": {"steps": 2, "encoder_hidden": 32, "encoder_layers": 1},
        "tvae": {"embedding_dim": 16, "compress_dims": [32], "decompress_dims": [32], "steps": 2},
        "ddpm": {"T": 5, "steps": 2, "t_dim": 16, "use_ddim": True, "ddim_steps": 2},
        "tabddpm": {"hidden_dim": 32, "n_layers": 1, "dropout": 0.0},
        "eval": {
            "compute_sdmetrics": False,
            "tstr_enabled": False,
            "skip_privacy": True,
            "save_samples": False,
        },
        "baselines": baselines_cfg,
    }


def _status_from_metrics(metrics: Dict) -> tuple[str, str]:
    if metrics.get("failed"):
        return "failed", str(metrics.get("reason") or metrics.get("error") or "unknown failure")
    if metrics.get("skipped"):
        return "skipped", str(metrics.get("reason") or "skipped")
    return "ok", f"corr_error={metrics.get('corr_error', 'n/a')}"


def main() -> int:
    args = parse_args()
    base_cfg = load_yaml(Path(args.config))
    datasets_cfg = (
        load_yaml(Path(args.datasets_config)) if Path(args.datasets_config).exists() else {}
    )

    smoke_results: List[tuple[str, str, str]] = []
    with tempfile.TemporaryDirectory(prefix="fg_baseline_smoke_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        cfg = build_config(base_cfg, datasets_cfg, dataset_name=args.dataset, seed=args.seed)

        source_csv = Path(str(cfg["dataset"]["csv_path"]))
        if not source_csv.exists():
            raise FileNotFoundError(f"Dataset CSV not found: {source_csv}")

        smoke_csv = tmpdir_path / f"{args.dataset}_smoke.csv"
        pd.read_csv(source_csv).head(int(args.rows)).to_csv(smoke_csv, index=False)

        cfg["dataset"]["csv_path"] = str(smoke_csv)
        cfg = merge_dict(cfg, _smoke_overrides(args))

        for model_name in map(canonical_model_name, args.models):
            run_cfg = copy.deepcopy(cfg)
            run_dir = tmpdir_path / "runs" / model_name
            try:
                metrics = run_one(
                    cfg=run_cfg,
                    model_name=model_name,
                    output_dir=run_dir,
                    evaluate_only=False,
                    checkpoint_path=None,
                )
            except Exception as e:
                metrics = {"failed": 1.0, "error": str(e)}

            status, detail = _status_from_metrics(metrics)
            smoke_results.append((model_name, status, detail))
            print(f"[{status}] {model_name}: {detail}")

    failed = [item for item in smoke_results if item[1] == "failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
