"""Train or evaluate FG variants and their parent-backbone baselines."""

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_tables import generate_tables
from src.naming import FG_TABDDPM, model_name_aliases, normalize_model_name
from src.data import load_dataset, resolve_preprocessing_family, FAMILY_PREPROCESSING_DEFAULTS
from src.eval import evaluate_fgvae, evaluate_fgddpm, evaluate_tvae
from src.train_ddpm import train_fgddpm
from src.train_ctgan import train_ctgan, evaluate_ctgan
from src.train_tvae import train_tvae, train_fgvae
from src.utils import (
    flatten_metrics,
    get_git_commit,
    load_yaml,
    merge_dict,
    resolve_split_seed,
    save_yaml,
    stable_config_hash,
    stable_config_family_hash,
)


# Kept for scripts and notebooks that import the historical constant.
FGKAN_TABDDPM = FG_TABDDPM


def canonical_model_name(model_name: str) -> str:
    """Normalize public model names, including historical aliases."""
    return normalize_model_name(model_name)


def resolve_run_dir(
    output_root: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
    evaluate_only: bool = False,
) -> Path:
    """Use canonical paths for new runs and allow archived evaluation paths."""
    canonical = canonical_model_name(model_name)
    canonical_dir = output_root / dataset_name / canonical / str(seed)
    if evaluate_only:
        for alias in model_name_aliases(canonical):
            candidate = output_root / dataset_name / alias / str(seed)
            if (candidate / "config.yaml").is_file():
                return candidate
    return canonical_dir


SUPPORTED_MODELS = {
    "fg_ctgan",
    "fg_tvae",
    FG_TABDDPM,
    "ctgan",
    "tabddpm",
    "tvae",
}

_NATIVE_EVAL_ONLY_PREP_MODELS = {
    "ctgan",
    "fg_ctgan",
    "tvae",
    "fg_tvae",
    "tabddpm",
    FG_TABDDPM,
}


def _cleanup_checkpoints(output_dir: Path) -> None:
    """Remove checkpoint .pt files after evaluation to save disk space."""
    for name in ("checkpoint.pt", "checkpoint_step.pt"):
        pt = output_dir / name
        if pt.exists():
            pt.unlink()


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate FG and parent-backbone models.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--datasets_config", type=str, default=str(ROOT / "configs" / "datasets.yaml")
    )
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["fg_ctgan"],
        help="Models: fg_ctgan, fg_tvae, fg_ddpm, ctgan, tvae, tabddpm (legacy aliases accepted).",
    )
    parser.add_argument("--evaluate_only", action="store_true")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument(
        "--export_tables",
        action="store_true",
        help="Export mean +/- std CSV/Markdown/LaTeX tables.",
    )
    return parser.parse_args()


def build_config(base_cfg: Dict, datasets_cfg: Dict, dataset_name: str, seed: int) -> Dict:
    cfg = copy.deepcopy(base_cfg)
    datasets_section = (
        datasets_cfg.get("datasets")
        if isinstance(datasets_cfg.get("datasets"), dict)
        else datasets_cfg
    )
    if datasets_section and dataset_name in datasets_section:
        cfg["dataset"] = merge_dict(cfg["dataset"], datasets_section[dataset_name])
    cfg["dataset"]["name"] = dataset_name
    cfg["project"]["seed"] = seed
    return cfg


def append_results(results_path: Path, rows: List[Dict], append: bool = True) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: List[Dict] = []
    if append and results_path.exists():
        with results_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)
    all_rows = existing_rows + rows
    keyed_rows = {}
    ordered_keys = []
    for idx, row in enumerate(all_rows):
        if {"dataset", "model", "seed"}.issubset(row.keys()):
            key = (
                str(row.get("dataset")),
                str(row.get("model")),
                str(row.get("seed")),
                str(row.get("config_hash", "")),
            )
        else:
            key = ("__row__", str(idx), "", "")
        if key not in keyed_rows:
            ordered_keys.append(key)
        keyed_rows[key] = row
    all_rows = [keyed_rows[key] for key in ordered_keys if key in keyed_rows]
    all_keys = set()
    for row in all_rows:
        all_keys.update(row.keys())
    fieldnames = sorted(all_keys)
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)


def _apply_internal_model_variant(cfg: Dict, model_name: str) -> Dict:
    model_name = canonical_model_name(model_name)
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Supported models: {sorted(SUPPORTED_MODELS)}"
        )
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("model", {})
    cfg.setdefault("conditioning", {})
    cfg["model"]["dynamic_gate"] = False
    cfg["model"]["disable_allocation"] = True
    if model_name in {"fg_ctgan", "fg_tvae", FG_TABDDPM}:
        cfg["model"]["variant"] = "fg"
    elif model_name == "tabddpm":
        cfg["model"]["variant"] = "tabddpm"
    elif model_name == "tvae":
        cfg["model"]["variant"] = "tvae"

    return cfg


def run_one(
    cfg: Dict, model_name: str, output_dir: Path, evaluate_only: bool, checkpoint_path: str = None
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = canonical_model_name(model_name)
    config_path = output_dir / "config.yaml"
    if evaluate_only and config_path.exists():
        cfg = load_yaml(config_path)
        print(f"[info] evaluate_only uses existing run config: {config_path}")
    cfg = _apply_internal_model_variant(cfg, model_name)

    # Apply family-aware preprocessing defaults
    family = resolve_preprocessing_family(model_name)
    cfg["preprocessing_family"] = family
    if not evaluate_only:
        family_prep = FAMILY_PREPROCESSING_DEFAULTS.get(family, {})
        if family_prep:
            cfg.setdefault("preprocessing", {})
            cfg["preprocessing"].update(family_prep)
        elif family == "external":
            if model_name in _NATIVE_EVAL_ONLY_PREP_MODELS:
                print(
                    f"[info] {model_name}: eval-only TabularPreprocessor; "
                    f"training uses the model's native data pipeline."
                )
            else:
                print(
                    f"[info] {model_name}: external baseline; our "
                    f"TabularPreprocessor is used for evaluation metrics only, "
                    f"while training uses the baseline's own preprocessing."
                )

    if not evaluate_only or not config_path.exists():
        save_yaml(cfg, config_path)

    if model_name == "tvae":
        if evaluate_only:
            dataset_bundle = load_dataset(
                cfg["dataset"],
                seed=resolve_split_seed(cfg),
                preprocessing_cfg=cfg.get("preprocessing"),
            )
            ckpt = Path(checkpoint_path) if checkpoint_path else (output_dir / "checkpoint.pt")
            metrics = evaluate_tvae(
                cfg,
                output_dir=output_dir,
                checkpoint_path=ckpt,
                dataset_bundle=dataset_bundle,
            )
            return metrics
        train_info = train_tvae(cfg, output_dir=output_dir)
        metrics = evaluate_tvae(
            cfg,
            output_dir=output_dir,
            checkpoint_path=Path(train_info["checkpoint_path"]),
            dataset_bundle=train_info["dataset_bundle"],
        )
        metrics["train_wall_clock_sec"] = train_info["train_wall_clock_sec"]
        metrics["rows_per_sec"] = train_info["rows_per_sec"]
        metrics["max_cuda_mem_mb"] = train_info["max_cuda_mem_mb"]
        if not cfg.get("train", {}).get("save_checkpoint", True):
            _cleanup_checkpoints(output_dir)
        return metrics

    if model_name == "fg_tvae":
        vae_use_ema = bool(cfg.get("train", {}).get("ema_enabled", False))
        if evaluate_only:
            dataset_bundle = load_dataset(
                cfg["dataset"],
                seed=resolve_split_seed(cfg),
                preprocessing_cfg=cfg.get("preprocessing"),
            )
            ckpt = Path(checkpoint_path) if checkpoint_path else (output_dir / "checkpoint.pt")
            metrics = evaluate_fgvae(
                cfg,
                output_dir=output_dir,
                checkpoint_path=ckpt,
                dataset_bundle=dataset_bundle,
                use_ema=vae_use_ema,
            )
            return metrics
        train_info = train_fgvae(cfg, output_dir=output_dir)
        metrics = evaluate_fgvae(
            cfg,
            output_dir=output_dir,
            checkpoint_path=Path(train_info["checkpoint_path"]),
            dataset_bundle=train_info["dataset_bundle"],
            use_ema=vae_use_ema,
        )
        metrics["train_wall_clock_sec"] = train_info["train_wall_clock_sec"]
        metrics["rows_per_sec"] = train_info["rows_per_sec"]
        metrics["max_cuda_mem_mb"] = train_info["max_cuda_mem_mb"]
        if not cfg.get("train", {}).get("save_checkpoint", True):
            _cleanup_checkpoints(output_dir)
        return metrics

    if model_name in {FG_TABDDPM, "tabddpm"}:
        if evaluate_only:
            dataset_bundle = load_dataset(
                cfg["dataset"],
                seed=resolve_split_seed(cfg),
                preprocessing_cfg=cfg.get("preprocessing"),
            )
            ckpt = Path(checkpoint_path) if checkpoint_path else (output_dir / "checkpoint.pt")
            metrics = evaluate_fgddpm(
                cfg,
                output_dir=output_dir,
                checkpoint_path=ckpt,
                dataset_bundle=dataset_bundle,
                use_ema=True,
            )
            return metrics
        train_info = train_fgddpm(cfg, output_dir=output_dir)
        metrics = evaluate_fgddpm(
            cfg,
            output_dir=output_dir,
            checkpoint_path=Path(train_info["checkpoint_path"]),
            dataset_bundle=train_info["dataset_bundle"],
            use_ema=True,
        )
        metrics["train_wall_clock_sec"] = train_info["train_wall_clock_sec"]
        metrics["rows_per_sec"] = train_info["rows_per_sec"]
        metrics["max_cuda_mem_mb"] = train_info["max_cuda_mem_mb"]
        if not cfg.get("train", {}).get("save_checkpoint", True):
            _cleanup_checkpoints(output_dir)
        return metrics

    if model_name in {"ctgan", "fg_ctgan"}:
        cfg["_model_name"] = model_name
        if evaluate_only:
            dataset_bundle = load_dataset(
                cfg["dataset"],
                seed=resolve_split_seed(cfg),
                preprocessing_cfg=cfg.get("preprocessing"),
            )
            ckpt = Path(checkpoint_path) if checkpoint_path else (output_dir / "checkpoint.pt")
            metrics = evaluate_ctgan(
                cfg,
                output_dir=output_dir,
                checkpoint_path=ckpt,
                dataset_bundle=dataset_bundle,
            )
            return metrics
        train_info = train_ctgan(cfg, output_dir=output_dir)
        metrics = evaluate_ctgan(
            cfg,
            output_dir=output_dir,
            checkpoint_path=Path(train_info["checkpoint_path"]),
            dataset_bundle=train_info["dataset_bundle"],
        )
        metrics["train_wall_clock_sec"] = train_info["train_wall_clock_sec"]
        metrics["rows_per_sec"] = train_info["rows_per_sec"]
        metrics["max_cuda_mem_mb"] = train_info["max_cuda_mem_mb"]
        metrics["target_steps"] = train_info.get("target_steps")
        metrics["actual_steps"] = train_info.get("actual_steps")
        metrics["training_device"] = train_info.get("device")
        if not cfg.get("train", {}).get("save_checkpoint", True):
            _cleanup_checkpoints(output_dir)
        return metrics

    raise ValueError(
        f"Unsupported model '{model_name}'. Supported models: {sorted(SUPPORTED_MODELS)}"
    )


def main():
    args = parse_args()
    base_cfg = load_yaml(Path(args.config))
    datasets_cfg = (
        load_yaml(Path(args.datasets_config)) if Path(args.datasets_config).exists() else {}
    )

    output_root = ROOT / str(base_cfg["project"].get("output_root", "outputs"))
    results_path = output_root / "results.csv"
    rows: List[Dict] = []

    for seed in args.seeds:
        cfg = build_config(base_cfg, datasets_cfg, dataset_name=args.dataset, seed=seed)
        for raw_model_name in args.models:
            model_name = canonical_model_name(raw_model_name)
            run_dir = resolve_run_dir(
                output_root, args.dataset, model_name, seed, evaluate_only=args.evaluate_only
            )
            try:
                metrics = run_one(
                    cfg=cfg,
                    model_name=model_name,
                    output_dir=run_dir,
                    evaluate_only=args.evaluate_only,
                    checkpoint_path=args.checkpoint_path,
                )
            except Exception as e:
                metrics = {"failed": 1.0, "error": str(e)}

            recorded_cfg = (
                load_yaml(run_dir / "config.yaml") if (run_dir / "config.yaml").exists() else cfg
            )
            row = {
                "dataset": args.dataset,
                "model": model_name,
                "seed": seed,
                "init_seed": int(seed),
                "split_seed": int(resolve_split_seed(cfg)),
                "config_hash": stable_config_hash(recorded_cfg),
                "config_family_hash": stable_config_family_hash(recorded_cfg),
                "git_commit": get_git_commit(ROOT),
                **flatten_metrics("", metrics),
            }
            rows.append(row)
            print(
                f"[done] dataset={args.dataset} model={model_name} seed={seed} metrics_keys={len(metrics)}"
            )

    append_results(results_path, rows)
    if args.export_tables:
        try:
            generate_tables(results_path=results_path, out_dir=results_path.parent)
        except Exception as e:
            print(f"[warn] failed to export summary tables: {e}")
    print(f"results saved: {results_path}")


if __name__ == "__main__":
    main()
