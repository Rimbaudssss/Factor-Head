"""Configured multi-dataset benchmark with matched training budgets."""

import copy
import math
import sys
import traceback
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_figures import generate_all_figures
from scripts.make_tables import generate_tables
from scripts.run_experiments import (
    FG_TABDDPM,
    append_results,
    build_config,
    canonical_model_name,
    resolve_run_dir,
    run_one,
)
from src.utils import (
    flatten_metrics,
    get_git_commit,
    load_yaml,
    merge_dict,
    resolve_split_seed,
    stable_config_family_hash,
    stable_config_hash,
)


PREPROCESSING_PRESETS = {
    "advanced": {},
    "standard": {
        "preprocessing": {
            "continuous_transform": "quantile",
            "quantile_output_distribution": "normal",
            "continuous_method_overrides": {},
            "auto_zero_inflated_split": False,
            "zero_inflation_snap": False,
            "zero_inflated_split_cols": [],
            "auto_drop_redundant_columns": False,
            "auto_discrete_max_unique": 0,
            "auto_discrete_top1_ratio": 1.0,
            "auto_discrete_top5_ratio": 1.0,
        },
    },
}


_FG_DECODER_PARAMS = {
    "model": {
        "variant": "fg",
        "m_factors": "auto",
        "k_max": 48,
        "k_min": 4,
        "mlp_head_hidden": 8,
        "gate_top_r": 4,
        "trunk_hidden": "auto",
        "trunk_layers": "auto",
        "trunk_skip": True,
        "trunk_skip_init_scale": 0.15,
        "u_pre_layernorm": True,
        "u_tanh_scale": 4.0,
        "base_weight_limit": 1.0,
        "coeff_init_scale": 0.1,
        "private_noise_alpha": 0.001,
        "learnable_private_noise": True,
        "gate_init_mean": -0.5,
        "gate_init_std": 0.1,
        "disable_gate": False,
        "disable_allocation": True,
        "basis_selection_mode": "softmax",
        "support_mode": "binary_concrete",
        "support_init_logit": 0.0,
        "support_tau": 0.5,
        "support_tau_start": 2.0,
        "support_tau_final": 0.05,
        "support_tau_anneal_steps": 0,
        "support_hard_eval": True,
        "support_threshold_eval": 0.5,
        "strength_init_mean": 0.0,
        "strength_init_std": 0.2,
        # Main interpretability protocol is additive-only. RCM remains
        # available as an explicit ablation by setting enabled=true.
        "rcm": {
            "enabled": False,
            "hidden_mult": 5.0,
            "n_layers": 2,
            "dropout": 0.1,
        },
    },
    "regularization": {
        "lambda_gate": 0.2,
        "lambda_gate_bin": 1.0,
        "lambda_support_sparse": 4.0,
        "lambda_support_binary": 2.0,
        "lambda_basis_entropy": 1.0,
        "gate_warmup_steps": "30%",
        "support_warmup_steps": "30%",
        "basis_warmup_steps": "30%",
        "reg_delay_frac": 0.2,
    },
}

_CTGAN_PARAMS = {
    "ctgan": {
        "embedding_dim": 128,
        "generator_dim": [256, 256],
        "discriminator_dim": [256, 256],
        "generator_lr": 2e-4,
        "generator_decay": 1e-6,
        "discriminator_lr": 2e-4,
        "discriminator_decay": 1e-7,
        "discriminator_steps": 1,
        "log_frequency": True,
        "pac": 8,
    },
}

USER_CONFIG = {
    "base_config_path": ROOT / "configs" / "default.yaml",
    "datasets_config_path": ROOT / "configs" / "datasets.yaml",
    "datasets": ["classification", "regression"],
    "dataset_groups": {
        "classification": [
            "bank_marketing",
            "diabetes_hospital",
            "covertype",
            "oulad",
            "amazon_access",
        ],
        "regression": ["year_prediction_msd", "nyc_airbnb"],
    },
    "models": ["fg_ctgan", "fg_tvae", FG_TABDDPM, "ctgan", "tabddpm", "tvae"],
    "seeds": [42, 43, 44],
    "preprocessing_preset": "advanced",
    "evaluate_only": False,
    "checkpoint_path": None,
    "append_results": True,
    "export_tables": False,
    "make_figures": False,
    "figures_subdir": "figures",
    "figure_settings": {
        "top_phi": 8,
        "dist_cols": 4,
        "corr_cols": 12,
        "manifold_max_points": 2000,
        "manifold_method": "auto",
        "formats": "png",
        "summary_metric": "corr_error",
    },
    "global_overrides": {
        "project": {"deterministic": True},
        # Primary paired comparisons are unconditional. Explicit conditional
        # ablations apply the same cond_dim/sampler to both DDPM variants.
        "conditioning": {
            "enabled": False,
            "exclude_target_from_conditioning": True,
            "ddpm_legacy_variant_specific_dim": False,
        },
        "train": {
            "num_workers": 0,
            "pin_memory": True,
            "log_every": 200,
            "save_every": 5000,
            "save_checkpoint": True,
        },
        "eval": {
            "compute_sdmetrics": True,
            "save_samples": True,
            "skip_privacy": True,
        },
    },
    "dataset_common_train_steps": {
        "bank_marketing": 10000,
        "diabetes_hospital": 10000,
        "covertype": 10000,
        "oulad": 10000,
        "amazon_access": 10000,
        "year_prediction_msd": 10000,
        "nyc_airbnb": 10000,
    },
    "dataset_overrides": {
        "bank_marketing": {
            "train": {"batch_size": 512},
        },
        "diabetes_hospital": {
            "train": {"batch_size": 1024},
        },
        "covertype": {
            "train": {"batch_size": 1024},
        },
        "oulad": {
            "train": {"batch_size": 512},
        },
        "amazon_access": {
            "train": {"batch_size": 512},
        },
        "year_prediction_msd": {
            "train": {"batch_size": 512},
        },
        "nyc_airbnb": {
            "train": {"batch_size": 512},
        },
    },
    "dataset_baseline_batch_sizes": {
        "bank_marketing": {
            "sdv_batch_size": 512,
            "ddpm_batch_size": 512,
        },
        "diabetes_hospital": {
            "sdv_batch_size": 1024,
            "ddpm_batch_size": 1024,
        },
        "covertype": {
            "sdv_batch_size": 1024,
            "ddpm_batch_size": 1024,
        },
        "oulad": {
            "sdv_batch_size": 512,
            "ddpm_batch_size": 512,
        },
        "amazon_access": {
            "sdv_batch_size": 512,
            "ddpm_batch_size": 512,
        },
        "year_prediction_msd": {
            "sdv_batch_size": 512,
            "ddpm_batch_size": 512,
        },
        "nyc_airbnb": {
            "sdv_batch_size": 512,
            "ddpm_batch_size": 512,
        },
    },
    "model_overrides": {
        "ctgan": copy.deepcopy(_CTGAN_PARAMS),
        "fg_ctgan": {
            **copy.deepcopy(_CTGAN_PARAMS),
            **copy.deepcopy(_FG_DECODER_PARAMS),
            "regularization": {
                **copy.deepcopy(_FG_DECODER_PARAMS.get("regularization", {})),
                "reg_delay_frac": 0.2,
                "adaptive_reg_cap": 0.5,
            },
        },
        "tvae": {
            "model": {"variant": "tvae"},
            "train": {"early_stopping": True},
            "vae": {
                "beta": 1,
                "loss_factor": 2.0,
                "beta_zero_steps": 1000,
                "beta_warmup_steps": 1000,
            },
            "tvae": {
                "hidden_dim": 256,
                "n_layers": 3,
                "dropout": 0.0,
            },
            "optim": {"betas": [0.9, 0.999]},
        },
        "tabddpm": {
            "model": {"variant": "tabddpm"},
            # Fixed steps keep the paired DDPM compute budget identical.
            "train": {"early_stopping": False},
            "ddpm": {"T": 100, "t_dim": 64, "use_ddim": False},
            "tabddpm": {
                "hidden_dim": 256,
                "n_layers": 4,
                "dropout": 0.0,
            },
        },
    },
}
_vae_base = copy.deepcopy(_FG_DECODER_PARAMS)
_vae_base["model"]["variant"] = "fg"
_vae_base["vae"] = {
    "beta": 1,
    "loss_factor": 2.0,
    "beta_zero_steps": 1000,
    "beta_warmup_steps": 1000,
}
_vae_base["train"] = {"early_stopping": True}
_vae_base["optim"] = {"betas": [0.9, 0.999]}
USER_CONFIG["model_overrides"]["fg_tvae"] = copy.deepcopy(_vae_base)

_ddpm_base = copy.deepcopy(_FG_DECODER_PARAMS)
_ddpm_base["model"]["variant"] = "fg"
_ddpm_base["ddpm"] = {"T": 100, "t_dim": 64, "use_ddim": False}
_ddpm_base["train"] = {"early_stopping": False}
_ddpm_base["optim"] = {"betas": [0.9, 0.999]}
USER_CONFIG["model_overrides"][FG_TABDDPM] = _ddpm_base


def _append_or_write_results(results_path: Path, rows: List[Dict], append: bool) -> None:
    append_results(results_path, rows, append=append)


def _resolve_datasets(datasets_cfg: Dict, user_datasets: List[str]) -> List[str]:
    datasets_section = (
        datasets_cfg.get("datasets")
        if isinstance(datasets_cfg.get("datasets"), dict)
        else datasets_cfg
    )
    configured = sorted(list((datasets_section or {}).keys()))
    raw_groups = USER_CONFIG.get("dataset_groups") or {}
    group_aliases = {
        "classification": "classification",
        "class": "classification",
        "cls": "classification",
        "regression": "regression",
        "reg": "regression",
    }
    dataset_groups = {
        group_aliases.get(str(group).strip().lower(), str(group).strip().lower()): list(names)
        for group, names in raw_groups.items()
    }
    if user_datasets and [str(x).lower() for x in user_datasets] != ["all"]:
        requested = []
        for name in user_datasets:
            token = str(name).strip()
            if not token:
                continue
            expanded_names: List[str]
            lowered = token.lower()
            if lowered in group_aliases and group_aliases[lowered] in dataset_groups:
                expanded_names = list(dataset_groups[group_aliases[lowered]])
            elif ":" in token:
                prefix, dataset_name = token.split(":", 1)
                resolved_prefix = group_aliases.get(prefix.strip().lower(), prefix.strip().lower())
                dataset_name = dataset_name.strip()
                if resolved_prefix not in dataset_groups:
                    raise ValueError(
                        f"Unknown dataset group prefix '{prefix}'. Available groups: {sorted(dataset_groups)}"
                    )
                if dataset_name not in dataset_groups[resolved_prefix]:
                    raise ValueError(
                        f"Dataset '{dataset_name}' is not in group '{resolved_prefix}'. "
                        f"Group members: {dataset_groups[resolved_prefix]}"
                    )
                expanded_names = [dataset_name]
            else:
                expanded_names = [token]

            for dataset_name in expanded_names:
                if dataset_name not in configured:
                    raise ValueError(
                        f"Unknown dataset '{dataset_name}'. Available datasets: {configured}"
                    )
                if dataset_name not in requested:
                    requested.append(dataset_name)
        return requested
    names = [n for n in configured if datasets_section.get(n, {}).get("csv_path") is not None]
    if names:
        return names
    raise ValueError(
        "No datasets configured. Fill USER_CONFIG['datasets'] or configs/datasets.yaml"
    )


@lru_cache(maxsize=None)
def _count_rows(csv_path: str) -> int:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")
    return int(pd.read_csv(path, usecols=[0]).shape[0])


def _estimate_train_rows(run_cfg: Dict) -> int:
    dataset_cfg = run_cfg["dataset"]
    total_rows = _count_rows(str(dataset_cfg["csv_path"]))
    test_size = float(dataset_cfg.get("test_size", 0.2))
    n_test = math.ceil(total_rows * test_size)
    return max(1, total_rows - n_test)


def _apply_dataset_baseline_batch_size(run_cfg: Dict, dataset_name: str, model_name: str) -> Dict:
    model_name = canonical_model_name(model_name)
    dataset_batch_cfg = dict(
        (USER_CONFIG.get("dataset_baseline_batch_sizes") or {}).get(dataset_name, {})
    )
    if not dataset_batch_cfg:
        return run_cfg

    batch_key_by_model = {
        "ctgan": "sdv_batch_size",
        "fg_ctgan": "sdv_batch_size",
        "tabddpm": "ddpm_batch_size",
        FG_TABDDPM: "ddpm_batch_size",
    }
    batch_key = batch_key_by_model.get(model_name)
    if batch_key is None or batch_key not in dataset_batch_cfg:
        return run_cfg

    run_cfg.setdefault("baselines", {})
    run_cfg["baselines"][batch_key] = int(dataset_batch_cfg[batch_key])
    return run_cfg


def _apply_common_training_budget(run_cfg: Dict, dataset_name: str, model_name: str) -> Dict:
    model_name = canonical_model_name(model_name)
    steps_map = USER_CONFIG.get("dataset_common_train_steps", {})
    if dataset_name not in steps_map:
        return run_cfg

    target_steps = int(steps_map[dataset_name])
    run_cfg.setdefault("train", {})
    run_cfg.setdefault("baselines", {})
    run_cfg = _apply_dataset_baseline_batch_size(
        run_cfg, dataset_name=dataset_name, model_name=model_name
    )
    train_rows = _estimate_train_rows(run_cfg)

    def _steps_and_epochs(bs: int) -> tuple:
        upd = max(1, math.ceil(train_rows / bs))
        ep = max(1, math.ceil(target_steps / upd))
        return ep * upd, ep, bs

    if model_name in {"fg_tvae", "tvae"}:
        batch_size = int(run_cfg["train"].get("batch_size", 512))
        actual_steps, _, batch_size = _steps_and_epochs(batch_size)
        run_cfg.setdefault("vae", {})
        run_cfg["vae"]["steps"] = actual_steps
        run_cfg["train"]["steps"] = actual_steps
        run_cfg["train"]["batch_size"] = batch_size
    elif model_name in {FG_TABDDPM, "tabddpm"}:
        batch_size = int(
            run_cfg["baselines"].get("ddpm_batch_size", run_cfg["train"].get("batch_size", 512))
        )
        actual_steps, _, batch_size = _steps_and_epochs(batch_size)
        run_cfg.setdefault("ddpm", {})
        run_cfg["ddpm"]["steps"] = actual_steps
        run_cfg["train"]["steps"] = actual_steps
        run_cfg["train"]["batch_size"] = batch_size
    elif model_name in {"ctgan", "fg_ctgan"}:
        batch_size = int(
            run_cfg["baselines"].get("sdv_batch_size", run_cfg["train"].get("batch_size", 500))
        )
        _, epochs, batch_size = _steps_and_epochs(batch_size)
        run_cfg.setdefault("ctgan", {})
        run_cfg["ctgan"]["epochs"] = epochs
        run_cfg["ctgan"]["batch_size"] = batch_size
        run_cfg["baselines"]["sdv_epochs"] = epochs
        run_cfg["baselines"]["sdv_batch_size"] = batch_size

    return run_cfg


def _apply_task_conditioning_policy(run_cfg: Dict) -> Dict:
    """Apply safe defaults without silently changing the paired protocol."""
    run_cfg.setdefault("conditioning", {})
    run_cfg["conditioning"].setdefault("enabled", False)
    run_cfg["conditioning"].setdefault("exclude_target_from_conditioning", True)
    run_cfg["conditioning"].setdefault("ddpm_legacy_variant_specific_dim", False)
    return run_cfg


_M_FACTORS_MIN = 8
_M_FACTORS_MAX = 48


@lru_cache(maxsize=None)
def _count_csv_columns(csv_path: str) -> int:
    """Return the number of columns in a CSV (fast: reads header only)."""
    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline()
    return len(header.strip().split(","))


def _auto_m_factors(run_cfg: Dict) -> Dict:
    """Resolve automatic factors as round(0.33 * n_features), clamped to [8, 48]."""
    mcfg = run_cfg.get("model", {})
    raw = mcfg.get("m_factors")
    if raw is None:
        return run_cfg
    if str(raw).strip().lower() not in ("auto", "-1") and int(raw) > 0:
        return run_cfg

    csv_path = run_cfg.get("dataset", {}).get("csv_path")
    if not csv_path or not Path(csv_path).exists():
        return run_cfg

    n_cols = _count_csv_columns(str(csv_path))
    n_features = max(1, n_cols - 1)
    resolved = max(_M_FACTORS_MIN, min(_M_FACTORS_MAX, int(round(0.33 * n_features))))
    run_cfg["model"]["m_factors"] = resolved
    print(
        f"[auto] m_factors={resolved}  (n_features={n_features}, "
        f"range=[{_M_FACTORS_MIN}, {_M_FACTORS_MAX}])"
    )
    return run_cfg


_TRUNK_HIDDEN_MIN = 256
_TRUNK_HIDDEN_MAX = 512


def _auto_trunk_size(run_cfg: Dict) -> Dict:
    """Resolve ``trunk_hidden/trunk_layers: "auto"`` via dataset complexity."""
    mcfg = run_cfg.get("model", {})
    th_raw = mcfg.get("trunk_hidden")
    tl_raw = mcfg.get("trunk_layers")

    need_hidden = str(th_raw).strip().lower() in ("auto", "-1")
    need_layers = str(tl_raw).strip().lower() in ("auto", "-1")
    if not need_hidden and not need_layers:
        return run_cfg

    csv_path = run_cfg.get("dataset", {}).get("csv_path")
    if not csv_path or not Path(csv_path).exists():
        if need_hidden:
            run_cfg["model"]["trunk_hidden"] = _TRUNK_HIDDEN_MIN
        if need_layers:
            run_cfg["model"]["trunk_layers"] = 3
        return run_cfg

    n_features = max(1, _count_csv_columns(str(csv_path)) - 1)
    train_rows = _estimate_train_rows(run_cfg)
    task_type = str(run_cfg.get("dataset", {}).get("task_type", "")).lower()

    complexity = n_features * math.log2(max(train_rows, 2))
    base_hidden = 64 * round(math.sqrt(complexity) / 4)

    if task_type == "regression":
        base_hidden = 64 * round(base_hidden * 1.5 / 64)

    trunk_hidden = max(_TRUNK_HIDDEN_MIN, min(_TRUNK_HIDDEN_MAX, base_hidden))
    trunk_layers = 3 if trunk_hidden <= 384 else 4

    if need_hidden:
        run_cfg["model"]["trunk_hidden"] = trunk_hidden
    if need_layers:
        run_cfg["model"]["trunk_layers"] = trunk_layers

    print(
        f"[auto] trunk_hidden={trunk_hidden}, trunk_layers={trunk_layers}  "
        f"(n_features={n_features}, train_rows={train_rows}, "
        f"complexity={complexity:.0f}, task={task_type})"
    )
    return run_cfg


def main() -> None:
    base_cfg = load_yaml(Path(USER_CONFIG["base_config_path"]))
    datasets_cfg_path = Path(USER_CONFIG["datasets_config_path"])
    datasets_cfg = load_yaml(datasets_cfg_path) if datasets_cfg_path.exists() else {}

    datasets = _resolve_datasets(datasets_cfg, list(USER_CONFIG["datasets"]))
    models = [canonical_model_name(m) for m in list(USER_CONFIG["models"])]
    seeds = [int(s) for s in list(USER_CONFIG["seeds"])]

    output_root = ROOT / str(base_cfg["project"].get("output_root", "outputs"))
    results_path = output_root / "results.csv"
    results_current_path = output_root / "results_current.csv"

    rows: List[Dict] = []
    for dataset in datasets:
        for seed in seeds:
            base_run_cfg = build_config(base_cfg, datasets_cfg, dataset_name=dataset, seed=seed)
            preset_name = str(USER_CONFIG.get("preprocessing_preset", "advanced")).lower()
            if preset_name not in PREPROCESSING_PRESETS:
                raise ValueError(
                    f"Unknown preprocessing_preset '{preset_name}'. "
                    f"Available: {sorted(PREPROCESSING_PRESETS)}"
                )
            preset_cfg = PREPROCESSING_PRESETS[preset_name]
            if preset_cfg:
                base_run_cfg = merge_dict(base_run_cfg, preset_cfg)
            base_run_cfg = merge_dict(base_run_cfg, dict(USER_CONFIG.get("global_overrides", {})))
            base_run_cfg = merge_dict(
                base_run_cfg, dict((USER_CONFIG.get("dataset_overrides") or {}).get(dataset, {}))
            )

            for model_name in models:
                run_cfg = copy.deepcopy(base_run_cfg)
                run_cfg = merge_dict(
                    run_cfg, dict((USER_CONFIG.get("model_overrides") or {}).get(model_name, {}))
                )
                run_cfg = _apply_task_conditioning_policy(run_cfg)
                run_cfg = _apply_common_training_budget(
                    run_cfg, dataset_name=dataset, model_name=model_name
                )
                run_cfg = _auto_m_factors(run_cfg)
                run_cfg = _auto_trunk_size(run_cfg)
                run_dir = resolve_run_dir(
                    output_root,
                    dataset,
                    model_name,
                    seed,
                    evaluate_only=bool(USER_CONFIG.get("evaluate_only", False)),
                )
                try:
                    metrics = run_one(
                        cfg=run_cfg,
                        model_name=model_name,
                        output_dir=run_dir,
                        evaluate_only=bool(USER_CONFIG.get("evaluate_only", False)),
                        checkpoint_path=USER_CONFIG.get("checkpoint_path"),
                    )
                except Exception as e:
                    metrics = {"failed": 1.0, "error": str(e)}
                    traceback.print_exc()

                recorded_cfg = (
                    load_yaml(run_dir / "config.yaml")
                    if (run_dir / "config.yaml").exists()
                    else run_cfg
                )
                row = {
                    "dataset": dataset,
                    "model": model_name,
                    "seed": seed,
                    "init_seed": int(seed),
                    "split_seed": int(resolve_split_seed(run_cfg)),
                    "config_hash": stable_config_hash(recorded_cfg),
                    "config_family_hash": stable_config_family_hash(recorded_cfg),
                    "git_commit": get_git_commit(ROOT),
                    **flatten_metrics("", metrics),
                }
                rows.append(row)
                print(
                    f"[done] dataset={dataset} model={model_name} seed={seed} metrics_keys={len(metrics)}"
                )

    _append_or_write_results(
        results_path, rows, append=bool(USER_CONFIG.get("append_results", True))
    )
    print(f"[saved] results -> {results_path}")
    _append_or_write_results(results_current_path, rows, append=False)
    print(f"[saved] current results -> {results_current_path}")

    if bool(USER_CONFIG.get("export_tables", True)):
        used = generate_tables(results_path=results_current_path, out_dir=output_root)
        print(f"[saved] tables -> {output_root} (metrics={len(used)})")

    if bool(USER_CONFIG.get("make_figures", True)):
        fig_dir = output_root / str(USER_CONFIG.get("figures_subdir", "figures"))
        fig_cfg = dict(USER_CONFIG.get("figure_settings", {}))
        generate_all_figures(
            results_path=results_current_path,
            out_dir=fig_dir,
            runs_root=output_root,
            top_phi=int(fig_cfg.get("top_phi", 8)),
            dist_cols=int(fig_cfg.get("dist_cols", 4)),
            corr_cols=int(fig_cfg.get("corr_cols", 12)),
            manifold_max_points=int(fig_cfg.get("manifold_max_points", 2000)),
            manifold_method=str(fig_cfg.get("manifold_method", "auto")),
            formats=str(fig_cfg.get("formats", "png")),
            summary_metric=str(fig_cfg.get("summary_metric", "corr_error")),
        )
        print(f"[saved] figures -> {fig_dir}")


if __name__ == "__main__":
    main()
