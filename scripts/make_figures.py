"""Render benchmark summaries and model routing diagnostics from saved runs."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from scipy.cluster.hierarchy import linkage, leaves_list

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import TabularPreprocessor, load_dataset
from src.fg_ddpm import build_ddpm_from_config
from src.fg_vae import build_vae_from_config
from src.model import build_generator_from_config
from src.naming import FG_TABDDPM, model_name_aliases, normalize_model_name
from src.plotting import (
    plot_ablation_summary,
    plot_basis_family_heatmap,
    plot_basis_usage_histogram,
    plot_bipartite_routing,
    plot_correlation_error_heatmaps,
    plot_correlation_heatmaps,
    plot_core_metric_comparison,
    plot_dataset_summary_violin,
    plot_dcr_histogram,
    plot_distribution_small_multiples,
    plot_distributions,
    plot_efficiency_utility_grid,
    plot_factor_semantics,
    plot_feature_generation_flow,
    plot_fidelity_vs_utility_scatter,
    plot_gate_heatmap,
    plot_gate_heatmap_paper,
    plot_interpretability_panel,
    plot_manifold_overlap,
    plot_metric_radar_grid,
    plot_pareto,
    plot_phi_curves,
    plot_phi_fancy,
    plot_seed_boxplot,
    plot_seed_errorbar,
    plot_support_heatmap,
    plot_support_heatmap_binary,
    plot_support_sparsity_histogram,
    plot_top_factors_per_feature,
    plot_training_curves,
    select_top_gate_pairs,
)
from src.utils import get_device, load_checkpoint, load_yaml, resolve_split_seed


def _model_key(model_name: str) -> str:
    return normalize_model_name(model_name)


def _run_dir_candidates(runs_root: Path, dataset: str, model_name: str, seed: str) -> List[Path]:
    key = _model_key(model_name)
    names = [str(model_name), *model_name_aliases(key)]
    unique = list(dict.fromkeys(names))
    return [runs_root / str(dataset) / name / str(seed) for name in unique]


def _find_run_dir(
    runs_root: Path,
    dataset: str,
    model_name: str,
    seed: Optional[str],
    required_files: Sequence[str] = (),
) -> Optional[Path]:
    """Find canonical or historical run folders without renaming evidence."""
    if seed is None:
        candidates = (
            seed_dir
            for model_dir in _run_dir_candidates(runs_root, dataset, model_name, "")
            if model_dir.is_dir()
            for seed_dir in sorted(model_dir.iterdir(), key=lambda path: _seed_sort_key(path.name))
        )
    else:
        candidates = iter(_run_dir_candidates(runs_root, dataset, model_name, seed))
    return next(
        (
            path
            for path in candidates
            if path.is_dir() and all((path / name).exists() for name in required_files)
        ),
        None,
    )


def _iter_model_run_dirs(runs_root: Path, model_name: str):
    """Iterate historical and current runs under one canonical model name."""
    key = _model_key(model_name)
    for path in sorted(runs_root.glob("*/*/*")):
        if path.is_dir() and _model_key(path.parent.name) == key:
            yield path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--runs_root", type=str, default=str(ROOT / "outputs"))
    parser.add_argument("--top_phi", type=int, default=8)
    parser.add_argument(
        "--dist_cols",
        type=int,
        default=4,
        help="Number of continuous columns used for KDE/corr figures.",
    )
    parser.add_argument(
        "--corr_cols", type=int, default=12, help="Max number of columns in corr heatmaps."
    )
    parser.add_argument(
        "--manifold_max_points",
        type=int,
        default=2000,
        help="Max samples per domain for UMAP/t-SNE.",
    )
    parser.add_argument(
        "--manifold_method", type=str, default="auto", choices=["auto", "umap", "tsne"]
    )
    parser.add_argument(
        "--formats", type=str, default="png", help="Comma separated output formats."
    )
    parser.add_argument(
        "--summary_metric",
        type=str,
        default="corr_error",
        help="Metric for summary stability plots.",
    )
    return parser.parse_args()


def _load_fg_generator(run_dir: Path):
    cfg = load_yaml(run_dir / "config.yaml")
    pre = TabularPreprocessor.load(run_dir / "preprocessor.pkl")
    device = get_device(str(cfg.get("project", {}).get("device", "auto")))
    gen = build_generator_from_config(cfg, pre, device=device).to(device)
    ckpt = load_checkpoint(run_dir / "checkpoint.pt", map_location="cpu")
    try:
        gen.load_state_dict(ckpt["generator"], strict=True)
    except RuntimeError:
        state = dict(ckpt["generator"])
        if gen.trunk_skip is not None:
            weight = state.get("trunk_skip.weight")
            if weight is None or tuple(weight.shape) != tuple(gen.trunk_skip.weight.shape):
                gen.trunk_skip.weight.data.zero_()
                if gen.trunk_skip_scale is not None:
                    gen.trunk_skip_scale.data.zero_()
                state.pop("trunk_skip.weight", None)
                state.pop("trunk_skip_scale", None)
        gen.load_state_dict(state, strict=False)
    if ckpt.get("ema") is not None:
        shadow = ckpt["ema"]["shadow"]
        for name, p in gen.named_parameters():
            if name in shadow:
                p.data.copy_(shadow[name].to(p.device))
    gen.eval()
    return gen


def _load_ctgan_fg_decoder(run_dir: Path):
    """Load FG-CTGAN generator and return its inner FG decoder."""
    from src.ctgan_fg import FGCTGANGenerator

    cfg = load_yaml(run_dir / "config.yaml")
    device = get_device(str(cfg.get("project", {}).get("device", "auto")))
    ckpt = load_checkpoint(run_dir / "checkpoint.pt", map_location="cpu")
    transformer = ckpt["transformer"]
    data_dim = ckpt["data_dim"]
    embedding_dim = ckpt["embedding_dim"]
    cond_dim = ckpt["cond_dim"]
    model_cfg = cfg.get("model", {})
    gen = FGCTGANGenerator(
        embedding_dim=embedding_dim,
        cond_dim=cond_dim,
        data_dim=data_dim,
        transformer=transformer,
        model_cfg=model_cfg,
    ).to(device)
    gen.load_state_dict(ckpt["generator_state_dict"], strict=False)
    if ckpt.get("ema") is not None:
        shadow = ckpt["ema"].get("shadow", {})
        for name, p in gen.named_parameters():
            if name in shadow:
                p.data.copy_(shadow[name].to(p.device))
    gen.eval()
    return gen.decoder


def _load_fg_decoder(run_dir: Path, model_type: str):
    """Load the FG decoder from a GAN / VAE / DDPM run directory.

    Returns the decoder module (with gate_logits, etc.) regardless of
    the wrapper model type.
    """
    model_type = _model_key(model_type)
    if model_type == "fg_tvae":
        return _load_vae_decoder(run_dir)
    if model_type == FG_TABDDPM:
        return _load_ddpm_decoder(run_dir)
    if model_type == "fg_ctgan":
        return _load_ctgan_fg_decoder(run_dir)
    return _load_fg_generator(run_dir)


def _load_vae_decoder(run_dir: Path):
    """Load VAE model and return its decoder for visualization."""
    cfg = load_yaml(run_dir / "config.yaml")
    device = get_device(str(cfg.get("project", {}).get("device", "auto")))
    ckpt = load_checkpoint(run_dir / "checkpoint.pt", map_location="cpu")
    variant = str(cfg.get("model", {}).get("variant", "")).lower()
    if variant == "tvae":
        from src.tvae_official import build_official_tvae

        transformer = ckpt["transformer"]
        model = build_official_tvae(transformer, cfg, device=device)
        model.load_state_dict(ckpt["model"], strict=False)
        model.eval()
        return model.decoder

    vae_pre = run_dir / "vae_preprocessor.pkl"
    if vae_pre.exists():
        from src.ctgan_core import DataTransformerAdapter

        pre = DataTransformerAdapter.load(vae_pre)
    else:
        pre = TabularPreprocessor.load(run_dir / "preprocessor.pkl")
    model = build_vae_from_config(cfg, pre, device=device)
    model.load_state_dict(ckpt["model"], strict=False)
    if ckpt.get("ema") is not None:
        shadow = ckpt["ema"]["shadow"]
        for name, param in model.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(param.device))
    model.eval()
    return model.decoder


def _load_ddpm_decoder(run_dir: Path):
    """Load DDPM model and return its denoiser decoder for visualization."""
    cfg = load_yaml(run_dir / "config.yaml")
    ddpm_pre_path = run_dir / "ddpm_preprocessor.pkl"
    if ddpm_pre_path.exists():
        from src.tabddpm_preprocessor import TabDDPMPreprocessor

        pre = TabDDPMPreprocessor.load(ddpm_pre_path)
    else:
        pre = TabularPreprocessor.load(run_dir / "preprocessor.pkl")
    device = get_device(str(cfg.get("project", {}).get("device", "auto")))
    model = build_ddpm_from_config(cfg, pre, device=device)
    ckpt = load_checkpoint(run_dir / "checkpoint.pt", map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    if ckpt.get("ema") is not None:
        shadow = ckpt["ema"]["shadow"]
        for name, param in model.denoiser.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(param.device))
    model.eval()
    return model.denoiser.decoder


def _parse_formats(raw: str):
    fmts = [f.strip().lower() for f in str(raw).split(",") if f.strip()]
    valid = [f for f in fmts if f in {"png", "pdf", "svg"}]
    return valid or ["png"]


def _for_each_format(out_dir: Path, stem: str, formats, render_fn):
    for fmt in formats:
        render_fn(out_dir / f"{stem}.{fmt}")


def _paper_defaults():
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    return cfg.get("paper", {})


def _infer_dataset_task_type(results_df: pd.DataFrame, runs_root: Path, dataset: str) -> str:
    """Infer task type (regression / binary / multi) from any available run config."""
    subset = results_df[results_df["dataset"].astype(str) == str(dataset)]
    for _, row in subset.iterrows():
        run_dir = _find_run_dir(
            runs_root,
            dataset,
            str(row.get("model", "")),
            str(row.get("seed", "")),
            required_files=("config.yaml",),
        )
        if run_dir is not None:
            try:
                cfg = load_yaml(run_dir / "config.yaml")
                tt = cfg.get("dataset", {}).get("task_type", "")
                if tt:
                    return str(tt).lower()
            except Exception:
                continue
    # Fallback: infer from available metric columns
    if "tstr_r2" in results_df.columns and subset["tstr_r2"].notna().any():
        return "regression"
    if "tstr_auc" in results_df.columns and subset["tstr_auc"].notna().any():
        return "binary"
    return ""


def _select_run_dir(
    results_df: pd.DataFrame, runs_root: Path, dataset: str, model: str
) -> Optional[Path]:
    model_key = _model_key(model)
    subset = results_df[
        (results_df["dataset"].astype(str) == str(dataset))
        & (results_df["model"].map(_model_key) == model_key)
    ]
    if subset.empty:
        return None
    if "seed" not in subset.columns:
        return None
    try:
        seed = str(sorted(subset["seed"].astype(str).tolist())[0])
    except Exception:
        return None
    for run_dir in _run_dir_candidates(runs_root, dataset, model, seed):
        if run_dir.exists():
            return run_dir
    return None


def _seed_sort_key(seed_value) -> tuple[int, str]:
    text = str(seed_value)
    try:
        return (0, f"{int(text):012d}")
    except Exception:
        return (1, text)


def _select_shared_seed(results_df: pd.DataFrame, dataset: str, model_names) -> Optional[str]:
    if "seed" not in results_df.columns:
        return None
    sub = results_df[results_df["dataset"].astype(str) == str(dataset)].copy()
    if sub.empty:
        return None
    sub["model"] = sub["model"].map(_model_key)
    sub["seed"] = sub["seed"].astype(str)
    target_models = {_model_key(m) for m in model_names}
    if target_models:
        sub = sub[sub["model"].isin(target_models)]
    if sub.empty:
        return None

    candidates = []
    for seed, g in sub.groupby("seed", dropna=False):
        present_models = set(g["model"].map(_model_key))
        overlap = len(present_models & target_models) if target_models else len(present_models)
        candidates.append((int(overlap), str(seed)))
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda item: (-item[0], _seed_sort_key(item[1])))
    return candidates[0][1]


def _default_numeric_columns(df: pd.DataFrame, max_cols: int) -> list[str]:
    cols = []
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        valid = numeric.notna().sum()
        if valid < max(10, int(0.7 * len(df))):
            continue
        if numeric.dropna().nunique() < 2:
            continue
        cols.append(str(col))
    return cols[: max(0, int(max_cols))]


def _select_plot_columns(bundle: Dict, max_cols: int) -> list[str]:
    real_test_df = bundle["test_df"]
    pre = bundle.get("preprocessor")
    candidates = []
    if pre is not None:
        candidates = list(getattr(pre, "original_continuous_cols", []) or [])
    candidates = [c for c in candidates if c in real_test_df.columns]
    if len(candidates) >= 2:
        return candidates[: max(0, int(max_cols))]
    return _default_numeric_columns(real_test_df, max_cols=max_cols)


def _load_multimodel_dataset_data(results_df: pd.DataFrame, runs_root: Path, model_names):
    if "dataset" not in results_df.columns:
        return {}
    out = {}
    dataset_cache = {}
    ordered_models = [_model_key(m) for m in model_names]
    for dataset in sorted(results_df["dataset"].astype(str).drop_duplicates().tolist()):
        chosen_seed = _select_shared_seed(results_df, dataset=dataset, model_names=ordered_models)
        if chosen_seed is None:
            continue
        synth_by_model = {}
        bundle = None
        for model_name in ordered_models:
            run_dir = None
            for candidate_dir in _run_dir_candidates(
                runs_root, dataset, model_name, str(chosen_seed)
            ):
                if candidate_dir.exists():
                    run_dir = candidate_dir
                    break
            if run_dir is None:
                continue
            sample_path = run_dir / "samples.csv"
            cfg_path = run_dir / "config.yaml"
            if not sample_path.exists() or not cfg_path.exists():
                continue
            cfg = load_yaml(cfg_path)
            seed = resolve_split_seed(cfg)
            cache_key = (str(dataset), int(seed))
            if cache_key not in dataset_cache:
                dataset_cache[cache_key] = load_dataset(
                    cfg["dataset"],
                    seed=seed,
                    preprocessing_cfg=cfg.get("preprocessing"),
                )
            bundle = dataset_cache[cache_key]
            synth_by_model[_model_key(model_name)] = pd.read_csv(sample_path)
        if bundle is not None and synth_by_model:
            out[str(dataset)] = {
                "seed": str(chosen_seed),
                "bundle": bundle,
                "synth_by_model": synth_by_model,
            }
    return out


def _collect_utility_metrics(results_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    task_metrics = ["auc", "f1", "acc", "r2", "rmse", "mae"]
    backend_labels = {
        "logreg": "LogReg",
        "mlp": "MLP",
        "xgb": "XGB",
    }
    rows = []
    for metric in task_metrics:
        base_col = f"{prefix}_{metric}"
        if base_col in results_df.columns:
            tmp = results_df[["dataset", "model", base_col]].copy()
            tmp["backend"] = backend_labels["logreg"]
            tmp["metric"] = metric.upper()
            tmp["score"] = pd.to_numeric(tmp[base_col], errors="coerce")
            rows.append(tmp[["dataset", "model", "backend", "metric", "score"]])
        for backend in ["mlp", "xgb"]:
            col = f"{prefix}_{backend}_{metric}"
            if col not in results_df.columns:
                continue
            tmp = results_df[["dataset", "model", col]].copy()
            tmp["backend"] = backend_labels[backend]
            tmp["metric"] = metric.upper()
            tmp["score"] = pd.to_numeric(tmp[col], errors="coerce")
            rows.append(tmp[["dataset", "model", "backend", "metric", "score"]])
    if not rows:
        return pd.DataFrame(columns=["dataset", "model", "backend", "metric", "score"])
    return pd.concat(rows, axis=0, ignore_index=True).dropna(subset=["score"])


def plot_utility_summary(results_df: pd.DataFrame, out_path: Path, prefix: str = "tstr") -> None:
    """Grouped utility barplots for TSTR backends."""
    df_melt = _collect_utility_metrics(results_df, prefix=prefix)
    if df_melt.empty:
        return
    df_mean = (
        df_melt.groupby(["dataset", "model", "backend", "metric"], dropna=False)["score"]
        .mean()
        .reset_index()
    )
    if df_mean.empty:
        return

    # TRTR reference baseline (train-on-real, test-on-real)
    ref_prefix = "trtr" if prefix == "tstr" else prefix
    ref_melt = _collect_utility_metrics(results_df, prefix=ref_prefix)
    ref_mean = (
        (
            ref_melt.groupby(["dataset", "backend", "metric"], dropna=False)["score"]
            .mean()
            .reset_index()
        )
        if not ref_melt.empty
        else pd.DataFrame(columns=["dataset", "backend", "metric", "score"])
    )

    metric_order = [
        metric
        for metric in ["AUC", "F1", "ACC", "R2", "RMSE", "MAE"]
        if metric in df_mean["metric"].unique()
    ]
    dataset_order = list(dict.fromkeys(df_mean["dataset"].astype(str).tolist()))
    model_order = list(dict.fromkeys(df_mean["model"].astype(str).tolist()))
    backend_order = [
        backend for backend in ["LogReg", "MLP", "XGB"] if backend in df_mean["backend"].unique()
    ]
    metric_direction = {
        "AUC": "higher better",
        "F1": "higher better",
        "ACC": "higher better",
        "R2": "higher better",
        "RMSE": "lower better",
        "MAE": "lower better",
    }

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(
        nrows=len(dataset_order),
        ncols=len(metric_order),
        figsize=(4.1 * max(1, len(metric_order)), 3.5 * max(1, len(dataset_order))),
        squeeze=False,
    )

    legend_handles = None
    legend_labels = None
    for row_idx, dataset in enumerate(dataset_order):
        for col_idx, metric in enumerate(metric_order):
            ax = axes[row_idx][col_idx]
            subset = df_mean[(df_mean["dataset"] == dataset) & (df_mean["metric"] == metric)]
            if subset.empty:
                ax.axis("off")
                continue

            sns.barplot(
                data=subset,
                x="backend",
                y="score",
                hue="model",
                order=backend_order,
                hue_order=model_order,
                palette="Set2",
                errorbar=None,
                ax=ax,
            )

            ref_subset = ref_mean[(ref_mean["dataset"] == dataset) & (ref_mean["metric"] == metric)]
            for backend_idx, backend in enumerate(backend_order):
                ref_score = pd.to_numeric(
                    ref_subset.loc[ref_subset["backend"] == backend, "score"],
                    errors="coerce",
                ).dropna()
                if ref_score.empty:
                    continue
                ax.hlines(
                    float(ref_score.iloc[0]),
                    backend_idx - 0.35,
                    backend_idx + 0.35,
                    color="black",
                    linestyle="--",
                    linewidth=1.5,
                )

            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()
            if ax.legend_ is not None:
                ax.legend_.remove()

            if row_idx == 0:
                ax.set_title(f"{metric}\n{metric_direction.get(metric, '')}", fontweight="bold")
            else:
                ax.set_title("")
            ax.set_xlabel("Downstream Model")
            ax.set_ylabel(dataset if col_idx == 0 else "")
            ax.tick_params(axis="x", rotation=0)
            ax.margins(y=0.15)
            if metric == "R2":
                ax.axhline(0.0, color="#888888", linewidth=0.9, linestyle=":")

    if legend_handles is None:
        plt.close(fig)
        return
    legend_handles = list(legend_handles) + [
        Line2D([0], [0], color="black", linestyle="--", linewidth=1.5)
    ]
    legend_labels = list(legend_labels) + ["TRTR Reference"]
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(6, len(legend_labels)),
        frameon=False,
    )
    fig.suptitle(f"{prefix.upper()} Utility Comparison", y=1.07, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_privacy_summary(results_df: pd.DataFrame, out_path: Path) -> None:
    """Dataset-level privacy / memorization summary for appendix use."""
    required = {"dataset", "model"}
    metric_meta = [
        ("privacy_dcr_mean", "DCR Mean", "higher safer"),
        ("privacy_dcr_5th_percentile", "DCR P5", "higher safer"),
        ("privacy_exact_match_rate", "Exact Match Rate", "lower better"),
        ("privacy_nndr_below1_rate", "NNDR < 1 Rate", "lower better"),
        ("privacy_dcr_holdout_ratio", "DCR Train/Test Ratio", "near 1 safer"),
    ]
    if not required.issubset(results_df.columns):
        return
    available = [item for item in metric_meta if item[0] in results_df.columns]
    if not available:
        return

    cols = ["dataset", "model"] + [name for name, _, _ in available]
    df = results_df[cols].copy()
    for name, _, _ in available:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[name for name, _, _ in available], how="all")
    if df.empty:
        return

    agg = df.groupby(["dataset", "model"], as_index=False)[[name for name, _, _ in available]].mean(
        numeric_only=True
    )
    if agg.empty:
        return

    dataset_order = list(dict.fromkeys(agg["dataset"].astype(str).tolist()))
    model_order = list(dict.fromkeys(agg["model"].astype(str).tolist()))
    palette = sns.color_palette("Set2", n_colors=max(1, len(model_order)))

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(
        1,
        len(available),
        figsize=(5.1 * len(available), 4.8),
        squeeze=False,
    )

    legend_handles = None
    legend_labels = None
    for ax, (metric_col, label, direction) in zip(axes.ravel(), available):
        sub = agg[["dataset", "model", metric_col]].dropna(subset=[metric_col]).copy()
        if sub.empty:
            ax.axis("off")
            continue
        sns.barplot(
            data=sub,
            x="dataset",
            y=metric_col,
            hue="model",
            order=dataset_order,
            hue_order=model_order,
            palette=palette,
            errorbar=None,
            ax=ax,
        )
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
        if ax.legend_ is not None:
            ax.legend_.remove()
        ax.set_title(f"{label}\n{direction}", fontweight="bold")
        ax.set_xlabel("Dataset")
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=20)
        if metric_col == "privacy_exact_match_rate":
            ymax = float(sub[metric_col].max()) if len(sub) else 0.0
            ax.set_ylim(0.0, max(0.01, ymax * 1.25 + 1e-4))
            if ymax <= 1e-12:
                ax.text(
                    0.5,
                    0.92,
                    "All runs at 0",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=9,
                    color="#555555",
                )

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=min(6, len(legend_labels)),
            frameon=False,
        )
    fig.suptitle("Privacy / Memorization Summary", y=1.08, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# Marginal and dependency fidelity
# ======================================================================

_FIG3_MODEL_COLORS = {
    "Real": "#000000",
    "fg_ctgan": "#1b6fa8",
    "fg_tvae": "#1f77b4",
    FG_TABDDPM: "#005f73",
    "baseline": "#d45e00",
}

_FG_HERO_PREF = ["fg_ctgan", "fg_tvae", FG_TABDDPM]

_MODEL_DISPLAY_MAP = {
    "fg_ctgan": "FG-CTGAN",
    "fg_tvae": "FG-TVAE",
    FG_TABDDPM: "FG-TabDDPM",
}

_FIG3_DATASETS = [
    {"name": "bank_marketing", "label": "Bank Marketing (cls)"},
    {"name": "covertype", "label": "Covertype (cls)"},
    {"name": "oulad", "label": "OULAD (cls)"},
    {"name": "year_prediction_msd", "label": "Year Prediction (reg)"},
]

_FIG3_TASK_PRIORITIES = {
    "classification": ["bank_marketing", "covertype", "oulad", "amazon_access"],
    "regression": ["year_prediction_msd", "nyc_airbnb", "house_sales"],
}

_BASIS_FAMILY_ORDER = ["chebyshev", "fourier", "piecewise_linear"]
_BASIS_FAMILY_COLORS = {
    "chebyshev": "#4C72B0",
    "fourier": "#55A868",
    "piecewise_linear": "#C44E52",
}


def _select_representative_features(
    real_df: pd.DataFrame,
    continuous_cols: Sequence[str],
    n: int = 3,
) -> List[str]:
    """Select *n* high-variance, non-constant continuous features."""
    variances = {}
    for col in continuous_cols:
        if col not in real_df.columns:
            continue
        vals = pd.to_numeric(real_df[col], errors="coerce").dropna()
        if vals.nunique() < 3:
            continue
        variances[col] = float(vals.var())
    ranked = sorted(variances, key=variances.get, reverse=True)
    return ranked[:n]


def _pick_strongest_baseline(
    results_df: pd.DataFrame,
    dataset: str,
    candidates: Sequence[str] = ("ctgan", "tvae", "tabddpm"),
) -> Optional[str]:
    """Return baseline model with lowest corr_error; fall back to sdmetrics."""
    sub = results_df[
        (results_df["dataset"].astype(str) == dataset)
        & (results_df["model"].astype(str).str.lower().isin([c.lower() for c in candidates]))
    ].copy()
    if sub.empty:
        return None
    sub["model"] = sub["model"].astype(str).str.lower()
    if "corr_error" in sub.columns:
        valid = sub.dropna(subset=["corr_error"])
        if not valid.empty:
            best_idx = valid["corr_error"].astype(float).idxmin()
            return str(valid.loc[best_idx, "model"])
    if "sdmetrics_overall" in sub.columns:
        valid = sub.dropna(subset=["sdmetrics_overall"])
        if not valid.empty:
            best_idx = valid["sdmetrics_overall"].astype(float).idxmax()
            return str(valid.loc[best_idx, "model"])
    return str(sub.iloc[0]["model"])


def _can_kde_fig3(values) -> bool:
    arr = np.asarray(values, dtype=float)
    return arr.size >= 10 and float(np.nanstd(arr)) > 1e-12


def generate_figure3(
    results_df: pd.DataFrame,
    runs_root: Path,
    out_dir: Path,
) -> None:
    """Compare marginal and dependency fidelity with per-task dataset rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_info: Dict = {"datasets": {}}

    preferred_candidates = []
    for ds_cfg in _FIG3_DATASETS:
        ds_name = ds_cfg["name"]
        sub = results_df[results_df["dataset"].astype(str) == ds_name]
        if sub.empty:
            print(f"[fig3] dataset '{ds_name}' not in results.csv — skipping")
            continue
        models_present = set(sub["model"].map(_model_key))
        if not any(m in models_present for m in _FG_HERO_PREF):
            print(f"[fig3] no FG representative model available for '{ds_name}' - skipping")
            continue
        task_type = _infer_dataset_task_type(results_df, runs_root, ds_name)
        task_group = (
            "classification" if task_type in ("binary", "multi", "classification") else "regression"
        )
        preferred_candidates.append({**ds_cfg, "task_group": task_group})

    row_specs = []
    for task_group in ("classification", "regression"):
        chosen = None
        for ds_name in _FIG3_TASK_PRIORITIES[task_group]:
            chosen = next(
                (
                    cfg
                    for cfg in preferred_candidates
                    if cfg["name"] == ds_name and cfg["task_group"] == task_group
                ),
                None,
            )
            if chosen is not None:
                break
        if chosen is None:
            chosen = next(
                (cfg for cfg in preferred_candidates if cfg["task_group"] == task_group), None
            )
        if chosen is not None and chosen["name"] not in {item["name"] for item in row_specs}:
            row_specs.append(chosen)

    if not row_specs:
        # Fallback: use the first two usable datasets if task split is unavailable.
        for ds_name in sorted(results_df["dataset"].astype(str).unique()):
            sub = results_df[results_df["dataset"].astype(str) == ds_name]
            models_present = set(sub["model"].map(_model_key))
            if not any(m in models_present for m in _FG_HERO_PREF):
                continue
            tt = _infer_dataset_task_type(results_df, runs_root, ds_name)
            label_tt = (
                "classification" if tt in ("binary", "multi", "classification") else "regression"
            )
            row_specs.append(
                {"name": ds_name, "label": f"{ds_name} ({label_tt})", "task_group": label_tt}
            )
            if len(row_specs) >= 2:
                break

    if not row_specs:
        print("[fig3] no usable datasets found — skipping Figure 3")
        return

    n_rows = len(row_specs)
    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(10.4, 3.2 * n_rows + 0.9),
        gridspec_kw={"width_ratios": [1, 1, 1, 1.15]},
    )
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    sns.set_theme(style="ticks", context="paper", font_scale=0.9)
    plt.rcParams["font.family"] = "serif"

    _LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]

    for row_idx, ds_cfg in enumerate(row_specs):
        ds_name = ds_cfg["name"]
        ds_label = ds_cfg["label"]

        # --- Determine models to plot: 3 FG variants + strongest baseline ---
        sub = results_df[results_df["dataset"].astype(str) == ds_name]
        models_present = sorted(sub["model"].map(_model_key).unique())
        fg_models = [m for m in ["fg_ctgan", "fg_tvae", FG_TABDDPM] if m in models_present]
        best_baseline = _pick_strongest_baseline(results_df, ds_name)
        plot_models = list(dict.fromkeys(fg_models + ([best_baseline] if best_baseline else [])))
        if len(plot_models) < 2:
            fallback_order = [
                "fg_ctgan",
                "fg_tvae",
                FG_TABDDPM,
                "ctgan",
                "tvae",
                "tabddpm",
            ]
            plot_models = [m for m in fallback_order if m in models_present][:4]
        if not plot_models:
            print(f"[fig3] no models for '{ds_name}' — skipping row")
            continue

        # --- Find a shared seed & load real data ---
        seed_str = _select_shared_seed(results_df, ds_name, plot_models)
        if seed_str is None:
            seed_str = _select_shared_seed(results_df, ds_name, plot_models[:1])
        if seed_str is None:
            print(f"[fig3] no shared seed for '{ds_name}' — skipping row")
            continue

        # Load real data from any available run config
        bundle = None
        for mdl in list(dict.fromkeys(plot_models + _FG_HERO_PREF)):
            run_dir = None
            for candidate_dir in _run_dir_candidates(runs_root, ds_name, mdl, str(seed_str)):
                if candidate_dir.exists():
                    run_dir = candidate_dir
                    break
            if run_dir is None:
                continue
            cfg_path = run_dir / "config.yaml"
            if cfg_path.exists():
                cfg = load_yaml(cfg_path)
                try:
                    bundle = load_dataset(
                        cfg["dataset"],
                        seed=resolve_split_seed(cfg),
                        preprocessing_cfg=cfg.get("preprocessing"),
                    )
                except Exception as e:
                    print(f"[fig3] failed to load data for {ds_name}/{mdl}: {e}")
                break
        if bundle is None:
            print(f"[fig3] cannot load real data for '{ds_name}' — skipping row")
            continue

        real_test_df = bundle["test_df"]
        pre = bundle["preprocessor"]
        cont_cols = list(getattr(pre, "original_continuous_cols", []) or [])
        cont_cols = [c for c in cont_cols if c in real_test_df.columns]

        # Select 3 representative features
        feat3 = _select_representative_features(real_test_df, cont_cols, n=3)
        if len(feat3) < 1:
            feat3 = cont_cols[:3]
        print(f"[fig3] {ds_name}: selected features = {feat3}")
        meta_info["datasets"][ds_name] = {
            "features": feat3,
            "plot_models": plot_models,
            "seed": seed_str,
        }

        axes[row_idx, 0].text(
            0.0,
            1.16,
            ds_label,
            transform=axes[row_idx, 0].transAxes,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

        # Load synthetic samples
        synth_map: Dict[str, pd.DataFrame] = {}
        for mdl in plot_models:
            sample_path = None
            for candidate_dir in _run_dir_candidates(runs_root, ds_name, mdl, str(seed_str)):
                candidate_path = candidate_dir / "samples.csv"
                if candidate_path.exists():
                    sample_path = candidate_path
                    break
            if sample_path is not None:
                synth_map[mdl] = pd.read_csv(sample_path)
                print(f"[fig3] {ds_name}: loaded {mdl} samples from {sample_path}")
            else:
                print(f"[fig3] {ds_name}: no samples for {mdl}")

        # --- Columns 0-2: KDE distribution plots ---
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            if col_idx < len(feat3):
                feat = feat3[col_idx]
                real_vals = pd.to_numeric(real_test_df[feat], errors="coerce").dropna().to_numpy()

                # Real distribution
                if _can_kde_fig3(real_vals):
                    sns.kdeplot(x=real_vals, ax=ax, color="#000000", linewidth=1.8, zorder=5)
                elif real_vals.size > 0:
                    ax.hist(
                        real_vals,
                        bins=40,
                        density=True,
                        color="#000000",
                        histtype="step",
                        linewidth=1.8,
                    )

                # Model distributions — use distinct linestyles
                model_draw_order = plot_models
                for mdl_idx, mdl in enumerate(model_draw_order):
                    if mdl not in synth_map:
                        continue
                    sdf = synth_map[mdl]
                    if feat not in sdf.columns:
                        continue
                    synth_vals = pd.to_numeric(sdf[feat], errors="coerce").dropna().to_numpy()
                    color = _FIG3_MODEL_COLORS.get(
                        mdl, _FIG3_MODEL_COLORS.get("baseline", "#d45e00")
                    )
                    lw = 1.3
                    ls = _LINESTYLES[mdl_idx % len(_LINESTYLES)]
                    if _can_kde_fig3(synth_vals):
                        sns.kdeplot(
                            x=synth_vals, ax=ax, color=color, linewidth=lw, linestyle=ls, zorder=3
                        )
                    elif synth_vals.size > 0:
                        ax.hist(
                            synth_vals,
                            bins=40,
                            density=True,
                            histtype="step",
                            color=color,
                            linewidth=lw,
                        )

                # Truncate long feature names to avoid title overlap
                feat_display = feat if len(feat) <= 18 else feat[:16] + "…"
                ax.set_title(feat_display, fontsize=7, pad=3)
            else:
                ax.axis("off")

            # Axis cleanup
            ax.set_xlabel("")
            if col_idx == 0:
                ax.set_ylabel("Density", fontsize=7)
            else:
                ax.set_ylabel("")
            ax.tick_params(labelsize=6, axis="both")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(22)
                lbl.set_ha("right")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", alpha=0.12, linewidth=0.5)

        # --- Column 3: Dependency fidelity bar chart ---
        ax_dep = axes[row_idx, 3]
        dep_sub = results_df[
            (results_df["dataset"].astype(str) == ds_name)
            & (results_df["model"].astype(str).str.lower().isin(plot_models))
        ].copy()
        dep_sub["model"] = dep_sub["model"].astype(str).str.lower()

        if "corr_error" in dep_sub.columns and dep_sub["corr_error"].notna().any():
            agg = dep_sub.groupby("model")["corr_error"].agg(["mean", "std"]).reindex(plot_models)
            _SHORT_LABELS = {
                "fg_ctgan": "FG-CT",
                "fg_tvae": "FG-TV",
                "fg_ddpm": "FG-TabDD",
                "ctgan": "CT",
                "tvae": "TV",
                "tabddpm": "DD",
            }
            bar_labels = [_SHORT_LABELS.get(m, m[:6].upper()) for m in plot_models]
            bar_colors = [
                _FIG3_MODEL_COLORS.get(m, _FIG3_MODEL_COLORS["baseline"]) for m in plot_models
            ]
            y_vals = agg["mean"].values.astype(float)
            y_err = agg["std"].fillna(0).values.astype(float)
            x_pos = np.arange(len(plot_models))

            ax_dep.bar(
                x_pos,
                y_vals,
                yerr=y_err if y_err.sum() > 0 else None,
                color=bar_colors,
                edgecolor="black",
                linewidth=0.4,
                width=0.65,
                capsize=2,
                zorder=3,
            )
            ax_dep.set_xticks(x_pos)
            ax_dep.set_xticklabels(bar_labels, fontsize=6, rotation=20, ha="right")
            ax_dep.set_ylabel("Corr. Error ↓", fontsize=7)
            ax_dep.set_title("Dependency Fidelity", fontsize=7.5, pad=4)
            ax_dep.tick_params(labelsize=6)
            ax_dep.spines["top"].set_visible(False)
            ax_dep.spines["right"].set_visible(False)
            ax_dep.grid(axis="y", alpha=0.2, linewidth=0.5)
        else:
            ax_dep.text(
                0.5,
                0.5,
                "No corr_error\ndata",
                transform=ax_dep.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="gray",
            )
            ax_dep.axis("off")

    # --- Shared legend at top ---
    legend_elements = [
        Line2D([0], [0], color="#000000", linewidth=1.8, label="Real"),
    ]
    _all_model_labels = {
        "fg_ctgan": "FG-CTGAN",
        "fg_tvae": "FG-TVAE",
        "fg_ddpm": "FG-TabDDPM",
        "ctgan": "CTGAN",
        "tvae": "TVAE",
        "tabddpm": "TabDDPM",
    }
    # Determine line style for each model in legend
    _MODEL_ORDER_LEG = ["fg_ctgan", "fg_tvae", "fg_ddpm", "ctgan", "tvae", "tabddpm"]
    used_models = set()
    for ds_info in meta_info["datasets"].values():
        used_models.update(ds_info.get("plot_models", []))
    for mdl_idx, model_name in enumerate(_MODEL_ORDER_LEG):
        if model_name in used_models:
            color = _FIG3_MODEL_COLORS.get(model_name, _FIG3_MODEL_COLORS["baseline"])
            ls = _LINESTYLES[mdl_idx % len(_LINESTYLES)] if mdl_idx < len(_LINESTYLES) else "-"
            legend_elements.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linewidth=1.3,
                    linestyle=ls,
                    label=_all_model_labels.get(model_name, model_name.upper()),
                )
            )

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=min(len(legend_elements), 5),
        frameon=False,
        fontsize=7,
        handlelength=2.2,
    )

    fig.subplots_adjust(top=0.84, hspace=0.72, wspace=0.38, left=0.08, right=0.98)

    # Save
    for ext in ("png", "pdf"):
        out_path = out_dir / f"figure3_marginal_dependency.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"[fig3] saved {out_path}")
    plt.close(fig)

    # Save metadata JSON
    meta_path = out_dir / "figure3_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta_info, f, indent=2, default=str)
    print(f"[fig3] metadata saved to {meta_path}")


# ======================================================================
# Cross-paradigm fidelity–utility tradeoff
# ======================================================================

_FIG4_CLS_DATASETS = [
    "bank_marketing",
    "default_credit_card_clients",
    "diabetes_hospital",
    "covertype",
    "oulad",
    "amazon_access",
]
_FIG4_REG_DATASETS = ["house_sales", "year_prediction_msd", "nyc_airbnb"]

_FIG4_MODELS = {
    "fg_ctgan": {"family": "FG", "paradigm": "CTGAN"},
    "fg_tvae": {"family": "FG", "paradigm": "TVAE"},
    "fg_ddpm": {"family": "FG", "paradigm": "DDPM"},
    "ctgan": {"family": "Baseline", "paradigm": "GAN"},
    "tvae": {"family": "Baseline", "paradigm": "VAE"},
    "tabddpm": {"family": "Baseline", "paradigm": "DDPM"},
}

_FIG4_FAMILY_COLORS = {
    "FG": "#1b6fa8",
    "Baseline": "#b03a2e",
}

_FIG4_PARADIGM_MARKERS = {
    "GAN": "o",
    "VAE": "^",
    "DDPM": "s",
}


def _get_utility_col_cls(results_df: pd.DataFrame) -> Optional[str]:
    """Pick best available classification utility column."""
    # Priority: tstr_auc > tstr_xgb_auc > tstr_f1 > tstr_xgb_f1 > tstr_acc
    for col in ["tstr_auc", "tstr_xgb_auc", "tstr_f1", "tstr_xgb_f1", "tstr_acc", "tstr_xgb_acc"]:
        if col in results_df.columns and results_df[col].notna().any():
            return col
    return None


def _get_utility_col_reg(results_df: pd.DataFrame) -> Optional[str]:
    """Pick best available regression utility column."""
    # Priority: tstr_r2 > tstr_xgb_r2
    for col in ["tstr_r2", "tstr_xgb_r2"]:
        if col in results_df.columns and results_df[col].notna().any():
            return col
    return None


def _utility_axis_label(col: Optional[str]) -> str:
    mapping = {
        "tstr_auc": "TSTR AUC ↑",
        "tstr_xgb_auc": "TSTR XGB AUC ↑",
        "tstr_f1": "TSTR F1 ↑",
        "tstr_xgb_f1": "TSTR XGB F1 ↑",
        "tstr_acc": "TSTR Accuracy ↑",
        "tstr_xgb_acc": "TSTR XGB Accuracy ↑",
        "tstr_r2": "TSTR R² ↑",
        "tstr_xgb_r2": "TSTR XGB R² ↑",
    }
    return mapping.get(col, "Utility ↑") if col else "Utility ↑"


def _simple_repel_labels(ax, texts_xy_labels, fontsize=7):
    """Minimal label placement that avoids overlaps using data-coordinate-aware spacing."""
    if not texts_xy_labels:
        return
    # Compute data range for relative thresholds
    xs = [t[0] for t in texts_xy_labels]
    ys = [t[1] for t in texts_xy_labels]
    x_range = max(xs) - min(xs) if len(xs) > 1 else 1.0
    y_range = max(ys) - min(ys) if len(ys) > 1 else 1.0
    x_tol = max(x_range * 0.12, 1e-9)
    y_tol = max(y_range * 0.08, 1e-9)
    x_off_base = x_range * 0.03
    y_off_step = y_range * 0.06

    placed = []
    for x, y, label in texts_xy_labels:
        offset_x = x_off_base
        offset_y = y_off_step * 0.3
        # Shift vertically if too close to already-placed labels
        for px, py in placed:
            if abs(x + offset_x - px) < x_tol and abs(y + offset_y - py) < y_tol:
                offset_y += y_off_step
        ax.annotate(
            label,
            (x, y),
            xytext=(x + offset_x, y + offset_y),
            fontsize=fontsize,
            ha="left",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.4, alpha=0.6)
            if offset_y > y_off_step * 0.5
            else None,
        )
        placed.append((x + offset_x, y + offset_y))


def generate_figure4(
    results_df: pd.DataFrame,
    runs_root: Path,
    out_dir: Path,
) -> None:
    """Generate a two-panel training-time versus utility comparison."""
    out_dir.mkdir(parents=True, exist_ok=True)

    df = results_df.copy()
    df["model"] = df["model"].astype(str).str.lower()
    df["dataset"] = df["dataset"].astype(str)

    if "train_wall_clock_sec" not in df.columns:
        print("[fig4] train_wall_clock_sec column missing — skipping Figure 4")
        return

    df["train_wall_clock_sec"] = pd.to_numeric(df["train_wall_clock_sec"], errors="coerce")
    df["train_wall_clock_min"] = df["train_wall_clock_sec"] / 60.0

    # Classify datasets
    all_datasets = sorted(df["dataset"].unique())
    cls_ds = []
    reg_ds = []
    for ds in all_datasets:
        tt = _infer_dataset_task_type(df, runs_root, ds)
        if tt in ("binary", "multi", "classification"):
            cls_ds.append(ds)
        elif tt == "regression":
            reg_ds.append(ds)
        else:
            # guess from columns
            sub = df[df["dataset"] == ds]
            if "tstr_auc" in sub.columns and sub["tstr_auc"].notna().any():
                cls_ds.append(ds)
            else:
                reg_ds.append(ds)

    # Also add known datasets if present
    for ds in _FIG4_CLS_DATASETS:
        if ds in all_datasets and ds not in cls_ds:
            cls_ds.append(ds)
    for ds in _FIG4_REG_DATASETS:
        if ds in all_datasets and ds not in reg_ds:
            reg_ds.append(ds)

    utility_col_cls = _get_utility_col_cls(df)
    utility_col_reg = _get_utility_col_reg(df)

    # Build aggregated data
    agg_rows = []
    for model_key, model_info in _FIG4_MODELS.items():
        for ds in cls_ds + reg_ds:
            sub = df[(df["dataset"] == ds) & (df["model"] == model_key)].copy()
            if sub.empty:
                continue
            time_vals = sub["train_wall_clock_sec"].dropna()
            if time_vals.empty:
                continue
            is_cls = ds in cls_ds
            ucol = utility_col_cls if is_cls else utility_col_reg
            if ucol is None or ucol not in sub.columns:
                continue
            u_vals = pd.to_numeric(sub[ucol], errors="coerce").dropna()
            if u_vals.empty:
                continue
            agg_rows.append(
                {
                    "model": model_key,
                    "family": model_info["family"],
                    "paradigm": model_info["paradigm"],
                    "task_type": "classification" if is_cls else "regression",
                    "dataset": ds,
                    "train_time_sec": float(time_vals.mean()),
                    "train_time_min": float(time_vals.mean()) / 60.0,
                    "utility": float(u_vals.mean()),
                    "is_mean": False,
                }
            )

    if not agg_rows:
        print("[fig4] no plottable data — skipping Figure 4")
        return

    plot_df = pd.DataFrame(agg_rows)

    # Save data CSV
    plot_df.to_csv(out_dir / "figure4_data.csv", index=False)

    # Compute per-model means for each task type
    mean_df = (
        plot_df.groupby(["model", "family", "paradigm", "task_type"])
        .agg(
            train_time_mean=("train_time_min", "mean"),
            train_time_std=("train_time_min", "std"),
            utility_mean=("utility", "mean"),
            utility_std=("utility", "std"),
            n_datasets=("dataset", "nunique"),
        )
        .reset_index()
    )
    mean_df["train_time_std"] = mean_df["train_time_std"].fillna(0)
    mean_df["utility_std"] = mean_df["utility_std"].fillna(0)

    # Determine which panels to draw
    has_cls = not mean_df[mean_df["task_type"] == "classification"].empty
    has_reg = not mean_df[mean_df["task_type"] == "regression"].empty
    panels = []
    if has_cls:
        panels.append(("classification", utility_col_cls))
    if has_reg:
        panels.append(("regression", utility_col_reg))
    if not panels:
        print("[fig4] no panels to draw — skipping")
        return

    ncols = len(panels)
    fig, axes_arr = plt.subplots(1, ncols, figsize=(4.2 * ncols, 3.8), squeeze=False)
    axes_flat = axes_arr[0]

    sns.set_theme(style="ticks", context="paper", font_scale=0.9)
    plt.rcParams["font.family"] = "serif"

    for panel_idx, (task_type, ucol) in enumerate(panels):
        ax = axes_flat[panel_idx]
        sub_mean = mean_df[mean_df["task_type"] == task_type]
        sub_pts = plot_df[plot_df["task_type"] == task_type]

        label_targets = []

        for _, row in sub_mean.iterrows():
            family = row["family"]
            paradigm = row["paradigm"]
            model = row["model"]
            color = _FIG4_FAMILY_COLORS.get(family, "#7f7f7f")
            marker = _FIG4_PARADIGM_MARKERS.get(paradigm, "o")
            cx, cy = float(row["train_time_mean"]), float(row["utility_mean"])

            # Individual dataset points (transparent small dots)
            indiv = sub_pts[sub_pts["model"] == model]
            if len(indiv) > 0:
                ax.scatter(
                    indiv["train_time_min"],
                    indiv["utility"],
                    s=25,
                    marker=marker,
                    color=color,
                    alpha=0.25,
                    edgecolors="none",
                    zorder=2,
                )

            # Error bars for mean point
            if row["n_datasets"] > 1 and (row["train_time_std"] > 0 or row["utility_std"] > 0):
                ax.errorbar(
                    cx,
                    cy,
                    xerr=row["train_time_std"],
                    yerr=row["utility_std"],
                    fmt="none",
                    ecolor=color,
                    alpha=0.5,
                    capsize=2,
                    capthick=0.8,
                    linewidth=0.8,
                    zorder=3,
                )

            # Mean big marker
            ax.scatter(
                cx,
                cy,
                s=90,
                marker=marker,
                color=color,
                edgecolors="black",
                linewidths=0.6,
                zorder=4,
            )

            # Build label
            short_label = model.replace("_", "-").upper()
            label_targets.append((cx, cy, short_label))

        # Label annotation
        _simple_repel_labels(ax, label_targets, fontsize=6)

        # Axes
        title = (
            "Classification Datasets" if task_type == "classification" else "Regression Datasets"
        )
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Training Time (min) →", fontsize=8)
        ax.set_ylabel(_utility_axis_label(ucol), fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.15, linewidth=0.5)
        ax.margins(x=0.08, y=0.08)

    # --- Legends ---
    # Family legend
    fam_handles = [
        Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=f)
        for f, c in _FIG4_FAMILY_COLORS.items()
    ]
    # Paradigm legend
    par_handles = [
        Line2D(
            [0],
            [0],
            marker=m,
            color="gray",
            linestyle="None",
            markersize=6,
            markeredgecolor="black",
            markeredgewidth=0.5,
            label=p,
        )
        for p, m in _FIG4_PARADIGM_MARKERS.items()
    ]

    all_handles = fam_handles + par_handles
    fig.legend(
        handles=all_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(all_handles),
        frameon=False,
        fontsize=7,
        handlelength=1.5,
    )
    fig.subplots_adjust(top=0.85, wspace=0.35)

    for ext in ("png", "pdf"):
        out_path = out_dir / f"figure4_tradeoff.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"[fig4] saved {out_path}")
    plt.close(fig)

    print(f"[fig4] data saved to {out_dir / 'figure4_data.csv'}")


# ======================================================================
# Cross-Variant Interpretability Overview (paper-ready composite figs)
# ======================================================================

_INTERP_VARIANTS = ["fg_ddpm", "fg_tvae", "fg_ctgan"]
_INTERP_LABELS = {"fg_ddpm": "FG-TabDDPM", "fg_tvae": "FG-TVAE", "fg_ctgan": "FG-CTGAN"}


def _shorten_feature(name: str, max_len: int = 22) -> str:
    abbrevs = {
        "Horizontal_Distance_To_Hydrology": "H_Dist_Hydrology",
        "Vertical_Distance_To_Hydrology": "V_Dist_Hydrology",
        "Horizontal_Distance_To_Roadways": "H_Dist_Roadways",
        "Horizontal_Distance_To_Fire_Points": "H_Dist_FirePts",
    }
    return abbrevs.get(name, name[:max_len])


def _load_interp_csv(run_dir: Path, name: str):
    p = run_dir / name
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0)


def _load_interp_json(run_dir: Path, name: str):
    p = run_dir / name
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def generate_interp_support_comparison(
    runs_root: Path,
    dataset: str,
    seed: str,
    out_path: Path,
    max_features: int = 15,
) -> bool:
    """Fig interp-1: Side-by-side binary support heatmaps for 3 FG variants."""
    variant_data = {}
    for v in _INTERP_VARIANTS:
        rd = _find_run_dir(
            runs_root,
            dataset,
            v,
            seed,
            required_files=("support_thresholded.csv", "support_summary.json"),
        )
        if rd is None:
            continue
        sup = _load_interp_csv(rd, "support_thresholded.csv")
        summ = _load_interp_json(rd, "support_summary.json")
        if sup is not None and summ is not None:
            variant_data[v] = (sup, summ)

    if len(variant_data) < 2:
        return False

    # Pick shared features (or first N from any variant)
    ref_sup = next(iter(variant_data.values()))[0]
    show = list(ref_sup.index[:max_features])

    fig, axes = plt.subplots(
        1, len(variant_data), figsize=(6 * len(variant_data), max(4, 0.4 * len(show)))
    )
    if len(variant_data) == 1:
        axes = [axes]
    cmap_bin = ListedColormap(["#f0f0f0", "#2171b5"])

    for ax_i, (variant, (sup, summ)) in enumerate(variant_data.items()):
        available = [f for f in show if f in sup.index]
        if not available:
            available = list(sup.index[: len(show)])
        mat = sup.loc[available].values.astype(float)
        ax = axes[ax_i]
        ax.imshow(mat, aspect="auto", cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")

        nnz = mat.sum(axis=1).astype(int)
        ylabels = [f"{_shorten_feature(n)} [{c}]" for n, c in zip(available, nnz)]
        ax.set_yticks(range(len(available)))
        ax.set_yticklabels(ylabels, fontsize=7)
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels([f"k{i}" for i in range(mat.shape[1])], fontsize=6, rotation=90)

        sp = summ.get("support_hard_sparsity", 0)
        nnz_pf = summ.get("support_nnz_per_feature", 0)
        ax.set_title(
            f"{_INTERP_LABELS.get(variant, variant)}\nSparsity={sp:.1%}  NNZ/feat={nnz_pf:.1f}",
            fontsize=10,
        )

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if mat[i, j] > 0.5:
                    ax.text(
                        j,
                        i,
                        "1",
                        ha="center",
                        va="center",
                        fontsize=4.5,
                        color="white",
                        fontweight="bold",
                    )

    axes[0].set_ylabel("Feature [#active factors]", fontsize=9)
    legend_elements = [
        Patch(facecolor="#f0f0f0", edgecolor="gray", label="OFF (pruned)"),
        Patch(facecolor="#2171b5", edgecolor="gray", label="ON (active)"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=2,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(f"{dataset}: Cross-Variant Support Structure", fontsize=13, y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_interp_deep_dive(
    runs_root: Path,
    dataset: str,
    seed: str,
    out_path: Path,
    max_features: int = 15,
) -> bool:
    """Four-panel deep dive for the first available variant (FG-TabDDPM preferred)."""
    chosen = None
    rd = None
    for v in _INTERP_VARIANTS:
        rd = _find_run_dir(
            runs_root,
            dataset,
            v,
            seed,
            required_files=(
                "support_thresholded.csv",
                "gate_matrix.csv",
                "top_basis_family.csv",
                "support_summary.json",
                "basis_summary.json",
            ),
        )
        if rd is not None:
            chosen = v
            break
    if chosen is None or rd is None:
        return False

    sup_bin = pd.read_csv(rd / "support_thresholded.csv", index_col=0)
    gate = pd.read_csv(rd / "gate_matrix.csv", index_col=0)
    top_basis = pd.read_csv(rd / "top_basis_family.csv")
    _load_interp_json(rd, "support_summary.json")
    _load_interp_json(rd, "basis_summary.json")

    available = list(sup_bin.index[:max_features])
    n_factors = sup_bin.shape[1]

    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # (a) Gate heatmap
    ax = fig.add_subplot(gs[0, 0])
    gate_mat = gate.loc[available].values.astype(float)
    im = ax.imshow(gate_mat, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_yticks(range(len(available)))
    ax.set_yticklabels([_shorten_feature(n) for n in available], fontsize=7)
    ax.set_xticks(range(gate_mat.shape[1]))
    ax.set_xticklabels([f"k{i}" for i in range(gate_mat.shape[1])], fontsize=6, rotation=90)
    ax.set_title("(a) Effective Gate = Support × Strength", fontsize=10)
    plt.colorbar(im, ax=ax, shrink=0.6, label="Gate value")

    # (b) Factor sharing (co-occurrence)
    ax = fig.add_subplot(gs[0, 1])
    bin_mat = sup_bin.loc[available].values.astype(float)
    cooccur = bin_mat @ bin_mat.T
    np.fill_diagonal(cooccur, 0)
    im2 = ax.imshow(cooccur, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(len(available)))
    ax.set_xticklabels(
        [_shorten_feature(n, 12) for n in available], fontsize=6, rotation=45, ha="right"
    )
    ax.set_yticks(range(len(available)))
    ax.set_yticklabels([_shorten_feature(n, 12) for n in available], fontsize=6)
    ax.set_title("(b) Shared Factor Count (feature pairs)", fontsize=10)
    plt.colorbar(im2, ax=ax, shrink=0.6, label="#shared factors")
    for i in range(len(available)):
        for j in range(len(available)):
            val = int(cooccur[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if val > cooccur.max() * 0.6 else "black",
                )

    # (c) Basis family per active slot
    ax = fig.add_subplot(gs[1, 0])
    family_map = {"fourier": 0, "chebyshev": 1, "piecewise_linear": 2}
    family_colors = ["#4C72B0", "#DD8452", "#55A868"]
    basis_mat = np.full((len(available), n_factors), np.nan)
    for _, row in top_basis.iterrows():
        feat, factor_str, fam = row["feature"], row["factor"], row["top_basis_family"]
        if feat in available:
            fi = available.index(feat)
            ki = int(str(factor_str).replace("k", ""))
            if ki < n_factors and bin_mat[fi, ki] > 0.5:
                basis_mat[fi, ki] = family_map.get(fam, 0)

    bg = np.ones((len(available), n_factors, 3)) * 0.94
    for i in range(len(available)):
        for j in range(n_factors):
            if not np.isnan(basis_mat[i, j]):
                bg[i, j] = plt.cm.colors.to_rgb(family_colors[int(basis_mat[i, j])])
    ax.imshow(bg, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(available)))
    ax.set_yticklabels([_shorten_feature(n) for n in available], fontsize=7)
    ax.set_xticks(range(n_factors))
    ax.set_xticklabels([f"k{i}" for i in range(n_factors)], fontsize=6, rotation=90)
    ax.set_title("(c) Basis Family Selection (active slots only)", fontsize=10)
    legend_elements = [
        Patch(facecolor=c, label=f)
        for f, c in zip(["Fourier", "Chebyshev", "Piecewise Linear"], family_colors)
    ]
    legend_elements.append(Patch(facecolor="#f0f0f0", edgecolor="gray", label="Pruned"))
    ax.legend(handles=legend_elements, loc="lower right", fontsize=7, frameon=True)

    # (d) 3-variant summary bar chart
    ax = fig.add_subplot(gs[1, 1])
    metrics_data = {}
    avail_variants = []
    for v in _INTERP_VARIANTS:
        variant_dir = _find_run_dir(
            runs_root,
            dataset,
            v,
            seed,
            required_files=("support_summary.json", "basis_summary.json"),
        )
        if variant_dir is None:
            continue
        s = _load_interp_json(variant_dir, "support_summary.json")
        b = _load_interp_json(variant_dir, "basis_summary.json")
        if s and b:
            metrics_data[v] = {
                "Sparsity": s.get("support_hard_sparsity", 0),
                "Basis Entropy": b.get("basis_entropy_mean", 0),
                "Dominant Share": b.get("basis_dominant_share", 0),
            }
            avail_variants.append(v)

    if avail_variants:
        x = np.arange(len(avail_variants))
        width = 0.25
        colors_bar = ["#2171b5", "#fd8d3c", "#41ab5d"]
        for mi, metric_name in enumerate(["Sparsity", "Basis Entropy", "Dominant Share"]):
            vals = [metrics_data[v][metric_name] for v in avail_variants]
            offset = (mi - 1) * width
            bars = ax.bar(x + offset, vals, width * 0.85, label=metric_name, color=colors_bar[mi])
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([_INTERP_LABELS.get(v, v) for v in avail_variants], fontsize=8)
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.15)
        ax.set_title("(d) Interpretability Metrics Comparison", fontsize=10)
        ax.legend(fontsize=8, frameon=True)

    fig.suptitle(
        f"{dataset}: FG Interpretability Deep Dive ({_INTERP_LABELS.get(chosen, chosen)})",
        fontsize=14,
        y=1.01,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_interp_overview_figures(
    results_df: pd.DataFrame,
    runs_root: Path,
    out_dir: Path,
    fmt_list: list,
) -> None:
    """Generate cross-variant interpretability overview figures for each dataset."""
    if "dataset" not in results_df.columns:
        return
    datasets = sorted(results_df["dataset"].astype(str).unique())
    for ds_name in datasets:
        seed = _select_shared_seed(results_df, ds_name, _INTERP_VARIANTS)
        if seed is None:
            continue

        # Fig interp-1: Support comparison
        _for_each_format(
            out_dir,
            f"fig_interp_support_comparison_{ds_name}",
            fmt_list,
            lambda p, d=ds_name, s=seed: generate_interp_support_comparison(runs_root, d, s, p),
        )
        # Fig interp-2: Deep dive
        _for_each_format(
            out_dir,
            f"fig_interp_deep_dive_{ds_name}",
            fmt_list,
            lambda p, d=ds_name, s=seed: generate_interp_deep_dive(runs_root, d, s, p),
        )
    print(f"[interp] Cross-variant interpretability figures -> {out_dir}")


# ======================================================================
# Cross-Dataset Factor Comparison + Sample Traceability (new interp figs)
# ======================================================================


def generate_interp_cross_dataset(
    runs_root: Path,
    out_dir: Path,
    fmt_list: list,
    datasets_info=None,
    seed: Optional[str] = None,
) -> None:
    """Cross-dataset factor structure comparison (co-occurrence + basis bar)."""
    model = FG_TABDDPM
    if datasets_info is None:
        datasets_info = [
            ("bank_marketing", "Bank Marketing"),
            ("diabetes_hospital", "Diabetes Hospital"),
            ("covertype", "Covertype"),
        ]
    # Validate availability
    valid = []
    for ds, label in datasets_info:
        rd = _find_run_dir(runs_root, ds, model, seed, required_files=("support_thresholded.csv",))
        if rd is not None:
            valid.append((ds, label, rd))
    if len(valid) < 2:
        print("[interp-cross] fewer than 2 datasets available, skipping")
        return

    def _render(save_path):
        sns.set_theme(style="white", context="paper", font_scale=0.95)
        plt.rcParams["font.family"] = "serif"
        n_cols = len(valid)
        fig = plt.figure(figsize=(5.8 * n_cols, 9.5))
        outer = gridspec.GridSpec(
            2, n_cols, figure=fig, height_ratios=[3, 1.2], hspace=0.35, wspace=0.30
        )
        basis_families = ["chebyshev", "fourier", "piecewise_linear"]
        family_colors = {
            "chebyshev": "#e67e22",
            "fourier": "#3498db",
            "piecewise_linear": "#2ecc71",
        }

        for col_idx, (ds, title, rd) in enumerate(valid):
            sup = _load_interp_csv(rd, "support_thresholded.csv")
            _load_interp_csv(rd, "gate_matrix.csv")
            bw_path = rd / "basis_weights_feature.csv"
            bw = pd.read_csv(bw_path) if bw_path.exists() else None
            ss = _load_interp_json(rd, "support_summary.json")
            if sup is None:
                continue
            S = sup.values.astype(float)
            features = [_shorten_feature(f) for f in sup.index]
            n_feat, n_factors = S.shape

            # Top: co-occurrence heatmap
            cooc = S @ S.T
            np.fill_diagonal(cooc, np.nan)
            if n_feat > 3:
                Z = linkage(S, method="ward", metric="euclidean")
                order = leaves_list(Z)
            else:
                order = np.arange(n_feat)
            cooc_ordered = cooc[np.ix_(order, order)]
            feat_ordered = [features[i] for i in order]
            ax_top = fig.add_subplot(outer[0, col_idx])
            im = ax_top.imshow(
                cooc_ordered,
                cmap="YlOrRd",
                aspect="auto",
                interpolation="nearest",
                vmin=0,
                vmax=max(3, int(np.nanmax(cooc))),
            )
            fs = 5.5 if n_feat > 30 else (6.5 if n_feat > 15 else 7.5)
            ax_top.set_xticks(range(len(feat_ordered)))
            ax_top.set_yticks(range(len(feat_ordered)))
            ax_top.set_xticklabels(feat_ordered, rotation=90, fontsize=fs, ha="center")
            ax_top.set_yticklabels(feat_ordered, fontsize=fs)
            ax_top.set_title(title, fontsize=11, fontweight="bold", pad=8)
            sparsity = ss["support_hard_sparsity"] if ss else 0
            nnz = ss["support_nnz_per_feature"] if ss else 0
            ax_top.text(
                0.02,
                0.98,
                f"Sparsity={sparsity:.2f}\nNNZ/feat={nnz:.1f}",
                transform=ax_top.transAxes,
                fontsize=8,
                va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
            )
            cb = fig.colorbar(im, ax=ax_top, shrink=0.6, pad=0.02)
            cb.set_label("Shared Factors", fontsize=7)
            cb.ax.tick_params(labelsize=6)

            # Bottom: factor size bars coloured by dominant basis family
            ax_bot = fig.add_subplot(outer[1, col_idx])
            factor_sizes = S.sum(axis=0).astype(int)
            factor_dom = []
            for k_idx in range(n_factors):
                k_name = sup.columns[k_idx]
                if bw is not None:
                    bw_k = bw[bw["factor"] == k_name]
                    if len(bw_k) > 0:
                        factor_dom.append(bw_k[basis_families].mean().idxmax())
                    else:
                        factor_dom.append("fourier")
                else:
                    factor_dom.append("fourier")
            bar_c = [family_colors[f] for f in factor_dom]
            ax_bot.bar(
                range(n_factors), factor_sizes, color=bar_c, edgecolor="white", linewidth=0.5
            )
            ax_bot.set_xlabel("Latent Factor Index", fontsize=8)
            ax_bot.set_ylabel("# Features", fontsize=8)
            ax_bot.set_xticks(range(n_factors))
            ax_bot.set_xticklabels([f"k{i}" for i in range(n_factors)], fontsize=5.5, rotation=45)
            ax_bot.tick_params(axis="y", labelsize=6.5)
            ax_bot.set_title("Factor Size & Dominant Basis", fontsize=9, pad=4)
            if col_idx == n_cols - 1:
                legend_el = [
                    Patch(facecolor=family_colors[f], label=f.replace("_", " ").title())
                    for f in basis_families
                ]
                ax_bot.legend(
                    handles=legend_el,
                    fontsize=7,
                    loc="upper right",
                    framealpha=0.9,
                    edgecolor="gray",
                )

        fig.suptitle(
            "Cross-Dataset Factor Structure Comparison (FG-TabDDPM)",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        fig.text(
            0.5,
            0.01,
            "Co-occurrence summarizes fitted routing support; factor indices are not aligned across datasets.",
            ha="center",
            fontsize=9,
            style="italic",
            color="#555555",
        )
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    for fmt in fmt_list:
        _render(out_dir / f"fig_interp_cross_dataset.{fmt}")
    print(f"[interp] Cross-dataset comparison -> {out_dir}")


def generate_interp_sample_tracing(
    runs_root: Path,
    data_root: Path,
    out_dir: Path,
    fmt_list: list,
    dataset: str = "bank_marketing",
    seed: Optional[str] = None,
) -> None:
    """Show global routing context for sampled feature deviations.

    Static gates are not sample-specific contributions or causal attributions.
    """
    model = FG_TABDDPM
    rd = _find_run_dir(
        runs_root,
        dataset,
        model,
        seed,
        required_files=("samples.csv", "gate_matrix.csv", "support_thresholded.csv"),
    )
    if rd is None:
        print(f"[interp-trace] missing run data for {dataset}, skipping")
        return
    samples_path = rd / "samples.csv"
    real_path = data_root / f"{dataset}.csv"
    if not samples_path.exists() or not real_path.exists():
        print(f"[interp-trace] missing data for {dataset}, skipping")
        return

    samples = pd.read_csv(samples_path)
    real = pd.read_csv(real_path)
    gate = _load_interp_csv(rd, "gate_matrix.csv")
    sup = _load_interp_csv(rd, "support_thresholded.csv")
    tbf_path = rd / "top_basis_family.csv"
    tbf = pd.read_csv(tbf_path) if tbf_path.exists() else None
    if gate is None or sup is None:
        return

    # Identify continuous features
    cont_features = [
        c
        for c in real.columns
        if real[c].dtype in ("float64", "float32", "int64", "int32")
        and c in samples.columns
        and real[c].nunique() > 10
    ]
    if len(cont_features) < 3:
        print(f"[interp-trace] too few continuous features in {dataset}")
        return

    real_means = real[cont_features].mean()
    real_stds = real[cont_features].std() + 1e-9
    synth_z = (samples[cont_features] - real_means) / real_stds
    max_z = synth_z.abs().max(axis=1)
    n_dev = (synth_z.abs() > 1.5).sum(axis=1)

    cands = samples.index[(n_dev >= 2) & (n_dev <= 5) & (max_z > 2.0) & (max_z < 5.0)]
    if len(cands) == 0:
        cands = samples.index[(n_dev >= 2) & (max_z > 1.5)]
    if len(cands) == 0:
        print(f"[interp-trace] no suitable anomalous sample in {dataset}")
        return
    rng = np.random.RandomState(42)
    anom_idx = cands[rng.randint(len(cands))]
    norm_cands = samples.index[(max_z < 0.8) & (n_dev == 0)]
    if len(norm_cands) == 0:
        norm_cands = samples.index[max_z < 1.0]
    if len(norm_cands) == 0:
        print(f"[interp-trace] no low-deviation comparison sample in {dataset}")
        return
    norm_idx = norm_cands[rng.randint(len(norm_cands))]
    anom_z = synth_z.loc[anom_idx]
    norm_z = synth_z.loc[norm_idx]
    n_factors = gate.shape[1]
    factor_names = list(gate.columns)

    def _render(save_path):
        sns.set_theme(style="whitegrid", context="paper", font_scale=0.95)
        plt.rcParams["font.family"] = "serif"
        fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

        # (a) deviation profile
        ax_a = fig.add_subplot(gs[0, 0])
        x_pos = np.arange(len(cont_features))
        fl = [_shorten_feature(f) for f in cont_features]
        colors_a = ["#e74c3c" if abs(z) > 1.5 else "#bdc3c7" for z in anom_z]
        ax_a.bar(
            x_pos - 0.18,
            anom_z.values,
            0.35,
            color=colors_a,
            edgecolor="white",
            linewidth=0.5,
            label=f"Anomalous (#{anom_idx})",
        )
        ax_a.bar(
            x_pos + 0.18,
            norm_z.values,
            0.35,
            color="#3498db",
            alpha=0.5,
            edgecolor="white",
            linewidth=0.5,
            label=f"Normal (#{norm_idx})",
        )
        ax_a.axhline(y=1.5, color="red", ls="--", alpha=0.5, lw=0.8)
        ax_a.axhline(y=-1.5, color="red", ls="--", alpha=0.5, lw=0.8)
        ax_a.axhline(y=0, color="black", lw=0.5)
        ax_a.set_xticks(x_pos)
        ax_a.set_xticklabels(fl, rotation=45, ha="right", fontsize=7.5)
        ax_a.set_ylabel("Z-score (vs Real Distribution)", fontsize=9)
        ax_a.set_title("(a) Feature Deviation Profile", fontsize=11, fontweight="bold")
        ax_a.legend(fontsize=7.5, loc="best")
        ax_a.text(
            0.02,
            0.98,
            "Red bars = |z| > 1.5\n(notable deviations)",
            transform=ax_a.transAxes,
            fontsize=7,
            va="top",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9),
        )

        # (b) static routing context, not sample-level contributions
        ax_b = fig.add_subplot(gs[0, 1])
        dev_feats = [f for f in cont_features if abs(anom_z[f]) > 1.5]
        if not dev_feats:
            dev_feats = sorted(cont_features, key=lambda f: abs(anom_z[f]), reverse=True)[:3]
        dev_feats = dev_feats[:5]
        contrib = np.zeros((len(dev_feats), n_factors))
        for i, feat in enumerate(dev_feats):
            if feat in gate.index:
                contrib[i] = gate.loc[feat].values
        active_mask = contrib.max(axis=0) > 0.01
        active_f = [f for f, m in zip(factor_names, active_mask) if m]
        contrib_a = contrib[:, active_mask]
        if contrib_a.shape[1] > 0:
            im_b = ax_b.imshow(contrib_a, cmap="YlOrRd", aspect="auto", vmin=0)
            ax_b.set_xticks(range(len(active_f)))
            ax_b.set_xticklabels(active_f, fontsize=7.5, rotation=45)
            ax_b.set_yticks(range(len(dev_feats)))
            ax_b.set_yticklabels([_shorten_feature(f) for f in dev_feats], fontsize=8)
            for i in range(contrib_a.shape[0]):
                for j in range(contrib_a.shape[1]):
                    v = contrib_a[i, j]
                    if v > 0.02:
                        ax_b.text(
                            j,
                            i,
                            f"{v:.2f}",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color="white" if v > 0.3 else "black",
                            fontweight="bold",
                        )
            cb = fig.colorbar(im_b, ax=ax_b, shrink=0.7, pad=0.02)
            cb.set_label("Gate Weight", fontsize=7)
            cb.ax.tick_params(labelsize=6)
        ax_b.set_xlabel("Latent Factor", fontsize=9)
        ax_b.set_title("(b) Global Routing for Deviating Features", fontsize=11, fontweight="bold")
        if dev_feats:
            top_f = max(dev_feats, key=lambda f: abs(anom_z[f]))
            if top_f in gate.index:
                tk = gate.loc[top_f].idxmax()
                tv = gate.loc[top_f].max()
                ax_b.text(
                    0.98,
                    0.02,
                    f"'{_shorten_feature(top_f)}': largest\nstatic gate at {tk}\n(gate={tv:.2f})",
                    transform=ax_b.transAxes,
                    fontsize=7,
                    ha="right",
                    va="bottom",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9),
                )

        # (c) full gate structure
        ax_c = fig.add_subplot(gs[1, 0])
        all_feats = list(gate.index)
        g_vals = gate.values
        if sup is not None:
            s_vals = sup.reindex(gate.index).values
            eff = g_vals * s_vals
        else:
            eff = g_vals
        ax_c.imshow(eff, cmap="YlOrRd", aspect="auto", vmin=0, interpolation="nearest")
        dev_idx = [i for i, f in enumerate(all_feats) if f in dev_feats]
        ylabels = []
        for i, f in enumerate(all_feats):
            s = _shorten_feature(f, 14)
            ylabels.append(f"\u25ba {s}" if i in dev_idx else s)
        ax_c.set_yticks(range(len(all_feats)))
        ax_c.set_yticklabels(ylabels, fontsize=6.5)
        for i, lab in enumerate(ax_c.get_yticklabels()):
            if i in dev_idx:
                lab.set_color("#e74c3c")
                lab.set_fontweight("bold")
        ax_c.set_xticks(range(n_factors))
        ax_c.set_xticklabels([f"k{i}" for i in range(n_factors)], fontsize=7)
        ax_c.set_xlabel("Latent Factor", fontsize=9)
        ax_c.set_title(
            "(c) Full Gate Structure (deviating features marked \u25ba)",
            fontsize=11,
            fontweight="bold",
        )

        # (d) traceability: feature -> factor -> basis
        ax_d = fig.add_subplot(gs[1, 1])
        trace = []
        basis_cm = {
            "chebyshev": "#e67e22",
            "fourier": "#3498db",
            "piecewise_linear": "#2ecc71",
            "unknown": "#95a5a6",
        }
        for feat in dev_feats:
            z = anom_z[feat]
            if feat not in gate.index:
                continue
            top_k = gate.loc[feat].nlargest(3)
            top_k = top_k[top_k > 0.01]
            for fk, gv in top_k.items():
                basis = "unknown"
                if tbf is not None:
                    row = tbf[(tbf["feature"] == feat) & (tbf["factor"] == fk)]
                    if len(row) > 0:
                        basis = row["top_basis_family"].values[0]
                trace.append(
                    dict(
                        feature=_shorten_feature(feat, 16),
                        z_score=z,
                        factor=fk,
                        gate=gv,
                        basis=basis,
                    )
                )
        if trace:
            tdf = pd.DataFrame(trace)
            yp, yl, yc, ws = [], [], [], []
            y, last_f = 0, None
            for _, r in tdf.iterrows():
                if r["feature"] != last_f:
                    if last_f is not None:
                        y += 0.3
                    last_f = r["feature"]
                yp.append(y)
                yl.append(f"{r['feature']} \u2192 {r['factor']}")
                yc.append(basis_cm.get(r["basis"], "#95a5a6"))
                ws.append(r["gate"])
                y += 1
            ax_d.barh(yp, ws, color=yc, edgecolor="white", height=0.8, linewidth=0.5)
            ax_d.set_yticks(yp)
            ax_d.set_yticklabels(yl, fontsize=7)
            ax_d.set_xlabel("Gate Weight", fontsize=9)
            ax_d.invert_yaxis()
            for i, (_, r) in enumerate(tdf.iterrows()):
                if i < len(yp):
                    c = "#e74c3c" if abs(r["z_score"]) > 1.5 else "#555"
                    ax_d.text(
                        max(ws) * 1.05,
                        yp[i],
                        f"z={r['z_score']:+.1f}",
                        va="center",
                        fontsize=6.5,
                        color=c,
                    )
            leg_el = [
                Patch(facecolor=basis_cm[b], label=b.replace("_", " ").title())
                for b in ["chebyshev", "fourier", "piecewise_linear"]
            ]
            ax_d.legend(
                handles=leg_el,
                fontsize=7,
                loc="lower right",
                framealpha=0.9,
                title="Basis Family",
                title_fontsize=7,
            )
            ax_d.text(
                0.98,
                0.98,
                f"Sample #{anom_idx}: {len(dev_feats)} features deviate\n"
                "Displayed with their global factor routes and basis types",
                transform=ax_d.transAxes,
                fontsize=7.5,
                ha="right",
                va="top",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9),
            )
        ax_d.set_title(
            "(d) Global Routes: Feature \u2192 Factor \u2192 Basis Type",
            fontsize=11,
            fontweight="bold",
        )

        ds_label = dataset.replace("_", " ").title()
        fig.suptitle(
            f"Sample Deviations and Global Routing Context ({ds_label}, FG-TabDDPM)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.text(
            0.5,
            0.01,
            "Static gate weights provide global routing context; this is not a sample-level additive decomposition.",
            ha="center",
            fontsize=9,
            style="italic",
            color="#555555",
        )
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    for fmt in fmt_list:
        _render(out_dir / f"fig_interp_sample_tracing_{dataset}.{fmt}")
    print(f"[interp] Sample traceability ({dataset}) -> {out_dir}")


def _generate_fig2_combined_panel(
    main_dir: Path,
    ds_name: str,
    support_csv: Path,
    basis_csv: Optional[Path],
    top_basis_csv: Optional[Path],
    fmt_list: list,
) -> None:
    """Combine 6 fig2 interpretability sub-figures into a single 2×3 composite panel."""
    try:
        from PIL import Image
    except ImportError:
        print("[fig2-panel] PIL not available; skipping combined panel")
        return

    tmp_dir = main_dir / "__fig2_tmp__"
    tmp_dir.mkdir(exist_ok=True)

    layout = [
        ["support_heatmap", "support_binary", "support_sparsity"],
        ["basis_heatmap", "basis_usage", "factor_semantics"],
    ]

    def _try(name: str, fn) -> Optional[Path]:
        p = tmp_dir / f"{name}.png"
        try:
            fn(p)
        except Exception as e:
            print(f"[fig2-panel] {ds_name}/{name}: {e}")
        return p if p.exists() else None

    paths: dict = {
        "support_heatmap": _try(
            "support_heatmap",
            lambda p: plot_support_heatmap(support_csv, p, title=f"Support Matrix — {ds_name}"),
        ),
        "support_binary": _try(
            "support_binary",
            lambda p: plot_support_heatmap_binary(
                support_csv, p, title=f"Support (Binarised) — {ds_name}"
            ),
        ),
        "support_sparsity": _try(
            "support_sparsity",
            lambda p: plot_support_sparsity_histogram(
                support_csv, p, title=f"Support Sparsity — {ds_name}"
            ),
        ),
        "basis_heatmap": _try(
            "basis_heatmap",
            lambda p: plot_basis_family_heatmap(
                basis_csv, p, title=f"Basis Family Usage — {ds_name}"
            ),
        )
        if basis_csv
        else None,
        "basis_usage": _try(
            "basis_usage",
            lambda p: plot_basis_usage_histogram(
                top_basis_csv, p, title=f"Dominant Basis — {ds_name}"
            ),
        )
        if top_basis_csv
        else None,
        "factor_semantics": _try(
            "factor_semantics",
            lambda p: plot_factor_semantics(
                support_csv, basis_csv, p, title=f"Factor Semantics — {ds_name}"
            ),
        )
        if basis_csv
        else None,
    }

    available = {name: p for name, p in paths.items() if p is not None}
    if len(available) < 2:
        for p in available.values():
            p.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except Exception:
            pass
        return

    imgs = {name: Image.open(p).convert("RGB") for name, p in available.items()}
    max_w = max(im.width for im in imgs.values())
    max_h = max(im.height for im in imgs.values())
    PAD = 8
    n_rows = len(layout)
    n_cols = max(len(row) for row in layout)
    canvas_w = PAD + n_cols * (max_w + PAD)
    canvas_h = PAD + n_rows * (max_h + PAD)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    for ri, row in enumerate(layout):
        for ci, name in enumerate(row):
            if name in imgs:
                img = imgs[name]
                x = PAD + ci * (max_w + PAD) + (max_w - img.width) // 2
                y = PAD + ri * (max_h + PAD) + (max_h - img.height) // 2
                canvas.paste(img, (x, y))

    out = main_dir / f"fig2_interp_overview_{ds_name}.png"
    canvas.save(out, dpi=(300, 300))
    print(f"[fig2-panel] {ds_name} -> {out}")
    canvas.close()
    for img in imgs.values():
        img.close()
    for p in available.values():
        p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except Exception:
        pass


def generate_all_figures(
    results_path: Path,
    out_dir: Path,
    runs_root: Path,
    top_phi: int = 8,
    dist_cols: int = 4,
    corr_cols: int = 12,
    manifold_max_points: int = 2000,
    manifold_method: str = "auto",
    formats: str = "png",
    summary_metric: str = "corr_error",
):
    """Generate paper figures into ``main/`` and ``appendix/`` sub-dirs.

    Top-level ``out_dir`` keeps ``tstr_utility_comparison`` for convenience.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    main_dir = out_dir / "main"
    app_dir = out_dir / "appendix"
    main_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)
    fmt_list = _parse_formats(formats)

    results_df = pd.read_csv(results_path)
    if "model" in results_df.columns:
        results_df["model"] = results_df["model"].map(_model_key)

    hero_models = sorted(results_df["model"].map(_model_key).unique().tolist())

    paper_cfg = _paper_defaults()
    primary_models = [
        _model_key(m)
        for m in paper_cfg.get(
            "primary_models", ["fg_ctgan", "fg_tvae", FG_TABDDPM, "ctgan", "tvae", "tabddpm"]
        )
    ]
    primary_metrics = list(
        paper_cfg.get(
            "primary_metrics", ["sdmetrics_overall", "corr_error", "cond_sat_mean", "tstr_auc"]
        )
    )
    ablation_models = [_model_key(m) for m in paper_cfg.get("ablation_models", [])]
    support_model = _model_key(paper_cfg.get("support_representative_model", "fg_ctgan"))
    support_datasets = [
        str(d) for d in paper_cfg.get("support_datasets", ["bank_marketing", "house_sales"])
    ]
    fidelity_datasets = [
        str(d) for d in paper_cfg.get("fidelity_datasets_cls", ["bank_marketing"])
    ] + [str(d) for d in paper_cfg.get("fidelity_datasets_reg", ["house_sales"])]
    fidelity_models = [
        _model_key(m)
        for m in paper_cfg.get("fidelity_models", ["fg_ctgan", "ctgan", "tvae", "tabddpm"])
    ]
    cls_datasets = set(str(d) for d in paper_cfg.get("classification_datasets", []))
    reg_datasets = set(str(d) for d in paper_cfg.get("regression_datasets", []))

    # ==================================================================
    # KEEP: tstr_utility_comparison at top level for ongoing experiments
    # ==================================================================
    _for_each_format(
        out_dir,
        "tstr_utility_comparison",
        fmt_list,
        lambda p: plot_utility_summary(results_df, p, prefix="tstr"),
    )
    _for_each_format(
        main_dir,
        "figure1_tstr_utility",
        fmt_list,
        lambda p: plot_utility_summary(results_df, p, prefix="tstr"),
    )

    # ==================================================================
    # MAIN FIGURES
    # ==================================================================

    # -- Fig 2: Support heatmap + sparsity (adaptive: all datasets with support data) --
    _all_ds = sorted(results_df["dataset"].astype(str).unique())
    fig2_datasets = list(dict.fromkeys(list(support_datasets) + _all_ds))
    for ds_name in fig2_datasets:
        run_dir = _select_run_dir(results_df, runs_root, ds_name, support_model)
        if run_dir is None:
            for fallback_model in _FG_HERO_PREF:
                run_dir = _select_run_dir(results_df, runs_root, ds_name, fallback_model)
                if run_dir is not None:
                    break
        if run_dir is None:
            print(f"[main] no run dir for {support_model}/{ds_name}, skipping Fig2")
            continue
        _support_csv = run_dir / "support_probs.csv"
        if not _support_csv.exists():
            print(f"[main] no support_probs.csv for {ds_name}, skipping")
            continue
        _sc = _support_csv
        _basis_csv = run_dir / "basis_weights_feature.csv"
        _top_basis_csv = run_dir / "top_basis_family.csv"

        # -- Combined 2×3 panel: support_heatmap, support_binary, support_sparsity /
        #    basis_heatmap, basis_usage, factor_semantics  (replaces 6 individual files) --
        _generate_fig2_combined_panel(
            main_dir,
            ds_name,
            _sc,
            _basis_csv if _basis_csv.exists() else None,
            _top_basis_csv if _top_basis_csv.exists() else None,
            fmt_list,
        )

        # -- Interpretability panel (binarised support + factor semantics + basis-by-type + entropy) --
        if _support_csv.exists() and _basis_csv.exists():
            try:
                _pre = TabularPreprocessor.load(run_dir / "preprocessor.pkl")
                _cont_feats = list(getattr(_pre, "original_continuous_cols", []))
                _cat_feats = list(getattr(_pre, "original_categorical_cols", []))
            except Exception:
                _cont_feats, _cat_feats = [], []
            _for_each_format(
                main_dir,
                f"fig2_interp_panel_{ds_name}",
                fmt_list,
                lambda p, sc=_sc, bc=_basis_csv, tb=_top_basis_csv, cf=_cont_feats, kf=_cat_feats, d=ds_name: (
                    plot_interpretability_panel(sc, bc, tb, cf, kf, p, dataset_name=d)
                ),
            )

        # -- Bipartite Routing Graph: Factor → Feature dependency topology --
        _gate_csv = run_dir / "gate_matrix.csv"
        _strength_csv = run_dir / "strength.csv"
        _thresh_csv = run_dir / "support_thresholded.csv"
        if _thresh_csv.exists() and _strength_csv.exists() and _top_basis_csv.exists():
            _for_each_format(
                main_dir,
                f"fig_routing_bipartite_{ds_name}",
                fmt_list,
                lambda p, tc=_thresh_csv, stc=_strength_csv, tbc=_top_basis_csv, d=ds_name: (
                    plot_bipartite_routing(tc, stc, tbc, p, dataset_name=d)
                ),
            )

        # -- Gating Heatmap (paper-ready with support overlay) --
        if _gate_csv.exists() and _thresh_csv.exists():
            _for_each_format(
                main_dir,
                f"fig_gate_heatmap_{ds_name}",
                fmt_list,
                lambda p, gc=_gate_csv, tc=_thresh_csv, d=ds_name: plot_gate_heatmap_paper(
                    gc, tc, p, dataset_name=d
                ),
            )

    # -- Feature Generation Decomposition (combined all datasets) --
    _flow_dirs: Dict[str, Path] = {}
    for _ds in fig2_datasets:
        _rd = _select_run_dir(results_df, runs_root, _ds, FG_TABDDPM)
        if _rd is None:
            continue
        _need = ["support_thresholded.csv", "strength.csv", "basis_weights_feature.csv"]
        if all((_rd / f).exists() for f in _need):
            _flow_dirs[_ds] = _rd
    if _flow_dirs:
        _for_each_format(
            main_dir,
            "fig_generation_decomposition",
            fmt_list,
            lambda p, fd=_flow_dirs: plot_feature_generation_flow(fd, p),
        )

    # Marginal and dependency fidelity.
    generate_figure3(results_df, runs_root, main_dir)

    # -- Fig interp: Cross-variant interpretability overview (support comparison + deep dive) --
    generate_interp_overview_figures(results_df, runs_root, main_dir, fmt_list)

    # -- Fig interp: Cross-dataset factor comparison + sample traceability --
    generate_interp_cross_dataset(runs_root, main_dir, fmt_list)
    generate_interp_sample_tracing(runs_root, ROOT / "Data", main_dir, fmt_list)

    # -- Fig 3 (appendix-style per-dataset): Distribution facets + correlation error heatmaps --
    fig3_datasets = list(dict.fromkeys(list(fidelity_datasets) + _all_ds))
    fig3_models = list(dict.fromkeys(list(fidelity_models) + hero_models))
    fidelity_multimodel = _load_multimodel_dataset_data(results_df, runs_root, fig3_models)
    for ds_name in fig3_datasets:
        payload = fidelity_multimodel.get(ds_name)
        if payload is None:
            print(f"[main] no multi-model data for {ds_name}, skipping Fig3 appendix")
            continue
        bundle = payload["bundle"]
        synth_by_model = payload["synth_by_model"]
        real_test_df = bundle["test_df"]
        model_order = [m for m in fidelity_models if m in synth_by_model]
        d_cols = _select_plot_columns(bundle, max_cols=max(0, int(dist_cols)))
        c_cols = _select_plot_columns(bundle, max_cols=max(0, int(corr_cols)))
        if d_cols:
            _for_each_format(
                app_dir,
                f"fig3_distribution_facets_{ds_name}",
                fmt_list,
                lambda p, rdf=real_test_df, sm=synth_by_model, dc=d_cols, mo=model_order: (
                    plot_distribution_small_multiples(rdf, sm, dc, p, model_order=mo)
                ),
            )
        if len(c_cols) >= 2:
            _for_each_format(
                app_dir,
                f"fig3_corr_error_{ds_name}",
                fmt_list,
                lambda p, rdf=real_test_df, sm=synth_by_model, cc=c_cols, mo=model_order: (
                    plot_correlation_error_heatmaps(rdf, sm, cc, p, model_order=mo)
                ),
            )

    # Cross-paradigm fidelity and utility tradeoff.
    generate_figure4(results_df, runs_root, main_dir)

    # -- Fig 4 (appendix-style legacy): Fidelity-utility per task type --
    auto_cls = set(cls_datasets)
    auto_reg = set(reg_datasets)
    for _ds in _all_ds:
        _tt = _infer_dataset_task_type(results_df, runs_root, _ds)
        if _tt in ("binary", "multi", "classification"):
            auto_cls.add(_ds)
        elif _tt == "regression":
            auto_reg.add(_ds)
    if auto_cls:
        cls_df = results_df[results_df["dataset"].astype(str).isin(auto_cls)]
        if not cls_df.empty:
            _for_each_format(
                app_dir,
                "fig4_fidelity_utility_cls",
                fmt_list,
                lambda p, d=cls_df: plot_fidelity_vs_utility_scatter(d, p),
            )
    if auto_reg:
        reg_df = results_df[results_df["dataset"].astype(str).isin(auto_reg)]
        if not reg_df.empty:
            _for_each_format(
                app_dir,
                "fig4_fidelity_utility_reg",
                fmt_list,
                lambda p, d=reg_df: plot_fidelity_vs_utility_scatter(d, p),
            )

    # ==================================================================
    # APPENDIX FIGURES
    # ==================================================================

    # -- A1: Core metric comparison bar chart --
    _for_each_format(
        app_dir,
        "core_metric_comparison",
        fmt_list,
        lambda p: plot_core_metric_comparison(
            results_df, p, models=primary_models, metrics=primary_metrics
        ),
    )
    # -- A2: Ablation bar chart --
    _for_each_format(
        app_dir,
        "ablation_summary",
        fmt_list,
        lambda p: plot_ablation_summary(
            results_df, p, models=ablation_models, metrics=primary_metrics
        ),
    )
    # -- A3: Pareto front --
    _for_each_format(app_dir, "pareto", fmt_list, lambda p: plot_pareto(results_df, p))
    # -- A4: Efficiency-utility grid --
    _for_each_format(
        app_dir,
        "efficiency_utility_grid",
        fmt_list,
        lambda p: plot_efficiency_utility_grid(results_df, p),
    )
    # -- A5: Full fidelity-utility (all datasets combined) --
    _for_each_format(
        app_dir,
        "fidelity_utility_all",
        fmt_list,
        lambda p: plot_fidelity_vs_utility_scatter(results_df, p),
    )
    # -- A6: Radar --
    _for_each_format(
        app_dir, "metric_radar", fmt_list, lambda p: plot_metric_radar_grid(results_df, p)
    )
    # -- A6b: Privacy / memorization summary --
    _for_each_format(
        app_dir, "privacy_summary", fmt_list, lambda p: plot_privacy_summary(results_df, p)
    )
    # -- A7: Seed stability --
    _for_each_format(
        app_dir,
        f"seed_errorbar_{summary_metric}",
        fmt_list,
        lambda p: plot_seed_errorbar(results_df, p, metric_col=summary_metric),
    )
    _for_each_format(
        app_dir,
        f"seed_boxplot_{summary_metric}",
        fmt_list,
        lambda p: plot_seed_boxplot(results_df, p, metric_col=summary_metric),
    )
    _for_each_format(
        app_dir,
        f"dataset_violin_{summary_metric}",
        fmt_list,
        lambda p: plot_dataset_summary_violin(results_df, p, metric_col=summary_metric),
    )

    # -- A8-A9: Per-dataset multimodel distribution & corr heatmaps (all models) --
    multimodel_data = _load_multimodel_dataset_data(results_df, runs_root, hero_models)
    for dataset_name, payload in multimodel_data.items():
        bundle = payload["bundle"]
        synth_by_model = payload["synth_by_model"]
        real_test_df = bundle["test_df"]
        model_order = [m for m in hero_models if m in synth_by_model]
        dist_cols_use = _select_plot_columns(bundle, max_cols=max(0, int(dist_cols)))
        corr_cols_use = _select_plot_columns(bundle, max_cols=max(0, int(corr_cols)))

        if dist_cols_use:
            _for_each_format(
                app_dir,
                f"distribution_facets_{dataset_name}",
                fmt_list,
                lambda p, real_df=real_test_df, synth_map=synth_by_model, cols=dist_cols_use, order=model_order: (
                    plot_distribution_small_multiples(
                        real_df,
                        synth_map,
                        cols,
                        p,
                        model_order=order,
                    )
                ),
            )
        if len(corr_cols_use) >= 2:
            _for_each_format(
                app_dir,
                f"corr_error_heatmaps_{dataset_name}",
                fmt_list,
                lambda p, real_df=real_test_df, synth_map=synth_by_model, cols=corr_cols_use, order=model_order: (
                    plot_correlation_error_heatmaps(
                        real_df,
                        synth_map,
                        cols,
                        p,
                        model_order=order,
                    )
                ),
            )

    # -- A10+: Per-run FG model visualizations --
    fg_model_names = ["fg_ctgan", "fg_tvae", "fg_ddpm"]
    fg_runs = []
    for fg_name in fg_model_names:
        fg_runs.extend(_iter_model_run_dirs(runs_root, fg_name))
    dataset_cache = {}
    for run_dir in fg_runs:
        if not (run_dir / "checkpoint.pt").exists():
            continue
        model_type = _model_key(run_dir.parent.name)
        dataset = run_dir.parent.parent.name
        seed = run_dir.name
        tag = f"{dataset}_{model_type}_seed{seed}"

        train_log = run_dir / "train_log.csv"
        if train_log.exists():
            _for_each_format(
                app_dir,
                f"training_curve_{tag}",
                fmt_list,
                lambda p, tl=train_log: plot_training_curves(tl, p),
            )

        gen = None
        try:
            gen = _load_fg_decoder(run_dir, model_type)
        except Exception as e:
            print(f"[skip] decoder-only figures unavailable for {run_dir}: {e}")

        try:
            pre = TabularPreprocessor.load(run_dir / "preprocessor.pkl")
        except Exception as e:
            print(f"[skip] failed to load preprocessor for {run_dir}: {e}")
            continue
        meta = pre.metadata
        assert meta is not None
        setattr(meta, "_preprocessor_ref", pre)
        if gen is not None:
            gates = torch.sigmoid(gen.gate_logits).detach().cpu().numpy()
        else:
            gates = None
        feat_labels = (
            [spec.name for spec in meta.get_feature_specs()]
            if hasattr(meta, "get_feature_specs")
            else list(getattr(meta, "feature_names", []) or [])
        )
        if not feat_labels:
            feat_labels = None
        gates_orig = gates
        orig_labels = feat_labels
        encoded_row_labels = feat_labels
        encoded_y_label = "Feature j"
        encoded_title = f"Gate Heatmap Features ({tag})"

        _orig_labels = orig_labels
        if gates is not None:
            _encoded_title = encoded_title
            _encoded_row_labels = encoded_row_labels
            _encoded_y_label = encoded_y_label
            _gates = gates
            _gates_orig = gates_orig
            _for_each_format(
                app_dir,
                f"gate_heatmap_encoded_{tag}",
                fmt_list,
                lambda p, g=_gates, t=_encoded_title, rl=_encoded_row_labels, yl=_encoded_y_label: (
                    plot_gate_heatmap(
                        g,
                        p,
                        title=t,
                        row_labels=rl,
                        y_label=yl,
                    )
                ),
            )
            _for_each_format(
                app_dir,
                f"gate_heatmap_original_{tag}",
                fmt_list,
                lambda p, go=_gates_orig, ol=_orig_labels: plot_gate_heatmap(
                    go,
                    p,
                    title=f"Gate Heatmap Original Columns ({tag})",
                    row_labels=ol,
                    y_label="Feature j",
                ),
            )
        # ---- Support heatmap (if available) ----
        _support_csv = run_dir / "support_probs.csv"
        if _support_csv.exists():
            _sc = _support_csv
            _for_each_format(
                app_dir,
                f"support_heatmap_{tag}",
                fmt_list,
                lambda p, sc=_sc: plot_support_heatmap(sc, p, title=f"Support Matrix ({tag})"),
            )
            _for_each_format(
                app_dir,
                f"support_sparsity_{tag}",
                fmt_list,
                lambda p, sc=_sc: plot_support_sparsity_histogram(
                    sc, p, title=f"Support Sparsity ({tag})"
                ),
            )
            _for_each_format(
                app_dir,
                f"top_factor_per_feature_{tag}",
                fmt_list,
                lambda p, sc=_sc: plot_top_factors_per_feature(sc, p, title=f"Top Factors ({tag})"),
            )
        _basis_csv = run_dir / "basis_weights_feature.csv"
        if _basis_csv.exists():
            _for_each_format(
                app_dir,
                f"basis_heatmap_{tag}",
                fmt_list,
                lambda p, bc=_basis_csv, t=tag: plot_basis_family_heatmap(
                    bc, p, title=f"Basis Family Usage ({t})"
                ),
            )
        _top_basis_csv = run_dir / "top_basis_family.csv"
        if _top_basis_csv.exists():
            _for_each_format(
                app_dir,
                f"basis_usage_{tag}",
                fmt_list,
                lambda p, bc=_top_basis_csv, t=tag: plot_basis_usage_histogram(
                    bc, p, title=f"Dominant Basis Family ({t})"
                ),
            )
        if gen is not None and gates is not None:
            top_pairs = select_top_gate_pairs(gates, top_n=int(top_phi))
            _top_pairs = top_pairs
            _phi_feature_names = _orig_labels
            _for_each_format(
                app_dir,
                f"phi_curves_{tag}",
                fmt_list,
                lambda p, g=gen, tp=_top_pairs, fn=_phi_feature_names: plot_phi_curves(
                    g,
                    tp,
                    p,
                    feature_names=fn,
                ),
            )
            _model_display = _MODEL_DISPLAY_MAP.get(model_type, model_type.upper())
            _for_each_format(
                app_dir,
                f"phi_fancy_{tag}",
                fmt_list,
                lambda p, g=gen, tp=_top_pairs, fn=_phi_feature_names, ds=dataset, ml=_model_display: (
                    plot_phi_fancy(
                        g,
                        tp,
                        p,
                        feature_names=fn,
                        dataset_name=ds,
                        model_label=ml,
                    )
                ),
            )

        synth_path = run_dir / "samples.csv"
        cfg_path = run_dir / "config.yaml"
        if not synth_path.exists() or not cfg_path.exists():
            continue
        synth_df = pd.read_csv(synth_path)
        cfg = load_yaml(cfg_path)
        seed_cfg = resolve_split_seed(cfg)
        cache_key = (dataset, seed_cfg)
        if cache_key not in dataset_cache:
            try:
                dataset_cache[cache_key] = load_dataset(
                    cfg["dataset"],
                    seed=seed_cfg,
                    preprocessing_cfg=cfg.get("preprocessing"),
                )
            except Exception as e:
                print(f"[skip] failed to load real data for {run_dir}: {e}")
                continue
        data_bundle = dataset_cache[cache_key]
        real_train_df = data_bundle["train_df"]
        real_test_df = data_bundle["test_df"]

        dist_candidates = getattr(pre, "original_continuous_cols", None) or meta.continuous_cols
        dist_cols_use = list(dist_candidates)[: max(0, int(dist_cols))]
        corr_cols_use = list(dist_candidates)[: max(0, int(corr_cols))]
        if dist_cols_use:
            _for_each_format(
                app_dir,
                f"distribution_kde_{tag}",
                fmt_list,
                lambda p, rdf=real_test_df, sdf=synth_df, dc=dist_cols_use: plot_distributions(
                    rdf, sdf, dc, p, model_label="FG"
                ),
            )
        if len(corr_cols_use) >= 2:
            _for_each_format(
                app_dir,
                f"corr_triptych_{tag}",
                fmt_list,
                lambda p, rdf=real_test_df, sdf=synth_df, cc=corr_cols_use: (
                    plot_correlation_heatmaps(rdf, sdf, cc, p)
                ),
            )

        manifold_cols = meta.original_columns
        _for_each_format(
            app_dir,
            f"manifold_overlap_{tag}",
            fmt_list,
            lambda p, rdf=real_test_df, sdf=synth_df, mc=manifold_cols, mm=manifold_method, mp=int(manifold_max_points), rs=seed_cfg: (
                plot_manifold_overlap(
                    real_df=rdf,
                    synth_df=sdf,
                    cols_to_use=mc,
                    out_path=p,
                    method=mm,
                    max_points=mp,
                    random_state=rs,
                )
            ),
        )
        x_real_train = pre.transform(real_train_df)
        x_fake = pre.transform(synth_df)
        cont_idx = (
            meta.cont_indices if len(meta.cont_indices) > 0 else list(range(x_real_train.shape[1]))
        )
        _for_each_format(
            app_dir,
            f"dcr_hist_{tag}",
            fmt_list,
            lambda p, xr=x_real_train[:, cont_idx], xf=x_fake[:, cont_idx], rs=seed_cfg: (
                plot_dcr_histogram(
                    real_x=xr,
                    fake_x=xf,
                    out_path=p,
                    random_state=rs,
                )
            ),
        )

    # -- Custom appendix composites for basis figures (shared color scale / legend) --
    _generate_basis_appendix_composites(runs_root, app_dir, fmt_list)

    # -- Stitch remaining per-run appendix figures into composite grids --
    _stitch_appendix_composites(app_dir)

    print(f"[done] main figures  -> {main_dir}")
    print(f"[done] appendix figs -> {app_dir}")
    print(f"[done] tstr kept at  -> {out_dir}")


# ---------------------------------------------------------------------------
# Appendix composite stitching
# ---------------------------------------------------------------------------

_COMPOSITE_PREFIXES = [
    "training_curve",
    "gate_heatmap_encoded",
    "gate_heatmap_original",
    "support_heatmap",
    "support_sparsity",
    "top_factor_per_feature",
    "phi_curves",
    "phi_fancy",
    "distribution_kde",
    "corr_triptych",
    "manifold_overlap",
    "dcr_hist",
]

_FG_MODELS_ORDER = ["fg_ctgan", "fg_tvae", "fg_ddpm"]


def _basis_heatmap_frame(basis_csv_path: Path, max_features: int = 8) -> Optional[pd.DataFrame]:
    if not basis_csv_path.exists():
        return None
    df = pd.read_csv(basis_csv_path)
    if df.empty:
        return None
    value_cols = [c for c in df.columns if c not in {"feature", "factor"}]
    ordered_cols = [c for c in _BASIS_FAMILY_ORDER if c in value_cols] + [
        c for c in value_cols if c not in _BASIS_FAMILY_ORDER
    ]
    if not ordered_cols:
        return None
    pivot = df.groupby("feature")[ordered_cols].mean()
    if len(pivot) > max_features:
        top_idx = pivot.max(axis=1).nlargest(max_features).index
        pivot = pivot.loc[top_idx]
    return pivot


def _basis_usage_counts(top_basis_csv_path: Path) -> Optional[pd.Series]:
    if not top_basis_csv_path.exists():
        return None
    df = pd.read_csv(top_basis_csv_path)
    if df.empty or "top_basis_family" not in df.columns:
        return None
    counts = df["top_basis_family"].astype(str).value_counts()
    ordered_index = [c for c in _BASIS_FAMILY_ORDER if c in counts.index] + [
        c for c in counts.index if c not in _BASIS_FAMILY_ORDER
    ]
    return counts.reindex(ordered_index, fill_value=0)


def _archive_appendix_originals(app_dir: Path, prefixes: Sequence[str]) -> None:
    individual_dir = app_dir / "_individual"
    individual_dir.mkdir(exist_ok=True)
    for prefix in prefixes:
        for ext in ("png", "pdf", "svg"):
            for f in app_dir.glob(f"{prefix}_*.{ext}"):
                if f.name.startswith("composite_"):
                    continue
                dest = individual_dir / f.name
                if dest.exists():
                    dest.unlink()
                f.rename(dest)


def _generate_basis_appendix_composites(
    runs_root: Path, app_dir: Path, formats: Sequence[str]
) -> None:
    heatmaps: Dict[tuple, pd.DataFrame] = {}
    histograms: Dict[tuple, pd.Series] = {}

    for model_name in _FG_MODELS_ORDER:
        for run_dir in _iter_model_run_dirs(runs_root, model_name):
            if not run_dir.is_dir():
                continue
            dataset = run_dir.parent.parent.name
            heat = _basis_heatmap_frame(run_dir / "basis_weights_feature.csv")
            hist = _basis_usage_counts(run_dir / "top_basis_family.csv")
            if heat is not None:
                heatmaps[(dataset, model_name)] = heat
            if hist is not None:
                histograms[(dataset, model_name)] = hist

    datasets = sorted({ds for ds, _ in set(heatmaps) | set(histograms)})
    models = [
        m for m in _FG_MODELS_ORDER if any(mm == m for _, mm in set(heatmaps) | set(histograms))
    ]
    if not datasets or not models:
        return

    sns.set_theme(style="ticks", context="paper", font_scale=0.85)
    plt.rcParams["font.family"] = "serif"

    if heatmaps:
        fig = plt.figure(figsize=(1.6 + 3.0 * len(models), 1.2 + 2.0 * len(datasets)))
        gs = fig.add_gridspec(
            len(datasets) + 1,
            len(models) + 1,
            width_ratios=[0.42] + [1.0] * len(models),
            height_ratios=[0.18] + [1.0] * len(datasets),
            wspace=0.22,
            hspace=0.28,
        )
        plot_axes = []
        image_handle = None
        for ci, model_name in enumerate(models, start=1):
            ax_head = fig.add_subplot(gs[0, ci])
            ax_head.axis("off")
            ax_head.text(
                0.5,
                0.4,
                _MODEL_DISPLAY_MAP.get(model_name, model_name),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        for ri, dataset in enumerate(datasets, start=1):
            ax_label = fig.add_subplot(gs[ri, 0])
            ax_label.axis("off")
            ax_label.text(
                0.95,
                0.5,
                dataset.replace("_", " ").title(),
                ha="right",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )
            for ci, model_name in enumerate(models, start=1):
                ax = fig.add_subplot(gs[ri, ci])
                plot_axes.append(ax)
                key = (dataset, model_name)
                if key not in heatmaps:
                    ax.axis("off")
                    continue
                frame = heatmaps[key]
                vals = frame.to_numpy(dtype=float)
                image_handle = ax.imshow(vals, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
                ax.set_xticks(np.arange(len(frame.columns)))
                if ri == len(datasets):
                    ax.set_xticklabels(frame.columns, rotation=18, ha="right", fontsize=7)
                    ax.set_xlabel("Basis family", fontsize=7.5)
                else:
                    ax.set_xticklabels([])
                ax.set_yticks(np.arange(len(frame.index)))
                if ci == 1:
                    ax.set_yticklabels(
                        [_shorten_feature(str(name), max_len=16) for name in frame.index],
                        fontsize=6.5,
                    )
                else:
                    ax.set_yticklabels([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        if image_handle is not None and plot_axes:
            cbar = fig.colorbar(image_handle, ax=plot_axes, fraction=0.012, pad=0.01)
            cbar.set_label("Mean mixture weight", fontsize=8)
            cbar.ax.tick_params(labelsize=7)
        fig.suptitle("Basis Family Usage Across Datasets", fontsize=11, fontweight="bold", y=0.995)
        for fmt in formats:
            fig.savefig(app_dir / f"composite_basis_heatmap.{fmt}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    if histograms:
        fig = plt.figure(figsize=(1.6 + 3.0 * len(models), 1.2 + 1.75 * len(datasets)))
        gs = fig.add_gridspec(
            len(datasets) + 1,
            len(models) + 1,
            width_ratios=[0.42] + [1.0] * len(models),
            height_ratios=[0.22] + [1.0] * len(datasets),
            wspace=0.22,
            hspace=0.35,
        )
        legend_handles = [
            Patch(
                facecolor=_BASIS_FAMILY_COLORS.get(name, "#999999"),
                edgecolor="black",
                linewidth=0.4,
                label=name,
            )
            for name in _BASIS_FAMILY_ORDER
        ]
        for ci, model_name in enumerate(models, start=1):
            ax_head = fig.add_subplot(gs[0, ci])
            ax_head.axis("off")
            ax_head.text(
                0.5,
                0.4,
                _MODEL_DISPLAY_MAP.get(model_name, model_name),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        for ri, dataset in enumerate(datasets, start=1):
            ax_label = fig.add_subplot(gs[ri, 0])
            ax_label.axis("off")
            ax_label.text(
                0.95,
                0.5,
                dataset.replace("_", " ").title(),
                ha="right",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )
            for ci, model_name in enumerate(models, start=1):
                ax = fig.add_subplot(gs[ri, ci])
                key = (dataset, model_name)
                if key not in histograms:
                    ax.axis("off")
                    continue
                counts = histograms[key].reindex(_BASIS_FAMILY_ORDER, fill_value=0)
                total = float(counts.sum()) if float(counts.sum()) > 0 else 1.0
                shares = counts / total
                bar_colors = [_BASIS_FAMILY_COLORS.get(name, "#999999") for name in counts.index]
                ax.bar(
                    np.arange(len(counts.index)),
                    shares.values,
                    color=bar_colors,
                    edgecolor="black",
                    linewidth=0.4,
                )
                ax.set_ylim(0, 1.0)
                if ci == 1:
                    ax.set_ylabel("Share", fontsize=7.5)
                else:
                    ax.set_yticklabels([])
                ax.tick_params(axis="y", labelsize=6.5)
                ax.set_xticks(np.arange(len(counts.index)))
                if ri == len(datasets):
                    ax.set_xticklabels(counts.index, rotation=18, ha="right", fontsize=7)
                    ax.set_xlabel("Basis family", fontsize=7.5)
                else:
                    ax.set_xticklabels([])
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="y", alpha=0.15, linewidth=0.5)
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.62, 0.982),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=7.5,
            handlelength=1.3,
        )
        fig.suptitle(
            "Dominant Basis Family Across Datasets", fontsize=11, fontweight="bold", y=0.998
        )
        for fmt in formats:
            fig.savefig(app_dir / f"composite_basis_usage.{fmt}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    _archive_appendix_originals(app_dir, ["basis_heatmap", "basis_usage"])


def _stitch_appendix_composites(app_dir: Path):
    """Combine individual per-run appendix figures into composite grids.

    For each figure type a single composite image is created with
    rows = datasets and columns = FG model variants.  Individual
    PNGs are moved to ``_individual/`` to keep the appendix folder tidy.
    """
    from PIL import Image, ImageDraw, ImageFont

    _MAX_CELL = (640, 520)
    _HEADER_H = 52
    _LABEL_W = 190
    _PAD = 8

    individual_dir = app_dir / "_individual"
    individual_dir.mkdir(exist_ok=True)

    for prefix in _COMPOSITE_PREFIXES:
        files: Dict[tuple, Path] = {}  # (dataset, model) -> first path found
        matched_paths: List[Path] = []
        for f in sorted(app_dir.glob(f"{prefix}_*.png")):
            stem = f.stem
            remainder = stem[len(prefix) + 1 :]  # e.g. amazon_access_fg_tvae_seed42
            for model in _FG_MODELS_ORDER:
                marker = f"_{model}"
                idx = remainder.find(marker)
                if idx >= 0:
                    dataset = remainder[:idx]
                    key = (dataset, model)
                    if key not in files:
                        files[key] = f
                    matched_paths.append(f)
                    break

        if len(files) < 2:
            continue

        datasets = sorted(set(d for d, _ in files))
        models = [m for m in _FG_MODELS_ORDER if any(m == mm for _, mm in files)]

        # Load & down-scale -----------------------------------------------
        images: Dict[tuple, "Image.Image"] = {}
        for key, path in files.items():
            img = Image.open(path).convert("RGB")
            ratio = min(_MAX_CELL[0] / img.width, _MAX_CELL[1] / img.height, 1.0)
            if ratio < 1.0:
                images[key] = img.resize(
                    (int(img.width * ratio), int(img.height * ratio)),
                    Image.LANCZOS,
                )
                img.close()
            else:
                images[key] = img

        cell_w = max(im.width for im in images.values())
        cell_h = max(im.height for im in images.values())

        total_w = _LABEL_W + (cell_w + _PAD) * len(models) + _PAD
        total_h = _HEADER_H + (cell_h + _PAD) * len(datasets) + _PAD

        canvas = Image.new("RGB", (total_w, total_h), "white")
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 20)
            font_sm = ImageFont.truetype("arial.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
            font_sm = font

        # Column headers ---------------------------------------------------
        for ci, m in enumerate(models):
            label = _MODEL_DISPLAY_MAP.get(m, m)
            x_center = _LABEL_W + _PAD + ci * (cell_w + _PAD) + cell_w // 2
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((x_center - tw // 2, 14), label, fill="black", font=font)

        # Row content ------------------------------------------------------
        for ri, d in enumerate(datasets):
            y_top = _HEADER_H + _PAD + ri * (cell_h + _PAD)
            label = d.replace("_", " ").title()
            bbox = draw.textbbox((0, 0), label, font=font_sm)
            th = bbox[3] - bbox[1]
            draw.text((8, y_top + cell_h // 2 - th // 2), label, fill="black", font=font_sm)

            for ci, m in enumerate(models):
                x_left = _LABEL_W + _PAD + ci * (cell_w + _PAD)
                if (d, m) in images:
                    img = images[(d, m)]
                    dx = (cell_w - img.width) // 2
                    dy = (cell_h - img.height) // 2
                    canvas.paste(img, (x_left + dx, y_top + dy))
                else:
                    draw.rectangle(
                        [x_left, y_top, x_left + cell_w, y_top + cell_h],
                        fill="#f0f0f0",
                    )
                    draw.text(
                        (x_left + cell_w // 2 - 12, y_top + cell_h // 2 - 6),
                        "N/A",
                        fill="#999999",
                        font=font_sm,
                    )

        out_path = app_dir / f"composite_{prefix}.png"
        canvas.save(out_path, dpi=(150, 150))
        canvas.close()
        for img in images.values():
            img.close()

        # Move originals into _individual/
        for f in matched_paths:
            if f.exists():
                dest = individual_dir / f.name
                if dest.exists():
                    dest.unlink()
                f.rename(dest)

        print(f"  [composite] {prefix}: {len(datasets)} datasets x {len(models)} models")

    print(f"  [composite] originals -> {individual_dir}")


def main():
    args = parse_args()
    generate_all_figures(
        results_path=Path(args.results_path),
        out_dir=Path(args.out_dir),
        runs_root=Path(args.runs_root),
        top_phi=int(args.top_phi),
        dist_cols=int(args.dist_cols),
        corr_cols=int(args.corr_cols),
        manifold_max_points=int(args.manifold_max_points),
        manifold_method=str(args.manifold_method),
        formats=str(args.formats),
        summary_metric=str(args.summary_metric),
    )


if __name__ == "__main__":
    main()
