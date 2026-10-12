from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from .naming import FG_TABDDPM, display_model_name, normalize_model_name

try:
    import seaborn as sns
except Exception:  # pragma: no cover - graceful fallback if seaborn is unavailable
    sns = None


if sns is not None:
    sns.set_theme(style="ticks", context="paper", font_scale=1.2)
plt.rcParams["font.family"] = "serif"


# Compatibility constants for archived plotting scripts.
FGKAN_TABDDPM = FG_TABDDPM
FGKAN_TABDDPM_LOWER = FG_TABDDPM


def _model_key(name: str) -> str:
    return normalize_model_name(name)


def _save_close(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    _MAX_PX = 7500  # stay safely below 8000-pixel platform limit
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Clamp figure dimensions so no side exceeds _MAX_PX at target dpi
    w_in, h_in = fig.get_size_inches()
    max_in = _MAX_PX / dpi
    if w_in > max_in or h_in > max_in:
        scale = min(max_in / w_in, max_in / h_in)
        fig.set_size_inches(w_in * scale, h_in * scale)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="This figure includes Axes that are not compatible with tight_layout",
            category=UserWarning,
        )
        fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _as_numeric(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = df.loc[:, list(cols)].copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _pareto_frontier(points_df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    if len(points_df) == 0:
        return points_df
    sorted_df = points_df.sort_values(by=[x_col, y_col], ascending=[True, True]).reset_index(
        drop=True
    )
    keep_idx: List[int] = []
    best_y = float("inf")
    for idx, row in sorted_df.iterrows():
        yv = float(row[y_col])
        if yv <= best_y:
            best_y = yv
            keep_idx.append(idx)
    return sorted_df.iloc[keep_idx]


def _pareto_frontier_maximize(points_df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    if len(points_df) == 0:
        return points_df
    sorted_df = points_df.sort_values(by=[x_col, y_col], ascending=[True, True]).reset_index(
        drop=True
    )
    keep_idx: List[int] = []
    best_y = -float("inf")
    for idx, row in sorted_df.iterrows():
        yv = float(row[y_col])
        if yv >= best_y:
            best_y = yv
            keep_idx.append(idx)
    return sorted_df.iloc[keep_idx]


def _model_sort_key(name: str) -> tuple[int, str]:
    norm = _model_key(name)
    if norm == "fg_ctgan":
        return (0, norm)
    return (1, norm)


def _ordered_model_names(model_names: Sequence[str]) -> List[str]:
    unique = []
    seen = set()
    for name in model_names:
        norm = _model_key(name)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(norm)
    return sorted(unique, key=_model_sort_key)


def _model_display_name(name: str) -> str:
    return display_model_name(name)


def _research_palette(model_names: Sequence[str]) -> Dict[str, tuple]:
    ordered = _ordered_model_names(model_names)
    colors = list(plt.cm.tab20(np.linspace(0.0, 1.0, max(4, len(ordered)))))
    palette = {name: colors[idx] for idx, name in enumerate(ordered)}
    palette["fg_ctgan"] = "#0b5d7a"
    return palette


def _fill_first_available(
    df: pd.DataFrame,
    candidates: Sequence[tuple[str, str, object]],
) -> tuple[pd.Series, pd.Series]:
    score = pd.Series(np.nan, index=df.index, dtype=float)
    source = pd.Series("", index=df.index, dtype=object)
    for col, label, transform in candidates:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if transform is not None:
            vals = transform(vals)
        mask = score.isna() & vals.notna()
        if bool(mask.any()):
            score.loc[mask] = vals.loc[mask].astype(float)
            source.loc[mask] = label
    return score, source


def _derive_research_scores(results_df: pd.DataFrame) -> pd.DataFrame:
    df = results_df.copy()
    if "model" in df.columns:
        df["model"] = df["model"].map(_model_key)
    if "dataset" in df.columns:
        df["dataset"] = df["dataset"].astype(str)

    utility_score, utility_source = _fill_first_available(
        df,
        [
            ("tstr_xgb_auc", "TSTR XGB AUC", None),
            ("tstr_auc", "TSTR AUC", None),
            ("tstr_xgb_f1", "TSTR XGB F1", None),
            ("tstr_f1", "TSTR F1", None),
            ("tstr_xgb_acc", "TSTR XGB ACC", None),
            ("tstr_acc", "TSTR ACC", None),
            ("tstr_xgb_r2", "TSTR XGB R2", None),
            ("tstr_r2", "TSTR R2", None),
            ("tstr_xgb_rmse", "1 / (1 + TSTR XGB RMSE)", lambda s: 1.0 / (1.0 + s.clip(lower=0.0))),
            ("tstr_rmse", "1 / (1 + TSTR RMSE)", lambda s: 1.0 / (1.0 + s.clip(lower=0.0))),
            ("tstr_xgb_mae", "1 / (1 + TSTR XGB MAE)", lambda s: 1.0 / (1.0 + s.clip(lower=0.0))),
            ("tstr_mae", "1 / (1 + TSTR MAE)", lambda s: 1.0 / (1.0 + s.clip(lower=0.0))),
        ],
    )

    sdmetrics = (
        pd.to_numeric(df["sdmetrics_overall"], errors="coerce")
        if "sdmetrics_overall" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    fidelity_score = sdmetrics.copy()
    fidelity_source = pd.Series("", index=df.index, dtype=object)
    fidelity_source.loc[sdmetrics.notna()] = "SDMetrics overall"
    fallback_parts = []
    if "marginal_cont_ks_mean" in df.columns:
        cont_score = 1.0 - pd.to_numeric(df["marginal_cont_ks_mean"], errors="coerce").clip(
            lower=0.0, upper=1.0
        )
        fallback_parts.append(cont_score.rename("cont"))
    if "marginal_cat_js_mean" in df.columns:
        cat_score = 1.0 - pd.to_numeric(df["marginal_cat_js_mean"], errors="coerce").clip(
            lower=0.0, upper=1.0
        )
        fallback_parts.append(cat_score.rename("cat"))
    if fallback_parts:
        fidelity_fallback = pd.concat(fallback_parts, axis=1).mean(axis=1, skipna=True)
        missing = fidelity_score.isna() & fidelity_fallback.notna()
        fidelity_score.loc[missing] = fidelity_fallback.loc[missing]
        fidelity_source.loc[missing] = "1 - marginal error"

    corr_score = pd.Series(np.nan, index=df.index, dtype=float)
    if "corr_error" in df.columns:
        corr_score = 1.0 / (1.0 + pd.to_numeric(df["corr_error"], errors="coerce").abs())

    privacy_score, privacy_source = _fill_first_available(
        df,
        [
            ("privacy_dcr_mean", "Privacy DCR mean", None),
            ("privacy_dcr_5th_percentile", "Privacy DCR P5", None),
        ],
    )

    cond_score = (
        pd.to_numeric(df["cond_sat_mean"], errors="coerce")
        if "cond_sat_mean" in df.columns
        else pd.Series(np.nan, index=df.index)
    )

    df["research_utility"] = utility_score
    df["research_utility_source"] = utility_source
    df["research_fidelity"] = fidelity_score
    df["research_fidelity_source"] = fidelity_source
    df["research_correlation"] = corr_score
    df["research_privacy"] = privacy_score
    df["research_privacy_source"] = privacy_source
    df["research_conditional"] = cond_score
    return df


def _normalize_columns_per_group(
    df: pd.DataFrame, group_col: str, value_cols: Sequence[str]
) -> pd.DataFrame:
    out = df.copy()
    for col in value_cols:
        norm_col = f"{col}_norm"
        out[norm_col] = np.nan
        for _, idx in out.groupby(group_col).groups.items():
            vals = pd.to_numeric(out.loc[idx, col], errors="coerce")
            valid = vals.dropna()
            if valid.empty:
                continue
            vmin = float(valid.min())
            vmax = float(valid.max())
            if abs(vmax - vmin) < 1e-12:
                out.loc[idx, norm_col] = 0.5
            else:
                out.loc[idx, norm_col] = (vals - vmin) / (vmax - vmin)
    return out


def _can_kde(values: np.ndarray) -> bool:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return False
    return float(np.nanstd(arr)) > 1e-12


def plot_gate_heatmap(
    gates: np.ndarray,
    out_path: Path,
    title: str = "Gate Heatmap",
    row_labels: Optional[Sequence[str]] = None,
    y_label: str = "Output dim j",
) -> None:
    n_rows, n_cols = gates.shape
    fig_w = max(8.5, 0.35 * n_cols)
    fig_h = max(4, 0.28 * n_rows)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    if sns is not None:
        sns.heatmap(
            gates,
            ax=ax,
            cmap="viridis",
            cbar_kws={"label": "Gate Value"},
            yticklabels=row_labels if row_labels is not None else True,
        )
    else:
        im = ax.imshow(gates, aspect="auto", cmap="viridis")
        fig.colorbar(im, ax=ax, label="Gate Value")
        if row_labels is not None and len(row_labels) == gates.shape[0]:
            ax.set_yticks(np.arange(gates.shape[0]))
            ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xlabel("Factor k")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_support_heatmap(
    support_csv_path: Path,
    out_path: Path,
    title: str = "Support Matrix (feature × factor)",
    max_features: int = 10,
) -> None:
    """Plot a feature-level support probability heatmap from a CSV file.

    When there are more than *max_features* features, only the top features
    (ranked by mean support probability) are shown.
    """
    if not support_csv_path.exists():
        return
    df = pd.read_csv(support_csv_path, index_col=0)
    # Filter to top features when too many
    if len(df) > max_features:
        row_mean = df.mean(axis=1)
        top_idx = row_mean.nlargest(max_features).index
        df = df.loc[top_idx]
        title = f"{title} (top {max_features})"
    vals = df.values
    row_labels = list(df.index)
    n_rows, n_cols = vals.shape
    # Adaptive sizing: avoid crushing cells when many factors
    cell_w = max(0.55, min(0.9, 12.0 / max(n_cols, 1)))
    cell_h = max(0.35, min(0.6, 8.0 / max(n_rows, 1)))
    fig_w = max(8.5, cell_w * n_cols + 2.5)
    fig_h = max(4, cell_h * n_rows + 1.5)
    # Decide whether to annotate (skip if too dense)
    do_annot = n_rows * n_cols <= 300
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    if sns is not None:
        sns.heatmap(
            vals,
            ax=ax,
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Support Probability"},
            yticklabels=row_labels,
            xticklabels=list(df.columns),
            annot=do_annot,
            fmt=".2f" if do_annot else "",
        )
    else:
        im = ax.imshow(vals, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, label="Support Probability")
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xlabel("Factor k")
    ax.set_ylabel("Original Feature")
    ax.set_title(title)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def select_top_gate_pairs(gates: np.ndarray, top_n: int = 8) -> List[Tuple[int, int]]:
    flat_idx = np.argsort(gates.reshape(-1))[::-1][:top_n]
    _, m = gates.shape
    pairs = [(int(idx // m), int(idx % m)) for idx in flat_idx]
    return pairs


def plot_support_sparsity_histogram(
    support_csv_path: Path,
    out_path: Path,
    title: str = "Support Sparsity Distribution",
) -> None:
    """Histogram of per-feature active factor counts (support > 0.5)."""
    if not support_csv_path.exists():
        return
    df = pd.read_csv(support_csv_path, index_col=0)
    active_counts = (df.values > 0.5).sum(axis=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(
        active_counts,
        bins=range(0, int(df.shape[1]) + 2),
        edgecolor="black",
        alpha=0.7,
        color="#4C72B0",
    )
    ax.set_xlabel("# Active Factors per Feature")
    ax.set_ylabel("# Features")
    ax.set_title(title)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_top_factors_per_feature(
    support_csv_path: Path,
    out_path: Path,
    top_k: int = 3,
    max_features: int = 40,
    title: str = "Top Factors per Feature",
) -> None:
    """Horizontal bar chart showing top-K factors for each feature by support probability."""
    if not support_csv_path.exists():
        return
    df = pd.read_csv(support_csv_path, index_col=0)
    if len(df) > max_features:
        row_max = df.max(axis=1)
        df = df.loc[row_max.nlargest(max_features).index]
    n_feat = len(df)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * n_feat)))
    y_pos = np.arange(n_feat)
    n_ranks = min(top_k, df.shape[1])
    bar_height = 0.8 / n_ranks
    for rank in range(n_ranks):
        vals = np.sort(df.values, axis=1)[:, -(rank + 1)]
        label = f"Rank {rank + 1}"
        offset = (rank - (n_ranks - 1) / 2) * bar_height
        ax.barh(y_pos + offset, vals, height=bar_height, label=label, alpha=0.8 - 0.15 * rank)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(df.index), fontsize=8)
    ax.set_xlabel("Support Probability")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.invert_yaxis()
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_basis_family_heatmap(
    basis_csv_path: Path,
    out_path: Path,
    title: str = "Basis Family Usage",
    max_features: int = 10,
) -> None:
    if not basis_csv_path.exists():
        return
    df = pd.read_csv(basis_csv_path)
    if df.empty:
        return
    value_cols = [c for c in df.columns if c not in {"feature", "factor"}]
    if not value_cols:
        return
    pivot = df.groupby("feature")[value_cols].mean()
    if len(pivot) > max_features:
        top_idx = pivot.max(axis=1).nlargest(max_features).index
        pivot = pivot.loc[top_idx]
    vals = pivot.to_numpy()
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(value_cols)), max(4, 0.4 * len(pivot))))
    if sns is not None:
        sns.heatmap(
            vals,
            ax=ax,
            cmap="YlGnBu",
            vmin=0.0,
            vmax=1.0,
            xticklabels=value_cols,
            yticklabels=list(pivot.index),
            cbar_kws={"label": "Mean mixture weight"},
            annot=vals.size <= 200,
            fmt=".2f",
        )
    else:
        im = ax.imshow(vals, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, label="Mean mixture weight")
        ax.set_xticks(np.arange(len(value_cols)))
        ax.set_xticklabels(value_cols)
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(list(pivot.index), fontsize=8)
    ax.set_xlabel("Basis family")
    ax.set_ylabel("Original Feature")
    ax.set_title(title)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_basis_usage_histogram(
    top_basis_csv_path: Path,
    out_path: Path,
    title: str = "Dominant Basis Family Distribution",
) -> None:
    if not top_basis_csv_path.exists():
        return
    df = pd.read_csv(top_basis_csv_path)
    if df.empty or "top_basis_family" not in df.columns:
        return
    counts = df["top_basis_family"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        counts.index.astype(str),
        counts.values,
        color=["#4C72B0", "#55A868", "#C44E52"][: len(counts)],
    )
    ax.set_xlabel("Basis family")
    ax.set_ylabel("# Feature-factor pairs")
    ax.set_title(title)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


# ---------------------------------------------------------------------------
# Interpretability panel plots (support binarisation, factor semantics,
# basis-by-feature-type, combined panel)
# ---------------------------------------------------------------------------


def plot_support_heatmap_binary(
    support_probs_csv: Path,
    out_path: Path,
    threshold: float = 0.5,
    title: str = "Support Matrix (Binarised)",
) -> None:
    """Hard-thresholded support heatmap showing clear on/off structure."""
    if not support_probs_csv.exists():
        return
    sp = pd.read_csv(support_probs_csv, index_col=0)
    if sp.empty:
        return
    binary = (sp.values >= threshold).astype(float)
    nnz_per_feature = binary.sum(axis=1)
    fig, ax = plt.subplots(figsize=(max(6, sp.shape[1] * 0.45), max(4, sp.shape[0] * 0.28)))
    cmap = plt.cm.colors.ListedColormap(["#f0f0f0", "#2171b5"])
    ax.imshow(binary, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(binary.shape[0]):
        for j in range(binary.shape[1]):
            colour = "white" if binary[i, j] > 0.5 else "#999999"
            ax.text(
                j,
                i,
                f"{sp.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=max(5, min(7, 120 // max(binary.shape))),
                color=colour,
            )
    ax.set_xticks(range(sp.shape[1]))
    ax.set_xticklabels(sp.columns, fontsize=7)
    ax.set_yticks(range(sp.shape[0]))
    ylabels = [f"{name}  [{int(n)}]" for name, n in zip(sp.index, nnz_per_feature)]
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_xlabel("Factor")
    ax.set_title(title)
    _save_close(fig, out_path)


def plot_factor_semantics(
    support_probs_csv: Path,
    basis_weights_csv: Path,
    out_path: Path,
    threshold: float = 0.5,
    title: str = "Factor Semantics",
) -> None:
    """Per-factor summary: which features participate and dominant basis family."""
    if not support_probs_csv.exists() or not basis_weights_csv.exists():
        return
    sp = pd.read_csv(support_probs_csv, index_col=0)
    bw = pd.read_csv(basis_weights_csv)
    if sp.empty or bw.empty:
        return
    families = [c for c in bw.columns if c not in ("feature", "factor")]
    factors = list(sp.columns)
    n_factors = len(factors)
    fig, axes = plt.subplots(
        1, n_factors, figsize=(max(8, n_factors * 1.2), max(4, sp.shape[0] * 0.22)), sharey=True
    )
    if n_factors == 1:
        axes = [axes]
    family_colors = {"chebyshev": "#4C72B0", "fourier": "#55A868", "piecewise_linear": "#C44E52"}
    for fi, factor_name in enumerate(factors):
        ax = axes[fi]
        probs = sp[factor_name].values
        active = probs >= threshold
        ax.barh(
            range(sp.shape[0]),
            probs,
            color=["#2171b5" if a else "#d9d9d9" for a in active],
            height=0.8,
        )
        ax.axvline(threshold, color="red", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlim(0, 1.05)
        ax.set_title(factor_name, fontsize=8)
        ax.tick_params(labelsize=6)
        # Dominant basis for this factor (average across active features)
        factor_bw = bw[bw["factor"] == factor_name]
        if not factor_bw.empty and families:
            avg_weights = factor_bw[families].mean()
            dominant = avg_weights.idxmax()
            share = avg_weights.max()
            c = family_colors.get(dominant, "#666666")
            ax.set_xlabel(f"{dominant[:4]} {share:.0%}", fontsize=6, color=c)
    if sp.shape[0] > 0:
        axes[0].set_yticks(range(sp.shape[0]))
        axes[0].set_yticklabels(sp.index, fontsize=6)
    fig.suptitle(title, fontsize=10)
    _save_close(fig, out_path)


def plot_basis_by_feature_type(
    basis_weights_csv: Path,
    continuous_features: Sequence[str],
    categorical_features: Sequence[str],
    out_path: Path,
    title: str = "Basis Family by Feature Type",
) -> None:
    """Grouped bar: average basis weights for continuous vs categorical features."""
    if not basis_weights_csv.exists():
        return
    bw = pd.read_csv(basis_weights_csv)
    if bw.empty or "feature" not in bw.columns:
        return
    families = [c for c in bw.columns if c not in ("feature", "factor")]
    if not families:
        return
    cont_set = set(continuous_features)
    cat_set = set(categorical_features)
    groups = {}
    for label, fset in [("Continuous", cont_set), ("Categorical", cat_set)]:
        subset = bw[bw["feature"].isin(fset)]
        if not subset.empty:
            groups[label] = subset[families].mean().to_dict()
    if not groups:
        return
    group_names = list(groups.keys())
    x = np.arange(len(families))
    width = 0.8 / len(group_names)
    colors = {"Continuous": "#4C72B0", "Categorical": "#C44E52"}
    fig, ax = plt.subplots(figsize=(6, 4))
    for gi, gname in enumerate(group_names):
        vals = [groups[gname].get(f, 0) for f in families]
        offset = (gi - (len(group_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width * 0.9, label=gname, color=colors.get(gname, "#999"))
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "\n") for f in families], fontsize=9)
    ax.set_ylabel("Average Weight")
    ax.set_ylim(0, max(0.6, ax.get_ylim()[1] * 1.1))
    ax.legend(frameon=False)
    ax.set_title(title)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_interpretability_panel(
    support_probs_csv: Path,
    basis_weights_csv: Path,
    top_basis_csv: Path,
    continuous_features: Sequence[str],
    categorical_features: Sequence[str],
    out_path: Path,
    threshold: float = 0.5,
    dataset_name: str = "",
) -> None:
    """Combined 2×2 interpretability panel for a single dataset."""
    if not support_probs_csv.exists() or not basis_weights_csv.exists():
        return
    sp = pd.read_csv(support_probs_csv, index_col=0)
    bw = pd.read_csv(basis_weights_csv)
    if sp.empty or bw.empty:
        return
    families = [c for c in bw.columns if c not in ("feature", "factor")]
    binary = (sp.values >= threshold).astype(float)
    nnz_per_feature = binary.sum(axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    suptitle = (
        f"Interpretability Panel — {dataset_name}" if dataset_name else "Interpretability Panel"
    )
    fig.suptitle(suptitle, fontsize=13, y=1.01)

    # (0,0) Binarised support heatmap
    ax = axes[0, 0]
    cmap = plt.cm.colors.ListedColormap(["#f0f0f0", "#2171b5"])
    ax.imshow(binary, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(sp.shape[1]))
    ax.set_xticklabels(sp.columns, fontsize=6)
    ax.set_yticks(range(sp.shape[0]))
    ylabels = [f"{n} [{int(c)}]" for n, c in zip(sp.index, nnz_per_feature)]
    ax.set_yticklabels(ylabels, fontsize=6)
    ax.set_title("(a) Support Structure (binarised)", fontsize=9)

    # (0,1) Support prob distribution
    ax = axes[0, 1]
    flat = sp.values.flatten()
    ax.hist(flat, bins=30, color="#2171b5", edgecolor="white", alpha=0.85)
    ax.axvline(threshold, color="red", ls="--", lw=1, label=f"θ={threshold}")
    frac_on = (flat >= threshold).mean()
    frac_off = (flat < threshold).mean()
    ax.set_xlabel("Support probability")
    ax.set_ylabel("Count")
    ax.set_title(f"(b) Support Distribution (ON={frac_on:.0%}, OFF={frac_off:.0%})", fontsize=9)
    ax.legend(fontsize=8)

    # (1,0) Per-feature dominant basis composition (stacked bar)
    ax = axes[1, 0]
    cont_set, cat_set = set(continuous_features), set(categorical_features)
    bw_feats = set(bw["feature"].unique())
    # If bw uses encoded names (f0, f1, ...) but cont/cat use original names,
    # build positional mapping from support_probs index order.
    if cont_set and not (cont_set & bw_feats) and all(f.startswith("f") for f in bw_feats):
        all_orig = list(continuous_features) + list(categorical_features)
        encoded_order = list(sp.index)  # f0, f1, ... in model order
        if len(encoded_order) == len(all_orig):
            enc2orig = dict(zip(encoded_order, all_orig))
            bw = bw.copy()
            bw["feature"] = bw["feature"].map(enc2orig)
    # Average across factors to get per-feature basis composition
    feat_avg = bw.groupby("feature")[families].mean()
    # Sort: continuous first (sorted), then categorical (sorted)
    cont_sorted = sorted([f for f in feat_avg.index if f in cont_set])
    cat_sorted = sorted([f for f in feat_avg.index if f in cat_set])
    other_sorted = sorted([f for f in feat_avg.index if f not in cont_set and f not in cat_set])
    feat_order = cont_sorted + cat_sorted + other_sorted
    feat_avg = feat_avg.loc[[f for f in feat_order if f in feat_avg.index]]
    if not feat_avg.empty:
        basis_colors = {"chebyshev": "#E74C3C", "fourier": "#3498DB", "piecewise_linear": "#2ECC71"}
        # Reverse so first item (top of list) appears at top of plot
        feat_avg = feat_avg.iloc[::-1]
        y_pos = np.arange(len(feat_avg))
        left = np.zeros(len(feat_avg))
        for fam in families:
            vals = feat_avg[fam].values
            colour = basis_colors.get(fam, "#888888")
            ax.barh(
                y_pos,
                vals,
                left=left,
                height=0.7,
                color=colour,
                edgecolor="white",
                linewidth=0.4,
                label=fam.replace("_", " ").title(),
            )
            left += vals
        ax.set_yticks(y_pos)
        # Shorten long names and annotate type
        feat_labels = []
        for f in feat_avg.index:
            tag = "C" if f in cont_set else ("K" if f in cat_set else "?")
            short = f if len(f) <= 16 else f[:14] + "…"
            feat_labels.append(f"{short} [{tag}]")
        ax.set_yticklabels(feat_labels, fontsize=5.5)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Basis Weight", fontsize=7)
        ax.legend(fontsize=6, loc="lower right", frameon=True, framealpha=0.85)
        # Draw separator line between continuous and categorical
        if cont_sorted and cat_sorted:
            sep_y = len(cat_sorted) + len(other_sorted) - 0.5
            ax.axhline(sep_y, color="#999999", ls="--", lw=0.6, alpha=0.7)
    ax.set_title("(c) Per-Feature Basis Composition", fontsize=9)

    # (1,1) Basis entropy histogram
    ax = axes[1, 1]
    if families:
        w = bw[families].values
        entropy = -(w * np.log(w + 1e-8)).sum(axis=1)
        max_ent = np.log(len(families))
        ax.hist(entropy, bins=25, color="#55A868", edgecolor="white", alpha=0.85)
        ax.axvline(max_ent, color="red", ls="--", lw=1, label=f"Uniform H={max_ent:.3f}")
        ax.set_xlabel("Basis Entropy H(w)")
        ax.set_ylabel("Count")
        ax.set_title(f"(d) Basis Selection Entropy (mean={entropy.mean():.3f})", fontsize=9)
        ax.legend(fontsize=8)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_phi_curves(
    generator,
    pairs: Sequence[Tuple[int, int]],
    out_path: Path,
    n_points: int = 200,
    feature_names: Optional[Sequence[str]] = None,
) -> None:
    # 2x4 panel layout so each (j, k) pair is readable as an independent response.
    rows, cols = 2, 4
    max_panels = rows * cols
    use_pairs = list(pairs)[:max_panels]
    fig, axes = plt.subplots(rows, cols, figsize=(16, 7), sharex=True)
    axes_arr = np.asarray(axes).reshape(-1)

    u = np.linspace(-1.0, 1.0, n_points, dtype=np.float32)
    u_t = generator.coeff.new_tensor(u)
    basis_stack = generator.basis.stacked(u_t)
    basis_weights = None
    if hasattr(generator, "basis_weights_target"):
        basis_weights = generator.basis_weights_target().detach()
    basis_family_names = list(getattr(generator, "basis_family_names", lambda: tuple())())

    for idx, (j, k) in enumerate(use_pairs):
        ax = axes_arr[idx]
        coeff_jk = generator.coeff[j, k].detach()
        mask_jk = generator.basis_mask[j, k].detach()
        if coeff_jk.ndim == 3:
            # Per-family coefficients: [n_families, max_w, k_max]
            active_width = coeff_jk.shape[1]
            if hasattr(generator, "target_widths") and 0 <= j < len(generator.target_widths):
                active_width = int(generator.target_widths[j])
            coeff_eff = coeff_jk[:, :active_width] * mask_jk.unsqueeze(0).unsqueeze(
                1
            )  # [n_families, active_w, k_max]
            # basis_stack: [n_points, n_families, k_max]
            family_phi = torch.einsum(
                "nfk,fwk->nfw", basis_stack, coeff_eff
            )  # [n_points, n_families, active_w]
            if basis_weights is not None:
                phi_multi = (family_phi * basis_weights[j, k].view(1, -1, 1)).sum(dim=1)
                top_family = (
                    basis_family_names[int(torch.argmax(basis_weights[j, k]).item())]
                    if basis_family_names
                    else "mixed"
                )
            else:
                phi_multi = family_phi.mean(dim=1)
                top_family = "mixed"
            phi = phi_multi.mean(dim=1).detach().cpu().numpy()
        elif coeff_jk.ndim == 2:
            active_width = coeff_jk.shape[0]
            if hasattr(generator, "target_widths") and 0 <= j < len(generator.target_widths):
                active_width = int(generator.target_widths[j])
            coeff_eff = coeff_jk[:active_width] * mask_jk.unsqueeze(0)
            family_phi = torch.einsum("nfk,wk->nfw", basis_stack, coeff_eff)
            if basis_weights is not None:
                phi_multi = (family_phi * basis_weights[j, k].view(1, -1, 1)).sum(dim=1)
                top_family = (
                    basis_family_names[int(torch.argmax(basis_weights[j, k]).item())]
                    if basis_family_names
                    else "mixed"
                )
            else:
                phi_multi = family_phi.mean(dim=1)
                top_family = "mixed"
            phi = phi_multi.mean(dim=1).detach().cpu().numpy()
        else:
            coeff = coeff_jk * mask_jk
            family_phi = torch.einsum("nfk,k->nf", basis_stack, coeff)
            if basis_weights is not None:
                phi = (
                    (family_phi * basis_weights[j, k].view(1, -1)).sum(dim=1).detach().cpu().numpy()
                )
                top_family = (
                    basis_family_names[int(torch.argmax(basis_weights[j, k]).item())]
                    if basis_family_names
                    else "mixed"
                )
            else:
                phi = family_phi.mean(dim=1).detach().cpu().numpy()
                top_family = "mixed"
        ax.plot(u, phi, color="#2a6f97", linewidth=1.8)
        ax.axhline(0.0, color="0.75", linewidth=0.8, linestyle="--")
        target_name = f"dim {j}"
        if feature_names is not None and 0 <= j < len(feature_names):
            target_name = str(feature_names[j])
        ax.set_title(f"Factor {k + 1} -> {target_name} [{top_family}]", fontsize=10)
        ax.set_xlabel("u_k")
        ax.set_ylabel("phi(u_k)")

    for idx in range(len(use_pairs), max_panels):
        axes_arr[idx].axis("off")

    fig.suptitle("KAN Univariate Response Curves", y=1.02, fontsize=13)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_phi_fancy(
    decoder,
    pairs: Sequence[Tuple[int, int]],
    out_path: Path,
    n_points: int = 300,
    feature_names: Optional[Sequence[str]] = None,
    dataset_name: str = "",
    model_label: str = "FG",
) -> None:
    """Publication-quality KAN basis decomposition figure.

    For each (feature_j, factor_k) pair, shows the per-basis-family
    contribution (Chebyshev / Fourier / Piecewise-Linear) as colored
    filled curves, the combined phi response, and the linear base component.
    """
    # Basis family styling
    _FAMILY_COLORS = {
        "chebyshev": "#2166ac",
        "fourier": "#b2182b",
        "piecewise_linear": "#1b7837",
    }
    _FAMILY_LABELS = {
        "chebyshev": "Chebyshev $T_n$",
        "fourier": "Fourier",
        "piecewise_linear": "PW-Linear",
    }

    max_panels = 8
    use_pairs = list(pairs)[:max_panels]
    n_pairs = len(use_pairs)
    if n_pairs == 0:
        return
    ncols = min(4, n_pairs)
    nrows = (n_pairs + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 3.5 * nrows),
        sharex=True,
    )
    axes_arr = np.asarray(axes).reshape(-1) if n_pairs > 1 else np.array([axes])

    u = np.linspace(-1.0, 1.0, n_points, dtype=np.float32)
    u_t = torch.tensor(u)

    # Detect architecture: FGDecoder vs old CTGAN generator
    hasattr(decoder, "shared_basis") or (
        hasattr(decoder, "basis") and hasattr(decoder.basis, "stacked")
    )
    basis_family_names = (
        list(decoder.basis_family_names()) if hasattr(decoder, "basis_family_names") else []
    )
    n_families = len(basis_family_names)

    # Evaluate basis functions: shape [n_points, n_families, k_max]
    if hasattr(decoder, "shared_basis"):
        # FGDecoder path: shared_basis expects [B, m] -> [B, m, F, K]
        # We evaluate per-factor by providing a single-factor input
        u_2d = u_t.unsqueeze(1)  # [n_points, 1]
        basis_stack = decoder.shared_basis(u_2d)[:, 0]  # [n_points, F, K]
    elif hasattr(decoder, "basis") and hasattr(decoder.basis, "stacked"):
        basis_stack = decoder.basis.stacked(u_t)  # [n_points, F, K]
    else:
        return

    basis_weights = None
    if hasattr(decoder, "basis_weights_target"):
        bw = decoder.basis_weights_target()
        if bw is not None:
            basis_weights = bw.detach()

    # Get coefficients and base_weight
    coeff = decoder.coeff
    if coeff is None:
        return
    coeff = coeff.detach()
    has_readout_rank = hasattr(decoder, "_readout_rank") and decoder._readout_rank > 0
    has_base_weight = hasattr(decoder, "base_weight")
    base_weight = decoder.base_weight.detach() if has_base_weight else None
    u_tanh_scale = getattr(decoder, "u_tanh_scale", 2.0)

    basis_mask = decoder.basis_mask
    if basis_mask is not None:
        basis_mask = basis_mask.detach()

    for idx, (j, k) in enumerate(use_pairs):
        ax = axes_arr[idx]

        # --- Compute per-family phi curves ---
        # coeff shape: [n_t, m, n_fam, rank_or_w, k_max]
        if coeff.ndim == 5:
            coeff_jk = coeff[j, k]  # [n_fam, rank, k_max] or [n_fam, w, k_max]
            mask_jk = basis_mask[j, k] if basis_mask is not None else torch.ones(coeff_jk.shape[-1])
            # Apply mask: [n_fam, rank, k_max]
            coeff_jk_m = coeff_jk * mask_jk.unsqueeze(0).unsqueeze(1)

            if has_readout_rank:
                # Low-rank: coeff_basis [n_fam, rank, k_max]
                # rank_out[n, f] = sum_k coeff_basis[f, r, k] * basis[n, f, k] -> [n, f, rank]
                rank_out = torch.einsum("frk,nfk->nfr", coeff_jk_m, basis_stack)
                # readout: [rank, max_w]
                readout_jk = decoder._coeff_readout[j, k].detach()  # [rank, max_w]
                # family_phi: [n, f, w]
                family_phi = torch.einsum("nfr,rw->nfw", rank_out, readout_jk)
            else:
                # Full-rank: coeff [n_fam, w, k_max]
                family_phi = torch.einsum("fwk,nfk->nfw", coeff_jk_m, basis_stack)  # [n, f, w]

            # Mean over output width for visualization
            tw = (
                int(decoder.target_widths[j])
                if hasattr(decoder, "target_widths")
                else family_phi.shape[-1]
            )
            family_phi_avg = family_phi[:, :, :tw].mean(dim=-1)  # [n_points, n_families]
        elif coeff.ndim == 3:
            coeff_jk = coeff[j, k]  # [k_max] (1D)
            mask_jk = basis_mask[j, k] if basis_mask is not None else torch.ones_like(coeff_jk)
            # Old-style: mixed families
            family_phi_raw = torch.einsum("nfk,k->nf", basis_stack, coeff_jk * mask_jk)
            family_phi_avg = family_phi_raw  # [n_points, n_families]
        else:
            continue

        # Weights per family
        w_fam = None
        if basis_weights is not None and j < basis_weights.shape[0] and k < basis_weights.shape[1]:
            w_fam = basis_weights[j, k].cpu().numpy()  # [n_families]

        # Compute combined phi
        family_np = family_phi_avg.detach().cpu().numpy()  # [n_points, n_families]
        if w_fam is not None:
            combined = (family_np * w_fam[np.newaxis, :]).sum(axis=1)
        else:
            combined = family_np.mean(axis=1)

        # Base (linear) component
        base_curve = np.zeros(n_points)
        if base_weight is not None and j < base_weight.shape[0] and k < base_weight.shape[1]:
            bw_jk = base_weight[j, k].cpu().numpy()  # [max_w]
            bw_limit = getattr(decoder, "base_weight_limit", 0.5)
            bw_eff = float(bw_limit) * np.tanh(bw_jk[:tw].mean())
            base_curve = bw_eff * u / float(u_tanh_scale)

        # === Plot with fancy styling ===
        # Fill per-family contributions
        for fi in range(n_families):
            fname = basis_family_names[fi] if fi < len(basis_family_names) else f"family_{fi}"
            color = _FAMILY_COLORS.get(fname, f"C{fi}")
            label = _FAMILY_LABELS.get(fname, fname)
            weight_str = f" ({w_fam[fi]:.0%})" if w_fam is not None else ""
            curve = family_np[:, fi]
            if w_fam is not None:
                curve = curve * w_fam[fi]
            ax.fill_between(u, 0, curve, alpha=0.12, color=color, linewidth=0)
            ax.plot(u, curve, color=color, linewidth=1.0, alpha=0.7, label=f"{label}{weight_str}")

        # Combined phi (bold)
        ax.plot(u, combined, color="#333333", linewidth=2.0, alpha=0.9, label="Combined $\\phi$")

        # Base (linear) component (dashed)
        if np.abs(base_curve).max() > 1e-6:
            ax.plot(
                u,
                base_curve,
                color="#999999",
                linewidth=1.2,
                linestyle="--",
                alpha=0.7,
                label="Base (linear)",
            )

        # Total = combined + base
        total = combined + base_curve
        ax.plot(
            u,
            total,
            color="black",
            linewidth=1.5,
            alpha=0.6,
            linestyle=":",
            label="Total $\\phi + \\mathrm{base}$",
        )

        ax.axhline(0.0, color="0.8", linewidth=0.6, linestyle="-", zorder=0)

        # Title: feature name + dominant basis
        target_name = f"dim {j}"
        if feature_names is not None and 0 <= j < len(feature_names):
            target_name = str(feature_names[j])
        if len(target_name) > 18:
            target_name = target_name[:16] + "…"
        dominant = ""
        if w_fam is not None and len(basis_family_names) > 0:
            top_fi = int(np.argmax(w_fam))
            dominant = basis_family_names[top_fi].replace("_", "-")
        ax.set_title(
            f"F{k + 1} → {target_name}" + (f"\n[{dominant}]" if dominant else ""),
            fontsize=8.5,
            fontweight="medium",
            pad=4,
        )
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("$u_k$", fontsize=9)
        ax.set_ylabel("$\\phi(u_k)$", fontsize=9)
        ax.tick_params(labelsize=7)

        # Inside legend only for first panel
        if idx == 0:
            ax.legend(
                fontsize=5.5,
                loc="best",
                frameon=True,
                fancybox=True,
                framealpha=0.85,
                edgecolor="none",
            )

    # Hide unused panels
    for idx in range(n_pairs, nrows * ncols):
        axes_arr[idx].axis("off")

    suptitle = "KAN Basis Decomposition"
    if dataset_name:
        suptitle += f" — {dataset_name}"
    if model_label:
        suptitle += f" ({model_label})"
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=1.02)

    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_training_curves(train_log_path: Path, out_path: Path) -> None:
    if not train_log_path.exists():
        return
    df = pd.read_csv(train_log_path)
    if "step" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    for col in ["lossD", "lossG", "reg_total", "reg_smooth", "reg_gate", "reg_decorr"]:
        if col in df.columns:
            ax.plot(df["step"], df[col], label=col, linewidth=1.3)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title("Training Curves")
    ax.legend(loc="best", fontsize=8, frameon=False)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_distributions(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    cols_to_plot: Sequence[str],
    out_path: Path,
    model_label: str = "FG",
) -> None:
    cols = [c for c in cols_to_plot if c in real_df.columns and c in synth_df.columns]
    if not cols:
        return
    real_num = _as_numeric(real_df, cols)
    synth_num = _as_numeric(synth_df, cols)

    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.8), squeeze=False)
    for ax, col in zip(axes.ravel(), cols):
        r = real_num[col].dropna().to_numpy()
        s = synth_num[col].dropna().to_numpy()
        if r.size < 2 or s.size < 2:
            ax.hist(r, bins=20, alpha=0.45, label="Real", color="#1f77b4", density=True)
            ax.hist(s, bins=20, alpha=0.45, label=model_label, color="#ff7f0e", density=True)
        elif sns is not None:
            sns.kdeplot(
                x=r, fill=True, label="Real", ax=ax, color="#1f77b4", alpha=0.45, linewidth=1.4
            )
            sns.kdeplot(
                x=s, fill=True, label=model_label, ax=ax, color="#ff7f0e", alpha=0.45, linewidth=1.4
            )
        else:
            ax.hist(r, bins=30, alpha=0.45, label="Real", color="#1f77b4", density=True)
            ax.hist(s, bins=30, alpha=0.45, label=model_label, color="#ff7f0e", density=True)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(loc="best", frameon=False, fontsize=8)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_correlation_heatmaps(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    cols_to_plot: Sequence[str],
    out_path: Path,
) -> None:
    cols = [c for c in cols_to_plot if c in real_df.columns and c in synth_df.columns]
    if len(cols) < 2:
        return
    real_num = _as_numeric(real_df, cols).fillna(0.0)
    synth_num = _as_numeric(synth_df, cols).fillna(0.0)
    real_corr = real_num.corr().fillna(0.0)
    synth_corr = synth_num.corr().fillna(0.0)
    abs_diff = (real_corr - synth_corr).abs()

    mask = np.triu(np.ones_like(real_corr, dtype=bool), k=1)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True, sharey=True)
    labels = ["Real Correlation", "Synthetic Correlation", "Abs Difference"]
    mats = [real_corr, synth_corr, abs_diff]
    cmaps = ["RdBu_r", "RdBu_r", "rocket_r"]
    vmins = [-1.0, -1.0, 0.0]
    vmaxs = [
        1.0,
        1.0,
        float(np.nanmax(abs_diff.to_numpy())) if np.isfinite(abs_diff.to_numpy()).any() else 1.0,
    ]

    for ax, mat, label, cmap, vmin, vmax in zip(axes, mats, labels, cmaps, vmins, vmaxs):
        if sns is not None:
            sns.heatmap(
                mat,
                mask=mask,
                cmap=cmap,
                vmin=vmin,
                vmax=max(vmax, vmin + 1e-6),
                square=True,
                ax=ax,
                cbar=True,
                xticklabels=True,
                yticklabels=True,
            )
        else:
            shown = np.ma.array(mat.to_numpy(), mask=mask)
            im = ax.imshow(shown, cmap=cmap, vmin=vmin, vmax=max(vmax, vmin + 1e-6))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(np.arange(len(cols)))
            ax.set_yticks(np.arange(len(cols)))
            ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(cols, fontsize=8)
        ax.set_title(label, fontsize=11)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    if sns is not None:
        sns.despine(fig=fig, left=True, bottom=True)
    _save_close(fig, out_path)


def plot_distribution_small_multiples(
    real_df: pd.DataFrame,
    synth_by_model: Dict[str, pd.DataFrame],
    columns: Sequence[str],
    out_path: Path,
    model_order: Optional[Sequence[str]] = None,
) -> None:
    synth_by_model = {_model_key(name): frame for name, frame in synth_by_model.items()}
    cols = [
        c
        for c in columns
        if c in real_df.columns and any(c in df.columns for df in synth_by_model.values())
    ]
    models = [
        _model_key(m)
        for m in (model_order or _ordered_model_names(list(synth_by_model.keys())))
        if _model_key(m) in synth_by_model
    ]
    if not cols or not models:
        return

    fig, axes = plt.subplots(
        len(cols),
        len(models),
        figsize=(4.0 * len(models), 3.1 * len(cols)),
        squeeze=False,
        sharex="row",
        sharey="row",
    )

    legend_handles = None
    for row_idx, col in enumerate(cols):
        real_vals = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy()
        for col_idx, model_name in enumerate(models):
            ax = axes[row_idx, col_idx]
            synth_df = synth_by_model[_model_key(model_name)]
            synth_vals = (
                pd.to_numeric(synth_df[col], errors="coerce").dropna().to_numpy()
                if col in synth_df.columns
                else np.array([])
            )

            if _can_kde(real_vals) and sns is not None:
                sns.kdeplot(
                    x=real_vals, ax=ax, color="#777777", fill=True, alpha=0.25, linewidth=0.0
                )
                sns.kdeplot(x=real_vals, ax=ax, color="#666666", linewidth=1.1)
            elif real_vals.size > 0:
                ax.hist(real_vals, bins=30, density=True, color="#bdbdbd", alpha=0.45)

            if _can_kde(synth_vals) and sns is not None:
                synth_line = sns.kdeplot(x=synth_vals, ax=ax, color="#c1121f", linewidth=2.1)
                if legend_handles is None:
                    legend_handles = synth_line.lines[-1]
            elif synth_vals.size > 0:
                ax.hist(
                    synth_vals,
                    bins=30,
                    density=True,
                    histtype="step",
                    color="#c1121f",
                    linewidth=2.0,
                )

            if row_idx == 0:
                ax.set_title(
                    _model_display_name(model_name),
                    fontsize=11,
                    fontweight="bold" if _model_key(model_name) == "fg_ctgan" else None,
                )
            if col_idx == 0:
                ax.set_ylabel(f"{col}\nDensity")
            else:
                ax.set_ylabel("")
            if row_idx == len(cols) - 1:
                ax.set_xlabel(col)
            else:
                ax.set_xlabel("")
            ax.grid(True, axis="y", alpha=0.18)
            if _model_key(model_name) == "fg_ctgan":
                for spine in ax.spines.values():
                    spine.set_linewidth(1.6)
                    spine.set_edgecolor("#0b5d7a")

    first_ax = axes[0, 0]
    handles = [
        Line2D([0], [0], color="#666666", linewidth=6, alpha=0.35),
        Line2D([0], [0], color="#c1121f", linewidth=2.2),
    ]
    first_ax.legend(handles, ["Real", "Synthetic"], loc="best", frameon=False, fontsize=8)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_correlation_error_heatmaps(
    real_df: pd.DataFrame,
    synth_by_model: Dict[str, pd.DataFrame],
    cols_to_plot: Sequence[str],
    out_path: Path,
    model_order: Optional[Sequence[str]] = None,
) -> None:
    synth_by_model = {_model_key(name): frame for name, frame in synth_by_model.items()}
    cols = [
        c
        for c in cols_to_plot
        if c in real_df.columns and all(c in df.columns for df in synth_by_model.values())
    ]
    models = [
        _model_key(m)
        for m in (model_order or _ordered_model_names(list(synth_by_model.keys())))
        if _model_key(m) in synth_by_model
    ]
    if len(cols) < 2 or not models:
        return

    real_corr = _as_numeric(real_df, cols).fillna(0.0).corr().fillna(0.0)
    diffs = {}
    vmax = 0.0
    for model_name in models:
        synth_corr = (
            _as_numeric(synth_by_model[_model_key(model_name)], cols).fillna(0.0).corr().fillna(0.0)
        )
        diff = (real_corr - synth_corr).abs()
        diffs[_model_key(model_name)] = diff
        vmax = max(vmax, float(np.nanmax(diff.to_numpy())))
    vmax = max(vmax, 1e-6)

    ncols = min(3, len(models))
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.1 * ncols, 4.7 * nrows), squeeze=False, sharex=True, sharey=True
    )
    mask = np.triu(np.ones((len(cols), len(cols)), dtype=bool), k=1)
    mappable = None

    for ax, model_name in zip(axes.ravel(), models):
        diff = diffs[_model_key(model_name)]
        if sns is not None:
            hm = sns.heatmap(
                diff,
                mask=mask,
                cmap="Reds",
                vmin=0.0,
                vmax=vmax,
                square=True,
                ax=ax,
                cbar=False,
                xticklabels=True,
                yticklabels=True,
            )
            if mappable is None and hm.collections:
                mappable = hm.collections[0]
        else:
            shown = np.ma.array(diff.to_numpy(), mask=mask)
            mappable = ax.imshow(shown, cmap="Reds", vmin=0.0, vmax=vmax)
            ax.set_xticks(np.arange(len(cols)))
            ax.set_yticks(np.arange(len(cols)))
            ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(cols, fontsize=8)
        mean_delta = float(np.nanmean(diff.to_numpy()))
        ax.set_title(
            f"{_model_display_name(model_name)} | mean Δ={mean_delta:.3f}",
            fontsize=10.5,
            color="#0b5d7a" if _model_key(model_name) == "fg_ctgan" else "black",
            fontweight="bold" if _model_key(model_name) == "fg_ctgan" else None,
        )
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    for ax in axes.ravel()[len(models) :]:
        ax.axis("off")

    if mappable is not None:
        fig.colorbar(
            mappable,
            ax=axes.ravel().tolist(),
            fraction=0.025,
            pad=0.02,
            label="|Corr(real) - Corr(fake)|",
        )
    if sns is not None:
        sns.despine(fig=fig, left=True, bottom=True)
    _save_close(fig, out_path)


def plot_manifold_overlap(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    cols_to_use: Sequence[str],
    out_path: Path,
    method: str = "auto",
    max_points: int = 2000,
    random_state: int = 42,
) -> None:
    cols = [c for c in cols_to_use if c in real_df.columns and c in synth_df.columns]
    if not cols:
        return

    rng = np.random.default_rng(random_state)
    n_real = min(len(real_df), max_points)
    n_synth = min(len(synth_df), max_points)
    if n_real < 10 or n_synth < 10:
        return

    real_part = real_df.iloc[rng.choice(len(real_df), size=n_real, replace=False)][cols].copy()
    synth_part = synth_df.iloc[rng.choice(len(synth_df), size=n_synth, replace=False)][cols].copy()
    real_part["__source__"] = "Real"
    synth_part["__source__"] = "FG"
    both = pd.concat([real_part, synth_part], axis=0, ignore_index=True)
    y = both["__source__"].to_numpy()
    x_raw = both.drop(columns=["__source__"])
    x = pd.get_dummies(x_raw, drop_first=False)
    x = x.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(np.float32)
    if x.shape[1] < 2:
        return

    try:
        from sklearn.preprocessing import StandardScaler

        x = StandardScaler(with_mean=True, with_std=True).fit_transform(x)
    except Exception:
        pass

    embedding = None
    method_used = "t-SNE"
    if method in {"auto", "umap"}:
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=25,
                min_dist=0.2,
                random_state=random_state,
            )
            embedding = reducer.fit_transform(x)
            method_used = "UMAP"
        except Exception:
            embedding = None
            method_used = "t-SNE"

    if embedding is None:
        from sklearn.manifold import TSNE

        n_total = x.shape[0]
        perplexity = min(30, max(5, (n_total - 1) // 3))
        reducer = TSNE(
            n_components=2,
            random_state=random_state,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
        )
        embedding = reducer.fit_transform(x)

    emb_df = pd.DataFrame({"x": embedding[:, 0], "y": embedding[:, 1], "source": y})
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    if sns is not None:
        sns.scatterplot(
            data=emb_df,
            x="x",
            y="y",
            hue="source",
            palette={"Real": "#1f77b4", "FG": "#ff7f0e"},
            alpha=0.55,
            s=24,
            linewidth=0.0,
            ax=ax,
        )
    else:
        for source, color in [("Real", "#1f77b4"), ("FG", "#ff7f0e")]:
            sub = emb_df[emb_df["source"] == source]
            ax.scatter(sub["x"], sub["y"], label=source, color=color, alpha=0.55, s=24)
        ax.legend(loc="best", frameon=False)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(f"{method_used} Manifold Overlap")
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_dcr_histogram(
    real_x: np.ndarray,
    fake_x: np.ndarray,
    out_path: Path,
    sample_size: int = 2000,
    random_state: int = 42,
) -> None:
    if real_x.ndim != 2 or fake_x.ndim != 2:
        return
    if real_x.shape[1] != fake_x.shape[1]:
        return
    if len(real_x) == 0 or len(fake_x) == 0:
        return

    from sklearn.metrics import pairwise_distances

    rng = np.random.default_rng(random_state)
    n_real = min(len(real_x), int(sample_size))
    n_fake = min(len(fake_x), int(sample_size))
    real_idx = rng.choice(len(real_x), size=n_real, replace=False)
    fake_idx = rng.choice(len(fake_x), size=n_fake, replace=False)
    rx = np.nan_to_num(real_x[real_idx], nan=0.0, posinf=0.0, neginf=0.0)
    fx = np.nan_to_num(fake_x[fake_idx], nan=0.0, posinf=0.0, neginf=0.0)

    dists = pairwise_distances(fx, rx, metric="euclidean")
    min_dists = np.min(dists, axis=1)
    dcr_mean = float(np.mean(min_dists))
    dcr_p5 = float(np.percentile(min_dists, 5))

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    if sns is not None and len(min_dists) > 2:
        sns.histplot(
            min_dists, bins=40, stat="density", color="#ff7f0e", alpha=0.35, ax=ax, label="FG"
        )
        sns.kdeplot(min_dists, color="#d62728", linewidth=1.7, ax=ax)
    else:
        ax.hist(min_dists, bins=40, density=True, color="#ff7f0e", alpha=0.35, label="FG")
    ax.axvline(
        dcr_mean, color="#1f77b4", linestyle="--", linewidth=1.6, label=f"Mean={dcr_mean:.4f}"
    )
    ax.axvline(dcr_p5, color="#2ca02c", linestyle=":", linewidth=1.8, label=f"P5={dcr_p5:.4f}")
    ax.set_xlabel("Distance to Closest Real Record")
    ax.set_ylabel("Density")
    ax.set_title("Privacy DCR Distribution")
    ax.legend(loc="best", frameon=False)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_seed_errorbar(
    results_df: pd.DataFrame,
    out_path: Path,
    metric_col: str = "corr_error",
) -> None:
    if metric_col not in results_df.columns or "model" not in results_df.columns:
        return
    df = results_df[["model", metric_col]].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric_col, "model"])
    if len(df) == 0:
        return
    agg = df.groupby("model", as_index=False)[metric_col].agg(["mean", "std"]).reset_index()
    if len(agg) == 0:
        return
    x = np.arange(len(agg))
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.errorbar(
        x,
        agg["mean"].to_numpy(),
        yerr=agg["std"].fillna(0.0).to_numpy(),
        fmt="o",
        color="#2a6f97",
        ecolor="#2a6f97",
        elinewidth=1.5,
        capsize=4,
        markersize=7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(agg["model"].map(_model_display_name).tolist(), rotation=20, ha="right")
    ax.set_ylabel(metric_col)
    ax.set_title(f"Seed Stability ({metric_col}: mean ± std)")
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_seed_boxplot(
    results_df: pd.DataFrame,
    out_path: Path,
    metric_col: str = "corr_error",
) -> None:
    if metric_col not in results_df.columns or "model" not in results_df.columns:
        return
    df = results_df[["model", metric_col]].copy()
    if "dataset" in results_df.columns:
        df["dataset"] = results_df["dataset"].astype(str)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric_col, "model"])
    if len(df) == 0:
        return

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    if sns is not None:
        sns.boxplot(data=df, x="model", y=metric_col, ax=ax, color="#dbe9f4", showfliers=False)
        if "dataset" in df.columns:
            sns.stripplot(
                data=df,
                x="model",
                y=metric_col,
                hue="dataset",
                dodge=False,
                alpha=0.55,
                size=4,
                ax=ax,
            )
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, loc="best", frameon=False, fontsize=8, title="dataset")
    else:
        models = sorted(df["model"].astype(str).unique().tolist())
        values = [df[df["model"].astype(str) == m][metric_col].to_numpy() for m in models]
        ax.boxplot(values, labels=models, showfliers=False)
        ax.tick_params(axis="x", rotation=20)
    ax.set_title(f"Per-Seed Distribution ({metric_col})")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric_col)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_dataset_summary_violin(
    results_df: pd.DataFrame,
    out_path: Path,
    metric_col: str = "corr_error",
) -> None:
    if (
        metric_col not in results_df.columns
        or "model" not in results_df.columns
        or "dataset" not in results_df.columns
    ):
        return
    df = results_df[["dataset", "model", metric_col]].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["dataset", "model", metric_col])
    if len(df) == 0:
        return

    # Aggregate seeds first, then compare distribution across datasets per model.
    agg = df.groupby(["dataset", "model"], as_index=False)[metric_col].mean()
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    if sns is not None:
        sns.violinplot(
            data=agg, x="model", y=metric_col, inner="box", cut=0, ax=ax, color="#d7e7f3"
        )
        sns.stripplot(
            data=agg, x="model", y=metric_col, hue="dataset", dodge=False, alpha=0.6, size=4, ax=ax
        )
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="best", frameon=False, fontsize=8, title="dataset")
    else:
        models = sorted(agg["model"].astype(str).unique().tolist())
        vals = [agg[agg["model"].astype(str) == m][metric_col].to_numpy() for m in models]
        ax.boxplot(vals, labels=models, showfliers=False)
        ax.tick_params(axis="x", rotation=20)
    ax.set_title(f"Across-Dataset Distribution ({metric_col})")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric_col)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_pareto(
    results_df: pd.DataFrame,
    out_path: Path,
    x_col: str = "train_wall_clock_sec",
    y_col: str = "corr_error",
) -> None:
    if (
        x_col not in results_df.columns
        or y_col not in results_df.columns
        or "model" not in results_df.columns
    ):
        return
    df = results_df[[x_col, y_col, "model"]].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_col, y_col, "model"])
    if len(df) == 0:
        return

    model_names = sorted(df["model"].astype(str).unique().tolist())
    colors = plt.cm.tab10(np.linspace(0, 1, max(3, len(model_names))))
    palette = {name: colors[i] for i, name in enumerate(model_names)}

    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    mean_rows: List[dict] = []
    for model_name, g in df.groupby("model"):
        c = palette[str(model_name)]
        ax.scatter(g[x_col], g[y_col], color=c, s=35, alpha=0.22, linewidth=0.0)
        mx = float(g[x_col].mean())
        my = float(g[y_col].mean())
        marker = "*" if _model_key(model_name) == "fg_ctgan" else "o"
        size = 280 if marker == "*" else 95
        ax.scatter(
            [mx],
            [my],
            color=c,
            s=size,
            marker=marker,
            edgecolor="black",
            linewidth=0.7,
            label=_model_display_name(model_name),
            zorder=5,
        )
        ax.text(mx, my, f" {_model_display_name(model_name)}", va="center", fontsize=9)
        mean_rows.append({"model": model_name, x_col: mx, y_col: my})

    mean_df = pd.DataFrame(mean_rows)
    frontier = _pareto_frontier(mean_df, x_col=x_col, y_col=y_col)
    if len(frontier) >= 2:
        ax.plot(
            frontier[x_col],
            frontier[y_col],
            color="black",
            linewidth=1.4,
            linestyle="--",
            label="Pareto Frontier",
        )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title("Pareto: Efficiency vs Quality")
    ax.legend(loc="best", frameon=False)
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


# ---------------------------------------------------------------------------
# Fancy multi-panel efficiency vs utility figure (publication-quality)
# ---------------------------------------------------------------------------

_MODEL_MARKERS = {
    "fg_ctgan": "D",
    "fg_tvae": "s",
    FG_TABDDPM: "P",
    "ctgan": "o",
    "tvae": "v",
    "tabddpm": "h",
}


def _build_model_palette(model_names: List[str]) -> Dict[str, np.ndarray]:
    """Assign visually distinct colours per model using a qualitative palette."""
    base_colors = [
        "#E63946",  # red
        "#457B9D",  # steel blue
        "#2A9D8F",  # teal
        "#E9C46A",  # gold
        "#264653",  # dark cyan
        "#F4A261",  # sandy orange
        "#8338EC",  # purple
        "#06D6A0",  # mint
        "#118AB2",  # blue
        "#EF476F",  # pink
        "#073B4C",  # navy
    ]
    palette: Dict[str, np.ndarray] = {}
    for i, m in enumerate(sorted(model_names)):
        hex_c = base_colors[i % len(base_colors)]
        palette[m] = np.array(plt.matplotlib.colors.to_rgba(hex_c))
    return palette


_METRIC_LABELS = {
    "corr_error": "Correlation Error ↓",
    "sdmetrics_overall": "SDMetrics Overall ↑",
    "tstr_auc": "TSTR AUC ↑",
    "marginal_cont_ks_mean": "Marginal KS ↓",
    "marginal_cat_js_mean": "Marginal JS ↓",
}

_METRIC_HIGHER_BETTER = {
    "corr_error": False,
    "sdmetrics_overall": True,
    "tstr_auc": True,
    "marginal_cont_ks_mean": False,
    "marginal_cat_js_mean": False,
}


def plot_efficiency_utility_grid(
    results_df: pd.DataFrame,
    out_path: Path,
    time_col: str = "train_wall_clock_sec",
    metrics: Optional[List[str]] = None,
) -> None:
    """Publication-quality multi-panel: training time (x) vs quality metrics (y).

    Shows one aggregated point per model (mean ± std across datasets) with
    error bars, Pareto frontier, and clean annotations.
    """
    if metrics is None:
        metrics = ["corr_error", "sdmetrics_overall", "tstr_auc", "marginal_cont_ks_mean"]

    required_base = {time_col, "model"}
    if not required_base.issubset(results_df.columns):
        return
    available_metrics = [m for m in metrics if m in results_df.columns]
    if not available_metrics:
        return

    n_panels = len(available_metrics)
    ncols = min(n_panels, 2)
    nrows = (n_panels + ncols - 1) // ncols

    df = results_df.copy()
    df["model"] = df["model"].map(_model_key)
    has_dataset = "dataset" in df.columns
    if has_dataset:
        df["dataset"] = df["dataset"].astype(str)

    # Identify models missing timing
    all_models = sorted(df["model"].unique().tolist())
    missing_time_models: List[str] = []
    for m in all_models:
        sub = df[df["model"] == m][time_col]
        if sub.replace([np.inf, -np.inf], np.nan).dropna().empty:
            missing_time_models.append(m)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[time_col])
    if df.empty:
        return

    model_names = sorted(df["model"].unique().tolist())
    palette = _build_model_palette(model_names)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.5 * ncols, 5.5 * nrows),
        constrained_layout=True,
    )
    if n_panels == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for pidx, metric in enumerate(available_metrics):
        ax = axes.flat[pidx]
        panel_df = df.dropna(subset=[metric])
        if panel_df.empty:
            ax.set_visible(False)
            continue

        higher_better = _METRIC_HIGHER_BETTER.get(metric, False)
        label_str = _METRIC_LABELS.get(metric, metric)

        # --- aggregate to per-model means and stds across datasets ---
        model_agg = panel_df.groupby("model", as_index=False).agg(
            time_mean=(time_col, "mean"),
            time_std=(time_col, "std"),
            metric_mean=(metric, "mean"),
            metric_std=(metric, "std"),
            n_datasets=(metric, "count"),
        )
        model_agg["time_std"] = model_agg["time_std"].fillna(0)
        model_agg["metric_std"] = model_agg["metric_std"].fillna(0)

        # --- faint per-dataset points in background ---
        for model_name in model_names:
            mg = panel_df[panel_df["model"] == model_name]
            if mg.empty:
                continue
            c = palette[model_name]
            marker = _MODEL_MARKERS.get(model_name, "o")
            ax.scatter(
                mg[time_col],
                mg[metric],
                color=c,
                marker=marker,
                s=18,
                alpha=0.15,
                linewidth=0,
                zorder=2,
            )

        # --- bold model-level mean points with error bars ---
        annotations = []  # collect for smart placement
        for _, row in model_agg.iterrows():
            model_name = row["model"]
            c = palette[model_name]
            marker = _MODEL_MARKERS.get(model_name, "o")
            mx, my = row["time_mean"], row["metric_mean"]
            ax.errorbar(
                mx,
                my,
                xerr=row["time_std"] if row["time_std"] > 0 else None,
                yerr=row["metric_std"] if row["metric_std"] > 0 else None,
                fmt="none",
                ecolor=c,
                elinewidth=1.0,
                capsize=3,
                capthick=0.8,
                alpha=0.5,
                zorder=4,
            )
            ax.scatter(
                [mx],
                [my],
                color=c,
                marker=marker,
                s=140,
                alpha=0.95,
                edgecolor="white",
                linewidth=0.8,
                zorder=5,
            )
            annotations.append((model_name, mx, my, c))

        # --- Pareto frontier on model means ---
        if len(model_agg) >= 2:
            if higher_better:
                frontier = _pareto_frontier_maximize(
                    model_agg.rename(columns={"time_mean": time_col, "metric_mean": metric}),
                    x_col=time_col,
                    y_col=metric,
                )
            else:
                frontier = _pareto_frontier(
                    model_agg.rename(columns={"time_mean": time_col, "metric_mean": metric}),
                    x_col=time_col,
                    y_col=metric,
                )
            if len(frontier) >= 2:
                ax.plot(
                    frontier[time_col],
                    frontier[metric],
                    color="#333333",
                    linewidth=1.6,
                    linestyle="--",
                    alpha=0.5,
                    zorder=3,
                )
                fill_ref = frontier[metric].max() if not higher_better else frontier[metric].min()
                ax.fill_between(
                    frontier[time_col],
                    frontier[metric],
                    fill_ref,
                    color="#333333",
                    alpha=0.03,
                    zorder=1,
                )

        # --- smart annotation placement ---
        # Sort annotations and alternate offset directions to reduce overlap
        annotations.sort(key=lambda t: t[1])  # sort by x
        for ai, (model_name, mx, my, c) in enumerate(annotations):
            display = _model_display_name(model_name)
            y_offset = 8 if ai % 2 == 0 else -12
            ax.annotate(
                display,
                xy=(mx, my),
                xytext=(8, y_offset),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="semibold",
                color=c[:3] if hasattr(c, "__len__") and len(c) >= 3 else c,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
                arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.5),
                zorder=6,
            )

        ax.set_xscale("log")
        ax.set_xlabel("Training Wall-Clock Time (s)", fontsize=10)
        ax.set_ylabel(label_str, fontsize=10)
        ax.set_title(f"Efficiency–Quality: {label_str}", fontsize=11, fontweight="bold")
        ax.tick_params(labelsize=9)
        ax.grid(True, which="major", linewidth=0.4, alpha=0.4)
        ax.grid(True, which="minor", linewidth=0.2, alpha=0.2)
        if sns is not None:
            sns.despine(ax=ax)

    # hide unused panels
    for j in range(n_panels, nrows * ncols):
        axes.flat[j].set_visible(False)

    # --- unified legend (models) ---
    legend_handles = []
    for m in model_names:
        c = palette[m]
        marker = _MODEL_MARKERS.get(m, "o")
        display = _model_display_name(m)
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                markerfacecolor=c,
                markeredgecolor="white",
                markersize=9,
                label=display,
            )
        )
    # --- note missing models ---
    if missing_time_models:
        missing_display = ", ".join(_model_display_name(m) for m in missing_time_models)
        legend_handles.append(
            Line2D([0], [0], marker="none", color="none", label=f"[No timing: {missing_display}]")
        )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(len(legend_handles), 5),
        frameon=True,
        fontsize=9,
        fancybox=True,
        shadow=False,
        borderpad=0.8,
        columnspacing=1.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Training Efficiency vs. Synthetic Data Quality",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    _save_close(fig, out_path)


def plot_fidelity_vs_utility_scatter(
    results_df: pd.DataFrame,
    out_path: Path,
) -> None:
    df = _derive_research_scores(results_df)
    required = {"dataset", "model", "research_fidelity", "research_utility"}
    if not required.issubset(df.columns):
        return
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["dataset", "model", "research_fidelity", "research_utility"]
    )
    if df.empty:
        return

    agg = (
        df.groupby(["dataset", "model"], as_index=False)[["research_fidelity", "research_utility"]]
        .mean(numeric_only=True)
        .sort_values(["dataset", "model"])
    )
    if agg.empty:
        return

    datasets = sorted(agg["dataset"].astype(str).unique().tolist())
    model_names = _ordered_model_names(agg["model"].astype(str).tolist())
    palette = _research_palette(model_names)
    ncols = min(3, len(datasets))
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.5 * nrows), squeeze=False)

    for ax, dataset in zip(axes.ravel(), datasets):
        sub = agg[agg["dataset"].astype(str) == str(dataset)].copy()
        if sub.empty:
            ax.axis("off")
            continue
        for _, row in sub.iterrows():
            model_name = str(row["model"]).lower()
            marker = "*" if model_name == "fg_ctgan" else "o"
            size = 260 if marker == "*" else 90
            ax.scatter(
                row["research_fidelity"],
                row["research_utility"],
                s=size,
                marker=marker,
                color=palette.get(model_name, "#7f7f7f"),
                edgecolor="black",
                linewidth=0.7,
                zorder=3,
            )
            ax.text(
                float(row["research_fidelity"]),
                float(row["research_utility"]),
                f" {_model_display_name(model_name)}",
                fontsize=8.8,
                va="center",
            )
        frontier = _pareto_frontier_maximize(
            sub, x_col="research_fidelity", y_col="research_utility"
        )
        if len(frontier) >= 2:
            ax.plot(
                frontier["research_fidelity"],
                frontier["research_utility"],
                linestyle="--",
                linewidth=1.4,
                color="black",
                alpha=0.8,
            )
        ax.set_title(str(dataset))
        ax.set_xlabel("Fidelity")
        ax.set_ylabel("Utility")
        ax.grid(True, alpha=0.2)

    for ax in axes.ravel()[len(datasets) :]:
        ax.axis("off")
    if sns is not None:
        sns.despine(fig=fig)
    _save_close(fig, out_path)


def plot_metric_radar_grid(
    results_df: pd.DataFrame,
    out_path: Path,
) -> None:
    df = _derive_research_scores(results_df)
    required = {
        "dataset",
        "model",
        "research_utility",
        "research_fidelity",
        "research_correlation",
        "research_privacy",
    }
    if not required.issubset(df.columns):
        return
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["dataset", "model"], how="any")
    if df.empty:
        return

    axis_map = {
        "Utility": "research_utility",
        "Fidelity": "research_fidelity",
        "Correlation": "research_correlation",
        "Privacy": "research_privacy",
    }
    agg = (
        df.groupby(["dataset", "model"], as_index=False)[list(axis_map.values())]
        .mean(numeric_only=True)
        .dropna(subset=list(axis_map.values()), how="all")
    )
    if agg.empty:
        return
    agg = _normalize_columns_per_group(agg, group_col="dataset", value_cols=list(axis_map.values()))

    datasets = sorted(agg["dataset"].astype(str).unique().tolist())
    model_names = _ordered_model_names(agg["model"].astype(str).tolist())
    palette = _research_palette(model_names)
    angles = np.linspace(0, 2 * np.pi, len(axis_map), endpoint=False)
    closed_angles = np.concatenate([angles, [angles[0]]])

    ncols = min(3, len(datasets))
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.9 * nrows), squeeze=False, subplot_kw={"polar": True}
    )

    legend_handles = []
    legend_labels = []
    for ax, dataset in zip(axes.ravel(), datasets):
        sub = agg[agg["dataset"].astype(str) == str(dataset)].copy()
        if sub.empty:
            ax.axis("off")
            continue
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles)
        ax.set_xticklabels(list(axis_map.keys()))
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_title(str(dataset), y=1.08)

        sub = sub.copy()
        sub["_order"] = sub["model"].map(lambda v: _model_sort_key(str(v)))
        for _, row in sub.sort_values("_order").iterrows():
            model_name = str(row["model"]).lower()
            values = [float(row[f"{metric_col}_norm"]) for metric_col in axis_map.values()]
            values = np.asarray(values + [values[0]], dtype=float)
            line = ax.plot(
                closed_angles,
                values,
                color=palette.get(model_name, "#7f7f7f"),
                linewidth=2.8 if model_name == "fg_ctgan" else 1.4,
                linestyle="-" if model_name == "fg_ctgan" else "--",
                alpha=0.95 if model_name == "fg_ctgan" else 0.82,
            )[0]
            if model_name == "fg_ctgan":
                ax.fill(closed_angles, values, color=palette.get(model_name, "#0b5d7a"), alpha=0.14)
            if model_name not in legend_labels:
                legend_handles.append(line)
                legend_labels.append(model_name)

    for ax in axes.ravel()[len(datasets) :]:
        ax.axis("off")

    if legend_handles:
        fig.legend(
            legend_handles,
            [_model_display_name(name) for name in legend_labels],
            loc="upper center",
            ncol=min(4, len(legend_handles)),
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )
    _save_close(fig, out_path)


def plot_core_metric_comparison(
    results_df: pd.DataFrame,
    out_path: Path,
    models: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
) -> None:
    """Paper main figure: cross-model comparison of core metrics across datasets."""
    models = [
        _model_key(m)
        for m in (models or ["fg_ctgan", "fg_tvae", "fg_ddpm", "ctgan", "tvae", "tabddpm"])
    ]
    metrics = list(
        metrics or ["sdmetrics_overall", "corr_error", "conditional_cont_ks_mean", "cond_sat_mean"]
    )
    keep = [m for m in metrics if m in results_df.columns]
    if not keep or "dataset" not in results_df.columns or "model" not in results_df.columns:
        return

    df = results_df.copy()
    df["model"] = df["model"].map(_model_key)
    df = df[df["model"].isin(models)]
    for metric in keep:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=keep, how="all")
    if df.empty:
        return

    agg = df.groupby(["dataset", "model"], as_index=False)[keep].mean(numeric_only=True)
    melted = agg.melt(
        id_vars=["dataset", "model"], value_vars=keep, var_name="metric", value_name="value"
    ).dropna()
    if melted.empty:
        return

    palette = {m: "#c44e52" if m.startswith("fg_") else "#7f7f7f" for m in models}
    present_models = [m for m in models if m in set(melted["model"].astype(str).str.lower())]
    if len(present_models) <= 1:
        n_panels = max(1, melted["dataset"].nunique())
        fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.0), squeeze=False)
        for ax, dataset in zip(axes.ravel(), sorted(melted["dataset"].unique())):
            subset = melted[melted["dataset"] == dataset]
            model_name = str(subset["model"].iloc[0]).lower()
            sns.barplot(
                data=subset, x="metric", y="value", color=palette.get(model_name, "#4c72b0"), ax=ax
            )
            ax.set_title(str(dataset))
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(True, axis="y", alpha=0.2)
        fig.suptitle("Core Metric Comparison", y=1.03, fontsize=13)
        _save_close(fig, out_path)
        return

    g = sns.catplot(
        data=melted,
        kind="point",
        x="metric",
        y="value",
        hue="model",
        hue_order=present_models,
        col="dataset",
        col_wrap=min(3, max(1, melted["dataset"].nunique())),
        dodge=0.35,
        markers=["D" if m == "fg_ctgan" else "o" for m in present_models],
        linestyles="none",
        palette=palette,
        height=3.8,
        aspect=1.25,
    )
    g.fig.suptitle("Core Metric Comparison", y=1.03, fontsize=13)
    for ax in g.axes.flat:
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, axis="y", alpha=0.2)
    _save_close(g.fig, out_path)


def plot_continuous_column_compare(
    real_df: pd.DataFrame,
    synth_by_model: Dict[str, pd.DataFrame],
    columns: Sequence[str],
    out_path: Path,
) -> None:
    """Paper main figure: compare real/synthetic continuous distributions for selected columns."""
    cols = [c for c in columns if c in real_df.columns]
    cols = [c for c in cols if any(c in df.columns for df in synth_by_model.values())]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(4.8 * len(cols), 4.0), squeeze=False)
    for ax, col in zip(axes.ravel(), cols):
        real_vals = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy()
        if real_vals.size > 1:
            if sns is not None:
                sns.kdeplot(x=real_vals, ax=ax, label="real", color="black", linewidth=2.0)
            else:
                ax.hist(
                    real_vals, bins=40, density=True, histtype="step", label="real", color="black"
                )
        for model_name, synth_df in synth_by_model.items():
            if col not in synth_df.columns:
                continue
            vals = pd.to_numeric(synth_df[col], errors="coerce").dropna().to_numpy()
            if vals.size < 2:
                continue
            color = "#c44e52" if _model_key(model_name).startswith("fg_") else None
            label = _model_display_name(model_name)
            if sns is not None:
                sns.kdeplot(x=vals, ax=ax, label=label, linewidth=1.6, color=color)
            else:
                ax.hist(vals, bins=40, density=True, histtype="step", label=label, color=color)
        real_zero = float(np.mean(np.isclose(real_vals, 0.0))) if real_vals.size else 0.0
        real_var = float(np.var(real_vals)) if real_vals.size else 0.0
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("density")
        ax.text(
            0.02,
            0.98,
            f"real zero={real_zero:.3f}\nreal var={real_var:.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
        ax.legend(loc="best", frameon=False, fontsize=8)
    _save_close(fig, out_path)


def plot_conditional_target_compare(
    real_df: pd.DataFrame,
    synth_by_model: Dict[str, pd.DataFrame],
    target_col: str,
    out_path: Path,
    focus_columns: Optional[Sequence[str]] = None,
) -> None:
    """Paper figure: compare target satisfaction and target-conditioned feature shifts across models."""
    if target_col not in real_df.columns:
        return
    target_values = real_df[target_col].astype(str).value_counts()
    if target_values.empty:
        return
    focus_label = str(target_values.index[0])
    focus_columns = [c for c in (focus_columns or []) if c in real_df.columns]

    fig_cols = 1 + len(focus_columns)
    fig, axes = plt.subplots(1, fig_cols, figsize=(4.6 * fig_cols, 4.0), squeeze=False)
    ax_bar = axes.ravel()[0]
    rows = [
        {"model": "real", "score": float((real_df[target_col].astype(str) == focus_label).mean())}
    ]
    for model_name, synth_df in synth_by_model.items():
        if target_col not in synth_df.columns:
            continue
        rows.append(
            {
                "model": str(model_name),
                "score": float((synth_df[target_col].astype(str) == focus_label).mean()),
            }
        )
    score_df = pd.DataFrame(rows)
    score_palette = {
        "real": "#4d4d4d",
        **{
            str(model_name): "#c44e52" if _model_key(model_name).startswith("fg_") else "#7f7f7f"
            for model_name in score_df["model"].tolist()
        },
    }
    sns.barplot(
        data=score_df,
        x="model",
        y="score",
        hue="model",
        dodge=False,
        ax=ax_bar,
        palette=score_palette,
        legend=False,
    )
    ax_bar.set_title(f"Rate({target_col}={focus_label})")
    ax_bar.set_ylim(0, 1)
    ax_bar.tick_params(axis="x", rotation=20)

    for ax, col in zip(axes.ravel()[1:], focus_columns):
        real_mask = real_df[target_col].astype(str) == focus_label
        real_vals = pd.to_numeric(real_df.loc[real_mask, col], errors="coerce").dropna().to_numpy()
        if real_vals.size > 1:
            sns.kdeplot(x=real_vals, ax=ax, label="real", color="black", linewidth=2.0)
        for model_name, synth_df in synth_by_model.items():
            if target_col not in synth_df.columns or col not in synth_df.columns:
                continue
            synth_mask = synth_df[target_col].astype(str) == focus_label
            vals = pd.to_numeric(synth_df.loc[synth_mask, col], errors="coerce").dropna().to_numpy()
            if vals.size < 2:
                continue
            color = "#c44e52" if _model_key(model_name).startswith("fg_") else None
            sns.kdeplot(
                x=vals, ax=ax, label=_model_display_name(model_name), linewidth=1.5, color=color
            )
        ax.set_title(f"{col} | {target_col}={focus_label}")
        ax.legend(loc="best", frameon=False, fontsize=8)
    _save_close(fig, out_path)


def plot_ablation_summary(
    results_df: pd.DataFrame,
    out_path: Path,
    models: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
) -> None:
    """Paper figure: summarize ablation variants on a small set of metrics."""
    models = [_model_key(m) for m in (models or ["fg_ctgan", "fg_tvae", "fg_ddpm"])]
    metrics = [
        m
        for m in (metrics or ["sdmetrics_overall", "corr_error", "tstr_auc", "cond_sat_mean"])
        if m in results_df.columns
    ]
    if not metrics:
        return
    df = results_df.copy()
    df["model"] = df["model"].map(_model_key)
    df = df[df["model"].isin(models)]
    if df.empty:
        return
    for metric in metrics:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    agg = df.groupby("model", as_index=False)[metrics].mean(numeric_only=True)
    melted = agg.melt(
        id_vars="model", value_vars=metrics, var_name="metric", value_name="value"
    ).dropna()
    if melted.empty:
        return
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    present_models = [m for m in models if m in set(melted["model"].astype(str).str.lower())]
    if len(present_models) <= 1:
        color = "#c44e52" if present_models and present_models[0] == "fg_ctgan" else "#4c72b0"
        sns.barplot(data=melted, x="metric", y="value", color=color, ax=ax)
    else:
        sns.pointplot(
            data=melted,
            x="metric",
            y="value",
            hue="model",
            hue_order=present_models,
            dodge=0.4,
            linestyle="none",
            ax=ax,
        )
    ax.set_title("Ablation Summary")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="best", frameon=False, fontsize=8)
    _save_close(fig, out_path)


def plot_featurewise_zero_ratio_compare(
    real_df: pd.DataFrame,
    synth_by_model: Dict[str, pd.DataFrame],
    columns: Sequence[str],
    out_path: Path,
) -> None:
    """Paper figure: compare zero ratios of selected continuous columns across models."""
    rows = []
    for col in columns:
        if col not in real_df.columns:
            continue
        real_vals = pd.to_numeric(real_df[col], errors="coerce").fillna(0.0).to_numpy()
        rows.append(
            {
                "column": col,
                "model": "real",
                "zero_ratio": float(np.mean(np.isclose(real_vals, 0.0))),
            }
        )
        for model_name, synth_df in synth_by_model.items():
            if col not in synth_df.columns:
                continue
            vals = pd.to_numeric(synth_df[col], errors="coerce").fillna(0.0).to_numpy()
            rows.append(
                {
                    "column": col,
                    "model": str(model_name),
                    "zero_ratio": float(np.mean(np.isclose(vals, 0.0))),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(max(6.8, 1.8 * df["column"].nunique()), 4.2))
    sns.barplot(data=df, x="column", y="zero_ratio", hue="model", ax=ax)
    ax.set_title("Feature-wise Zero Ratio Comparison")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="best", frameon=False, fontsize=8)
    _save_close(fig, out_path)


# =====================================================================
# Paper Figure: Bipartite Factor → Feature Routing Graph
# =====================================================================

_BASIS_PALETTE: Dict[str, str] = {
    "chebyshev": "#E74C3C",  # red
    "fourier": "#3498DB",  # blue
    "piecewise_linear": "#2ECC71",  # green
}


def plot_bipartite_routing(
    support_csv: Path,
    strength_csv: Path,
    top_basis_csv: Path,
    out_path: Path,
    *,
    dataset_name: str = "",
    min_strength_alpha: float = 0.15,
) -> None:
    """Bipartite Factor → Feature dependency graph.

    Left nodes = latent factors, right nodes = observed features.
    Edges drawn only where support_thresholded == 1.
    Edge width ∝ strength, edge colour ← top basis family.
    """
    sup_df = pd.read_csv(support_csv, index_col=0)
    str_df = pd.read_csv(strength_csv, index_col=0)
    basis_long = pd.read_csv(top_basis_csv)

    features = list(sup_df.index)
    factors = list(sup_df.columns)
    n_feat = len(features)
    n_fact = len(factors)

    # Build basis lookup  {(feature, factor): family}
    basis_lookup: Dict[Tuple[str, str], str] = {}
    for _, row in basis_long.iterrows():
        basis_lookup[(str(row["feature"]), str(row["factor"]))] = str(row["top_basis_family"])

    # Positions:  factors on the left (x=0), features on the right (x=1)
    y_spacing_fact = 1.0
    y_spacing_feat = max(1.0, n_fact * y_spacing_fact / max(n_feat, 1))
    fact_y = {f: i * y_spacing_fact for i, f in enumerate(reversed(factors))}
    feat_y = {f: i * y_spacing_feat for i, f in enumerate(reversed(features))}

    fig_h = max(5, 0.38 * max(n_feat, n_fact))
    fig, ax = plt.subplots(figsize=(8, fig_h))
    ax.set_xlim(-0.35, 1.35)
    y_lo = -0.5 * max(y_spacing_fact, y_spacing_feat)
    y_hi = max(max(fact_y.values()), max(feat_y.values())) + 0.5 * max(
        y_spacing_fact, y_spacing_feat
    )
    ax.set_ylim(y_lo, y_hi)
    ax.axis("off")

    # Draw edges
    max_str = str_df.values.max() if str_df.values.max() > 0 else 1.0
    for feat in features:
        for fact in factors:
            if sup_df.loc[feat, fact] < 0.5:
                continue
            s = float(str_df.loc[feat, fact])
            basis = basis_lookup.get((feat, fact), "fourier")
            colour = _BASIS_PALETTE.get(basis, "#888888")
            alpha = min_strength_alpha + (1.0 - min_strength_alpha) * (s / max_str)
            lw = 0.5 + 3.5 * (s / max_str)
            ax.plot(
                [0, 1],
                [fact_y[fact], feat_y[feat]],
                color=to_rgba(colour, alpha),
                linewidth=lw,
                solid_capstyle="round",
                zorder=1,
            )

    # Draw factor nodes (left)
    for fact, y in fact_y.items():
        ax.scatter(0, y, s=260, color="#34495E", zorder=3, edgecolors="white", linewidths=0.6)
        nice = fact.replace("k", "$u_{") + "}$"
        ax.text(-0.04, y, nice, ha="right", va="center", fontsize=9, fontweight="bold")

    # Draw feature nodes (right)
    for feat, y in feat_y.items():
        ax.scatter(1, y, s=180, color="#7F8C8D", zorder=3, edgecolors="white", linewidths=0.6)
        label = feat if len(feat) <= 22 else feat[:20] + "…"
        ax.text(1.04, y, label, ha="left", va="center", fontsize=8)

    # Legend: basis families
    handles = [
        Line2D([0], [0], color=c, lw=2.5, label=name.replace("_", " ").title())
        for name, c in _BASIS_PALETTE.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=8,
        frameon=True,
        fancybox=True,
        framealpha=0.85,
        title="Basis family",
        title_fontsize=8,
    )

    title = "Factor → Feature Routing"
    if dataset_name:
        title += f"  ({dataset_name})"
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    _save_close(fig, out_path)


# =====================================================================
# Paper Figure: Global Gating Heatmap (refined paper-ready version)
# =====================================================================


def plot_gate_heatmap_paper(
    gate_csv: Path,
    support_csv: Path,
    out_path: Path,
    *,
    dataset_name: str = "",
) -> None:
    """Publication-ready gating heatmap with binary support overlay.

    Shows the continuous gate values as colour intensity, with
    binary-thresholded support boundaries overlaid as black rectangles.
    """
    gate_df = pd.read_csv(gate_csv, index_col=0)
    sup_df = pd.read_csv(support_csv, index_col=0)

    gate_vals = gate_df.values.astype(float)
    sup_vals = sup_df.values.astype(float)

    fig, ax = plt.subplots(
        figsize=(max(4, 0.7 * gate_vals.shape[1] + 1.5), max(3, 0.35 * gate_vals.shape[0] + 1.2))
    )
    if sns is not None:
        cmap = "YlOrRd"
        sns.heatmap(
            gate_vals,
            ax=ax,
            cmap=cmap,
            xticklabels=[c.replace("k", "$u_{") + "}$" for c in gate_df.columns],
            yticklabels=list(gate_df.index),
            linewidths=0.3,
            linecolor="#f0f0f0",
            cbar_kws={"label": "Gate activation", "shrink": 0.75},
            vmin=0,
            vmax=max(0.6, float(np.percentile(gate_vals, 98))),
        )
    else:
        ax.imshow(
            gate_vals,
            aspect="auto",
            cmap="YlOrRd",
            vmin=0,
            vmax=max(0.6, float(np.percentile(gate_vals, 98))),
        )
        ax.set_xticks(range(gate_vals.shape[1]))
        ax.set_xticklabels([c.replace("k", "$u_{") + "}$" for c in gate_df.columns])
        ax.set_yticks(range(gate_vals.shape[0]))
        ax.set_yticklabels(list(gate_df.index))

    # Overlay binary support as black rectangles
    for i in range(sup_vals.shape[0]):
        for j in range(sup_vals.shape[1]):
            if sup_vals[i, j] >= 0.5:
                rect = mpatches.FancyBboxPatch(
                    (j + 0.02, i + 0.02),
                    0.96,
                    0.96,
                    boxstyle="round,pad=0.02",
                    linewidth=1.6,
                    edgecolor="black",
                    facecolor="none",
                    zorder=5,
                )
                ax.add_patch(rect)

    ax.tick_params(axis="y", labelsize=7, rotation=0)
    ax.tick_params(axis="x", labelsize=8)
    title = "Gate Activation Matrix"
    if dataset_name:
        title += f"  ({dataset_name})"
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Latent Factors", fontsize=9)
    ax.set_ylabel("Features", fontsize=9)
    _save_close(fig, out_path)


# =====================================================================
# Paper Figure: Generation Decomposition Panel (all datasets)
# =====================================================================


def plot_feature_generation_flow(
    dataset_dirs: Dict[str, Path],
    out_path: Path,
    *,
    top_k: int = 5,
) -> None:
    """Stacked-bar decomposition showing how the most-connected feature in each
    dataset is assembled from latent factors.

    Parameters
    ----------
    dataset_dirs : dict[str, Path]
        Mapping ``dataset_name → run_dir`` where run_dir contains
        ``support_thresholded.csv``, ``strength.csv``, ``basis_weights_feature.csv``.
    out_path : Path
        Output image path.
    top_k : int
        Max factors shown per dataset (keeps the chart readable).
    """
    _NICE_BASIS = {"chebyshev": "Cheby", "fourier": "Fourier", "piecewise_linear": "PwL"}

    rows: list = []  # (ds_label, feature_name, segments)
    for ds_name, run_dir in dataset_dirs.items():
        sup_csv = run_dir / "support_thresholded.csv"
        str_csv = run_dir / "strength.csv"
        bw_csv = run_dir / "basis_weights_feature.csv"
        if not all(p.exists() for p in (sup_csv, str_csv, bw_csv)):
            continue
        sup_df = pd.read_csv(sup_csv, index_col=0)
        str_df = pd.read_csv(str_csv, index_col=0)
        bw_df = pd.read_csv(bw_csv)

        # Auto-select: feature with most active factors (tie → highest strength)
        ac = sup_df.sum(axis=1)
        max_conn = ac.max()
        cands = ac[ac == max_conn].index.tolist()
        if len(cands) > 1:
            feat = str(str_df.loc[cands].sum(axis=1).idxmax())
        else:
            feat = str(cands[0])

        active = [c for c in sup_df.columns if sup_df.loc[feat, c] >= 0.5]
        if not active:
            active = list(str_df.loc[feat].nlargest(top_k).index)
        strengths = {f: float(str_df.loc[feat, f]) for f in active}
        active = sorted(active, key=lambda f: strengths[f], reverse=True)[:top_k]

        fb = bw_df[bw_df["feature"] == feat].set_index("factor")
        basis_cols = [c for c in bw_df.columns if c not in ("feature", "factor")]
        total_s = sum(strengths[f] for f in active)
        if total_s <= 0:
            total_s = 1.0

        segs = []  # (pct, colour, basis_short, factor_idx)
        for f in active:
            pct = strengths[f] / total_s * 100
            if f in fb.index:
                r = fb.loc[f, basis_cols]
                dom = str(r.idxmax())
            else:
                dom = "fourier"
            col = _BASIS_PALETTE.get(dom, "#888888")
            # Extract factor index from name like "k4" → "4"
            fidx = f.replace("k", "")
            segs.append((pct, col, _NICE_BASIS.get(dom, dom), fidx))

        ds_label = ds_name.replace("_", " ").title()
        rows.append((ds_label, feat, segs))

    if not rows:
        return

    n = len(rows)
    fig, ax = plt.subplots(figsize=(11, 0.65 * n + 1.6))

    y_positions = list(range(n - 1, -1, -1))  # top-to-bottom

    for i, (ds_label, feat_name, segs) in enumerate(rows):
        y = y_positions[i]
        left = 0.0
        for pct, col, basis_short, fidx in segs:
            ax.barh(y, pct, left=left, height=0.55, color=col, edgecolor="white", linewidth=0.6)
            # Label inside bar if wide enough
            if pct >= 8:
                lbl = f"F{fidx}\n{basis_short}"
                ax.text(
                    left + pct / 2,
                    y,
                    lbl,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold",
                    color="white",
                )
            elif pct >= 4:
                ax.text(
                    left + pct / 2,
                    y,
                    f"F{fidx}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    fontweight="bold",
                    color="white",
                )
            left += pct

        # Feature name annotation on the right
        feat_short = feat_name if len(feat_name) <= 24 else feat_name[:22] + "…"
        ax.text(
            left + 1.5,
            y,
            feat_short,
            ha="left",
            va="center",
            fontsize=7.5,
            fontstyle="italic",
            color="#555555",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlabel("Contribution (%)", fontsize=9)
    ax.set_xlim(0, 115)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)

    # Legend
    handles = [
        mpatches.Patch(facecolor=c, edgecolor="white", label=_NICE_BASIS.get(name, name))
        for name, c in _BASIS_PALETTE.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        fontsize=8,
        frameon=True,
        fancybox=True,
        framealpha=0.9,
        title="Basis Family",
        title_fontsize=8.5,
        ncol=3,
    )

    ax.set_title(
        "Feature Generation Decomposition (most-connected feature per dataset)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    _save_close(fig, out_path)
