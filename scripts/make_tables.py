"""Export benchmark, dataset, and optional support-recovery tables.

Tables validate successful replicate coverage before summarizing uncertainty.
Exploratory output requires an explicit incomplete-seed override.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.naming import display_model_name, normalize_model_name


def _model_key(name: str) -> str:
    return normalize_model_name(name)


MAIN_TABLE_SPECS: List[Dict] = [
    {
        "group_key": "cls",
        "group_label_md": "Cls",
        "group_label_latex": "Classification",
        "metrics": [
            ("tstr_auc", "AUC", "AUC", "max"),
            ("tstr_f1", "F1", "F1", "max"),
            ("tstr_acc", "Acc", "Acc", "max"),
            ("marginal_cat_js_mean", "CatJS", "CatJS", "min"),
        ],
    },
    {
        "group_key": "reg",
        "group_label_md": "Reg",
        "group_label_latex": "Regression",
        "metrics": [
            ("tstr_r2", "R2", "$R^2$", "max"),
            ("tstr_rmse", "RMSE", "RMSE", "min"),
            ("tstr_mae", "MAE", "MAE", "min"),
            ("marginal_cont_ks_mean", "ContKS", "ContKS", "min"),
        ],
    },
    {
        "group_key": "all",
        "group_label_md": "Inspect.",
        "group_label_latex": "Inspectability",
        "metrics": [
            ("support_hard_sparsity", "Sparsity", "Sparsity", "max"),
            ("support_nnz_per_feature", "NNZ/Feat", "NNZ/Feat", "min"),
            ("basis_dominant_share", "BasisDom", "BasisDom", "max"),
        ],
    },
]


SUPPORT_RECOVERY_SPECS: List[Tuple[str, str, str]] = [
    ("support_precision", "Precision", "max"),
    ("support_recall", "Recall", "max"),
    ("support_f1", "F1", "max"),
    ("support_auprc", "AUPRC", "max"),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_path", type=str, required=True, help="Path to outputs/results.csv"
    )
    parser.add_argument(
        "--out_dir", type=str, default=None, help="Output directory for paper tables."
    )
    parser.add_argument(
        "--metrics", type=str, nargs="*", default=None, help="Unused legacy option."
    )
    parser.add_argument(
        "--decimals", type=int, default=4, help="Decimal places for mean/std formatting."
    )
    parser.add_argument(
        "--min_seeds",
        type=int,
        default=3,
        help="Minimum distinct successful seeds required per dataset/model group.",
    )
    parser.add_argument(
        "--allow_incomplete_seeds",
        action="store_true",
        help="Permit exploratory tables with fewer replicates (not paper-ready).",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> Dict:
    from src.utils import load_yaml

    if path.exists():
        return load_yaml(path)
    return {}


def _load_paper_defaults() -> Dict:
    return _load_yaml(ROOT / "configs" / "default.yaml").get("paper", {})


def _datasets_cfg() -> Dict:
    raw = _load_yaml(ROOT / "configs" / "datasets.yaml")
    if isinstance(raw.get("datasets"), dict):
        return raw["datasets"]
    return raw


def _task_map() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, cfg in _datasets_cfg().items():
        if not isinstance(cfg, dict):
            continue
        task = str(cfg.get("task_type", "") or "").strip().lower()
        if task:
            out[str(name)] = task
    return out


def _csv_path_for_dataset(name: str) -> Optional[Path]:
    cfg = _datasets_cfg().get(name, {})
    raw = cfg.get("csv_path")
    if not raw:
        return None
    path = Path(str(raw))
    if not path.is_absolute():
        path = ROOT / path
    return path


def _format_mean_std(mean_val: float, std_val: float, decimals: int, style: str = "text") -> str:
    if pd.isna(mean_val):
        return "-"
    if pd.isna(std_val):
        std_val = 0.0
    if style == "latex":
        return f"{mean_val:.{decimals}f} $\\pm$ {std_val:.{decimals}f}"
    return f"{mean_val:.{decimals}f} +/- {std_val:.{decimals}f}"


def _ordered_models(df: pd.DataFrame) -> List[str]:
    paper_cfg = _load_paper_defaults()
    preferred = [_model_key(x) for x in paper_cfg.get("primary_models", [])]
    available = {_model_key(x) for x in df["model"].dropna().astype(str)}
    ordered = [m for m in preferred if m in available]
    leftovers = sorted(available - set(ordered))
    return ordered + leftovers


def _display_model_name(name: str) -> str:
    return display_model_name(name)


def _safe_mean_std(series: pd.Series) -> Tuple[float, float]:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return math.nan, math.nan
    return float(vals.mean()), float(vals.std(ddof=0))


def _rank_lookup(
    summary: pd.DataFrame, metric_dirs: Dict[str, str], value_suffix: str = "_mean"
) -> Dict[Tuple[str, str], str]:
    lookup: Dict[Tuple[str, str], str] = {}
    for metric, direction in metric_dirs.items():
        value_col = f"{metric}{value_suffix}"
        if value_col not in summary.columns:
            continue
        vals = pd.to_numeric(summary[value_col], errors="coerce")
        valid = vals.notna()
        if valid.sum() == 0:
            continue
        ranks = vals[valid].rank(method="min", ascending=(direction == "min"))
        second_rank = 2.0 if (ranks == 2.0).any() else None
        for idx, rank in ranks.items():
            model = str(summary.loc[idx, "model"])
            tag = ""
            if rank == 1.0:
                tag = "best"
            elif second_rank is not None and rank == second_rank:
                tag = "second"
            lookup[(model, metric)] = tag
    return lookup


def _style_text(text: str, style: str, tag: str) -> str:
    if text == "-" or not tag:
        return text
    if style == "latex":
        if tag == "best":
            return f"\\textbf{{{text}}}"
        if tag == "second":
            return f"\\underline{{{text}}}"
        return text
    if style == "markdown":
        if tag == "best":
            return f"**{text}**"
        if tag == "second":
            return f"_{text}_"
        return text
    return text


def _build_main_summary(df: pd.DataFrame, decimals: int) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    metric_defs: List[Tuple[str, str, str, str, str]] = []
    for spec in MAIN_TABLE_SPECS:
        for metric, short_md, short_latex, direction in spec["metrics"]:
            metric_defs.append((spec["group_key"], metric, short_md, short_latex, direction))

    metric_cols = [metric for _, metric, _, _, _ in metric_defs if metric in df.columns]
    task_by_dataset = _task_map()
    cols = ["dataset", "model", "seed"] + metric_cols
    working = df[cols].copy()
    working["model"] = working["model"].map(_model_key)
    working["task_type"] = working["dataset"].map(task_by_dataset)
    for metric in metric_cols:
        working[metric] = pd.to_numeric(working[metric], errors="coerce")

    records: List[Dict] = []
    for model in _ordered_models(working):
        row: Dict[str, object] = {"model": model, "Model": _display_model_name(model)}
        model_df = working[working["model"].map(_model_key) == model].copy()
        if model_df.empty:
            continue
        for group_key, metric, _, _, _ in metric_defs:
            if group_key == "cls":
                subset = model_df[model_df["task_type"].isin({"binary", "multi", "classification"})]
            elif group_key == "reg":
                subset = model_df[model_df["task_type"] == "regression"]
            else:
                subset = model_df
            if metric not in subset.columns:
                mean_val = math.nan
                std_val = math.nan
            else:
                # Each seed first receives one macro-average across datasets.
                # The displayed uncertainty is then the actual variation
                # across those seed-level aggregates, rather than an average
                # of unrelated per-dataset standard deviations.
                seed_values = subset.groupby("seed", dropna=True)[metric].mean().dropna()
                mean_val = float(seed_values.mean()) if not seed_values.empty else math.nan
                std_val = float(seed_values.std(ddof=0)) if not seed_values.empty else math.nan
            row[f"{metric}_mean"] = mean_val
            row[f"{metric}_std"] = std_val
        records.append(row)

    summary = pd.DataFrame(records)
    metric_dirs = {metric: direction for _, metric, _, _, direction in metric_defs}
    rank_lookup = _rank_lookup(summary, metric_dirs)

    group_labels_md = {spec["group_key"]: spec["group_label_md"] for spec in MAIN_TABLE_SPECS}
    display = pd.DataFrame({"Model": summary["Model"]})
    for group_key, metric, short_md, _, _ in metric_defs:
        col_name = f"{group_labels_md[group_key]} {short_md}"
        values = []
        for _, row in summary.iterrows():
            text = _format_mean_std(
                float(row[f"{metric}_mean"]), float(row[f"{metric}_std"]), decimals, style="text"
            )
            values.append(
                _style_text(text, "markdown", rank_lookup.get((str(row["model"]), metric), ""))
            )
        display[col_name] = values

    latex = _main_table_latex(summary, rank_lookup, decimals)
    return summary, display, latex


def _main_table_latex(
    summary: pd.DataFrame, rank_lookup: Dict[Tuple[str, str], str], decimals: int
) -> str:
    alignment = "l" + "c" * sum(len(spec["metrics"]) for spec in MAIN_TABLE_SPECS)
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        f"\\begin{{tabular}}{{{alignment}}}",
        "\\toprule",
    ]

    header_top = ["Model"]
    for spec in MAIN_TABLE_SPECS:
        header_top.append(
            f"\\multicolumn{{{len(spec['metrics'])}}}{{c}}{{{spec['group_label_latex']}}}"
        )
    lines.append(" & ".join(header_top) + " \\\\")

    header_bottom = [""]
    for spec in MAIN_TABLE_SPECS:
        for _, _, short_latex, _ in spec["metrics"]:
            header_bottom.append(short_latex)
    lines.append(" & ".join(header_bottom) + " \\\\")
    lines.append("\\midrule")

    for _, row in summary.iterrows():
        cells = [str(row["Model"])]
        for spec in MAIN_TABLE_SPECS:
            for metric, _, _, _ in spec["metrics"]:
                text = _format_mean_std(
                    float(row[f"{metric}_mean"]),
                    float(row[f"{metric}_std"]),
                    decimals,
                    style="latex",
                )
                cells.append(
                    _style_text(text, "latex", rank_lookup.get((str(row["model"]), metric), ""))
                )
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            (
                "\\caption{Main benchmark macro-averaged across datasets within each seed; "
                "values are mean $\\pm$ standard deviation across seed-level macro-averages. "
                "Classification columns report TSTR AUC/F1/Accuracy and categorical marginal JS. "
                "Regression columns report TSTR $R^2$/RMSE/MAE and continuous marginal KS. "
                "Inspectability columns summarize sparse support compactness for FG-style heads; "
                "they do not by themselves establish semantic correctness, and plain baselines are not applicable.}"
            ),
            "\\label{tab:main-results}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _write_main_bundle(
    summary: pd.DataFrame, display: pd.DataFrame, latex: str, out_dir: Path, decimals: int
) -> None:
    plain = pd.DataFrame({"Model": summary["Model"]})
    for spec in MAIN_TABLE_SPECS:
        for metric, short_md, _, _ in spec["metrics"]:
            col_name = f"{spec['group_label_md']} {short_md}"
            plain[col_name] = [
                _format_mean_std(float(m), float(s), decimals, style="text")
                for m, s in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])
            ]

    plain.to_csv(out_dir / "paper_main_results.csv", index=False)
    with (out_dir / "paper_main_results.md").open("w", encoding="utf-8") as handle:
        try:
            handle.write(display.to_markdown(index=False))
        except Exception:
            handle.write(display.to_csv(index=False, sep="|"))
        handle.write("\n")
    with (out_dir / "paper_main_results.tex").open("w", encoding="utf-8") as handle:
        handle.write(latex)


# ---------------------------------------------------------------------------
# Per-dataset full results table
# ---------------------------------------------------------------------------


def _rank_lookup_per_dataset(
    per_dm: pd.DataFrame,
    metric_defs: List[Tuple[str, str, str, str, str]],
    task_by_dataset: Dict[str, str],
) -> Dict[Tuple[str, str, str], str]:
    """Returns lookup[(dataset, model, metric)] -> 'best'|'second'|''."""
    lookup: Dict[Tuple[str, str, str], str] = {}
    for dataset, group in per_dm.groupby("dataset"):
        task = task_by_dataset.get(str(dataset), "")
        for group_key, metric, _, _, direction in metric_defs:
            if group_key == "cls" and task not in ("binary", "multi", "classification"):
                continue
            if group_key == "reg" and task != "regression":
                continue
            if metric not in group.columns:
                continue
            vals = pd.to_numeric(group[metric], errors="coerce")
            valid_mask = vals.notna()
            if valid_mask.sum() == 0:
                continue
            valid_vals = vals[valid_mask]
            ranks = valid_vals.rank(method="min", ascending=(direction == "min"))
            second_rank = 2.0 if (ranks == 2.0).any() else None
            for idx, rank in ranks.items():
                model_name = str(group.loc[idx, "model"])
                tag = ""
                if rank == 1.0:
                    tag = "best"
                elif second_rank is not None and rank == second_rank:
                    tag = "second"
                if tag:
                    lookup[(str(dataset), model_name, metric)] = tag
    return lookup


def _per_dataset_table_latex(
    summary: pd.DataFrame,
    rank_lookup: Dict[Tuple[str, str, str], str],
    metric_defs: List[Tuple[str, str, str, str, str]],
    task_by_dataset: Dict[str, str],
    ordered_datasets: List[str],
    decimals: int,
) -> str:
    n_metrics = sum(len(spec["metrics"]) for spec in MAIN_TABLE_SPECS)
    alignment = "ll" + "c" * n_metrics
    lines = [
        "\\begin{table*}[tp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        f"\\begin{{tabular}}{{{alignment}}}",
        "\\toprule",
    ]

    header_top = ["Dataset", "Model"]
    for spec in MAIN_TABLE_SPECS:
        header_top.append(
            f"\\multicolumn{{{len(spec['metrics'])}}}{{c}}{{{spec['group_label_latex']}}}"
        )
    lines.append(" & ".join(header_top) + " \\\\")

    header_bottom = ["", ""]
    for spec in MAIN_TABLE_SPECS:
        for _, _, short_latex, _ in spec["metrics"]:
            header_bottom.append(short_latex)
    lines.append(" & ".join(header_bottom) + " \\\\")
    lines.append("\\midrule")

    for di, dataset in enumerate(ordered_datasets):
        task = task_by_dataset.get(dataset, "")
        ds_rows = summary[summary["dataset"].astype(str) == dataset]
        if ds_rows.empty:
            continue
        if di > 0:
            lines.append("\\midrule")
        ds_label = dataset.replace("_", "\\_")
        for ri, (_, row) in enumerate(ds_rows.iterrows()):
            cells = [ds_label if ri == 0 else "", str(row["Model"])]
            for group_key, metric, _, _, _ in metric_defs:
                applicable = True
                if group_key == "cls" and task not in ("binary", "multi", "classification"):
                    applicable = False
                if group_key == "reg" and task != "regression":
                    applicable = False
                if not applicable:
                    cells.append("-")
                    continue
                text = _format_mean_std(
                    float(row[f"{metric}_mean"]),
                    float(row[f"{metric}_std"]),
                    decimals,
                    style="latex",
                )
                tag = rank_lookup.get((str(row["dataset"]), str(row["model"]), metric), "")
                cells.append(_style_text(text, "latex", tag))
            lines.append(" & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            (
                "\\caption{Per-dataset results (mean $\\pm$ std across seeds). "
                "Bold = best model per dataset per metric; underline = second best. "
                "Classification columns report TSTR AUC/F1/Acc and CatJS; "
                "regression columns report TSTR $R^2$/RMSE/MAE and ContKS; "
                "interpretability columns summarize sparse support for FG-style heads.}"
            ),
            "\\label{tab:per-dataset-results}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _build_per_dataset_table(
    df: pd.DataFrame,
    decimals: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build a per-(dataset, model) results table with best-per-dataset bolding."""
    metric_defs: List[Tuple[str, str, str, str, str]] = []
    for spec in MAIN_TABLE_SPECS:
        for metric, short_md, short_latex, direction in spec["metrics"]:
            metric_defs.append((spec["group_key"], metric, short_md, short_latex, direction))

    metric_cols = [m for _, m, _, _, _ in metric_defs if m in df.columns]
    task_by_dataset = _task_map()

    # Aggregate: mean and std across seeds for each (dataset, model)
    cols_needed = ["dataset", "model"] + metric_cols
    working = df[[c for c in cols_needed if c in df.columns]].copy()
    working["model"] = working["model"].map(_model_key)
    for col in metric_cols:
        if col in working.columns:
            working[col] = pd.to_numeric(working[col], errors="coerce")

    means = working.groupby(["dataset", "model"], as_index=False)[metric_cols].mean()
    stds_df = working.groupby(["dataset", "model"], as_index=False)[metric_cols].std(ddof=0)

    # Flatten into one frame
    per_dm = means.copy()
    for col in metric_cols:
        per_dm[f"{col}__std"] = stds_df[col].values

    per_dm["task_type"] = per_dm["dataset"].astype(str).map(task_by_dataset)

    rank_lookup = _rank_lookup_per_dataset(per_dm, metric_defs, task_by_dataset)

    ordered_models = _ordered_models(per_dm)
    ordered_datasets = sorted(
        per_dm["dataset"].astype(str).unique(),
        key=lambda x: (task_by_dataset.get(x) == "regression", x),
    )

    # Build ordered records
    records: List[Dict] = []
    for dataset in ordered_datasets:
        task = task_by_dataset.get(dataset, "")
        for model in ordered_models:
            mask = (per_dm["dataset"].astype(str) == dataset) & (
                per_dm["model"].map(_model_key) == model
            )
            rows = per_dm[mask]
            if rows.empty:
                continue
            row = rows.iloc[0]
            rec: Dict = {
                "dataset": dataset,
                "model": model,
                "Dataset": dataset,
                "Model": _display_model_name(model),
            }
            for group_key, metric, _, _, _ in metric_defs:
                applicable = True
                if group_key == "cls" and task not in ("binary", "multi", "classification"):
                    applicable = False
                if group_key == "reg" and task != "regression":
                    applicable = False
                if not applicable or metric not in row.index or pd.isna(row[metric]):
                    rec[f"{metric}_mean"] = math.nan
                    rec[f"{metric}_std"] = math.nan
                else:
                    rec[f"{metric}_mean"] = float(row[metric])
                    std_col = f"{metric}__std"
                    rec[f"{metric}_std"] = (
                        float(row[std_col])
                        if std_col in row.index and not pd.isna(row[std_col])
                        else math.nan
                    )
            records.append(rec)

    summary = pd.DataFrame(records)

    # Plain CSV (no markup)
    plain = pd.DataFrame({"Dataset": summary["Dataset"], "Model": summary["Model"]})
    for spec in MAIN_TABLE_SPECS:
        for metric, short_md, _, _ in spec["metrics"]:
            col_name = f"{spec['group_label_md']} {short_md}"
            plain[col_name] = [
                _format_mean_std(
                    float(row[f"{metric}_mean"]),
                    float(row[f"{metric}_std"]),
                    decimals,
                    style="text",
                )
                for _, row in summary.iterrows()
            ]

    # Markdown display (with bolding)
    group_labels_md = {spec["group_key"]: spec["group_label_md"] for spec in MAIN_TABLE_SPECS}
    display = pd.DataFrame({"Dataset": summary["Dataset"], "Model": summary["Model"]})
    for group_key, metric, short_md, _, _ in metric_defs:
        col_name = f"{group_labels_md[group_key]} {short_md}"
        values = []
        for _, row in summary.iterrows():
            text = _format_mean_std(
                float(row[f"{metric}_mean"]), float(row[f"{metric}_std"]), decimals, style="text"
            )
            tag = rank_lookup.get((str(row["dataset"]), str(row["model"]), metric), "")
            values.append(_style_text(text, "markdown", tag))
        display[col_name] = values

    latex = _per_dataset_table_latex(
        summary, rank_lookup, metric_defs, task_by_dataset, ordered_datasets, decimals
    )
    return plain, display, latex


def _write_per_dataset_bundle(
    plain: pd.DataFrame,
    display: pd.DataFrame,
    latex: str,
    out_dir: Path,
) -> None:
    plain.to_csv(out_dir / "paper_full_results.csv", index=False)
    with (out_dir / "paper_full_results.md").open("w", encoding="utf-8") as handle:
        try:
            handle.write(display.to_markdown(index=False))
        except Exception:
            handle.write(display.to_csv(index=False, sep="|"))
        handle.write("\n")
    with (out_dir / "paper_full_results.tex").open("w", encoding="utf-8") as handle:
        handle.write(latex)


def _read_header_feature_count(csv_path: Optional[Path]) -> float:
    if csv_path is None or not csv_path.exists():
        return math.nan
    with csv_path.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip()
    if not header:
        return math.nan
    return float(max(0, len(header.split(",")) - 1))


def _build_dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    task_by_dataset = _task_map()
    rows: List[Dict[str, object]] = []
    for dataset in sorted(
        df["dataset"].dropna().astype(str).unique(),
        key=lambda x: (task_by_dataset.get(x) == "regression", x),
    ):
        subset = df[df["dataset"].astype(str) == dataset]
        train_rows = pd.to_numeric(subset.get("real_train_rows"), errors="coerce").dropna()
        test_rows = pd.to_numeric(subset.get("real_test_rows"), errors="coerce").dropna()
        feature_count = _read_header_feature_count(_csv_path_for_dataset(dataset))
        rows.append(
            {
                "Dataset": dataset,
                "Task": str(task_by_dataset.get(dataset, "")).replace("multi", "multi-cls"),
                "Train": int(train_rows.iloc[0]) if not train_rows.empty else math.nan,
                "Test": int(test_rows.iloc[0]) if not test_rows.empty else math.nan,
                "Features": int(feature_count) if not pd.isna(feature_count) else math.nan,
            }
        )
    return pd.DataFrame(rows)


def _write_simple_bundle(
    df: pd.DataFrame, base_name: str, latex: Optional[str], out_dir: Path
) -> None:
    df.to_csv(out_dir / f"{base_name}.csv", index=False)
    with (out_dir / f"{base_name}.md").open("w", encoding="utf-8") as handle:
        try:
            handle.write(df.to_markdown(index=False))
        except Exception:
            handle.write(df.to_csv(index=False, sep="|"))
        handle.write("\n")
    tex = latex if latex is not None else df.to_latex(index=False, escape=False)
    with (out_dir / f"{base_name}.tex").open("w", encoding="utf-8") as handle:
        handle.write(tex)
        if not tex.endswith("\n"):
            handle.write("\n")


def _dataset_summary_latex(df: pd.DataFrame) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l l r r r}",
        "\\toprule",
        "Dataset & Task & Train & Test & Features \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"{row['Dataset']} & {row['Task']} & {int(row['Train']) if pd.notna(row['Train']) else '-'} & "
            f"{int(row['Test']) if pd.notna(row['Test']) else '-'} & "
            f"{int(row['Features']) if pd.notna(row['Features']) else '-'} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Dataset summary for the real-data benchmark.}",
            "\\label{tab:dataset-summary}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _support_benchmark_path(out_dir: Path) -> Optional[Path]:
    candidates = [
        out_dir / "synthetic_support" / "benchmark_results.csv",
        ROOT / "outputs" / "synthetic_support" / "benchmark_results.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _build_support_recovery(path: Path, decimals: int) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    df = pd.read_csv(path)
    if "model" in df.columns:
        df["model"] = df["model"].map(_model_key)
    if "failed" in df.columns:
        failed = pd.to_numeric(df["failed"], errors="coerce").fillna(0.0)
        df = df[failed <= 0.0].copy()

    available = [
        (metric, label, direction)
        for metric, label, direction in SUPPORT_RECOVERY_SPECS
        if metric in df.columns
    ]
    if not available:
        raise ValueError(f"No support recovery metrics found in {path}")

    numeric_cols = [metric for metric, _, _ in available]
    grouped = df.groupby("model", as_index=False)[numeric_cols].agg(["mean", "std"])
    grouped.columns = ["model"] + [
        f"{metric}_{stat}" for metric, stat in grouped.columns.to_flat_index()[1:]
    ]
    grouped["Model"] = grouped["model"].map(_display_model_name)
    model_order = {m: i for i, m in enumerate(_ordered_models(grouped[["model"]].copy()))}
    grouped["order"] = grouped["model"].map(_model_key).map(model_order)
    grouped = grouped.sort_values(["order", "Model"]).drop(columns=["order"]).reset_index(drop=True)

    metric_dirs = {metric: direction for metric, _, direction in available}
    rank_lookup = _rank_lookup(grouped, metric_dirs)

    display = pd.DataFrame({"Model": grouped["Model"]})
    for metric, label, _ in available:
        values = []
        for _, row in grouped.iterrows():
            text = _format_mean_std(
                float(row[f"{metric}_mean"]), float(row[f"{metric}_std"]), decimals, style="text"
            )
            values.append(
                _style_text(text, "markdown", rank_lookup.get((str(row["model"]), metric), ""))
            )
        display[label] = values

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l" + "c" * len(available) + "}",
        "\\toprule",
        "Model & " + " & ".join(label for _, label, _ in available) + " \\\\",
        "\\midrule",
    ]
    for _, row in grouped.iterrows():
        cells = [str(row["Model"])]
        for metric, _, _ in available:
            text = _format_mean_std(
                float(row[f"{metric}_mean"]), float(row[f"{metric}_std"]), decimals, style="latex"
            )
            cells.append(
                _style_text(text, "latex", rank_lookup.get((str(row["model"]), metric), ""))
            )
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Synthetic support recovery benchmark.}",
            "\\label{tab:support-recovery}",
            "\\end{table}",
            "",
        ]
    )

    return grouped, display, "\n".join(lines)


def _write_support_bundle(
    summary: pd.DataFrame, display: pd.DataFrame, latex: str, out_dir: Path, decimals: int
) -> None:
    plain = pd.DataFrame({"Model": summary["Model"]})
    for metric, label, _ in SUPPORT_RECOVERY_SPECS:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        if mean_col not in summary.columns:
            continue
        plain[label] = [
            _format_mean_std(float(m), float(s), decimals, style="text")
            for m, s in zip(summary[mean_col], summary[std_col])
        ]
    _write_simple_bundle(plain, "paper_support_recovery", latex, out_dir)
    with (out_dir / "paper_support_recovery.md").open("w", encoding="utf-8") as handle:
        try:
            handle.write(display.to_markdown(index=False))
        except Exception:
            handle.write(display.to_csv(index=False, sep="|"))
        handle.write("\n")


def _validate_seed_coverage(df: pd.DataFrame, min_seeds: int) -> None:
    """Reject paper tables whose uncertainty is not backed by replicates."""
    required = {"dataset", "model", "seed"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            "Cannot validate replicate coverage; missing columns: " + ", ".join(missing)
        )
    working = df.copy()
    if "failed" in working.columns:
        failed = pd.to_numeric(working["failed"], errors="coerce").fillna(0.0)
        working = working[failed <= 0.0].copy()
    working["model"] = working["model"].map(_model_key)
    coverage = (
        working.groupby(["dataset", "model"], dropna=False)["seed"]
        .nunique(dropna=True)
        .sort_index()
    )
    insufficient = coverage[coverage < max(1, int(min_seeds))]
    if not insufficient.empty:
        examples = [
            f"{dataset}/{model}={int(count)}"
            for (dataset, model), count in insufficient.iloc[:12].items()
        ]
        suffix = "" if len(insufficient) <= 12 else f" (+{len(insufficient) - 12} more)"
        raise ValueError(
            f"Paper tables require at least {max(1, int(min_seeds))} successful "
            "seeds per dataset/model; insufficient groups: "
            + ", ".join(examples)
            + suffix
            + ". Use --allow_incomplete_seeds only for clearly labelled exploratory output."
        )

    seed_sets = working.groupby(["dataset", "model"], dropna=False)["seed"].apply(
        lambda values: tuple(sorted({str(value) for value in values.dropna()}))
    )
    for model in sorted({index[1] for index in seed_sets.index}):
        model_sets = seed_sets.xs(model, level="model")
        if model_sets.nunique() > 1:
            detail = ", ".join(
                f"{dataset}={list(seeds)}" for dataset, seeds in model_sets.iloc[:8].items()
            )
            raise ValueError(
                f"Model {model!r} does not use the same seed set across datasets: "
                f"{detail}. Seed-level macro uncertainty would otherwise mix "
                "non-matched replicates."
            )
    if "config_family_hash" in working.columns:
        family_counts = working.groupby(["dataset", "model"])["config_family_hash"].nunique(
            dropna=True
        )
        mixed = family_counts[family_counts != 1]
        if not mixed.empty:
            examples = ", ".join(
                f"{dataset}/{model}={int(count)} protocol hashes"
                for (dataset, model), count in mixed.iloc[:12].items()
            )
            raise ValueError(
                "A dataset/model group mixes different resolved protocols: " + examples
            )


def generate_tables(
    results_path: Path,
    out_dir: Path,
    metrics: Optional[List[str]] = None,
    decimals: int = 4,
    min_seeds: int = 3,
    allow_incomplete_seeds: bool = False,
) -> List[str]:
    del metrics  # kept for CLI backward compatibility
    if not results_path.exists():
        raise FileNotFoundError(f"results.csv not found: {results_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results_path)
    if "dataset" not in df.columns or "model" not in df.columns:
        raise ValueError("results.csv must contain 'dataset' and 'model' columns.")
    if not allow_incomplete_seeds:
        _validate_seed_coverage(df, min_seeds=min_seeds)

    generated: List[str] = []

    main_summary, main_display, main_latex = _build_main_summary(df, decimals)
    _write_main_bundle(main_summary, main_display, main_latex, out_dir, decimals)
    generated.append("paper_main_results")

    per_ds_plain, per_ds_display, per_ds_latex = _build_per_dataset_table(df, decimals)
    _write_per_dataset_bundle(per_ds_plain, per_ds_display, per_ds_latex, out_dir)
    generated.append("paper_full_results")

    dataset_summary = _build_dataset_summary(df)
    _write_simple_bundle(
        dataset_summary, "paper_dataset_summary", _dataset_summary_latex(dataset_summary), out_dir
    )
    generated.append("paper_dataset_summary")

    support_path = _support_benchmark_path(out_dir)
    if support_path is not None:
        support_summary, support_display, support_latex = _build_support_recovery(
            support_path, decimals
        )
        _write_support_bundle(support_summary, support_display, support_latex, out_dir, decimals)
        generated.append("paper_support_recovery")
    else:
        print(
            "[skip] paper_support_recovery not written: no support benchmark found; existing exports are preserved"
        )

    return generated


def main():
    args = parse_args()
    results_path = Path(args.results_path)
    out_dir = Path(args.out_dir) if args.out_dir else results_path.parent
    generated = generate_tables(
        results_path=results_path,
        out_dir=out_dir,
        metrics=args.metrics,
        decimals=int(args.decimals),
        min_seeds=int(args.min_seeds),
        allow_incomplete_seeds=bool(args.allow_incomplete_seeds),
    )
    print(f"[done] wrote {', '.join(generated)} to {out_dir}")


if __name__ == "__main__":
    main()
