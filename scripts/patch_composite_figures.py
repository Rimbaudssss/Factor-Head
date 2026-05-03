"""patch_composite_figures.py

Re-generates individual appendix figures for diabetes_hospital / fgkan-TabDDPM
(all completed seeds), then restores the full _individual/ archive back to
the appendix folder and re-stitches every composite_*.png so the
diabetes-hospital column is no longer N/A.

Usage:
    python scripts/patch_composite_figures.py [--seed 42]

Options:
    --seed    Which seed run dir to use for figure generation (default: first
              available completed seed in 42, 43, 44).
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import pandas as pd

from src.data import TabularPreprocessor, load_dataset
from src.fg_ddpm import build_ddpm_from_config
from src.utils import load_yaml

# Import shared helpers / plot functions from make_figures
from scripts.make_figures import (
    _for_each_format,
    _load_fg_decoder,
    _MODEL_DISPLAY_MAP,
    _stitch_appendix_composites,
    plot_training_curves,
    plot_gate_heatmap,
    plot_support_heatmap,
    plot_support_sparsity_histogram,
    plot_top_factors_per_feature,
    plot_phi_curves,
    plot_phi_fancy,
    plot_distributions,
    plot_correlation_heatmaps,
    plot_manifold_overlap,
    plot_dcr_histogram,
    select_top_gate_pairs,
)

RUNS_ROOT = ROOT / "outputs"
APP_DIR = ROOT / "outputs" / "figures" / "appendix"
INDIVIDUAL_DIR = APP_DIR / "_individual"

DATASET = "diabetes_hospital"
MODEL_TYPE = "fgkan-TabDDPM"
SEED_CANDIDATES = [42, 43, 44]

FMT_LIST = ["png"]


def _find_seed(runs_root: Path, seed_override: int = None) -> int:
    """Return the first seed that has a completed checkpoint."""
    candidates = [seed_override] if seed_override else SEED_CANDIDATES
    for s in candidates:
        ckpt = runs_root / DATASET / MODEL_TYPE / str(s) / "checkpoint.pt"
        if ckpt.exists():
            return s
    raise FileNotFoundError(
        f"No completed checkpoint found for {DATASET}/{MODEL_TYPE} "
        f"(tried seeds {candidates}). Make sure training has finished."
    )


def restore_individual_to_appdir(app_dir: Path, individual_dir: Path) -> None:
    """Copy all files from _individual/ back to app_dir (keep originals in place)."""
    if not individual_dir.exists():
        return
    count = 0
    for f in individual_dir.iterdir():
        if f.suffix == ".png":
            dest = app_dir / f.name
            if not dest.exists():
                shutil.copy2(f, dest)
                count += 1
    print(f"[patch] Restored {count} files from _individual/ → appendix/")


def generate_run_figures(run_dir: Path, app_dir: Path, tag: str) -> None:
    """Generate all per-run appendix figures for a single completed run."""

    # ---- Training curve ----
    train_log = run_dir / "train_log.csv"
    if train_log.exists():
        _for_each_format(app_dir, f"training_curve_{tag}", FMT_LIST,
                         lambda p, tl=train_log: plot_training_curves(tl, p))
        print(f"[patch]   training_curve done")

    # ---- Load preprocessor ----
    pre_path = run_dir / "preprocessor.pkl"
    if not pre_path.exists():
        print(f"[patch]   SKIP: no preprocessor.pkl at {run_dir}")
        return
    try:
        pre = TabularPreprocessor.load(pre_path)
    except Exception as e:
        print(f"[patch]   SKIP preprocessor load: {e}")
        return
    meta = pre.metadata
    assert meta is not None

    # ---- Load decoder ----
    gen = None
    try:
        gen = _load_fg_decoder(run_dir, MODEL_TYPE)
    except Exception as e:
        print(f"[patch]   decoder load failed (skipping gate/phi figs): {e}")

    # ---- Gate heatmaps ----
    if gen is not None:
        gates = torch.sigmoid(gen.gate_logits).detach().cpu().numpy()
        feat_labels = (
            [spec.name for spec in meta.get_feature_specs()]
            if hasattr(meta, "get_feature_specs")
            else list(getattr(meta, "feature_names", []) or [])
        ) or None

        _for_each_format(
            app_dir, f"gate_heatmap_encoded_{tag}", FMT_LIST,
            lambda p, g=gates, ol=feat_labels, t=tag: plot_gate_heatmap(
                g, p, title=f"Gate Heatmap Features ({t})",
                row_labels=ol, y_label="Feature j",
            ),
        )
        _for_each_format(
            app_dir, f"gate_heatmap_original_{tag}", FMT_LIST,
            lambda p, g=gates, ol=feat_labels, t=tag: plot_gate_heatmap(
                g, p, title=f"Gate Heatmap Original Columns ({t})",
                row_labels=ol, y_label="Feature j",
            ),
        )
        print(f"[patch]   gate heatmaps done")

        # ---- Phi curves ----
        top_pairs = select_top_gate_pairs(gates, top_n=8)
        _for_each_format(
            app_dir, f"phi_curves_{tag}", FMT_LIST,
            lambda p, g=gen, tp=top_pairs, fn=feat_labels: plot_phi_curves(
                g, tp, p, feature_names=fn,
            ),
        )
        model_display = _MODEL_DISPLAY_MAP.get(MODEL_TYPE, MODEL_TYPE.upper())
        _for_each_format(
            app_dir, f"phi_fancy_{tag}", FMT_LIST,
            lambda p, g=gen, tp=top_pairs, fn=feat_labels, ml=model_display: plot_phi_fancy(
                g, tp, p, feature_names=fn, dataset_name=DATASET, model_label=ml,
            ),
        )
        print(f"[patch]   phi curves done")

    # ---- Support heatmaps ----
    support_csv = run_dir / "support_probs.csv"
    if support_csv.exists():
        sc = support_csv
        _for_each_format(app_dir, f"support_heatmap_{tag}", FMT_LIST,
                         lambda p, s=sc, t=tag: plot_support_heatmap(s, p, title=f"Support Matrix ({t})"))
        _for_each_format(app_dir, f"support_sparsity_{tag}", FMT_LIST,
                         lambda p, s=sc, t=tag: plot_support_sparsity_histogram(s, p, title=f"Support Sparsity ({t})"))
        _for_each_format(app_dir, f"top_factor_per_feature_{tag}", FMT_LIST,
                         lambda p, s=sc, t=tag: plot_top_factors_per_feature(s, p, title=f"Top Factors ({t})"))
        print(f"[patch]   support heatmaps done")

    # ---- Synthesis quality figures (need samples + real data) ----
    synth_path = run_dir / "samples.csv"
    cfg_path = run_dir / "config.yaml"
    if not synth_path.exists() or not cfg_path.exists():
        print(f"[patch]   SKIP distribution/corr/dcr: missing samples.csv or config.yaml")
        return

    synth_df = pd.read_csv(synth_path)
    cfg = load_yaml(cfg_path)
    seed_int = int(cfg["project"].get("seed", int(run_dir.name)))
    try:
        bundle = load_dataset(cfg["dataset"], seed=seed_int,
                              preprocessing_cfg=cfg.get("preprocessing"))
    except Exception as e:
        print(f"[patch]   SKIP real data load: {e}")
        return

    real_test_df = bundle["test_df"]
    real_train_df = bundle["train_df"]

    dist_candidates = list(getattr(pre, "original_continuous_cols", None) or meta.continuous_cols)
    dist_cols_use = dist_candidates[:4]
    corr_cols_use = dist_candidates[:12]

    if dist_cols_use:
        _for_each_format(
            app_dir, f"distribution_kde_{tag}", FMT_LIST,
            lambda p, rdf=real_test_df, sdf=synth_df, dc=dist_cols_use: plot_distributions(
                rdf, sdf, dc, p, model_label="FGKAN"),
        )
        print(f"[patch]   distribution_kde done")

    if len(corr_cols_use) >= 2:
        _for_each_format(
            app_dir, f"corr_triptych_{tag}", FMT_LIST,
            lambda p, rdf=real_test_df, sdf=synth_df, cc=corr_cols_use: plot_correlation_heatmaps(
                rdf, sdf, cc, p),
        )
        print(f"[patch]   corr_triptych done")

    manifold_cols = meta.original_columns
    _for_each_format(
        app_dir, f"manifold_overlap_{tag}", FMT_LIST,
        lambda p, rdf=real_test_df, sdf=synth_df, mc=manifold_cols, rs=seed_int: plot_manifold_overlap(
            real_df=rdf, synth_df=sdf, cols_to_use=mc, out_path=p,
            method="auto", max_points=2000, random_state=rs,
        ),
    )
    print(f"[patch]   manifold_overlap done")

    x_real_train = pre.transform(real_train_df)
    x_fake = pre.transform(synth_df)
    cont_idx = meta.cont_indices if len(meta.cont_indices) > 0 else list(range(x_real_train.shape[1]))
    _for_each_format(
        app_dir, f"dcr_hist_{tag}", FMT_LIST,
        lambda p, xr=x_real_train[:, cont_idx], xf=x_fake[:, cont_idx], rs=seed_int: plot_dcr_histogram(
            real_x=xr, fake_x=xf, out_path=p, random_state=rs),
    )
    print(f"[patch]   dcr_hist done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed to use for figure generation (default: first completed)")
    args = parser.parse_args()

    seed = _find_seed(RUNS_ROOT, args.seed)
    run_dir = RUNS_ROOT / DATASET / MODEL_TYPE / str(seed)
    tag = f"{DATASET}_{MODEL_TYPE}"
    print(f"[patch] Using run dir: {run_dir}  (tag={tag})")

    # Step 1: Restore existing individual figures back to appendix/
    print("[patch] Step 1: Restore _individual/ → appendix/")
    restore_individual_to_appdir(APP_DIR, INDIVIDUAL_DIR)

    # Step 2: Generate new figures for diabetes_hospital/fgkan-TabDDPM
    print(f"[patch] Step 2: Generate figures for {tag}")
    generate_run_figures(run_dir, APP_DIR, tag)

    # Step 3: Re-stitch composites
    print("[patch] Step 3: Re-stitch composite figures")
    _stitch_appendix_composites(APP_DIR)

    print("[patch] Done. Composite figures updated.")


if __name__ == "__main__":
    main()
