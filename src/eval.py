import argparse
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from .data import ConditionalSampler, TabularPreprocessor, build_condition_sampler, load_dataset
from .fg_ddpm import FGDDPMModel, build_ddpm_from_config
from .fg_vae import FGVAEModel, build_vae_from_config
from .metrics import compute_all_metrics, condition_satisfaction_rate
from .model import BaseFGTabGenerator, build_generator_from_config
from .utils import (
    dump_json,
    get_device,
    load_checkpoint,
    resolve_sample_rows_eval,
    resolve_split_seed,
    set_seed,
)


def _export_support_matrix(
    decoder, output_dir: Path, feature_specs=None, threshold: float = 0.5
) -> Dict:
    """Extract and save the support/strength/gate matrices from an FG decoder.

    Returns a dict of summary metrics suitable for inclusion in eval_metrics.
    """
    info: Dict = {}
    if not hasattr(decoder, "support_logits") or getattr(decoder, "disable_gate", False):
        return info
    with torch.no_grad():
        support_prob = decoder.support_probs(hard=False).detach().cpu().numpy()
        strength = torch.sigmoid(decoder.strength_logits).detach().cpu().numpy()
        gate = support_prob * strength
        support_hard = (support_prob >= threshold).astype(float)

    n_features, m_factors = support_prob.shape
    feature_names = (
        [sp.name for sp in feature_specs] if feature_specs else [f"f{i}" for i in range(n_features)]
    )
    factor_names = [f"k{k}" for k in range(m_factors)]

    # Save CSVs
    pd.DataFrame(support_prob, index=feature_names, columns=factor_names).to_csv(
        output_dir / "support_probs.csv"
    )
    pd.DataFrame(strength, index=feature_names, columns=factor_names).to_csv(
        output_dir / "strength.csv"
    )
    pd.DataFrame(gate, index=feature_names, columns=factor_names).to_csv(
        output_dir / "gate_matrix.csv"
    )
    pd.DataFrame(support_hard, index=feature_names, columns=factor_names).to_csv(
        output_dir / "support_thresholded.csv"
    )

    basis_weights_fn = getattr(decoder, "basis_weights_feature", None)
    basis_family_names_fn = getattr(decoder, "basis_family_names", None)
    if callable(basis_weights_fn):
        with torch.no_grad():
            basis_weights = basis_weights_fn()
        if basis_weights is not None:
            basis_weights_np = basis_weights.detach().cpu().numpy()
            basis_families = (
                list(basis_family_names_fn())
                if callable(basis_family_names_fn)
                else [f"basis_{i}" for i in range(basis_weights_np.shape[-1])]
            )
            top_basis_idx = basis_weights_np.argmax(axis=-1)
            top_basis_name = np.asarray(basis_families, dtype=object)[top_basis_idx]
            entropy = -(
                basis_weights_np.clip(1e-8, 1.0) * np.log(basis_weights_np.clip(1e-8, 1.0))
            ).sum(axis=-1)
            dominant = basis_weights_np.max(axis=-1)
            active_mask = support_hard.astype(bool)
            gate_weight_sum = float(gate.sum())
            active_count = int(active_mask.sum())
            weighted_usage = {}
            active_usage = {}
            for name in basis_families:
                family_mask = top_basis_name == name
                weighted_usage[str(name)] = (
                    float(gate[family_mask].sum() / gate_weight_sum) if gate_weight_sum > 0 else 0.0
                )
                active_usage[str(name)] = (
                    float(family_mask[active_mask].mean()) if active_count > 0 else 0.0
                )
            basis_summary = {
                # Retain the original all-edge summaries for backwards
                # compatibility, but do not interpret them as active-route
                # attribution: inactive edges have arbitrary basis mixtures.
                "basis_entropy_mean": float(entropy.mean()),
                "basis_dominant_share": float(dominant.mean()),
                "basis_family_usage": {
                    str(name): float((top_basis_name == name).mean()) for name in basis_families
                },
                "basis_entropy_gate_weighted": (
                    float((entropy * gate).sum() / gate_weight_sum) if gate_weight_sum > 0 else 0.0
                ),
                "basis_dominant_share_gate_weighted": (
                    float((dominant * gate).sum() / gate_weight_sum) if gate_weight_sum > 0 else 0.0
                ),
                "basis_entropy_active": (
                    float(entropy[active_mask].mean()) if active_count > 0 else 0.0
                ),
                "basis_dominant_share_active": (
                    float(dominant[active_mask].mean()) if active_count > 0 else 0.0
                ),
                "basis_family_usage_gate_weighted": weighted_usage,
                "basis_family_usage_active": active_usage,
                "basis_active_edge_count": active_count,
            }
            basis_records = []
            top_basis_records = []
            for feat_idx, feat_name in enumerate(feature_names):
                for factor_idx, factor_name in enumerate(factor_names):
                    row = {
                        "feature": feat_name,
                        "factor": factor_name,
                    }
                    for family_idx, family_name in enumerate(basis_families):
                        row[str(family_name)] = float(
                            basis_weights_np[feat_idx, factor_idx, family_idx]
                        )
                    basis_records.append(row)
                    top_basis_records.append(
                        {
                            "feature": feat_name,
                            "factor": factor_name,
                            "top_basis_family": str(top_basis_name[feat_idx, factor_idx]),
                        }
                    )
            pd.DataFrame(basis_records).to_csv(
                output_dir / "basis_weights_feature.csv", index=False
            )
            pd.DataFrame(top_basis_records).to_csv(output_dir / "top_basis_family.csv", index=False)
            dump_json(basis_summary, output_dir / "basis_summary.json")
            info.update(basis_summary)

    # Summary metrics
    info["support_mean"] = float(support_prob.mean())
    info["support_threshold"] = float(threshold)
    info["support_hard_sparsity"] = float(1.0 - support_hard.mean())
    info["support_nnz_per_feature"] = float(support_hard.sum(axis=1).mean())
    info["support_nnz_per_factor"] = float(support_hard.sum(axis=0).mean())

    # Save support_summary.json
    dump_json(info, output_dir / "support_summary.json")
    return info


def _sample_condition_tensor(
    *,
    cat_dim: int,
    batch_size: int,
    device: torch.device,
    condition_sampler: Optional[ConditionalSampler],
    rng: np.random.Generator,
) -> Optional[torch.Tensor]:
    if cat_dim <= 0:
        return None

    c = None
    if condition_sampler is not None:
        sampled = condition_sampler.sample_condition(batch_size)
        if isinstance(sampled, tuple):
            c = sampled[0]
        else:
            c = sampled
    else:
        c = np.zeros((batch_size, cat_dim), dtype=np.float32)
        idx = rng.integers(0, cat_dim, size=batch_size)
        c[np.arange(batch_size), idx] = 1.0

    if c is None:
        return None
    c = np.asarray(c, dtype=np.float32)
    if c.ndim != 2 or c.shape[0] != batch_size or c.shape[1] != cat_dim:
        return None
    return torch.from_numpy(c).to(device)


def _build_eval_condition_sampler(
    *,
    encoded_train: np.ndarray,
    preprocessor: TabularPreprocessor,
    conditioning_cfg: Optional[Dict],
    seed: int,
    target_col: Optional[str],
) -> Optional[ConditionalSampler]:
    sampler = build_condition_sampler(
        encoded_train,
        preprocessor,
        conditioning_cfg=conditioning_cfg,
        seed=seed,
        target_col=target_col,
        mode="eval",
    )
    if sampler is None:
        return None
    if int(getattr(sampler, "cat_dim", 0)) <= 0:
        return None
    active_groups = getattr(sampler, "active_group_indices", None)
    if active_groups is not None and len(active_groups) == 0:
        return None
    return sampler


def sample_encoded(
    generator: BaseFGTabGenerator,
    n_rows: int,
    batch_size: int,
    device: torch.device,
    condition_sampler: Optional[ConditionalSampler] = None,
    tau: float = 0.5,
    apply_gate_topk: bool = False,
) -> np.ndarray:
    generator.eval()
    outputs = []
    cat_dim = generator.cond_dim
    rng = np.random.default_rng(1234)
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            b = min(batch_size, n_rows - start)
            z = torch.randn(b, generator.z_dim, device=device)
            cond = _sample_condition_tensor(
                cat_dim=cat_dim,
                batch_size=b,
                device=device,
                condition_sampler=condition_sampler,
                rng=rng,
            )
            x = generator(
                z,
                cond=cond,
                tau=tau,
                hard=True,
                return_aux=False,
                apply_gate_topk=apply_gate_topk,
                use_gumbel=True,
            )
            outputs.append(x.cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def _load_generator(
    config: Dict,
    preprocessor: TabularPreprocessor,
    checkpoint_path: Path,
    device: torch.device,
    use_ema: bool,
):
    generator = build_generator_from_config(config, preprocessor, device=device)
    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    generator.load_state_dict(ckpt["generator"], strict=False)
    if use_ema and ckpt.get("ema") is not None:
        shadow = ckpt["ema"]["shadow"]
        for name, param in generator.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(device))
    generator.eval()
    return generator, ckpt


def _efficiency_from_train_log(train_log_path: Path) -> Dict[str, float]:
    if not train_log_path.exists():
        return {}
    df = pd.read_csv(train_log_path)
    out: Dict[str, float] = {}
    if "time" in df.columns and len(df) > 0:
        out["train_wall_clock_sec"] = float(df["time"].iloc[-1])
    if "rows_per_sec" in df.columns and len(df) > 0:
        out["rows_per_sec"] = float(df["rows_per_sec"].mean())
    if "max_cuda_mem_mb" in df.columns and len(df) > 0:
        out["max_cuda_mem_mb"] = float(df["max_cuda_mem_mb"].max())
    return out


# ------------------------------------------------------------------ #
#  VAE-specific sampling & evaluation                                 #
# ------------------------------------------------------------------ #


def sample_vae_encoded(
    model: FGVAEModel,
    n_rows: int,
    batch_size: int,
    device: torch.device,
    condition_sampler: Optional[ConditionalSampler] = None,
    tau: float = 0.5,
) -> np.ndarray:
    """Sample *n_rows* encoded-space rows from a trained FGVAE model."""
    model.eval()
    outputs = []
    cat_dim = model.cond_dim
    rng = np.random.default_rng(1234)
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            b = min(batch_size, n_rows - start)
            cond = _sample_condition_tensor(
                cat_dim=cat_dim,
                batch_size=b,
                device=device,
                condition_sampler=condition_sampler,
                rng=rng,
            )
            x = model.sample(b, device=device, cond=cond, tau=tau, hard=True)
            outputs.append(x.cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def _load_vae(
    config: Dict,
    preprocessor: TabularPreprocessor,
    checkpoint_path: Path,
    device: torch.device,
    use_ema: bool,
):
    """Load a trained FGVAE model from checkpoint."""
    model = build_vae_from_config(config, preprocessor, device=device)
    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    model.load_state_dict(ckpt["model"], strict=False)
    if use_ema and ckpt.get("ema") is not None:
        shadow = ckpt["ema"]["shadow"]
        for name, param in model.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(device))
    model.eval()
    return model, ckpt


def evaluate_fgvae(
    config: Dict,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    dataset_bundle: Optional[Dict] = None,
    use_ema: bool = True,
) -> Dict:
    """Evaluate a trained FG-TVAE model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"].get("seed", 0))
    set_seed(seed, deterministic=bool(config["project"].get("deterministic", True)))
    device = get_device(config["project"].get("device", "auto"))

    if dataset_bundle is None:
        dataset_bundle = load_dataset(
            config["dataset"],
            seed=resolve_split_seed(config),
            preprocessing_cfg=config.get("preprocessing"),
        )
    real_train_df = dataset_bundle["train_df"]
    real_test_df = dataset_bundle["test_df"]
    x_train = dataset_bundle["x_train"]
    x_test = dataset_bundle["x_test"]

    pre_path = output_dir / "preprocessor.pkl"
    if pre_path.exists():
        preprocessor = TabularPreprocessor.load(pre_path)
    else:
        preprocessor = dataset_bundle["preprocessor"]
        preprocessor.save(pre_path)

    # Load DataTransformerAdapter for model building and sampling.
    vae_pre_path = output_dir / "vae_preprocessor.pkl"
    if vae_pre_path.exists():
        from .ctgan_core import DataTransformerAdapter

        vae_prep = DataTransformerAdapter.load(vae_pre_path)
        x_train_vae = vae_prep.transform(real_train_df)
        vae_prep.transform(real_test_df)
        model_prep = vae_prep
    else:
        x_train_vae = x_train
        model_prep = preprocessor
    meta = preprocessor.metadata
    assert meta is not None

    if checkpoint_path is None:
        checkpoint_path = output_dir / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model, ckpt = _load_vae(config, model_prep, checkpoint_path, device=device, use_ema=use_ema)
    n_rows = resolve_sample_rows_eval(
        config.get("train"),
        train_rows=len(real_train_df),
        fallback_rows=len(real_train_df),
    )
    condition_sampler = _build_eval_condition_sampler(
        encoded_train=x_train_vae,
        preprocessor=model_prep,
        conditioning_cfg=config.get("conditioning", {}),
        seed=seed + 17,
        target_col=dataset_bundle.get("target_col"),
    )
    sample_cfg = config.get("sampling", {})
    sample_tau = float(
        sample_cfg.get(
            "sample_tau",
            config["eval"].get(
                "sample_tau", max(0.5, float(config.get("gumbel", {}).get("tau_end", 0.2)))
            ),
        )
    )
    x_fake = sample_vae_encoded(
        model,
        n_rows=n_rows,
        batch_size=int(config["train"]["batch_size"]),
        device=device,
        condition_sampler=condition_sampler,
        tau=sample_tau,
    )
    if hasattr(model_prep, "transformer"):
        synth_df = model_prep.inverse_transform(x_fake, model.sigma.detach().cpu().numpy())
    else:
        synth_df = model_prep.inverse_transform(x_fake)
    if config.get("eval", {}).get("save_samples", True):
        synth_df.to_csv(output_dir / "samples.csv", index=False)

    # Export support matrix (FG decoders only)
    vae_support_info = {}
    if model.is_fg:
        model_meta = model_prep.metadata if hasattr(model_prep, "metadata") else meta
        vae_support_info = _export_support_matrix(
            model.decoder,
            output_dir,
            feature_specs=model_meta.get_feature_specs()
            if hasattr(model_meta, "get_feature_specs")
            else None,
            threshold=float(config.get("model", {}).get("support_threshold_eval", 0.5)),
        )

    x_fake_reenc = preprocessor.transform(synth_df)
    metrics = compute_all_metrics(
        real_train_df=real_train_df,
        real_test_df=real_test_df,
        synth_df=synth_df,
        real_train_x=x_train,
        real_test_x=x_test,
        synth_x=x_fake_reenc,
        preprocessor=preprocessor,
        target_col=dataset_bundle.get("target_col"),
        task_type=dataset_bundle.get("task_type"),
        eval_cfg=config.get("eval", {}),
        corr_on_all_dims=bool(config["eval"].get("corr_on_all_dims", False)),
        compute_sdmetrics=bool(config["eval"].get("compute_sdmetrics", False)),
    )
    metrics.update(_efficiency_from_train_log(output_dir / "train_log.csv"))
    metrics.update(vae_support_info)
    if "extra" in ckpt and isinstance(ckpt["extra"], dict):
        for k in ["model_params", "b_total", "effective_basis_count"]:
            if k in ckpt["extra"]:
                metrics[k] = ckpt["extra"][k]

    dump_json(metrics, output_dir / "eval_metrics.json")
    return metrics


# ------------------------------------------------------------------ #
#  DDPM-specific sampling & evaluation                                #
# ------------------------------------------------------------------ #


def sample_ddpm_encoded(
    model: FGDDPMModel,
    n_rows: int,
    batch_size: int,
    device: torch.device,
    condition_sampler: Optional[ConditionalSampler] = None,
    use_ddim: bool = False,
    ddim_steps: int = 50,
) -> np.ndarray:
    """Sample *n_rows* encoded-space rows from a trained FGDDPM model."""
    model.eval()
    outputs = []
    cat_dim = model.cond_dim
    rng = np.random.default_rng(1234)
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            b = min(batch_size, n_rows - start)
            cond = _sample_condition_tensor(
                cat_dim=cat_dim,
                batch_size=b,
                device=device,
                condition_sampler=condition_sampler,
                rng=rng,
            )
            if use_ddim:
                x = model.sample_ddim(b, device=device, cond=cond, ddim_steps=ddim_steps)
            else:
                x = model.sample(b, device=device, cond=cond)
            outputs.append(x.cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def _load_ddpm(
    config: Dict, preprocessor, checkpoint_path: Path, device: torch.device, use_ema: bool
):
    """Load a trained FGDDPM model from checkpoint.

    *preprocessor* can be either a ``TabularPreprocessor`` or a
    ``TabDDPMPreprocessor`` — only ``preprocessor.metadata`` is used.
    """
    model = build_ddpm_from_config(config, preprocessor, device=device)
    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    model.load_state_dict(ckpt["model"], strict=False)
    if use_ema and ckpt.get("ema") is not None:
        shadow = ckpt["ema"]["shadow"]
        for name, param in model.denoiser.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(device))
    model.eval()
    return model, ckpt


def evaluate_fgddpm(
    config: Dict,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    dataset_bundle: Optional[Dict] = None,
    use_ema: bool = True,
) -> Dict:
    """Evaluate a trained FG-TabDDPM model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"].get("seed", 0))
    set_seed(seed, deterministic=bool(config["project"].get("deterministic", True)))
    device = get_device(config["project"].get("device", "auto"))

    if dataset_bundle is None:
        dataset_bundle = load_dataset(
            config["dataset"],
            seed=resolve_split_seed(config),
            preprocessing_cfg=config.get("preprocessing"),
        )
    real_train_df = dataset_bundle["train_df"]
    real_test_df = dataset_bundle["test_df"]
    x_train = dataset_bundle["x_train"]
    x_test = dataset_bundle["x_test"]

    pre_path = output_dir / "preprocessor.pkl"
    if pre_path.exists():
        preprocessor = TabularPreprocessor.load(pre_path)
    else:
        preprocessor = dataset_bundle["preprocessor"]
        preprocessor.save(pre_path)

    # Load TabDDPM-native preprocessor (used for model building + sampling).
    # Falls back to TabularPreprocessor if not available (legacy checkpoints).
    ddpm_pre_path = output_dir / "ddpm_preprocessor.pkl"
    if ddpm_pre_path.exists():
        from .tabddpm_preprocessor import TabDDPMPreprocessor

        ddpm_prep = TabDDPMPreprocessor.load(ddpm_pre_path)
        x_train_ddpm = ddpm_prep.transform(real_train_df)
        ddpm_prep.transform(real_test_df)
        model_prep = ddpm_prep
    else:
        x_train_ddpm = x_train
        model_prep = preprocessor
    meta = preprocessor.metadata
    assert meta is not None

    if checkpoint_path is None:
        checkpoint_path = output_dir / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model, ckpt = _load_ddpm(config, model_prep, checkpoint_path, device=device, use_ema=use_ema)
    model.set_data_stats(x_train_ddpm)
    use_conditioning = (
        bool(config.get("conditioning", {}).get("enabled", True))
        and int(getattr(model, "cond_dim", 0)) > 0
    )
    n_rows = resolve_sample_rows_eval(
        config.get("train"),
        train_rows=len(real_train_df),
        fallback_rows=len(real_train_df),
    )
    condition_sampler = None
    if use_conditioning:
        condition_sampler = _build_eval_condition_sampler(
            encoded_train=x_train_ddpm,
            preprocessor=model_prep,
            conditioning_cfg=config.get("conditioning", {}),
            seed=seed + 17,
            target_col=dataset_bundle.get("target_col"),
        )
    ddpm_cfg = config.get("ddpm", {})
    use_ddim = bool(ddpm_cfg.get("use_ddim", False))
    ddim_steps = int(ddpm_cfg.get("ddim_steps", 50))
    x_fake = sample_ddpm_encoded(
        model,
        n_rows=n_rows,
        batch_size=int(config["train"]["batch_size"]),
        device=device,
        condition_sampler=condition_sampler,
        use_ddim=use_ddim,
        ddim_steps=ddim_steps,
    )
    # Inverse-transform through the same preprocessor used for training
    synth_df = model_prep.inverse_transform(x_fake)
    if config.get("eval", {}).get("save_samples", True):
        synth_df.to_csv(output_dir / "samples.csv", index=False)

    # Export support matrix (FG models only; plain TabDDPM has no support/gate)
    # Use model_prep.metadata for feature_specs — the decoder dimensions match
    # the model preprocessor (TabDDPMPreprocessor), not the eval preprocessor
    # (TabularPreprocessor) which may have extra zero-inflated split columns.
    ddpm_support_info = {}
    if model.is_fg:
        _model_meta = model_prep.metadata if hasattr(model_prep, "metadata") else meta
        ddpm_support_info = _export_support_matrix(
            model.denoiser.decoder,
            output_dir,
            feature_specs=_model_meta.get_feature_specs()
            if hasattr(_model_meta, "get_feature_specs")
            else None,
            threshold=float(config.get("model", {}).get("support_threshold_eval", 0.5)),
        )

    x_fake_reenc = preprocessor.transform(synth_df)
    metrics = compute_all_metrics(
        real_train_df=real_train_df,
        real_test_df=real_test_df,
        synth_df=synth_df,
        real_train_x=x_train,
        real_test_x=x_test,
        synth_x=x_fake_reenc,
        preprocessor=preprocessor,
        target_col=dataset_bundle.get("target_col"),
        task_type=dataset_bundle.get("task_type"),
        eval_cfg=config.get("eval", {}),
        corr_on_all_dims=bool(config["eval"].get("corr_on_all_dims", False)),
        compute_sdmetrics=bool(config["eval"].get("compute_sdmetrics", False)),
    )
    metrics.update(_efficiency_from_train_log(output_dir / "train_log.csv"))
    metrics.update(ddpm_support_info)
    if "extra" in ckpt and isinstance(ckpt["extra"], dict):
        for k in ["model_params", "b_total", "effective_basis_count"]:
            if k in ckpt["extra"]:
                metrics[k] = ckpt["extra"][k]

    dump_json(metrics, output_dir / "eval_metrics.json")
    return metrics


def _conditioned_target_satisfaction_metrics(
    *,
    config: Dict,
    generator: BaseFGTabGenerator,
    dataset_bundle: Dict,
    preprocessor: TabularPreprocessor,
    device: torch.device,
    batch_size: int,
    tau: float,
    apply_gate_topk: bool,
    seed: int,
) -> Dict[str, float]:
    """Estimate target condition satisfaction via target-only conditioned sampling."""
    target_col = dataset_bundle.get("target_col")
    task_type = str(dataset_bundle.get("task_type", "")).lower()
    if target_col is None or task_type not in {"binary", "multi"}:
        return {}
    meta = preprocessor.metadata
    assert meta is not None
    if target_col not in meta.categorical_cols:
        return {}

    target_group_idx = int(meta.categorical_cols.index(target_col))
    allowed_cond = np.asarray(meta.cond_groups[target_group_idx], dtype=np.int64)
    if allowed_cond.size == 0:
        return {}

    rows_per_class = max(64, min(512, int(config["eval"].get("cond_sat_rows_per_class", 256))))
    requested_labels = []
    value_labels = [str(v) for v in meta.categorical_values[target_col]]
    for local_idx, cond_value in enumerate(allowed_cond.tolist()):
        requested_labels.extend([value_labels[local_idx]] * rows_per_class)
    if not requested_labels:
        return {}
    # Re-generate using explicit cond to avoid random unconditional labels.
    conditioned_parts = []
    generator.eval()
    with torch.no_grad():
        for local_idx, cond_value in enumerate(allowed_cond.tolist()):
            remaining = rows_per_class
            while remaining > 0:
                b = min(batch_size, remaining)
                z = torch.randn(b, generator.z_dim, device=device)
                cond = torch.zeros(b, meta.cat_dim, device=device)
                cond[:, int(cond_value)] = 1.0
                x = generator(
                    z,
                    cond=cond,
                    tau=tau,
                    hard=True,
                    return_aux=False,
                    apply_gate_topk=apply_gate_topk,
                    use_gumbel=True,
                )
                conditioned_parts.append(x.cpu().numpy().astype(np.float32))
                remaining -= b
    conditioned_df = preprocessor.inverse_transform(np.concatenate(conditioned_parts, axis=0))
    requested_series = pd.Series(requested_labels[: len(conditioned_df)])
    return condition_satisfaction_rate(conditioned_df, requested_series, target_col)


# ------------------------------------------------------------------ #
#  Official TVAE evaluation                                           #
# ------------------------------------------------------------------ #


def evaluate_tvae(
    config: Dict,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    dataset_bundle: Optional[Dict] = None,
) -> Dict:
    """Evaluate an architecture-faithful TVAE model.

    The model generates samples in DataTransformer-encoded space.  We use
    ``DataTransformer.inverse_transform()`` to decode to a DataFrame, then
    compute metrics against the real data (which was preprocessed by our
    ``TabularPreprocessor`` for consistent metric computation).
    """
    from .tvae_official import build_official_tvae

    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"].get("seed", 0))
    set_seed(seed, deterministic=bool(config["project"].get("deterministic", True)))
    device = get_device(config["project"].get("device", "auto"))

    if dataset_bundle is None:
        dataset_bundle = load_dataset(
            config["dataset"],
            seed=resolve_split_seed(config),
            preprocessing_cfg=config.get("preprocessing"),
        )
    real_train_df = dataset_bundle["train_df"]
    real_test_df = dataset_bundle["test_df"]
    x_train = dataset_bundle["x_train"]
    x_test = dataset_bundle["x_test"]

    pre_path = output_dir / "preprocessor.pkl"
    if pre_path.exists():
        preprocessor = TabularPreprocessor.load(pre_path)
    else:
        preprocessor = dataset_bundle["preprocessor"]
        preprocessor.save(pre_path)

    if checkpoint_path is None:
        checkpoint_path = output_dir / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    from .utils import load_checkpoint

    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    transformer = ckpt["transformer"]

    model = build_official_tvae(transformer, config, device=device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    n_rows = resolve_sample_rows_eval(
        config.get("train"),
        train_rows=len(real_train_df),
        fallback_rows=len(real_train_df),
    )

    # Sample in batches
    batch_size = int(config["train"].get("batch_size", 500))
    all_encoded = []
    remaining = n_rows
    with torch.no_grad():
        while remaining > 0:
            b = min(batch_size, remaining)
            encoded = model.sample(b, device=device)
            all_encoded.append(encoded.cpu().numpy())
            remaining -= b

    fake_encoded = np.concatenate(all_encoded, axis=0)[:n_rows]

    # Inverse-transform through DataTransformer to get DataFrame
    sigmas = model.decoder.sigma.detach().cpu().numpy()
    synth_df = transformer.inverse_transform(fake_encoded, sigmas)

    if config.get("eval", {}).get("save_samples", True):
        synth_df.to_csv(output_dir / "samples.csv", index=False)

    # Re-encode through our preprocessor for metric computation
    x_fake_reenc = preprocessor.transform(synth_df)
    metrics = compute_all_metrics(
        real_train_df=real_train_df,
        real_test_df=real_test_df,
        synth_df=synth_df,
        real_train_x=x_train,
        real_test_x=x_test,
        synth_x=x_fake_reenc,
        preprocessor=preprocessor,
        target_col=dataset_bundle.get("target_col"),
        task_type=dataset_bundle.get("task_type"),
        eval_cfg=config.get("eval", {}),
        corr_on_all_dims=bool(config["eval"].get("corr_on_all_dims", False)),
        compute_sdmetrics=bool(config["eval"].get("compute_sdmetrics", False)),
    )
    metrics.update(_efficiency_from_train_log(output_dir / "train_log.csv"))
    if "extra" in ckpt and isinstance(ckpt["extra"], dict):
        for k in ["model_params"]:
            if k in ckpt["extra"]:
                metrics[k] = ckpt["extra"][k]

    dump_json(metrics, output_dir / "eval_metrics.json")
    return metrics


def evaluate_fg(
    config: Dict,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    dataset_bundle: Optional[Dict] = None,
    use_ema: bool = True,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["project"].get("seed", 0))
    set_seed(seed, deterministic=bool(config["project"].get("deterministic", True)))
    device = get_device(config["project"].get("device", "auto"))

    if dataset_bundle is None:
        dataset_bundle = load_dataset(
            config["dataset"],
            seed=resolve_split_seed(config),
            preprocessing_cfg=config.get("preprocessing"),
        )
    real_train_df = dataset_bundle["train_df"]
    real_test_df = dataset_bundle["test_df"]
    x_train = dataset_bundle["x_train"]
    x_test = dataset_bundle["x_test"]

    pre_path = output_dir / "preprocessor.pkl"
    if pre_path.exists():
        preprocessor = TabularPreprocessor.load(pre_path)
    else:
        preprocessor = dataset_bundle["preprocessor"]
        preprocessor.save(pre_path)
    meta = preprocessor.metadata
    assert meta is not None

    if checkpoint_path is None:
        checkpoint_path = output_dir / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    generator, ckpt = _load_generator(
        config, preprocessor, checkpoint_path, device=device, use_ema=use_ema
    )
    n_rows = resolve_sample_rows_eval(
        config.get("train"),
        train_rows=len(real_train_df),
        fallback_rows=len(real_train_df),
    )
    condition_sampler = _build_eval_condition_sampler(
        encoded_train=x_train,
        preprocessor=preprocessor,
        conditioning_cfg=config.get("conditioning", {}),
        seed=seed + 17,
        target_col=dataset_bundle.get("target_col"),
    )
    sample_cfg = config.get("sampling", {})
    sample_tau = float(
        sample_cfg.get(
            "sample_tau",
            config["eval"].get("sample_tau", max(0.5, float(config["gumbel"].get("tau_end", 0.2)))),
        )
    )
    x_fake = sample_encoded(
        generator,
        n_rows=n_rows,
        batch_size=int(config["train"]["batch_size"]),
        device=device,
        condition_sampler=condition_sampler,
        tau=sample_tau,
        apply_gate_topk=bool(
            sample_cfg.get("apply_gate_topk", config["eval"].get("apply_gate_topk", False))
        ),
    )
    synth_df = preprocessor.inverse_transform(x_fake)
    if config.get("eval", {}).get("save_samples", True):
        synth_df.to_csv(output_dir / "samples.csv", index=False)

    # Export support/strength/gate matrices
    support_info = _export_support_matrix(
        generator,
        output_dir,
        feature_specs=meta.get_feature_specs() if hasattr(meta, "get_feature_specs") else None,
        threshold=float(config.get("model", {}).get("support_threshold_eval", 0.5)),
    )

    # Re-encode synthesized table to keep consistent metric space for corr.
    x_fake_reenc = preprocessor.transform(synth_df)
    metrics = compute_all_metrics(
        real_train_df=real_train_df,
        real_test_df=real_test_df,
        synth_df=synth_df,
        real_train_x=x_train,
        real_test_x=x_test,
        synth_x=x_fake_reenc,
        preprocessor=preprocessor,
        target_col=dataset_bundle.get("target_col"),
        task_type=dataset_bundle.get("task_type"),
        eval_cfg=config.get("eval", {}),
        corr_on_all_dims=bool(config["eval"].get("corr_on_all_dims", False)),
        compute_sdmetrics=bool(config["eval"].get("compute_sdmetrics", False)),
    )
    metrics.update(
        _conditioned_target_satisfaction_metrics(
            config=config,
            generator=generator,
            dataset_bundle=dataset_bundle,
            preprocessor=preprocessor,
            device=device,
            batch_size=int(config["train"]["batch_size"]),
            tau=sample_tau,
            apply_gate_topk=bool(
                sample_cfg.get("apply_gate_topk", config["eval"].get("apply_gate_topk", False))
            ),
            seed=seed,
        )
    )
    metrics.update(_efficiency_from_train_log(output_dir / "train_log.csv"))
    metrics.update(support_info)
    if "extra" in ckpt and isinstance(ckpt["extra"], dict):
        for k in ["generator_params", "discriminator_params", "b_total", "effective_basis_count"]:
            if k in ckpt["extra"]:
                metrics[k] = ckpt["extra"][k]

    dump_json(metrics, output_dir / "eval_metrics.json")
    return metrics


# Legacy entry point retained for archived experiment scripts.
evaluate_fgkan = evaluate_fg


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    from .utils import load_yaml

    args = _parse_args()
    cfg = load_yaml(Path(args.config))
    result = evaluate_fg(
        cfg,
        output_dir=Path(args.output_dir),
        checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
        dataset_bundle=None,
        use_ema=True,
    )
    print(result)
