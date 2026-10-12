"""Training loop for FG-TabDDPM and TabDDPM."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tqdm import trange

from .data import build_condition_sampler, load_dataset
from .train import (
    linear_tau as _linear_tau,
    linear_warmup,
    resolve_warmup_steps,
    _continuous_batch_stats,
    _categorical_distribution,
    _format_distribution,
    _gate_stats,
    _basis_coverage_stats,
    _basis_mixture_stats,
)
from .fg_ddpm import FGDDPMModel, build_ddpm_from_config
from .naming import normalize_variant
from .losses import (
    ddpm_denoise_loss,
    generator_regularization,
)
from .utils import (
    CSVLogger,
    EMA,
    count_trainable_params,
    ensure_dir,
    get_device,
    maybe_max_cuda_memory,
    resolve_split_seed,
    save_yaml,
    set_seed,
)


# ------------------------------------------------------------------ #
#  Checkpoint helpers                                                 #
# ------------------------------------------------------------------ #


def _save_ddpm_checkpoint(
    path: Path,
    step: int,
    model: FGDDPMModel,
    optimizer: torch.optim.Optimizer,
    ema: EMA | None,
    extra: Dict | None = None,
    *,
    actual_step: Optional[int] = None,
) -> None:
    ensure_dir(path.parent)
    ckpt = {
        # ``step`` identifies the parameters stored in this checkpoint.
        # ``actual_step`` records how far the loop ran before selection or
        # early stopping.  They differ when checkpoint.pt restores the best
        # validation state.
        "step": int(step),
        "actual_step": int(step if actual_step is None else actual_step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "extra": extra or {},
        "model_type": "fgddpm",
    }
    torch.save(ckpt, path)


def _restore_ddpm_checkpoint(
    path: Path,
    model: FGDDPMModel,
    optimizer: torch.optim.Optimizer,
    ema: EMA | None,
    device: torch.device,
) -> Dict:
    """Restore a DDPM training checkpoint without changing the public API."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    return ckpt


def _restore_best_ddpm_checkpoint_if_available(
    path: Path,
    *,
    best_step: Optional[int],
    actual_step: int,
    model: FGDDPMModel,
    optimizer: torch.optim.Optimizer,
    ema: EMA | None,
    device: torch.device,
) -> tuple[int, bool]:
    """Restore the selected validation state and report its parameter step."""
    if best_step is None or not path.exists():
        return int(actual_step), False
    checkpoint = _restore_ddpm_checkpoint(path, model, optimizer, ema, device)
    selected_step = int(checkpoint["step"])
    if selected_step != int(best_step):
        raise RuntimeError(
            f"Best checkpoint step mismatch: tracker={best_step}, checkpoint={selected_step}"
        )
    return selected_step, True


def _split_train_validation_frame(
    train_df,
    *,
    enabled: bool,
    validation_fraction: float,
    validation_seed: int,
    target_col: Optional[str],
    task_type: Optional[str],
):
    """Create a deterministic early-stopping split strictly from train data.

    When early stopping is disabled, the original training rows are retained
    in full and no validation frame is created.
    """
    if not enabled:
        return (
            train_df.reset_index(drop=True),
            None,
            {
                "validation_source": "disabled",
                "validation_seed": int(validation_seed),
                "validation_fraction": 0.0,
                "fit_train_rows": int(len(train_df)),
                "validation_rows": 0,
                "validation_stratified": False,
            },
        )

    fraction = float(validation_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError(
            "train.es_validation_fraction must be strictly between 0 and 1 "
            "when early stopping is enabled"
        )
    if len(train_df) < 2:
        raise ValueError("At least two training rows are required for early stopping")

    stratify = None
    stratified = False
    if (
        str(task_type or "").lower() in {"classification", "binary", "multi", "multiclass"}
        and target_col
        and target_col in train_df.columns
        and not train_df[target_col].isna().any()
    ):
        counts = train_df[target_col].value_counts(dropna=False)
        n_classes = int(len(counts))
        n_val = int(np.ceil(len(train_df) * fraction))
        n_fit = int(len(train_df) - n_val)
        if n_classes > 1 and int(counts.min()) >= 2 and n_val >= n_classes and n_fit >= n_classes:
            stratify = train_df[target_col]
            stratified = True

    fit_df, validation_df = train_test_split(
        train_df,
        test_size=fraction,
        random_state=int(validation_seed),
        shuffle=True,
        stratify=stratify,
    )
    fit_df = fit_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)
    return (
        fit_df,
        validation_df,
        {
            "validation_source": "train_split",
            "validation_seed": int(validation_seed),
            "validation_fraction": fraction,
            "fit_train_rows": int(len(fit_df)),
            "validation_rows": int(len(validation_df)),
            "validation_stratified": bool(stratified),
        },
    )


# ------------------------------------------------------------------ #
#  Main training function                                             #
# ------------------------------------------------------------------ #


def _conditional_cross_entropy(
    logits: torch.Tensor,
    cond_idx,
    meta,
    cond_to_group_local: Dict[int, tuple[int, int]],
    loss_type: str = "ce",
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    def _normalize_loss_name(name: Optional[str], default: str) -> str:
        if name is None:
            return default
        value = str(name).lower().strip()
        if value in {"ce", "cross_entropy"}:
            return "ce"
        if value == "focal":
            return "focal"
        return default

    def _classification_loss(
        group_logits: torch.Tensor, target: torch.Tensor, kind: str, gamma: float
    ) -> torch.Tensor:
        ce = F.cross_entropy(group_logits, target, reduction="none")
        if kind == "focal":
            pt = torch.exp(-ce)
            ce = torch.pow(1.0 - pt, max(0.0, float(gamma))) * ce
        return ce.mean()

    device = logits.device
    base_loss_type = _normalize_loss_name(loss_type, default="ce")
    base_gamma = float(focal_gamma)
    if cond_idx is None:
        return torch.zeros((), device=device)
    if np.isscalar(cond_idx):
        mapped = cond_to_group_local.get(int(cond_idx))
        if mapped is None:
            return torch.zeros((), device=device)
        group_idx, local_class = mapped
        encoded_group = meta.cat_groups[group_idx]
        target = torch.full((logits.size(0),), int(local_class), device=device, dtype=torch.long)
        return _classification_loss(logits[:, encoded_group], target, base_loss_type, base_gamma)

    cond_arr = np.asarray(cond_idx, dtype=np.int64).reshape(-1)
    if cond_arr.size == 0:
        return torch.zeros((), device=device)

    row_groups = np.full(cond_arr.shape[0], -1, dtype=np.int64)
    row_targets = np.full(cond_arr.shape[0], -1, dtype=np.int64)
    for i, cond_value in enumerate(cond_arr):
        mapped = cond_to_group_local.get(int(cond_value))
        if mapped is None:
            continue
        row_groups[i] = int(mapped[0])
        row_targets[i] = int(mapped[1])

    losses = []
    for group_idx, encoded_group in enumerate(meta.cat_groups):
        mask_np = row_groups == group_idx
        if not np.any(mask_np):
            continue
        mask = torch.from_numpy(mask_np).to(device=device, dtype=torch.bool)
        target = torch.from_numpy(row_targets[mask_np]).to(device=device, dtype=torch.long)
        losses.append(
            _classification_loss(logits[mask][:, encoded_group], target, base_loss_type, base_gamma)
        )
    if not losses:
        return torch.zeros((), device=device)
    return torch.stack(losses).mean()


def train_fgddpm(config: Dict, output_dir: Path) -> Dict:
    """Train an FG-TabDDPM or plain TabDDPM model."""
    ensure_dir(output_dir)
    project_cfg = config["project"]
    train_cfg = config["train"]
    reg_cfg = config["regularization"]
    cond_cfg = config.get("conditioning", {})
    ddpm_cfg = config.get("ddpm", {})

    seed = int(project_cfg.get("seed", 0))
    set_seed(seed, deterministic=bool(project_cfg.get("deterministic", True)))
    device = get_device(project_cfg.get("device", "auto"))

    # ---- data --------------------------------------------------------
    split_seed = resolve_split_seed(config)
    data_bundle = load_dataset(
        config["dataset"],
        seed=split_seed,
        preprocessing_cfg=config.get("preprocessing"),
    )
    preprocessor = data_bundle["preprocessor"]  # TabularPreprocessor (for eval metrics)
    full_train_df = data_bundle["train_df"]

    # Main experiments use fixed steps.  If early stopping is explicitly
    # enabled, its validation rows must come only from the training partition;
    # the official test split remains untouched until final evaluation.
    es_enabled = bool(train_cfg.get("early_stopping", False))
    es_eval_every = int(train_cfg.get("es_eval_every", 500))
    es_patience = int(train_cfg.get("es_patience", 5))
    es_min_delta = float(train_cfg.get("es_min_delta", 0.0))
    es_min_steps = int(train_cfg.get("es_min_steps", 2000))
    validation_fraction = float(train_cfg.get("es_validation_fraction", 0.1))
    raw_validation_seed = train_cfg.get("es_validation_seed")
    validation_seed = (
        int(raw_validation_seed)
        if raw_validation_seed is not None
        else split_seed + int(train_cfg.get("es_validation_seed_offset", 1009))
    )
    train_df, validation_df, validation_info = _split_train_validation_frame(
        full_train_df,
        enabled=es_enabled,
        validation_fraction=validation_fraction,
        validation_seed=validation_seed,
        target_col=data_bundle.get("target_col"),
        task_type=data_bundle.get("task_type"),
    )

    # ---- TabDDPM-native preprocessor (paper-faithful encoding) -------
    # TabDDPM and FG-TabDDPM share the same dedicated preprocessor.
    from .tabddpm_preprocessor import TabDDPMPreprocessor

    # Map working column names (post zero-inflated expansion) back to the
    # original column names present in train_df.  E.g. yr_renovated__value
    # → yr_renovated (continuous), yr_renovated__is_zero → dropped (the
    # binary indicator is implicit in the original column's zeros).
    _zi_map = getattr(preprocessor, "zero_inflated_split_map", {})
    _zi_value_to_orig = {m["value_col"]: orig for orig, m in _zi_map.items()}
    _zi_is_zero_cols = {m["is_zero_col"] for m in _zi_map.values()}

    _ddpm_cont = None
    _ddpm_cat = None
    if preprocessor.metadata:
        _ddpm_cont = [
            _zi_value_to_orig[c] if c in _zi_value_to_orig else c
            for c in preprocessor.metadata.continuous_cols
        ]
        _ddpm_cat = [c for c in preprocessor.metadata.categorical_cols if c not in _zi_is_zero_cols]

    ddpm_prep = TabDDPMPreprocessor(
        categorical_cols=_ddpm_cat,
        continuous_cols=_ddpm_cont,
        target_col=data_bundle.get("target_col"),
        seed=seed,
    ).fit(train_df)
    x_train_num, x_train_cat = ddpm_prep.transform_split(train_df)
    x_train = ddpm_prep.pack(x_train_num, x_train_cat)
    x_validation = None
    if validation_df is not None:
        x_val_num, x_val_cat = ddpm_prep.transform_split(validation_df)
        x_validation = ddpm_prep.pack(x_val_num, x_val_cat)
    meta = ddpm_prep.metadata
    assert meta is not None

    # ---- model -------------------------------------------------------
    model = build_ddpm_from_config(config, ddpm_prep, device=device)
    is_fg = model.is_fg  # False for plain TabDDPM denoiser
    conditioning_requested = bool(cond_cfg.get("enabled", False))
    use_conditioning = conditioning_requested and int(getattr(model, "cond_dim", 0)) > 0
    sampler_cfg = dict(cond_cfg)
    sampler_cfg["enabled"] = use_conditioning
    # Excluding the target is the safe default for explicitly conditional
    # paired runs.  Legacy configs can still opt in with an explicit false.
    sampler_cfg.setdefault("exclude_target_from_conditioning", True)

    # Per-dim normalisation for diffusion (critical for mixed one-hot/cont data)
    model.set_data_stats(x_train)

    # ---- optimizer ---------------------------------------------------
    lr = float(ddpm_cfg.get("lr", config["optim"].get("lr_g", 1e-3)))
    # DDPM needs stable momentum — use [0.9, 0.999], NOT the GAN betas [0.5, 0.9]
    betas = tuple(float(v) for v in ddpm_cfg.get("adam_betas", [0.9, 0.999]))
    wd = float(ddpm_cfg.get("weight_decay", config["optim"].get("weight_decay", 0.0)))
    optimizer = torch.optim.AdamW(model.denoiser.parameters(), lr=lr, betas=betas, weight_decay=wd)

    # ---- EMA ---------------------------------------------------------
    use_ema = bool(train_cfg.get("ema_enabled", True))
    ema = EMA(model.denoiser, decay=float(train_cfg.get("ema_decay", 0.999))) if use_ema else None

    # ---- allocation --------------------------------------------------
    allocation_enabled = False

    # ---- condition sampler -------------------------------------------
    sampler = build_condition_sampler(
        x_train,
        ddpm_prep,
        conditioning_cfg=sampler_cfg,
        seed=seed + 7,
        target_col=data_bundle.get("target_col"),
        mode="train",
    )
    # ---- validation sampler + early stopping -------------------------
    val_sampler = None
    if es_enabled:
        if x_validation is None or len(x_validation) == 0:
            raise RuntimeError("Early stopping requires a non-empty train-derived validation split")
        val_sampler = build_condition_sampler(
            x_validation,
            ddpm_prep,
            conditioning_cfg=sampler_cfg,
            seed=validation_seed + 99,
            target_col=data_bundle.get("target_col"),
            mode="train",
        )
    from .train import EarlyStopping

    es = (
        EarlyStopping(patience=es_patience, min_delta=es_min_delta, mode="min")
        if es_enabled
        else None
    )

    # ---- hypers ------------------------------------------------------
    batch_size = int(train_cfg["batch_size"])
    steps = int(ddpm_cfg.get("steps", train_cfg["steps"]))
    grad_clip = float(train_cfg.get("grad_clip_coeff", 1.0))

    # ---- LR schedule (warmup + optional cosine decay) ------------------
    warmup_frac = float(ddpm_cfg.get("lr_warmup_frac", 0.0))
    _lr_warmup_steps = int(steps * warmup_frac)
    _lr_cosine_decay = ddpm_cfg.get("lr_cosine_decay", False)
    _lr_min_ratio = float(ddpm_cfg.get("lr_min_ratio", 0.1))
    import math as _math

    if _lr_warmup_steps > 0 or _lr_cosine_decay:

        def _lr_lambda(current_step: int) -> float:
            if current_step < _lr_warmup_steps:
                return current_step / max(_lr_warmup_steps, 1)
            if _lr_cosine_decay:
                progress = (current_step - _lr_warmup_steps) / max(steps - _lr_warmup_steps, 1)
                return _lr_min_ratio + (1.0 - _lr_min_ratio) * 0.5 * (
                    1.0 + _math.cos(_math.pi * progress)
                )
            return 1.0

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    else:
        lr_scheduler = None

    # Regularization hyperparams
    lambda_smooth = float(reg_cfg.get("lambda_smooth", 1e-3))
    lambda_gate_start = float(reg_cfg.get("lambda_gate_start", 0.0))
    lambda_gate_target = float(reg_cfg.get("lambda_gate", 1e-3))
    lambda_gate_bin_start = float(reg_cfg.get("lambda_gate_bin_start", 0.0))
    lambda_gate_bin_target = float(reg_cfg.get("lambda_gate_bin", 1e-3))
    gate_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("gate_warmup_steps"), steps, default_frac=0.2
    )
    lambda_decorr = float(reg_cfg.get("lambda_decorr", 1e-2))
    lambda_support_sparse_start = float(reg_cfg.get("lambda_support_sparse_start", 0.0))
    lambda_support_sparse_target = float(reg_cfg.get("lambda_support_sparse", 0.0))
    lambda_support_binary_start = float(reg_cfg.get("lambda_support_binary_start", 0.0))
    lambda_support_binary_target = float(reg_cfg.get("lambda_support_binary", 0.0))
    lambda_basis_entropy_start = float(reg_cfg.get("lambda_basis_entropy_start", 0.0))
    lambda_basis_entropy_target = float(reg_cfg.get("lambda_basis_entropy", 0.0))
    support_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("support_warmup_steps"), steps, default_frac=0.2
    )
    basis_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("basis_warmup_steps"), steps, default_frac=0.2
    )
    # Curriculum learning: delay interpretability regularization
    reg_delay_frac = float(reg_cfg.get("reg_delay_frac", 0.0))
    reg_delay_steps = int(steps * reg_delay_frac)
    lambda_rcm_l2 = float(reg_cfg.get("lambda_rcm_l2", 0.0))
    support_tau_start = float(
        config["model"].get("support_tau_start", config["model"].get("support_tau", 0.5))
    )
    support_tau_final = float(config["model"].get("support_tau_final", support_tau_start))
    support_tau_anneal_steps = int(config["model"].get("support_tau_anneal_steps", 0))
    cond_loss_weight = float(
        cond_cfg.get("cond_loss_weight", train_cfg.get("cond_loss_weight", 1.0))
    )
    cond_loss_type = str(cond_cfg.get("cond_loss_type", "ce"))
    cond_focal_gamma = float(cond_cfg.get("cond_focal_gamma", 2.0))

    # ---- stats_match (per-feature moment alignment) ------------------
    _lambda_stats_mean = float(reg_cfg.get("stats_match_mean", 0.0))
    _lambda_stats_std = float(reg_cfg.get("stats_match_std", 0.0))

    # ---- logger ------------------------------------------------------
    # Map cond-space index → (cat_group_idx, local_class).
    # sample_condition() returns indices in cond_groups space, so we must
    # iterate over cond_groups (not cat_groups) to build the lookup.
    cond_to_group_local = {}
    for group_idx, cond_group in enumerate(meta.cond_groups):
        for local_class, cond_idx in enumerate(cond_group):
            cond_to_group_local[int(cond_idx)] = (group_idx, local_class)
    log_fields = [
        "step",
        "loss",
        "mse",
        "cond_ce",
        "reg_smooth",
        "reg_gate",
        "reg_gate_bin",
        "reg_decorr",
        "reg_support_sparse",
        "reg_support_binary",
        "reg_basis_entropy",
        "reg_total",
        "avg_support_prob",
        "avg_strength",
        "active_support_per_feature",
        "time",
        "rows_per_sec",
        "max_cuda_mem_mb",
    ]
    logger = CSVLogger(output_dir / "train_log.csv", fieldnames=log_fields)
    save_yaml(config, output_dir / "config.yaml")
    preprocessor.save(output_dir / "preprocessor.pkl")  # TabularPreprocessor (for eval metrics)
    ddpm_prep.save(output_dir / "ddpm_preprocessor.pkl")  # TabDDPMPreprocessor (for model)

    # ---- diagnostics -------------------------------------------------
    diagnostics_every = int(train_cfg.get("log_every", 100))
    diagnostics_path = output_dir / "train_diagnostics.txt"
    with diagnostics_path.open("w", encoding="utf-8") as f_diag:
        f_diag.write(
            f"dataset={config['dataset'].get('name')} seed={seed} steps={steps} "
            f"batch_size={batch_size} model_variant={normalize_variant(config['model'].get('variant', 'fg'))} "
            f"trainer=ddpm T={int(ddpm_cfg.get('T', 1000))} "
            f"lr={lr} preprocessing_family={config.get('preprocessing_family', 'unknown')}\n"
        )
        f_diag.write(
            f"early_stopping={es_enabled} "
            f"validation_source={validation_info['validation_source']} "
            f"fit_train_rows={validation_info['fit_train_rows']} "
            f"validation_rows={validation_info['validation_rows']} "
            f"validation_seed={validation_info['validation_seed']}\n"
        )
        if is_fg:
            f_diag.write(
                f"target_col={data_bundle.get('target_col')} task_type={data_bundle.get('task_type')} "
                f"continuous_cols={meta.continuous_cols} "
                f"trunk_skip={bool(config['model'].get('trunk_skip', True))} "
                f"conditioning_enabled={use_conditioning} cond_dim={int(getattr(model, 'cond_dim', 0))} "
                f"support_graph=static "
                f"disable_gate={bool(config['model'].get('disable_gate', False))} "
                f"basis_selection_mode={getattr(model.denoiser.decoder, 'basis_selection_mode', 'n/a')} "
                f"head_type={getattr(model.denoiser.decoder, 'head_type', 'unknown')} "
                f"basis_selection_static={not allocation_enabled} "
                f"basis_families={getattr(model.denoiser.decoder, 'basis_family_names', lambda: tuple())()} "
                f"gate_warmup_steps={gate_warmup_steps} "
                f"support_warmup_steps={support_warmup_steps} "
                f"basis_warmup_steps={basis_warmup_steps}\n\n"
            )
        else:
            plain_cfg = config.get("tabddpm", {})
            f_diag.write(
                f"target_col={data_bundle.get('target_col')} task_type={data_bundle.get('task_type')} "
                f"continuous_cols={meta.continuous_cols} "
                f"conditioning_enabled={use_conditioning} cond_dim={int(getattr(model, 'cond_dim', 0))} "
                f"denoiser=plain_mlp hidden_dim={plain_cfg.get('hidden_dim', 256)} "
                f"n_layers={plain_cfg.get('n_layers', 4)} "
                f"dropout={plain_cfg.get('dropout', 0.0)}\n\n"
            )

    # ---- training loop -----------------------------------------------
    start_time = time.time()
    total_rows = 0
    actual_step = 0
    stopped_early = False
    best_checkpoint_path = output_dir / "checkpoint_best.pt"

    pbar = trange(1, steps + 1, desc="ddpm", ncols=100)
    for step in pbar:
        actual_step = int(step)
        model.train()

        # Sample real batch
        if use_conditioning:
            cond_np, cond_idx = sampler.sample_condition(batch_size)
        else:
            cond_np, cond_idx = None, None
        real_np = sampler.sample_real(batch_size, cond_idx=cond_idx)
        x_0 = torch.from_numpy(real_np).to(device)
        cond = torch.from_numpy(cond_np).to(device) if cond_np is not None else None

        # Forward: sample t, add noise, predict noise
        out = model(x_0, cond=cond)

        # Mixed mode: loss already computed by forward()
        if model._mixed_mode:
            total_loss = out["mixed_loss"]
            loss_info = out["mixed_info"]
            aux = out["aux"]
            cond_ce = torch.zeros((), device=device)
        else:
            # Pure Gaussian mode (legacy)
            eps_pred = out["eps_pred"]
            eps = out["eps"]
            aux = out["aux"]
            # x_0_pred in *normalised* space for conditional CE
            x_0_pred_n = model.diffusion.predict_x0_from_eps(out["x_t"], out["t"], eps_pred)
            # Denormalize for conditional CE (which inspects categorical logits)
            x_0_pred = model._denormalize(x_0_pred_n)

            # Denoising loss
            total_loss, loss_info = ddpm_denoise_loss(eps_pred, eps)
            cond_ce = torch.zeros((), device=device)
            if cond is not None and cond_idx is not None:
                # Weight by alpha_bar[t] so that high-noise steps (large t) contribute
                # negligibly: at t≈0, x_0_pred ≈ x_0 → CE is informative;
                # at t≈T, x_0_pred ≈ noise/sqrt_ab → CE gradient is pure noise.
                ab_weight = model.diffusion.alpha_bar[out["t"]].mean().to(device)
                raw_ce = _conditional_cross_entropy(
                    x_0_pred,
                    cond_idx,
                    meta,
                    cond_to_group_local,
                    loss_type=cond_loss_type,
                    focal_gamma=cond_focal_gamma,
                )
                cond_ce = ab_weight * raw_ce
                total_loss = total_loss + cond_loss_weight * cond_ce

        # FG regularization (skipped for plain TabDDPM denoiser)
        if is_fg:
            supports_smooth = getattr(model.denoiser.decoder, "supports_smoothness", False)

            # Support tau annealing
            anneal_total = support_tau_anneal_steps if support_tau_anneal_steps > 0 else steps
            support_tau_t = _linear_tau(
                step, anneal_total, tau_start=support_tau_start, tau_end=support_tau_final
            )
            if hasattr(model.denoiser.decoder, "support_tau"):
                model.denoiser.decoder.support_tau = support_tau_t

            support_probs = aux.get("support_feature")
            # Curriculum learning: shift warmup past the delay period
            reg_step = max(0, step - reg_delay_steps)
            lambda_gate_t = linear_warmup(
                reg_step, gate_warmup_steps, lambda_gate_start, lambda_gate_target
            )
            lambda_gate_bin_t = linear_warmup(
                reg_step, gate_warmup_steps, lambda_gate_bin_start, lambda_gate_bin_target
            )
            lambda_support_sparse_t = linear_warmup(
                reg_step,
                support_warmup_steps,
                lambda_support_sparse_start,
                lambda_support_sparse_target,
            )
            lambda_support_binary_t = linear_warmup(
                reg_step,
                support_warmup_steps,
                lambda_support_binary_start,
                lambda_support_binary_target,
            )
            lambda_basis_entropy_t = linear_warmup(
                reg_step,
                basis_warmup_steps,
                lambda_basis_entropy_start,
                lambda_basis_entropy_target,
            )
            # Smooth / decorr also delayed
            smooth_eff = (
                (lambda_smooth if supports_smooth else 0.0) if step >= reg_delay_steps else 0.0
            )
            decorr_eff = lambda_decorr if step >= reg_delay_steps else 0.0
            reg_total, reg_info = generator_regularization(
                coeff=model.coeff,
                basis_mask=model.basis_mask,
                gate_values=model.gates().detach()
                if getattr(model.denoiser.decoder, "disable_gate", False)
                else model.gates(),
                u=aux["u"],
                lambda_smooth=smooth_eff,
                lambda_gate=0.0
                if getattr(model.denoiser.decoder, "disable_gate", False)
                else lambda_gate_t,
                lambda_gate_bin=0.0
                if getattr(model.denoiser.decoder, "disable_gate", False)
                else lambda_gate_bin_t,
                lambda_decorr=decorr_eff,
                support_probs=support_probs,
                lambda_support_sparse=lambda_support_sparse_t,
                lambda_support_binary=lambda_support_binary_t,
                basis_weights=aux.get("basis_weights_feature"),
                lambda_basis_entropy=lambda_basis_entropy_t,
            )
            total_loss = total_loss + reg_total
            # RCM L2 penalty: keep residual correction bounded
            if lambda_rcm_l2 > 0:
                _rcm_l2 = aux.get("rcm_correction_l2")
                if _rcm_l2 is not None:
                    total_loss = total_loss + lambda_rcm_l2 * _rcm_l2

            # stats_match: per-feature moment alignment on x_0_pred (numerical only)
            if _lambda_stats_mean > 0 or _lambda_stats_std > 0:
                if model._mixed_mode:
                    x0_pred_num = aux.get("_stats_x0_pred")
                    stats_t = aux.get("_stats_t")
                else:
                    n_num = model._num_numerical
                    x0_pred_num = x_0_pred[:, :n_num] if n_num > 0 else None
                    stats_t = out["t"]
                if x0_pred_num is not None and x0_pred_num.shape[1] > 0:
                    n_num_cols = x0_pred_num.shape[1]
                    real_num_means = model._x_mean[:n_num_cols].to(device)
                    real_num_stds = model._x_std[:n_num_cols].clamp(min=1e-6).to(device)
                    fake_num_means = x0_pred_num.mean(dim=0)
                    fake_num_stds = x0_pred_num.std(dim=0).clamp(min=1e-6)
                    ab_weight_stats = model.diffusion.alpha_bar[stats_t].mean().to(device)
                    loss_stats = ab_weight_stats * (
                        _lambda_stats_mean * F.mse_loss(fake_num_means, real_num_means)
                        + _lambda_stats_std * F.mse_loss(fake_num_stds, real_num_stds)
                    )
                    total_loss = total_loss + loss_stats
        else:
            support_probs = None
            lambda_gate_t = 0.0
            lambda_gate_bin_t = 0.0
            reg_total = torch.zeros((), device=device)
            reg_info = {
                "reg_smooth": 0.0,
                "reg_gate": 0.0,
                "reg_gate_bin": 0.0,
                "reg_decorr": 0.0,
                "reg_support_sparse": 0.0,
                "reg_support_binary": 0.0,
                "reg_basis_entropy": 0.0,
                "reg_total": 0.0,
            }

        # Backward
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.denoiser.parameters(), max_norm=grad_clip)
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        total_rows += batch_size

        # EMA
        if ema is not None:
            ema.update(model.denoiser)

        # Logging
        elapsed = max(1e-6, time.time() - start_time)
        rps = total_rows / elapsed
        log_row = {
            "step": step,
            "loss": float(total_loss.detach().item()),
            "mse": loss_info.get("mse", 0.0),
            "cond_ce": float(cond_ce.detach().item()),
            "reg_smooth": reg_info["reg_smooth"],
            "reg_gate": reg_info["reg_gate"],
            "reg_gate_bin": reg_info["reg_gate_bin"],
            "reg_decorr": reg_info["reg_decorr"],
            "reg_support_sparse": reg_info.get("reg_support_sparse", 0.0),
            "reg_support_binary": reg_info.get("reg_support_binary", 0.0),
            "reg_basis_entropy": reg_info.get("reg_basis_entropy", 0.0),
            "reg_total": reg_info["reg_total"],
            "avg_support_prob": float(support_probs.mean().item())
            if support_probs is not None
            else 0.0,
            "avg_strength": float(
                torch.sigmoid(model.denoiser.decoder.strength_logits).mean().item()
            )
            if is_fg and hasattr(model.denoiser.decoder, "strength_logits")
            else 0.0,
            "active_support_per_feature": float(
                (support_probs > 0.5).float().sum(dim=-1).mean().item()
            )
            if support_probs is not None
            else 0.0,
            "time": elapsed,
            "rows_per_sec": rps,
            "max_cuda_mem_mb": maybe_max_cuda_memory(),
        }
        logger.log(log_row)

        # ---- train_diagnostics.txt -----------------------------------
        if diagnostics_every > 0 and (step % diagnostics_every == 0 or step == 1 or step == steps):
            # DDIM sampling for continuous stats (cheap, 20 steps)
            diag_n = min(batch_size, 256)
            diag_cond_idx = cond_idx[:diag_n] if cond_idx is not None else None
            with torch.no_grad():
                model.eval()
                fake = model.sample_ddim(
                    diag_n,
                    device=device,
                    cond=cond[:diag_n] if cond is not None else None,
                    ddim_steps=20,
                )
                model.train()
            real_probe_np = sampler.sample_real(diag_n, cond_idx=diag_cond_idx)
            real_probe = torch.from_numpy(real_probe_np).to(device)
            real_cont_stats = _continuous_batch_stats(real_probe, ddpm_prep)
            fake_cont_stats = _continuous_batch_stats(fake.detach(), ddpm_prep)

            target_col = data_bundle.get("target_col")
            fake_target_dist = {}
            real_target_dist = {}
            if target_col is not None and target_col in meta.categorical_cols:
                fake_target_dist = _categorical_distribution(fake.detach(), meta, target_col)
                real_target_dist = _categorical_distribution(real_probe, meta, target_col)

            with diagnostics_path.open("a", encoding="utf-8") as f_diag:
                f_diag.write(
                    f"step={step}/{steps} elapsed={elapsed:.2f}s "
                    f"loss={float(total_loss.detach().item()):.4f} mse={loss_info.get('mse', 0.0):.4f} "
                    f"cond_ce={float(cond_ce.detach().item()):.4f} "
                    f"multi_vb={loss_info.get('multi_vb', 0.0):.4f} "
                    f"rows_per_sec={rps:.0f}\n"
                )
                if is_fg:
                    gate_vals = model.gates().detach()
                    gate_stats = _gate_stats(gate_vals)
                    basis_stats = _basis_coverage_stats(aux)
                    basis_mix_stats = _basis_mixture_stats(aux)
                    f_diag.write(
                        f"  reg_gate={reg_info['reg_gate']:.6f} reg_gate_bin={reg_info['reg_gate_bin']:.6f} "
                        f"reg_decorr={reg_info['reg_decorr']:.6f} "
                        f"reg_support_sparse={reg_info.get('reg_support_sparse', 0.0):.6f} "
                        f"reg_support_binary={reg_info.get('reg_support_binary', 0.0):.6f}\n"
                    )
                    f_diag.write(
                        f"  gate_mean={gate_stats['gate_mean']:.4f} gate_std={gate_stats['gate_std']:.4f} "
                        f"gate_min={gate_stats['gate_min']:.4f} gate_max={gate_stats['gate_max']:.4f} "
                        f"gate<0.1={gate_stats['gate_frac_lt_01']:.4f} gate>0.9={gate_stats['gate_frac_gt_09']:.4f} "
                        f"top4_mean={float(torch.topk(gate_vals, k=min(4, gate_vals.size(1)), dim=1).values.mean().item()):.4f} "
                        f"lambda_gate={lambda_gate_t:.6f} lambda_gate_bin={lambda_gate_bin_t:.6f}\n"
                    )
                    f_diag.write(
                        f"  u_pre|abs|max={basis_stats['u_pre_abs_max']:.4f} "
                        f"u_pre|abs|mean={basis_stats['u_pre_abs_mean']:.4f} "
                        f"u[min,max]=({basis_stats['u_min']:.4f},{basis_stats['u_max']:.4f}) "
                        f"u_edge_frac={basis_stats['u_edge_frac']:.4f} "
                        f"basis_abs_max={basis_stats['basis_abs_max']:.4f}\n"
                    )
                    f_diag.write(
                        f"  avg_support_prob={float(support_probs.mean().item()) if support_probs is not None else 0.0:.4f} "
                        f"basis_entropy_mean={basis_mix_stats['basis_entropy_mean']:.4f} "
                        f"basis_dominant_share={basis_mix_stats['basis_dominant_share']:.4f} "
                        f"basis_families={getattr(model.denoiser.decoder, 'basis_family_names', lambda: tuple())()}\n"
                    )
                diag_cont_cols = getattr(
                    ddpm_prep, "original_continuous_cols", meta.continuous_cols
                )
                for col in diag_cont_cols[: min(6, len(diag_cont_cols))]:
                    r_stats = real_cont_stats.get(col)
                    f_stats = fake_cont_stats.get(col)
                    if r_stats and f_stats:
                        f_diag.write(
                            f"  cont[{col}] real(mean={r_stats['mean']:.3f}, std={r_stats['std']:.3f}, zero={r_stats['zero_rate']:.3f}) "
                            f"fake(mean={f_stats['mean']:.3f}, std={f_stats['std']:.3f}, zero={f_stats['zero_rate']:.3f})\n"
                        )
                if fake_target_dist:
                    f_diag.write(
                        f"  target_real[{target_col}] {_format_distribution(real_target_dist)}\n"
                    )
                    f_diag.write(
                        f"  target_fake[{target_col}] {_format_distribution(fake_target_dist)}\n"
                    )
                f_diag.write("\n")

        if step % int(train_cfg.get("log_every", 100)) == 0:
            pbar.set_postfix(
                mse=f"{loss_info.get('mse', 0.0):.4f}",
                cond=f"{float(cond_ce.detach().item()):.4f}",
                reg=f"{reg_info['reg_total']:.4f}",
                rps=f"{rps:.0f}",
            )

        # ---- early stopping (validation) -----------------------------
        if es is not None and step >= es_min_steps and step % es_eval_every == 0:
            assert x_validation is not None and val_sampler is not None
            model.eval()
            val_bs = min(batch_size, len(x_validation))
            with torch.no_grad():
                if use_conditioning:
                    v_cond_np, v_cond_idx = val_sampler.sample_condition(val_bs)
                else:
                    v_cond_np, v_cond_idx = None, None
                v_real_np = val_sampler.sample_real(val_bs, cond_idx=v_cond_idx)
                v_x0 = torch.from_numpy(v_real_np).to(device)
                v_cond = torch.from_numpy(v_cond_np).to(device) if v_cond_np is not None else None
                v_out = model(v_x0, cond=v_cond)
                if model._mixed_mode:
                    val_mse = v_out["mixed_info"]["mse"]
                else:
                    _, v_loss_info = ddpm_denoise_loss(v_out["eps_pred"], v_out["eps"])
                    val_mse = v_loss_info["mse"]
            model.train()
            val_mse_value = (
                float(val_mse.detach().item())
                if isinstance(val_mse, torch.Tensor)
                else float(val_mse)
            )
            previous_best = es.best
            should_stop = es.step(val_mse_value, step)
            improved = previous_best is None or es.best_step == step
            if improved:
                _save_ddpm_checkpoint(
                    best_checkpoint_path,
                    step,
                    model,
                    optimizer,
                    ema,
                    extra={
                        "config_model": config["model"],
                        "meta": meta.to_dict(),
                        "selection": "best_validation",
                        "best_validation_mse": float(es.best),
                        **validation_info,
                    },
                    actual_step=step,
                )
            if should_stop:
                stopped_early = True
                with diagnostics_path.open("a", encoding="utf-8") as f_diag:
                    f_diag.write(
                        f"\n[early_stop] step={step} val_mse={val_mse_value:.6f} "
                        f"best={es.best:.6f}@step={es.best_step} patience={es_patience}\n"
                    )
                pbar.close()
                break

        if step % int(train_cfg.get("save_every", 2000)) == 0 and train_cfg.get(
            "save_checkpoint", True
        ):
            _save_ddpm_checkpoint(
                output_dir / "checkpoint_step.pt",
                step,
                model,
                optimizer,
                ema,
                extra={
                    "config_model": config["model"],
                    "meta": meta.to_dict(),
                    **validation_info,
                },
                actual_step=step,
            )

    # ---- model selection + final checkpoint -------------------------
    final_elapsed = time.time() - start_time
    tracked_best_step = int(es.best_step) if es is not None and es.best is not None else None
    selected_step, selected_from_best = _restore_best_ddpm_checkpoint_if_available(
        best_checkpoint_path,
        best_step=tracked_best_step,
        actual_step=actual_step,
        model=model,
        optimizer=optimizer,
        ema=ema,
        device=device,
    )

    _save_ddpm_checkpoint(
        output_dir / "checkpoint.pt",
        selected_step,
        model,
        optimizer,
        ema,
        extra={
            "config_model": config["model"],
            "meta": meta.to_dict(),
            "train_wall_clock_sec": final_elapsed,
            "rows_per_sec": total_rows / max(1e-6, final_elapsed),
            "actual_step": int(actual_step),
            "selected_step": int(selected_step),
            "selected_from_best": bool(selected_from_best),
            "best_step": int(es.best_step) if es is not None and es.best is not None else None,
            "best_validation_mse": float(es.best)
            if es is not None and es.best is not None
            else None,
            "stopped_early": bool(stopped_early),
            **validation_info,
            "model_params": count_trainable_params(model.denoiser),
            "effective_basis_count": (
                int(model.basis_mask.detach().sum().item())
                if is_fg and model.basis_mask is not None
                else 0
            ),
        },
        actual_step=actual_step,
    )
    with diagnostics_path.open("a", encoding="utf-8") as f_diag:
        f_diag.write(
            f"\n[selection] actual_step={actual_step} selected_step={selected_step} "
            f"selected_from_best={selected_from_best} stopped_early={stopped_early}\n"
        )
    logger.close()

    return {
        "output_dir": str(output_dir),
        "checkpoint_path": str(output_dir / "checkpoint.pt"),
        "best_checkpoint_path": str(best_checkpoint_path) if selected_from_best else None,
        "actual_step": int(actual_step),
        "selected_step": int(selected_step),
        "stopped_early": bool(stopped_early),
        "train_wall_clock_sec": final_elapsed,
        "rows_per_sec": total_rows / max(1e-6, final_elapsed),
        "max_cuda_mem_mb": maybe_max_cuda_memory(),
        "dataset_bundle": data_bundle,
    }
