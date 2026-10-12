import argparse
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import trange

from .data import build_condition_sampler, load_dataset
from .losses import (
    d_adv_loss,
    g_adv_loss,
    generator_regularization,
    gradient_penalty,
    r1_penalty,
)
from .model import BaseFGTabGenerator, FGTabDiscriminator, build_models_from_config
from .naming import normalize_variant
from .utils import (
    CSVLogger,
    EMA,
    count_trainable_params,
    ensure_dir,
    get_device,
    maybe_max_cuda_memory,
    resolve_split_seed,
    save_checkpoint,
    save_yaml,
    set_seed,
)


def linear_tau(step: int, total_steps: int, tau_start: float, tau_end: float) -> float:
    if total_steps <= 1:
        return tau_end
    t = min(1.0, step / float(total_steps))
    return float(tau_start + (tau_end - tau_start) * t)


# ------------------------------------------------------------------ #
#  Early stopping helper                                              #
# ------------------------------------------------------------------ #


class EarlyStopping:
    """Step-based early stopping that monitors a validation metric.

    Parameters
    ----------
    patience : int
        Number of consecutive *evaluation rounds* without improvement
        before triggering a stop.
    min_delta : float
        Minimum change to qualify as an improvement.
    mode : str  ``"min"`` | ``"max"``
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "min"):
        self.patience = patience
        self.min_delta = abs(min_delta)
        self.mode = mode
        self.best: Optional[float] = None
        self.best_step: int = 0
        self.wait: int = 0
        self.stopped: bool = False

    def step(self, metric: float, current_step: int) -> bool:
        """Return ``True`` if training should stop."""
        if self.best is None:
            self.best = metric
            self.best_step = current_step
            return False
        improved = (
            metric < self.best - self.min_delta
            if self.mode == "min"
            else metric > self.best + self.min_delta
        )
        if improved:
            self.best = metric
            self.best_step = current_step
            self.wait = 0
        else:
            self.wait += 1
        if self.wait >= self.patience:
            self.stopped = True
            return True
        return False


def linear_warmup(step: int, warmup_steps: int, start_value: float, end_value: float) -> float:
    if warmup_steps <= 0:
        return float(end_value)
    ratio = min(1.0, step / float(warmup_steps))
    return float(start_value + ratio * (end_value - start_value))


def resolve_warmup_steps(raw_value, total_steps: int, default_frac: float) -> int:
    auto_steps = int(total_steps * default_frac)
    if raw_value is None:
        return auto_steps
    if isinstance(raw_value, str):
        value = raw_value.strip().lower()
        if value in {"", "auto", "none", "null"}:
            return auto_steps
        if value.endswith("%"):
            try:
                frac = float(value[:-1]) / 100.0
            except ValueError as exc:
                raise ValueError(f"Invalid warmup percentage: {raw_value!r}") from exc
            return max(0, int(total_steps * frac))
    return max(0, int(raw_value))


def _continuous_batch_stats(batch_x: torch.Tensor, preprocessor) -> Dict[str, Dict[str, float]]:
    decoded = preprocessor.inverse_transform(batch_x.detach().cpu().numpy())
    cols = getattr(preprocessor, "original_continuous_cols", None) or list(decoded.columns)
    stats: Dict[str, Dict[str, float]] = {}
    for col in cols:
        if col not in decoded.columns:
            continue
        original = pd.to_numeric(decoded[col], errors="coerce").fillna(0.0).to_numpy(np.float32)
        original_t = torch.from_numpy(original)
        stats[col] = {
            "mean": float(original_t.mean().item()),
            "std": float(original_t.std(unbiased=False).item()),
            "zero_rate": float((original_t.abs() < 1e-8).float().mean().item()),
        }
    return stats


def _categorical_distribution(batch_x: torch.Tensor, meta, column_name: str) -> Dict[str, float]:
    if column_name not in meta.categorical_cols:
        return {}
    group_idx = meta.categorical_cols.index(column_name)
    indices = meta.cat_groups[group_idx]
    values = meta.categorical_values[column_name]
    picked = torch.argmax(batch_x[:, indices], dim=1)
    dist = {}
    for cls_idx, cls_name in enumerate(values):
        dist[str(cls_name)] = float((picked == cls_idx).float().mean().item())
    return dist


def _format_distribution(dist: Dict[str, float], limit: int = 8) -> str:
    items = list(dist.items())[:limit]
    return ", ".join(f"{k}={v:.3f}" for k, v in items)


def _gate_stats(gates: torch.Tensor) -> Dict[str, float]:
    return {
        "gate_mean": float(gates.mean().item()),
        "gate_std": float(gates.std(unbiased=False).item()),
        "gate_min": float(gates.min().item()),
        "gate_max": float(gates.max().item()),
        "gate_frac_lt_01": float((gates < 0.1).float().mean().item()),
        "gate_frac_gt_09": float((gates > 0.9).float().mean().item()),
    }


def _basis_coverage_stats(aux: Dict[str, torch.Tensor]) -> Dict[str, float]:
    u = aux["u"].detach()
    u_pre = aux.get("u_pre", u).detach()
    basis_vals = aux["basis_vals"].detach()
    return {
        "u_pre_abs_max": float(u_pre.abs().max().item()),
        "u_pre_abs_mean": float(u_pre.abs().mean().item()),
        "u_min": float(u.min().item()),
        "u_max": float(u.max().item()),
        "u_edge_frac": float((u.abs() > 0.98).float().mean().item()),
        "basis_abs_max": float(basis_vals.abs().max().item()),
    }


def _basis_mixture_stats(aux: Dict[str, torch.Tensor]) -> Dict[str, float]:
    basis_weights = aux.get("basis_weights_feature")
    if basis_weights is None:
        return {
            "basis_entropy_mean": 0.0,
            "basis_dominant_share": 0.0,
        }
    weights = basis_weights.detach()
    entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1)
    dominant = weights.max(dim=-1).values
    return {
        "basis_entropy_mean": float(entropy.mean().item()),
        "basis_dominant_share": float(dominant.mean().item()),
    }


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


def build_models(config: Dict, preprocessor, device: torch.device):
    return build_models_from_config(config, preprocessor, device=device)


def build_optimizers(
    config: Dict, generator: BaseFGTabGenerator, discriminator: FGTabDiscriminator
):
    ocfg = config["optim"]
    lr_g = float(ocfg["lr_g"])
    lr_d = float(ocfg["lr_d"])
    lr_coeff = float(ocfg.get("lr_coeff", lr_g))
    betas = tuple(float(v) for v in ocfg.get("betas", [0.5, 0.9]))
    wd = float(ocfg.get("weight_decay", 0.0))

    coeff_param = getattr(generator, "coeff", None)
    coeff_params = (
        [coeff_param]
        if isinstance(coeff_param, torch.nn.Parameter) and coeff_param.requires_grad
        else []
    )
    other_params = []
    for name, p in generator.named_parameters():
        if not p.requires_grad or (coeff_param is not None and p is coeff_param):
            continue
        other_params.append(p)
    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": lr_g})
    if coeff_params:
        param_groups.append({"params": coeff_params, "lr": lr_coeff})
    opt_g = torch.optim.Adam(param_groups, betas=betas, weight_decay=wd)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=betas, weight_decay=wd)
    return opt_g, opt_d


def train_fg(config: Dict, output_dir: Path) -> Dict:
    ensure_dir(output_dir)
    project_cfg = config["project"]
    train_cfg = config["train"]
    reg_cfg = config["regularization"]
    gumbel_cfg = config["gumbel"]
    cond_cfg = config.get("conditioning", {})

    seed = int(project_cfg.get("seed", 0))
    set_seed(seed, deterministic=bool(project_cfg.get("deterministic", True)))
    device = get_device(project_cfg.get("device", "auto"))

    data_bundle = load_dataset(
        config["dataset"],
        seed=resolve_split_seed(config),
        preprocessing_cfg=config.get("preprocessing"),
    )
    x_train = data_bundle["x_train"]
    preprocessor = data_bundle["preprocessor"]
    meta = preprocessor.metadata
    assert meta is not None

    generator, discriminator = build_models(config, preprocessor, device=device)
    opt_g, opt_d = build_optimizers(config, generator, discriminator)

    use_ema = bool(train_cfg.get("ema_enabled", True))
    ema = EMA(generator, decay=float(train_cfg.get("ema_decay", 0.999))) if use_ema else None
    use_amp = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    amp_device_type = "cuda" if device.type == "cuda" else "cpu"
    scaler_g = torch.amp.GradScaler(amp_device_type, enabled=use_amp)
    scaler_d = torch.amp.GradScaler(amp_device_type, enabled=use_amp)

    allocation_enabled = False

    sampler = build_condition_sampler(
        x_train,
        preprocessor,
        conditioning_cfg=cond_cfg,
        seed=seed + 7,
        target_col=data_bundle.get("target_col"),
        mode="train",
    )
    # ---- validation sampler + early stopping -------------------------
    x_test = data_bundle["x_test"]
    val_sampler = build_condition_sampler(
        x_test,
        preprocessor,
        conditioning_cfg=cond_cfg,
        seed=seed + 99,
        target_col=data_bundle.get("target_col"),
        mode="train",
    )
    es_enabled = bool(train_cfg.get("early_stopping", False))
    es_eval_every = int(train_cfg.get("es_eval_every", 500))
    es_patience = int(train_cfg.get("es_patience", 5))
    es_min_delta = float(train_cfg.get("es_min_delta", 0.0))
    es_min_steps = int(train_cfg.get("es_min_steps", 2000))
    es = (
        EarlyStopping(patience=es_patience, min_delta=es_min_delta, mode="min")
        if es_enabled
        else None
    )

    batch_size = int(train_cfg["batch_size"])
    steps = int(train_cfg["steps"])
    diagnostics_every = int(train_cfg.get("diagnostics_every", train_cfg.get("log_every", 100)))
    d_updates_per_g = int(train_cfg.get("d_updates_per_g", 1))
    loss_type = str(train_cfg.get("loss_type", "hinge")).lower()
    reg_type = str(train_cfg.get("reg_type", "none")).lower()
    reg_weight = float(train_cfg.get("reg_weight", 10.0))
    reg_interval = int(train_cfg.get("reg_interval", 16))
    grad_clip_coeff = float(train_cfg.get("grad_clip_coeff", 1.0))
    cond_loss_weight = float(
        cond_cfg.get("cond_loss_weight", train_cfg.get("cond_loss_weight", 1.0))
    )
    cond_loss_type = str(cond_cfg.get("cond_loss_type", "ce"))
    cond_focal_gamma = float(cond_cfg.get("cond_focal_gamma", 2.0))
    tau_start = float(gumbel_cfg.get("tau_start", 1.0))
    tau_end = float(gumbel_cfg.get("tau_end", 0.2))
    z_dim = int(config["model"]["z_dim"])
    gate_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("gate_warmup_steps"), steps, default_frac=0.2
    )
    lambda_gate_start = float(reg_cfg.get("lambda_gate_start", 0.0))
    lambda_gate_target = float(reg_cfg.get("lambda_gate", 1e-3))
    lambda_gate_bin_start = float(reg_cfg.get("lambda_gate_bin_start", 0.0))
    lambda_gate_bin_target = float(reg_cfg.get("lambda_gate_bin", 1e-3))
    support_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("support_warmup_steps"), steps, default_frac=0.2
    )
    basis_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("basis_warmup_steps"), steps, default_frac=0.2
    )
    lambda_support_sparse_start = float(reg_cfg.get("lambda_support_sparse_start", 0.0))
    lambda_support_sparse = float(reg_cfg.get("lambda_support_sparse", 0.0))
    lambda_support_binary_start = float(reg_cfg.get("lambda_support_binary_start", 0.0))
    lambda_support_binary = float(reg_cfg.get("lambda_support_binary", 0.0))
    lambda_basis_entropy_start = float(reg_cfg.get("lambda_basis_entropy_start", 0.0))
    lambda_basis_entropy = float(reg_cfg.get("lambda_basis_entropy", 0.0))
    support_tau_start = float(
        config["model"].get("support_tau_start", config["model"].get("support_tau", 0.5))
    )
    support_tau_final = float(config["model"].get("support_tau_final", support_tau_start))
    support_tau_anneal_steps = int(config["model"].get("support_tau_anneal_steps", 0))
    lambda_var = float(reg_cfg.get("lambda_var", 0.0))
    cont_idx_t = (
        torch.tensor(meta.cont_indices, dtype=torch.long, device=device)
        if meta.cont_indices and lambda_var > 0
        else None
    )
    # Pre-compute global real variance for stable variance matching target
    if cont_idx_t is not None:
        _x_cont = torch.from_numpy(x_train[:, meta.cont_indices].astype(np.float32))
        real_log_var_global = _x_cont.var(dim=0).clamp(min=1e-8).log().to(device)
        del _x_cont
    else:
        real_log_var_global = None
    cond_to_group_local = {}
    for group_idx, cond_group in enumerate(meta.cond_groups):
        for local_class, cond_idx in enumerate(cond_group):
            cond_to_group_local[int(cond_idx)] = (group_idx, local_class)

    log_fields = [
        "step",
        "loss_type",
        "reg_type",
        "lossD",
        "lossG",
        "lossG_adv",
        "lossG_cond",
        "advG",
        "cond_ce",
        "lossG_smooth",
        "lossG_gate",
        "lossG_gate_bin",
        "lossG_decorr",
        "lossG_support_sparse",
        "lossG_support_binary",
        "reg_total",
        "reg_smooth",
        "reg_gate",
        "reg_gate_bin",
        "reg_decorr",
        "reg_support_sparse",
        "reg_support_binary",
        "reg_basis_entropy",
        "lossG_var",
        "lambda_gate_t",
        "lambda_gate_bin_t",
        "lambda_support_sparse_t",
        "lambda_support_binary_t",
        "lambda_basis_entropy_t",
        "gate_mean",
        "gate_std",
        "gate_min",
        "gate_max",
        "gate_frac_lt_01",
        "gate_frac_gt_09",
        "u_pre_abs_max",
        "u_pre_abs_mean",
        "u_min",
        "u_max",
        "u_edge_frac",
        "basis_abs_max",
        "d_real_mean",
        "d_fake_d_mean",
        "d_fake_g_mean",
        "d_penalty",
        "avg_support_prob",
        "avg_strength",
        "active_support_per_feature",
        "basis_entropy_mean",
        "basis_dominant_share",
        "tau",
        "time",
        "rows_per_sec",
        "max_cuda_mem_mb",
    ]
    logger = CSVLogger(output_dir / "train_log.csv", fieldnames=log_fields)
    save_yaml(config, output_dir / "config.yaml")
    preprocessor.save(output_dir / "preprocessor.pkl")
    diagnostics_path = output_dir / "train_diagnostics.txt"
    with diagnostics_path.open("w", encoding="utf-8") as f_diag:
        f_diag.write(
            f"dataset={config['dataset'].get('name')} seed={seed} steps={steps} batch_size={batch_size} "
            f"model_variant={normalize_variant(config['model'].get('variant', 'fg'))} "
            f"tau_start={tau_start} tau_end={tau_end} d_pac={config['model'].get('d_pac', 8)} "
            f"loss_type={loss_type} reg_type={reg_type} reg_interval={reg_interval} "
            f"reg_weight={reg_weight} d_updates_per_g={d_updates_per_g} "
            f"d_spectral_norm={config['model'].get('d_spectral_norm', True)}\n"
        )
        f_diag.write(
            f"target_col={data_bundle.get('target_col')} task_type={data_bundle.get('task_type')} "
            f"continuous_cols={meta.continuous_cols} "
            f"continuous_transform={getattr(preprocessor, 'continuous_transform', 'minmax')} "
            f"continuous_methods={getattr(preprocessor, 'continuous_methods', {})} "
            f"continuous_apply_log1p={getattr(preprocessor, 'continuous_apply_log1p', {})} "
            f"continuous_selection_choice={getattr(preprocessor, 'continuous_selection_choice', {})} "
            f"continuous_selection_scores={getattr(preprocessor, 'continuous_selection_scores', {})} "
            f"zero_split={getattr(preprocessor, 'zero_inflated_split_map', {})} "
            f"redundant_restore={getattr(preprocessor, 'redundant_restore_map', {})} "
            f"trunk_skip={bool(config['model'].get('trunk_skip', True))} "
            f"trunk_skip_init_scale={float(config['model'].get('trunk_skip_init_scale', 0.25))} "
            f"u_pre_layernorm={bool(config['model'].get('u_pre_layernorm', True))} "
            f"u_tanh_scale={float(config['model'].get('u_tanh_scale', 2.0))} "
            f"base_weight_limit={float(config['model'].get('base_weight_limit', 0.5))} "
            f"support_graph=static "
            f"disable_gate={bool(config['model'].get('disable_gate', False))} "
            f"basis_selection_mode={getattr(generator, 'basis_selection_mode', 'n/a')} "
            f"head_type={getattr(generator, 'head_type', 'unknown')} "
            f"mlp_head_hidden={int(getattr(generator, 'mlp_head_hidden', config['model'].get('mlp_head_hidden', 0)))} "
            f"conditioning_enabled={bool(cond_cfg.get('enabled', True))} "
            f"cond_loss_weight={cond_loss_weight} "
            f"cond_loss_type={cond_loss_type} "
            f"cond_focal_gamma={cond_focal_gamma} "
            f"category_sampling={cond_cfg.get('category_sampling', 'empirical')} "
            f"basis_selection_static={not allocation_enabled} "
            f"basis_families={getattr(generator, 'basis_family_names', lambda: tuple())()} "
            f"gate_warmup_steps={gate_warmup_steps} "
            f"support_warmup_steps={support_warmup_steps} "
            f"basis_warmup_steps={basis_warmup_steps}\n\n"
        )

    start_time = time.time()
    total_rows_seen = 0
    last_real_score_mean = 0.0
    last_fake_score_mean = 0.0

    pbar = trange(1, steps + 1, desc="train", ncols=110)
    for step in pbar:
        tau = linear_tau(step, steps, tau_start=tau_start, tau_end=tau_end)
        last_loss_d = 0.0
        last_penalty = 0.0

        for _ in range(d_updates_per_g):
            cond_np, cond_idx = sampler.sample_condition(batch_size)
            real_np = sampler.sample_real(batch_size, cond_idx=cond_idx)

            real = torch.from_numpy(real_np).to(device)
            cond = torch.from_numpy(cond_np).to(device) if cond_np is not None else None
            z = torch.randn(batch_size, z_dim, device=device)

            if reg_type == "r1" and step % reg_interval == 0:
                real.requires_grad_(True)
            else:
                real.requires_grad_(False)

            with torch.no_grad():
                # Use straight-through Gumbel so D sees hard one-hot categories
                # instead of trivially separating soft fake rows from hard real rows.
                fake = generator(z, cond=cond, tau=tau, hard=True, use_gumbel=True)

            with torch.amp.autocast(amp_device_type, enabled=use_amp):
                real_scores = discriminator(real, cond=cond)
                fake_scores = discriminator(fake.detach(), cond=cond)
                d_loss = d_adv_loss(real_scores, fake_scores, loss_type=loss_type)
                d_penalty = torch.zeros((), device=device)

                if reg_type == "r1" and step % reg_interval == 0:
                    d_penalty = 0.5 * reg_weight * r1_penalty(real_scores, real)
                elif reg_type == "gp" and step % reg_interval == 0:
                    gp = gradient_penalty(
                        discriminator, real_x=real.detach(), fake_x=fake.detach(), cond=cond
                    )
                    d_penalty = reg_weight * gp

                d_total = d_loss + d_penalty
            opt_d.zero_grad(set_to_none=True)
            if use_amp:
                scaler_d.scale(d_total).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
            else:
                d_total.backward()
                opt_d.step()

            last_loss_d = float(d_loss.detach().item())
            last_penalty = float(d_penalty.detach().item())
            last_real_score_mean = float(real_scores.detach().mean().item())
            last_fake_score_mean = float(fake_scores.detach().mean().item())
            total_rows_seen += batch_size

        cond_np, cond_idx = sampler.sample_condition(batch_size)
        cond = torch.from_numpy(cond_np).to(device) if cond_np is not None else None
        z = torch.randn(batch_size, z_dim, device=device)
        lambda_gate_t = linear_warmup(
            step, gate_warmup_steps, lambda_gate_start, lambda_gate_target
        )
        lambda_gate_bin_t = linear_warmup(
            step, gate_warmup_steps, lambda_gate_bin_start, lambda_gate_bin_target
        )
        lambda_support_sparse_t = linear_warmup(
            step, support_warmup_steps, lambda_support_sparse_start, lambda_support_sparse
        )
        lambda_support_binary_t = linear_warmup(
            step, support_warmup_steps, lambda_support_binary_start, lambda_support_binary
        )
        lambda_basis_entropy_t = linear_warmup(
            step, basis_warmup_steps, lambda_basis_entropy_start, lambda_basis_entropy
        )
        with torch.amp.autocast(amp_device_type, enabled=use_amp):
            # Straight-through Gumbel keeps forward samples hard while preserving
            # gradient flow through the soft probabilities.
            fake, aux = generator(
                z, cond=cond, tau=tau, hard=True, return_aux=True, use_gumbel=True
            )
            fake_scores = discriminator(fake, cond=cond)
            adv = g_adv_loss(fake_scores, loss_type=loss_type)
            cond_ce = torch.zeros((), device=device)
            if cond is not None and cond_idx is not None:
                cond_ce = _conditional_cross_entropy(
                    aux["s"],
                    cond_idx,
                    meta,
                    cond_to_group_local,
                    loss_type=cond_loss_type,
                    focal_gamma=cond_focal_gamma,
                )

            gate_values = (
                generator.gates().detach()
                if getattr(generator, "disable_gate", False)
                else generator.gates()
            )
            lambda_smooth_t = (
                float(reg_cfg.get("lambda_smooth", 1e-3))
                if getattr(generator, "supports_smoothness", False)
                else 0.0
            )
            reg_coeff = getattr(generator, "coeff", None)
            reg_basis_mask = getattr(generator, "basis_mask", None)

            # Support tau annealing
            anneal_total = support_tau_anneal_steps if support_tau_anneal_steps > 0 else steps
            support_tau_t = linear_tau(
                step, anneal_total, tau_start=support_tau_start, tau_end=support_tau_final
            )
            if hasattr(generator, "support_tau"):
                generator.support_tau = support_tau_t

            # Get support probs for regularization
            support_probs = aux.get("support_feature")

            reg_total, reg_dict = generator_regularization(
                coeff=reg_coeff,
                basis_mask=reg_basis_mask,
                gate_values=gate_values,
                u=aux["u"],
                lambda_smooth=lambda_smooth_t,
                lambda_gate=0.0 if getattr(generator, "disable_gate", False) else lambda_gate_t,
                lambda_gate_bin=0.0
                if getattr(generator, "disable_gate", False)
                else lambda_gate_bin_t,
                lambda_decorr=float(reg_cfg.get("lambda_decorr", 1e-2)),
                support_probs=support_probs,
                lambda_support_sparse=lambda_support_sparse_t,
                lambda_support_binary=lambda_support_binary_t,
                basis_weights=aux.get("basis_weights_feature"),
                lambda_basis_entropy=lambda_basis_entropy_t,
            )
            g_total = adv + reg_total + cond_loss_weight * cond_ce

            # --- variance matching: penalise log-variance mismatch on continuous columns ---
            var_loss = torch.zeros((), device=device)
            if lambda_var > 0 and cont_idx_t is not None and fake.size(0) > 1:
                fake_cont = fake[:, cont_idx_t]
                var_fake_log = fake_cont.var(dim=0).clamp(min=1e-8).log()
                var_loss = F.mse_loss(var_fake_log, real_log_var_global)
                g_total = g_total + lambda_var * var_loss

        opt_g.zero_grad(set_to_none=True)
        coeff_param = getattr(generator, "coeff", None)
        clip_params = (
            [coeff_param]
            if isinstance(coeff_param, torch.nn.Parameter) and coeff_param.requires_grad
            else []
        )
        if use_amp:
            scaler_g.scale(g_total).backward()
            if grad_clip_coeff > 0 and clip_params:
                scaler_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=grad_clip_coeff)
            scaler_g.step(opt_g)
            scaler_g.update()
        else:
            g_total.backward()
            if grad_clip_coeff > 0 and clip_params:
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=grad_clip_coeff)
            opt_g.step()
        total_rows_seen += batch_size

        if ema is not None:
            ema.update(generator)

        elapsed = max(1e-6, time.time() - start_time)
        rows_per_sec = total_rows_seen / elapsed
        max_mem = maybe_max_cuda_memory()
        gate_vals = generator.gates().detach()
        gate_stats = _gate_stats(gate_vals)
        basis_stats = _basis_coverage_stats(aux)
        basis_mix_stats = _basis_mixture_stats(aux)
        log_row = {
            "step": step,
            "loss_type": loss_type,
            "reg_type": reg_type,
            "lossD": last_loss_d,
            "lossG": float(g_total.detach().item()),
            "lossG_adv": float(adv.detach().item()),
            "lossG_cond": float((cond_loss_weight * cond_ce).detach().item()),
            "advG": float(adv.detach().item()),
            "cond_ce": float(cond_ce.detach().item()),
            "lossG_smooth": reg_dict["lossG_smooth"],
            "lossG_gate": reg_dict["lossG_gate"],
            "lossG_gate_bin": reg_dict["lossG_gate_bin"],
            "lossG_decorr": reg_dict["lossG_decorr"],
            "lossG_support_sparse": reg_dict.get("lossG_support_sparse", 0.0),
            "lossG_support_binary": reg_dict.get("lossG_support_binary", 0.0),
            "reg_total": reg_dict["reg_total"],
            "reg_smooth": reg_dict["reg_smooth"],
            "reg_gate": reg_dict["reg_gate"],
            "reg_gate_bin": reg_dict["reg_gate_bin"],
            "reg_decorr": reg_dict["reg_decorr"],
            "reg_support_sparse": reg_dict.get("reg_support_sparse", 0.0),
            "reg_support_binary": reg_dict.get("reg_support_binary", 0.0),
            "reg_basis_entropy": reg_dict.get("reg_basis_entropy", 0.0),
            "lossG_var": float(var_loss.detach().item())
            if isinstance(var_loss, torch.Tensor)
            else 0.0,
            "lambda_gate_t": lambda_gate_t,
            "lambda_gate_bin_t": lambda_gate_bin_t,
            "lambda_support_sparse_t": lambda_support_sparse_t,
            "lambda_support_binary_t": lambda_support_binary_t,
            "lambda_basis_entropy_t": lambda_basis_entropy_t,
            "gate_mean": gate_stats["gate_mean"],
            "gate_std": gate_stats["gate_std"],
            "gate_min": gate_stats["gate_min"],
            "gate_max": gate_stats["gate_max"],
            "gate_frac_lt_01": gate_stats["gate_frac_lt_01"],
            "gate_frac_gt_09": gate_stats["gate_frac_gt_09"],
            "u_pre_abs_max": basis_stats["u_pre_abs_max"],
            "u_pre_abs_mean": basis_stats["u_pre_abs_mean"],
            "u_min": basis_stats["u_min"],
            "u_max": basis_stats["u_max"],
            "u_edge_frac": basis_stats["u_edge_frac"],
            "basis_abs_max": basis_stats["basis_abs_max"],
            "avg_support_prob": float(support_probs.mean().item())
            if support_probs is not None
            else 0.0,
            "avg_strength": float(torch.sigmoid(generator.strength_logits).mean().item())
            if hasattr(generator, "strength_logits")
            else 0.0,
            "active_support_per_feature": float(
                (support_probs > 0.5).float().sum(dim=-1).mean().item()
            )
            if support_probs is not None
            else 0.0,
            "basis_entropy_mean": basis_mix_stats["basis_entropy_mean"],
            "basis_dominant_share": basis_mix_stats["basis_dominant_share"],
            "d_real_mean": last_real_score_mean,
            "d_fake_d_mean": last_fake_score_mean,
            "d_fake_g_mean": float(fake_scores.detach().mean().item()),
            "d_penalty": last_penalty,
            "tau": tau,
            "time": elapsed,
            "rows_per_sec": rows_per_sec,
            "max_cuda_mem_mb": max_mem,
        }
        logger.log(log_row)

        if diagnostics_every > 0 and (step % diagnostics_every == 0 or step == 1 or step == steps):
            real_probe_np = sampler.sample_real(batch_size, cond_idx=cond_idx)
            real_probe = torch.from_numpy(real_probe_np).to(device)
            real_cont_stats = _continuous_batch_stats(real_probe, preprocessor)
            fake_cont_stats = _continuous_batch_stats(fake.detach(), preprocessor)
            basis_entropy_mean = basis_mix_stats["basis_entropy_mean"]
            basis_dominant_share = basis_mix_stats["basis_dominant_share"]
            target_col = data_bundle.get("target_col")
            fake_target_dist = {}
            real_target_dist = {}
            if target_col is not None and target_col in meta.categorical_cols:
                fake_target_dist = _categorical_distribution(fake.detach(), meta, target_col)
                real_target_dist = _categorical_distribution(real_probe, meta, target_col)

            with diagnostics_path.open("a", encoding="utf-8") as f_diag:
                f_diag.write(
                    f"step={step}/{steps} tau={tau:.4f} elapsed={elapsed:.2f}s "
                    f"lossD={last_loss_d:.4f} lossG={float(g_total.detach().item()):.4f} "
                    f"advG={float(adv.detach().item()):.4f} cond_ce={float(cond_ce.detach().item()):.4f} "
                    f"smooth={reg_dict['lossG_smooth']:.6f} gate={reg_dict['lossG_gate']:.6f} "
                    f"gate_bin={reg_dict['lossG_gate_bin']:.6f} decorr={reg_dict['lossG_decorr']:.6f}\n"
                )
                f_diag.write(
                    f"  D(real)={last_real_score_mean:.4f} D(fake_d)={last_fake_score_mean:.4f} "
                    f"D(fake_g)={float(fake_scores.detach().mean().item()):.4f} "
                    f"gate_mean={gate_stats['gate_mean']:.4f} gate_std={gate_stats['gate_std']:.4f} "
                    f"gate_min={gate_stats['gate_min']:.4f} gate_max={gate_stats['gate_max']:.4f} "
                    f"gate<0.1={gate_stats['gate_frac_lt_01']:.4f} gate>0.9={gate_stats['gate_frac_gt_09']:.4f} "
                    f"top4_mean={float(torch.topk(gate_vals, k=min(4, gate_vals.size(1)), dim=1).values.mean().item()):.4f} "
                    f"gate_delta_scale="
                    f"{float(getattr(generator, 'gate_delta_scale', torch.tensor(0.0)).detach().item()) if getattr(generator, 'gate_delta_scale', None) is not None else 0.0:.6f} "
                    f"lambda_gate={lambda_gate_t:.6f} lambda_gate_bin={lambda_gate_bin_t:.6f} "
                    f"lambda_support_sparse={lambda_support_sparse_t:.6f} "
                    f"lambda_support_binary={lambda_support_binary_t:.6f} "
                    f"lambda_basis_entropy={lambda_basis_entropy_t:.6f}\n"
                )
                f_diag.write(
                    f"  u_pre|abs|max={basis_stats['u_pre_abs_max']:.4f} "
                    f"u_pre|abs|mean={basis_stats['u_pre_abs_mean']:.4f} "
                    f"u[min,max]=({basis_stats['u_min']:.4f},{basis_stats['u_max']:.4f}) "
                    f"u_edge_frac={basis_stats['u_edge_frac']:.4f} "
                    f"basis_abs_max={basis_stats['basis_abs_max']:.4f}\n"
                )
                f_diag.write(
                    f"  private_alpha={float(generator.private_alpha().detach().item()):.6f} "
                    f"basis_entropy_mean={basis_entropy_mean:.4f} "
                    f"basis_dominant_share={basis_dominant_share:.4f} "
                    f"basis_families={getattr(generator, 'basis_family_names', lambda: tuple())()}\n"
                )
                diag_cont_cols = getattr(
                    preprocessor, "original_continuous_cols", meta.continuous_cols
                )
                for col in diag_cont_cols[: min(6, len(diag_cont_cols))]:
                    r_stats = real_cont_stats[col]
                    f_stats = fake_cont_stats[col]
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
                lossD=f"{last_loss_d:.3f}",
                lossG=f"{float(g_total.detach().item()):.3f}",
                tau=f"{tau:.2f}",
                rps=f"{rows_per_sec:.1f}",
            )

        # ---- early stopping (validation) -----------------------------
        if es is not None and step >= es_min_steps and step % es_eval_every == 0:
            generator.eval()
            discriminator.eval()
            val_bs = min(batch_size, len(x_test))
            with torch.no_grad():
                v_cond_np, v_cond_idx = val_sampler.sample_condition(val_bs)
                v_real_np = val_sampler.sample_real(val_bs, cond_idx=v_cond_idx)
                v_real = torch.from_numpy(v_real_np).to(device)
                v_cond = torch.from_numpy(v_cond_np).to(device) if v_cond_np is not None else None
                v_z = torch.randn(val_bs, z_dim, device=device)
                v_fake = generator(v_z, cond=v_cond, tau=tau, hard=True, use_gumbel=False)
                v_real_scores = discriminator(v_real, cond=v_cond)
                v_fake_scores = discriminator(v_fake, cond=v_cond)
                val_d_loss = float(
                    d_adv_loss(v_real_scores, v_fake_scores, loss_type=loss_type).item()
                )
            generator.train()
            discriminator.train()
            if es.step(val_d_loss, step):
                with diagnostics_path.open("a", encoding="utf-8") as f_diag:
                    f_diag.write(
                        f"\n[early_stop] step={step} val_d_loss={val_d_loss:.6f} "
                        f"best={es.best:.6f}@step={es.best_step} patience={es_patience}\n"
                    )
                pbar.close()
                break

        if step % int(train_cfg.get("save_every", 2000)) == 0 and train_cfg.get(
            "save_checkpoint", True
        ):
            save_checkpoint(
                path=output_dir / "checkpoint_step.pt",
                step=step,
                generator=generator,
                discriminator=discriminator,
                opt_g=opt_g,
                opt_d=opt_d,
                ema=ema,
                extra={
                    "config_model": config["model"],
                    "meta": meta.to_dict(),
                    "train_wall_clock_sec": elapsed,
                    "effective_basis_count": int(
                        getattr(generator, "basis_mask").detach().sum().item()
                    )
                    if getattr(generator, "basis_mask", None) is not None
                    else 0,
                },
            )

    final_elapsed = time.time() - start_time
    save_checkpoint(
        path=output_dir / "checkpoint.pt",
        step=steps,
        generator=generator,
        discriminator=discriminator,
        opt_g=opt_g,
        opt_d=opt_d,
        ema=ema,
        extra={
            "config_model": config["model"],
            "meta": meta.to_dict(),
            "train_wall_clock_sec": final_elapsed,
            "rows_per_sec": total_rows_seen / max(1e-6, final_elapsed),
            "generator_params": count_trainable_params(generator),
            "discriminator_params": count_trainable_params(discriminator),
            "effective_basis_count": int(getattr(generator, "basis_mask").detach().sum().item())
            if getattr(generator, "basis_mask", None) is not None
            else 0,
        },
    )
    logger.close()

    return {
        "output_dir": str(output_dir),
        "checkpoint_path": str(output_dir / "checkpoint.pt"),
        "train_wall_clock_sec": final_elapsed,
        "rows_per_sec": total_rows_seen / max(1e-6, final_elapsed),
        "max_cuda_mem_mb": maybe_max_cuda_memory(),
        "dataset_bundle": data_bundle,
    }


# Legacy entry point retained for archived experiment scripts.
train_fgkan = train_fg


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    from .utils import load_yaml

    args = _parse_args()
    cfg = load_yaml(Path(args.config))
    out = train_fg(cfg, output_dir=Path(args.output_dir))
    print(out)
