"""CTGAN-aligned training loop  (native implementation).

Provides a single training pipeline that uses CTGAN's own data-processing
components (``DataTransformer``, ``DataSampler``, ``Discriminator``) while
allowing the **generator** to be swapped:

* ``ctgan``        → original CTGAN residual-MLP generator
* ``fg_ctgan``     → FG structured generator (same I/O contract)

Both variants share data encoding, conditional sampling, discriminator,
and the base CTGAN training and sampling machinery.  FG-specific penalties
and optional optimization controls are configured explicitly.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import optim

from .ctgan_core import (
    CTGANDiscriminator,
    CTGANGenerator,
    DataSampler,
    DataTransformer,
    TabularCTGANTransformer,
    apply_activate,
    cond_loss,
    ctgan_discrete_columns,
)
from .ctgan_fg import FGCTGANGenerator
from .data import load_dataset
from .eval import _export_support_matrix
from .losses import generator_regularization
from .metrics import compute_all_metrics
from .naming import normalize_model_name, normalize_variant
from .train import linear_warmup, resolve_warmup_steps
from .utils import dump_json, resolve_sample_rows_eval, resolve_split_seed, set_seed

from baselines.progress_utils import (
    append_train_diagnostics,
    create_train_diagnostics,
)


# ------------------------------------------------------------------ #
#  Explicit device / update-budget handling                           #
# ------------------------------------------------------------------ #


def _resolve_configured_device(cfg: Dict) -> torch.device:
    """Resolve ``project.device`` without silently downgrading explicit CUDA.

    ``auto`` preserves the historical behaviour.  An explicit CUDA request is
    an explicit device requirement, so an unavailable
    backend or invalid device index raises before data loading/training.
    """
    requested = str(cfg.get("project", {}).get("device", "auto")).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid project.device {requested!r}") from exc

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"project.device={requested!r} requested CUDA, but CUDA is unavailable"
            )
        index = device.index if device.index is not None else torch.cuda.current_device()
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise RuntimeError(
                f"project.device={requested!r} requested CUDA index {index}, "
                f"but only {count} device(s) are visible"
            )
    return device


def _resolve_ctgan_update_budget(
    ctgan_cfg: Dict,
    *,
    steps_per_epoch: int,
    configured_epochs: int,
) -> Tuple[int, int]:
    """Return ``(epochs_to_enter, exact_generator_updates)``.

    Existing callers that only specify epochs retain epoch-based behaviour.
    Set ``ctgan.target_steps`` to cap the final partial
    epoch exactly rather than approximating steps through an epoch conversion.
    """
    steps_per_epoch = int(steps_per_epoch)
    configured_epochs = int(configured_epochs)
    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive")
    if configured_epochs <= 0:
        raise ValueError("CTGAN epochs must be positive")

    raw_target = ctgan_cfg.get("target_steps")
    if raw_target is None:
        return configured_epochs, configured_epochs * steps_per_epoch

    target_steps = int(raw_target)
    if target_steps <= 0:
        raise ValueError(f"ctgan.target_steps must be positive, got {target_steps}")
    epochs = max(1, (target_steps + steps_per_epoch - 1) // steps_per_epoch)
    return epochs, target_steps


# ------------------------------------------------------------------ #
#  EMA (Exponential Moving Average) for generator parameters          #
# ------------------------------------------------------------------ #


class _GeneratorEMA:
    """Lightweight EMA tracker for generator parameters."""

    def __init__(self, generator: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {name: param.data.clone() for name, param in generator.named_parameters()}

    @torch.no_grad()
    def update(self, generator: torch.nn.Module):
        for name, param in generator.named_parameters():
            self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return {"shadow": {k: v.clone() for k, v in self.shadow.items()}, "decay": self.decay}


# ------------------------------------------------------------------ #
#  Feature Matching helper                                            #
# ------------------------------------------------------------------ #


def _extract_disc_features(discriminator, x: torch.Tensor) -> torch.Tensor:
    """Extract penultimate-layer features from CTGAN Discriminator.

    Runs *x* through all discriminator layers **except** the final
    Linear(hidden, 1), returning the last hidden activation.  This
    provides a rich, multi-dimensional representation of the input
    for feature matching (Salimans et al. 2016).
    """
    assert x.size(0) % discriminator.pac == 0
    x = x.view(-1, discriminator.pacdim)
    layers = list(discriminator.seq)
    for layer in layers[:-1]:  # all except final Linear → scalar
        x = layer(x)
    return x


# ------------------------------------------------------------------ #
#  Generator factory                                                  #
# ------------------------------------------------------------------ #


def _build_generator(
    variant: str,
    embedding_dim: int,
    cond_dim: int,
    data_dim: int,
    transformer: DataTransformer,
    generator_dim: tuple,
    model_cfg: Dict,
    device: torch.device,
) -> torch.nn.Module:
    """Build the appropriate generator variant."""
    variant = normalize_variant(variant)
    if variant in ("ctgan", "plain"):
        gen = CTGANGenerator(embedding_dim + cond_dim, generator_dim, data_dim)
    elif variant == "fg":
        gen = FGCTGANGenerator(
            embedding_dim=embedding_dim,
            cond_dim=cond_dim,
            data_dim=data_dim,
            transformer=transformer,
            model_cfg=model_cfg,
        )
    else:
        raise ValueError(f"Unknown CTGAN generator variant: {variant}")
    return gen.to(device)


# ------------------------------------------------------------------ #
#  Generator optimizer parameter groups                               #
# ------------------------------------------------------------------ #


def _generator_optimizer_param_groups(
    generator: torch.nn.Module,
    generator_lr: float,
    head_lr_ratio: float = 1.0,
    *,
    structured: bool = False,
) -> Tuple[List[Dict], Dict[str, float]]:
    """Build backward-compatible generator/head Adam parameter groups.

    ``FGCTGANGenerator`` contains an upstream factor extractor and a
    structured decoder head in one module.  ``head_lr_ratio`` controls the
    learning rate of the structured head independently of the factor trunk.
    Parameters under ``decoder.trunk*`` and ``cond_to_u`` remain on the base
    generator rate; the remaining ``decoder.*`` parameters form the structured
    head group.  Bypass and other generator-side parameters also remain on the
    base rate.

    When ``structured`` is false or ``head_lr_ratio == 1``, a single parameter
    group is returned.  This preserves the pre-existing optimizer behaviour
    when the new configuration key is omitted.
    """
    generator_lr = float(generator_lr)
    head_lr_ratio = float(head_lr_ratio)
    if generator_lr <= 0:
        raise ValueError(f"generator_lr must be positive, got {generator_lr}")
    if head_lr_ratio <= 0:
        raise ValueError(f"head_lr_ratio must be positive, got {head_lr_ratio}")

    named_parameters = [
        (name, parameter)
        for name, parameter in generator.named_parameters()
        if parameter.requires_grad
    ]
    all_parameters = [parameter for _, parameter in named_parameters]
    structured_head_lr = generator_lr * head_lr_ratio
    provenance = {
        "generator_lr": generator_lr,
        "structured_head_lr": structured_head_lr if structured else generator_lr,
        "head_lr_ratio": head_lr_ratio if structured else 1.0,
    }

    if not structured or head_lr_ratio == 1.0:
        return [
            {
                "params": all_parameters,
                "lr": generator_lr,
                "group_name": "generator_all",
            }
        ], provenance

    def _is_structured_head(name: str) -> bool:
        if not name.startswith("decoder."):
            return False
        if name.startswith("decoder.trunk."):
            return False
        if name.startswith("decoder.trunk_skip."):
            return False
        if name == "decoder.trunk_skip_scale":
            return False
        if name.startswith("decoder.u_pre_norm."):
            return False
        return True

    base_parameters = []
    head_parameters = []
    for name, parameter in named_parameters:
        if _is_structured_head(name):
            head_parameters.append(parameter)
        else:
            base_parameters.append(parameter)

    if not head_parameters:
        raise ValueError(
            "head_lr_ratio was requested, but no trainable structured-head "
            "parameters matching 'decoder.*' were found"
        )

    groups: List[Dict] = []
    if base_parameters:
        groups.append(
            {
                "params": base_parameters,
                "lr": generator_lr,
                "group_name": "generator_base",
            }
        )
    groups.append(
        {
            "params": head_parameters,
            "lr": structured_head_lr,
            "group_name": "structured_head",
        }
    )
    return groups, provenance


# ------------------------------------------------------------------ #
#  Training                                                           #
# ------------------------------------------------------------------ #


def train_ctgan(cfg: Dict, output_dir: Path) -> Dict:
    """Train a CTGAN or FG-CTGAN model.

    The training loop is a faithful replica of ``ctgan.CTGAN.fit()`` —
    same WGAN loss, same gradient penalty, same conditional sampling —
    with the single exception that the generator may be an FG decoder.

    Returns a dict with ``checkpoint_path``, ``dataset_bundle``, timing
    info, and the fitted transformer / sampler (needed for eval).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Seed ----------------------------------------------------------
    seed = int(cfg.get("project", {}).get("seed", 0))
    deterministic = bool(cfg.get("project", {}).get("deterministic", True))
    set_seed(seed, deterministic=deterministic)

    # --- Device --------------------------------------------------------
    device = _resolve_configured_device(cfg)

    # --- Load dataset --------------------------------------------------
    dataset_bundle = load_dataset(
        cfg["dataset"],
        seed=resolve_split_seed(cfg),
        preprocessing_cfg=cfg.get("preprocessing"),
    )
    train_df: pd.DataFrame = dataset_bundle["train_df"]
    preprocessor = dataset_bundle["preprocessor"]

    # --- CTGAN hyper-parameters ----------------------------------------
    ctgan_cfg = cfg.get("ctgan", {})
    embedding_dim = int(ctgan_cfg.get("embedding_dim", 128))
    generator_dim = tuple(ctgan_cfg.get("generator_dim", [256, 256]))
    discriminator_dim = tuple(ctgan_cfg.get("discriminator_dim", [256, 256]))
    generator_lr = float(ctgan_cfg.get("generator_lr", 2e-4))
    generator_decay = float(ctgan_cfg.get("generator_decay", 1e-6))
    discriminator_lr = float(ctgan_cfg.get("discriminator_lr", 2e-4))
    discriminator_decay = float(ctgan_cfg.get("discriminator_decay", 1e-6))
    discriminator_steps = int(ctgan_cfg.get("discriminator_steps", 1))
    log_frequency = bool(ctgan_cfg.get("log_frequency", True))
    pac = int(ctgan_cfg.get("pac", 10))

    # Batch size: prefer ctgan-level config, fall back to train.batch_size
    batch_size = int(
        ctgan_cfg.get(
            "batch_size",
            cfg.get("baselines", {}).get(
                "sdv_batch_size",
                cfg.get("train", {}).get("batch_size", 500),
            ),
        )
    )
    # CTGAN requires batch_size divisible by pac and even
    batch_size = max(pac, (batch_size // pac) * pac)
    if batch_size % 2 != 0:
        batch_size += pac

    # Epochs: prefer ctgan-level, fall back to baselines.sdv_epochs
    epochs = int(
        ctgan_cfg.get(
            "epochs",
            cfg.get("baselines", {}).get("sdv_epochs", 300),
        )
    )

    # --- Determine generator variant -----------------------------------
    model_name = normalize_model_name(cfg.get("_model_name", "ctgan"))
    if model_name == "fg_ctgan":
        variant = normalize_variant(cfg.get("model", {}).get("variant", "fg"))
    else:
        variant = "ctgan"

    # --- Fit the selected CTGAN-compatible data transformer -------------
    preprocessing_backend = str(ctgan_cfg.get("preprocessing_backend", "ctgan")).lower()
    discrete_columns = ctgan_discrete_columns(preprocessor)
    if preprocessing_backend in {"ctgan", "native", "data_transformer"}:
        transformer = DataTransformer()
    elif preprocessing_backend in {"tabular_quantile", "quantile", "tabular"}:
        transformer = TabularCTGANTransformer(preprocessor)
    else:
        raise ValueError(f"Unknown CTGAN preprocessing_backend: {preprocessing_backend}")
    transformer.fit(train_df, discrete_columns)
    train_data = transformer.transform(train_df)
    print(f"[ctgan] preprocessing_backend={preprocessing_backend}")
    steps_per_epoch = max(len(train_data) // batch_size, 1)
    epochs, total_steps = _resolve_ctgan_update_budget(
        ctgan_cfg,
        steps_per_epoch=steps_per_epoch,
        configured_epochs=epochs,
    )

    # --- Build DataSampler (CTGAN's conditional sampling) ---------------
    data_sampler = DataSampler(train_data, transformer.output_info_list, log_frequency)

    data_dim = transformer.output_dimensions
    cond_dim = data_sampler.dim_cond_vec()

    # --- Build generator ------------------------------------------------
    generator = _build_generator(
        variant=variant,
        embedding_dim=embedding_dim,
        cond_dim=cond_dim,
        data_dim=data_dim,
        transformer=transformer,
        generator_dim=generator_dim,
        model_cfg=cfg.get("model", {}),
        device=device,
    )

    # --- Build discriminator (CTGAN's original) -------------------------
    discriminator = CTGANDiscriminator(data_dim + cond_dim, discriminator_dim, pac=pac).to(device)

    # --- Optimisers (exact CTGAN defaults: Adam, betas=(0.5, 0.9)) -----
    _head_lr_ratio = float(ctgan_cfg.get("head_lr_ratio", 1.0))
    _generator_param_groups, _optimizer_lr_provenance = _generator_optimizer_param_groups(
        generator,
        generator_lr=generator_lr,
        head_lr_ratio=_head_lr_ratio,
        structured=isinstance(generator, FGCTGANGenerator),
    )
    optimizerG = optim.Adam(
        _generator_param_groups,
        lr=generator_lr,
        betas=(0.5, 0.9),
        weight_decay=generator_decay,
    )
    optimizerD = optim.Adam(
        discriminator.parameters(),
        lr=discriminator_lr,
        betas=(0.5, 0.9),
        weight_decay=discriminator_decay,
    )
    if isinstance(generator, FGCTGANGenerator):
        print(
            "[ctgan] generator_lr="
            f"{_optimizer_lr_provenance['generator_lr']:.6g} "
            "structured_head_lr="
            f"{_optimizer_lr_provenance['structured_head_lr']:.6g} "
            "head_lr_ratio="
            f"{_optimizer_lr_provenance['head_lr_ratio']:.6g}"
        )

    # --- LR scheduler (optional cosine decay) ----------------------------
    _lr_cosine = bool(ctgan_cfg.get("lr_cosine_decay", False))
    _lr_min_ratio = float(ctgan_cfg.get("lr_min_ratio", 0.1))
    _schedulerG = None
    _schedulerD = None
    if _lr_cosine:
        import math as _math

        _total_train_steps = total_steps
        _schedulerG = optim.lr_scheduler.LambdaLR(
            optimizerG,
            lr_lambda=lambda step: max(
                _lr_min_ratio,
                0.5 * (1.0 + _math.cos(_math.pi * step / max(_total_train_steps, 1))),
            ),
        )
        _schedulerD = optim.lr_scheduler.LambdaLR(
            optimizerD,
            lr_lambda=lambda step: max(
                _lr_min_ratio,
                0.5 * (1.0 + _math.cos(_math.pi * step / max(_total_train_steps, 1))),
            ),
        )
        print(f"[ctgan] Cosine LR decay enabled: min_ratio={_lr_min_ratio}")

    # --- FG regularization config (only active for fg_ctgan) -----------
    is_fg = isinstance(generator, FGCTGANGenerator)
    reg_cfg = cfg.get("regularization", {})

    # --- EMA + gradient clipping (FG-only structural optimisation) ------
    _ema: Optional[_GeneratorEMA] = None
    _grad_clip: float = 0.0
    _adaptive_aux_cap: float = 0.0
    if is_fg:
        _ema_decay = float(reg_cfg.get("ema_decay", 0.0))
        if _ema_decay > 0:
            _ema = _GeneratorEMA(generator, decay=_ema_decay)
        _grad_clip = float(reg_cfg.get("grad_clip", 0.0))
        _adaptive_aux_cap = float(reg_cfg.get("adaptive_aux_cap", 0.0))
    if is_fg:
        _lambda_smooth = float(reg_cfg.get("lambda_smooth", 0.001))
        _lambda_gate_start = float(reg_cfg.get("lambda_gate_start", 0.0))
        _lambda_gate_target = float(reg_cfg.get("lambda_gate", 0.001))
        _lambda_gate_bin_start = float(reg_cfg.get("lambda_gate_bin_start", 0.0))
        _lambda_gate_bin_target = float(reg_cfg.get("lambda_gate_bin", 0.001))
        _lambda_decorr = float(reg_cfg.get("lambda_decorr", 0.01))
        _lambda_ss_start = float(reg_cfg.get("lambda_support_sparse_start", 0.0))
        _lambda_ss_target = float(reg_cfg.get("lambda_support_sparse", 0.01))
        _lambda_sb_start = float(reg_cfg.get("lambda_support_binary_start", 0.0))
        _lambda_sb_target = float(reg_cfg.get("lambda_support_binary", 0.05))
        _lambda_be_start = float(reg_cfg.get("lambda_basis_entropy_start", 0.0))
        _lambda_be_target = float(reg_cfg.get("lambda_basis_entropy", 0.02))
        _gate_warmup = resolve_warmup_steps(reg_cfg.get("gate_warmup_steps"), total_steps, 0.2)
        _support_warmup = resolve_warmup_steps(
            reg_cfg.get("support_warmup_steps"), total_steps, 0.2
        )
        _basis_warmup = resolve_warmup_steps(reg_cfg.get("basis_warmup_steps"), total_steps, 0.2)
        # Curriculum learning: delay ALL interpretability regularization
        _reg_delay_frac = float(reg_cfg.get("reg_delay_frac", 0.0))
        _reg_delay_steps = int(total_steps * _reg_delay_frac)
        _lambda_rcm_l2 = float(reg_cfg.get("lambda_rcm_l2", 0.0))
        # Adaptive reg cap: prevent interpretability reg from overwhelming
        # the adversarial loss.  When the ratio reg/adv exceeds this cap,
        # the reg contribution is scaled down proportionally.
        _adaptive_reg_cap = float(reg_cfg.get("adaptive_reg_cap", 0.0))

    # --- Feature-Level Statistics Matching (FG-CTGAN only) -------------
    # Provides per-feature gradient signal to compensate for GAN's global
    # discriminator loss dilution across individual FG heads.
    _lambda_stats_mean = 0.0
    _lambda_stats_std = 0.0
    _stats_bypass_cap: bool = False
    _real_means: Optional[torch.Tensor] = None
    _real_stds: Optional[torch.Tensor] = None
    if is_fg:
        _lambda_stats_mean = float(reg_cfg.get("stats_match_mean", 0.0))
        _lambda_stats_std = float(reg_cfg.get("stats_match_std", 0.0))
        _stats_bypass_cap = bool(reg_cfg.get("stats_match_bypass_cap", False))
        if _lambda_stats_mean > 0 or _lambda_stats_std > 0:
            _real_tensor = torch.from_numpy(train_data.astype("float32"))
            _real_means = _real_tensor.mean(dim=0).to(device)
            _real_stds = _real_tensor.std(dim=0).clamp(min=1e-6).to(device)
            del _real_tensor

    # --- Feature Matching (Salimans et al. 2016, FG-CTGAN only) ---------
    # Matches mean activations of discriminator intermediate layers between
    # real and generated data.  This provides a dense, multi-dimensional
    # gradient signal that compensates for GAN's scalar D output dilution
    # across the FG per-feature factorised heads.
    _lambda_feat_match = 0.0
    if is_fg:
        _lambda_feat_match = float(reg_cfg.get("feature_matching", 0.0))

    # --- Knowledge Distillation (FG-CTGAN only) -------------------------
    # Load a pre-trained "teacher" generator (e.g. plain CTGAN) and add
    # an MSE loss between teacher and student activated outputs.  This
    # gives dense per-dimension gradient signal to each FG head.
    _teacher_gen: Optional[torch.nn.Module] = None
    _lambda_distill: float = 0.0
    _distill_warmup_steps: int = 0
    if is_fg:
        _distill_path = reg_cfg.get("distill_teacher_path", "")
        _lambda_distill = float(reg_cfg.get("distill_lambda", 0.0))
        if _distill_path and _lambda_distill > 0:
            _distill_ckpt = torch.load(
                _distill_path,
                map_location=device,
                weights_only=False,
            )
            _teacher_gen = _build_generator(
                variant=_distill_ckpt["variant"],
                embedding_dim=_distill_ckpt["embedding_dim"],
                cond_dim=_distill_ckpt["cond_dim"],
                data_dim=_distill_ckpt["data_dim"],
                transformer=_distill_ckpt["transformer"],
                generator_dim=_distill_ckpt["generator_dim"],
                model_cfg=_distill_ckpt.get("config", {}).get("model", {}),
                device=device,
            )
            _teacher_gen.load_state_dict(_distill_ckpt["generator_state_dict"])
            # Apply EMA shadow if present
            _t_ema = _distill_ckpt.get("ema")
            if _t_ema is not None:
                for name, param in _teacher_gen.named_parameters():
                    if name in _t_ema["shadow"]:
                        param.data.copy_(_t_ema["shadow"][name].to(device))
            _teacher_gen.eval()
            for p in _teacher_gen.parameters():
                p.requires_grad_(False)
            _distill_warmup_frac = float(reg_cfg.get("distill_warmup_frac", 0.1))
            _distill_warmup_steps = int(total_steps * _distill_warmup_frac)
            print(
                f"[ctgan] Distillation enabled: teacher={_distill_path}  "
                f"lambda={_lambda_distill}  warmup={_distill_warmup_steps} steps"
            )

    # --- Diagnostics header --------------------------------------------
    diagnostics_path = create_train_diagnostics(
        output_dir,
        model_name=model_name,
        dataset_name=str(cfg["dataset"].get("name")),
        seed=seed,
        train_rows=len(train_df),
        n_samples=len(train_df),
        task_type=dataset_bundle.get("task_type"),
        target_col=dataset_bundle.get("target_col"),
        batch_size=batch_size,
        epochs=epochs,
        extra={
            "generator_variant": variant,
            "embedding_dim": embedding_dim,
            "data_dim": data_dim,
            "cond_dim": cond_dim,
            "pac": pac,
            "discriminator_steps": discriminator_steps,
            "log_frequency": log_frequency,
            "preprocessing_backend": preprocessing_backend,
            "target_steps": total_steps,
        },
    )

    # --- Training loop (mirrors ``ctgan.CTGAN.fit`` line-for-line) ------
    mean = torch.zeros(batch_size, embedding_dim, device=device)
    std = mean + 1
    print(
        f"[ctgan] Training {model_name} (variant={variant})  "
        f"epochs={epochs}  steps/epoch={steps_per_epoch}  "
        f"target_steps={total_steps}  batch_size={batch_size}  "
        f"data_dim={data_dim}  cond_dim={cond_dim}"
    )

    fit_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    loss_g_val = 0.0
    loss_d_val = 0.0
    global_step = 0

    for epoch in range(epochs):
        for _step in range(steps_per_epoch):
            if global_step >= total_steps:
                break
            # ---- Discriminator updates --------------------------------
            for _ in range(discriminator_steps):
                fakez = torch.normal(mean=mean, std=std)

                condvec = data_sampler.sample_condvec(batch_size)
                if condvec is None:
                    c1, m1, col, opt = None, None, None, None
                    real = data_sampler.sample_data(train_data, batch_size, col, opt)
                else:
                    c1, m1, col, opt = condvec
                    c1 = torch.from_numpy(c1).to(device)
                    m1 = torch.from_numpy(m1).to(device)
                    fakez = torch.cat([fakez, c1], dim=1)

                    perm = np.arange(batch_size)
                    np.random.shuffle(perm)
                    real = data_sampler.sample_data(train_data, batch_size, col[perm], opt[perm])
                    c2 = c1[perm]

                fake = generator(fakez)
                fakeact = apply_activate(fake, transformer)

                real = torch.from_numpy(real.astype("float32")).to(device)

                if c1 is not None:
                    fake_cat = torch.cat([fakeact, c1], dim=1)
                    real_cat = torch.cat([real, c2], dim=1)
                else:
                    real_cat = real
                    fake_cat = fakeact

                y_fake = discriminator(fake_cat)
                y_real = discriminator(real_cat)

                pen = discriminator.calc_gradient_penalty(real_cat, fake_cat, device, pac)
                loss_d = -(torch.mean(y_real) - torch.mean(y_fake))

                optimizerD.zero_grad(set_to_none=False)
                pen.backward(retain_graph=True)
                loss_d.backward()
                optimizerD.step()

            # ---- Generator update -------------------------------------
            fakez = torch.normal(mean=mean, std=std)
            condvec = data_sampler.sample_condvec(batch_size)

            if condvec is None:
                c1, m1, col, opt = None, None, None, None
            else:
                c1, m1, col, opt = condvec
                c1 = torch.from_numpy(c1).to(device)
                m1 = torch.from_numpy(m1).to(device)
                fakez = torch.cat([fakez, c1], dim=1)

            if is_fg:
                fake, aux = generator.forward_with_aux(fakez)
            else:
                fake = generator(fakez)
            fakeact = apply_activate(fake, transformer)

            if c1 is not None:
                y_fake = discriminator(torch.cat([fakeact, c1], dim=1))
            else:
                y_fake = discriminator(fakeact)

            if condvec is None:
                cross_entropy = 0
            else:
                cross_entropy = cond_loss(fake, c1, m1, transformer)

            loss_g = -torch.mean(y_fake) + cross_entropy
            _adv_ref = loss_g.detach().abs().clamp(min=0.1)  # for FM/SM cap

            # FG regularization
            if is_fg:
                # Curriculum learning: shift warmup past the delay period
                _reg_step = max(0, global_step - _reg_delay_steps)
                _cur_gate = linear_warmup(
                    _reg_step, _gate_warmup, _lambda_gate_start, _lambda_gate_target
                )
                _cur_gate_bin = linear_warmup(
                    _reg_step, _gate_warmup, _lambda_gate_bin_start, _lambda_gate_bin_target
                )
                _cur_ss = linear_warmup(
                    _reg_step, _support_warmup, _lambda_ss_start, _lambda_ss_target
                )
                _cur_sb = linear_warmup(
                    _reg_step, _support_warmup, _lambda_sb_start, _lambda_sb_target
                )
                _cur_be = linear_warmup(
                    _reg_step, _basis_warmup, _lambda_be_start, _lambda_be_target
                )
                # Smooth / decorr also delayed (no ramp — binary on/off after delay)
                _smooth_eff = _lambda_smooth if global_step >= _reg_delay_steps else 0.0
                _decorr_eff = _lambda_decorr if global_step >= _reg_delay_steps else 0.0
                head_aux = aux.get("head_aux", aux)
                reg_loss, _reg_info = generator_regularization(
                    coeff=head_aux.get("coeff"),
                    basis_mask=head_aux.get("basis_mask"),
                    gate_values=aux.get("gates"),
                    u=aux.get("u"),
                    lambda_smooth=_smooth_eff,
                    lambda_gate=_cur_gate,
                    lambda_gate_bin=_cur_gate_bin,
                    lambda_decorr=_decorr_eff,
                    support_probs=aux.get("support_feature"),
                    lambda_support_sparse=_cur_ss,
                    lambda_support_binary=_cur_sb,
                    basis_weights=aux.get("basis_weights_feature"),
                    lambda_basis_entropy=_cur_be,
                )
                _interp_reg = reg_loss
                # RCM L2 penalty: keep residual correction bounded
                if _lambda_rcm_l2 > 0:
                    _rcm_l2 = aux.get("rcm_correction_l2")
                    if _rcm_l2 is not None:
                        _interp_reg = _interp_reg + _lambda_rcm_l2 * _rcm_l2

                # Adaptive reg cap: scale interpretability reg so it never
                # exceeds _adaptive_reg_cap * |adversarial loss|.
                if _adaptive_reg_cap > 0 and _reg_step > 0:
                    _adv_mag = loss_g.detach().abs().clamp(min=0.1)
                    _reg_mag = _interp_reg.detach().abs()
                    if _reg_mag > _adaptive_reg_cap * _adv_mag:
                        _interp_reg = _interp_reg * (_adaptive_reg_cap * _adv_mag / _reg_mag)

                loss_g = loss_g + _interp_reg

            # Feature-Level Statistics Matching + Feature Matching (capped)
            _aux_fmsm = None
            _stats_uncapped = None  # bypass cap path
            if is_fg and _real_means is not None:
                fake_means = fakeact.mean(dim=0)
                fake_stds = fakeact.std(dim=0).clamp(min=1e-6)
                _sm_loss = _lambda_stats_mean * F.mse_loss(
                    fake_means, _real_means
                ) + _lambda_stats_std * F.mse_loss(fake_stds, _real_stds)
                if _stats_bypass_cap:
                    _stats_uncapped = _sm_loss  # added directly, not through cap
                else:
                    _aux_fmsm = _sm_loss

            if is_fg and _lambda_feat_match > 0:
                _fm_real = data_sampler.sample_data(
                    train_data,
                    batch_size,
                    col,
                    opt,
                )
                _fm_real = torch.from_numpy(_fm_real.astype("float32")).to(device)
                if c1 is not None:
                    _fm_fake_in = torch.cat([fakeact, c1], dim=1)
                    _fm_real_in = torch.cat([_fm_real, c1], dim=1)
                else:
                    _fm_fake_in = fakeact
                    _fm_real_in = _fm_real
                with torch.no_grad():
                    _fm_real_feat = _extract_disc_features(
                        discriminator,
                        _fm_real_in,
                    )
                _fm_fake_feat = _extract_disc_features(
                    discriminator,
                    _fm_fake_in,
                )
                _fm_loss = _lambda_feat_match * F.mse_loss(
                    _fm_fake_feat.mean(dim=0),
                    _fm_real_feat.mean(dim=0),
                )
                _aux_fmsm = _fm_loss if _aux_fmsm is None else _aux_fmsm + _fm_loss

            # Adaptive cap: keep FM+SM ≤ adaptive_aux_cap × |adversarial|
            if _aux_fmsm is not None:
                if _adaptive_aux_cap > 0:
                    _fmsm_mag = _aux_fmsm.detach().abs()
                    if _fmsm_mag > _adaptive_aux_cap * _adv_ref:
                        _aux_fmsm = _aux_fmsm * (_adaptive_aux_cap * _adv_ref / _fmsm_mag)
                loss_g = loss_g + _aux_fmsm
            # Add uncapped stats-matching directly (bypass cap path)
            if _stats_uncapped is not None:
                loss_g = loss_g + _stats_uncapped

            # Knowledge distillation: match teacher's activated output
            if _teacher_gen is not None and global_step >= _distill_warmup_steps:
                with torch.no_grad():
                    _teacher_out = _teacher_gen(fakez)
                    _teacher_act = apply_activate(_teacher_out, transformer)
                _distill_loss = _lambda_distill * F.mse_loss(fakeact, _teacher_act)
                # Cap distillation loss relative to adversarial
                if _adaptive_aux_cap > 0:
                    _dl_mag = _distill_loss.detach().abs()
                    if _dl_mag > _adaptive_aux_cap * _adv_ref:
                        _distill_loss = _distill_loss * (_adaptive_aux_cap * _adv_ref / _dl_mag)
                loss_g = loss_g + _distill_loss

            optimizerG.zero_grad(set_to_none=False)
            loss_g.backward()
            if _grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(generator.parameters(), _grad_clip)
            optimizerG.step()
            if _schedulerG is not None:
                _schedulerG.step()
                _schedulerD.step()
            if _ema is not None:
                _ema.update(generator)
            global_step += 1

        # ---- Per-epoch logging ----------------------------------------
        loss_g_val = loss_g.detach().cpu().item()
        loss_d_val = loss_d.detach().cpu().item()
        log_interval = max(1, epochs // 20)
        if epoch % log_interval == 0 or epoch == epochs - 1:
            elapsed = time.time() - fit_start
            print(
                f"[ctgan] epoch {epoch}/{epochs}  "
                f"G={loss_g_val:.4f}  D={loss_d_val:.4f}  "
                f"elapsed={elapsed:.1f}s"
            )
            append_train_diagnostics(
                diagnostics_path,
                f"epoch={epoch} g_loss={loss_g_val:.4f} d_loss={loss_d_val:.4f} "
                f"elapsed={elapsed:.1f}s",
            )

    fit_elapsed = time.time() - fit_start
    max_mem = 0.0
    if device.type == "cuda":
        max_mem = torch.cuda.max_memory_allocated(device) / (1024**2)

    # --- Save checkpoint -----------------------------------------------
    preprocessor.save(output_dir / "preprocessor.pkl")
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "transformer": transformer,
        "data_sampler": data_sampler,
        "config": cfg,
        "variant": variant,
        "embedding_dim": embedding_dim,
        "cond_dim": cond_dim,
        "data_dim": data_dim,
        "generator_dim": generator_dim,
        "discriminator_dim": discriminator_dim,
        "pac": pac,
        "preprocessing_backend": preprocessing_backend,
        "optimizer_lr_provenance": _optimizer_lr_provenance,
        "target_steps": total_steps,
        "actual_steps": global_step,
        "device": str(device),
    }
    if _ema is not None:
        checkpoint["ema"] = _ema.state_dict()
    ckpt_path = output_dir / "checkpoint.pt"
    torch.save(checkpoint, ckpt_path)

    append_train_diagnostics(
        diagnostics_path,
        f"status=success wall_clock={fit_elapsed:.1f}s "
        f"g_loss_final={loss_g_val:.4f} d_loss_final={loss_d_val:.4f} "
        f"target_steps={total_steps} actual_steps={global_step} "
        f"device={device}",
    )
    print(
        f"[ctgan] Training complete — {model_name} (variant={variant})  "
        f"wall_clock={fit_elapsed:.1f}s  checkpoint={ckpt_path}"
    )

    return {
        "checkpoint_path": str(ckpt_path),
        "dataset_bundle": dataset_bundle,
        "train_wall_clock_sec": fit_elapsed,
        "rows_per_sec": len(train_df) / fit_elapsed if fit_elapsed > 0 else 0.0,
        "max_cuda_mem_mb": max_mem,
        "transformer": transformer,
        "data_sampler": data_sampler,
        "optimizer_lr_provenance": _optimizer_lr_provenance,
        "target_steps": total_steps,
        "actual_steps": global_step,
        "device": str(device),
    }


# ------------------------------------------------------------------ #
#  Sampling                                                           #
# ------------------------------------------------------------------ #


def sample_ctgan(
    generator: torch.nn.Module,
    transformer: DataTransformer,
    data_sampler: DataSampler,
    n_samples: int,
    embedding_dim: int,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    """Sample synthetic data from a trained CTGAN / FG-CTGAN generator.

    Uses ``DataSampler.sample_original_condvec`` (original category
    frequencies) for generation — identical to ``CTGAN.sample()``.
    """
    generator.eval()
    steps = n_samples // batch_size + 1
    data = []

    with torch.no_grad():
        for _ in range(steps):
            mean = torch.zeros(batch_size, embedding_dim)
            std = mean + 1
            fakez = torch.normal(mean=mean, std=std).to(device)

            condvec = data_sampler.sample_original_condvec(batch_size)
            if condvec is not None:
                c1 = torch.from_numpy(condvec).to(device)
                fakez = torch.cat([fakez, c1], dim=1)

            fake = generator(fakez)
            fakeact = apply_activate(fake, transformer)
            data.append(fakeact.detach().cpu().numpy())

    data_np = np.concatenate(data, axis=0)[:n_samples]
    return transformer.inverse_transform(data_np)


# ------------------------------------------------------------------ #
#  Evaluation                                                         #
# ------------------------------------------------------------------ #


def evaluate_ctgan(
    cfg: Dict,
    output_dir: Path,
    checkpoint_path: Path,
    dataset_bundle: Dict,
) -> Dict:
    """Evaluate a trained CTGAN / FG-CTGAN model.

    Loads the checkpoint, generates synthetic data through the CTGAN
    pipeline, then computes all metrics using **our** TabularPreprocessor
    (which is used only for evaluation, not training).
    """
    device = _resolve_configured_device(cfg)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    transformer: DataTransformer = checkpoint["transformer"]
    data_sampler: DataSampler = checkpoint["data_sampler"]
    variant: str = checkpoint["variant"]
    embedding_dim: int = checkpoint["embedding_dim"]
    cond_dim: int = checkpoint["cond_dim"]
    data_dim: int = checkpoint["data_dim"]
    generator_dim: tuple = checkpoint["generator_dim"]
    pac: int = checkpoint["pac"]

    # Rebuild generator
    generator = _build_generator(
        variant=variant,
        embedding_dim=embedding_dim,
        cond_dim=cond_dim,
        data_dim=data_dim,
        transformer=transformer,
        generator_dim=generator_dim,
        model_cfg=cfg.get("model", {}),
        device=device,
    )
    generator.load_state_dict(checkpoint["generator_state_dict"])

    # Apply EMA shadow parameters if available
    ema_data = checkpoint.get("ema")
    if ema_data is not None:
        shadow = ema_data["shadow"]
        for name, param in generator.named_parameters():
            if name in shadow:
                param.data.copy_(shadow[name].to(device))

    # Determine sample count
    train_df = dataset_bundle["train_df"]
    n_samples = resolve_sample_rows_eval(
        cfg.get("train"),
        train_rows=len(train_df),
        fallback_rows=len(train_df),
    )

    batch_size = max(
        pac,
        (
            int(
                cfg.get("ctgan", {}).get(
                    "batch_size",
                    cfg.get("baselines", {}).get("sdv_batch_size", 500),
                )
            )
            // pac
        )
        * pac,
    )

    synth_df = sample_ctgan(
        generator=generator,
        transformer=transformer,
        data_sampler=data_sampler,
        n_samples=n_samples,
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        device=device,
    )

    # Save synthetic samples
    if cfg.get("eval", {}).get("save_samples", True):
        synth_df.to_csv(output_dir / "samples.csv", index=False)

    # Compute metrics using our preprocessor (eval-only for CTGAN family)
    preprocessor = dataset_bundle["preprocessor"]
    synth_x = preprocessor.transform(synth_df)

    metrics = compute_all_metrics(
        real_train_df=train_df,
        real_test_df=dataset_bundle["test_df"],
        synth_df=synth_df,
        real_train_x=dataset_bundle["x_train"],
        real_test_x=dataset_bundle["x_test"],
        synth_x=synth_x,
        preprocessor=preprocessor,
        target_col=dataset_bundle.get("target_col"),
        task_type=dataset_bundle.get("task_type"),
        eval_cfg=cfg.get("eval", {}),
        corr_on_all_dims=bool(cfg.get("eval", {}).get("corr_on_all_dims", False)),
        compute_sdmetrics=bool(cfg.get("eval", {}).get("compute_sdmetrics", False)),
    )

    # Export FG diagnostics (support matrix, basis weights, etc.)
    if hasattr(generator, "is_fg") and generator.is_fg:
        fg_info = _export_support_matrix(
            generator.decoder,
            output_dir,
            feature_specs=dataset_bundle.get("feature_specs"),
            threshold=0.5,
        )
        metrics.update(fg_info)

    dump_json(metrics, output_dir / "eval_metrics.json")
    return metrics
