"""Shared TVAE-family training loop.

Plain TVAE and FG-TVAE share the same DataTransformer space,
TVAE encoder, Gaussian reconstruction semantics, sigma clamp, and optimiser
defaults. FG variants differ only in the decoder head plus FG-specific
regularization.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

from ctgan.data_transformer import DataTransformer

from .ctgan_core import DataTransformerAdapter, ctgan_discrete_columns
from .data import TabularPreprocessor, load_dataset
from .fg_vae import FGVAEModel, build_vae_from_config
from .losses import generator_regularization, vae_loss
from .train import linear_tau as _linear_tau, linear_warmup, resolve_warmup_steps
from .tvae_official import OfficialTVAE, build_official_tvae
from .utils import (
    CSVLogger,
    count_trainable_params,
    ensure_dir,
    get_device,
    maybe_max_cuda_memory,
    resolve_split_seed,
    save_yaml,
    set_seed,
)


def _save_vae_checkpoint(
    path: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    transformer: DataTransformer,
    extra: Dict | None = None,
) -> None:
    ensure_dir(path.parent)
    ckpt = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "transformer": transformer,
        "extra": extra or {},
    }
    torch.save(ckpt, path)


def _prepare_transformer_space(config: Dict, output_dir: Path, seed: int):
    split_seed = resolve_split_seed(config)
    data_bundle = load_dataset(
        config["dataset"],
        seed=split_seed,
        preprocessing_cfg=config.get("preprocessing"),
    )
    train_df = data_bundle["train_df"]
    preprocessor: TabularPreprocessor = data_bundle["preprocessor"]
    preprocessor.save(output_dir / "preprocessor.pkl")

    discrete_columns = ctgan_discrete_columns(preprocessor)
    transformer = DataTransformer()
    transformer.fit(train_df, discrete_columns)
    adapter = DataTransformerAdapter(transformer, discrete_columns)
    adapter.save(output_dir / "vae_preprocessor.pkl")

    train_data = adapter.transform(train_df)
    train_tensor = torch.from_numpy(train_data.astype("float32"))
    return data_bundle, preprocessor, transformer, adapter, train_tensor


def _vae_sigma_param(model: torch.nn.Module) -> torch.nn.Parameter:
    if isinstance(model, OfficialTVAE):
        return model.decoder.sigma
    if isinstance(model, FGVAEModel):
        return model.sigma
    raise TypeError(f"Unsupported VAE model type: {type(model)!r}")


def _train_tvae_family(config: Dict, output_dir: Path, expect_fg: bool) -> Dict:
    ensure_dir(output_dir)
    project_cfg = config["project"]
    train_cfg = config["train"]
    tvae_cfg = config.get("tvae", {})
    reg_cfg = config.get("regularization", {})

    seed = int(project_cfg.get("seed", 0))
    set_seed(seed, deterministic=bool(project_cfg.get("deterministic", True)))
    device = get_device(project_cfg.get("device", "auto"))
    variant = str(config.get("model", {}).get("variant", "tvae")).lower()

    data_bundle, _preprocessor, transformer, adapter, train_tensor_cpu = _prepare_transformer_space(
        config, output_dir, seed
    )

    if expect_fg:
        model = build_vae_from_config(config, adapter, device=device)
    else:
        model = build_official_tvae(transformer, config, device=device)
    is_fg = isinstance(model, FGVAEModel)
    if bool(expect_fg) != bool(is_fg):
        raise ValueError(f"Unexpected model type for variant={variant}: is_fg={is_fg}")

    lr = float(tvae_cfg.get("lr", 1e-3))
    weight_decay = float(tvae_cfg.get("l2scale", 1e-5))
    betas = tuple(float(v) for v in config.get("optim", {}).get("betas", [0.9, 0.999]))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
    )

    batch_size = int(train_cfg.get("batch_size", 500))
    steps = int(tvae_cfg.get("steps", train_cfg.get("steps", 10000)))
    beta_target = float(config.get("vae", {}).get("beta", 1.0))
    loss_factor = float(tvae_cfg.get("loss_factor", 2.0))

    # Beta warmup: pure-AE phase followed by linear ramp to beta_target
    beta_zero_steps = int(config.get("vae", {}).get("beta_zero_steps", 0))
    beta_warmup_steps = resolve_warmup_steps(
        config.get("vae", {}).get("beta_warmup_steps", 0),
        steps,
        default_frac=0.0,
    )

    lambda_smooth = float(reg_cfg.get("lambda_smooth", 0.0))
    lambda_gate_start = float(reg_cfg.get("lambda_gate_start", 0.0))
    lambda_gate_target = float(reg_cfg.get("lambda_gate", 0.0))
    lambda_gate_bin_start = float(reg_cfg.get("lambda_gate_bin_start", 0.0))
    lambda_gate_bin_target = float(reg_cfg.get("lambda_gate_bin", 0.0))
    lambda_decorr = float(reg_cfg.get("lambda_decorr", 0.0))
    lambda_support_sparse_start = float(reg_cfg.get("lambda_support_sparse_start", 0.0))
    lambda_support_sparse_target = float(reg_cfg.get("lambda_support_sparse", 0.0))
    lambda_support_binary_start = float(reg_cfg.get("lambda_support_binary_start", 0.0))
    lambda_support_binary_target = float(reg_cfg.get("lambda_support_binary", 0.0))
    lambda_basis_entropy_start = float(reg_cfg.get("lambda_basis_entropy_start", 0.0))
    lambda_basis_entropy_target = float(reg_cfg.get("lambda_basis_entropy", 0.0))
    gate_warmup_steps = resolve_warmup_steps(
        reg_cfg.get("gate_warmup_steps"), steps, default_frac=0.2
    )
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

    # ---- stats_match (per-feature moment alignment) ------------------
    _lambda_stats_mean = 0.0
    _lambda_stats_std = 0.0
    _real_cont_means: Optional[torch.Tensor] = None
    _real_cont_stds: Optional[torch.Tensor] = None
    if is_fg:
        _lambda_stats_mean = float(reg_cfg.get("stats_match_mean", 0.0))
        _lambda_stats_std = float(reg_cfg.get("stats_match_std", 0.0))
        if _lambda_stats_mean > 0 or _lambda_stats_std > 0:
            _cont_idx = torch.tensor(model.decoder.cont_indices, dtype=torch.long)
            if len(_cont_idx) > 0:
                _real_cont = train_tensor_cpu[:, _cont_idx]
                _real_cont_means = _real_cont.mean(dim=0).to(device)
                _real_cont_stds = _real_cont.std(dim=0).clamp(min=1e-6).to(device)
                del _real_cont

    log_fields = [
        "step",
        "loss",
        "recon_loss",
        "kl_loss",
        "reg_total",
        "reg_smooth",
        "reg_gate",
        "reg_gate_bin",
        "reg_decorr",
        "reg_support_sparse",
        "reg_support_binary",
        "reg_basis_entropy",
        "time",
        "rows_per_sec",
        "max_cuda_mem_mb",
    ]
    logger = CSVLogger(output_dir / "train_log.csv", fieldnames=log_fields)
    save_yaml(config, output_dir / "config.yaml")

    diagnostics_path = output_dir / "train_diagnostics.txt"
    with diagnostics_path.open("w", encoding="utf-8") as f_diag:
        f_diag.write(
            f"dataset={config['dataset'].get('name')} seed={seed} steps={steps} "
            f"batch_size={batch_size} model_variant={variant} trainer=tvae_family "
            f"data_dim={transformer.output_dimensions} embedding_dim={int(tvae_cfg.get('embedding_dim', 128))} "
            f"loss_factor={loss_factor} l2scale={weight_decay} lr={lr} "
            f"preprocessing_family={config.get('preprocessing_family', 'unknown')}\n\n"
        )

    dataset = TensorDataset(train_tensor_cpu)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    loader_iter = iter(loader)

    start_time = time.time()
    total_rows = 0

    pbar = trange(1, steps + 1, desc="vae", ncols=100)
    for step in pbar:
        model.train()
        try:
            (real_cpu,) = next(loader_iter)
        except StopIteration:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
            loader_iter = iter(loader)
            (real_cpu,) = next(loader_iter)
        real = real_cpu.to(device)

        if is_fg:
            out = model(real)
            cont_idx = torch.tensor(model.decoder.cont_indices, device=device, dtype=torch.long)
            cont_target = real[:, cont_idx] if len(model.decoder.cont_indices) > 0 else real[:, :0]
            cat_target_groups = [real[:, group] for group in model.decoder.cat_groups]
            sigma_cont = model.sigma[cont_idx] if len(model.decoder.cont_indices) > 0 else None

            # Beta warmup: zero → linear ramp → target
            if step <= beta_zero_steps:
                beta = 0.0
            elif beta_warmup_steps > 0:
                beta = linear_warmup(
                    step - beta_zero_steps,
                    beta_warmup_steps,
                    0.0,
                    beta_target,
                )
            else:
                beta = beta_target

            total_loss, info = vae_loss(
                cont_raw=out["cont_raw"],
                cont_target=cont_target,
                cat_logits_list=out["cat_logits_list"],
                cat_target_groups=cat_target_groups,
                mu=out["mu"],
                logvar=out["logvar"],
                beta=beta,
                loss_factor=loss_factor,
                sigma=sigma_cont,
            )

            anneal_total = support_tau_anneal_steps if support_tau_anneal_steps > 0 else steps
            support_tau_t = _linear_tau(
                step, anneal_total, tau_start=support_tau_start, tau_end=support_tau_final
            )
            if hasattr(model.decoder, "support_tau"):
                model.decoder.support_tau = support_tau_t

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
            # Smooth / decorr also delayed (binary on/off after delay)
            smooth_eff = (
                (lambda_smooth if getattr(model.decoder, "supports_smoothness", False) else 0.0)
                if step >= reg_delay_steps
                else 0.0
            )
            decorr_eff = lambda_decorr if step >= reg_delay_steps else 0.0

            aux = out["aux"]
            support_probs = aux.get("support_feature")
            reg_total, reg_info = generator_regularization(
                coeff=model.coeff,
                basis_mask=model.basis_mask,
                gate_values=model.gates(),
                u=aux["u"],
                lambda_smooth=smooth_eff,
                lambda_gate=lambda_gate_t,
                lambda_gate_bin=lambda_gate_bin_t,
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

            # stats_match: per-feature moment alignment on continuous reconstruction
            if _real_cont_means is not None:
                fake_cont_means = out["cont_raw"].mean(dim=0)
                fake_cont_stds = out["cont_raw"].std(dim=0).clamp(min=1e-6)
                loss_stats = _lambda_stats_mean * F.mse_loss(
                    fake_cont_means, _real_cont_means
                ) + _lambda_stats_std * F.mse_loss(fake_cont_stds, _real_cont_stds)
                total_loss = total_loss + loss_stats

            recon_loss_value = float(info["recon_total"])
            kl_loss_value = float(info["kl"])
        else:
            out = model(real)
            total_loss = out["loss"]
            reg_info = {
                "reg_total": 0.0,
                "reg_smooth": 0.0,
                "reg_gate": 0.0,
                "reg_gate_bin": 0.0,
                "reg_decorr": 0.0,
                "reg_support_sparse": 0.0,
                "reg_support_binary": 0.0,
                "reg_basis_entropy": 0.0,
            }
            recon_loss_value = float(out["recon_loss"].item())
            kl_loss_value = float(out["kl_loss"].item())

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        _vae_sigma_param(model).data.clamp_(0.01, 1.0)

        total_rows += real.size(0)
        elapsed = max(1e-6, time.time() - start_time)
        rps = total_rows / elapsed
        log_row = {
            "step": step,
            "loss": float(total_loss.item()),
            "recon_loss": recon_loss_value,
            "kl_loss": kl_loss_value,
            "reg_total": float(reg_info.get("reg_total", 0.0)),
            "reg_smooth": float(reg_info.get("reg_smooth", 0.0)),
            "reg_gate": float(reg_info.get("reg_gate", 0.0)),
            "reg_gate_bin": float(reg_info.get("reg_gate_bin", 0.0)),
            "reg_decorr": float(reg_info.get("reg_decorr", 0.0)),
            "reg_support_sparse": float(reg_info.get("reg_support_sparse", 0.0)),
            "reg_support_binary": float(reg_info.get("reg_support_binary", 0.0)),
            "reg_basis_entropy": float(reg_info.get("reg_basis_entropy", 0.0)),
            "time": elapsed,
            "rows_per_sec": rps,
            "max_cuda_mem_mb": maybe_max_cuda_memory(),
        }
        logger.log(log_row)

        if step % int(train_cfg.get("log_every", 200)) == 0 or step == 1:
            pbar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                recon=f"{recon_loss_value:.4f}",
                kl=f"{kl_loss_value:.4f}",
                rps=f"{rps:.0f}",
            )
            with diagnostics_path.open("a", encoding="utf-8") as f_diag:
                f_diag.write(
                    f"step={step}/{steps} loss={total_loss.item():.4f} "
                    f"recon={recon_loss_value:.4f} kl={kl_loss_value:.4f} "
                    f"reg={float(reg_info.get('reg_total', 0.0)):.4f} "
                    f"elapsed={elapsed:.1f}s rows_per_sec={rps:.0f}\n"
                )

        if step % int(train_cfg.get("save_every", 5000)) == 0 and train_cfg.get(
            "save_checkpoint", True
        ):
            _save_vae_checkpoint(
                output_dir / "checkpoint_step.pt",
                step,
                model,
                optimizer,
                transformer,
                extra={"model_params": count_trainable_params(model)},
            )

    final_elapsed = time.time() - start_time
    _save_vae_checkpoint(
        output_dir / "checkpoint.pt",
        steps,
        model,
        optimizer,
        transformer,
        extra={
            "model_params": count_trainable_params(model),
            "train_wall_clock_sec": final_elapsed,
            "rows_per_sec": total_rows / max(1e-6, final_elapsed),
        },
    )
    with diagnostics_path.open("a", encoding="utf-8") as f_diag:
        f_diag.write(
            f"\n[done] steps={steps} elapsed={final_elapsed:.1f}s "
            f"rows_per_sec={total_rows / max(1e-6, final_elapsed):.0f} "
            f"params={count_trainable_params(model)}\n"
        )

    return {
        "checkpoint_path": str(output_dir / "checkpoint.pt"),
        "dataset_bundle": data_bundle,
        "transformer": transformer,
        "train_wall_clock_sec": final_elapsed,
        "rows_per_sec": total_rows / max(1e-6, final_elapsed),
        "max_cuda_mem_mb": maybe_max_cuda_memory(),
    }


def train_tvae(config: Dict, output_dir: Path) -> Dict:
    return _train_tvae_family(config, output_dir, expect_fg=False)


def train_fgvae(config: Dict, output_dir: Path) -> Dict:
    return _train_tvae_family(config, output_dir, expect_fg=True)
