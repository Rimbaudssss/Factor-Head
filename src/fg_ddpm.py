"""FG-TabDDPM: Factorized Denoising Diffusion with FG structured denoiser.

Provides:
* :class:`GaussianDiffusion`   -- Forward diffusion schedule (linear beta).
* :class:`FGDDPMDenoiser`      -- Wraps FG decoder with sinusoidal timestep embedding.
* :class:`FGDDPMModel`         -- Combines diffusion schedule + denoiser for train/sample.
* :func:`build_ddpm_from_config` -- Config-driven builder.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fg_core import FGDecoderBase, build_decoder_from_config
from .naming import normalize_variant

if TYPE_CHECKING:
    import numpy as np


# ------------------------------------------------------------------ #
#  Gaussian diffusion schedule                                        #
# ------------------------------------------------------------------ #


class GaussianDiffusion:
    """Gaussian diffusion with linear or cosine beta schedule.

    Precomputes alpha / sigma tables for *T* timesteps.
    All tensors are 1-D buffers on the same device as the model.
    """

    def __init__(
        self,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "cosine",
        cosine_s: float = 0.008,
    ) -> None:
        self.T = T
        self.schedule = schedule
        if schedule == "cosine":
            # Improved DDPM cosine schedule (Nichol & Dhariwal 2021)
            steps = torch.arange(T + 1, dtype=torch.float64)
            f = torch.cos((steps / T + cosine_s) / (1.0 + cosine_s) * (math.pi / 2.0)) ** 2
            alpha_bar = f / f[0]
            alpha_bar = alpha_bar[:T]  # [T]
            alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
            betas = (1.0 - alpha_bar / alpha_bar_prev).clamp(max=0.999)
            alphas = 1.0 - betas
        else:  # linear
            betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
            alphas = 1.0 - betas
            alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alpha_bar = alpha_bar.float()
        self.sqrt_alpha_bar = alpha_bar.sqrt().float()
        self.sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt().float()
        # For posterior q(x_{t-1}|x_t, x_0):
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
        self.posterior_variance = (betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)).float()
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        ).float()
        self.posterior_mean_coef1 = (betas * alpha_bar_prev.sqrt() / (1.0 - alpha_bar)).float()
        self.posterior_mean_coef2 = (
            (1.0 - alpha_bar_prev) * alphas.sqrt() / (1.0 - alpha_bar)
        ).float()

    def to(self, device: torch.device) -> "GaussianDiffusion":
        for attr in [
            "betas",
            "alphas",
            "alpha_bar",
            "sqrt_alpha_bar",
            "sqrt_one_minus_alpha_bar",
            "posterior_variance",
            "posterior_log_variance_clipped",
            "posterior_mean_coef1",
            "posterior_mean_coef2",
        ]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    # ---- forward diffusion q(x_t | x_0) ----

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample x_t ~ q(x_t|x_0) and return (x_t, noise)."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ab = self.sqrt_alpha_bar[t].unsqueeze(-1)  # [B,1]
        sqrt_omab = self.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        x_t = sqrt_ab * x_0 + sqrt_omab * noise
        return x_t, noise

    # ---- reverse posterior q(x_{t-1}|x_t, x_0) ----

    def q_posterior_mean_variance(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c1 = self.posterior_mean_coef1[t].unsqueeze(-1)
        c2 = self.posterior_mean_coef2[t].unsqueeze(-1)
        mean = c1 * x_0 + c2 * x_t
        log_var = self.posterior_log_variance_clipped[t].unsqueeze(-1).expand_as(x_t)
        return mean, log_var

    def predict_x0_from_eps(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        sqrt_ab = self.sqrt_alpha_bar[t].unsqueeze(-1)
        sqrt_omab = self.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        return (x_t - sqrt_omab * eps) / sqrt_ab.clamp(min=1e-8)


# ------------------------------------------------------------------ #
#  Sinusoidal timestep embedding                                      #
# ------------------------------------------------------------------ #


class SinusoidalTimestepEmbedding(nn.Module):
    """Fixed sinusoidal embedding + learnable projection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.proj(emb)


# ------------------------------------------------------------------ #
#  FG Denoiser                                                        #
# ------------------------------------------------------------------ #


class FGDDPMDenoiser(nn.Module):
    """Denoiser that predicts noise eps given (x_t, t, cond).

    Architecture
    ------------
    1. ``t_emb = SinusoidalTimestepEmbedding(t_dim)(t)``
    2. ``u_cond = t_to_u(t_emb)``  — FiLM (γ, β) in factor space
    3. ``h = cat(x_t, cond)``  — **no** t_emb in trunk input
    4. ``eps_pred = FGDecoder.decode_logits(h, u_cond=u_cond)``
    5. ``eps_pred += skip_proj(cat(x_t, t_emb))``

    The FG decoder's ``input_dim`` is ``d_in + cond_dim`` (features only).
    Timestep information enters the factor space via FiLM modulation on
    the shared factor vector *u*, avoiding compression through the trunk
    bottleneck.  The skip connection is also timestep-conditioned.
    """

    def __init__(
        self,
        decoder: FGDecoderBase,
        d_in: int,
        t_dim: int = 128,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.d_in = d_in
        self.t_dim = t_dim
        self.t_embed = SinusoidalTimestepEmbedding(t_dim)

        # FiLM: project timestep embedding → (gamma, beta) in factor space.
        # Zero-init last layer so FiLM starts as identity (gamma=0, beta=0).
        m = decoder.m_factors
        self.t_to_u = nn.Sequential(
            nn.Linear(t_dim, m * 4),
            nn.SiLU(),
            nn.Linear(m * 4, m * 2),
        )
        nn.init.zeros_(self.t_to_u[-1].weight)
        nn.init.zeros_(self.t_to_u[-1].bias)

        # Timestep-conditioned skip: cat(x_t, t_emb) → eps_pred.
        # Initialised to zero so the FG decoder pathway is unperturbed at init.
        d_out = decoder.d_out
        self.skip_proj = nn.Linear(d_in + t_dim, d_out)
        nn.init.zeros_(self.skip_proj.weight)
        nn.init.zeros_(self.skip_proj.bias)

    @property
    def d_out(self) -> int:
        return self.decoder.d_out

    @property
    def cond_dim(self) -> int:
        return self.decoder.cond_dim

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Predict noise eps from (x_t, t, cond).

        Returns (eps_pred, aux_dict).
        """
        t_emb = self.t_embed(t)

        # FiLM conditioning: timestep → (gamma, beta) in factor space
        u_cond = self.t_to_u(t_emb)  # [B, 2 * m_factors]

        # Decoder input: features (+ optional cond), WITHOUT t_emb.
        # The trunk compresses only feature-level information;
        # timestep info is injected via FiLM on the factor vector u.
        parts = [x_t]
        if self.decoder.cond_dim > 0:
            if cond is None:
                cond = x_t.new_zeros(x_t.size(0), self.decoder.cond_dim)
            parts.append(cond)
        h = torch.cat(parts, dim=1) if len(parts) > 1 else x_t
        # Clamp extreme log-prob values from multinomial diffusion's
        # log-one-hot encoding (≈ -69) to prevent numerical instability
        # in trunk_skip which bypasses LayerNorm.
        h = h.clamp(min=-10.0)

        eps_pred, aux = self.decoder.decode_logits(h, u_cond=u_cond)

        # Timestep-conditioned skip: cat(x_t, t_emb) → eps residual
        skip_in = torch.cat([x_t, t_emb], dim=1).clamp(min=-10.0)
        eps_pred = eps_pred + self.skip_proj(skip_in)
        return eps_pred, aux


# ------------------------------------------------------------------ #
#  Full DDPM model                                                    #
# ------------------------------------------------------------------ #


class FGDDPMModel(nn.Module):
    """Factorized DDPM = GaussianDiffusion + FG Denoiser.

    Training: forward(x_0, cond) → (eps_pred, eps, t, aux)
    Sampling: sample(n, device, cond) → encoded table rows

    Supports two modes:
    * **Pure Gaussian** (legacy): per-dim normalisation + Gaussian epsilon MSE
      across all encoded dimensions.
    * **Mixed** (paper-faithful TabDDPM): Gaussian diffusion for numerical
      features, multinomial diffusion (log-space) for categorical features.
      Enabled by calling :meth:`setup_mixed_diffusion`.
    """

    def __init__(
        self,
        denoiser: FGDDPMDenoiser,
        diffusion: GaussianDiffusion,
        clip_quantile_low: float = 0.001,
        clip_quantile_high: float = 0.999,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.diffusion = diffusion
        self.clip_quantile_low = float(clip_quantile_low)
        self.clip_quantile_high = float(clip_quantile_high)
        # Placeholders — overwritten by set_data_stats()
        d = denoiser.d_out
        self.register_buffer("_x_mean", torch.zeros(d))
        self.register_buffer("_x_std", torch.ones(d))
        self.register_buffer("_x_clip_lo", torch.full((d,), -5.0))
        self.register_buffer("_x_clip_hi", torch.full((d,), 5.0))
        # Mixed diffusion state (set by setup_mixed_diffusion)
        self._mixed_mode = False
        self._multi_diff = None
        self._num_numerical = 0
        self._num_cat_total = 0
        self._cont_indices: List[int] = []
        self._cat_groups: List[List[int]] = []

    # -- mixed diffusion setup ----------------------------------------

    def setup_mixed_diffusion(
        self,
        num_numerical: int,
        cat_groups: List[List[int]],
        cont_indices: List[int],
    ) -> None:
        """Enable paper-faithful TabDDPM mixed diffusion.

        Parameters
        ----------
        num_numerical : number of continuous encoded dimensions.
        cat_groups : list of index lists for each categorical one-hot group.
        cont_indices : encoded column indices for continuous features.
        """
        import numpy as np
        from .mixed_diffusion import MultinomialDiffusion

        self._mixed_mode = True
        self._num_numerical = num_numerical
        self._cont_indices = list(cont_indices)
        self._cat_groups = [list(g) for g in cat_groups]
        num_classes = np.array([len(g) for g in cat_groups], dtype=np.int64)
        self._num_cat_total = int(num_classes.sum()) if len(num_classes) > 0 else 0

        if self._num_cat_total > 0:
            self._multi_diff = MultinomialDiffusion(
                num_classes=num_classes,
                alphas=self.diffusion.alphas,
                alpha_bar=self.diffusion.alpha_bar,
            )
            # Move to same device as model
            device = self._x_mean.device
            self._multi_diff = self._multi_diff.to(device)

    # -- data normalisation -------------------------------------------

    def set_data_stats(self, x_train: "np.ndarray | torch.Tensor") -> None:
        """Compute and register per-dimension mean/std from training data."""
        import numpy as np

        if isinstance(x_train, torch.Tensor):
            x_np = x_train.detach().cpu().numpy()
        else:
            x_np = np.asarray(x_train, dtype=np.float32)
        mean = x_np.mean(axis=0).astype(np.float32)
        std = x_np.std(axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0  # avoid division by zero for constant dims
        self._x_mean.copy_(torch.from_numpy(mean))
        self._x_std.copy_(torch.from_numpy(std))
        x_norm = (x_np - mean[None, :]) / std[None, :]
        q_lo = min(max(self.clip_quantile_low, 0.0), 0.5)
        q_hi = max(min(self.clip_quantile_high, 1.0), 0.5)
        if q_hi <= q_lo:
            q_lo, q_hi = 0.001, 0.999
        clip_lo = np.quantile(x_norm, q_lo, axis=0).astype(np.float32)
        clip_hi = np.quantile(x_norm, q_hi, axis=0).astype(np.float32)
        clip_lo = np.clip(clip_lo, -5.0, 5.0)
        clip_hi = np.clip(clip_hi, -5.0, 5.0)
        clip_hi = np.maximum(clip_hi, clip_lo + 1e-3)
        self._x_clip_lo.copy_(torch.from_numpy(clip_lo))
        self._x_clip_hi.copy_(torch.from_numpy(clip_hi))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._x_mean) / self._x_std

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._x_std + self._x_mean

    def _clip_x0(self, x: torch.Tensor) -> torch.Tensor:
        lo = self._x_clip_lo.unsqueeze(0)
        hi = self._x_clip_hi.unsqueeze(0)
        return torch.maximum(torch.minimum(x, hi), lo)

    def _clip_x0_num(self, x: torch.Tensor) -> torch.Tensor:
        """Clip numerical-only predictions (used in mixed mode)."""
        n = self._num_numerical
        if n == 0:
            return x
        lo = self._x_clip_lo[:n].unsqueeze(0)
        hi = self._x_clip_hi[:n].unsqueeze(0)
        return torch.maximum(torch.minimum(x, hi), lo)

    # -- training forward ---------------------------------------------

    def forward(
        self,
        x_0: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Training forward.

        * Pure-Gaussian mode: normalise x_0, sample t, add noise, predict eps.
        * Mixed mode: delegates to :func:`mixed_diffusion.mixed_forward_and_loss`.
        """
        if self._mixed_mode:
            # Mixed mode returns (loss, info_dict, aux) — caller must use these directly
            from .mixed_diffusion import mixed_forward_and_loss

            total_loss, info, aux = mixed_forward_and_loss(self, x_0, cond=cond)
            return {
                "mixed_loss": total_loss,
                "mixed_info": info,
                "aux": aux,
            }
        # Pure Gaussian mode (legacy)
        B = x_0.size(0)
        x_0n = self._normalize(x_0)
        t = torch.randint(0, self.diffusion.T, (B,), device=x_0.device)
        x_t, noise = self.diffusion.q_sample(x_0n, t)
        eps_pred, aux = self.denoiser(x_t, t, cond=cond)
        return {
            "eps_pred": eps_pred,
            "eps": noise,
            "t": t,
            "x_t": x_t,
            "x_0n": x_0n,
            "aux": aux,
        }

    @torch.no_grad()
    def sample(
        self,
        n: int,
        device: torch.device,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reverse sampling: denoise from noise to x_0.

        Mixed mode uses separate Gaussian + multinomial reverse paths.
        Pure-Gaussian mode denoises from x_T ~ N(0,I).
        """
        if self._mixed_mode:
            from .mixed_diffusion import mixed_sample

            return mixed_sample(self, n, device, cond=cond)
        # Pure Gaussian mode
        d_out = self.denoiser.d_out
        x = torch.randn(n, d_out, device=device)
        diff = self.diffusion
        for i in reversed(range(diff.T)):
            t_batch = torch.full((n,), i, device=device, dtype=torch.long)
            eps_pred, _ = self.denoiser(x, t_batch, cond=cond)
            x_0_pred = diff.predict_x0_from_eps(x, t_batch, eps_pred)
            x_0_pred = self._clip_x0(x_0_pred)
            if i > 0:
                mean, log_var = diff.q_posterior_mean_variance(x_0_pred, x, t_batch)
                noise = torch.randn_like(x)
                x = mean + (0.5 * log_var).exp() * noise
            else:
                x = x_0_pred
        return self._denormalize(x)

    @torch.no_grad()
    def sample_ddim(
        self,
        n: int,
        device: torch.device,
        cond: Optional[torch.Tensor] = None,
        ddim_steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM accelerated sampling with configurable sub-steps.

        In mixed mode, falls back to full reverse sampling (DDIM is only
        well-defined for Gaussian diffusion).
        """
        if self._mixed_mode:
            return self.sample(n, device, cond=cond)
        d_out = self.denoiser.d_out
        diff = self.diffusion
        # Uniform sub-sequence of timesteps
        step_seq = torch.linspace(0, diff.T - 1, ddim_steps + 1, dtype=torch.long, device=device)
        step_seq = step_seq.flip(0)  # T-1 ... 0

        x = torch.randn(n, d_out, device=device)
        for idx in range(len(step_seq) - 1):
            t_cur = step_seq[idx]
            t_next = step_seq[idx + 1]
            t_batch = t_cur.expand(n)
            eps_pred, _ = self.denoiser(x, t_batch, cond=cond)

            ab_cur = diff.alpha_bar[t_cur]
            ab_next = diff.alpha_bar[t_next]

            x_0_pred = (x - (1.0 - ab_cur).sqrt() * eps_pred) / ab_cur.sqrt().clamp(min=1e-8)
            x_0_pred = self._clip_x0(x_0_pred)
            sigma = eta * ((1 - ab_next) / (1 - ab_cur) * (1 - ab_cur / ab_next)).sqrt()
            dir_xt = (1 - ab_next - sigma**2).clamp(min=0).sqrt() * eps_pred
            x = ab_next.sqrt() * x_0_pred + dir_xt
            if eta > 0 and t_next > 0:
                x = x + sigma * torch.randn_like(x)
        return self._denormalize(x)

    # -- Properties for compatibility with eval / experiment scripts ----

    @property
    def d_out(self) -> int:
        return self.denoiser.d_out

    @property
    def cond_dim(self) -> int:
        return self.denoiser.cond_dim

    @property
    def is_fg(self) -> bool:
        """True when the denoiser wraps an FG decoder (has support/gate/basis)."""
        return hasattr(self.denoiser, "decoder")

    # Expose decoder internals for regularization (FG models only)
    @property
    def coeff(self):
        if not self.is_fg:
            return None
        return self.denoiser.decoder.coeff

    @property
    def basis_mask(self):
        if not self.is_fg:
            return None
        return self.denoiser.decoder.basis_mask

    def gates(self, **kw):
        if not self.is_fg:
            return torch.zeros(1)
        return self.denoiser.decoder.gates(**kw)

    @property
    def n_targets(self) -> int:
        if not self.is_fg:
            return 0
        return self.denoiser.decoder.n_targets

    def supports_allocation(self) -> bool:
        if not self.is_fg:
            return False
        return self.denoiser.decoder.supports_allocation()

    def allocation_width(self) -> int:
        if not self.is_fg:
            return 0
        return self.denoiser.decoder.allocation_width()

    def set_basis_mask(self, new_mask: torch.Tensor) -> None:
        if self.is_fg:
            self.denoiser.decoder.set_basis_mask(new_mask)


# ------------------------------------------------------------------ #
#  Config-driven builder                                              #
# ------------------------------------------------------------------ #


def resolve_ddpm_condition_dim(config: Dict, metadata, variant: str) -> int:
    """Resolve the conditioning width shared by both paired DDPM variants.

    Conditioning is an experiment-level protocol choice, not a property of
    the denoiser family.  Therefore plain TabDDPM and FG-TabDDPM receive the
    same conditioning width whenever they are compared under the same config.

    ``ddpm_legacy_variant_specific_dim`` is an explicit compatibility escape
    hatch for loading checkpoints produced before the paired protocol was
    introduced.  New experiments should leave it disabled.
    """
    cond_cfg = config.get("conditioning", {}) or {}
    enabled = bool(cond_cfg.get("enabled", False))
    if bool(cond_cfg.get("ddpm_legacy_variant_specific_dim", False)):
        return 0 if str(variant).lower() == "tabddpm" else int(metadata.cat_dim)
    return int(metadata.cat_dim) if enabled else 0


def build_ddpm_from_config(
    config: Dict,
    preprocessor,
    device: torch.device,
) -> FGDDPMModel:
    """Build FG-TabDDPM or plain TabDDPM from experiment config.

    When ``config["model"]["variant"]`` is ``"tabddpm"`` the plain
    :class:`TabDDPMDenoiser` is used instead of an FG decoder.
    """
    meta = preprocessor.metadata
    assert meta is not None
    mcfg = config["model"]
    ddpm_cfg = config.get("ddpm", {})

    d_in = meta.encoded_dim
    t_dim = int(ddpm_cfg.get("t_dim", 128))

    variant = normalize_variant(mcfg.get("variant", "fg"))

    # Paired protocol: conditioning is either enabled for both denoisers or
    # disabled for both.  This keeps the backbone comparison attributable to
    # the response head rather than to unequal side information.
    cond_dim = resolve_ddpm_condition_dim(config, meta, variant)

    if variant == "tabddpm":
        # Plain MLP denoiser — import lazily to avoid circular deps at module level
        from .ddpm_plain import TabDDPMDenoiser

        plain_cfg = config.get("tabddpm", {})
        denoiser = TabDDPMDenoiser(
            d_in=d_in,
            d_out=d_in,
            cond_dim=cond_dim,
            t_dim=t_dim,
            hidden_dim=int(plain_cfg.get("hidden_dim", 256)),
            n_layers=int(plain_cfg.get("n_layers", 4)),
            dropout=float(plain_cfg.get("dropout", 0.0)),
        )
    else:
        # FG decoder.
        # Decoder input = features + optional cond (NO t_emb).
        # Timestep info enters via FiLM on the factor vector u.
        decoder_input_dim = d_in + cond_dim
        decoder = build_decoder_from_config(
            config,
            preprocessor,
            device=torch.device("cpu"),
            input_dim=decoder_input_dim,
            cond_dim_override=cond_dim,
        )
        denoiser = FGDDPMDenoiser(decoder=decoder, d_in=d_in, t_dim=t_dim)

    T = int(ddpm_cfg.get("T", 1000))
    beta_start = float(ddpm_cfg.get("beta_start", 1e-4))
    beta_end = float(ddpm_cfg.get("beta_end", 0.02))
    schedule = str(ddpm_cfg.get("schedule", "cosine"))
    diffusion = GaussianDiffusion(
        T=T,
        beta_start=beta_start,
        beta_end=beta_end,
        schedule=schedule,
    )
    diffusion.to(device)

    model = FGDDPMModel(
        denoiser=denoiser,
        diffusion=diffusion,
        clip_quantile_low=float(ddpm_cfg.get("clip_quantile_low", 0.001)),
        clip_quantile_high=float(ddpm_cfg.get("clip_quantile_high", 0.999)),
    )
    model = model.to(device)

    # Enable paper-faithful mixed diffusion when categorical features exist
    if meta.cat_groups and len(meta.cat_groups) > 0:
        model.setup_mixed_diffusion(
            num_numerical=len(meta.cont_indices) if meta.cont_indices else 0,
            cat_groups=meta.cat_groups,
            cont_indices=meta.cont_indices or [],
        )

    return model
