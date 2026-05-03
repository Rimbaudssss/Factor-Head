"""Plain TabDDPM denoiser — a vanilla MLP/ResNet baseline for fair comparison.

This module provides :class:`TabDDPMDenoiser`, a plain MLP denoiser with
residual blocks that shares the same :class:`GaussianDiffusion` and
:class:`SinusoidalTimestepEmbedding` infrastructure as the FG-structured
:class:`FGDDPMDenoiser`.  No support/gate/basis logic is used.

The denoiser is wrapped inside :class:`FGDDPMModel` (from ``fg_ddpm``)
so that **all** sampling, normalisation, DDIM, and evaluation code is
reused without duplication.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .fg_ddpm import GaussianDiffusion, SinusoidalTimestepEmbedding, FGDDPMModel


# ------------------------------------------------------------------ #
#  Residual MLP block                                                 #
# ------------------------------------------------------------------ #

class _ResidualMLPBlock(nn.Module):
    """Pre-activation residual block: LayerNorm → SiLU → Linear → SiLU → Linear."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(dim, dim),
        )
        # Zero-init last linear so residual starts as identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


# ------------------------------------------------------------------ #
#  Plain TabDDPM denoiser                                             #
# ------------------------------------------------------------------ #

class TabDDPMDenoiser(nn.Module):
    """Plain MLP denoiser: ``cat(x_t, t_emb, cond) → ResNet blocks → eps_pred``.

    Interface contract (same as :class:`FGDDPMDenoiser`):
    * ``forward(x_t, t, cond) → (eps_pred, aux_dict)``
    * Properties ``d_in``, ``d_out``, ``cond_dim``
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        cond_dim: int = 0,
        t_dim: int = 128,
        hidden_dim: int = 256,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self._d_out = d_out
        self._cond_dim = cond_dim
        self.t_dim = t_dim

        self.t_embed = SinusoidalTimestepEmbedding(t_dim)

        input_dim = d_in + t_dim + cond_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_proj = nn.Linear(hidden_dim, d_out)

        # Skip connection: direct linear path from x_t to eps_pred
        # (zero-init so the trunk pathway is unperturbed at init)
        self.skip_proj = nn.Linear(d_in, d_out)
        nn.init.zeros_(self.skip_proj.weight)
        nn.init.zeros_(self.skip_proj.bias)

    # -- Properties matching FGDDPMDenoiser interface ------------------

    @property
    def d_out(self) -> int:
        return self._d_out

    @property
    def cond_dim(self) -> int:
        return self._cond_dim

    # -- forward -------------------------------------------------------

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Predict noise eps from (x_t, t, cond).  Returns (eps_pred, {})."""
        t_emb = self.t_embed(t)
        parts = [x_t, t_emb]
        if cond is not None and self._cond_dim > 0:
            if cond.ndim != 2 or cond.size(1) != self._cond_dim:
                raise ValueError(
                    f"TabDDPMDenoiser expected cond shape [B, {self._cond_dim}], got {tuple(cond.shape)}"
                )
            parts.append(cond)
        elif self._cond_dim > 0:
            parts.append(x_t.new_zeros(x_t.size(0), self._cond_dim))
        h = torch.cat(parts, dim=1)
        h = self.input_proj(h)
        for block in self.blocks:
            h = block(h)
        eps_pred = self.out_proj(h) + self.skip_proj(x_t)
        return eps_pred, {}


# ------------------------------------------------------------------ #
#  Config-driven builder                                              #
# ------------------------------------------------------------------ #

def build_plain_ddpm_from_config(
    config: Dict,
    preprocessor,
    device: torch.device,
) -> FGDDPMModel:
    """Build a plain TabDDPM baseline wrapped in :class:`FGDDPMModel`."""
    meta = preprocessor.metadata
    assert meta is not None
    ddpm_cfg = config.get("ddpm", {})
    plain_cfg = config.get("tabddpm", {})

    d_in = meta.encoded_dim
    t_dim = int(ddpm_cfg.get("t_dim", 128))
    # Paper-faithful TabDDPM: no class conditioning in the denoiser.
    cond_dim = 0

    denoiser = TabDDPMDenoiser(
        d_in=d_in,
        d_out=d_in,          # eps has same dim as encoded x
        cond_dim=cond_dim,
        t_dim=t_dim,
        hidden_dim=int(plain_cfg.get("hidden_dim", 256)),
        n_layers=int(plain_cfg.get("n_layers", 2)),
        dropout=float(plain_cfg.get("dropout", 0.0)),
    )

    T = int(ddpm_cfg.get("T", 1000))
    beta_start = float(ddpm_cfg.get("beta_start", 1e-4))
    beta_end = float(ddpm_cfg.get("beta_end", 0.02))
    schedule = str(ddpm_cfg.get("schedule", "cosine"))
    diffusion = GaussianDiffusion(
        T=T, beta_start=beta_start, beta_end=beta_end, schedule=schedule,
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
