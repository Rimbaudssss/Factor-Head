"""FGKAN-Tab model definitions.

This module re-exports the FG decoder classes from :mod:`fg_core` under
their legacy GAN-centric names for backward compatibility, and provides
the GAN discriminator and convenience builder functions.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

# Re-export FG core classes under legacy names for backward compatibility.
from .fg_core import (
    FGDecoderBase as BaseFGTabGenerator,
    FGKANDecoder as FGKANTabGenerator,
    build_decoder_from_config,
    build_mlp,
)
from .fg_core import FGDecoderBase, FGKANDecoder


class FGKANTabDiscriminator(nn.Module):
    """Shared discriminator used by FGKAN."""

    def __init__(
        self,
        d_in: int,
        cond_dim: int,
        hidden: int = 256,
        layers: int = 4,
        pac: int = 8,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.pac = max(1, int(pac))
        self.use_spectral_norm = bool(use_spectral_norm)
        in_dim = (d_in + cond_dim) * self.pac
        blocks: List[nn.Module] = []
        last = in_dim
        for _ in range(layers):
            linear = nn.Linear(last, hidden)
            blocks.append(spectral_norm(linear) if self.use_spectral_norm else linear)
            blocks.append(nn.LeakyReLU(0.2, inplace=True))
            last = hidden
        linear_out = nn.Linear(last, 1)
        blocks.append(spectral_norm(linear_out) if self.use_spectral_norm else linear_out)
        self.net = nn.Sequential(*blocks)

    def _pack(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        if bsz == 0:
            raise ValueError("Discriminator received an empty batch")
        if bsz % self.pac != 0:
            pad = self.pac - (bsz % self.pac)
            pad_idx = torch.arange(pad, device=x.device) % bsz
            x = torch.cat([x, x[pad_idx]], dim=0)
        return x.view(x.size(0) // self.pac, -1)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.cond_dim > 0:
            if cond is None:
                cond = torch.zeros(x.size(0), self.cond_dim, device=x.device, dtype=x.dtype)
            x = torch.cat([x, cond], dim=1)
        x = self._pack(x)
        return self.net(x).squeeze(1)


def build_generator_from_config(config: Dict, preprocessor, device: torch.device) -> BaseFGTabGenerator:
    """Build the internal generator variant selected in the config."""
    return build_decoder_from_config(config, preprocessor, device=device)


def build_discriminator_from_config(config: Dict, preprocessor, device: torch.device) -> FGKANTabDiscriminator:
    """Build the shared discriminator for internal FG variants."""
    meta = preprocessor.metadata
    assert meta is not None
    mcfg = config["model"]
    disc = FGKANTabDiscriminator(
        d_in=meta.encoded_dim,
        cond_dim=meta.cat_dim,
        hidden=int(mcfg.get("d_hidden", 256)),
        layers=int(mcfg.get("d_layers", 4)),
        pac=int(mcfg.get("d_pac", 8)),
        use_spectral_norm=bool(mcfg.get("d_spectral_norm", True)),
    )
    return disc.to(device)


def build_models_from_config(config: Dict, preprocessor, device: torch.device) -> Tuple[BaseFGTabGenerator, FGKANTabDiscriminator]:
    """Build the internal generator/discriminator pair."""
    gen = build_generator_from_config(config, preprocessor, device=device)
    disc = build_discriminator_from_config(config, preprocessor, device=device)
    return gen, disc


if __name__ == "__main__":
    torch.manual_seed(0)
    for variant in ["fgkan"]:
        config = {
            "model": {
                "variant": variant,
                "z_dim": 16,
                "m_factors": 8,
                "k_max": 12,
                "k_min": 4,
                "trunk_hidden": 64,
                "trunk_layers": 2,
                "d_hidden": 64,
                "d_layers": 3,
                "d_pac": 8,
                "mlp_head_hidden": 8,
            },
        }

        class _Meta:
            encoded_dim = 24
            cat_dim = 10
            cont_indices = list(range(6))
            cat_groups = [list(range(6, 11)), list(range(11, 15)), list(range(15, 24))]
            feature_names = [f"cont_{i}" for i in range(6)] + ["cat_a", "cat_b", "cat_c"]

            @staticmethod
            def get_feature_specs():
                specs = [
                    SimpleNamespace(name=f"cont_{i}", output_dim=1)
                    for i in range(6)
                ]
                specs.extend(
                    [
                        SimpleNamespace(name="cat_a", output_dim=5),
                        SimpleNamespace(name="cat_b", output_dim=4),
                        SimpleNamespace(name="cat_c", output_dim=9),
                    ]
                )
                return specs

        class _Prep:
            metadata = _Meta()

        gen, disc = build_models_from_config(config, _Prep(), device=torch.device("cpu"))
        z = torch.randn(32, 16)
        c = torch.zeros(32, 10)
        c[:, 3] = 1.0
        x_fake, aux = gen(z, c, return_aux=True)
        assert x_fake.shape == (32, 24)
        assert aux["u"].shape == (32, 8)
        score = disc(x_fake, c)
        assert score.shape == (4,)
        loss = -score.mean() + x_fake.mean()
        loss.backward()
    print("model sanity check passed")
