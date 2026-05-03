"""FGKAN-TVAE: official-style TVAE encoder plus FG decoder head.

The plain ``tvae`` baseline and ``fgkan_tvae`` now share:
- the same DataTransformer space
- the same TVAEEncoder architecture
- the same Gaussian reconstruction semantics / sigma clamp
- the same TVAE-family training loop

FG variants differ only in the decoder head plus FG-specific regularization.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .fg_core import FGDecoderBase, build_decoder_from_config
from .tvae_official import TVAEEncoder


class FGVAEModel(nn.Module):
    """TVAE encoder with an FG decoder head."""

    def __init__(
        self,
        encoder: TVAEEncoder,
        decoder: FGDecoderBase,
        data_dim: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sigma = nn.Parameter(torch.ones(data_dim) * 0.1)

    @staticmethod
    def reparameterize(mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return mu + std * torch.randn_like(std)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        mu, std, logvar = self.encoder(x)
        z = self.reparameterize(mu, std)
        cont_raw, cat_logits_list, aux = self.decoder.decode_recon(z)
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "cont_raw": cont_raw,
            "cat_logits_list": cat_logits_list,
            "aux": aux,
        }

    @torch.no_grad()
    def sample(
        self,
        n: int,
        device: torch.device,
        cond: Optional[torch.Tensor] = None,
        tau: float = 0.5,
        hard: bool = True,
    ) -> torch.Tensor:
        del cond
        z = torch.randn(n, self.z_dim, device=device)
        out = self.decoder.decode_sample(z, tau=tau, hard=hard, use_gumbel=True)
        if self.decoder.cont_indices:
            cont_idx = torch.tensor(self.decoder.cont_indices, device=device, dtype=torch.long)
            out[:, cont_idx] = torch.tanh(out[:, cont_idx])
        return out

    @property
    def z_dim(self) -> int:
        return self.encoder.fc_mu.out_features

    @property
    def cond_dim(self) -> int:
        return 0

    @property
    def d_out(self) -> int:
        return self.decoder.d_out

    @property
    def is_fg(self) -> bool:
        return True

    @property
    def coeff(self):
        return self.decoder.coeff

    @property
    def basis_mask(self):
        return self.decoder.basis_mask

    def gates(self, **kw):
        return self.decoder.gates(**kw)

    @property
    def n_targets(self) -> int:
        return self.decoder.n_targets

    def supports_allocation(self) -> bool:
        return self.decoder.supports_allocation()

    def allocation_width(self) -> int:
        return self.decoder.allocation_width()

    def set_basis_mask(self, new_mask: torch.Tensor) -> None:
        self.decoder.set_basis_mask(new_mask)


def build_vae_from_config(
    config: Dict,
    preprocessor,
    device: torch.device,
) -> FGVAEModel:
    """Build FGKAN-TVAE using the official-style TVAE encoder."""
    meta = preprocessor.metadata
    assert meta is not None

    tvae_cfg = config.get("tvae", {})
    model_cfg = config.get("model", {})

    embedding_dim = int(tvae_cfg.get("embedding_dim", model_cfg.get("z_dim", 128)))
    compress_dims = tuple(tvae_cfg.get("compress_dims", [128, 128]))

    encoder = TVAEEncoder(
        data_dim=meta.encoded_dim,
        compress_dims=compress_dims,
        embedding_dim=embedding_dim,
    )
    decoder = build_decoder_from_config(
        config,
        preprocessor,
        device=torch.device("cpu"),
        input_dim=embedding_dim,
        cond_dim_override=0,
    )
    model = FGVAEModel(
        encoder=encoder,
        decoder=decoder,
        data_dim=meta.encoded_dim,
    )
    return model.to(device)
