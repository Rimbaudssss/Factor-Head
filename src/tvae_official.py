"""Architecture-faithful TVAE using CTGAN's DataTransformer.

This module reimplements the official TVAE architecture from the CTGAN
package so that our ``tvae`` baseline is genuinely paper-faithful — same
data encoding (VGM mode-specific normalisation), same encoder/decoder
structure, and same per-column loss function.

Key differences from the SDV TVAE:
* We share the unified ~10 000-step training budget rather than epoch-based.
* We expose a ``.sample()`` method returning encoded-space rows so the
  evaluation pipeline can call ``DataTransformer.inverse_transform()``.

The file is intentionally standalone: it does NOT import FGVAEModel,
PlainVAEDecoder, or our TabularPreprocessor.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ctgan.data_transformer import DataTransformer


# ------------------------------------------------------------------ #
#  Encoder / Decoder (matching official TVAE line-for-line)           #
# ------------------------------------------------------------------ #

class TVAEEncoder(nn.Module):
    """Official TVAE encoder: Linear→ReLU layers → (mu, logvar)."""

    def __init__(self, data_dim: int, compress_dims: Tuple[int, ...], embedding_dim: int) -> None:
        super().__init__()
        dim = data_dim
        seq: list = []
        for item in list(compress_dims):
            seq += [nn.Linear(dim, item), nn.ReLU()]
            dim = item
        self.seq = nn.Sequential(*seq)
        self.fc_mu = nn.Linear(dim, embedding_dim)
        self.fc_logvar = nn.Linear(dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.seq(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        return mu, std, logvar


class TVAEDecoder(nn.Module):
    """Official TVAE decoder: Linear→ReLU layers → data_dim, with learned sigma."""

    def __init__(self, embedding_dim: int, decompress_dims: Tuple[int, ...], data_dim: int) -> None:
        super().__init__()
        dim = embedding_dim
        seq: list = []
        for item in list(decompress_dims):
            seq += [nn.Linear(dim, item), nn.ReLU()]
            dim = item
        seq.append(nn.Linear(dim, data_dim))
        self.seq = nn.Sequential(*seq)
        self.sigma = nn.Parameter(torch.ones(data_dim) * 0.1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.seq(z), self.sigma


# ------------------------------------------------------------------ #
#  Official TVAE loss function                                        #
# ------------------------------------------------------------------ #

def tvae_loss_function(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    output_info: List[List[Any]],
    factor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of the official ``_loss_function`` from CTGAN's TVAE.

    Returns (recon_loss, kl_loss) both already divided by batch_size.
    """
    st = 0
    loss: list = []
    for column_info in output_info:
        for span_info in column_info:
            if span_info.activation_fn != "softmax":
                ed = st + span_info.dim
                std = sigmas[st]
                eq = x[:, st] - torch.tanh(recon_x[:, st])
                loss.append((eq ** 2 / 2 / (std ** 2)).sum())
                loss.append(torch.log(std) * x.size(0))
                st = ed
            else:
                ed = st + span_info.dim
                loss.append(
                    F.cross_entropy(
                        recon_x[:, st:ed],
                        torch.argmax(x[:, st:ed], dim=-1),
                        reduction="sum",
                    )
                )
                st = ed
    assert st == recon_x.size(1)
    kld = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp())
    return sum(loss) * factor / x.size(0), kld / x.size(0)


# ------------------------------------------------------------------ #
#  Unified model wrapper                                              #
# ------------------------------------------------------------------ #

class OfficialTVAE(nn.Module):
    """Wraps encoder + decoder for our step-based training loop.

    This is NOT a BaseFGTabGenerator; it has its own training and sampling
    paths separate from FGVAEModel.
    """

    def __init__(
        self,
        encoder: TVAEEncoder,
        decoder: TVAEDecoder,
        output_info_list: List[List[Any]],
        loss_factor: float = 2.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.output_info_list = output_info_list
        self.loss_factor = loss_factor

    @property
    def embedding_dim(self) -> int:
        return self.encoder.fc_mu.out_features

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        mu, std, logvar = self.encoder(x)
        eps = torch.randn_like(std)
        z = eps * std + mu
        recon, sigmas = self.decoder(z)
        recon_loss, kl_loss = tvae_loss_function(
            recon, x, sigmas, mu, logvar,
            self.output_info_list, self.loss_factor,
        )
        return {
            "loss": recon_loss + kl_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "mu": mu,
            "logvar": logvar,
        }

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Sample n rows in DataTransformer-encoded space.

        Applies tanh to the output (matching official TVAE sampling).
        """
        self.decoder.eval()
        noise = torch.randn(n, self.embedding_dim, device=device)
        recon, _ = self.decoder(noise)
        return torch.tanh(recon)


# ------------------------------------------------------------------ #
#  Builder                                                            #
# ------------------------------------------------------------------ #

def build_official_tvae(
    transformer: DataTransformer,
    config: Dict,
    device: torch.device,
) -> OfficialTVAE:
    """Build an architecture-faithful TVAE from config + fitted DataTransformer."""
    tvae_cfg = config.get("tvae", {})

    data_dim = transformer.output_dimensions
    embedding_dim = int(tvae_cfg.get("embedding_dim", 128))
    compress_dims = tuple(tvae_cfg.get("compress_dims", [128, 128]))
    decompress_dims = tuple(tvae_cfg.get("decompress_dims", [128, 128]))
    loss_factor = float(tvae_cfg.get("loss_factor", 2))

    encoder = TVAEEncoder(data_dim, compress_dims, embedding_dim)
    decoder = TVAEDecoder(embedding_dim, decompress_dims, data_dim)

    model = OfficialTVAE(
        encoder=encoder,
        decoder=decoder,
        output_info_list=transformer.output_info_list,
        loss_factor=loss_factor,
    )
    return model.to(device)
