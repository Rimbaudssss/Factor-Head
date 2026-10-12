"""FG generator for CTGAN-aligned training.

This module provides ``FGCTGANGenerator`` — a drop-in replacement for
CTGAN's ``Generator`` that uses the Factorized Generator (FG) structured
decoder instead of the original residual-MLP generator.

Interface contract (identical to ``ctgan.synthesizers.ctgan.Generator``):

    forward(input_: Tensor[B, embedding_dim + cond_dim]) -> Tensor[B, data_dim]

The output is **raw logits** in DataTransformer space.  Activation
(tanh / gumbel-softmax) is applied externally by ``apply_activate`` in
the shared training loop, exactly as CTGAN does for its own generator.

What changes vs. CTGAN's Generator
-----------------------------------
* The MLP body is replaced by an FG trunk and per-feature KAN heads.
* A static support/strength gate modulates per-feature-factor
  contributions — this is the core FG interpretability mechanism.

What stays the same
--------------------
* Input/output dimensions.
* All activation logic (handled externally).
* Discriminator, DataTransformer, DataSampler, loss, optimiser, training
  loop — 100 % shared with plain CTGAN.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


from .ctgan_core import DataTransformer, build_ctgan_feature_specs
from .fg_core import FGDecoder, FGMLPDecoder
from .naming import normalize_variant


class FGCTGANGenerator(nn.Module):
    """FG structured generator operating in CTGAN output space.

    Drop-in replacement for ``ctgan.synthesizers.ctgan.Generator``.
    """

    def __init__(
        self,
        embedding_dim: int,
        cond_dim: int,
        data_dim: int,
        transformer: DataTransformer,
        model_cfg: Dict,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.cond_dim = cond_dim
        self.data_dim = data_dim

        feature_specs, cont_indices, cat_groups = build_ctgan_feature_specs(transformer)

        variant = normalize_variant(model_cfg.get("variant", "fg"))
        if variant not in {"fg", "fgmlp"}:
            raise ValueError(f"FGCTGANGenerator supports variant='fg' or 'fgmlp', got {variant!r}")
        DecoderClass = FGDecoder if variant == "fg" else FGMLPDecoder

        # Resolve m_factors="auto" → clamp(round(0.33 * n_features), 8, 48)
        raw_m = model_cfg.get("m_factors", 16)
        if str(raw_m).strip().lower() in ("auto", "-1"):
            n_features = len(feature_specs)
            raw_m = max(8, min(48, int(round(0.33 * n_features))))

        # ---- Cond FiLM separation ------------------------------------
        # When cond_film=True (default for cond_dim>0), only embedding_dim
        # enters the trunk; cond info is injected via FiLM modulation on
        # the factor vector u, avoiding the trunk bottleneck.
        # This mirrors FGDDPMDenoiser's timestep FiLM design.
        self._use_cond_film = bool(model_cfg.get("cond_film", cond_dim > 0))
        m_factors_int = int(raw_m)
        if self._use_cond_film and cond_dim > 0:
            trunk_input_dim = embedding_dim
            self.cond_to_u = nn.Sequential(
                nn.Linear(cond_dim, m_factors_int * 4),
                nn.SiLU(),
                nn.Linear(m_factors_int * 4, m_factors_int * 2),
            )
            # Zero-init last layer so FiLM starts as identity (gamma=0, beta=0)
            nn.init.zeros_(self.cond_to_u[-1].weight)
            nn.init.zeros_(self.cond_to_u[-1].bias)
        else:
            trunk_input_dim = embedding_dim + cond_dim
            self.cond_to_u = None

        # Shared decoder parameters.
        shared_kwargs = dict(
            z_dim=0,
            cond_dim=0,
            input_dim=trunk_input_dim,
            d_out=data_dim,
            cont_indices=cont_indices,
            cat_groups=cat_groups,
            m_factors=int(raw_m),
            trunk_hidden=int(model_cfg.get("trunk_hidden", 128)),
            trunk_layers=int(model_cfg.get("trunk_layers", 3)),
            private_noise_alpha=float(model_cfg.get("private_noise_alpha", 0.001)),
            learnable_private_noise=bool(model_cfg.get("learnable_private_noise", True)),
            gate_top_r=int(model_cfg.get("gate_top_r", 4)),
            gate_init_mean=float(model_cfg.get("gate_init_mean", -0.5)),
            gate_init_std=float(model_cfg.get("gate_init_std", 0.1)),
            trunk_skip=bool(model_cfg.get("trunk_skip", True)),
            trunk_skip_init_scale=float(model_cfg.get("trunk_skip_init_scale", 0.15)),
            u_pre_layernorm=bool(model_cfg.get("u_pre_layernorm", True)),
            u_tanh_scale=float(model_cfg.get("u_tanh_scale", 4.0)),
            disable_gate=bool(model_cfg.get("disable_gate", False)),
            disable_allocation=True,
            dynamic_gate=False,
            feature_specs=feature_specs,
            support_mode=str(model_cfg.get("support_mode", "binary_concrete")),
            support_init_logit=float(model_cfg.get("support_init_logit", 0.5)),
            support_tau=float(model_cfg.get("support_tau", 0.5)),
            support_hard_eval=bool(model_cfg.get("support_hard_eval", True)),
            support_threshold_eval=float(model_cfg.get("support_threshold_eval", 0.5)),
            support_topk=int(model_cfg.get("support_topk", 0)),
            strength_init_mean=float(model_cfg.get("strength_init_mean", 0.5)),
            strength_init_std=float(model_cfg.get("strength_init_std", 0.2)),
            basis_selection_mode=str(model_cfg.get("basis_selection_mode", "softmax")),
        )

        # Variant-specific kwargs
        if variant == "fg":
            shared_kwargs["k_max"] = int(model_cfg.get("k_max", 32))
            shared_kwargs["basis_families"] = model_cfg.get(
                "basis_families",
                ["chebyshev", "fourier", "piecewise_linear"],
            )
            shared_kwargs["fourier_max_freq"] = model_cfg.get("fourier_max_freq")
            shared_kwargs["piecewise_num_knots"] = model_cfg.get("piecewise_num_knots")
            shared_kwargs["rbf_bandwidth"] = model_cfg.get("rbf_bandwidth")
            shared_kwargs["adaptive_knots"] = bool(model_cfg.get("adaptive_knots", False))
            shared_kwargs["readout_rank"] = int(model_cfg.get("readout_rank", 4))
            shared_kwargs["coeff_init_scale"] = float(model_cfg.get("coeff_init_scale", 0.02))
        else:
            shared_kwargs["mlp_head_hidden"] = int(model_cfg.get("mlp_head_hidden", 8))

        self.decoder = DecoderClass(**shared_kwargs)

        # Optional factor attention
        fa_cfg = model_cfg.get("factor_attention")
        if fa_cfg is not None and bool(fa_cfg.get("enabled", True)):
            self.decoder.enable_factor_attention(
                n_heads=int(fa_cfg.get("n_heads", 2)),
                residual_scale=float(fa_cfg.get("residual_scale", 0.1)),
            )

        # Optional Residual Covariance Mixing
        rcm_cfg = model_cfg.get("rcm")
        if rcm_cfg is not None and bool(rcm_cfg.get("enabled", True)):
            self.decoder.enable_rcm(
                hidden_mult=float(rcm_cfg.get("hidden_mult", 2.0)),
                n_layers=int(rcm_cfg.get("n_layers", 3)),
                dropout=float(rcm_cfg.get("dropout", 0.05)),
                alpha_init=float(rcm_cfg.get("alpha_init", 0.1)),
                full_feature=bool(rcm_cfg.get("full_feature", False)),
                bottleneck=int(rcm_cfg.get("bottleneck", 0)),
            )

        # Optional Output Refinement Block (ORB)
        orb_cfg = model_cfg.get("output_refinement")
        if orb_cfg is not None and bool(orb_cfg.get("enabled", True)):
            self.decoder.enable_output_refinement(
                hidden_mult=float(orb_cfg.get("hidden_mult", 2.0)),
                n_layers=int(orb_cfg.get("n_layers", 2)),
                dropout=float(orb_cfg.get("dropout", 0.05)),
                alpha_init=float(orb_cfg.get("alpha_init", 0.1)),
            )

        # Optional learnable per-feature logit scale (CTGAN-specific)
        # s = s * exp(log_scale), initialised to 0 → scale=1 (identity at init)
        if bool(model_cfg.get("logit_scale_learnable", False)):
            self._logit_log_scale = nn.Parameter(torch.zeros(data_dim))
        else:
            self._logit_log_scale = None

        # ---- Generator bypass: dense path parallel to FG decoder -------
        # Provides a direct input→output shortcut that bypasses the factor
        # bottleneck.  The FG decoder then only needs to learn residual
        # corrections, similar to how CTGAN's own generator uses residual
        # (concatenation) blocks with wide hidden dims.
        bypass_mode = str(model_cfg.get("generator_bypass", "none")).lower()
        self.bypass_mode = bypass_mode
        input_dim = embedding_dim + cond_dim
        if bypass_mode == "linear":
            self.bypass = nn.Linear(input_dim, data_dim)
            nn.init.xavier_uniform_(self.bypass.weight, gain=0.1)
            nn.init.zeros_(self.bypass.bias)
            self.bypass_alpha = nn.Parameter(torch.tensor(0.0))
        elif bypass_mode == "mlp":
            _bp_hidden = min(256, max(128, data_dim // 2))
            self.bypass = nn.Sequential(
                nn.Linear(input_dim, _bp_hidden),
                nn.LeakyReLU(0.2),
                nn.Linear(_bp_hidden, data_dim),
            )
            nn.init.xavier_uniform_(self.bypass[-1].weight, gain=0.1)
            nn.init.zeros_(self.bypass[-1].bias)
            self.bypass_alpha = nn.Parameter(torch.tensor(0.0))
        else:
            self.bypass = None
            self.bypass_alpha = None

    def _apply_logit_scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply learnable per-dim logit scale (CTGAN-specific)."""
        if self._logit_log_scale is not None:
            logits = logits * torch.exp(self._logit_log_scale)
        return logits

    def _apply_bypass(self, logits: torch.Tensor, input_: torch.Tensor) -> torch.Tensor:
        """Add bypass contribution to FG logits."""
        if self.bypass is not None:
            alpha = torch.sigmoid(self.bypass_alpha)
            logits = logits + alpha * self.bypass(input_)
        return logits

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """Forward: ``input_ -> raw logits``  (same API as CTGAN Generator)."""
        if self.cond_to_u is not None:
            emb = input_[:, : self.embedding_dim]
            cond = input_[:, self.embedding_dim :]
            u_cond = self.cond_to_u(cond)
            logits, _ = self.decoder.decode_logits(emb, u_cond=u_cond)
        else:
            logits, _ = self.decoder.decode_logits(input_)
        logits = self._apply_logit_scale(logits)
        return self._apply_bypass(logits, input_)

    def forward_with_aux(self, input_: torch.Tensor):
        """Forward returning both logits and aux dict (for FG regularization)."""
        if self.cond_to_u is not None:
            emb = input_[:, : self.embedding_dim]
            cond = input_[:, self.embedding_dim :]
            u_cond = self.cond_to_u(cond)
            logits, aux = self.decoder.decode_logits(emb, u_cond=u_cond)
        else:
            logits, aux = self.decoder.decode_logits(input_)
        logits = self._apply_logit_scale(logits)
        logits = self._apply_bypass(logits, input_)
        if self.bypass_alpha is not None:
            aux["bypass_alpha"] = torch.sigmoid(self.bypass_alpha).item()
        return logits, aux

    # ---- Convenience accessors for diagnostics / export ---- #

    @property
    def is_fg(self) -> bool:
        return True

    @property
    def support_logits(self) -> torch.Tensor:
        return self.decoder.support_logits

    @property
    def strength_logits(self) -> torch.Tensor:
        return self.decoder.strength_logits

    def support_probs(self, hard: bool = False) -> torch.Tensor:
        return self.decoder.support_probs(hard=hard)

    def basis_weights_feature(self):
        return self.decoder.basis_weights_feature()
