"""FG structured tabular decoder head."""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .basis import BASIS_FAMILY_NAMES, HeterogeneousBasis
from .naming import normalize_variant


# ------------------------------------------------------------------ #
#  Utilities                                                          #
# ------------------------------------------------------------------ #


def sample_binary_concrete(
    logits: torch.Tensor,
    tau: float = 0.5,
    hard: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Sample from a Binary Concrete (Relaxed Bernoulli) distribution.

    Returns soft values in (0, 1) when ``hard=False``.
    When ``hard=True``, uses straight-through estimator to return {0, 1}.
    """
    # Trainable parameters retain requires_grad inside no_grad; exports must
    # still use deterministic probabilities rather than resampling support.
    if not torch.is_grad_enabled() or not logits.requires_grad:
        return torch.sigmoid(logits)
    u = torch.zeros_like(logits).uniform_(eps, 1.0 - eps)
    y_soft = torch.sigmoid((logits + u.log() - (1.0 - u).log()) / max(tau, eps))
    if hard:
        y_hard = (y_soft > 0.5).float()
        return y_hard - y_soft.detach() + y_soft  # straight-through
    return y_soft


def sample_hard_concrete(
    logits: torch.Tensor,
    tau: float = 0.5,
    gamma: float = -0.1,
    zeta: float = 1.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Sample from a Hard Concrete distribution (stretched & clamped Binary Concrete).

    Returns values in [0, 1] with exact zeros and ones, enabling true L0 sparsity.
    """
    if not torch.is_grad_enabled() or not logits.requires_grad:
        return torch.clamp(torch.sigmoid(logits) * (zeta - gamma) + gamma, 0.0, 1.0)
    u = torch.zeros_like(logits).uniform_(eps, 1.0 - eps)
    s = torch.sigmoid((logits + u.log() - (1.0 - u).log()) / max(tau, eps))
    s_bar = s * (zeta - gamma) + gamma
    return torch.clamp(s_bar, 0.0, 1.0)


def build_mlp(in_dim: int, hidden: int, layers: int, out_dim: int) -> nn.Sequential:
    """Build a small MLP used by the shared trunk and discriminator."""
    blocks: List[nn.Module] = []
    last = in_dim
    for _ in range(layers):
        blocks.append(nn.Linear(last, hidden))
        blocks.append(nn.LayerNorm(hidden))
        blocks.append(nn.LeakyReLU(0.2, inplace=True))
        last = hidden
    blocks.append(nn.Linear(last, out_dim))
    return nn.Sequential(*blocks)


def entmax15(logits: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """1.5-entmax: sparse, differentiable alternative to softmax.

    This follows the closed-form thresholding recipe for alpha=1.5.
    Compared with softmax, it can produce exact zeros while remaining
    smoother than sparsemax, which is useful for basis selection.
    """
    if logits.size(dim) == 1:
        return torch.ones_like(logits)
    x = logits - logits.max(dim=dim, keepdim=True).values
    x = x / 2.0
    x_sorted, _ = torch.sort(x, dim=dim, descending=True)
    d = x_sorted.size(dim)
    rho = torch.arange(1, d + 1, device=logits.device, dtype=logits.dtype)
    view = [1] * x.dim()
    view[dim] = d
    rho = rho.view(view)
    css = x_sorted.cumsum(dim=dim)
    css2 = (x_sorted**2).cumsum(dim=dim)
    mean = css / rho
    mean_sq = css2 / rho
    delta = (1.0 - rho * (mean_sq - mean**2)) / rho
    taus = mean - torch.sqrt(torch.clamp(delta, min=0.0))
    support = taus <= x_sorted
    support_size = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau_star = taus.gather(dim, support_size - 1)
    probs = torch.clamp(x - tau_star, min=0.0) ** 2
    return probs / probs.sum(dim=dim, keepdim=True).clamp_min(eps)


# ------------------------------------------------------------------ #
#  Cross-factor attention                                             #
# ------------------------------------------------------------------ #


class FactorAttention(nn.Module):
    """Lightweight multi-head self-attention over the *m* factor dimension.

    Input:  ``[B, n_targets, m_factors, width]``
    Output: ``[B, n_targets, m_factors, width]``  (same shape, residual)

    This captures pairwise factor interactions that the additive
    ``sum_k g_{j,k} phi_{j,k}`` cannot express, while keeping the
    factorized structure interpretable (attention weights are
    inspectable per-target).
    """

    def __init__(
        self,
        m_factors: int,
        n_heads: int = 2,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.m_factors = m_factors
        self.n_heads = max(1, n_heads)
        self.head_dim = max(1, m_factors // self.n_heads)
        proj_dim = self.n_heads * self.head_dim
        self.qkv = nn.Linear(m_factors, 3 * proj_dim, bias=False)
        self.out_proj = nn.Linear(proj_dim, m_factors, bias=False)
        self.scale = nn.Parameter(torch.tensor(float(residual_scale)))
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi: [B, n_targets, m_factors, width]."""
        B, T, M, W = phi.shape
        # Attention is computed on factor activations aggregated over width.
        # Reduce width: [B, T, M]
        x = phi.mean(dim=-1)  # [B, T, M]
        # QKV: [B, T, 3*proj_dim]
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, T, proj_dim]
        # Reshape for multi-head: [B, T, n_heads, head_dim] -> [B, n_heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Scaled dot-product attention over targets (T)
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        attn = F.softmax(attn, dim=-1)  # [B, n_heads, T, T]
        out = attn @ v  # [B, n_heads, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, -1)  # [B, T, proj_dim]
        delta = self.out_proj(out)  # [B, T, M]
        # Apply as a multiplicative modulation on phi (residual)
        mod = 1.0 + self.scale * delta.unsqueeze(-1)  # [B, T, M, 1]
        return phi * mod


# ------------------------------------------------------------------ #
#  FG Decoder Base                                                    #
# ------------------------------------------------------------------ #


class FGDecoderBase(nn.Module):
    """Shared FG-style structured tabular decoder skeleton.

    The upgraded FG decoder keeps a static feature-factor support graph and
    typed feature heads. Legacy dynamic routing and allocation flags are kept
    only as deprecated compatibility inputs and no longer affect the forward.
    """

    supports_smoothness: bool = False
    head_type: str = "base"

    def __init__(
        self,
        *,
        z_dim: int = 0,
        cond_dim: int = 0,
        input_dim: Optional[int] = None,
        d_out: int,
        cont_indices: List[int],
        cat_groups: List[List[int]],
        m_factors: int,
        trunk_hidden: int,
        trunk_layers: int,
        private_noise_alpha: float,
        learnable_private_noise: bool,
        gate_top_r: int,
        gate_init_mean: float,
        gate_init_std: float,
        trunk_skip: bool,
        trunk_skip_init_scale: float,
        u_pre_layernorm: bool,
        u_tanh_scale: float,
        disable_gate: bool,
        disable_allocation: bool,
        dynamic_gate: bool,
        feature_specs: List,
        support_mode: str = "sigmoid",
        support_init_logit: float = 0.0,
        support_tau: float = 0.5,
        support_hard_eval: bool = True,
        support_threshold_eval: float = 0.5,
        strength_init_mean: float = 0.0,
        strength_init_std: float = 0.2,
        basis_families: Optional[List[str]] = None,
        basis_selection_mode: str = "softmax",
        support_topk: int = 0,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.cond_dim = cond_dim
        self._input_dim = input_dim if input_dim is not None else (z_dim + cond_dim)
        self.d_out = d_out
        self.m_factors = m_factors
        self.cont_indices = list(cont_indices)
        self.cat_groups = [list(g) for g in cat_groups]
        self.gate_top_r = gate_top_r
        self.disable_gate = bool(disable_gate)
        self.disable_allocation = True
        self.dynamic_gate = False
        if bool(dynamic_gate):
            warnings.warn(
                "model.dynamic_gate is deprecated and ignored; FG decoders now use static interpretable support graphs.",
                stacklevel=2,
            )
        if not bool(disable_allocation):
            warnings.warn(
                "allocation-related settings are deprecated and ignored; FG decoders now use fixed heterogeneous basis families.",
                stacklevel=2,
            )
        if feature_specs is None or len(feature_specs) == 0:
            raise ValueError("FGDecoderBase requires non-empty typed feature specifications")
        self.feature_specs = list(feature_specs)
        self.basis_families = tuple(
            str(name).lower().strip() for name in (basis_families or list(BASIS_FAMILY_NAMES))
        )
        if not self.basis_families:
            self.basis_families = BASIS_FAMILY_NAMES
        self.n_basis_families = len(self.basis_families)
        mode = str(basis_selection_mode).lower().strip()
        if mode in {"uniform_topk", "uniform"}:
            mode = "uniform"
        elif mode in {"entmax", "entmax15"}:
            mode = "entmax15"
        elif mode in {"off", "disabled", "fixed", "fixed_first"}:
            mode = "off"
        elif mode != "softmax":
            warnings.warn(
                f"Unknown basis_selection_mode={basis_selection_mode!r}; falling back to 'softmax'.",
                stacklevel=2,
            )
            mode = "softmax"
        self.basis_selection_mode = mode

        in_dim = self._input_dim
        self.trunk = build_mlp(in_dim, trunk_hidden, trunk_layers, m_factors)

        if trunk_skip:
            self.trunk_skip = nn.Linear(in_dim, m_factors, bias=False)
            nn.init.xavier_normal_(self.trunk_skip.weight)
            self.trunk_skip_scale = nn.Parameter(torch.tensor(float(trunk_skip_init_scale)))
        else:
            self.trunk_skip = None
            self.register_parameter("trunk_skip_scale", None)
        self.use_u_pre_layernorm = bool(u_pre_layernorm)
        self.u_pre_norm = nn.LayerNorm(m_factors) if self.use_u_pre_layernorm else nn.Identity()
        self.u_tanh_scale = max(float(u_tanh_scale), 1e-6)

        self.n_targets = len(self.feature_specs)
        self.target_widths = [int(sp.output_dim) for sp in self.feature_specs]
        self.max_target_width = max(self.target_widths)
        width_mask = torch.zeros(self.n_targets, self.max_target_width)
        for j, w in enumerate(self.target_widths):
            width_mask[j, :w] = 1.0
        self.register_buffer("_target_width_mask", width_mask)

        self.support_mode = str(support_mode).lower()
        self.support_tau = float(support_tau)
        self.support_hard_eval = bool(support_hard_eval)
        self.support_threshold_eval = float(support_threshold_eval)
        self.support_topk = int(support_topk) if support_topk else 0

        self.n_features = len(feature_specs)
        target_to_feature = list(range(self.n_features))
        self.register_buffer(
            "_target_to_feature", torch.tensor(target_to_feature, dtype=torch.long)
        )

        support_init = torch.full((self.n_features, m_factors), float(support_init_logit))
        self.support_logits = nn.Parameter(support_init, requires_grad=not self.disable_gate)
        strength_init = torch.randn(self.n_features, m_factors) * float(strength_init_std) + float(
            strength_init_mean
        )
        self.strength_logits = nn.Parameter(strength_init, requires_grad=not self.disable_gate)

        self.register_buffer("_gate_logits_compat", torch.zeros(self.n_targets, m_factors))
        self.bias = nn.Parameter(torch.zeros(self.n_targets, self.max_target_width))

        self.gate_dynamic_proj = None
        self.register_parameter("gate_delta_scale", None)

        if learnable_private_noise and self.cont_indices:
            init = torch.tensor(float(private_noise_alpha)).clamp(min=1e-4)
            self.log_private_alpha = nn.Parameter(init.log())
            self.learnable_private_noise = True
        else:
            self.register_buffer("fixed_private_alpha", torch.tensor(float(private_noise_alpha)))
            self.learnable_private_noise = False

        self.factor_attention: Optional[FactorAttention] = None
        self.rcm_net: Optional[nn.Module] = None
        self._rcm_cont_idx: Optional[torch.Tensor] = None
        self._rcm_full_feature: bool = False

        # Output Refinement Block (ORB): per-feature-group residual MLP
        self.orb_net: Optional[nn.Module] = None
        self._orb_alpha: Optional[nn.Parameter] = None

    def enable_output_refinement(
        self,
        hidden_mult: float = 2.0,
        n_layers: int = 2,
        dropout: float = 0.05,
        alpha_init: float = 0.1,
    ) -> None:
        """Activate Output Refinement Block (ORB).

        A lightweight residual MLP applied to the concatenated raw output
        logits *s* (before RCM).  Unlike RCM, ORB does NOT receive the
        factor vector *u* — it works purely in output space and acts as a
        learned nonlinear calibration on the additive main effects.

        This helps narrow the distribution mismatch between the structured
        FG additive output and the encoding expected by the downstream
        loss (e.g. CTGAN discriminator with VGM + Gumbel-softmax).
        """
        hidden = min(256, max(64, int(self.d_out * hidden_mult)))
        layers: List[nn.Module] = []
        last = self.d_out
        for _ in range(n_layers):
            layers.append(nn.Linear(last, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = hidden
        layers.append(nn.Linear(last, self.d_out, bias=False))
        self.orb_net = nn.Sequential(*layers)
        # Zero-init last layer so ORB starts as identity
        nn.init.zeros_(self.orb_net[-1].weight)
        self._orb_alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def enable_rcm(
        self,
        hidden_mult: float = 1.5,
        n_layers: int = 2,
        dropout: float = 0.05,
        alpha_init: float = 0.1,
        full_feature: bool = False,
        bottleneck: int = 0,
    ) -> None:
        """Activate Residual Covariance Mixing.

        When ``full_feature=True`` the mixer operates on the **entire**
        encoded output (continuous + categorical logits), not just the
        continuous features.  A bottleneck architecture keeps the param
        count bounded even when ``d_out`` is large.

        Parameters
        ----------
        hidden_mult : float
            Hidden dimension multiplier.
            * ``full_feature=False`` (legacy): ``hidden = n_cont * hidden_mult``
            * ``full_feature=True``: ``hidden = min(256, max(64, d_out * hidden_mult))``
        n_layers : int
            Number of (Linear + LayerNorm + activation) blocks.
        dropout : float
            Dropout rate after each activation.
        alpha_init : float
            Initial value for the learnable residual scale factor.
        full_feature : bool
            When True, mix **all** features (continuous + categorical).
        bottleneck : int
            When > 0, forces the hidden dimension to this value regardless
            of ``hidden_mult``.
        """
        self._rcm_full_feature = full_feature

        if full_feature:
            n_out = self.d_out
            if bottleneck > 0:
                hidden = bottleneck
            else:
                hidden = min(256, max(64, int(n_out * hidden_mult)))
            in_dim = n_out + self.m_factors
        else:
            n_cont = len(self.cont_indices)
            if n_cont < 2:
                return
            n_out = n_cont
            if bottleneck > 0:
                hidden = bottleneck
            else:
                hidden = max(n_cont, int(n_cont * hidden_mult))
            in_dim = n_cont + self.m_factors

        layers: List[nn.Module] = []
        last = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(last, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = hidden
        layers.append(nn.Linear(last, n_out, bias=False))
        self.rcm_net = nn.Sequential(*layers)
        nn.init.zeros_(self.rcm_net[-1].weight)
        # Learnable scale factor — starts small to preserve correlations
        self.rcm_alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        if not full_feature:
            self._rcm_cont_idx = torch.tensor(
                self.cont_indices,
                dtype=torch.long,
            )

    def enable_factor_attention(
        self,
        n_heads: int = 2,
        residual_scale: float = 0.1,
    ) -> None:
        """Activate cross-factor attention on the phi tensor."""
        self.factor_attention = FactorAttention(
            m_factors=self.m_factors,
            n_heads=n_heads,
            residual_scale=residual_scale,
        )

    # ------------------------------------------------------------------ #
    #  Properties                                                         #
    # ------------------------------------------------------------------ #

    @property
    def input_dim(self) -> int:
        """Effective input dimension for the trunk."""
        return self._input_dim

    @property
    def coeff(self) -> Optional[torch.Tensor]:
        return None

    @property
    def basis_mask(self) -> Optional[torch.Tensor]:
        return None

    def supports_allocation(self) -> bool:
        return False

    def allocation_width(self) -> int:
        return 0

    def private_alpha(self) -> torch.Tensor:
        if self.learnable_private_noise:
            return torch.exp(self.log_private_alpha)
        return self.fixed_private_alpha

    @torch.no_grad()
    def set_basis_mask(self, new_mask: torch.Tensor) -> None:
        """Deprecated allocation compatibility hook kept as a no-op."""
        _ = new_mask

    def basis_weights_feature(self) -> Optional[torch.Tensor]:
        return None

    def basis_weights_target(self) -> Optional[torch.Tensor]:
        weights = self.basis_weights_feature()
        if weights is None:
            return None
        return weights[self._target_to_feature]

    def basis_family_names(self) -> Tuple[str, ...]:
        return tuple(self.basis_families)

    @property
    def gate_logits(self) -> torch.Tensor:
        """Backward-compat: return effective gate logits [n_targets, m_factors]."""
        return self._compute_effective_gate_logits()

    def _compute_effective_gate_logits(self) -> torch.Tensor:
        """Compute feature-level effective gate logits and expand to target level."""
        # strength_logits: [n_features, m]
        feat_logits = self.strength_logits
        # expand to target level: [n_targets, m]
        return feat_logits[self._target_to_feature]

    def support_probs(self, hard: bool = False) -> torch.Tensor:
        """Return support probabilities [n_features, m_factors].

        Uses the configured support_mode (sigmoid / binary_concrete / hard_concrete).
        """
        if self.support_mode == "binary_concrete":
            return sample_binary_concrete(
                self.support_logits,
                tau=self.support_tau,
                hard=hard,
            )
        if self.support_mode == "hard_concrete":
            return sample_hard_concrete(
                self.support_logits,
                tau=self.support_tau,
            )
        # Default: plain sigmoid
        return torch.sigmoid(self.support_logits)

    # ---- Convenience accessors (feature-level) ---- #

    def feature_support(self, hard: bool = False) -> torch.Tensor:
        """Alias for :meth:`support_probs`. Returns [n_features, m_factors]."""
        return self.support_probs(hard=hard)

    def feature_strength(self) -> torch.Tensor:
        """Return strength values [n_features, m_factors]."""
        return torch.sigmoid(self.strength_logits)

    def feature_gates(self) -> torch.Tensor:
        """Return effective feature-level gates = support * strength [n_features, m_factors]."""
        return self.support_probs(hard=False) * torch.sigmoid(self.strength_logits)

    def expand_feature_gates_to_encoded(self) -> torch.Tensor:
        """Expand feature-level gates to encoded-dim level [n_targets, m_factors]."""
        return self.feature_gates()[self._target_to_feature]

    def gates(
        self,
        u: Optional[torch.Tensor] = None,
        apply_topk: bool = False,
        return_details: bool = False,
    ):
        """Return the effective gates used by the current forward pass.

        ``return_details=True`` also returns the exact feature-level support,
        strength, and effective gate tensors used to construct the result.
        This avoids drawing a second Concrete sample for the structural
        regularizer and diagnostics.
        """
        if self.disable_gate:
            if u is not None:
                g = torch.ones(
                    u.size(0),
                    self.n_targets,
                    self.m_factors,
                    device=self.support_logits.device,
                    dtype=self.support_logits.dtype,
                )
            else:
                g = torch.ones(
                    self.n_targets,
                    self.m_factors,
                    device=self.support_logits.device,
                    dtype=self.support_logits.dtype,
                )
            if return_details:
                ones = torch.ones_like(self.support_logits)
                return g, ones, ones, ones
            return g

        # Support: feature-level [n_features, m]
        # In eval mode with support_hard_eval, threshold support to {0, 1}
        use_hard = (not self.training) and self.support_hard_eval
        if use_hard:
            support_feat = (
                torch.sigmoid(self.support_logits) >= self.support_threshold_eval
            ).float()
        else:
            support_feat = self.support_probs(hard=False)

        # ---- Structural Top-K Support ----
        # When support_topk > 0, enforce that each feature uses at most k
        # factors.  Uses straight-through estimator for gradient flow.
        _stk = self.support_topk
        if _stk > 0 and _stk < support_feat.size(-1):
            if use_hard:
                # Eval: deterministic hard top-k on support
                _, topk_idx = torch.topk(torch.sigmoid(self.support_logits), k=_stk, dim=-1)
                support_feat = torch.zeros_like(support_feat)
                support_feat.scatter_(-1, topk_idx, 1.0)
            else:
                # Train: straight-through top-k mask
                with torch.no_grad():
                    _, topk_idx = torch.topk(support_feat, k=_stk, dim=-1)
                    topk_mask = torch.zeros_like(support_feat)
                    topk_mask.scatter_(-1, topk_idx, 1.0)
                # STE: forward uses hard top-k mask, backward passes full gradient
                # to all positions so non-top-k factors can still receive signal.
                support_feat = support_feat - (support_feat * (1 - topk_mask)).detach()

        # Strength: feature-level [n_features, m]
        strength_feat = torch.sigmoid(self.strength_logits)
        # Effective gate at feature level: [n_features, m]
        gate_feat = support_feat * strength_feat

        if apply_topk and self.gate_top_r > 0 and self.gate_top_r < gate_feat.size(-1):
            topk_idx = torch.topk(gate_feat, k=self.gate_top_r, dim=-1).indices
            topmask = torch.zeros_like(gate_feat)
            topmask.scatter_(-1, topk_idx, 1.0)
            gate_feat = gate_feat * topmask

        # Expand to target level: [n_targets, m]
        g = gate_feat[self._target_to_feature]
        if return_details:
            return g, support_feat, strength_feat, gate_feat
        return g

    def _compute_phi_typed(
        self, u: torch.Tensor, u_pre: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Typed-feature variant of _compute_phi.

        Returns
        -------
        phi : Tensor [batch, n_targets, m_factors, max_target_width]
        aux : dict
        """
        raise NotImplementedError

    def _categorical_output(
        self, logits: torch.Tensor, tau: float, hard: bool, use_gumbel: bool
    ) -> torch.Tensor:
        if use_gumbel:
            return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        if hard:
            idx = torch.argmax(logits, dim=-1)
            return F.one_hot(idx, num_classes=logits.size(-1)).float()
        return F.softmax(logits, dim=-1)

    # ------------------------------------------------------------------ #
    #  Universal decode API                                               #
    # ------------------------------------------------------------------ #

    def decode_logits(
        self,
        h: torch.Tensor,
        apply_topk: bool = False,
        u_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Map pre-concatenated input *h* to raw logits *s*.

        Parameters
        ----------
        u_cond : Tensor [B, 2*m_factors], optional
            FiLM conditioning vector (gamma, beta) applied to the shared
            factor vector *u_pre* after LayerNorm.  Used by DDPM to inject
            timestep information without routing it through the trunk.
        """
        return self._decode_logits_typed(h, apply_topk=apply_topk, u_cond=u_cond)

    def _decode_logits_typed(
        self,
        h: torch.Tensor,
        apply_topk: bool = False,
        u_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Typed-feature-head decode path.

        Each original feature j gets its own per-factor head of width
        ``target_widths[j]``.  The concatenated output is still
        ``[batch, encoded_dim]`` so all downstream code is unchanged.
        """
        u_pre = self.trunk(h)
        if self.trunk_skip is not None:
            u_pre = u_pre + self.trunk_skip_scale * self.trunk_skip(h)
        u_pre = self.u_pre_norm(u_pre)

        # FiLM conditioning: inject external signal (e.g. timestep) into
        # the factor space via adaptive scale & shift, *after* LayerNorm
        # and *before* the tanh activation.  Zero-init at the caller side
        # ensures this is a no-op at initialisation.
        if u_cond is not None:
            gamma, beta = u_cond.chunk(2, dim=-1)  # each [B, m_factors]
            u_pre = (1.0 + gamma) * u_pre + beta

        u = torch.tanh(u_pre / self.u_tanh_scale)

        # phi: [B, n_targets, m_factors, max_target_width]
        phi, head_aux = self._compute_phi_typed(u, u_pre)

        # Cross-factor attention
        if self.factor_attention is not None:
            phi = self.factor_attention(phi)

        g, support_feat, strength_feat, gate_feat = self.gates(
            u=u,
            apply_topk=apply_topk,
            return_details=True,
        )

        # Weighted sum over factors: [B, n_targets, max_target_width]
        if g.dim() == 2:
            # Static gate: [n_t, m] -> broadcast [1, n_t, m, 1]
            s_wide = (phi * g.unsqueeze(0).unsqueeze(-1)).sum(dim=2)
        else:
            # Static feature-factor support: [n_t, m] -> broadcast to [B, n_t, m, 1]
            s_wide = (phi * g.unsqueeze(-1)).sum(dim=2)

        # Add bias: [n_targets, max_target_width] -> [1, n_targets, max_target_width]
        s_wide = s_wide + self.bias.unsqueeze(0)

        # Zero out padded positions
        if self._target_width_mask is not None:
            s_wide = s_wide * self._target_width_mask.unsqueeze(0)

        # Concatenate per-feature slices to [B, encoded_dim]
        parts = [s_wide[:, j, :w] for j, w in enumerate(self.target_widths)]
        s = torch.cat(parts, dim=1)

        # Output Refinement Block (ORB): nonlinear calibration in output space
        _orb_aux = {}
        if self.orb_net is not None:
            orb_correction = self.orb_net(s)
            s = s + torch.tanh(self._orb_alpha) * orb_correction
            _orb_aux["orb_correction_l2"] = orb_correction.pow(2).mean()
            _orb_aux["orb_alpha_effective"] = float(torch.tanh(self._orb_alpha).item())

        # Residual Covariance Mixing: non-linear cross-feature mix
        # conditioned on the shared factor vector u for context-aware correction.
        # tanh(rcm_alpha) bounds the mix coefficient to (-1, 1), preventing
        # the RCM from overpowering the interpretable additive main effects.
        _rcm_aux = {}
        if self.rcm_net is not None:
            if self._rcm_full_feature:
                rcm_input = torch.cat([s, u], dim=1)  # [B, d_out + m_factors]
                rcm_correction = self.rcm_net(rcm_input)
                s = s + torch.tanh(self.rcm_alpha) * rcm_correction
            else:
                ci = self._rcm_cont_idx
                s_cont = s[:, ci]
                rcm_input = torch.cat([s_cont, u], dim=1)  # [B, n_cont + m_factors]
                rcm_correction = self.rcm_net(rcm_input)
                s = s.clone()
                s[:, ci] = s_cont + torch.tanh(self.rcm_alpha) * rcm_correction
            _rcm_aux["rcm_correction_l2"] = rcm_correction.pow(2).mean()
            _rcm_aux["rcm_alpha_effective"] = float(torch.tanh(self.rcm_alpha).item())

        aux = {"u": u, "u_pre": u_pre, "phi": phi, "gates": g}
        aux.update(_orb_aux)
        aux.update(_rcm_aux)
        # Support-identifiable aux
        if not self.disable_gate:
            aux["support_feature"] = support_feat
            aux["strength_feature"] = strength_feat
            aux["gate_feature"] = gate_feat
            aux["gate_encoded"] = gate_feat[self._target_to_feature]
        basis_w_feat = self.basis_weights_feature()
        if basis_w_feat is not None:
            basis_w_tgt = basis_w_feat[self._target_to_feature]
            basis_entropy = -(
                basis_w_feat.clamp_min(1e-8) * basis_w_feat.clamp_min(1e-8).log()
            ).sum(dim=-1)
            aux["basis_weights_feature"] = basis_w_feat
            aux["basis_weights_target"] = basis_w_tgt
            aux["top_basis_family_per_feature_factor"] = torch.argmax(basis_w_feat, dim=-1)
            aux["basis_entropy_feature"] = basis_entropy
            aux["basis_entropy_mean"] = basis_entropy.mean()
        aux.update(head_aux)
        return s, aux

    def _postprocess(
        self,
        s: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        use_gumbel: bool = True,
    ) -> torch.Tensor:
        """Convert raw logits *s* into a post-processed encoded table row."""
        out = torch.zeros_like(s)
        if self.cont_indices:
            cont_idx = torch.tensor(self.cont_indices, device=s.device, dtype=torch.long)
            cont_logits = s[:, cont_idx]
            noise = torch.randn_like(cont_logits) * self.private_alpha()
            cont = torch.clamp(cont_logits + noise, min=-5.0, max=5.0)
            out[:, cont_idx] = cont
        for group in self.cat_groups:
            idx = torch.tensor(group, device=s.device, dtype=torch.long)
            logits = s[:, idx]
            probs = self._categorical_output(logits, tau=tau, hard=hard, use_gumbel=use_gumbel)
            out[:, idx] = probs
        return out

    def decode_sample(
        self,
        h: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        use_gumbel: bool = True,
        apply_topk: bool = False,
    ) -> torch.Tensor:
        """Map input *h* to fully post-processed encoded table row."""
        s, _aux = self.decode_logits(h, apply_topk=apply_topk)
        return self._postprocess(s, tau=tau, hard=hard, use_gumbel=use_gumbel)

    def decode_recon(
        self,
        h: torch.Tensor,
        apply_topk: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor]]:
        """Decode for reconstruction loss (VAE / autoencoder).

        Returns
        -------
        cont_raw : Tensor [batch, n_cont]
            Raw continuous logits (no noise / clamp).
        cat_logits_list : list[Tensor]
            Per categorical-group raw logits.
        aux : dict
        """
        s, aux = self.decode_logits(h, apply_topk=apply_topk)
        if self.cont_indices:
            cont_idx = torch.tensor(self.cont_indices, device=s.device, dtype=torch.long)
            cont_raw = s[:, cont_idx]
        else:
            cont_raw = s[:, :0]
        cat_logits_list = [s[:, group] for group in self.cat_groups]
        return cont_raw, cat_logits_list, aux

    # ------------------------------------------------------------------ #
    #  Backward-compatible GAN-style API                                  #
    # ------------------------------------------------------------------ #

    def _prepare_input(self, z: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        """Concatenate *z* and *cond* into a single input vector *h*."""
        bsz = z.size(0)
        if self.cond_dim > 0:
            if cond is None:
                cond = torch.zeros(bsz, self.cond_dim, device=z.device, dtype=z.dtype)
            return torch.cat([z, cond], dim=1)
        return z

    def pre_activation(
        self,
        z: torch.Tensor,
        cond: Optional[torch.Tensor],
        apply_topk: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Backward-compatible API: ``(z, cond) -> (s, aux)``."""
        h = self._prepare_input(z, cond)
        return self.decode_logits(h, apply_topk=apply_topk)

    def forward(
        self,
        z: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        tau: float = 1.0,
        hard: bool = False,
        return_aux: bool = False,
        apply_gate_topk: bool = False,
        use_gumbel: bool = True,
    ):
        """Backward-compatible forward: ``(z, cond) -> encoded table``."""
        h = self._prepare_input(z, cond)
        s, aux = self.decode_logits(h, apply_topk=apply_gate_topk)
        out = self._postprocess(s, tau=tau, hard=hard, use_gumbel=use_gumbel)
        aux["s"] = s
        if return_aux:
            return out, aux
        return out


# ------------------------------------------------------------------ #
#  FG MLP response control                                            #
# ------------------------------------------------------------------ #


class FGMLPDecoder(FGDecoderBase):
    """Sparse factorised decoder with a small unary MLP on every route.

    This is the topology-matched control described by Eq. (7) in the paper:
    it keeps the same typed support/strength graph as FG while replacing
    the KAN basis bank with a one-hidden-layer scalar-to-vector MLP.
    """

    supports_smoothness = False
    head_type = "mlp"

    def __init__(self, *, mlp_head_hidden: int = 8, **kwargs) -> None:
        super().__init__(**kwargs)
        hidden = max(1, int(mlp_head_hidden))
        self.mlp_head_hidden = hidden
        scale = 1.0 / math.sqrt(float(hidden))
        self.response_w1 = nn.Parameter(torch.randn(self.n_targets, self.m_factors, hidden) * 0.2)
        self.response_b1 = nn.Parameter(torch.zeros(self.n_targets, self.m_factors, hidden))
        self.response_w2 = nn.Parameter(
            torch.randn(
                self.n_targets,
                self.m_factors,
                hidden,
                self.max_target_width,
            )
            * scale
        )
        self.response_b2 = nn.Parameter(
            torch.zeros(
                self.n_targets,
                self.m_factors,
                self.max_target_width,
            )
        )

    def _compute_phi_typed(
        self,
        u: torch.Tensor,
        u_pre: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del u_pre
        hidden = F.gelu(
            u[:, None, :, None] * self.response_w1[None, ...] + self.response_b1[None, ...]
        )
        phi = torch.einsum("btmh,tmhw->btmw", hidden, self.response_w2)
        phi = phi + self.response_b2.unsqueeze(0)
        if self._target_width_mask is not None:
            phi = phi * self._target_width_mask.unsqueeze(0).unsqueeze(2)
        return phi, {}


# ------------------------------------------------------------------ #
#  FG basis-response decoder                                          #
# ------------------------------------------------------------------ #


class FGDecoder(FGDecoderBase):
    """Factorized decoder with per-feature KAN heads and static basis mixing."""

    supports_smoothness = True
    head_type = "kan"

    def __init__(
        self,
        z_dim: int,
        cond_dim: int,
        d_out: int,
        cont_indices: List[int],
        cat_groups: List[List[int]],
        m_factors: int = 16,
        k_max: int = 32,
        trunk_hidden: int = 128,
        trunk_layers: int = 3,
        private_noise_alpha: float = 0.02,
        learnable_private_noise: bool = True,
        gate_top_r: int = 4,
        gate_init_mean: float = -1.0,
        gate_init_std: float = 0.1,
        trunk_skip: bool = True,
        trunk_skip_init_scale: float = 0.25,
        u_pre_layernorm: bool = True,
        u_tanh_scale: float = 2.0,
        base_weight_limit: float = 0.5,
        disable_gate: bool = False,
        disable_allocation: bool = True,
        dynamic_gate: bool = False,
        input_dim: Optional[int] = None,
        feature_specs: Optional[List] = None,
        support_mode: str = "sigmoid",
        support_init_logit: float = 0.0,
        support_tau: float = 0.5,
        support_hard_eval: bool = True,
        support_threshold_eval: float = 0.5,
        strength_init_mean: float = 0.0,
        strength_init_std: float = 0.2,
        basis_families: Optional[List[str]] = None,
        basis_selection_mode: str = "softmax",
        support_topk: int = 0,
        fourier_max_freq: Optional[int] = None,
        piecewise_num_knots: Optional[int] = None,
        rbf_bandwidth: Optional[float] = None,
        adaptive_knots: bool = False,
        readout_rank: int = 4,
        coeff_init_scale: float = 0.02,
    ) -> None:
        super().__init__(
            z_dim=z_dim,
            cond_dim=cond_dim,
            input_dim=input_dim,
            d_out=d_out,
            cont_indices=cont_indices,
            cat_groups=cat_groups,
            m_factors=m_factors,
            trunk_hidden=trunk_hidden,
            trunk_layers=trunk_layers,
            private_noise_alpha=private_noise_alpha,
            learnable_private_noise=learnable_private_noise,
            gate_top_r=gate_top_r,
            gate_init_mean=gate_init_mean,
            gate_init_std=gate_init_std,
            trunk_skip=trunk_skip,
            trunk_skip_init_scale=trunk_skip_init_scale,
            u_pre_layernorm=u_pre_layernorm,
            u_tanh_scale=u_tanh_scale,
            disable_gate=disable_gate,
            disable_allocation=disable_allocation,
            dynamic_gate=dynamic_gate,
            feature_specs=feature_specs,
            support_mode=support_mode,
            support_init_logit=support_init_logit,
            support_tau=support_tau,
            support_hard_eval=support_hard_eval,
            support_threshold_eval=support_threshold_eval,
            strength_init_mean=strength_init_mean,
            strength_init_std=strength_init_std,
            basis_families=basis_families,
            basis_selection_mode=basis_selection_mode,
            support_topk=support_topk,
        )
        self.k_max = k_max
        self.basis = HeterogeneousBasis(
            k_max=k_max,
            families=self.basis_families,
            fourier_max_freq=fourier_max_freq,
            piecewise_num_knots=piecewise_num_knots,
            rbf_bandwidth=rbf_bandwidth,
            adaptive_knots=bool(adaptive_knots),
        )

        # Full KAN readout for every output dimension (scalar + mode/categorical).
        # Optional low-rank factorisation keeps params bounded when
        # max_target_width is large (e.g. high-cardinality categoricals).
        self._readout_rank = int(readout_rank) if readout_rank and int(readout_rank) > 0 else 0
        _cis = max(float(coeff_init_scale), 1e-6)
        if self._readout_rank > 0:
            rank = self._readout_rank
            self._coeff_basis = nn.Parameter(
                torch.randn(self.n_targets, m_factors, self.n_basis_families, rank, k_max) * _cis
            )
            self._coeff_readout = nn.Parameter(
                torch.randn(self.n_targets, m_factors, rank, self.max_target_width) * _cis
            )
        else:
            self._coeff = nn.Parameter(
                torch.randn(
                    self.n_targets, m_factors, self.n_basis_families, self.max_target_width, k_max
                )
                * _cis
            )
        self.base_weight = nn.Parameter(
            torch.zeros(self.n_targets, m_factors, self.max_target_width)
        )
        # Break symmetry: small random init so entropy loss gradient is non-zero
        # at initialization.  Without this, uniform softmax is a saddle point
        # and entropy regularization cannot differentiate basis families.
        self.basis_logits = nn.Parameter(
            torch.randn(self.n_features, m_factors, self.n_basis_families) * 0.5
        )
        self.register_buffer("_basis_mask", torch.ones(self.n_targets, m_factors, k_max))

        self.base_weight_limit = max(float(base_weight_limit), 0.0)

    @property
    def coeff(self) -> torch.Tensor:
        if self._readout_rank > 0:
            return self._coeff_basis
        return self._coeff

    @property
    def basis_mask(self) -> torch.Tensor:
        return self._basis_mask

    @torch.no_grad()
    def set_basis_mask(self, new_mask: torch.Tensor) -> None:
        if new_mask.shape != self._basis_mask.shape:
            raise ValueError(f"Mask shape mismatch: {new_mask.shape} vs {self._basis_mask.shape}")
        self._basis_mask.copy_(new_mask.to(self._basis_mask.device))

    def supports_allocation(self) -> bool:
        return False

    def allocation_width(self) -> int:
        return 0

    def basis_weights_feature(self) -> torch.Tensor:
        if self.basis_selection_mode == "uniform":
            return torch.full_like(self.basis_logits, 1.0 / float(self.n_basis_families))
        if self.basis_selection_mode == "off":
            weights = torch.zeros_like(self.basis_logits)
            weights[..., 0] = 1.0
            return weights
        if self.basis_selection_mode == "entmax15":
            return entmax15(self.basis_logits, dim=-1)
        return torch.softmax(self.basis_logits, dim=-1)

    def shared_basis(self, u: torch.Tensor) -> torch.Tensor:
        # Vectorized: u [B, m] -> basis [B, m, n_families, K] in one call.
        return self.basis.stacked(u)

    def _compute_phi_typed(
        self, u: torch.Tensor, u_pre: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Typed-feature phi: returns [B, n_targets, m_factors, max_target_width]."""
        # basis_vals: [B, m_factors, n_families, k_max]
        basis_vals = self.shared_basis(u)
        basis_weights_tgt = self.basis_weights_target()

        if self._readout_rank > 0:
            # Low-rank readout: decompose W[w,k] ≈ sum_r readout[r,w] * basis_coeff[r,k]
            # _coeff_basis: [n_t, m, n_fam, rank, k_max]
            masked_basis = self._coeff_basis * self._basis_mask.unsqueeze(2).unsqueeze(3)
            # rank_out: [B, n_t, m, n_fam, rank]
            rank_out = torch.einsum("tmfrk,bmfk->btmfr", masked_basis, basis_vals)
            # Weighted sum over families: [B, n_t, m, rank]
            spline_rank = (rank_out * basis_weights_tgt.unsqueeze(0).unsqueeze(-1)).sum(dim=3)
            # Project rank → max_w: [B, n_t, m, max_w]
            spline_out = torch.einsum("btmr,tmrw->btmw", spline_rank, self._coeff_readout)
        else:
            # Full-rank readout: _coeff [n_t, m, n_fam, max_w, k_max]
            masked_coeff = self._coeff * self._basis_mask.unsqueeze(2).unsqueeze(3)
            family_out = torch.einsum("tmfwk,bmfk->btmfw", masked_coeff, basis_vals)
            spline_out = (family_out * basis_weights_tgt.unsqueeze(0).unsqueeze(-1)).sum(dim=3)

        w_base = self.base_weight_limit * torch.tanh(self.base_weight)
        base_out = torch.einsum("tmw,bm->btmw", w_base, u_pre / self.u_tanh_scale)
        phi = base_out + spline_out  # [B, n_t, m, max_w]

        # Zero padding for features narrower than max_target_width
        if self._target_width_mask is not None:
            phi = phi * self._target_width_mask.unsqueeze(0).unsqueeze(2)
        return phi, {
            "basis_vals": basis_vals,
            "basis_weights_target": basis_weights_tgt,
            "base_weight_effective": w_base,
        }


# Retain imports and pickled models from pre-FG releases.
FGKANDecoder = FGDecoder


def build_decoder_from_config(
    config: Dict,
    preprocessor,
    device: torch.device,
    input_dim: Optional[int] = None,
    cond_dim_override: Optional[int] = None,
) -> FGDecoderBase:
    """Build the FG decoder variant selected in *config*.

    Parameters
    ----------
    input_dim : int, optional
        Override the trunk input dimension.  When ``None`` (default) the
        decoder uses ``z_dim + cond_dim`` derived from config / preprocessor.
    """
    meta = preprocessor.metadata
    assert meta is not None
    mcfg = config["model"]
    variant = normalize_variant(mcfg.get("variant", "fg"))
    if not hasattr(meta, "get_feature_specs"):
        raise ValueError(
            "FG decoders require typed feature specifications from the preprocessor metadata"
        )
    feature_specs = meta.get_feature_specs()
    if not feature_specs:
        raise ValueError("FG decoders require at least one typed feature specification")
    # Resolve m_factors="auto" → clamp(round(0.33 * n_features), 8, 48)
    raw_m = mcfg.get("m_factors", 16)
    if str(raw_m).strip().lower() in ("auto", "-1"):
        n_features = len(feature_specs)
        raw_m = max(8, min(48, int(round(0.33 * n_features))))

    common_kwargs = dict(
        z_dim=int(mcfg["z_dim"]),
        cond_dim=int(meta.cat_dim if cond_dim_override is None else cond_dim_override),
        input_dim=input_dim,
        d_out=meta.encoded_dim,
        cont_indices=meta.cont_indices,
        cat_groups=meta.cat_groups,
        m_factors=int(raw_m),
        trunk_hidden=int(mcfg.get("trunk_hidden", 128)),
        trunk_layers=int(mcfg.get("trunk_layers", 3)),
        private_noise_alpha=float(mcfg.get("private_noise_alpha", 0.02)),
        learnable_private_noise=bool(mcfg.get("learnable_private_noise", True)),
        gate_top_r=int(mcfg.get("gate_top_r", 4)),
        gate_init_mean=float(mcfg.get("gate_init_mean", -1.0)),
        gate_init_std=float(mcfg.get("gate_init_std", 0.1)),
        trunk_skip=bool(mcfg.get("trunk_skip", True)),
        trunk_skip_init_scale=float(mcfg.get("trunk_skip_init_scale", 0.25)),
        u_pre_layernorm=bool(mcfg.get("u_pre_layernorm", True)),
        u_tanh_scale=float(mcfg.get("u_tanh_scale", 2.0)),
        disable_gate=bool(mcfg.get("disable_gate", False)),
        disable_allocation=bool(mcfg.get("disable_allocation", True)),
        dynamic_gate=bool(mcfg.get("dynamic_gate", False)),
        feature_specs=feature_specs,
        support_mode=str(mcfg.get("support_mode", "sigmoid")),
        support_init_logit=float(mcfg.get("support_init_logit", 0.0)),
        support_tau=float(mcfg.get("support_tau", 0.5)),
        support_hard_eval=bool(mcfg.get("support_hard_eval", True)),
        support_threshold_eval=float(mcfg.get("support_threshold_eval", 0.5)),
        strength_init_mean=float(mcfg.get("strength_init_mean", 0.0)),
        strength_init_std=float(mcfg.get("strength_init_std", 0.2)),
        basis_families=mcfg.get("basis_families", list(BASIS_FAMILY_NAMES)),
        basis_selection_mode=str(mcfg.get("basis_selection_mode", "softmax")),
        support_topk=int(mcfg.get("support_topk", 0)),
    )
    if variant == "fg":
        decoder = FGDecoder(
            **common_kwargs,
            k_max=int(mcfg["k_max"]),
            base_weight_limit=float(mcfg.get("base_weight_limit", 0.5)),
            fourier_max_freq=mcfg.get("fourier_max_freq"),
            piecewise_num_knots=mcfg.get("piecewise_num_knots"),
            rbf_bandwidth=mcfg.get("rbf_bandwidth"),
            adaptive_knots=bool(mcfg.get("adaptive_knots", False)),
            readout_rank=int(mcfg.get("readout_rank", 4)),
            coeff_init_scale=float(mcfg.get("coeff_init_scale", 0.02)),
        )
    elif variant == "fgmlp":
        decoder = FGMLPDecoder(
            **common_kwargs,
            mlp_head_hidden=int(mcfg.get("mlp_head_hidden", 8)),
        )
    else:
        raise ValueError(f"Unsupported model.variant: {variant}")

    # Optional cross-factor attention
    fa_cfg = mcfg.get("factor_attention")
    if fa_cfg is not None and bool(fa_cfg.get("enabled", True)):
        decoder.enable_factor_attention(
            n_heads=int(fa_cfg.get("n_heads", 2)),
            residual_scale=float(fa_cfg.get("residual_scale", 0.1)),
        )

    # Optional Residual Covariance Mixing
    rcm_cfg = mcfg.get("rcm")
    if rcm_cfg is not None and bool(rcm_cfg.get("enabled", True)):
        decoder.enable_rcm(
            hidden_mult=float(rcm_cfg.get("hidden_mult", 1.5)),
            n_layers=int(rcm_cfg.get("n_layers", 2)),
            dropout=float(rcm_cfg.get("dropout", 0.05)),
            alpha_init=float(rcm_cfg.get("alpha_init", 0.1)),
            full_feature=bool(rcm_cfg.get("full_feature", False)),
            bottleneck=int(rcm_cfg.get("bottleneck", 0)),
        )

    # Optional Output Refinement Block (ORB)
    orb_cfg = mcfg.get("output_refinement")
    if orb_cfg is not None and bool(orb_cfg.get("enabled", True)):
        decoder.enable_output_refinement(
            hidden_mult=float(orb_cfg.get("hidden_mult", 2.0)),
            n_layers=int(orb_cfg.get("n_layers", 2)),
            dropout=float(orb_cfg.get("dropout", 0.05)),
            alpha_init=float(orb_cfg.get("alpha_init", 0.1)),
        )

    return decoder.to(device)
