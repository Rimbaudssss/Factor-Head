"""Mixed Gaussian + Multinomial diffusion for tabular data.

Paper-faithful implementation of the TabDDPM diffusion process:
  * Numerical features: standard Gaussian diffusion (epsilon parametrization, MSE loss).
  * Categorical features: multinomial diffusion in log-space (x0 parametrization,
    variational-bound stochastic loss).

Reference: Kotelnikov et al., "TabDDPM: Modelling Tabular Data with Diffusion
Models", ICML 2023.  Code adapted from
``https://github.com/yandex-research/tab-ddpm/blob/main/tab_ddpm/gaussian_multinomial_diffsuion.py``
with simplifications and integration into the FG-KAN codebase.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS = 1e-30


# ------------------------------------------------------------------ #
#  Log-space arithmetic                                               #
# ------------------------------------------------------------------ #

def log_add_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(exp(a) + exp(b))."""
    mx = torch.maximum(a, b)
    return mx + torch.log(torch.exp(a - mx) + torch.exp(b - mx))


def log_1_min_a(a: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(a)) for a < 0."""
    return torch.log1p(-torch.exp(a) + _EPS)


def sum_except_batch(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), -1).sum(dim=-1)


def mean_flat(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=list(range(1, x.ndim)))


# ------------------------------------------------------------------ #
#  Index / one-hot conversion                                         #
# ------------------------------------------------------------------ #

def index_to_log_onehot(
    x_int: torch.Tensor,
    num_classes: np.ndarray,
    slices: List[np.ndarray],
) -> torch.Tensor:
    """Convert integer category indices → log one-hot in concatenated space.

    Parameters
    ----------
    x_int : [B, num_cat_features] long tensor of class indices per feature.
    num_classes : 1-D array [K1, K2, …, Km].
    slices : list of index ranges in the *concatenated* one-hot space.

    Returns
    -------
    log_onehot : [B, sum(num_classes)] log-probabilities.
    """
    B = x_int.size(0)
    total_dim = int(num_classes.sum())
    log_onehot = torch.full((B, total_dim), math.log(_EPS), device=x_int.device)
    for i, sl in enumerate(slices):
        sl_t = torch.from_numpy(sl).to(x_int.device)
        idx = x_int[:, i].clamp(0, len(sl) - 1).long()
        cols = sl_t[idx]                           # [B]
        log_onehot[torch.arange(B, device=x_int.device), cols] = 0.0
    return log_onehot


def ohe_to_categories(
    ohe: torch.Tensor,
    num_classes: np.ndarray,
) -> torch.Tensor:
    """Convert concatenated one-hot → integer category indices.

    Parameters
    ----------
    ohe : [B, sum(num_classes)]
    num_classes : [K1, K2, …, Km]

    Returns
    -------
    cat : [B, m]
    """
    B = ohe.size(0)
    m = len(num_classes)
    cat = torch.zeros(B, m, device=ohe.device, dtype=torch.long)
    offset = 0
    for i, K in enumerate(num_classes):
        cat[:, i] = ohe[:, offset: offset + K].argmax(dim=1)
        offset += K
    return cat


def sliced_logsumexp(
    x: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Per-group logsumexp, expanded back to full dimension.

    Parameters
    ----------
    x : [B, sum(num_classes)]
    offsets : [m+1] cumulative offsets [0, K1, K1+K2, …, total]

    Returns
    -------
    out : [B, sum(num_classes)] with each slice filled by its logsumexp.
    """
    out = torch.zeros_like(x)
    for i in range(len(offsets) - 1):
        st, ed = int(offsets[i]), int(offsets[i + 1])
        lse = x[:, st:ed].logsumexp(dim=1, keepdim=True)
        out[:, st:ed] = lse.expand_as(x[:, st:ed])
    return out


# ------------------------------------------------------------------ #
#  MultinomialDiffusion                                               #
# ------------------------------------------------------------------ #

class MultinomialDiffusion(nn.Module):
    """Multinomial diffusion for categorical features (log-space, x0-parametrization).

    Shares the same beta schedule as the companion GaussianDiffusion.
    All operations work in log-probability space.
    """

    def __init__(
        self,
        num_classes: np.ndarray,
        alphas: torch.Tensor,
        alpha_bar: torch.Tensor,
    ) -> None:
        super().__init__()
        self.num_classes_np = num_classes.copy()
        self.num_timesteps = len(alphas)

        device = alphas.device

        # Per-class expanded num_classes: [K1 repeated K1 times, K2 repeated K2 times, …]
        self.register_buffer(
            "num_classes_expanded",
            torch.from_numpy(
                np.concatenate([num_classes[i].repeat(num_classes[i]) for i in range(len(num_classes))])
            ).float().to(device),
        )

        # Slices for indexing each feature's block in the concatenated one-hot vector
        offsets_np = np.cumsum(num_classes)
        self.slices_for_classes = [np.arange(num_classes[0])]
        for i in range(1, len(offsets_np)):
            self.slices_for_classes.append(np.arange(offsets_np[i - 1], offsets_np[i]))
        self.register_buffer(
            "offsets",
            torch.from_numpy(np.append([0], offsets_np)).long().to(device),
        )

        # Log-space schedule buffers
        log_alpha = torch.log(alphas.double()).float()
        log_cumprod_alpha = torch.log(alpha_bar.double()).float()
        log_1_min_alpha = log_1_min_a(log_alpha)
        log_1_min_cumprod_alpha = log_1_min_a(log_cumprod_alpha)

        self.register_buffer("log_alpha", log_alpha.to(device))
        self.register_buffer("log_cumprod_alpha", log_cumprod_alpha.to(device))
        self.register_buffer("log_1_min_alpha", log_1_min_alpha.to(device))
        self.register_buffer("log_1_min_cumprod_alpha", log_1_min_cumprod_alpha.to(device))

        # Importance sampling history
        self.register_buffer("Lt_history", torch.zeros(self.num_timesteps, device=device))
        self.register_buffer("Lt_count", torch.zeros(self.num_timesteps, device=device))

    # ---- forward diffusion -------------------------------------------

    def q_pred(self, log_x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """q(x_t | x_0) in log-space: alpha_bar * x_0 + (1 - alpha_bar) / K."""
        log_ab = self.log_cumprod_alpha[t].unsqueeze(-1)          # [B,1]
        log_1_min_ab = self.log_1_min_cumprod_alpha[t].unsqueeze(-1)
        return log_add_exp(
            log_x_start + log_ab,
            log_1_min_ab - torch.log(self.num_classes_expanded),
        )

    def q_pred_one_timestep(self, log_x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """q(x_t | x_{t-1}) in log-space."""
        log_a = self.log_alpha[t].unsqueeze(-1)
        log_1_min_a = self.log_1_min_alpha[t].unsqueeze(-1)
        return log_add_exp(
            log_x_t + log_a,
            log_1_min_a - torch.log(self.num_classes_expanded),
        )

    def q_sample(self, log_x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Sample from q(x_t | x_0) via Gumbel-argmax."""
        log_probs = self.q_pred(log_x_start, t)
        return self.log_sample_categorical(log_probs)

    # ---- reverse posterior q(x_{t-1} | x_t, x_0) --------------------

    def q_posterior(
        self,
        log_x_start: torch.Tensor,
        log_x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """q(x_{t-1} | x_t, x_0) via Bayes' rule in log-space."""
        t_minus_1 = (t - 1).clamp(min=0)
        log_ev = self.q_pred(log_x_start, t_minus_1)

        # At t=0, use x_0 directly
        t_bc = t.unsqueeze(-1).expand_as(log_ev).float()
        log_ev = torch.where(t_bc == 0, log_x_start, log_ev)

        unnormed = log_ev + self.q_pred_one_timestep(log_x_t, t)
        return unnormed - sliced_logsumexp(unnormed, self.offsets)

    # ---- model prediction --------------------------------------------

    def predict_start(self, model_out: torch.Tensor) -> torch.Tensor:
        """Convert raw model output to log x_0 predictions (log_softmax per group)."""
        log_pred = torch.empty_like(model_out)
        for sl in self.slices_for_classes:
            sl_t = torch.from_numpy(sl).to(model_out.device)
            log_pred[:, sl_t] = F.log_softmax(model_out[:, sl_t], dim=1)
        return log_pred

    def p_pred(
        self,
        model_out: torch.Tensor,
        log_x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predicted reverse transition p(x_{t-1} | x_t)."""
        log_x_recon = self.predict_start(model_out)
        return self.q_posterior(log_x_start=log_x_recon, log_x_t=log_x_t, t=t)

    # ---- sampling ----------------------------------------------------

    def log_sample_categorical(self, logits: torch.Tensor) -> torch.Tensor:
        """Gumbel-argmax sampling per categorical group → log one-hot."""
        full_sample = []
        for sl in self.slices_for_classes:
            sl_t = torch.from_numpy(sl).to(logits.device)
            group_logits = logits[:, sl_t]
            uniform = torch.rand_like(group_logits)
            gumbel = -torch.log(-torch.log(uniform + _EPS) + _EPS)
            sample = (gumbel + group_logits).argmax(dim=1)
            full_sample.append(sample.unsqueeze(1))
        full_sample = torch.cat(full_sample, dim=1)           # [B, m]
        return index_to_log_onehot(full_sample, self.num_classes_np, self.slices_for_classes)

    @torch.no_grad()
    def p_sample(
        self,
        model_out: torch.Tensor,
        log_x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """One reverse step: sample x_{t-1} ~ p(x_{t-1} | x_t)."""
        log_probs = self.p_pred(model_out, log_x_t, t)
        return self.log_sample_categorical(log_probs)

    # ---- loss --------------------------------------------------------

    def multinomial_kl(self, log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        """KL(p || q) summed over all classes (batch kept)."""
        kl = (log_p.exp() * (log_p - log_q)).sum(dim=1)
        return kl

    def kl_prior(self, log_x_start: torch.Tensor) -> torch.Tensor:
        """KL(q(x_T | x_0) || Uniform)."""
        B = log_x_start.size(0)
        ones = torch.ones(B, device=log_x_start.device, dtype=torch.long)
        log_qxT = self.q_pred(log_x_start, (self.num_timesteps - 1) * ones)
        log_uniform = -torch.log(self.num_classes_expanded).unsqueeze(0).expand_as(log_qxT)
        return sum_except_batch(self.multinomial_kl(log_qxT, log_uniform))

    def compute_Lt(
        self,
        model_out: torch.Tensor,
        log_x_start: torch.Tensor,
        log_x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Loss L_t for multinomial diffusion (KL or decoder NLL at t=0)."""
        log_true = self.q_posterior(log_x_start, log_x_t, t)
        log_model = self.p_pred(model_out, log_x_t, t)
        kl = self.multinomial_kl(log_true, log_model)
        kl = sum_except_batch(kl)
        # At t=0: use decoder NLL instead of KL
        decoder_nll = -sum_except_batch(log_x_start.exp() * log_model)
        mask = (t == 0).float()
        return mask * decoder_nll + (1.0 - mask) * kl

    def multinomial_loss(
        self,
        model_out: torch.Tensor,
        log_x_start: torch.Tensor,
        log_x_t: torch.Tensor,
        t: torch.Tensor,
        pt: torch.Tensor,
    ) -> torch.Tensor:
        """VB stochastic loss (importance-weighted)."""
        kl = self.compute_Lt(model_out, log_x_start, log_x_t, t)
        kl_prior = self.kl_prior(log_x_start)
        loss = kl / pt + kl_prior
        return loss


# ------------------------------------------------------------------ #
#  Mixed loss & sampling                                              #
# ------------------------------------------------------------------ #

def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """Index into ``a`` with ``t`` and reshape for broadcasting."""
    out = a[t]
    while out.ndim < len(x_shape):
        out = out.unsqueeze(-1)
    return out


def mixed_forward_and_loss(
    model: "FGDDPMModel",
    x_0: torch.Tensor,
    cond: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Paper-faithful mixed loss for TabDDPM.

    1. Sample uniform timestep t.
    2. Add Gaussian noise to numerical features.
    3. Apply multinomial forward to categorical features (in log-space).
    4. Concatenate and feed to denoiser.
    5. Compute MSE loss for numerical, VB loss for categorical.

    Parameters
    ----------
    model : FGDDPMModel with ``_multi_diff`` (MultinomialDiffusion) set up.
    x_0 : [B, D] encoded data.
    cond : [B, cond_dim] optional conditioning.

    Returns
    -------
    total_loss, info_dict
    """
    B = x_0.size(0)
    device = x_0.device
    diff = model.diffusion
    multi = model._multi_diff
    n_num = model._num_numerical
    n_cat_total = model._num_cat_total
    cat_groups = model._cat_groups
    cont_indices = model._cont_indices

    # Uniform timestep
    t = torch.randint(0, diff.T, (B,), device=device)
    pt = torch.ones(B, device=device, dtype=torch.float32) / float(diff.T)

    # Split x_0 into numerical and categorical parts
    x_num = x_0[:, cont_indices] if n_num > 0 else x_0[:, :0]
    # Normalise numerical part
    if n_num > 0:
        x_num_n = (x_num - model._x_mean[:n_num]) / model._x_std[:n_num]
    else:
        x_num_n = x_num

    # Build integer categories from one-hot groups
    if n_cat_total > 0:
        cat_int_list = []
        for g in cat_groups:
            g_t = torch.tensor(g, device=device, dtype=torch.long)
            cat_int_list.append(x_0[:, g_t].argmax(dim=1))
        x_cat_int = torch.stack(cat_int_list, dim=1)            # [B, m]
        log_x_cat = index_to_log_onehot(x_cat_int, multi.num_classes_np, multi.slices_for_classes)
    else:
        log_x_cat = x_0[:, :0]
        x_cat_int = None

    # Forward noise
    x_num_t = x_num_n
    noise = None
    if n_num > 0:
        noise = torch.randn_like(x_num_n)
        sqrt_ab = diff.sqrt_alpha_bar[t].unsqueeze(-1)
        sqrt_omab = diff.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        x_num_t = sqrt_ab * x_num_n + sqrt_omab * noise

    log_x_cat_t = log_x_cat
    if n_cat_total > 0:
        log_x_cat_t = multi.q_sample(log_x_cat, t)

    # Denoiser input: cat(x_num_t, log_x_cat_t)
    x_in = torch.cat([x_num_t, log_x_cat_t], dim=1)
    # Feed through denoiser
    model_out, aux = model.denoiser(x_in, t, cond=cond)

    model_out_num = model_out[:, :n_num]
    model_out_cat = model_out[:, n_num:]

    # Losses
    loss_gauss = torch.zeros(1, device=device)
    loss_multi = torch.zeros(1, device=device)

    if n_num > 0:
        # Epsilon MSE for numerical
        loss_gauss = F.mse_loss(model_out_num, noise, reduction="none").mean(dim=1)

    if n_cat_total > 0:
        # VB stochastic for categorical
        loss_multi = multi.multinomial_loss(
            model_out_cat, log_x_cat, log_x_cat_t, t, pt,
        ) / max(1, len(multi.num_classes_np))

    # Compute x_0_pred for numerical features (used by stats_match in training loop)
    if n_num > 0:
        sqrt_ab = diff.sqrt_alpha_bar[t].unsqueeze(-1)
        sqrt_omab = diff.sqrt_one_minus_alpha_bar[t].unsqueeze(-1)
        x_0_pred_n = (x_num_t - sqrt_omab * model_out_num) / sqrt_ab.clamp(min=1e-8)
        # Denormalize to data space
        x_0_pred_data = x_0_pred_n * model._x_std[:n_num] + model._x_mean[:n_num]
        aux["_stats_x0_pred"] = x_0_pred_data
    aux["_stats_t"] = t

    total = loss_gauss.mean() + loss_multi.mean()
    return total, {
        "loss_total": float(total.detach().item()),
        "mse": float(loss_gauss.mean().detach().item()),
        "multi_vb": float(loss_multi.mean().detach().item()),
    }, aux


@torch.no_grad()
def mixed_sample(
    model: "FGDDPMModel",
    n: int,
    device: torch.device,
    cond: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mixed reverse sampling: Gaussian for numerical, multinomial for categorical.

    Returns
    -------
    samples : [n, D] in original encoded space (denormalised numerical + one-hot categorical).
    """
    diff = model.diffusion
    multi = model._multi_diff
    n_num = model._num_numerical
    n_cat_total = model._num_cat_total
    cat_groups = model._cat_groups
    cont_indices = model._cont_indices

    # Start from noise
    z_num = torch.randn(n, n_num, device=device) if n_num > 0 else torch.zeros(n, 0, device=device)
    if n_cat_total > 0:
        uniform_logits = torch.zeros(n, n_cat_total, device=device)
        log_z_cat = multi.log_sample_categorical(uniform_logits)
    else:
        log_z_cat = torch.zeros(n, 0, device=device)

    for i in reversed(range(diff.T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)

        # Denoiser input
        x_in = torch.cat([z_num, log_z_cat], dim=1)
        model_out, _ = model.denoiser(x_in, t, cond=cond)

        model_out_num = model_out[:, :n_num]
        model_out_cat = model_out[:, n_num:]

        # Gaussian reverse step for numerical
        if n_num > 0:
            # Predict x_0 from eps
            x_0_pred = diff.predict_x0_from_eps(z_num, t, model_out_num)
            x_0_pred = model._clip_x0_num(x_0_pred)
            if i > 0:
                mean, log_var = diff.q_posterior_mean_variance(x_0_pred, z_num, t)
                z_num = mean + (0.5 * log_var).exp() * torch.randn_like(z_num)
            else:
                z_num = x_0_pred

        # Multinomial reverse step for categorical
        if n_cat_total > 0:
            log_z_cat = multi.p_sample(model_out_cat, log_z_cat, t)

    # Assemble output in original encoded layout
    D = n_num + n_cat_total
    out = torch.zeros(n, D, device=device)

    # Denormalise numerical
    if n_num > 0:
        out[:, :n_num] = z_num * model._x_std[:n_num] + model._x_mean[:n_num]

    # Convert log one-hot → hard one-hot for categorical
    if n_cat_total > 0:
        z_ohe = torch.exp(log_z_cat).round()
        out[:, n_num:] = z_ohe

    # Re-order to original encoded layout if needed
    # (internal_ddpm always has cont first, then cat — matches our layout)
    return out
