from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def d_adv_loss(
    real_scores: torch.Tensor, fake_scores: torch.Tensor, loss_type: str = "hinge"
) -> torch.Tensor:
    loss_type = loss_type.lower()
    if loss_type == "hinge":
        return (F.relu(1.0 - real_scores) + F.relu(1.0 + fake_scores)).mean()
    if loss_type == "nonsat":
        return (F.softplus(-real_scores) + F.softplus(fake_scores)).mean()
    if loss_type == "wgan":
        return fake_scores.mean() - real_scores.mean()
    raise ValueError(f"Unsupported GAN loss type: {loss_type}")


def g_adv_loss(fake_scores: torch.Tensor, loss_type: str = "hinge") -> torch.Tensor:
    loss_type = loss_type.lower()
    if loss_type == "hinge":
        return -fake_scores.mean()
    if loss_type == "nonsat":
        return F.softplus(-fake_scores).mean()
    if loss_type == "wgan":
        return -fake_scores.mean()
    raise ValueError(f"Unsupported GAN loss type: {loss_type}")


def r1_penalty(real_scores: torch.Tensor, real_inputs: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(
        outputs=real_scores.sum(),
        inputs=real_inputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return grad.pow(2).view(grad.size(0), -1).sum(dim=1).mean()


def gradient_penalty(
    discriminator,
    real_x: torch.Tensor,
    fake_x: torch.Tensor,
    cond: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    batch = real_x.size(0)
    eps = torch.rand(batch, 1, device=real_x.device)
    while eps.dim() < real_x.dim():
        eps = eps.unsqueeze(-1)
    inter = eps * real_x + (1 - eps) * fake_x
    inter.requires_grad_(True)
    inter_scores = discriminator(inter, cond=cond)
    grad = torch.autograd.grad(
        outputs=inter_scores.sum(),
        inputs=inter,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norm = grad.view(batch, -1).norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


def smoothness_loss(
    coeff: Optional[torch.Tensor], basis_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """L_smooth = lambda_s * sum_{j,k} ||D2(c_{j,k} * mask_{j,k})||^2.

    Supports both per-family KAN coefficients ``[n_t, m, n_families, max_w, k_max]``
    and legacy shared coefficients ``[n_t, m, max_w, k_max]``.
    Basis masks have shape ``[n_t, m, k_max]``.
    """
    if coeff is None or basis_mask is None:
        device = (
            coeff.device
            if coeff is not None
            else (basis_mask.device if basis_mask is not None else "cpu")
        )
        return torch.zeros((), device=device)
    if coeff.ndim == 5 and basis_mask.ndim == 3:
        # Per-family KAN coeff: [n_t, m, n_families, max_w, k_max]
        # basis_mask: [n_t, m, k_max] -> [n_t, m, 1, 1, k_max]
        if coeff.shape[-1] != basis_mask.shape[-1]:
            return torch.zeros((), device=coeff.device, dtype=coeff.dtype)
        c = coeff * basis_mask.unsqueeze(2).unsqueeze(3)
        if c.size(-1) < 3:
            return torch.zeros((), device=c.device, dtype=c.dtype)
        d2 = c[..., 2:] - 2.0 * c[..., 1:-1] + c[..., :-2]
        n_t, m, n_f, w, _ = c.shape
        return d2.pow(2).sum() / max(1, n_t * m * n_f * w)
    if coeff.ndim != 4 or basis_mask.ndim != 3:
        raise ValueError(
            f"smoothness_loss expects typed-feature tensors, got coeff={tuple(coeff.shape)} "
            f"basis_mask={tuple(basis_mask.shape)}"
        )
    # Only KAN heads have spectral coefficients on the last axis:
    #   KAN coeff = [n_t, m, max_w, k_max], basis_mask = [n_t, m, k_max]
    # MLP heads use hidden-width masking instead:
    #   MLP coeff = [n_t, m, hidden, max_w], basis_mask = [n_t, m, hidden]
    # so smoothness is not defined there and must be skipped.
    if coeff.shape[-1] != basis_mask.shape[-1]:
        return torch.zeros((), device=coeff.device, dtype=coeff.dtype)
    c = coeff * basis_mask.unsqueeze(2)
    if c.size(-1) < 3:
        return torch.zeros((), device=c.device, dtype=c.dtype)
    d2 = c[..., 2:] - 2.0 * c[..., 1:-1] + c[..., :-2]
    return d2.pow(2).sum() / max(1, c.size(0) * c.size(1) * c.size(2))


def gate_binarization_loss(gates: torch.Tensor) -> torch.Tensor:
    """
    Penalize indecisive gates around 0.5.
    gates * (1 - gates) is maximized at 0.5 and minimized near 0 / 1.
    """
    return (gates * (1.0 - gates)).mean()


def support_sparsity_loss(support_probs: torch.Tensor) -> torch.Tensor:
    """L1 penalty on support probabilities to encourage sparsity.

    support_probs: [n_features, m_factors] — values in (0, 1).
    """
    return support_probs.abs().mean()


def support_binarization_loss(support_probs: torch.Tensor) -> torch.Tensor:
    """Penalize support probabilities away from {0, 1}.

    support_probs * (1 - support_probs) is maximal at 0.5.
    """
    return (support_probs * (1.0 - support_probs)).mean()


def basis_entropy_loss(basis_weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Penalize high-entropy basis mixtures to encourage identifiable family selection."""
    probs = basis_weights.clamp_min(eps)
    return -(probs * probs.log()).sum(dim=-1).mean()


def factor_decorrelation_loss(u: torch.Tensor) -> torch.Tensor:
    """
    Penalize only cross-covariances between factors.

    This decorrelates dimensions of u without forcing each bounded tanh
    coordinate to have unit variance.
    """
    bsz, m = u.shape
    if bsz < 2:
        return torch.zeros((), device=u.device, dtype=u.dtype)
    uc = u - u.mean(dim=0, keepdim=True)
    cov = (uc.t() @ uc) / (bsz - 1)
    off_diag = cov - torch.diag_embed(torch.diagonal(cov))
    return off_diag.pow(2).sum() / max(1, m * (m - 1))


def generator_regularization(
    coeff: Optional[torch.Tensor],
    basis_mask: Optional[torch.Tensor],
    gate_values: torch.Tensor,
    u: torch.Tensor,
    lambda_smooth: float,
    lambda_gate: float,
    lambda_gate_bin: float,
    lambda_decorr: float,
    support_probs: Optional[torch.Tensor] = None,
    lambda_support_sparse: float = 0.0,
    lambda_support_binary: float = 0.0,
    basis_weights: Optional[torch.Tensor] = None,
    lambda_basis_entropy: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if lambda_smooth > 0:
        l_s = smoothness_loss(coeff, basis_mask) * lambda_smooth
    else:
        if coeff is not None:
            l_s = torch.zeros((), device=coeff.device, dtype=coeff.dtype)
        elif basis_mask is not None:
            l_s = torch.zeros((), device=basis_mask.device, dtype=basis_mask.dtype)
        else:
            l_s = torch.zeros(())
    l_g = gate_values.abs().mean() * lambda_gate
    l_gb = gate_binarization_loss(gate_values) * lambda_gate_bin
    l_d = factor_decorrelation_loss(u) * lambda_decorr

    # Support losses
    dev = u.device
    l_ss = torch.zeros((), device=dev)
    l_sb = torch.zeros((), device=dev)
    if support_probs is not None:
        if lambda_support_sparse > 0:
            l_ss = support_sparsity_loss(support_probs) * lambda_support_sparse
        if lambda_support_binary > 0:
            l_sb = support_binarization_loss(support_probs) * lambda_support_binary

    l_be = torch.zeros((), device=dev)
    if basis_weights is not None and lambda_basis_entropy > 0:
        l_be = basis_entropy_loss(basis_weights) * lambda_basis_entropy

    total = l_s + l_g + l_gb + l_d + l_ss + l_sb + l_be
    return total, {
        "lossG_smooth": float(l_s.detach().item()),
        "lossG_gate": float(l_g.detach().item()),
        "lossG_gate_bin": float(l_gb.detach().item()),
        "lossG_decorr": float(l_d.detach().item()),
        "lossG_support_sparse": float(l_ss.detach().item()),
        "lossG_support_binary": float(l_sb.detach().item()),
        "lossG_basis_entropy": float(l_be.detach().item()),
        "reg_smooth": float(l_s.detach().item()),
        "reg_gate": float(l_g.detach().item()),
        "reg_gate_bin": float(l_gb.detach().item()),
        "reg_decorr": float(l_d.detach().item()),
        "reg_support_sparse": float(l_ss.detach().item()),
        "reg_support_binary": float(l_sb.detach().item()),
        "reg_basis_entropy": float(l_be.detach().item()),
        "reg_total": float(total.detach().item()),
    }


# ------------------------------------------------------------------ #
#  VAE losses                                                         #
# ------------------------------------------------------------------ #


def vae_kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0,I)), summed over z_dim, averaged over batch.

    Matches the original TVAE: ``KLD = -0.5 * sum(1+logvar-mu^2-exp(logvar))``
    divided by ``batch_size`` (NOT by ``z_dim``).
    """
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()


def vae_recon_loss(
    cont_raw: torch.Tensor,
    cont_target: torch.Tensor,
    cat_logits_list: List[torch.Tensor],
    cat_target_groups: List[torch.Tensor],
    sigma: Optional[torch.Tensor] = None,
    recon_per_feature: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Reconstruction loss for the FG-VAE (paper-faithful TVAE style).

    Parameters
    ----------
    cont_raw : [batch, n_cont]  predicted continuous values (raw, *before* tanh).
    cont_target : [batch, n_cont]  ground-truth encoded continuous values.
    cat_logits_list : list of [batch, group_size]  per-group raw logits.
    cat_target_groups : list of [batch, group_size]  per-group one-hot targets.
    sigma : [n_cont] optional learnable per-feature standard deviation.
        When provided, uses the official TVAE Gaussian NLL with tanh activation:
        ``(target - tanh(raw))^2 / (2*sigma^2) + log(sigma)``, summed over
        features, averaged over the batch.

    Returns
    -------
    total : scalar tensor
    info : dict with per-component losses
    """
    # Continuous: official TVAE Gaussian NLL with tanh activation
    if cont_raw.numel() > 0:
        _reduce = "mean" if recon_per_feature else "sum"
        if sigma is not None:
            eq = cont_target - torch.tanh(cont_raw)
            per_elem = eq.pow(2) / (2.0 * sigma.pow(2)) + torch.log(sigma)
            mse = (
                per_elem.mean(dim=1).mean(dim=0)
                if recon_per_feature
                else per_elem.sum(dim=1).mean(dim=0)
            )
        else:
            mse = F.mse_loss(cont_raw, cont_target, reduction="none")
            mse = mse.mean(dim=1).mean(dim=0) if recon_per_feature else mse.sum(dim=1).mean(dim=0)
    else:
        mse = torch.zeros((), device=cont_raw.device)

    # Categorical: cross-entropy per group, summed (not averaged) over groups
    ce_sum = torch.zeros((), device=cont_raw.device)
    for logits, target_onehot in zip(cat_logits_list, cat_target_groups):
        target_idx = torch.argmax(target_onehot, dim=-1)
        ce_sum = ce_sum + F.cross_entropy(logits, target_idx)
    ce = ce_sum

    total = mse + ce
    return total, {
        "recon_mse": float(mse.detach().item()),
        "recon_ce": float(ce.detach().item()),
        "recon_total": float(total.detach().item()),
    }


def vae_loss(
    cont_raw: torch.Tensor,
    cont_target: torch.Tensor,
    cat_logits_list: List[torch.Tensor],
    cat_target_groups: List[torch.Tensor],
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    loss_factor: float = 1.0,
    sigma: Optional[torch.Tensor] = None,
    recon_per_feature: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combined VAE ELBO loss = loss_factor * recon + beta * KL."""
    recon, info = vae_recon_loss(
        cont_raw,
        cont_target,
        cat_logits_list,
        cat_target_groups,
        sigma=sigma,
        recon_per_feature=recon_per_feature,
    )
    kl = vae_kl_loss(mu, logvar)
    total = loss_factor * recon + beta * kl
    info["kl"] = float(kl.detach().item())
    info["beta"] = beta
    info["loss_factor"] = loss_factor
    info["loss_total"] = float(total.detach().item())
    return total, info


# ------------------------------------------------------------------ #
#  DDPM losses                                                        #
# ------------------------------------------------------------------ #


def ddpm_denoise_loss(
    eps_pred: torch.Tensor,
    eps: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Simple MSE denoising loss for DDPM: ||eps_pred - eps||^2."""
    mse = F.mse_loss(eps_pred, eps)
    info = {"mse": float(mse.detach().item())}
    return mse, info
