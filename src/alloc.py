from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass
class AllocationConfig:
    k_min: int
    k_max: int
    b_total: int
    ema_beta: float = 0.9
    gate_off_threshold: float = 0.05


class BasisAllocator:
    """
    Adaptive basis allocation with fixed tensor shapes.
    Keeps Kmax fixed and updates a prefix mask per edge (j, k):
      mask[j, k, t] = 1 if t < K_{j,k} else 0

    Interaction with support-identifiable gates:
      - ``gate_values`` passed to :meth:`allocate` already equals
        ``support × strength`` (effective feature-factor gate).
      - Support decides **whether** a feature depends on a factor.
      - Allocation decides **how much basis capacity** to give when
        the dependency exists (gate > threshold).
      - Edges where support ≈ 0 will naturally receive minimal basis
        budget because their gate value is near zero.
    """

    def __init__(self, d_out: int, m_factors: int, config: AllocationConfig, device: torch.device):
        self.d_out = d_out
        self.m_factors = m_factors
        self.config = config
        self.device = device
        self.importance_ema = torch.zeros(d_out, m_factors, device=device)
        self.last_k = torch.full((d_out, m_factors), config.k_min, device=device, dtype=torch.long)

    @torch.no_grad()
    def update_importance(self, coeff_grad: torch.Tensor) -> None:
        """
        coeff_grad: [d, m, max_w, Kmax]   — typed-feature KAN mode (4-D)
                 or [d, m, h, max_w]      — typed-feature MLP mode (4-D)
        I_{j,k} <- EMA(||grad c_{j,k}||_2)
        """
        g = coeff_grad.detach()
        if g.ndim == 4:
            # Aggregate over the inner (width / hidden) dimension first
            g = torch.linalg.norm(g, dim=2)  # [d, m, Kmax or max_w]
        grad_norm = torch.linalg.norm(g, dim=-1)  # [d, m]
        beta = self.config.ema_beta
        self.importance_ema.mul_(beta).add_(grad_norm, alpha=1.0 - beta)

    @torch.no_grad()
    def allocate(self, gate_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        gate_values: [d, m], g_{j,k} = sigmoid(a_{j,k}).
        Returns:
          K: [d, m] integer allocation
          mask: [d, m, Kmax] float mask
        """
        cfg = self.config
        k_min, k_max, budget = cfg.k_min, cfg.k_max, int(cfg.b_total)
        K = torch.zeros(self.d_out, self.m_factors, dtype=torch.long, device=self.device)

        gate_values = gate_values.detach()
        weights = self.importance_ema * gate_values
        active = gate_values >= cfg.gate_off_threshold

        if active.sum() == 0:
            flat_idx = torch.argmax(gate_values.view(-1)).item()
            active.view(-1)[flat_idx] = True

        active_count = int(active.sum().item())
        if budget <= 0:
            mask = self.k_to_mask(K, k_max)
            self.last_k = K
            return K, mask

        min_required = active_count * k_min
        if min_required > budget:
            # Keep only strongest edges active under the budget.
            keep_edges = max(1, budget // max(1, k_min))
            scores = weights.view(-1)
            topk = torch.topk(scores, k=keep_edges, largest=True).indices
            new_active = torch.zeros_like(scores, dtype=torch.bool)
            new_active[topk] = True
            active = new_active.view(self.d_out, self.m_factors)
            active_count = int(active.sum().item())
            min_required = active_count * k_min

        K[active] = k_min
        remaining = budget - min_required
        if remaining <= 0 or active_count == 0:
            mask = self.k_to_mask(K, k_max)
            self.last_k = K
            return K, mask

        capacity = torch.zeros_like(K)
        capacity[active] = k_max - k_min
        total_capacity = int(capacity.sum().item())
        if total_capacity == 0:
            mask = self.k_to_mask(K, k_max)
            self.last_k = K
            return K, mask

        remaining = min(remaining, total_capacity)
        w = torch.zeros_like(weights)
        w[active] = torch.clamp(weights[active], min=1e-12)
        if float(w.sum().item()) == 0.0:
            w[active] = 1.0

        # First proportional pass.
        raw = w / w.sum() * remaining
        add = torch.floor(raw).to(torch.long)
        add = torch.minimum(add, capacity)
        K = K + add
        used = int(add.sum().item())
        remaining = remaining - used

        if remaining > 0:
            frac = raw - add.float()
            can_add = (K < k_max) & active
            frac = torch.where(can_add, frac, torch.full_like(frac, -1.0))
            while remaining > 0 and bool(can_add.any()):
                idx = torch.argmax(frac.view(-1)).item()
                if frac.view(-1)[idx] < 0:
                    break
                K.view(-1)[idx] += 1
                remaining -= 1
                if K.view(-1)[idx] >= k_max:
                    frac.view(-1)[idx] = -1.0
                    can_add.view(-1)[idx] = False

        # If still remaining (due to ties/clamps), greedy fill by weights.
        if remaining > 0:
            score = torch.where((K < k_max) & active, w, torch.full_like(w, -1.0))
            while remaining > 0 and bool((score >= 0).any()):
                idx = torch.argmax(score.view(-1)).item()
                K.view(-1)[idx] += 1
                remaining -= 1
                if K.view(-1)[idx] >= k_max:
                    score.view(-1)[idx] = -1.0

        mask = self.k_to_mask(K, k_max)
        self.last_k = K
        return K, mask

    @staticmethod
    def k_to_mask(k_alloc: torch.Tensor, k_max: int) -> torch.Tensor:
        order = torch.arange(k_max, device=k_alloc.device).view(1, 1, -1)
        return (order < k_alloc.unsqueeze(-1)).float()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "importance_ema": self.importance_ema,
            "last_k": self.last_k,
        }

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.importance_ema = state["importance_ema"].to(self.device)
        self.last_k = state["last_k"].to(self.device)

    def feature_level_basis_stats(self, target_to_feature: torch.Tensor) -> Dict[str, float]:
        """Aggregate allocation stats to feature level using the support target-to-feature map.

        Returns a dict with avg_active_basis (mean K per active edge) and
        avg_k_per_feature (mean total K allocated per original feature).
        """
        K = self.last_k.float()
        active = (K > 0)
        avg_active_basis = float(K[active].mean().item()) if active.any() else 0.0
        n_features = int(target_to_feature.max().item()) + 1
        k_per_feature = torch.zeros(n_features, device=K.device)
        for f in range(n_features):
            mask = (target_to_feature == f)
            if mask.any():
                k_per_feature[f] = K[mask].sum()
        return {
            "avg_active_basis": avg_active_basis,
            "avg_k_per_feature": float(k_per_feature.mean().item()),
        }


if __name__ == "__main__":
    torch.manual_seed(0)
    d, m, kmax = 12, 6, 16
    cfg = AllocationConfig(k_min=4, k_max=kmax, b_total=d * m * 6)
    alloc = BasisAllocator(d, m, cfg, device=torch.device("cpu"))
    grad = torch.randn(d, m, kmax)
    gate = torch.sigmoid(torch.randn(d, m))
    alloc.update_importance(grad)
    K, mask = alloc.allocate(gate)
    assert K.shape == (d, m)
    assert mask.shape == (d, m, kmax)
    assert int(K.sum().item()) == cfg.b_total
    # Forward/backward sanity with updated mask.
    coeff = torch.nn.Parameter(torch.randn(d, m, kmax))
    basis = torch.randn(8, m, kmax)
    y = torch.einsum("dmk,bmk->bdm", coeff * mask, basis).sum()
    y.backward()
    assert coeff.grad is not None
    print("allocator sanity check passed")
