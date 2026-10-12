from __future__ import annotations

from typing import Dict, Sequence

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# The three-family tuple is the paper's default heterogeneous KAN bank.
# Additional families are opt-in controls for response-parameterisation
# sensitivity experiments and therefore must not silently change the default.
BASIS_FAMILY_NAMES = ("chebyshev", "fourier", "piecewise_linear")
SUPPORTED_BASIS_FAMILY_NAMES = BASIS_FAMILY_NAMES + ("rbf",)


def _validate_k_max(k_max: int) -> int:
    k_max = int(k_max)
    if k_max <= 0:
        raise ValueError("k_max must be >= 1")
    return k_max


def _clamp_unit_interval(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -1.0, 1.0)


def compute_chebyshev_basis(x: torch.Tensor, k_max: int, clamp: bool = True) -> torch.Tensor:
    """Compute Chebyshev basis values with output shape ``x.shape + [k_max]``.

    The input is expected in ``[-1, 1]``. We clamp for numerical stability.
    """
    k_max = _validate_k_max(k_max)
    if clamp:
        x = _clamp_unit_interval(x)

    terms = [torch.ones_like(x)]
    if k_max == 1:
        return torch.stack(terms, dim=-1)

    terms.append(x)
    for _ in range(1, k_max - 1):
        terms.append(2.0 * x * terms[-1] - terms[-2])
    return torch.stack(terms, dim=-1)


def compute_fourier_basis(
    x: torch.Tensor,
    k_max: int,
    max_freq: float | None = None,
) -> torch.Tensor:
    """Compute Fourier basis using static sin/cos harmonics.

    Input ``x`` is assumed to live roughly in ``[-1, 1]`` and is scaled to
    ``[-pi, pi]`` before evaluating harmonics. The output dimension matches
    ``k_max`` exactly by interleaving ``sin`` / ``cos`` terms after a constant
    basis term.
    """
    k_max = _validate_k_max(k_max)
    x = _clamp_unit_interval(x)
    angle = math.pi * x

    if k_max == 1:
        return torch.ones_like(x).unsqueeze(-1)

    n_harm = max(1, math.ceil((k_max - 1) / 2))
    if max_freq is None:
        max_freq = float(n_harm)
    freqs = torch.linspace(1.0, float(max_freq), steps=n_harm, device=x.device, dtype=x.dtype)

    terms = [torch.ones_like(x)]
    for freq in freqs:
        terms.append(torch.sin(freq * angle))
        if len(terms) >= k_max:
            break
        terms.append(torch.cos(freq * angle))
        if len(terms) >= k_max:
            break
    return torch.stack(terms[:k_max], dim=-1)


def compute_piecewise_linear_basis(
    x: torch.Tensor,
    k_max: int,
    num_knots: int | None = None,
) -> torch.Tensor:
    """Compute piecewise-linear hat basis on an evenly spaced knot grid.

    The basis is defined on ``[-1, 1]``. For knot position ``c_i`` and spacing
    ``h``, the hat basis is ``max(1 - |x - c_i| / h, 0)``.
    """
    k_max = _validate_k_max(k_max)
    x = _clamp_unit_interval(x)
    if num_knots is None:
        num_knots = k_max
    num_knots = max(1, int(num_knots))

    if num_knots == 1:
        return torch.ones_like(x).unsqueeze(-1)

    knots = torch.linspace(-1.0, 1.0, steps=num_knots, device=x.device, dtype=x.dtype)
    spacing = float(knots[1] - knots[0]) if num_knots > 1 else 1.0
    basis = torch.clamp(1.0 - (x.unsqueeze(-1) - knots).abs() / max(spacing, 1e-6), min=0.0)

    if num_knots == k_max:
        return basis
    if num_knots > k_max:
        return basis[..., :k_max]

    pad = torch.zeros(*basis.shape[:-1], k_max - num_knots, device=basis.device, dtype=basis.dtype)
    return torch.cat([basis, pad], dim=-1)


def compute_rbf_basis(
    x: torch.Tensor,
    k_max: int,
    bandwidth: float | None = None,
) -> torch.Tensor:
    """Compute a fixed Gaussian radial-basis bank on ``[-1, 1]``.

    The centres are evenly spaced.  By default, the bandwidth equals the
    centre spacing, which gives a dataset-agnostic RBF control with the same
    number of atoms as the other response families.
    """
    k_max = _validate_k_max(k_max)
    x = _clamp_unit_interval(x)
    if k_max == 1:
        return torch.ones_like(x).unsqueeze(-1)

    centres = torch.linspace(-1.0, 1.0, steps=k_max, device=x.device, dtype=x.dtype)
    if bandwidth is None:
        bandwidth = 2.0 / float(k_max - 1)
    bandwidth = max(float(bandwidth), 1e-6)
    z = (x.unsqueeze(-1) - centres) / bandwidth
    return torch.exp(-0.5 * z.square())


def compute_basis_family(
    x: torch.Tensor,
    family_name: str,
    k_max: int,
    *,
    fourier_max_freq: float | None = None,
    piecewise_num_knots: int | None = None,
    rbf_bandwidth: float | None = None,
) -> torch.Tensor:
    family = str(family_name).lower().strip()
    if family == "chebyshev":
        return compute_chebyshev_basis(x, k_max=k_max)
    if family == "fourier":
        return compute_fourier_basis(x, k_max=k_max, max_freq=fourier_max_freq)
    if family in {"piecewise_linear", "piecewise-linear", "spline", "plinear"}:
        return compute_piecewise_linear_basis(x, k_max=k_max, num_knots=piecewise_num_knots)
    if family in {"rbf", "gaussian_rbf", "gaussian-rbf"}:
        return compute_rbf_basis(x, k_max=k_max, bandwidth=rbf_bandwidth)
    raise ValueError(f"Unsupported basis family: {family_name}")


class ChebyshevBasis(nn.Module):
    def __init__(self, k_max: int, clamp: bool = True):
        super().__init__()
        self.k_max = _validate_k_max(k_max)
        self.clamp = bool(clamp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return compute_chebyshev_basis(x, self.k_max, clamp=self.clamp)


class FourierBasis(nn.Module):
    def __init__(self, k_max: int, max_freq: float | None = None):
        super().__init__()
        self.k_max = _validate_k_max(k_max)
        self.max_freq = max_freq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return compute_fourier_basis(x, self.k_max, max_freq=self.max_freq)


class PiecewiseLinearBasis(nn.Module):
    def __init__(self, k_max: int, num_knots: int | None = None):
        super().__init__()
        self.k_max = _validate_k_max(k_max)
        self.num_knots = num_knots

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return compute_piecewise_linear_basis(x, self.k_max, num_knots=self.num_knots)


class RBFBasis(nn.Module):
    def __init__(self, k_max: int, bandwidth: float | None = None):
        super().__init__()
        self.k_max = _validate_k_max(k_max)
        self.bandwidth = bandwidth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return compute_rbf_basis(x, self.k_max, bandwidth=self.bandwidth)


class AdaptivePiecewiseLinearBasis(nn.Module):
    """Piecewise-linear hat basis with *learnable* knot positions.

    Knot positions are parameterised via ``n-1`` gap logits that pass
    through softmax and cumulative sum to guarantee a monotonically
    sorted sequence spanning ``[-1, 1]``.  Initialised to uniform spacing
    (equivalent to the fixed-knot version) and migrates during training
    to concentrate knots in data-dense input regions.
    """

    def __init__(self, k_max: int, num_knots: int | None = None):
        super().__init__()
        self.k_max = _validate_k_max(k_max)
        num_knots = max(2, int(num_knots or k_max))
        self.num_knots = num_knots
        # zeros -> uniform softmax -> equal gaps -> linspace(-1, 1)
        self._gap_logits = nn.Parameter(torch.zeros(num_knots - 1))

    def _sorted_knots(self) -> torch.Tensor:
        """Return sorted knot positions in [-1, 1]."""
        gaps = 2.0 * F.softmax(self._gap_logits, dim=0)  # n-1 values, sum = 2
        return torch.cat(
            [
                torch.tensor([-1.0], device=gaps.device, dtype=gaps.dtype),
                -1.0 + torch.cumsum(gaps, dim=0),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _clamp_unit_interval(x)
        knots = self._sorted_knots()  # [num_knots]

        if self.num_knots <= 1:
            basis = torch.ones(*x.shape, 1, device=x.device, dtype=x.dtype)
            if self.k_max > 1:
                pad = torch.zeros(*x.shape, self.k_max - 1, device=x.device, dtype=x.dtype)
                return torch.cat([basis, pad], dim=-1)
            return basis

        # Per-knot effective spacing: min of left and right gaps
        raw_gaps = knots[1:] - knots[:-1]  # [n-1]
        left_sp = torch.cat([raw_gaps[:1], raw_gaps])  # [n]
        right_sp = torch.cat([raw_gaps, raw_gaps[-1:]])  # [n]
        spacing = torch.min(left_sp, right_sp).clamp(min=1e-6)  # [n]

        # Hat basis: h_i(x) = max(0, 1 - |x - c_i| / sigma_i)
        basis = torch.clamp(
            1.0 - (x.unsqueeze(-1) - knots).abs() / spacing,
            min=0.0,
        )

        if self.num_knots == self.k_max:
            return basis
        if self.num_knots > self.k_max:
            return basis[..., : self.k_max]
        pad = torch.zeros(
            *basis.shape[:-1],
            self.k_max - self.num_knots,
            device=basis.device,
            dtype=basis.dtype,
        )
        return torch.cat([basis, pad], dim=-1)


class HeterogeneousBasis(nn.Module):
    """Static family bank for heterogeneous basis selection.

    Returns a dict ``family -> basis_values`` and a stacked tensor with shape
    ``x.shape + [n_families, k_max]`` for downstream mixing.
    """

    def __init__(
        self,
        k_max: int,
        families: Sequence[str] = BASIS_FAMILY_NAMES,
        fourier_max_freq: float | None = None,
        piecewise_num_knots: int | None = None,
        rbf_bandwidth: float | None = None,
        adaptive_knots: bool = False,
    ) -> None:
        super().__init__()
        self.k_max = _validate_k_max(k_max)
        normalized = []
        for family in families:
            name = str(family).lower().strip()
            if name not in SUPPORTED_BASIS_FAMILY_NAMES:
                raise ValueError(f"Unsupported basis family: {family}")
            if name not in normalized:
                normalized.append(name)
        if not normalized:
            raise ValueError("At least one basis family is required")
        self.families = tuple(normalized)
        self.fourier_max_freq = fourier_max_freq
        self.piecewise_num_knots = piecewise_num_knots
        self.rbf_bandwidth = rbf_bandwidth
        # Adaptive knots: learnable piecewise-linear knot positions
        if adaptive_knots and "piecewise_linear" in self.families:
            self._adaptive_pl = AdaptivePiecewiseLinearBasis(
                k_max,
                num_knots=piecewise_num_knots,
            )
        else:
            self._adaptive_pl = None

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for family in self.families:
            if family == "piecewise_linear" and self._adaptive_pl is not None:
                out[family] = self._adaptive_pl(x)
            else:
                out[family] = compute_basis_family(
                    x,
                    family,
                    self.k_max,
                    fourier_max_freq=self.fourier_max_freq,
                    piecewise_num_knots=self.piecewise_num_knots,
                    rbf_bandwidth=self.rbf_bandwidth,
                )
        return out

    def stacked(self, x: torch.Tensor) -> torch.Tensor:
        values = self.forward(x)
        return torch.stack([values[family] for family in self.families], dim=-2)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, steps=7)
    for family in BASIS_FAMILY_NAMES:
        basis = compute_basis_family(x, family, k_max=5)
        assert basis.shape == (7, 5)
    hb = HeterogeneousBasis(k_max=6)
    stacked = hb.stacked(torch.randn(4, 8).clamp(-1, 1))
    assert stacked.shape == (4, 8, 3, 6)
    print("heterogeneous basis sanity check passed")
