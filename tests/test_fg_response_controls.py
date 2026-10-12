import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.basis import compute_rbf_basis
from src.eval import _export_support_matrix
from src.fg_core import FGDecoder, FGMLPDecoder, sample_binary_concrete


def _decoder_kwargs():
    specs = [
        SimpleNamespace(name="x", output_dim=1),
        SimpleNamespace(name="category", output_dim=3),
    ]
    return {
        "z_dim": 5,
        "cond_dim": 0,
        "input_dim": 5,
        "d_out": 4,
        "cont_indices": [0],
        "cat_groups": [[1, 2, 3]],
        "m_factors": 3,
        "trunk_hidden": 8,
        "trunk_layers": 1,
        "private_noise_alpha": 0.0,
        "learnable_private_noise": False,
        "gate_top_r": 0,
        "gate_init_mean": 0.0,
        "gate_init_std": 0.1,
        "trunk_skip": False,
        "trunk_skip_init_scale": 0.0,
        "u_pre_layernorm": True,
        "u_tanh_scale": 1.0,
        "disable_gate": False,
        "disable_allocation": True,
        "dynamic_gate": False,
        "feature_specs": specs,
        "support_mode": "binary_concrete",
        "support_init_logit": 0.0,
        "support_tau": 0.7,
        "support_hard_eval": False,
    }


def test_binary_concrete_is_deterministic_under_no_grad(test_device):
    logits = torch.nn.Parameter(torch.tensor([[-1.0, 0.0, 1.0]], device=test_device))
    with torch.no_grad():
        first = sample_binary_concrete(logits, tau=0.2)
        second = sample_binary_concrete(logits, tau=0.2)
    expected = torch.sigmoid(logits.detach())
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)


def test_forward_aux_reuses_the_gate_support_sample(test_device):
    decoder = FGDecoder(
        **_decoder_kwargs(),
        k_max=6,
        basis_families=["chebyshev", "fourier", "piecewise_linear"],
    ).to(test_device)
    decoder.train()
    _, aux = decoder.decode_logits(torch.randn(7, 5, device=test_device))
    expected = aux["gate_feature"][decoder._target_to_feature]
    torch.testing.assert_close(aux["gates"], expected)
    torch.testing.assert_close(
        aux["gate_feature"],
        aux["support_feature"] * aux["strength_feature"],
    )


def test_rbf_control_and_fgmlp_preserve_typed_output_shapes(test_device):
    x = torch.linspace(-1.0, 1.0, 11, device=test_device)
    rbf = compute_rbf_basis(x, k_max=7)
    assert rbf.shape == (11, 7)
    assert torch.isfinite(rbf).all()

    basis_decoder = FGDecoder(
        **_decoder_kwargs(),
        k_max=7,
        basis_families=["rbf"],
    ).to(test_device)
    mlp = FGMLPDecoder(**_decoder_kwargs(), mlp_head_hidden=5).to(test_device)
    h = torch.randn(4, 5, device=test_device)
    basis_logits, _ = basis_decoder.decode_logits(h)
    mlp_logits, _ = mlp.decode_logits(h)
    assert basis_logits.shape == (4, 4)
    assert mlp_logits.shape == (4, 4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uniform_basis_weights_ignore_learnable_logits(seed, test_device):
    torch.manual_seed(seed)
    decoder = FGDecoder(
        **_decoder_kwargs(),
        k_max=6,
        basis_families=["chebyshev", "fourier", "piecewise_linear"],
        basis_selection_mode="uniform",
    ).to(test_device)
    expected = torch.full_like(decoder.basis_logits, 1.0 / 3.0)
    for training in (True, False):
        decoder.train(training)
        with torch.no_grad():
            decoder.basis_logits.copy_(torch.randn_like(decoder.basis_logits) * 100.0)
        weights = decoder.basis_weights_feature()
        torch.testing.assert_close(weights, expected, rtol=0.0, atol=0.0)
        assert not weights.requires_grad


def test_uniform_basis_exported_statistics_are_design_constants(tmp_path, test_device):
    summaries = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        decoder = FGDecoder(
            **_decoder_kwargs(),
            k_max=6,
            basis_families=["chebyshev", "fourier", "piecewise_linear"],
            basis_selection_mode="uniform",
        ).to(device=test_device, dtype=torch.float64)
        with torch.no_grad():
            decoder.basis_logits.copy_(torch.randn_like(decoder.basis_logits) * 100.0)
            decoder.support_logits.copy_(
                torch.tensor([[2.0, -2.0, float(seed)], [-2.0, 3.0, -3.0]], device=test_device)
            )
        run_dir = tmp_path / str(seed)
        run_dir.mkdir()
        info = _export_support_matrix(decoder, run_dir, feature_specs=decoder.feature_specs)
        saved = json.loads((run_dir / "basis_summary.json").read_text(encoding="utf-8"))
        assert saved["basis_active_edge_count"] > 0
        for entropy_key, dominant_key in (
            ("basis_entropy_mean", "basis_dominant_share"),
            ("basis_entropy_active", "basis_dominant_share_active"),
            ("basis_entropy_gate_weighted", "basis_dominant_share_gate_weighted"),
        ):
            assert saved[entropy_key] == pytest.approx(math.log(3.0), rel=0.0, abs=1e-12)
            assert saved[dominant_key] == pytest.approx(1.0 / 3.0, rel=0.0, abs=1e-12)
            assert info[entropy_key] == saved[entropy_key]
            assert info[dominant_key] == saved[dominant_key]
        summaries.append(saved)
    for key in ("basis_entropy_mean", "basis_dominant_share"):
        assert np.std([summary[key] for summary in summaries], ddof=1) < 1e-12
