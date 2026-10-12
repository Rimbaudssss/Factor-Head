"""Public names and archived config/checkpoint compatibility."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from scripts.make_figures import _find_run_dir, _run_dir_candidates
from scripts.run_experiments import (
    _apply_internal_model_variant,
    canonical_model_name,
    resolve_run_dir,
)
from src.data import resolve_preprocessing_family
from src.fg_core import FGDecoder, FGKANDecoder, build_decoder_from_config
from src.naming import (
    FG_TABDDPM,
    display_model_name,
    model_name_aliases,
    normalize_model_name,
    normalize_variant,
)


@pytest.mark.parametrize(
    "public_id, legacy_id, label, family",
    [
        ("fg", "FGKAN", "FG", "external"),
        ("fg_ctgan", "fgkan_ctgan", "FG-CTGAN", "external"),
        ("fg_tvae", "fgkan_tvae", "FG-TVAE", "tvae_shared"),
        ("fg_ddpm", "fgkan-TabDDPM", "FG-TabDDPM", "internal_ddpm"),
    ],
)
def test_public_and_archived_model_names_agree(public_id, legacy_id, label, family):
    for name in (public_id, legacy_id, f"  {legacy_id.upper()}  "):
        assert normalize_model_name(name) == public_id
        assert canonical_model_name(name) == public_id
        assert display_model_name(name) == label
        assert resolve_preprocessing_family(name) == family
    assert model_name_aliases(public_id)[0] == public_id
    assert normalize_variant("fgkan") == "fg"
    assert normalize_variant("fg") == "fg"
    assert FG_TABDDPM == "fg_ddpm"


@pytest.mark.parametrize("name", ["ctgan", "tvae", "tabddpm", "fgmlp"])
def test_native_and_control_names_are_not_renamed(name):
    assert normalize_model_name(name) == name
    assert normalize_variant(name) == name


@pytest.mark.parametrize(
    "public_id, legacy_id",
    [("fg_ctgan", "fgkan_ctgan"), ("fg_tvae", "fgkan_tvae"), ("fg_ddpm", "fgkan_ddpm")],
)
def test_model_aliases_preserve_effective_configuration(public_id, legacy_id):
    config = {
        "project": {"seed": 17, "split_seed": 42},
        "model": {
            "variant": "fgkan",
            "m_factors": 7,
            "k_max": 12,
            "support_threshold_eval": 0.5,
            "dynamic_gate": False,
            "disable_allocation": True,
        },
        "train": {"steps": 1234},
        "conditioning": {"enabled": False},
        "regularization": {"lambda_support_sparse": 0.01},
    }
    original = copy.deepcopy(config)
    public = _apply_internal_model_variant(config, public_id)
    archived = _apply_internal_model_variant(config, legacy_id)
    assert public == archived
    assert config == original
    original["model"]["variant"] = "fg"
    assert public == original


@pytest.mark.parametrize(
    "public_id, legacy_id",
    [("fg_ctgan", "fgkan_ctgan"), ("fg_tvae", "fgkan_tvae"), ("fg_ddpm", "fgkan-TabDDPM")],
)
def test_model_aliases_preserve_benchmark_training_budget(public_id, legacy_id):
    from main_experiment import _apply_common_training_budget

    config = {
        "dataset": {"csv_path": "unused.csv"},
        "train": {"batch_size": 512},
        "baselines": {},
    }
    with patch("main_experiment._estimate_train_rows", return_value=1001):
        public = _apply_common_training_budget(copy.deepcopy(config), "bank_marketing", public_id)
        archived = _apply_common_training_budget(copy.deepcopy(config), "bank_marketing", legacy_id)
    assert public == archived


def test_run_lookup_finds_archived_checkpoint_without_renaming(tmp_path):
    archived_dir = tmp_path / "bank_marketing" / "fgkan-TabDDPM" / "44"
    archived_dir.mkdir(parents=True)
    (archived_dir / "checkpoint.pt").write_bytes(b"path lookup fixture")
    candidates = _run_dir_candidates(tmp_path, "bank_marketing", "fg_ddpm", "44")
    assert candidates[0] == tmp_path / "bank_marketing" / "fg_ddpm" / "44"
    assert archived_dir in candidates
    found = _find_run_dir(
        tmp_path, "bank_marketing", "fg_ddpm", "44", required_files=("checkpoint.pt",)
    )
    assert found == archived_dir
    assert archived_dir.is_dir()
    assert not candidates[0].exists()


def test_runner_uses_new_names_for_training_and_old_folders_for_evaluation(tmp_path):
    archived_dir = tmp_path / "bank_marketing" / "fgkan_ddpm" / "44"
    archived_dir.mkdir(parents=True)
    (archived_dir / "config.yaml").write_text("model:\n  variant: fgkan\n", encoding="utf-8")
    canonical_dir = tmp_path / "bank_marketing" / "fg_ddpm" / "44"
    assert resolve_run_dir(tmp_path, "bank_marketing", "fgkan_ddpm", 44) == canonical_dir
    assert (
        resolve_run_dir(tmp_path, "bank_marketing", "fg_ddpm", 44, evaluate_only=True)
        == archived_dir
    )
    assert archived_dir.is_dir()
    assert not canonical_dir.exists()


def test_archived_decoder_state_loads_strictly_into_fg(tmp_path, test_device):
    specs = [SimpleNamespace(name="value", output_dim=1)]
    metadata = SimpleNamespace(
        encoded_dim=1,
        cat_dim=0,
        cont_indices=[0],
        cat_groups=[],
        get_feature_specs=lambda: specs,
    )
    preprocessor = SimpleNamespace(metadata=metadata)
    config = {
        "model": {
            "variant": "fgkan",
            "z_dim": 3,
            "m_factors": 2,
            "k_max": 4,
            "trunk_hidden": 8,
            "trunk_layers": 1,
            "private_noise_alpha": 0.0,
            "learnable_private_noise": False,
            "disable_allocation": True,
            "basis_families": ["chebyshev"],
        }
    }
    archived = build_decoder_from_config(config, preprocessor, device=test_device)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({"generator": archived.state_dict(), "config": config}, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=test_device, weights_only=True)
    public_config = copy.deepcopy(checkpoint["config"])
    public_config["model"]["variant"] = "fg"
    public = build_decoder_from_config(public_config, preprocessor, device=test_device)
    result = public.load_state_dict(checkpoint["generator"], strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert FGKANDecoder is FGDecoder
    assert isinstance(public, FGDecoder)
    assert config["model"]["variant"] == "fgkan"
    archived.eval()
    public.eval()
    inputs = torch.randn(5, 3, device=test_device)
    with torch.no_grad():
        expected, _ = archived.decode_logits(inputs)
        actual, _ = public.decode_logits(inputs)
    torch.testing.assert_close(actual, expected)
