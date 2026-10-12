from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import TabularPreprocessor, build_condition_sampler
from src.fg_ddpm import build_ddpm_from_config, resolve_ddpm_condition_dim
from src.tabddpm_preprocessor import TabDDPMPreprocessor
from src.train_ddpm import (
    _restore_best_ddpm_checkpoint_if_available,
    _restore_ddpm_checkpoint,
    _save_ddpm_checkpoint,
    _split_train_validation_frame,
    train_fgddpm,
)

ROOT = Path(__file__).resolve().parents[1]


def _tiny_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "value": np.linspace(-1.0, 1.0, 12),
            "group": ["a", "b", "c"] * 4,
            "target": ["no", "yes"] * 6,
        }
    )


def _tiny_preprocessor() -> TabDDPMPreprocessor:
    return TabDDPMPreprocessor(
        continuous_cols=["value"],
        categorical_cols=["group", "target"],
        target_col="target",
        seed=7,
    ).fit(_tiny_frame())


def _tiny_model_config(variant: str, conditioning_enabled: bool) -> dict:
    return {
        "model": {
            "variant": variant,
            "z_dim": 4,
            "m_factors": 2,
            "k_max": 3,
            "trunk_hidden": 8,
            "trunk_layers": 1,
            "basis_families": ["chebyshev"],
            "readout_rank": 1,
            "disable_allocation": True,
        },
        "conditioning": {
            "enabled": conditioning_enabled,
            "exclude_target_from_conditioning": True,
        },
        "ddpm": {
            "T": 4,
            "schedule": "linear",
            "t_dim": 8,
        },
        "tabddpm": {
            "hidden_dim": 8,
            "n_layers": 1,
            "dropout": 0.0,
        },
    }


class DDPMConditioningProtocolTests(unittest.TestCase):
    def test_condition_dim_is_variant_independent(self) -> None:
        metadata = SimpleNamespace(cat_dim=7)
        for enabled, expected in [(False, 0), (True, 7)]:
            config = {"conditioning": {"enabled": enabled}}
            plain = resolve_ddpm_condition_dim(config, metadata, "tabddpm")
            fg = resolve_ddpm_condition_dim(config, metadata, "fg")
            self.assertEqual(plain, expected)
            self.assertEqual(fg, expected)

    def test_builders_use_the_same_condition_width(self) -> None:
        preprocessor = _tiny_preprocessor()
        expected_cat_dim = preprocessor.metadata.cat_dim
        for enabled, expected in [(False, 0), (True, expected_cat_dim)]:
            models = []
            for variant in ("tabddpm", "fg"):
                model = build_ddpm_from_config(
                    _tiny_model_config(variant, enabled),
                    preprocessor,
                    device=self.device,
                )
                models.append(model)
                self.assertEqual(model.cond_dim, expected)
                x_t = torch.zeros(2, preprocessor.metadata.encoded_dim, device=self.device)
                timesteps = torch.zeros(2, dtype=torch.long, device=self.device)
                condition = torch.zeros(2, expected, device=self.device) if expected > 0 else None
                prediction, _ = model.denoiser(x_t, timesteps, cond=condition)
                self.assertEqual(tuple(prediction.shape), tuple(x_t.shape))
            self.assertEqual(models[0].cond_dim, models[1].cond_dim)

    def test_legacy_condition_width_requires_explicit_opt_in(self) -> None:
        metadata = SimpleNamespace(cat_dim=5)
        config = {
            "conditioning": {
                "enabled": False,
                "ddpm_legacy_variant_specific_dim": True,
            }
        }
        self.assertEqual(resolve_ddpm_condition_dim(config, metadata, "tabddpm"), 0)
        self.assertEqual(resolve_ddpm_condition_dim(config, metadata, "fg"), 5)

    def test_condition_sampler_excludes_target_by_default(self) -> None:
        preprocessor = _tiny_preprocessor()
        encoded = preprocessor.transform(_tiny_frame())
        sampler = build_condition_sampler(
            encoded,
            preprocessor,
            conditioning_cfg={"enabled": True},
            seed=11,
            target_col="target",
            mode="train",
        )
        target_group = preprocessor.metadata.categorical_cols.index("target")
        self.assertNotIn(target_group, sampler.active_group_indices)
        _, sampled_indices = sampler.sample_condition(64)
        target_indices = set(preprocessor.metadata.cond_groups[target_group])
        self.assertTrue(target_indices.isdisjoint(set(np.asarray(sampled_indices).tolist())))


class DDPMValidationProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "row_id": np.arange(40),
                "feature": np.linspace(0.0, 1.0, 40),
                "target": [0, 1] * 20,
            }
        )

    def test_validation_split_is_deterministic_and_train_only(self) -> None:
        args = {
            "enabled": True,
            "validation_fraction": 0.25,
            "validation_seed": 123,
            "target_col": "target",
            "task_type": "classification",
        }
        fit_a, val_a, info_a = _split_train_validation_frame(self.frame, **args)
        fit_b, val_b, info_b = _split_train_validation_frame(self.frame, **args)

        self.assertListEqual(fit_a["row_id"].tolist(), fit_b["row_id"].tolist())
        self.assertListEqual(val_a["row_id"].tolist(), val_b["row_id"].tolist())
        self.assertTrue(set(fit_a["row_id"]).isdisjoint(set(val_a["row_id"])))
        self.assertSetEqual(
            set(fit_a["row_id"]) | set(val_a["row_id"]),
            set(self.frame["row_id"]),
        )
        self.assertEqual(val_a["target"].value_counts().to_dict(), {0: 5, 1: 5})
        self.assertEqual(info_a, info_b)
        self.assertEqual(info_a["validation_source"], "train_split")
        self.assertTrue(info_a["validation_stratified"])

    def test_fixed_steps_keep_all_training_rows(self) -> None:
        fit, validation, info = _split_train_validation_frame(
            self.frame,
            enabled=False,
            validation_fraction=0.25,
            validation_seed=123,
            target_col="target",
            task_type="classification",
        )
        self.assertIsNone(validation)
        self.assertEqual(len(fit), len(self.frame))
        self.assertEqual(info["validation_source"], "disabled")
        self.assertEqual(info["validation_rows"], 0)

    def test_invalid_validation_fraction_fails_fast(self) -> None:
        with self.assertRaises(ValueError):
            _split_train_validation_frame(
                self.frame,
                enabled=True,
                validation_fraction=0.0,
                validation_seed=123,
                target_col="target",
                task_type="classification",
            )


class DDPMCheckpointMetadataTests(unittest.TestCase):
    def test_checkpoint_distinguishes_selected_and_actual_step(self) -> None:
        model = torch.nn.Linear(3, 2).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        selected_state = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }

        with tempfile.TemporaryDirectory() as tmp:
            best_path = Path(tmp) / "checkpoint_best.pt"
            _save_ddpm_checkpoint(
                best_path,
                4,
                model,
                optimizer,
                None,
                extra={"selection": "best_validation"},
                actual_step=4,
            )
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(10.0)

            selected_step, selected_from_best = _restore_best_ddpm_checkpoint_if_available(
                best_path,
                best_step=4,
                actual_step=7,
                model=model,
                optimizer=optimizer,
                ema=None,
                device=self.device,
            )
            self.assertEqual(selected_step, 4)
            self.assertTrue(selected_from_best)
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, selected_state[name]))

            path = Path(tmp) / "checkpoint.pt"
            _save_ddpm_checkpoint(
                path,
                selected_step,
                model,
                optimizer,
                None,
                extra={"selected_step": selected_step, "actual_step": 7},
                actual_step=7,
            )
            checkpoint = _restore_ddpm_checkpoint(
                path,
                model,
                optimizer,
                None,
                self.device,
            )
            self.assertEqual(checkpoint["step"], 4)
            self.assertEqual(checkpoint["actual_step"], 7)
            self.assertEqual(checkpoint["extra"]["selected_step"], 4)
            self.assertEqual(checkpoint["extra"]["actual_step"], 7)
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, selected_state[name]))


class DDPMTrainerProtocolSmokeTests(unittest.TestCase):
    def test_early_stopping_uses_train_split_and_persists_selection_steps(self) -> None:
        train_frame = pd.DataFrame(
            {
                "value": np.linspace(-2.0, 2.0, 24),
                "group": ["a", "b", "c"] * 8,
                "target": ["no", "yes"] * 12,
            }
        )
        metrics_preprocessor = TabularPreprocessor(
            continuous_cols=["value"],
            categorical_cols=["group", "target"],
            continuous_transform="minmax",
            auto_zero_inflated_split=False,
            auto_drop_redundant_columns=False,
            target_col="target",
        ).fit(train_frame)
        # Accessing this sentinel as a dataframe would fail immediately. Its
        # presence verifies that the trainer never consults the official test
        # partition while fitting or selecting a checkpoint.
        official_test_sentinel = object()
        bundle = {
            "dataset_name": "tiny",
            "train_df": train_frame,
            "test_df": official_test_sentinel,
            "preprocessor": metrics_preprocessor,
            "target_col": "target",
            "task_type": "classification",
        }
        config = {
            "project": {
                "seed": 17,
                "deterministic": True,
                "device": str(self.device),
            },
            "dataset": {
                "name": "tiny",
            },
            "preprocessing": {},
            "model": {
                "variant": "tabddpm",
            },
            "conditioning": {
                "enabled": False,
                "exclude_target_from_conditioning": True,
            },
            "train": {
                "batch_size": 6,
                "steps": 3,
                "early_stopping": True,
                "es_eval_every": 1,
                "es_patience": 2,
                "es_min_delta": 0.0,
                "es_min_steps": 1,
                "es_validation_fraction": 0.25,
                "es_validation_seed": 123,
                "ema_enabled": False,
                "grad_clip_coeff": 1.0,
                "log_every": -1,
                "save_every": 100,
                "save_checkpoint": True,
            },
            "regularization": {},
            "optim": {
                "lr_g": 1e-3,
                "weight_decay": 0.0,
            },
            "ddpm": {
                "T": 2,
                "schedule": "linear",
                "steps": 3,
                "t_dim": 8,
                "lr": 1e-3,
                "weight_decay": 0.0,
            },
            "tabddpm": {
                "hidden_dim": 8,
                "n_layers": 1,
                "dropout": 0.0,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.train_ddpm.load_dataset", return_value=bundle):
                result = train_fgddpm(config, Path(tmp))
            checkpoint = torch.load(
                result["checkpoint_path"],
                map_location=self.device,
                weights_only=False,
            )

            self.assertIs(result["dataset_bundle"]["test_df"], official_test_sentinel)
            self.assertEqual(checkpoint["extra"]["validation_source"], "train_split")
            self.assertEqual(checkpoint["extra"]["fit_train_rows"], 18)
            self.assertEqual(checkpoint["extra"]["validation_rows"], 6)
            self.assertTrue(checkpoint["extra"]["selected_from_best"])
            self.assertEqual(checkpoint["step"], result["selected_step"])
            self.assertEqual(checkpoint["actual_step"], result["actual_step"])
            self.assertLessEqual(checkpoint["step"], checkpoint["actual_step"])
            self.assertLessEqual(checkpoint["actual_step"], 3)
            self.assertTrue(Path(result["best_checkpoint_path"]).exists())


class MainExperimentProtocolDefaultsTests(unittest.TestCase):
    def test_main_defaults_are_paired_fixed_step_additive_only(self) -> None:
        from main_experiment import USER_CONFIG

        self.assertEqual(USER_CONFIG["seeds"], [42, 43, 44])
        global_overrides = USER_CONFIG["global_overrides"]
        self.assertFalse(global_overrides["conditioning"]["enabled"])
        self.assertTrue(global_overrides["conditioning"]["exclude_target_from_conditioning"])
        model_overrides = USER_CONFIG["model_overrides"]
        for model_name in ("fg_ctgan", "fg_tvae", "fg_ddpm"):
            model = model_overrides[model_name]["model"]
            self.assertEqual(model["variant"], "fg")
            self.assertFalse(model["rcm"]["enabled"])
        for model_name in ("tabddpm", "fg_ddpm"):
            self.assertFalse(model_overrides[model_name]["train"]["early_stopping"])

    def test_default_yaml_uses_safe_conditioning_and_train_validation(self) -> None:
        config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
        self.assertFalse(config["conditioning"]["enabled"])
        self.assertTrue(config["conditioning"]["exclude_target_from_conditioning"])
        self.assertFalse(config["conditioning"]["ddpm_legacy_variant_specific_dim"])
        self.assertFalse(config["train"]["early_stopping"])
        self.assertEqual(config["train"]["es_validation_fraction"], 0.1)


if __name__ == "__main__":
    unittest.main()
