"""Evaluation switches must not silently run utility estimators."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src import metrics


@pytest.fixture
def metric_inputs():
    frames = {
        "real_train_df": pd.DataFrame({"value": [1.0, 2.0, 3.0], "target": [0, 1, 0]}),
        "real_test_df": pd.DataFrame({"value": [4.0, 5.0], "target": [1, 0]}),
        "synth_df": pd.DataFrame({"value": [6.0, 7.0], "target": [0, 1]}),
    }
    return {
        **frames,
        "real_train_x": frames["real_train_df"].to_numpy(),
        "real_test_x": frames["real_test_df"].to_numpy(),
        "synth_x": frames["synth_df"].to_numpy(),
        "preprocessor": SimpleNamespace(metadata=SimpleNamespace(cont_indices=[0])),
        "target_col": "target",
        "task_type": "classification",
    }


@pytest.fixture
def mocked_metrics():
    helpers = {
        "marginal_metrics": {"marginal_check": 0.1},
        "conditional_fidelity_metrics": {"conditional_check": 0.2},
        "categorical_dependency_metrics": {"dependency_check": 0.3},
        "feature_zero_ratio_metrics": {"zero_check": 0.4},
        "feature_variance_ratio_metrics": {"variance_check": 0.5},
        "corr_error": 0.6,
        "compute_dcr": {"privacy_dcr_check": 0.7},
        "compute_privacy_nndr": {"privacy_nndr_check": 0.8},
        "compute_dcr_holdout": {"privacy_holdout_check": 0.9},
        "try_sdmetrics_score": {"sdmetrics_overall": 0.95},
        "utility_tstr": {},
    }
    with ExitStack() as stack:
        mocks = {
            name: stack.enter_context(patch.object(metrics, name, return_value=value))
            for name, value in helpers.items()
        }
        yield mocks


@pytest.mark.parametrize("eval_cfg", [None, {}, {"skip_privacy": False}])
def test_default_options_preserve_utility_and_privacy(metric_inputs, mocked_metrics, eval_cfg):
    mocked_metrics["utility_tstr"].side_effect = [{"tstr_auc": 0.7}, {"tstr_auc": 0.8}]

    result = metrics.compute_all_metrics(**metric_inputs, eval_cfg=eval_cfg)

    assert mocked_metrics["utility_tstr"].call_count == 2
    assert result["tstr_auc"] == 0.7
    assert result["trtr_auc"] == 0.8
    assert result["corr_error"] == 0.6
    assert result["real_train_rows"] == 3.0
    for name in ("compute_dcr", "compute_privacy_nndr", "compute_dcr_holdout"):
        mocked_metrics[name].assert_called_once()
    for call in mocked_metrics["utility_tstr"].call_args_list:
        assert call.kwargs["eval_cfg"] == (eval_cfg or {})


@pytest.mark.parametrize("skip_privacy", [False, True])
def test_disabled_utility_skips_both_estimators(metric_inputs, mocked_metrics, skip_privacy):
    eval_cfg = {"tstr_enabled": False, "skip_privacy": skip_privacy}
    mocked_metrics["utility_tstr"].side_effect = AssertionError("Utility must not run")

    result = metrics.compute_all_metrics(**metric_inputs, eval_cfg=eval_cfg, compute_sdmetrics=True)

    mocked_metrics["utility_tstr"].assert_not_called()
    assert not any(key.startswith(("tstr", "trtr")) for key in result)
    assert result["marginal_check"] == 0.1
    assert result["conditional_check"] == 0.2
    assert result["corr_error"] == 0.6
    assert result["sdmetrics_overall"] == 0.95
    for name in ("compute_dcr", "compute_privacy_nndr", "compute_dcr_holdout"):
        assert mocked_metrics[name].call_count == (0 if skip_privacy else 1)
    assert eval_cfg == {"tstr_enabled": False, "skip_privacy": skip_privacy}


def test_explicit_utility_preserves_inputs_and_trtr_key_mapping(metric_inputs, mocked_metrics):
    eval_cfg = {
        "tstr_enabled": True,
        "skip_privacy": True,
        "utility_models": ["logreg", "mlp", "xgb"],
    }
    tstr = {"tstr_auc": 0.7, "tstr_mlp_auc": 0.71, "tstr_xgb_skipped": 1.0}
    trtr = {"tstr_auc": 0.8, "tstr_mlp_auc": 0.81, "tstr_xgb_reason": "unavailable"}
    mocked_metrics["utility_tstr"].side_effect = [tstr, trtr]

    result = metrics.compute_all_metrics(**metric_inputs, eval_cfg=eval_cfg)

    calls = mocked_metrics["utility_tstr"].call_args_list
    assert len(calls) == 2
    assert calls[0].args[0] is metric_inputs["real_test_df"]
    assert calls[0].args[1] is metric_inputs["synth_df"]
    assert calls[1].args[0] is metric_inputs["real_test_df"]
    assert calls[1].args[1] is metric_inputs["real_train_df"]
    for call in calls:
        assert call.args[2:] == ("target", "classification")
        assert call.kwargs["eval_cfg"] is eval_cfg
    for key, value in tstr.items():
        assert result[key] == value
    for key, value in trtr.items():
        assert result[key.replace("tstr", "trtr", 1)] == value
    for name in ("compute_dcr", "compute_privacy_nndr", "compute_dcr_holdout"):
        mocked_metrics[name].assert_not_called()
    np.testing.assert_array_equal(metric_inputs["real_test_x"][:, 0], [4.0, 5.0])
