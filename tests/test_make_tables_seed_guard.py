import pandas as pd
import pytest

from scripts.make_tables import _build_main_summary, _validate_seed_coverage


def test_paper_table_guard_rejects_single_seed():
    frame = pd.DataFrame(
        [
            {"dataset": "d", "model": "m", "seed": 44},
        ]
    )
    with pytest.raises(ValueError, match="at least 3"):
        _validate_seed_coverage(frame, min_seeds=3)


def test_paper_table_guard_counts_only_successful_distinct_seeds():
    frame = pd.DataFrame(
        [
            {"dataset": "d", "model": "m", "seed": 42, "failed": 0},
            {"dataset": "d", "model": "m", "seed": 43, "failed": 0},
            {"dataset": "d", "model": "m", "seed": 44, "failed": 0},
            {"dataset": "d", "model": "m", "seed": 44, "failed": 0},
            {"dataset": "d", "model": "m", "seed": 45, "failed": 1},
        ]
    )
    _validate_seed_coverage(frame, min_seeds=3)


def test_main_uncertainty_is_std_of_seed_level_dataset_macro_averages():
    rows = []
    values = {
        42: (0.0, 2.0),
        43: (2.0, 4.0),
        44: (4.0, 6.0),
    }
    for seed, (bank, amazon) in values.items():
        rows.extend(
            [
                {
                    "dataset": "bank_marketing",
                    "model": "ctgan",
                    "seed": seed,
                    "tstr_auc": bank,
                },
                {
                    "dataset": "amazon_access",
                    "model": "ctgan",
                    "seed": seed,
                    "tstr_auc": amazon,
                },
            ]
        )
    summary, _, _ = _build_main_summary(pd.DataFrame(rows), decimals=3)
    assert summary.loc[0, "tstr_auc_mean"] == pytest.approx(3.0)
    assert summary.loc[0, "tstr_auc_std"] == pytest.approx((8.0 / 3.0) ** 0.5)
