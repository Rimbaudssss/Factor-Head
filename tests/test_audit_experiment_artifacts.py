import csv
from pathlib import Path

from scripts.audit_experiment_artifacts import audit_results


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_audit_rejects_insufficient_seeds_and_mock_artifacts(tmp_path):
    results = tmp_path / "outputs" / "results.csv"
    _write_csv(
        results,
        [
            {"dataset": "d", "model": "m", "seed": "44"},
        ],
    )
    _write_csv(
        tmp_path / "outputs" / "sweep.csv",
        [{"seed": "44", "mock": "True"}],
    )
    report = audit_results(results, min_seeds=3, scan_root=results.parent)
    assert not report["ok"]
    assert report["insufficient_seed_groups"][0]["seed_count"] == 1
    assert report["mock_artifacts"][0]["mock_row_count"] == 1


def test_audit_accepts_three_distinct_provenanced_seeds(tmp_path):
    results = tmp_path / "results.csv"
    rows = []
    for seed in (42, 43, 44):
        rows.append(
            {
                "dataset": "d",
                "model": "m",
                "seed": str(seed),
                "init_seed": str(seed),
                "split_seed": "7",
                "config_hash": "abc123",
                "config_family_hash": "family123",
                "git_commit": "deadbeef",
            }
        )
    _write_csv(results, rows)
    report = audit_results(results, min_seeds=3, scan_root=tmp_path)
    assert report["ok"]
    assert not report["warnings"]
