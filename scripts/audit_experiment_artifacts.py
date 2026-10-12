"""Fail-fast audit for benchmark provenance and replicate completeness.

This script deliberately treats mock rows, missing configuration identities,
duplicate run identities, and insufficient seeds as evidence-integrity issues.
It never edits result files and never manufactures missing replicates.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


TRUE_VALUES = {"1", "true", "yes", "y", "on"}


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in TRUE_VALUES


def _read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def find_mock_rows(scan_root: Path) -> List[Dict[str, object]]:
    findings: List[Dict[str, object]] = []
    if not scan_root.exists():
        return findings
    for csv_path in sorted(scan_root.rglob("*.csv")):
        try:
            fields, rows = _read_csv(csv_path)
        except (OSError, UnicodeError, csv.Error):
            continue
        mock_fields = [name for name in fields if "mock" in name.lower()]
        if not mock_fields:
            continue
        row_numbers = [
            index + 2
            for index, row in enumerate(rows)
            if any(_truthy(row.get(name, "")) for name in mock_fields)
        ]
        if row_numbers:
            findings.append(
                {
                    "path": str(csv_path),
                    "mock_fields": mock_fields,
                    "mock_row_count": len(row_numbers),
                    "first_mock_rows": row_numbers[:10],
                }
            )
    return findings


def audit_results(
    results_path: Path,
    *,
    min_seeds: int = 3,
    scan_root: Path | None = None,
) -> Dict[str, object]:
    fields, rows = _read_csv(results_path)
    required = {"dataset", "model", "seed"}
    missing_fields = sorted(required.difference(fields))

    groups: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    run_counts: Dict[Tuple[str, str, str, str], int] = defaultdict(int)
    invalid_seed_rows: List[int] = []
    for row_number, row in enumerate(rows, start=2):
        dataset = str(row.get("dataset", "")).strip()
        model = str(row.get("model", "")).strip()
        seed = str(row.get("seed", "")).strip()
        config_hash = str(row.get("config_hash", "")).strip()
        if not seed:
            invalid_seed_rows.append(row_number)
        groups[(dataset, model)].add(seed)
        run_counts[(dataset, model, seed, config_hash)] += 1

    insufficient = []
    for (dataset, model), seeds in sorted(groups.items()):
        valid_seeds = sorted(seed for seed in seeds if seed)
        if len(valid_seeds) < int(min_seeds):
            insufficient.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "seed_count": len(valid_seeds),
                    "seeds": valid_seeds,
                }
            )

    duplicate_runs = [
        {
            "dataset": key[0],
            "model": key[1],
            "seed": key[2],
            "config_hash": key[3] or None,
            "row_count": count,
        }
        for key, count in sorted(run_counts.items())
        if count > 1
    ]
    mock_rows = find_mock_rows(scan_root) if scan_root is not None else []
    warnings = []
    provenance_issues = []
    for field in (
        "config_hash",
        "config_family_hash",
        "git_commit",
        "split_seed",
        "init_seed",
    ):
        if field not in fields:
            provenance_issues.append(f"{field} column is missing")
            continue
        blank_count = sum(not str(row.get(field, "")).strip() for row in rows)
        if blank_count:
            provenance_issues.append(f"{field} is blank in {blank_count} row(s)")

    errors = []
    if missing_fields:
        errors.append(f"missing required columns: {', '.join(missing_fields)}")
    if invalid_seed_rows:
        errors.append(f"{len(invalid_seed_rows)} rows have an empty seed")
    if insufficient:
        errors.append(
            f"{len(insufficient)} dataset/model groups have fewer than {int(min_seeds)} seeds"
        )
    if duplicate_runs:
        errors.append(f"{len(duplicate_runs)} duplicate run identities were found")
    if mock_rows:
        errors.append(f"mock rows were found in {len(mock_rows)} CSV artifact(s)")
    if provenance_issues:
        errors.append("incomplete run provenance: " + "; ".join(provenance_issues))

    return {
        "ok": not errors,
        "results_path": str(results_path),
        "row_count": len(rows),
        "dataset_model_group_count": len(groups),
        "minimum_required_seeds": int(min_seeds),
        "field_count": len(fields),
        "provenance_fields_present": {
            name: name in fields
            for name in (
                "config_hash",
                "config_family_hash",
                "git_commit",
                "split_seed",
                "init_seed",
            )
        },
        "errors": errors,
        "warnings": warnings,
        "insufficient_seed_groups": insufficient,
        "invalid_seed_rows": invalid_seed_rows,
        "duplicate_run_identities": duplicate_runs,
        "mock_artifacts": mock_rows,
    }


def render_markdown(report: Dict[str, object]) -> str:
    status = "PASS" if report["ok"] else "FAIL"
    lines = [
        "# Experiment artifact audit",
        "",
        f"- Status: **{status}**",
        f"- Results: `{report['results_path']}`",
        f"- Rows: {report['row_count']}",
        f"- Dataset/model groups: {report['dataset_model_group_count']}",
        f"- Required seeds per group: {report['minimum_required_seeds']}",
        "",
    ]
    for title, key in (("Errors", "errors"), ("Warnings", "warnings")):
        lines.extend([f"## {title}", ""])
        values = report[key]
        if values:
            lines.extend(f"- {value}" for value in values)
        else:
            lines.append("- None")
        lines.append("")

    lines.extend(["## Insufficient seed groups", ""])
    groups = report["insufficient_seed_groups"]
    if groups:
        lines.extend(
            f"- `{item['dataset']} / {item['model']}`: "
            f"{item['seed_count']} seed(s) ({', '.join(item['seeds']) or 'none'})"
            for item in groups
        )
    else:
        lines.append("- None")
    lines.extend(["", "## Mock artifacts", ""])
    mocks = report["mock_artifacts"]
    if mocks:
        lines.extend(f"- `{item['path']}`: {item['mock_row_count']} mock row(s)" for item in mocks)
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("outputs/results.csv"))
    parser.add_argument("--scan-root", type=Path, default=Path("outputs"))
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Always exit zero after writing the report.",
    )
    parser.add_argument("--quiet", action="store_true", help="Do not print the JSON report.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = audit_results(
        args.results,
        min_seeds=max(1, int(args.min_seeds)),
        scan_root=args.scan_root,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    if not args.quiet:
        print(payload)
    return 0 if report["ok"] or args.report_only else 1


if __name__ == "__main__":
    raise SystemExit(main())
