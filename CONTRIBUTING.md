# Contributing to FG

Install `requirements-dev.txt` in a virtual environment and run:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Use `FG_TEST_DEVICE=cuda` for GPU neural tests. Keep unit tests small and
self-contained; they must not download datasets or run the full benchmark.

Changes to model equations, training budgets, preprocessing, split rules, or
checkpoint selection need explicit tests and a description of their effect
on comparability. Renaming or refactoring must preserve existing state-dict
compatibility unless a migration is provided.

Use FG IDs for new runs. Keep historical name handling in `src/naming.py`
and compatibility aliases, rather than adding scattered special cases.
Retain comments that explain equations, tensor shapes, or non-obvious
constraints; remove stale experiment narratives and machine-specific paths.

Report failures and skipped runs explicitly. Compute uncertainty from the
declared independent units, and never infer missing seeds from aggregate
tables. Fixed-by-design statistics, such as uniform mixture entropy, are not
empirical seed uncertainty.

Do not commit datasets, checkpoints, logs, result bundles, secrets, or local
environment files. Reproduce a bug with a small fixture or configuration.
Include the relevant dependency versions and device when reporting an issue.

Original FG contributions use Apache-2.0. Before publishing a release,
establish the applicable terms for adapted third-party code and preserve
required upstream notices. See `THIRD_PARTY_NOTICES.md`.
