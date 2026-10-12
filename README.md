# FG

FG is a factorized, gated head for tabular generative models. It exposes
feature–factor routes and their univariate responses, with integrations for
CTGAN, TVAE, and TabDDPM. A heterogeneous basis bank is one response
parameterization; it does not define the framework's name.

## Installation

Use Python 3.10 or newer in a virtual environment. Install a PyTorch build
compatible with your GPU. First create an environment:

```bash
python -m venv .venv
```

Activate the virtual environment before installing dependencies. On Linux
and macOS, use `source .venv/bin/activate`; on Windows PowerShell, use
`.venv/Scripts/Activate.ps1`.

Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

CUDA is recommended for training. `project.device` in
`configs/default.yaml` accepts `auto`, `cuda`, or `cpu`. Set it to
`cuda` when CPU fallback is undesirable.

## Data

Dataset paths, target columns, and tasks are configured in
`configs/datasets.yaml`. Local CSV files are not part of the source release.
See [Data/README.md](Data/README.md) for acquisition and preprocessing.

For example:

```bash
python scripts/import_datasets.py --datasets bank_marketing
```

## Training and evaluation

The public model IDs are:

| ID | Model |
| --- | --- |
| `fg_ctgan` | FG-CTGAN |
| `fg_tvae` | FG-TVAE |
| `fg_ddpm` | FG-TabDDPM |
| `ctgan` | CTGAN |
| `tvae` | TVAE |
| `tabddpm` | TabDDPM |

Run one dataset with independent initialization seeds:

```bash
python scripts/run_experiments.py --config configs/default.yaml --dataset bank_marketing --models fg_ctgan fg_tvae fg_ddpm ctgan tvae tabddpm --seeds 42 43 44
```

The configured benchmark entry point is `python main_experiment.py`.
Review its `USER_CONFIG` before running; it selects datasets, models, seeds,
and training budgets. This entry point and `configs/default.yaml` are
different experiment recipes, not interchangeable settings.

Runs are written to `outputs/{dataset}/{model}/{seed}/`, with aggregated
records in `outputs/results.csv`. Configuration identities, Git commit,
initialization seed, and split seed are recorded. The default split seed is
held fixed across initialization seeds. Checkpoint files are retained unless
saving is explicitly disabled in the training configuration.

Evaluate an existing run using the same model configuration:

```bash
python scripts/run_experiments.py --config path/to/run/config.yaml --dataset bank_marketing --models fg_ddpm --seeds 44 --evaluate_only --checkpoint_path path/to/run/checkpoint.pt
```

Only load checkpoints and serialized preprocessors from trusted sources.

## Smoke checks and tests

A smoke check uses a small data subset and a short training budget; its output
is not benchmark evidence:

```bash
python scripts/check_baselines.py --dataset bank_marketing --models fg_ctgan fg_tvae fg_ddpm ctgan tvae tabddpm --rows 128 --device cuda
```

For development:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Set `FG_TEST_DEVICE=cuda` to exercise neural unit tests on a GPU. The default
is CPU for portable CI; these tests do not run the full benchmark.

## Tables and figures

Check run provenance and seed coverage before aggregating results:

```bash
python scripts/audit_experiment_artifacts.py --results outputs/results.csv --scan-root outputs
python scripts/make_tables.py --results_path outputs/results.csv --out_dir outputs/tables
python scripts/make_figures.py --results_path outputs/results.csv --runs_root outputs --out_dir outputs/figures --formats png,pdf
```

Formal table export requires at least three successful, matched seeds per
comparison by default. Dataset macro-averages are calculated within each
seed, then summarized across seeds. An exploratory table can use
`--allow_incomplete_seeds`, but must not be presented as a completed
multi-seed benchmark.

Interpretability figures need the run's checkpoint, configuration,
preprocessor, and support/basis exports. Use the same checkpoint, EMA state,
and exported hard support when comparing global and sample-level views.
Static gate weights are not sample-level response contributions.

## Model structure

A shared trunk produces factors `u`. Each original feature receives a gated
sum of factor-specific univariate responses. Categorical output coordinates
share the feature's support row.

```text
G[j,k] = support[j,k] × strength[j,k]
phi[j,k](u[k]) = base[j,k](u[k]) + sum_q pi[j,k,q] × basis_response[j,k,q](u[k])
s[j] = bias[j] + sum_k G[j,k] × phi[j,k](u[k])
```

The default response bank uses Chebyshev, Fourier, and piecewise-linear
families. Uniform mixing fixes all three family weights to one third;
its mixture entropy and dominant share are constants, not seed-dependent
statistics. Alternative response heads are available as controls.

Support sparsity is a model-internal routing statistic. It does not, by
itself, establish semantic factors, causal relations, or correct real-data
support. Output refinement, residual mixing, and the diffusion skip path
must be included or explicitly excluded when reporting an additive
decomposition. The FG head's decomposition is not automatically a
decomposition of the final sampled table row.

## Repository layout

```text
configs/             Experiment and dataset configuration
src/                 Models, preprocessing, training, evaluation, and plotting
baselines/           Shared baseline progress utilities
scripts/             Dataset, experiment, audit, and export entry points
tests/               Model compatibility and evaluation protocol tests
Data/README.md       Data acquisition notes
.github/workflows/   Automated checks
```

FG is the public model name. Historical FGKAN identifiers and Python class
names remain supported as compatibility aliases, so archived configurations
and checkpoints can still be read. New runs use FG IDs; existing result
files are not rewritten during migration.

## Licensing

Original FG contributions are licensed under [Apache-2.0](LICENSE).
Third-party code and dependencies retain their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). In particular, CTGAN 0.12.1
uses BUSL-1.1, so a project license must not be assumed to relicense its
adaptations. Datasets require a separate review of their upstream terms.

