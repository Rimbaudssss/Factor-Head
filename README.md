# FGKAN-Tab

Code for the FGKAN-Tab experiments. The repository trains tabular generative models, evaluates synthetic data quality with TSTR and marginal statistics, and exports the tables and figures used in the paper.

The release benchmark uses six models:

| Key | Paper label |
| --- | --- |
| `fgkan_ctgan` | FGKAN-CTGAN |
| `fgkan_tvae` | FGKAN-TVAE |
| `fgkan-TabDDPM` | FGKAN-TabDDPM |
| `ctgan` | CTGAN |
| `tvae` | TVAE |
| `tabddpm` | TabDDPM |

`fgkan-TabDDPM` is the canonical key for the FGKAN TabDDPM variant.

## What to Run First

These commands check that the code imports, that the TabDDPM path accepts the canonical model key, and that the paper tables can be regenerated from the included result CSV.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python -m py_compile main_experiment.py scripts/run_experiments.py scripts/make_tables.py scripts/make_figures.py
python scripts/check_baselines.py --dataset bank_marketing --models fgkan-TabDDPM tabddpm --rows 64
python scripts/make_tables.py --results_path outputs/results.csv --out_dir outputs --decimals 3
```

On Linux or macOS, activate the environment with:

```bash
source .venv/bin/activate
```

The smoke check uses a small row subset and should finish quickly. A full benchmark run is much longer and should be run on a CUDA GPU.

## Files

```text
configs/
  default.yaml          # default model, metric, and paper settings
  datasets.yaml         # dataset paths and target columns

src/
  data.py               # dataset loading and preprocessing families
  fg_core.py            # sparse factorized FGKAN decoder
  fg_ddpm.py            # FGKAN-TabDDPM model
  fg_vae.py             # FGKAN-TVAE model
  ctgan_fg.py           # FGKAN-CTGAN generator
  train_ctgan.py        # CTGAN and FGKAN-CTGAN training
  train_tvae.py         # TVAE and FGKAN-TVAE training
  train_ddpm.py         # TabDDPM and FGKAN-TabDDPM training
  eval.py               # synthetic-data metrics and TSTR evaluation
  plotting.py           # plotting utilities

scripts/
  run_experiments.py    # single-dataset runner
  check_baselines.py    # short smoke test
  make_tables.py        # table export
  make_figures.py       # figure export

main_experiment.py      # configured full benchmark
outputs/results.csv     # collected benchmark results
outputs/paper_*.{csv,md,tex}
```

## Installation

The code is tested with Python 3.10+ and PyTorch 2.x.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Dependencies are listed in `requirements.txt`. If the package resolver installs a NumPy/SciPy pair that emits compatibility warnings, pin NumPy to a version accepted by the installed SciPy and scikit-learn builds.

## Data Setup

The default dataset file paths are in `configs/datasets.yaml`.

| Dataset | CSV path | Target | Task |
| --- | --- | --- | --- |
| `bank_marketing` | `Data/bank_marketing.csv` | `subscribed` | binary |
| `diabetes_hospital` | `Data/diabetes_hospital.csv` | `readmitted` | multi |
| `covertype` | `Data/covertype.csv` | `Cover_Type` | multi |
| `oulad` | `Data/oulad.csv` | `outcome` | binary |
| `amazon_access` | `Data/amazon_access.csv` | `action` | binary |
| `year_prediction_msd` | `Data/year_prediction_msd.csv` | `year` | regression |
| `nyc_airbnb` | `Data/nyc_airbnb.csv` | `price` | regression |

To use a different location, edit the corresponding `csv_path` entry:

```yaml
datasets:
  bank_marketing:
    csv_path: Data/bank_marketing.csv
    target_col: subscribed
    task_type: binary
```

The runner expects the target column to be present in the CSV header.

## Single-Dataset Runs

Use `scripts/run_experiments.py` for one dataset at a time.

```bash
python scripts/run_experiments.py ^
  --config configs/default.yaml ^
  --dataset bank_marketing ^
  --seeds 42 43 44 ^
  --models fgkan_ctgan fgkan_tvae fgkan-TabDDPM ctgan tvae tabddpm
```

Results are appended to:

```text
outputs/results.csv
outputs/{dataset}/{model}/{seed}/
```

The result writer deduplicates rows by `(dataset, model, seed)` when appending.

## Full Benchmark

Run the configured benchmark with:

```bash
python main_experiment.py
```

The editable settings are near the top of `main_experiment.py`:

| Setting | Purpose |
| --- | --- |
| `datasets` | dataset groups or explicit dataset names |
| `models` | release model list |
| `seeds` | random seeds |
| `dataset_common_train_steps` | common training budget |
| `dataset_baseline_batch_sizes` | CTGAN/TabDDPM batch sizes |
| `export_tables` | write paper tables after the run |
| `make_figures` | write paper figures after the run |

The script writes:

```text
outputs/results.csv
outputs/results_current.csv
outputs/{dataset}/{model}/{seed}/
```

`results_current.csv` contains only the rows from the most recent call to `main_experiment.py`.

## Paper Tables

The included `outputs/results.csv` can be used directly:

```bash
python scripts/make_tables.py ^
  --results_path outputs/results.csv ^
  --out_dir outputs ^
  --decimals 3
```

Outputs:

| File | Description |
| --- | --- |
| `paper_main_results.csv` | plain main table |
| `paper_main_results.md` | Markdown main table |
| `paper_main_results.tex` | LaTeX main table |
| `paper_full_results.csv` | plain per-dataset table |
| `paper_full_results.md` | Markdown per-dataset table |
| `paper_full_results.tex` | LaTeX per-dataset table |
| `paper_dataset_summary.*` | dataset statistics |
| `paper_support_recovery.*` | support recovery, if benchmark results exist |

For the main table, means are averaged over datasets after seed aggregation. The std column is aggregated from within-dataset seed standard deviations, not from variation across dataset means.

## Paper Figures

Figures require completed run directories because several panels read generated samples and FGKAN interpretability exports.

```bash
python scripts/make_figures.py ^
  --results_path outputs/results.csv ^
  --runs_root outputs ^
  --out_dir outputs/figures ^
  --formats png
```

Useful per-run files:

| File | Used for |
| --- | --- |
| `samples.csv` | fidelity and distribution plots |
| `config.yaml` | task and preprocessing metadata |
| `checkpoint.pt` | decoder/factor visualizations |
| `support_probs.csv` | support heatmaps |
| `support_thresholded.csv` | binary support plots |
| `strength.csv` | support strength plots |
| `gate_matrix.csv` | support times strength |
| `basis_weights_feature.csv` | basis-family analysis |
| `top_basis_family.csv` | dominant basis summaries |

If a figure is skipped, the usual cause is a missing run directory or missing interpretability export for that model.

## Metrics

Classification datasets report TSTR AUC, F1, accuracy, and categorical marginal Jensen-Shannon divergence (`CatJS`).

Regression datasets report TSTR `R^2`, RMSE, MAE, and continuous marginal Kolmogorov-Smirnov statistic (`ContKS`).

FGKAN models also export support sparsity, nonzero factors per feature (`NNZ/Feat`), and dominant basis concentration (`BasisDom`).

## Method Notes

FGKAN-Tab learns a sparse dependency graph between original features and latent factors. A shared trunk produces factors `u`, and each feature receives a gated additive response:

```text
support_jk = BinaryConcrete(alpha_jk, tau)
strength_jk = sigmoid(w_jk)
gate_jk = support_jk * strength_jk
phi_jk(u_k) = sum_f pi_jkf <c_jkf, B_f(u_k)>
s_j = sum_k gate_jk * phi_jk(u_k) + b_j
```

The support graph is feature-level. For categorical features, all encoded dimensions share the same support row.

The FGKAN head mixes Chebyshev, Fourier, and piecewise-linear basis families. The same support mechanism is used with CTGAN, TVAE, and TabDDPM backbones.

## Preprocessing

Preprocessing is matched within each backbone family.

| Models | Training data path |
| --- | --- |
| `ctgan`, `fgkan_ctgan` | CTGAN native transformer |
| `tvae`, `fgkan_tvae` | TVAE native transformer |
| `tabddpm`, `fgkan-TabDDPM` | TabDDPM-style quantile preprocessing |

Evaluation metadata is shared so downstream metrics are computed consistently across model families.

## Hardware and Runtime

The smoke test is intentionally small and is suitable for CPU checks. Full benchmark runs are expected to use a GPU. Runtime depends on dataset size, seed count, and the training budget in `main_experiment.py`.

For quick local debugging, reduce:

- `USER_CONFIG["seeds"]`,
- `USER_CONFIG["dataset_common_train_steps"]`,
- `train.sample_rows_eval`,
- the model list passed to `--models`.

## Common Problems

`Dataset CSV not found`

- Check `configs/datasets.yaml`.
- Check that the file exists under `Data/`.
- Check that the path is relative to the repository root.

`Unsupported model`

- Use one of the six model keys listed at the top.
- The FGKAN TabDDPM key is `fgkan-TabDDPM`.

`paper_support_recovery not written`

- This is expected unless `outputs/synthetic_support/benchmark_results.csv` exists.

Figures are missing

- Confirm that `outputs/{dataset}/{model}/{seed}/samples.csv` exists.
- For interpretability figures, confirm that the FGKAN run exported support and basis CSV files.

## Anonymous Submission

The repository does not require author-specific paths. If submitting anonymously, keep dataset paths relative and remove any generated files that contain local machine paths.

## Citation

Citation information will be added after the paper metadata is finalized.
