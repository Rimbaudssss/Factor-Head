# Benchmark data

Local datasets are intentionally excluded from source control. Acquire them
from the providers, retain their attribution, and review their terms before
redistributing raw or processed records.

The runner expects the following CSV files. Paths and targets can be changed
in `configs/datasets.yaml`.

| Dataset | File | Target | Task |
| --- | --- | --- | --- |
| Bank Marketing | `bank_marketing.csv` | `subscribed` | Binary classification |
| Diabetes 130-US Hospitals | `diabetes_hospital.csv` | `readmitted` | Multiclass classification |
| Covertype | `covertype.csv` | `Cover_Type` | Multiclass classification |
| OULAD | `oulad.csv` | `outcome` | Binary classification |
| Amazon Employee Access | `amazon_access.csv` | `action` | Binary classification |
| YearPredictionMSD | `year_prediction_msd.csv` | `year` | Regression |
| NYC Airbnb 2019 | `nyc_airbnb.csv` | `price` | Regression |

## Importing data

From the repository root:

```bash
python scripts/import_datasets.py --datasets bank_marketing covertype diabetes_hospital amazon_access
```

OULAD and NYC Airbnb require the optional Kaggle downloader:

```bash
python -m pip install -r requirements-data.txt
python scripts/import_datasets.py --datasets oulad nyc_airbnb
```

The script also supports Default of Credit Card Clients and King County House
Sales, which are not in the default benchmark registry. `--datasets all`
means all supported importers, not all default benchmark datasets.
YearPredictionMSD has no importer here; obtain it separately and create a CSV
with its target named `year`. Downloaded or reconstructed tables are not
guaranteed to reproduce an archived run: compare row counts, column order,
preprocessing choices, and split metadata before comparing results.

The importer's transformations include:

- Bank: rename `y` to `subscribed`.
- Diabetes: remove identifiers, handle missing fields, and group diagnosis codes.
- OULAD: join student, registration, and activity tables; derive `outcome` from
  `final_result`, then exclude that source label from features.
- NYC Airbnb: remove identifier/text/date fields, retain positive prices, and
  fill missing `reviews_per_month` with zero.

The full transformations are in `scripts/import_datasets.py`. Imported tables
are acquired datasets, not synthetic benchmark outputs.

## Providers

- [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype)
- [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- [Open University OULAD](https://analyse.kmi.open.ac.uk/open_dataset)
- [OpenML Amazon Employee Access](https://www.openml.org/d/4135)
- [UCI YearPredictionMSD](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd)
- [Kaggle NYC Airbnb 2019](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)

For Kaggle datasets, the exact dataset identifiers used by the importer are
recorded in its source. Downloading may require credentials or provider access.
Do not commit credentials or downloaded records.
