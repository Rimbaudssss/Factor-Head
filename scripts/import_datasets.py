"""Download public benchmark datasets and apply deterministic schema cleaning."""

import argparse
import io
import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
RAW_DIR = DATA_DIR / "_raw"


UCI_HEADERS = {
    "covertype": [
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
        "Wilderness_Area_1",
        "Wilderness_Area_2",
        "Wilderness_Area_3",
        "Wilderness_Area_4",
        *[f"Soil_Type_{i}" for i in range(1, 41)],
        "Cover_Type",
    ],
}


DATASET_SPECS: Dict[str, Dict[str, str]] = {
    "bank_marketing": {
        "description": "UCI Bank Marketing (bank-additional-full)",
        "output": "bank_marketing.csv",
    },
    "default_credit_card_clients": {
        "description": "UCI Default of Credit Card Clients",
        "output": "default_credit_card_clients.csv",
    },
    "diabetes_hospital": {
        "description": "UCI Diabetes 130-US Hospitals",
        "output": "diabetes_hospital.csv",
    },
    "covertype": {
        "description": "UCI Covertype",
        "output": "covertype.csv",
    },
    "oulad": {
        "description": "Open University Learning Analytics Dataset",
        "output": "oulad.csv",
    },
    "amazon_access": {
        "description": "Amazon Employee Access Challenge",
        "output": "amazon_access.csv",
    },
    "house_sales": {
        "description": "King County House Sales",
        "output": "house_sales.csv",
    },
    "nyc_airbnb": {
        "description": "NYC Airbnb Open Data 2019",
        "output": "nyc_airbnb.csv",
    },
}


def _download_bytes(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=120) as resp:
        return resp.read()


def _save_bytes(url: str, path: Path, force: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return path
    path.write_bytes(_download_bytes(url))
    return path


def _strip_object_cols(df: pd.DataFrame) -> pd.DataFrame:
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()
    return df


def _save_processed(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def _fetch_ucirepo_frame(dataset_id: int) -> pd.DataFrame:
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore
    except ImportError as e:
        raise ImportError(
            "ucimlrepo is required to import this dataset. Run: pip install ucimlrepo"
        ) from e

    dataset = fetch_ucirepo(id=dataset_id)
    features = dataset.data.features.copy()
    targets = dataset.data.targets
    if targets is None:
        return features.reset_index(drop=True)
    return pd.concat([features.reset_index(drop=True), targets.reset_index(drop=True)], axis=1)


def _bank_marketing(force: bool = False) -> Path:
    """Bank Marketing (bank-additional-full.csv): 41,188 rows, 20 inputs, binary target 'y'."""
    data = _download_bytes("https://archive.ics.uci.edu/static/public/222/bank+marketing.zip")
    outer = zipfile.ZipFile(io.BytesIO(data))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    with inner.open("bank-additional/bank-additional-full.csv") as f:
        df = pd.read_csv(f, sep=";")
    df = df.rename(columns={"y": "subscribed"})
    return _save_processed(df, DATA_DIR / DATASET_SPECS["bank_marketing"]["output"])


def _default_credit_card_clients(force: bool = False) -> Path:
    df = _fetch_ucirepo_frame(dataset_id=350)
    if "Y" not in df.columns:
        raise ValueError(
            "Unexpected Default Credit Card Clients schema: missing target column 'Y'."
        )
    df = df.rename(columns={"Y": "default_payment_next_month"})
    return _save_processed(df, DATA_DIR / DATASET_SPECS["default_credit_card_clients"]["output"])


def _icd9_to_category(code: str) -> str:
    """Map an ICD-9 diagnosis code to a broad clinical category.

    Follows Strack et al. (2014) grouping used in the original
    Diabetes 130-US Hospitals study.
    """
    if pd.isna(code) or str(code).strip() in ("", "?"):
        return "Other"
    code = str(code).strip()
    # E/V codes
    if code.startswith("E"):
        return "External"
    if code.startswith("V"):
        return "Supplementary"
    # Try numeric prefix
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    if 460 <= num <= 519 or num == 786:
        return "Respiratory"
    if 520 <= num <= 579 or num == 787:
        return "Digestive"
    if 250 <= num < 251:
        return "Diabetes"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def _diabetes_hospital(force: bool = False) -> Path:
    """Diabetes 130-US Hospitals: ~100K rows, multi-class target 'readmitted'."""
    df = _fetch_ucirepo_frame(dataset_id=296)
    # Drop ID columns
    for col in ["encounter_id", "patient_nbr"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    df = df.dropna(subset=["readmitted"]).reset_index(drop=True)
    # Replace '?' with NaN then drop cols with >40% missing
    df = df.replace("?", np.nan)
    missing_frac = df.isnull().mean()
    drop_cols = missing_frac[missing_frac > 0.4].index.tolist()
    if drop_cols:
        df = df.drop(columns=drop_cols)
    # Map ICD-9 diagnosis codes to 9 broad clinical categories (Strack et al.)
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[col] = df[col].apply(_icd9_to_category)
    # Drop constant columns (zero variance, e.g. examide, citoglipton)
    for col in df.columns:
        if df[col].nunique() <= 1:
            df = df.drop(columns=[col])
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna("Unknown")
    return _save_processed(df, DATA_DIR / DATASET_SPECS["diabetes_hospital"]["output"])


def _covertype(force: bool = False) -> Path:
    raw_dir = RAW_DIR / "covertype"
    gz_path = _save_bytes(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz",
        raw_dir / "covtype.data.gz",
        force=force,
    )
    df = pd.read_csv(gz_path, header=None, names=UCI_HEADERS["covertype"], compression="gzip")
    return _save_processed(df, DATA_DIR / DATASET_SPECS["covertype"]["output"])


def _oulad(force: bool = False) -> Path:
    """Open University Learning Analytics Dataset - binary classification."""
    try:
        import kagglehub

        path = kagglehub.dataset_download("anlgrbz/student-demographics-online-education-dataoulad")
    except ImportError as e:
        raise ImportError("kagglehub is required. Run: pip install kagglehub") from e

    student_info = pd.read_csv(os.path.join(path, "studentInfo.csv"))
    student_reg = pd.read_csv(os.path.join(path, "studentRegistration.csv"))
    student_vle = pd.read_csv(os.path.join(path, "studentVle.csv"))

    vle_agg = (
        student_vle.groupby(["id_student", "code_module", "code_presentation"])
        .agg(
            total_clicks=("sum_click", "sum"),
            n_vle_sessions=("sum_click", "count"),
            mean_clicks=("sum_click", "mean"),
        )
        .reset_index()
    )
    reg_agg = (
        student_reg.groupby(["id_student", "code_module", "code_presentation"])
        .agg(
            date_registration=("date_registration", "first"),
            date_unregistration=("date_unregistration", "first"),
        )
        .reset_index()
    )

    df = student_info.merge(
        vle_agg, on=["id_student", "code_module", "code_presentation"], how="left"
    )
    df = df.merge(reg_agg, on=["id_student", "code_module", "code_presentation"], how="left")
    df["total_clicks"] = df["total_clicks"].fillna(0)
    df["n_vle_sessions"] = df["n_vle_sessions"].fillna(0)
    df["mean_clicks"] = df["mean_clicks"].fillna(0)
    df["outcome"] = df["final_result"].map({"Pass": 1, "Distinction": 1, "Fail": 0, "Withdrawn": 0})
    df = df.dropna(subset=["outcome"]).reset_index(drop=True)
    df["outcome"] = df["outcome"].astype(int)
    df = df.drop(columns=[c for c in ["id_student", "final_result"] if c in df.columns])
    df["date_registration"] = df["date_registration"].fillna(-1).astype(int)
    df["date_unregistration"] = df["date_unregistration"].fillna(-1).astype(int)
    return _save_processed(df, DATA_DIR / DATASET_SPECS["oulad"]["output"])


def _amazon_access(force: bool = False) -> Path:
    """Amazon Employee Access Challenge - binary classification."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=4135, as_frame=True, parser="auto")
    df = bunch.frame
    if df is None or len(df) == 0:
        raise ValueError("Failed to fetch Amazon Access from OpenML")
    for c in ["ACTION", "action", "target", "Target", "class", "Class"]:
        if c in df.columns and c != "action":
            df = df.rename(columns={c: "action"})
            break
    return _save_processed(df, DATA_DIR / DATASET_SPECS["amazon_access"]["output"])


def _house_sales(force: bool = False) -> Path:
    """King County House Sales - regression."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=42092, as_frame=True, parser="auto")
    df = bunch.frame
    if df is None or len(df) == 0:
        raise ValueError("Failed to fetch House Sales from OpenML")
    for col in ["id", "date"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    return _save_processed(df, DATA_DIR / DATASET_SPECS["house_sales"]["output"])


def _nyc_airbnb(force: bool = False) -> Path:
    """NYC Airbnb Open Data 2019 - regression."""
    try:
        import kagglehub

        path = kagglehub.dataset_download("dgomonov/new-york-city-airbnb-open-data")
        csvs = [f for f in os.listdir(path) if f.endswith(".csv")]
        df = pd.read_csv(os.path.join(path, csvs[0]))
    except ImportError as e:
        raise ImportError("kagglehub is required. Run: pip install kagglehub") from e
    drop_cols = ["id", "name", "host_name", "host_id", "last_review"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = df[df["price"] > 0].reset_index(drop=True)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    return _save_processed(df, DATA_DIR / DATASET_SPECS["nyc_airbnb"]["output"])


DOWNLOADERS = {
    "bank_marketing": _bank_marketing,
    "default_credit_card_clients": _default_credit_card_clients,
    "diabetes_hospital": _diabetes_hospital,
    "covertype": _covertype,
    "oulad": _oulad,
    "amazon_access": _amazon_access,
    "house_sales": _house_sales,
    "nyc_airbnb": _nyc_airbnb,
}


def _resolve_datasets(names: Iterable[str]) -> List[str]:
    alias_map = {
        "default_of_credit_card_clients": "default_credit_card_clients",
        "default+of+credit+card+clients": "default_credit_card_clients",
        "bank": "bank_marketing",
        "bank_additional": "bank_marketing",
        "diabetes": "diabetes_hospital",
        "diabetes_130": "diabetes_hospital",
        "house": "house_sales",
        "king_county": "house_sales",
        "kc_house": "house_sales",
        "airbnb": "nyc_airbnb",
        "amazon": "amazon_access",
        "amazon_employee": "amazon_access",
    }
    cleaned = [
        alias_map.get(str(x).strip().lower(), str(x).strip().lower())
        for x in names
        if str(x).strip()
    ]
    if not cleaned or cleaned == ["all"]:
        return list(DATASET_SPECS.keys())
    unknown = sorted(set(cleaned) - set(DATASET_SPECS.keys()))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}. Available: {sorted(DATASET_SPECS.keys())}")
    seen = set()
    ordered: List[str] = []
    for name in cleaned:
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and preprocess benchmark datasets into Data/."
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["all"],
        help="Dataset names to import. Default: all available datasets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload and overwrite existing raw/processed files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    selected = _resolve_datasets(args.datasets)
    print(f"[info] data dir: {DATA_DIR}")
    for name in selected:
        existing = DATA_DIR / DATASET_SPECS[name]["output"]
        if existing.exists() and not args.force:
            print(f"[skip] {name}: {existing} already exists (use --force to replace)")
            continue
        print(f"[start] {name}: {DATASET_SPECS[name]['description']}")
        out_path = DOWNLOADERS[name](force=bool(args.force))
        print(f"[saved] {name} -> {out_path}")


if __name__ == "__main__":
    main()
