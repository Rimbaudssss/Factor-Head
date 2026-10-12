from itertools import combinations
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def _to_str_series(s: pd.Series) -> pd.Series:
    """Convert a pandas Series to plain Python str values safely (pandas 3.0+)."""
    return s.astype(object).astype(str)


def _unique_preserve(items):
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _original_continuous_cols(preprocessor) -> list[str]:
    cols = getattr(preprocessor, "original_continuous_cols", None)
    if cols:
        return _unique_preserve(list(cols))
    meta = preprocessor.metadata
    assert meta is not None
    split_map = getattr(preprocessor, "zero_inflated_split_map", {}) or {}
    remap = {mapping.get("value_col"): original for original, mapping in split_map.items()}
    return _unique_preserve([remap.get(col, col) for col in meta.continuous_cols])


def _original_categorical_cols(preprocessor) -> list[str]:
    cols = getattr(preprocessor, "original_categorical_cols", None)
    cont_cols = set(_original_continuous_cols(preprocessor))
    if cols:
        return [col for col in _unique_preserve(list(cols)) if col not in cont_cols]
    meta = preprocessor.metadata
    assert meta is not None
    return [col for col in meta.original_columns if col not in cont_cols]


def _categorical_levels(
    preprocessor, col: str, real_df: pd.DataFrame, fake_df: pd.DataFrame
) -> list[str]:
    meta = preprocessor.metadata
    assert meta is not None
    if col in getattr(preprocessor, "_cat_raw_values", {}):
        return [str(v) for v in preprocessor._cat_raw_values[col]]
    if col in meta.categorical_values:
        return [str(v) for v in meta.categorical_values[col]]
    values = _to_str_series(pd.concat([real_df[col], fake_df[col]], axis=0, ignore_index=True))
    return values.drop_duplicates().tolist()


def _safe_categorical_cols(
    real_df: pd.DataFrame,
    fake_df: pd.DataFrame,
    cols: Sequence[str],
    *,
    max_unique: int = 500,
) -> list[str]:
    safe: list[str] = []
    for col in cols:
        if col not in real_df.columns or col not in fake_df.columns:
            continue
        try:
            real_unique = int(real_df[col].nunique(dropna=True))
            fake_unique = int(fake_df[col].nunique(dropna=True))
        except Exception:
            continue
        if real_unique > max_unique or fake_unique > max_unique:
            continue
        safe.append(col)
    return safe


def _ks_fallback(x: np.ndarray, y: np.ndarray) -> float:
    x = np.sort(x)
    y = np.sort(y)
    all_vals = np.sort(np.unique(np.concatenate([x, y])))
    if all_vals.size == 0:
        return 0.0
    cdf_x = np.searchsorted(x, all_vals, side="right") / max(1, x.size)
    cdf_y = np.searchsorted(y, all_vals, side="right") / max(1, y.size)
    return float(np.max(np.abs(cdf_x - cdf_y)))


def ks_stat(x: np.ndarray, y: np.ndarray) -> float:
    # For large samples scipy's exact p-value computation can hang;
    # use our fast fallback which only computes the statistic.
    if x.size > 10000 or y.size > 10000:
        return _ks_fallback(x, y)
    try:
        from scipy.stats import ks_2samp  # type: ignore

        return float(ks_2samp(x, y).statistic)
    except Exception:
        return _ks_fallback(x, y)


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = p.astype(np.float64) + eps
    q = q.astype(np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def marginal_metrics(
    real_df: pd.DataFrame, fake_df: pd.DataFrame, preprocessor
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    cont_scores = []
    for col in _original_continuous_cols(preprocessor):
        if col not in real_df.columns or col not in fake_df.columns:
            continue
        r = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy(np.float64)
        f = pd.to_numeric(fake_df[col], errors="coerce").dropna().to_numpy(np.float64)
        if r.size == 0 or f.size == 0:
            score = 1.0
        else:
            score = ks_stat(r, f)
        out[f"ks_{col}"] = float(score)
        cont_scores.append(score)
    out["marginal_cont_ks_mean"] = float(np.mean(cont_scores)) if cont_scores else 0.0

    cat_scores = []
    safe_cat_cols = _safe_categorical_cols(
        real_df, fake_df, _original_categorical_cols(preprocessor)
    )
    out["marginal_cat_cols_evaluated"] = float(len(safe_cat_cols))
    out["marginal_cat_cols_skipped_high_card"] = float(
        max(0, len(_original_categorical_cols(preprocessor)) - len(safe_cat_cols))
    )
    for col in safe_cat_cols:
        if col not in real_df.columns or col not in fake_df.columns:
            continue
        cats = _categorical_levels(preprocessor, col, real_df, fake_df)
        r_counts = (
            _to_str_series(real_df[col])
            .value_counts()
            .reindex(cats, fill_value=0)
            .to_numpy(np.float64)
        )
        f_counts = (
            _to_str_series(fake_df[col])
            .value_counts()
            .reindex(cats, fill_value=0)
            .to_numpy(np.float64)
        )
        score = js_divergence(r_counts, f_counts)
        out[f"js_{col}"] = float(score)
        cat_scores.append(score)
    out["marginal_cat_js_mean"] = float(np.mean(cat_scores)) if cat_scores else 0.0
    return out


def _cramers_v(x: pd.Series, y: pd.Series, max_unique: int = 500) -> float:
    x = _to_str_series(x)
    y = _to_str_series(y)
    # Guard against OOM: skip if either column has too many unique values
    if x.nunique() > max_unique or y.nunique() > max_unique:
        return 0.0
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    obs = table.to_numpy(np.float64)
    n = float(obs.sum())
    if n <= 0.0:
        return 0.0
    row_sum = obs.sum(axis=1, keepdims=True)
    col_sum = obs.sum(axis=0, keepdims=True)
    expected = (row_sum @ col_sum) / n
    mask = expected > 1e-12
    chi = np.zeros_like(obs, dtype=np.float64)
    chi[mask] = ((obs - expected) ** 2 / expected)[mask]
    chi2 = float(np.sum(chi))
    phi2 = max(0.0, chi2 / n)
    r, k = obs.shape
    denom = max(1e-12, min(k - 1, r - 1))
    return float(np.sqrt(phi2 / denom))


def _correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    cats = _to_str_series(categories).to_numpy()
    vals = pd.to_numeric(values, errors="coerce").to_numpy(np.float64)
    keep = np.isfinite(vals)
    cats = cats[keep]
    vals = vals[keep]
    if len(vals) < 2:
        return 0.0
    overall_mean = float(np.mean(vals))
    ss_total = float(np.sum((vals - overall_mean) ** 2))
    if ss_total <= 1e-12:
        return 0.0
    ss_between = 0.0
    for cat in np.unique(cats):
        grp = vals[cats == cat]
        if len(grp) == 0:
            continue
        ss_between += float(len(grp) * (np.mean(grp) - overall_mean) ** 2)
    eta2 = min(1.0, max(0.0, ss_between / ss_total))
    return float(np.sqrt(eta2))


def categorical_dependency_metrics(
    real_df: pd.DataFrame, fake_df: pd.DataFrame, preprocessor
) -> Dict[str, float]:
    out: Dict[str, float] = {}

    raw_cat_cols = [
        col
        for col in _original_categorical_cols(preprocessor)
        if col in real_df.columns and col in fake_df.columns
    ]
    cat_cols = _safe_categorical_cols(real_df, fake_df, raw_cat_cols, max_unique=500)
    cont_cols = [
        col
        for col in _original_continuous_cols(preprocessor)
        if col in real_df.columns and col in fake_df.columns
    ]
    out["dep_cat_cols_evaluated"] = float(len(cat_cols))
    out["dep_cat_cols_skipped_high_card"] = float(max(0, len(raw_cat_cols) - len(cat_cols)))

    catcat_errs = []
    for c1, c2 in combinations(cat_cols, 2):
        rv = _cramers_v(real_df[c1], real_df[c2])
        fv = _cramers_v(fake_df[c1], fake_df[c2])
        catcat_errs.append(abs(rv - fv))
    out["dep_catcat_cramersv_error_mean"] = float(np.mean(catcat_errs)) if catcat_errs else 0.0
    out["dep_catcat_pairs"] = float(len(catcat_errs))

    catcont_errs = []
    for cat_col in cat_cols:
        for cont_col in cont_cols:
            rv = _correlation_ratio(real_df[cat_col], real_df[cont_col])
            fv = _correlation_ratio(fake_df[cat_col], fake_df[cont_col])
            catcont_errs.append(abs(rv - fv))
    out["dep_catcont_eta_error_mean"] = float(np.mean(catcont_errs)) if catcont_errs else 0.0
    out["dep_catcont_pairs"] = float(len(catcont_errs))
    return out


def conditional_fidelity_metrics(
    real_df: pd.DataFrame,
    fake_df: pd.DataFrame,
    preprocessor,
    min_group_rows: int = 20,
    max_values_per_col: int = 20,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    raw_cat_cols = [
        col
        for col in _original_categorical_cols(preprocessor)
        if col in real_df.columns and col in fake_df.columns
    ]
    cat_cols = _safe_categorical_cols(real_df, fake_df, raw_cat_cols, max_unique=500)
    cont_cols = [
        col
        for col in _original_continuous_cols(preprocessor)
        if col in real_df.columns and col in fake_df.columns
    ]

    cont_scores = []
    cat_scores = []
    value_coverage = []
    evaluated_groups = 0

    for cond_col in cat_cols:
        cond_values_all = _categorical_levels(preprocessor, cond_col, real_df, fake_df)
        real_counts = _to_str_series(real_df[cond_col]).value_counts()
        cond_values = cond_values_all
        if len(cond_values) > max_values_per_col:
            cond_values = [str(v) for v in real_counts.index[:max_values_per_col].tolist()]

        for cond_val in cond_values:
            r_mask = _to_str_series(real_df[cond_col]) == cond_val
            f_mask = _to_str_series(fake_df[cond_col]) == cond_val
            r_n = int(r_mask.sum())
            f_n = int(f_mask.sum())
            if r_n < min_group_rows:
                continue

            value_coverage.append(1.0 if f_n > 0 else 0.0)
            if f_n < min_group_rows:
                continue
            evaluated_groups += 1

            for cont_col in cont_cols:
                r = (
                    pd.to_numeric(real_df.loc[r_mask, cont_col], errors="coerce")
                    .dropna()
                    .to_numpy(np.float64)
                )
                f = (
                    pd.to_numeric(fake_df.loc[f_mask, cont_col], errors="coerce")
                    .dropna()
                    .to_numpy(np.float64)
                )
                if r.size == 0 or f.size == 0:
                    continue
                cont_scores.append(ks_stat(r, f))

            for cat_col in cat_cols:
                if cat_col == cond_col:
                    continue
                cats = _categorical_levels(preprocessor, cat_col, real_df, fake_df)
                r_counts = (
                    _to_str_series(real_df.loc[r_mask, cat_col])
                    .value_counts()
                    .reindex(cats, fill_value=0)
                    .to_numpy(np.float64)
                )
                f_counts = (
                    _to_str_series(fake_df.loc[f_mask, cat_col])
                    .value_counts()
                    .reindex(cats, fill_value=0)
                    .to_numpy(np.float64)
                )
                cat_scores.append(js_divergence(r_counts, f_counts))

    out["conditional_cont_ks_mean"] = float(np.mean(cont_scores)) if cont_scores else 0.0
    out["conditional_cat_js_mean"] = float(np.mean(cat_scores)) if cat_scores else 0.0
    out["conditional_value_coverage"] = float(np.mean(value_coverage)) if value_coverage else 0.0
    out["conditional_groups_evaluated"] = float(evaluated_groups)
    out["conditional_cat_cols_skipped_high_card"] = float(max(0, len(raw_cat_cols) - len(cat_cols)))
    return out


def corr_error(
    real_x: np.ndarray, fake_x: np.ndarray, cont_indices=None, on_all_dims: bool = False
) -> float:
    if not on_all_dims and cont_indices is not None and len(cont_indices) > 0:
        real_x = real_x[:, cont_indices]
        fake_x = fake_x[:, cont_indices]
    if real_x.shape[1] < 2:
        return 0.0
    c1 = np.corrcoef(real_x, rowvar=False)
    c2 = np.corrcoef(fake_x, rowvar=False)
    c1 = np.nan_to_num(c1, nan=0.0, posinf=0.0, neginf=0.0)
    c2 = np.nan_to_num(c2, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.linalg.norm(c1 - c2, ord="fro"))


def _prepare_xy(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str):
    X_train = train_df.drop(columns=[target_col]).copy()
    y_train = train_df[target_col].copy()
    X_test = test_df.drop(columns=[target_col]).copy()
    y_test = test_df[target_col].copy()
    train_enc = pd.get_dummies(X_train, drop_first=False)
    test_enc = pd.get_dummies(X_test, drop_first=False)
    test_enc = test_enc.reindex(columns=train_enc.columns, fill_value=0)
    X_train_enc = train_enc.to_numpy(np.float32)
    X_test_enc = test_enc.to_numpy(np.float32)
    return X_train_enc, y_train, X_test_enc, y_test


def _normalize_label_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(object)
        .where(series.notna(), "__NAN__")
        .astype(str)
        .str.strip()
        .str.rstrip(".")
    )


def _coerce_to_known_labels(
    series: pd.Series, valid_labels: pd.Index, fallback_label: str
) -> pd.Series:
    normalized = _normalize_label_series(series)
    return normalized.where(normalized.isin(valid_labels), fallback_label)


def _single_class_classification_result(prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_auc": 0.5,
        f"{prefix}_f1": 0.0,
        f"{prefix}_acc": 0.0,
        f"{prefix}_skipped_single_class": 1.0,
    }


def _utility_prefix(base_prefix: str, backend: str) -> str:
    backend = str(backend).strip().lower()
    if backend in {"logreg", "linear"}:
        return base_prefix
    return f"{base_prefix}_{backend}"


def _backend_unavailable_result(base_prefix: str, backend: str, reason: str) -> Dict[str, float]:
    prefix = _utility_prefix(base_prefix, backend)
    return {
        f"{prefix}_skipped": 1.0,
        f"{prefix}_reason": str(reason),
    }


def _expand_proba_to_full_classes(
    proba: np.ndarray, class_indices: np.ndarray, n_classes: int
) -> np.ndarray:
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    full[:, class_indices.astype(int)] = proba
    return full


def _classification_utility_result(
    *,
    clf,
    X_train: np.ndarray,
    y_train_enc: np.ndarray,
    X_test: np.ndarray,
    y_test_enc: np.ndarray,
    n_classes: int,
    prefix: str,
    accuracy_score,
    f1_score,
    roc_auc_score,
) -> Dict[str, float]:
    results: Dict[str, float] = {}
    if len(np.unique(y_train_enc)) < 2:
        results.update(_single_class_classification_result(prefix))
        return results

    # Re-encode labels to contiguous 0..K-1 so that classifiers like XGBoost
    # don't crash when the synthetic data is missing some classes.
    all_labels = np.union1d(np.unique(y_train_enc), np.unique(y_test_enc))
    label_map = {old: new for new, old in enumerate(all_labels)}
    y_train_fit = np.array([label_map[v] for v in y_train_enc])
    y_test_fit = np.array([label_map[v] for v in y_test_enc])
    n_classes_fit = len(all_labels)

    clf.fit(X_train, y_train_fit)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    results[f"{prefix}_acc"] = float(accuracy_score(y_test_fit, pred))

    if n_classes_fit <= 2:
        if len(np.unique(y_test_fit)) < 2:
            results[f"{prefix}_auc"] = 0.5
        else:
            results[f"{prefix}_auc"] = float(roc_auc_score(y_test_fit, proba[:, 1]))
        results[f"{prefix}_f1"] = float(f1_score(y_test_fit, pred))
    else:
        proba_full = _expand_proba_to_full_classes(proba, clf.classes_, n_classes_fit)
        if len(np.unique(y_test_fit)) < 2:
            results[f"{prefix}_auc"] = 0.5
        else:
            try:
                results[f"{prefix}_auc"] = float(
                    roc_auc_score(
                        y_test_fit,
                        proba_full,
                        multi_class="ovr",
                        average="macro",
                        labels=np.arange(n_classes_fit),
                    )
                )
            except ValueError:
                results[f"{prefix}_auc"] = 0.5
        results[f"{prefix}_f1"] = float(f1_score(y_test_fit, pred, average="macro"))
    return results


def _regression_utility_result(
    *,
    reg,
    X_train: np.ndarray,
    y_train: pd.Series,
    X_test: np.ndarray,
    y_test: pd.Series,
    prefix: str,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
) -> Dict[str, float]:
    reg.fit(X_train, y_train.to_numpy(np.float64))
    pred = reg.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test.to_numpy(np.float64), pred)))
    return {
        f"{prefix}_r2": float(r2_score(y_test.to_numpy(np.float64), pred)),
        f"{prefix}_rmse": rmse,
        f"{prefix}_mae": float(mean_absolute_error(y_test.to_numpy(np.float64), pred)),
    }


def utility_tstr(
    real_test_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: Optional[str],
    task_type: Optional[str],
    eval_cfg: Optional[Dict] = None,
) -> Dict[str, float]:
    """Train on Synthetic, Test on Real (TSTR) utility evaluation.

    Backends: logreg, mlp, xgb.
    """
    if target_col is None or task_type is None:
        return {"utility_skipped": 1.0, "utility_reason": "target_col or task_type not specified"}
    if target_col not in real_test_df.columns or target_col not in synth_df.columns:
        return {"utility_skipped": 1.0, "utility_reason": f"target_col '{target_col}' missing"}

    try:
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            mean_absolute_error,
            mean_squared_error,
            r2_score,
            roc_auc_score,
        )
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import LabelEncoder, StandardScaler
    except ImportError:
        return {"utility_skipped": 1.0, "utility_reason": "scikit-learn not installed"}

    task_type = task_type.lower()
    eval_cfg = eval_cfg or {}
    requested_backends = [
        str(name).strip().lower()
        for name in eval_cfg.get("utility_models", ["logreg", "mlp", "xgb"])
        if str(name).strip()
    ]
    backends = []
    for name in requested_backends:
        if name not in backends:
            backends.append(name)
    if not backends:
        backends = ["logreg"]
    random_state = int(eval_cfg.get("utility_random_state", 42))
    results: Dict[str, float] = {}

    # TSTR: train on synthetic, test on real test.
    X_syn, y_syn, X_real_test, y_real_test = _prepare_xy(synth_df, real_test_df, target_col)

    if task_type in {"binary", "multi"}:
        le = LabelEncoder()
        real_label_space = _normalize_label_series(y_real_test)
        synth_label_space = _normalize_label_series(y_syn)
        valid_labels = pd.Index(
            pd.concat([real_label_space, synth_label_space], ignore_index=True)
            .drop_duplicates()
            .tolist()
        )
        if len(valid_labels) == 0:
            return {"utility_skipped": 1.0, "utility_reason": "no valid labels"}
        fallback_label = str(real_label_space.value_counts().idxmax())

        le.fit(valid_labels.tolist())
        y_syn_enc = le.transform(_coerce_to_known_labels(y_syn, valid_labels, fallback_label))
        y_real_test_enc = le.transform(
            _coerce_to_known_labels(y_real_test, valid_labels, fallback_label)
        )
        n_classes = len(le.classes_)

        def _make_classifier(backend: str):
            backend = backend.lower()
            if backend == "logreg":
                return make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=int(eval_cfg.get("utility_logreg_max_iter", 500)),
                        n_jobs=None,
                        random_state=random_state,
                    ),
                )
            if backend == "mlp":
                hidden = eval_cfg.get("utility_mlp_hidden", [256, 128])
                if isinstance(hidden, (int, float)):
                    hidden = [int(hidden)]
                hidden = tuple(int(v) for v in hidden)
                return make_pipeline(
                    StandardScaler(),
                    MLPClassifier(
                        hidden_layer_sizes=hidden,
                        batch_size=int(eval_cfg.get("utility_mlp_batch_size", 256)),
                        max_iter=int(eval_cfg.get("utility_mlp_max_iter", 300)),
                        alpha=float(eval_cfg.get("utility_mlp_alpha", 1e-4)),
                        learning_rate_init=float(
                            eval_cfg.get("utility_mlp_learning_rate_init", 1e-3)
                        ),
                        early_stopping=bool(eval_cfg.get("utility_mlp_early_stopping", True)),
                        n_iter_no_change=int(eval_cfg.get("utility_mlp_n_iter_no_change", 20)),
                        random_state=random_state,
                    ),
                )
            if backend == "xgb":
                try:
                    from xgboost import XGBClassifier  # type: ignore
                except Exception as exc:
                    raise ImportError(f"xgboost unavailable: {exc}") from exc
                kwargs = dict(
                    n_estimators=int(eval_cfg.get("utility_xgb_n_estimators", 200)),
                    learning_rate=float(eval_cfg.get("utility_xgb_learning_rate", 0.05)),
                    max_depth=int(eval_cfg.get("utility_xgb_max_depth", 6)),
                    subsample=float(eval_cfg.get("utility_xgb_subsample", 0.8)),
                    colsample_bytree=float(eval_cfg.get("utility_xgb_colsample_bytree", 0.8)),
                    random_state=random_state,
                    n_jobs=int(eval_cfg.get("utility_xgb_n_jobs", -1)),
                    verbosity=0,
                )
                if n_classes == 2:
                    kwargs["objective"] = "binary:logistic"
                    kwargs["eval_metric"] = "logloss"
                else:
                    kwargs["objective"] = "multi:softprob"
                    kwargs["eval_metric"] = "mlogloss"
                return XGBClassifier(**kwargs)
            raise ValueError(f"Unsupported utility backend: {backend}")

        for backend in backends:
            prefix = _utility_prefix("tstr", backend)
            try:
                clf = _make_classifier(backend)
                results.update(
                    _classification_utility_result(
                        clf=clf,
                        X_train=X_syn,
                        y_train_enc=y_syn_enc,
                        X_test=X_real_test,
                        y_test_enc=y_real_test_enc,
                        n_classes=n_classes,
                        prefix=prefix,
                        accuracy_score=accuracy_score,
                        f1_score=f1_score,
                        roc_auc_score=roc_auc_score,
                    )
                )
            except ImportError as exc:
                results.update(_backend_unavailable_result("tstr", backend, str(exc)))
            except Exception as exc:
                results.update(_backend_unavailable_result("tstr", backend, f"fit_failed: {exc}"))

    elif task_type == "regression":

        def _make_regressor(backend: str):
            backend = backend.lower()
            if backend in {"logreg", "linear"}:
                return make_pipeline(
                    StandardScaler(),
                    LinearRegression(),
                )
            if backend == "mlp":
                hidden = eval_cfg.get("utility_mlp_hidden", [256, 128])
                if isinstance(hidden, (int, float)):
                    hidden = [int(hidden)]
                hidden = tuple(int(v) for v in hidden)
                return TransformedTargetRegressor(
                    regressor=make_pipeline(
                        StandardScaler(),
                        MLPRegressor(
                            hidden_layer_sizes=hidden,
                            batch_size=int(eval_cfg.get("utility_mlp_batch_size", 256)),
                            max_iter=int(eval_cfg.get("utility_mlp_max_iter", 300)),
                            alpha=float(eval_cfg.get("utility_mlp_alpha", 1e-4)),
                            learning_rate_init=float(
                                eval_cfg.get("utility_mlp_learning_rate_init", 1e-3)
                            ),
                            early_stopping=bool(eval_cfg.get("utility_mlp_early_stopping", True)),
                            n_iter_no_change=int(eval_cfg.get("utility_mlp_n_iter_no_change", 20)),
                            random_state=random_state,
                        ),
                    ),
                    transformer=StandardScaler(),
                )
            if backend == "xgb":
                try:
                    from xgboost import XGBRegressor  # type: ignore
                except Exception as exc:
                    raise ImportError(f"xgboost unavailable: {exc}") from exc
                return XGBRegressor(
                    n_estimators=int(eval_cfg.get("utility_xgb_n_estimators", 200)),
                    learning_rate=float(eval_cfg.get("utility_xgb_learning_rate", 0.05)),
                    max_depth=int(eval_cfg.get("utility_xgb_max_depth", 6)),
                    subsample=float(eval_cfg.get("utility_xgb_subsample", 0.8)),
                    colsample_bytree=float(eval_cfg.get("utility_xgb_colsample_bytree", 0.8)),
                    random_state=random_state,
                    n_jobs=int(eval_cfg.get("utility_xgb_n_jobs", -1)),
                    verbosity=0,
                )
            raise ValueError(f"Unsupported utility backend: {backend}")

        for backend in backends:
            prefix = _utility_prefix("tstr", backend)
            try:
                reg = _make_regressor(backend)
                results.update(
                    _regression_utility_result(
                        reg=reg,
                        X_train=X_syn,
                        y_train=y_syn,
                        X_test=X_real_test,
                        y_test=y_real_test,
                        prefix=prefix,
                        mean_absolute_error=mean_absolute_error,
                        mean_squared_error=mean_squared_error,
                        r2_score=r2_score,
                    )
                )
            except ImportError as exc:
                results.update(_backend_unavailable_result("tstr", backend, str(exc)))
            except Exception as exc:
                results.update(_backend_unavailable_result("tstr", backend, f"fit_failed: {exc}"))
    else:
        return {"utility_skipped": 1.0, "utility_reason": f"Unsupported task_type: {task_type}"}

    return results


# backward-compat alias
utility_tstr_trts = utility_tstr


def try_sdmetrics_score(
    real_df: pd.DataFrame, fake_df: pd.DataFrame, preprocessor
) -> Dict[str, float]:
    try:
        from sdmetrics.reports.single_table import QualityReport  # type: ignore
    except Exception:
        return {"sdmetrics_available": 0.0}

    metadata = {"columns": {}}
    cont_cols = set(_original_continuous_cols(preprocessor))
    for col in real_df.columns:
        if col in cont_cols:
            metadata["columns"][col] = {"sdtype": "numerical"}
        else:
            metadata["columns"][col] = {"sdtype": "categorical"}
    try:
        import io
        import contextlib

        report = QualityReport()
        with contextlib.redirect_stdout(io.StringIO()):
            report.generate(real_data=real_df, synthetic_data=fake_df, metadata=metadata)
        score = float(report.get_score())
        return {"sdmetrics_available": 1.0, "sdmetrics_overall": score}
    except Exception as e:
        return {"sdmetrics_available": 0.0, "sdmetrics_error": str(e)}


def compute_dcr(
    real_x: np.ndarray,
    fake_x: np.ndarray,
    sample_size: int = 2000,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Distance to Closest Record (DCR): for each synthetic sample, compute the nearest
    real-train sample distance. Larger values imply lower memorization risk.
    """
    if real_x.ndim != 2 or fake_x.ndim != 2:
        raise ValueError(
            f"real_x and fake_x must be 2D arrays, got {real_x.shape} and {fake_x.shape}"
        )
    if real_x.shape[1] != fake_x.shape[1]:
        raise ValueError(f"Feature dims do not match: {real_x.shape[1]} vs {fake_x.shape[1]}")
    if len(real_x) == 0 or len(fake_x) == 0:
        return {
            "privacy_dcr_mean": 0.0,
            "privacy_dcr_5th_percentile": 0.0,
            "privacy_exact_match_rate": 0.0,
        }

    from sklearn.metrics import pairwise_distances

    rng = np.random.default_rng(random_state)
    n_real = min(len(real_x), int(sample_size))
    n_fake = min(len(fake_x), int(sample_size))
    real_idx = rng.choice(len(real_x), size=n_real, replace=False)
    fake_idx = rng.choice(len(fake_x), size=n_fake, replace=False)
    rx = np.nan_to_num(real_x[real_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    fx = np.nan_to_num(fake_x[fake_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )

    dists = pairwise_distances(fx, rx, metric="euclidean")
    min_dists = np.min(dists, axis=1)
    return {
        "privacy_dcr_mean": float(np.mean(min_dists)),
        "privacy_dcr_5th_percentile": float(np.percentile(min_dists, 5)),
        "privacy_exact_match_rate": float(np.mean(min_dists <= 1e-8)),
    }


def compute_privacy_nndr(
    real_x: np.ndarray,
    fake_x: np.ndarray,
    sample_size: int = 2000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Nearest-neighbor distance ratio for memorization detection.

    For each synthetic row, compare distance to nearest real row against
    distance to nearest *other* synthetic row. Ratios below 1 indicate the
    sample is closer to real data than to the synthetic manifold itself.
    """
    if real_x.ndim != 2 or fake_x.ndim != 2:
        raise ValueError(
            f"real_x and fake_x must be 2D arrays, got {real_x.shape} and {fake_x.shape}"
        )
    if real_x.shape[1] != fake_x.shape[1]:
        raise ValueError(f"Feature dims do not match: {real_x.shape[1]} vs {fake_x.shape[1]}")
    if len(real_x) == 0 or len(fake_x) < 2:
        return {
            "privacy_nndr_mean": 0.0,
            "privacy_nndr_median": 0.0,
            "privacy_nndr_5th_percentile": 0.0,
            "privacy_nndr_below1_rate": 0.0,
        }

    from sklearn.metrics import pairwise_distances

    rng = np.random.default_rng(random_state)
    n_real = min(len(real_x), int(sample_size))
    n_fake = min(len(fake_x), int(sample_size))
    real_idx = rng.choice(len(real_x), size=n_real, replace=False)
    fake_idx = rng.choice(len(fake_x), size=n_fake, replace=False)
    rx = np.nan_to_num(real_x[real_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    fx = np.nan_to_num(fake_x[fake_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )

    d_real = pairwise_distances(fx, rx, metric="euclidean")
    nn_real = np.min(d_real, axis=1)

    d_fake = pairwise_distances(fx, fx, metric="euclidean")
    np.fill_diagonal(d_fake, np.inf)
    nn_fake = np.min(d_fake, axis=1)

    ratio = nn_real / np.maximum(nn_fake, 1e-12)
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size == 0:
        return {
            "privacy_nndr_mean": 0.0,
            "privacy_nndr_median": 0.0,
            "privacy_nndr_5th_percentile": 0.0,
            "privacy_nndr_below1_rate": 0.0,
        }

    return {
        "privacy_nndr_mean": float(np.mean(ratio)),
        "privacy_nndr_median": float(np.median(ratio)),
        "privacy_nndr_5th_percentile": float(np.percentile(ratio, 5)),
        "privacy_nndr_below1_rate": float(np.mean(ratio < 1.0)),
    }


def compute_dcr_holdout(
    real_train_x: np.ndarray,
    real_test_x: np.ndarray,
    fake_x: np.ndarray,
    sample_size: int = 2000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compare synth->train vs synth->holdout nearest distances.

    If synthetic rows are systematically closer to train than to unseen test,
    that suggests memorization / overfitting pressure.
    """
    if real_train_x.ndim != 2 or real_test_x.ndim != 2 or fake_x.ndim != 2:
        raise ValueError("real_train_x, real_test_x, and fake_x must be 2D arrays")
    if real_train_x.shape[1] != fake_x.shape[1] or real_test_x.shape[1] != fake_x.shape[1]:
        raise ValueError("Feature dims do not match for holdout DCR computation")
    if len(real_train_x) == 0 or len(real_test_x) == 0 or len(fake_x) == 0:
        return {
            "privacy_dcr_to_train_mean": 0.0,
            "privacy_dcr_to_test_mean": 0.0,
            "privacy_dcr_holdout_ratio": 0.0,
        }

    from sklearn.metrics import pairwise_distances

    rng = np.random.default_rng(random_state)
    n_train = min(len(real_train_x), int(sample_size))
    n_test = min(len(real_test_x), int(sample_size))
    n_fake = min(len(fake_x), int(sample_size))
    train_idx = rng.choice(len(real_train_x), size=n_train, replace=False)
    test_idx = rng.choice(len(real_test_x), size=n_test, replace=False)
    fake_idx = rng.choice(len(fake_x), size=n_fake, replace=False)

    tx = np.nan_to_num(real_train_x[train_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    hx = np.nan_to_num(real_test_x[test_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    fx = np.nan_to_num(fake_x[fake_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )

    d_train = pairwise_distances(fx, tx, metric="euclidean")
    d_test = pairwise_distances(fx, hx, metric="euclidean")
    nn_train = np.min(d_train, axis=1)
    nn_test = np.min(d_test, axis=1)

    return {
        "privacy_dcr_to_train_mean": float(np.mean(nn_train)),
        "privacy_dcr_to_test_mean": float(np.mean(nn_test)),
        "privacy_dcr_holdout_ratio": float(np.mean(nn_train) / max(np.mean(nn_test), 1e-12)),
    }


def condition_satisfaction_rate(
    conditioned_df: pd.DataFrame,
    requested_labels: pd.Series,
    target_col: Optional[str],
) -> Dict[str, float]:
    """Measure how often conditioned synthetic samples satisfy the requested target class."""
    if target_col is None or target_col not in conditioned_df.columns:
        return {}
    target = _normalize_label_series(conditioned_df[target_col])
    requested = _normalize_label_series(requested_labels)
    if len(target) == 0 or len(target) != len(requested):
        return {}

    out: Dict[str, float] = {}
    class_scores = []
    for label in requested.drop_duplicates().tolist():
        mask = requested == label
        if int(mask.sum()) == 0:
            continue
        score = float((target[mask] == label).mean())
        safe_label = str(label).replace(" ", "_")
        out[f"cond_sat_{safe_label}"] = score
        class_scores.append(score)
    out["cond_sat_mean"] = float(np.mean(class_scores)) if class_scores else 0.0
    return out


def feature_zero_ratio_metrics(
    real_df: pd.DataFrame, fake_df: pd.DataFrame, preprocessor
) -> Dict[str, float]:
    """Compare zero inflation patterns between real and synthetic continuous columns."""
    out: Dict[str, float] = {}
    errors = []
    for col in _original_continuous_cols(preprocessor):
        if col not in real_df.columns or col not in fake_df.columns:
            continue
        real_vals = pd.to_numeric(real_df[col], errors="coerce").fillna(0.0).to_numpy(np.float64)
        fake_vals = pd.to_numeric(fake_df[col], errors="coerce").fillna(0.0).to_numpy(np.float64)
        real_zero = float(np.mean(np.isclose(real_vals, 0.0)))
        fake_zero = float(np.mean(np.isclose(fake_vals, 0.0)))
        err = abs(real_zero - fake_zero)
        out[f"zero_ratio_real_{col}"] = real_zero
        out[f"zero_ratio_synth_{col}"] = fake_zero
        out[f"zero_ratio_err_{col}"] = err
        errors.append(err)
    out["zero_ratio_error_mean"] = float(np.mean(errors)) if errors else 0.0
    return out


def feature_variance_ratio_metrics(
    real_df: pd.DataFrame, fake_df: pd.DataFrame, preprocessor
) -> Dict[str, float]:
    """Compare continuous-column variance preservation between real and synthetic tables."""
    out: Dict[str, float] = {}
    ratio_errors = []
    for col in _original_continuous_cols(preprocessor):
        if col not in real_df.columns or col not in fake_df.columns:
            continue
        real_vals = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy(np.float64)
        fake_vals = pd.to_numeric(fake_df[col], errors="coerce").dropna().to_numpy(np.float64)
        if real_vals.size == 0 or fake_vals.size == 0:
            continue
        real_var = float(np.var(real_vals))
        fake_var = float(np.var(fake_vals))
        ratio = fake_var / max(real_var, 1e-12)
        err = abs(np.log(max(ratio, 1e-12)))
        out[f"var_real_{col}"] = real_var
        out[f"var_synth_{col}"] = fake_var
        out[f"var_ratio_{col}"] = ratio
        out[f"var_log_ratio_err_{col}"] = err
        ratio_errors.append(err)
    out["variance_log_ratio_error_mean"] = float(np.mean(ratio_errors)) if ratio_errors else 0.0
    return out


def compute_all_metrics(
    real_train_df: pd.DataFrame,
    real_test_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    real_train_x: np.ndarray,
    real_test_x: np.ndarray,
    synth_x: np.ndarray,
    preprocessor,
    target_col: Optional[str] = None,
    task_type: Optional[str] = None,
    eval_cfg: Optional[Dict] = None,
    corr_on_all_dims: bool = False,
    compute_sdmetrics: bool = False,
    dcr_sample_size: int = 2000,
) -> Dict[str, float]:
    eval_cfg = eval_cfg or {}
    out: Dict[str, float] = {}
    out["real_train_rows"] = float(len(real_train_df))
    out["real_test_rows"] = float(len(real_test_df))
    out["synthetic_rows"] = float(len(synth_df))
    out.update(marginal_metrics(real_test_df, synth_df, preprocessor))
    out.update(conditional_fidelity_metrics(real_test_df, synth_df, preprocessor))
    out.update(categorical_dependency_metrics(real_test_df, synth_df, preprocessor))
    out.update(feature_zero_ratio_metrics(real_test_df, synth_df, preprocessor))
    out.update(feature_variance_ratio_metrics(real_test_df, synth_df, preprocessor))
    meta = preprocessor.metadata
    assert meta is not None
    out["corr_error"] = corr_error(
        real_train_x, synth_x, cont_indices=meta.cont_indices, on_all_dims=corr_on_all_dims
    )
    dcr_real = real_train_x[:, meta.cont_indices] if len(meta.cont_indices) > 0 else real_train_x
    dcr_test = real_test_x[:, meta.cont_indices] if len(meta.cont_indices) > 0 else real_test_x
    dcr_fake = synth_x[:, meta.cont_indices] if len(meta.cont_indices) > 0 else synth_x
    if not eval_cfg.get("skip_privacy", False):
        out.update(compute_dcr(dcr_real, dcr_fake, sample_size=dcr_sample_size))
        out.update(compute_privacy_nndr(dcr_real, dcr_fake, sample_size=dcr_sample_size))
        out.update(compute_dcr_holdout(dcr_real, dcr_test, dcr_fake, sample_size=dcr_sample_size))
    if eval_cfg.get("tstr_enabled", True):
        out.update(utility_tstr(real_test_df, synth_df, target_col, task_type, eval_cfg=eval_cfg))
        # TRTR uses the same held-out test set with real training rows.
        trtr_raw = utility_tstr(
            real_test_df, real_train_df, target_col, task_type, eval_cfg=eval_cfg
        )
        for k, v in trtr_raw.items():
            out[k.replace("tstr", "trtr", 1)] = v
    if compute_sdmetrics:
        out.update(try_sdmetrics_score(real_test_df, synth_df, preprocessor))
    return out


# ------------------------------------------------------------------ #
#  Support recovery metrics                                           #
# ------------------------------------------------------------------ #


def support_recovery_metrics(
    learned_support: np.ndarray,
    true_support: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute precision, recall, F1 for binary support recovery.

    Parameters
    ----------
    learned_support : ndarray [n_features, m_factors]
        Learned support probabilities (values in [0, 1]).
    true_support : ndarray [n_features, m_factors]
        Ground-truth binary support (0 or 1).
    threshold : float
        Threshold to binarize learned_support.

    Returns
    -------
    dict with keys: support_precision, support_recall, support_f1
    """
    pred = (np.asarray(learned_support) >= threshold).astype(float)
    gt = (np.asarray(true_support) > 0).astype(float)
    tp = float((pred * gt).sum())
    fp = float((pred * (1 - gt)).sum())
    fn = float(((1 - pred) * gt).sum())
    precision = tp / max(tp + fp, 1e-8)
    recall = tp / max(tp + fn, 1e-8)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    hamming = float(np.abs(pred - gt).mean())

    # AUPRC (soft scores vs binary ground truth) via simple trapezoidal approx
    auprc = _support_auprc(np.asarray(learned_support), gt)

    return {
        "support_precision": precision,
        "support_recall": recall,
        "support_f1": f1,
        "support_hamming": hamming,
        "support_auprc": auprc,
    }


def _support_auprc(scores: np.ndarray, gt: np.ndarray) -> float:
    """Compute area under precision-recall curve for flat support matrix."""
    scores_flat = scores.ravel()
    gt_flat = gt.ravel()
    if gt_flat.sum() == 0 or gt_flat.sum() == len(gt_flat):
        return float(gt_flat.mean())
    # Sort by descending score
    order = np.argsort(-scores_flat)
    gt_sorted = gt_flat[order]
    tp_cum = np.cumsum(gt_sorted)
    fp_cum = np.cumsum(1 - gt_sorted)
    prec = tp_cum / (tp_cum + fp_cum + 1e-12)
    rec = tp_cum / (gt_flat.sum() + 1e-12)
    # Trapezoidal AUC
    auc = float(np.trapz(prec, rec))
    return max(0.0, min(1.0, auc))
