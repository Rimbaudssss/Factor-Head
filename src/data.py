import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer


@dataclass
class FeatureSpec:
    """Describes one original feature and its encoding in the table."""

    name: str
    kind: str  # "continuous" | "categorical"
    encoded_indices: List[int]
    output_dim: int  # 1 for continuous, len(encoded_indices) for categorical
    feature_index: int  # position in the feature_specs list


@dataclass
class TabularMetadata:
    original_columns: List[str]
    continuous_cols: List[str]
    categorical_cols: List[str]
    continuous_min: Dict[str, float]
    continuous_max: Dict[str, float]
    categorical_values: Dict[str, List[str]]
    encoded_columns: List[str]
    cont_indices: List[int]
    cat_groups: List[List[int]]
    cond_groups: List[List[int]]
    cont_dim: int
    cat_dim: int
    encoded_dim: int
    # New fields (optional – None for pre-existing pickled metadata)
    feature_specs: Optional[List[FeatureSpec]] = field(default=None)
    n_features: Optional[int] = field(default=None)
    continuous_feature_ids: Optional[List[int]] = field(default=None)
    categorical_feature_ids: Optional[List[int]] = field(default=None)
    feature_names: Optional[List[str]] = field(default=None)

    def get_feature_specs(self) -> List[FeatureSpec]:
        """Return feature specs, reconstructing from base fields if necessary (old pickles)."""
        specs = getattr(self, "feature_specs", None)
        if specs is not None:
            return specs
        result: List[FeatureSpec] = []
        feat_idx = 0
        for ci, col in enumerate(self.continuous_cols):
            enc_idx = self.cont_indices[ci]
            result.append(FeatureSpec(
                name=col, kind="continuous",
                encoded_indices=[enc_idx], output_dim=1,
                feature_index=feat_idx,
            ))
            feat_idx += 1
        for col, group in zip(self.categorical_cols, self.cat_groups):
            result.append(FeatureSpec(
                name=col, kind="categorical",
                encoded_indices=list(group), output_dim=len(group),
                feature_index=feat_idx,
            ))
            feat_idx += 1
        return result

    def build_feature_to_encoded_map(self) -> List[List[int]]:
        """Return ``feature_to_encoded[j] = list of encoded column indices`` for each original feature."""
        return [list(sp.encoded_indices) for sp in self.get_feature_specs()]

    def build_encoded_to_feature_map(self) -> List[int]:
        """Return ``encoded_to_feature[d] = feature_index`` for each encoded dimension."""
        mapping = [0] * self.encoded_dim
        for sp in self.get_feature_specs():
            for idx in sp.encoded_indices:
                mapping[idx] = sp.feature_index
        return mapping

    def expand_feature_matrix_to_encoded(self, feat_matrix: "np.ndarray") -> "np.ndarray":
        """Expand a [n_features, K] matrix to [encoded_dim, K] by repeating rows for categorical groups.

        Each encoded dimension gets the row of its parent feature.
        """
        e2f = self.build_encoded_to_feature_map()
        return feat_matrix[np.array(e2f)]

    def aggregate_encoded_tensor_to_feature(
        self,
        encoded_tensor: "np.ndarray",
        agg: str = "mean",
    ) -> "np.ndarray":
        """Aggregate a [encoded_dim, K] matrix to [n_features, K].

        Parameters
        ----------
        encoded_tensor : ndarray [encoded_dim, K]
        agg : str  ``"mean"`` | ``"max"`` | ``"sum"``
        """
        specs = self.get_feature_specs()
        n_features = len(specs)
        K = encoded_tensor.shape[1] if encoded_tensor.ndim == 2 else 1
        out = np.zeros((n_features, K), dtype=encoded_tensor.dtype)
        for sp in specs:
            chunk = encoded_tensor[sp.encoded_indices]
            if agg == "mean":
                out[sp.feature_index] = chunk.mean(axis=0)
            elif agg == "max":
                out[sp.feature_index] = chunk.max(axis=0)
            elif agg == "sum":
                out[sp.feature_index] = chunk.sum(axis=0)
            else:
                out[sp.feature_index] = chunk.mean(axis=0)
        return out

    def to_dict(self) -> Dict:
        return asdict(self)


class TabularPreprocessor:
    """
    Encodes table columns to vector x in R^d:
      x = [continuous_scaled, one_hot(categorical...)]
    """

    def __init__(
        self,
        categorical_cols: Optional[Sequence[str]] = None,
        continuous_cols: Optional[Sequence[str]] = None,
        infer_cat_threshold: int = 20,
        continuous_transform: str = "quantile",
        continuous_method_overrides: Optional[Dict[str, str]] = None,
        quantile_n_quantiles: int = 1000,
        quantile_output_distribution: str = "uniform",
        gmm_n_components: int = 10,
        gmm_weight_threshold: float = 0.005,
        gmm_reg_covar: float = 1e-4,
        gmm_std_scale: float = 4.0,
        zero_inflation_snap: bool = False,
        zero_inflation_threshold: float = 0.8,
        zero_snap_factor: float = 0.5,
        discrete_minmax_max_unique: int = 256,
        discrete_minmax_unique_ratio: float = 0.02,
        discrete_minmax_max_span: float = 1000.0,
        auto_discrete_max_unique: int = 100,
        auto_discrete_top1_ratio: float = 0.15,
        auto_discrete_top5_ratio: float = 0.5,
        zero_inflated_split_cols: Optional[Sequence[str]] = None,
        auto_zero_inflated_split: bool = True,
        auto_zero_split_min_positive_unique: int = 16,
        auto_drop_redundant_columns: bool = True,
        target_col: Optional[str] = None,
    ) -> None:
        self.categorical_cols_given = list(categorical_cols) if categorical_cols is not None else None
        self.continuous_cols_given = list(continuous_cols) if continuous_cols is not None else None
        self.infer_cat_threshold = infer_cat_threshold
        self.continuous_transform = str(continuous_transform).lower()
        self.continuous_method_overrides = {
            str(k): str(v).lower()
            for k, v in dict(continuous_method_overrides or {}).items()
            if str(v).lower() in {"minmax", "quantile", "gmm"}
        }
        self.quantile_n_quantiles = int(quantile_n_quantiles)
        self.quantile_output_distribution = str(quantile_output_distribution)
        self.gmm_n_components = int(gmm_n_components)
        self.gmm_weight_threshold = float(gmm_weight_threshold)
        self.gmm_reg_covar = float(gmm_reg_covar)
        self.gmm_std_scale = float(gmm_std_scale)
        self.zero_inflation_snap = bool(zero_inflation_snap)
        self.zero_inflation_threshold = float(zero_inflation_threshold)
        self.zero_snap_factor = float(zero_snap_factor)
        self.discrete_minmax_max_unique = int(discrete_minmax_max_unique)
        self.discrete_minmax_unique_ratio = float(discrete_minmax_unique_ratio)
        self.discrete_minmax_max_span = float(discrete_minmax_max_span)
        self.auto_discrete_max_unique = int(auto_discrete_max_unique)
        self.auto_discrete_top1_ratio = float(auto_discrete_top1_ratio)
        self.auto_discrete_top5_ratio = float(auto_discrete_top5_ratio)
        self.zero_inflated_split_cols_given = list(zero_inflated_split_cols) if zero_inflated_split_cols is not None else []
        self.auto_zero_inflated_split = bool(auto_zero_inflated_split)
        self.auto_zero_split_min_positive_unique = int(auto_zero_split_min_positive_unique)
        self.auto_drop_redundant_columns = bool(auto_drop_redundant_columns)
        self.target_col = target_col
        # Keep all continuous encoded features in a shared wide range so the generator
        # output domain matches both quantile-normal and minmax-style columns.
        self.minmax_feature_low = -5.0
        self.minmax_feature_high = 5.0
        self.metadata: Optional[TabularMetadata] = None
        self._cat_raw_values: Dict[str, List] = {}
        self.continuous_scalers: Dict[str, QuantileTransformer] = {}
        self.continuous_fill_values: Dict[str, float] = {}
        self.continuous_train_mins: Dict[str, float] = {}
        self.continuous_train_maxs: Dict[str, float] = {}
        self.continuous_is_constant: Dict[str, bool] = {}
        self.continuous_zero_ratios: Dict[str, float] = {}
        self.continuous_min_positive: Dict[str, Optional[float]] = {}
        self.continuous_methods: Dict[str, str] = {}
        self.continuous_apply_log1p: Dict[str, bool] = {}
        self.continuous_is_integer: Dict[str, bool] = {}
        self.continuous_selection_scores: Dict[str, Dict[str, float]] = {}
        self.continuous_selection_choice: Dict[str, str] = {}
        self.continuous_space_mins: Dict[str, float] = {}
        self.continuous_space_maxs: Dict[str, float] = {}
        self.continuous_gmm_models: Dict[str, BayesianGaussianMixture] = {}
        self.continuous_gmm_active_components: Dict[str, List[int]] = {}
        self.continuous_gmm_component_cols: Dict[str, str] = {}
        self.continuous_gmm_component_labels: Dict[str, List[str]] = {}
        self.gmm_component_to_continuous: Dict[str, str] = {}
        self.zero_inflated_split_map: Dict[str, Dict[str, str]] = {}
        self.zero_inflated_split_cols_active: List[str] = []
        self.original_continuous_cols: List[str] = []
        self.original_categorical_cols: List[str] = []
        self.redundant_restore_map: Dict[str, Dict[str, Any]] = {}

    def _ensure_state(self) -> None:
        if not hasattr(self, "continuous_transform"):
            self.continuous_transform = "quantile"
        if not hasattr(self, "continuous_method_overrides"):
            self.continuous_method_overrides = {}
        if not hasattr(self, "quantile_n_quantiles"):
            self.quantile_n_quantiles = 1000
        if not hasattr(self, "quantile_output_distribution"):
            self.quantile_output_distribution = "uniform"
        if not hasattr(self, "gmm_n_components"):
            self.gmm_n_components = 10
        if not hasattr(self, "gmm_weight_threshold"):
            self.gmm_weight_threshold = 0.005
        if not hasattr(self, "gmm_reg_covar"):
            self.gmm_reg_covar = 1e-4
        if not hasattr(self, "gmm_std_scale"):
            self.gmm_std_scale = 4.0
        if not hasattr(self, "zero_inflation_snap"):
            self.zero_inflation_snap = False
        if not hasattr(self, "zero_inflation_threshold"):
            self.zero_inflation_threshold = 0.8
        if not hasattr(self, "zero_snap_factor"):
            self.zero_snap_factor = 0.5
        if not hasattr(self, "discrete_minmax_max_unique"):
            self.discrete_minmax_max_unique = 256
        if not hasattr(self, "discrete_minmax_unique_ratio"):
            self.discrete_minmax_unique_ratio = 0.02
        if not hasattr(self, "discrete_minmax_max_span"):
            self.discrete_minmax_max_span = 1000.0
        if not hasattr(self, "auto_discrete_max_unique"):
            self.auto_discrete_max_unique = 100
        if not hasattr(self, "auto_discrete_top1_ratio"):
            self.auto_discrete_top1_ratio = 0.15
        if not hasattr(self, "auto_discrete_top5_ratio"):
            self.auto_discrete_top5_ratio = 0.5
        if not hasattr(self, "zero_inflated_split_cols_given"):
            self.zero_inflated_split_cols_given = []
        if not hasattr(self, "auto_zero_inflated_split"):
            self.auto_zero_inflated_split = True
        if not hasattr(self, "auto_zero_split_min_positive_unique"):
            self.auto_zero_split_min_positive_unique = 16
        if not hasattr(self, "auto_drop_redundant_columns"):
            self.auto_drop_redundant_columns = True
        if not hasattr(self, "target_col"):
            self.target_col = None
        if not hasattr(self, "minmax_feature_low"):
            # Older preprocessors used [-1, 1] minmax encoding.
            self.minmax_feature_low = -1.0
        if not hasattr(self, "minmax_feature_high"):
            self.minmax_feature_high = 1.0
        if not hasattr(self, "continuous_scalers"):
            self.continuous_scalers = {}
        if not hasattr(self, "continuous_fill_values"):
            self.continuous_fill_values = {}
        if not hasattr(self, "continuous_train_mins"):
            self.continuous_train_mins = {}
        if not hasattr(self, "continuous_train_maxs"):
            self.continuous_train_maxs = {}
        if not hasattr(self, "continuous_is_constant"):
            self.continuous_is_constant = {}
        if not hasattr(self, "continuous_zero_ratios"):
            self.continuous_zero_ratios = {}
        if not hasattr(self, "continuous_min_positive"):
            self.continuous_min_positive = {}
        if not hasattr(self, "continuous_methods"):
            self.continuous_methods = {}
        if not hasattr(self, "continuous_apply_log1p"):
            self.continuous_apply_log1p = {}
        if not hasattr(self, "continuous_is_integer"):
            self.continuous_is_integer = {}
        if not hasattr(self, "continuous_selection_scores"):
            self.continuous_selection_scores = {}
        if not hasattr(self, "continuous_selection_choice"):
            self.continuous_selection_choice = {}
        if not hasattr(self, "continuous_space_mins"):
            self.continuous_space_mins = {}
        if not hasattr(self, "continuous_space_maxs"):
            self.continuous_space_maxs = {}
        if not hasattr(self, "continuous_gmm_models"):
            self.continuous_gmm_models = {}
        if not hasattr(self, "continuous_gmm_active_components"):
            self.continuous_gmm_active_components = {}
        if not hasattr(self, "continuous_gmm_component_cols"):
            self.continuous_gmm_component_cols = {}
        if not hasattr(self, "continuous_gmm_component_labels"):
            self.continuous_gmm_component_labels = {}
        if not hasattr(self, "gmm_component_to_continuous"):
            self.gmm_component_to_continuous = {}
        if not hasattr(self, "zero_inflated_split_map"):
            self.zero_inflated_split_map = {}
        if not hasattr(self, "zero_inflated_split_cols_active"):
            self.zero_inflated_split_cols_active = list(self.zero_inflated_split_cols_given)
        if not hasattr(self, "original_continuous_cols"):
            self.original_continuous_cols = []
        if not hasattr(self, "original_categorical_cols"):
            self.original_categorical_cols = []
        if not hasattr(self, "redundant_restore_map"):
            self.redundant_restore_map = {}
        if getattr(self, "metadata", None) is None:
            return
        for col in self.metadata.continuous_cols:
            self.continuous_fill_values.setdefault(col, float(self.metadata.continuous_min.get(col, 0.0)))
            self.continuous_train_mins.setdefault(col, float(self.metadata.continuous_min.get(col, 0.0)))
            self.continuous_train_maxs.setdefault(col, float(self.metadata.continuous_max.get(col, 0.0)))
            self.continuous_is_constant.setdefault(
                col,
                abs(self.continuous_train_maxs[col] - self.continuous_train_mins[col]) < 1e-12,
            )
            self.continuous_zero_ratios.setdefault(col, 0.0)
            self.continuous_min_positive.setdefault(col, None)
            self.continuous_methods.setdefault(
                col,
                "gmm"
                if col in self.continuous_gmm_models
                else ("quantile" if col in self.continuous_scalers else "minmax"),
            )
            self.continuous_apply_log1p.setdefault(col, False)
            self.continuous_is_integer.setdefault(col, False)
            self.continuous_selection_scores.setdefault(col, {})
            self.continuous_selection_choice.setdefault(
                col,
                (
                    f"{self.continuous_methods.get(col, 'minmax')}+log1p"
                    if self.continuous_apply_log1p.get(col, False)
                    else self.continuous_methods.get(col, "minmax")
                ),
            )
            self.continuous_space_mins.setdefault(col, self.continuous_train_mins[col])
            self.continuous_space_maxs.setdefault(col, self.continuous_train_maxs[col])

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._ensure_state()

    @staticmethod
    def _unique_preserve(items: Sequence[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            out.append(item)
        return out

    @staticmethod
    def _series_to_key_series(series: pd.Series) -> pd.Series:
        # Keep native scalar types so pairwise redundant-column checks do not
        # repeatedly hit pandas/pyarrow's slow string-conversion path on large
        # integer / binary columns such as Covertype one-hot features.
        return series.astype(object).where(series.notna(), "__NAN__")

    @staticmethod
    def _is_integer_like_values(values: np.ndarray, tol: float = 1e-6) -> bool:
        if values.size == 0:
            return False
        rounded = np.round(values)
        return bool(np.mean(np.abs(values - rounded) <= tol) >= 0.98)

    def _should_auto_categorical_integer_series(self, finite: np.ndarray, unique_count: int) -> bool:
        if finite.size == 0:
            return False
        rounded = np.round(finite).astype(np.int64, copy=False)
        span = int(rounded.max() - rounded.min() + 1) if rounded.size > 0 else 0
        density = (unique_count / span) if span > 0 else 0.0
        # Dense integer ranges such as age/hour buckets behave more like ordered
        # numeric variables than nominal categories and otherwise become spiky.
        if unique_count > self.infer_cat_threshold and span >= 32 and density >= 0.8:
            return False
        if unique_count <= self.infer_cat_threshold:
            return True
        if unique_count > self.auto_discrete_max_unique:
            return False
        as_series = pd.Series(np.round(finite).astype(np.int64))
        counts = as_series.value_counts(dropna=False)
        top1_ratio = float(counts.iloc[0] / len(as_series))
        top5_ratio = float(counts.iloc[: min(5, len(counts))].sum() / len(as_series))
        return bool(
            top1_ratio >= self.auto_discrete_top1_ratio
            or top5_ratio >= self.auto_discrete_top5_ratio
        )

    def _infer_cols(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        cat_cols: List[str] = []
        cont_cols: List[str] = []
        for col in df.columns:
            s = df[col]
            if any(mapping.get("value_col") == col for mapping in self.zero_inflated_split_map.values()):
                cont_cols.append(col)
                continue
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_categorical_dtype(s):
                cat_cols.append(col)
                continue
            numeric = pd.to_numeric(s, errors="coerce")
            finite = numeric[np.isfinite(numeric.to_numpy(np.float64, copy=False))].to_numpy(np.float64, copy=False)
            unique_count = int(s.nunique(dropna=True))
            if pd.api.types.is_integer_dtype(s) and self._should_auto_categorical_integer_series(finite, unique_count):
                cat_cols.append(col)
            elif self._is_integer_like_values(finite) and self._should_auto_categorical_integer_series(finite, unique_count):
                cat_cols.append(col)
            else:
                cont_cols.append(col)
        return cont_cols, cat_cols

    def _auto_detect_zero_inflated_split_cols(self, df: pd.DataFrame) -> List[str]:
        cols: List[str] = []
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_categorical_dtype(s):
                continue
            numeric = pd.to_numeric(s, errors="coerce")
            vals = numeric.to_numpy(np.float64, copy=False)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                continue
            if np.min(finite) < 0.0:
                continue
            zero_ratio = float(np.mean(finite == 0.0))
            positive = finite[finite > 0.0]
            if zero_ratio < self.zero_inflation_threshold or positive.size == 0:
                continue
            positive_unique = int(np.unique(positive).size)
            if positive_unique < self.auto_zero_split_min_positive_unique:
                continue
            cols.append(col)
        return cols

    def _resolved_zero_inflated_split_cols(self, df: pd.DataFrame) -> List[str]:
        explicit = [col for col in self.zero_inflated_split_cols_given if col in df.columns]
        auto_cols = self._auto_detect_zero_inflated_split_cols(df) if self.auto_zero_inflated_split else []
        return self._unique_preserve(explicit + auto_cols)

    def _source_preference(self, df: pd.DataFrame, source_col: str) -> Tuple:
        s = df[source_col]
        numeric = pd.api.types.is_numeric_dtype(s)
        numeric_vals = pd.to_numeric(s, errors="coerce").to_numpy(np.float64, copy=False)
        finite = numeric_vals[np.isfinite(numeric_vals)]
        integer_like = self._is_integer_like_values(finite)
        key_lengths = self._series_to_key_series(s).map(lambda value: len(str(value)))
        avg_strlen = float(key_lengths.mean()) if len(key_lengths) > 0 else 0.0
        unique_count = int(s.nunique(dropna=True))
        return (
            1 if source_col == self.target_col else 0,
            1 if integer_like else 0,
            1 if numeric else 0,
            -unique_count,
            -avg_strlen,
            -len(source_col),
            source_col,
        )

    def _deterministic_mapping(self, df: pd.DataFrame, source_col: str, target_col: str) -> Optional[Dict[Any, Any]]:
        """Return {src_val -> tgt_val} iff source_col uniquely determines target_col, else None.

        Uses dtype-aware fast paths to avoid slow object-dtype factorization on
        pyarrow-backed DataFrames (critical for wide integer datasets like covertype).
        """
        _NAN = "__NAN__"

        def _to_codes(series: pd.Series):
            """Return (int codes array, uniques array) via the fastest available path."""
            try:
                arr = series.to_numpy()          # keep native dtype; works for non-nullable int/float
            except Exception:
                arr = series.to_numpy(dtype=object)

            kind = arr.dtype.kind
            if kind in ('i', 'u', 'b'):
                # Integer / bool — no NaN possible; np.unique is O(n log n) in pure C,
                # orders of magnitude faster than pd.factorize on object arrays.
                uniques, codes = np.unique(arr, return_inverse=True)
                return codes, uniques
            elif kind == 'f':
                nan_mask = ~np.isfinite(arr)
                if nan_mask.any():
                    obj = arr.astype(object)
                    obj[nan_mask] = _NAN
                    codes, uniques = pd.factorize(obj, sort=False)
                else:
                    uniques, codes = np.unique(arr, return_inverse=True)
                return codes, uniques
            else:
                # Object / string — fill NA then factorize.
                if arr.dtype != object:
                    arr = arr.astype(object)
                nan_mask = pd.isnull(arr)
                if nan_mask.any():
                    arr = arr.copy()
                    arr[nan_mask] = _NAN
                codes, uniques = pd.factorize(arr, sort=False)
                return codes, uniques

        src_codes, src_uniques = _to_codes(df[source_col])
        tgt_codes, tgt_uniques = _to_codes(df[target_col])

        n_src = len(src_uniques)
        if n_src <= 1:
            return None

        # Sort by source code → contiguous groups → reduceat (no Python loops).
        order = np.argsort(src_codes, kind="stable")
        src_s = src_codes[order]
        tgt_s = tgt_codes[order]

        boundaries = np.concatenate([[0], np.where(np.diff(src_s) != 0)[0] + 1])
        tgt_min = np.minimum.reduceat(tgt_s, boundaries)
        tgt_max = np.maximum.reduceat(tgt_s, boundaries)

        if (tgt_min != tgt_max).any():
            return None

        mapping: Dict[Any, Any] = {}
        for i in range(n_src):
            tv = tgt_uniques[tgt_min[i]]
            try:
                is_nan = tv == _NAN or (isinstance(tv, float) and np.isnan(tv))
            except Exception:
                is_nan = False
            mapping[src_uniques[i]] = _NAN if is_nan else tv
        return mapping

    def _resolve_redundant_pair(self, df: pd.DataFrame, col_a: str, col_b: str) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        options: List[Tuple[Tuple, str, str, Dict[str, Any]]] = []
        map_ab = self._deterministic_mapping(df, col_a, col_b)
        if map_ab is not None and col_b != self.target_col:
            options.append((self._source_preference(df, col_a), col_a, col_b, map_ab))
        map_ba = self._deterministic_mapping(df, col_b, col_a)
        if map_ba is not None and col_a != self.target_col:
            options.append((self._source_preference(df, col_b), col_b, col_a, map_ba))
        if not options:
            return None
        options.sort(key=lambda item: item[0], reverse=True)
        _, source_col, target_col, mapping = options[0]
        return source_col, target_col, mapping

    def _should_skip_redundant_categorical_search(
        self,
        df: pd.DataFrame,
        candidate_cols: Sequence[str],
    ) -> bool:
        n_cols = len(candidate_cols)
        pair_count = n_cols * (n_cols - 1) // 2
        if n_cols < 32 or pair_count < 512:
            return False

        unique_counts = np.fromiter(
            (int(df[col].nunique(dropna=False)) for col in candidate_cols),
            dtype=np.int32,
            count=n_cols,
        )
        binary_ratio = float(np.mean(unique_counts <= 2))
        low_card_ratio = float(np.mean(unique_counts <= 8))
        # Wide one-hot style blocks are common in classification benchmarks such
        # as Covertype. Exhaustive O(k^2) deterministic-mapping checks over these
        # columns are expensive and rarely remove anything useful.
        return binary_ratio >= 0.75 or low_card_ratio >= 0.9

    def _drop_redundant_categorical_columns(
        self,
        original_df: pd.DataFrame,
        cat_cols: Sequence[str],
    ) -> List[str]:
        self.redundant_restore_map = {}
        if not self.auto_drop_redundant_columns:
            return list(cat_cols)
        split_originals = set(self.zero_inflated_split_map.keys())
        original_candidates = self._unique_preserve(
            [
                self._original_name_from_working(col)
                for col in cat_cols
                if self._original_name_from_working(col) not in split_originals
            ]
        )
        if self._should_skip_redundant_categorical_search(original_df, original_candidates):
            return list(cat_cols)
        dropped_originals = set()
        for idx, col_a in enumerate(original_candidates):
            if col_a in dropped_originals:
                continue
            for col_b in original_candidates[idx + 1 :]:
                if col_b in dropped_originals:
                    continue
                resolved = self._resolve_redundant_pair(original_df, col_a, col_b)
                if resolved is None:
                    continue
                source_col, target_col, mapping = resolved
                default_value = original_df[target_col].astype(object).where(
                    original_df[target_col].notna(),
                    "__NAN__",
                ).mode(dropna=False)
                default_item = default_value.iloc[0] if not default_value.empty else "__NAN__"
                self.redundant_restore_map[target_col] = {
                    "source_col": source_col,
                    "mapping": mapping,
                    "default_value": default_item,
                }
                dropped_originals.add(target_col)
        return [
            col
            for col in cat_cols
            if self._original_name_from_working(col) not in self.redundant_restore_map
        ]

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        original_columns = list(df.columns)
        working_df = self._expand_zero_inflated_columns(df, fitting=True)
        if self.continuous_cols_given is None or self.categorical_cols_given is None:
            inferred_cont, inferred_cat = self._infer_cols(working_df)
            cont_cols = self.continuous_cols_given or inferred_cont
            cat_cols = self.categorical_cols_given or inferred_cat
        else:
            cont_cols = list(self.continuous_cols_given)
            cat_cols = list(self.categorical_cols_given)
        cont_cols = self._expand_configured_columns(cont_cols, as_categorical=False)
        cat_cols = self._expand_configured_columns(cat_cols, as_categorical=True)

        if set(cont_cols).intersection(cat_cols):
            overlap = sorted(set(cont_cols).intersection(cat_cols))
            raise ValueError(f"Columns appear in both continuous and categorical: {overlap}")

        cat_cols = self._drop_redundant_categorical_columns(df, cat_cols)
        original_cont_cols = self._unique_preserve([self._original_name_from_working(col) for col in cont_cols])

        cont_min: Dict[str, float] = {}
        cont_max: Dict[str, float] = {}
        self.continuous_scalers = {}
        self.continuous_fill_values = {}
        self.continuous_train_mins = {}
        self.continuous_train_maxs = {}
        self.continuous_is_constant = {}
        self.continuous_zero_ratios = {}
        self.continuous_min_positive = {}
        self.continuous_methods = {}
        self.continuous_apply_log1p = {}
        self.continuous_is_integer = {}
        self.continuous_selection_scores = {}
        self.continuous_selection_choice = {}
        self.continuous_space_mins = {}
        self.continuous_space_maxs = {}
        self.continuous_gmm_models = {}
        self.continuous_gmm_active_components = {}
        self.continuous_gmm_component_cols = {}
        self.continuous_gmm_component_labels = {}
        self.gmm_component_to_continuous = {}
        gmm_component_values: Dict[str, np.ndarray] = {}
        for col in cont_cols:
            x = pd.to_numeric(working_df[col], errors="coerce")
            vals = x.to_numpy(np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                raise ValueError(f"Continuous column {col} has no finite values")

            fill_value = float(np.nanmedian(finite))
            if not np.isfinite(fill_value):
                fill_value = float(np.mean(finite))
            filled = np.where(np.isfinite(vals), vals, fill_value)

            vmin = float(np.min(finite))
            vmax = float(np.max(finite))
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise ValueError(f"Continuous column {col} has no finite values")
            cont_min[col] = vmin
            cont_max[col] = vmax
            self.continuous_fill_values[col] = fill_value
            self.continuous_train_mins[col] = vmin
            self.continuous_train_maxs[col] = vmax
            self.continuous_zero_ratios[col] = float(np.mean(finite == 0.0))
            positive = finite[finite > 0.0]
            self.continuous_min_positive[col] = float(np.min(positive)) if positive.size > 0 else None
            self.continuous_is_integer[col] = self._is_integer_like_values(finite)

            unique_count = int(np.unique(filled).size)
            is_constant = unique_count <= 1
            self.continuous_is_constant[col] = is_constant
            method = self.continuous_method_overrides.get(col, self.continuous_transform)
            if method == "auto":
                method = "quantile"
            is_zero_split_value_col = any(mapping.get("value_col") == col for mapping in self.zero_inflated_split_map.values())
            if is_zero_split_value_col and method != "gmm":
                method = "gmm"
            if method not in {"minmax", "quantile", "gmm"}:
                raise ValueError(f"Unsupported continuous transform '{method}' for column '{col}'")
            apply_log1p = False
            self.continuous_methods[col] = method
            self.continuous_apply_log1p[col] = apply_log1p
            self.continuous_selection_choice[col] = method
            self.continuous_selection_scores[col] = {method: 0.0}
            transformed = self._apply_continuous_forward_transform(col, filled)
            if is_constant:
                self.continuous_space_mins[col] = float(np.min(transformed))
                self.continuous_space_maxs[col] = float(np.max(transformed))
                continue

            if method == "gmm":
                self._fit_gmm_for_column(col, transformed)
                encoded, component_labels = self._encode_gmm_column(col, pd.Series(filled, index=working_df.index))
                self.continuous_space_mins[col] = float(np.min(encoded))
                self.continuous_space_maxs[col] = float(np.max(encoded))
                component_col = self.continuous_gmm_component_cols[col]
                gmm_component_values[component_col] = component_labels
                continue

            self.continuous_space_mins[col] = float(np.min(transformed))
            self.continuous_space_maxs[col] = float(np.max(transformed))
            if method != "quantile":
                continue

            n_quantiles = max(1, min(int(self.quantile_n_quantiles), int(transformed.shape[0])))
            scaler_kwargs = {
                "n_quantiles": n_quantiles,
                "output_distribution": self.quantile_output_distribution,
                "random_state": 42,
            }
            try:
                scaler = QuantileTransformer(subsample=int(1e9), **scaler_kwargs)
            except TypeError:
                scaler = QuantileTransformer(**scaler_kwargs)
            fit_data = transformed.copy()
            if self.continuous_is_integer.get(col, False):
                fit_data = fit_data + np.random.uniform(-0.5, 0.5, size=fit_data.shape)
            scaler.fit(fit_data.reshape(-1, 1))
            self.continuous_scalers[col] = scaler

        if gmm_component_values:
            for component_col, labels in gmm_component_values.items():
                working_df[component_col] = pd.Series(labels, index=working_df.index, dtype=object)
            cat_cols = self._unique_preserve(list(cat_cols) + list(gmm_component_values.keys()))

        self.original_continuous_cols = original_cont_cols
        original_cat = self._unique_preserve(
            [self._original_name_from_working(col) for col in cat_cols] + list(self.redundant_restore_map.keys())
        )
        self.original_categorical_cols = [col for col in original_cat if col not in set(self.original_continuous_cols)]

        cat_values_str: Dict[str, List[str]] = {}
        for col in cat_cols:
            if col in self.gmm_component_to_continuous:
                uniques = list(self.continuous_gmm_component_labels.get(col, []))
            else:
                vals = working_df[col].astype(object).where(working_df[col].notna(), "__NAN__")
                uniques = pd.Series(vals).drop_duplicates().tolist()
            self._cat_raw_values[col] = uniques
            cat_values_str[col] = [str(v) for v in uniques]

        encoded_columns: List[str] = []
        cont_indices: List[int] = []
        cat_groups: List[List[int]] = []
        cond_groups: List[List[int]] = []

        idx = 0
        for col in cont_cols:
            encoded_columns.append(col)
            cont_indices.append(idx)
            idx += 1

        cond_idx = 0
        for col in cat_cols:
            values = cat_values_str[col]
            group: List[int] = []
            cond_group: List[int] = []
            for cat in values:
                encoded_columns.append(f"{col}__{cat}")
                group.append(idx)
                cond_group.append(cond_idx)
                idx += 1
                cond_idx += 1
            cat_groups.append(group)
            cond_groups.append(cond_group)

        cat_dim = cond_idx
        cont_dim = len(cont_cols)
        encoded_dim = len(encoded_columns)

        # Build FeatureSpec list for typed-feature-head mode
        feature_specs_list: List[FeatureSpec] = []
        feat_idx = 0
        for ci, col in enumerate(cont_cols):
            enc_idx = cont_indices[ci]
            feature_specs_list.append(FeatureSpec(
                name=col, kind="continuous",
                encoded_indices=[enc_idx], output_dim=1,
                feature_index=feat_idx,
            ))
            feat_idx += 1
        categorical_feature_ids_list: List[int] = []
        for col, group in zip(cat_cols, cat_groups):
            feature_specs_list.append(FeatureSpec(
                name=col, kind="categorical",
                encoded_indices=list(group), output_dim=len(group),
                feature_index=feat_idx,
            ))
            categorical_feature_ids_list.append(feat_idx)
            feat_idx += 1
        n_features = len(feature_specs_list)
        continuous_feature_ids_list = list(range(len(cont_cols)))

        self.metadata = TabularMetadata(
            original_columns=original_columns,
            continuous_cols=cont_cols,
            categorical_cols=cat_cols,
            continuous_min=cont_min,
            continuous_max=cont_max,
            categorical_values=cat_values_str,
            encoded_columns=encoded_columns,
            cont_indices=cont_indices,
            cat_groups=cat_groups,
            cond_groups=cond_groups,
            cont_dim=cont_dim,
            cat_dim=cat_dim,
            encoded_dim=encoded_dim,
            feature_specs=feature_specs_list,
            n_features=n_features,
            continuous_feature_ids=continuous_feature_ids_list,
            categorical_feature_ids=categorical_feature_ids_list,
            feature_names=[sp.name for sp in feature_specs_list],
        )
        return self

    def _expand_zero_inflated_columns(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        working = df.copy()
        if fitting:
            self.zero_inflated_split_cols_active = self._resolved_zero_inflated_split_cols(df)
            self.zero_inflated_split_map = {}
        split_cols = self.zero_inflated_split_cols_active if fitting else self.zero_inflated_split_cols_active
        for col in split_cols:
            is_zero_col = f"{col}__is_zero"
            value_col = f"{col}__value"
            if col not in working.columns:
                # If the split derivatives already exist, the df is already
                # in working space (e.g. from a legacy TabDDPMPreprocessor) —
                # skip re-expansion.  Otherwise fill with zeros so downstream
                # encoding doesn't crash with a KeyError.
                if value_col in working.columns or is_zero_col in working.columns:
                    continue
                n = len(working)
                working[is_zero_col] = "1"
                working[value_col] = np.nan
                if fitting:
                    self.zero_inflated_split_map[col] = {
                        "is_zero_col": is_zero_col,
                        "value_col": value_col,
                    }
                continue
            raw = pd.to_numeric(working[col], errors="coerce")
            zero_mask = raw.fillna(0.0).eq(0.0)
            working[is_zero_col] = np.where(zero_mask.to_numpy(), "1", "0")
            working[value_col] = raw.where(~zero_mask, np.nan)
            working = working.drop(columns=[col])
            if fitting:
                self.zero_inflated_split_map[col] = {
                    "is_zero_col": is_zero_col,
                    "value_col": value_col,
                }
        return working

    def _expand_configured_columns(self, cols: Sequence[str], as_categorical: bool) -> List[str]:
        expanded: List[str] = []
        for col in cols:
            if col in self.zero_inflated_split_map:
                mapping = self.zero_inflated_split_map[col]
                expanded.append(mapping["is_zero_col"] if as_categorical else mapping["value_col"])
            else:
                expanded.append(col)
        return expanded

    def _original_name_from_working(self, col: str) -> str:
        if col in self.gmm_component_to_continuous:
            return self._original_name_from_working(self.gmm_component_to_continuous[col])
        for original, mapping in self.zero_inflated_split_map.items():
            if mapping.get("value_col") == col:
                return original
            if mapping.get("is_zero_col") == col:
                return original
        return col

    @staticmethod
    def _gmm_stds(model: BayesianGaussianMixture) -> np.ndarray:
        cov = np.asarray(model.covariances_, dtype=np.float64)
        if cov.ndim == 2:
            var = cov[:, 0]
        elif cov.ndim == 1:
            var = cov
        else:
            var = cov.reshape(cov.shape[0], -1)[:, 0]
        return np.sqrt(np.clip(var, 1e-8, None))

    def _fit_gmm_for_column(self, col: str, transformed: np.ndarray) -> None:
        values = np.asarray(transformed, dtype=np.float64).reshape(-1, 1)
        unique_count = int(np.unique(values.reshape(-1)).size)
        n_components = max(1, min(self.gmm_n_components, unique_count, values.shape[0]))
        model = BayesianGaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            weight_concentration_prior_type="dirichlet_process",
            reg_covar=self.gmm_reg_covar,
            random_state=42,
            n_init=3,
            max_iter=1000,
        )
        model.fit(values)
        responsibilities = model.predict_proba(values)
        soft_counts = responsibilities.sum(axis=0)
        active = [
            int(idx)
            for idx in range(model.n_components)
            if model.weights_[idx] >= self.gmm_weight_threshold and soft_counts[idx] >= 5.0
        ]
        if not active:
            active = [int(np.argmax(model.weights_))]
        means = model.means_.reshape(-1)
        active = sorted(active, key=lambda idx: float(means[idx]))
        self.continuous_gmm_models[col] = model
        self.continuous_gmm_active_components[col] = active
        component_col = f"{col}__gmm_component"
        self.continuous_gmm_component_cols[col] = component_col
        self.continuous_gmm_component_labels[component_col] = [str(idx) for idx in active]
        self.gmm_component_to_continuous[component_col] = col

    def _encode_gmm_column(self, col: str, series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        vals = pd.to_numeric(series, errors="coerce").to_numpy(np.float64)
        fill_value = self.continuous_fill_values[col]
        vals = np.where(np.isfinite(vals), vals, fill_value)
        transformed = self._apply_continuous_forward_transform(col, vals)

        model = self.continuous_gmm_models[col]
        active = self.continuous_gmm_active_components[col]
        component_col = self.continuous_gmm_component_cols[col]
        labels = self.continuous_gmm_component_labels.get(component_col, [str(idx) for idx in active])

        probs = model.predict_proba(transformed.reshape(-1, 1))[:, active]
        probs_sum = probs.sum(axis=1, keepdims=True)
        probs = np.divide(probs, np.clip(probs_sum, 1e-12, None))
        local_choice = np.argmax(probs, axis=1)
        component_ids = np.asarray(active, dtype=np.int64)[local_choice]

        means = model.means_.reshape(-1)
        stds = self._gmm_stds(model)
        normalized = (transformed - means[component_ids]) / (self.gmm_std_scale * stds[component_ids])
        normalized = np.clip(normalized, -0.99, 0.99).astype(np.float32).reshape(-1, 1)
        component_labels = np.asarray([labels[int(i)] for i in local_choice], dtype=object)
        return normalized, component_labels

    def _apply_continuous_forward_transform(self, col: str, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if self.continuous_apply_log1p.get(col, False):
            arr = np.log1p(np.clip(arr, a_min=0.0, a_max=None))
        return arr

    def _apply_continuous_inverse_transform(self, col: str, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if self.continuous_apply_log1p.get(col, False):
            arr = np.expm1(arr)
        return arr

    def _check_fitted(self) -> TabularMetadata:
        if self.metadata is None:
            raise RuntimeError("Preprocessor is not fitted")
        return self.metadata

    def _encode_continuous_column(self, col: str, series: pd.Series) -> np.ndarray:
        vals = pd.to_numeric(series, errors="coerce").to_numpy(np.float64)
        fill_value = self.continuous_fill_values[col]
        vals = np.where(np.isfinite(vals), vals, fill_value)
        if self.continuous_is_constant.get(col, False):
            return np.zeros((len(vals), 1), dtype=np.float32)

        method = self.continuous_methods.get(col, self.continuous_transform)
        if method == "gmm":
            encoded, _ = self._encode_gmm_column(col, pd.Series(vals))
            return encoded

        transformed = self._apply_continuous_forward_transform(col, vals)
        if method == "quantile" and col in self.continuous_scalers:
            scaled = self.continuous_scalers[col].transform(transformed.reshape(-1, 1)).astype(np.float32)
            return np.clip(scaled, -5.0, 5.0).astype(np.float32)

        vmin = self.continuous_space_mins[col]
        vmax = self.continuous_space_maxs[col]
        low = self.minmax_feature_low
        high = self.minmax_feature_high
        if abs(vmax - vmin) < 1e-12 or abs(high - low) < 1e-12:
            scaled = np.zeros_like(transformed, dtype=np.float32)
        else:
            scaled = low + (transformed - vmin) * (high - low) / (vmax - vmin)
        return np.clip(scaled, low, high).reshape(-1, 1).astype(np.float32)

    def inverse_transform_continuous_array(
        self,
        col: str,
        values: np.ndarray,
        component_labels: Optional[Sequence[Any]] = None,
    ) -> np.ndarray:
        vals = np.asarray(values, dtype=np.float64).reshape(-1, 1)
        if self.continuous_is_constant.get(col, False):
            fill = self.continuous_fill_values[col]
            return np.full(vals.shape[0], fill, dtype=np.float64)

        method = self.continuous_methods.get(col, self.continuous_transform)
        if method == "gmm" and col in self.continuous_gmm_models:
            model = self.continuous_gmm_models[col]
            active = self.continuous_gmm_active_components[col]
            component_col = self.continuous_gmm_component_cols[col]
            labels = self.continuous_gmm_component_labels.get(component_col, [str(idx) for idx in active])
            label_map = {str(label): int(component_idx) for label, component_idx in zip(labels, active)}
            default_component = int(active[0]) if active else 0
            if component_labels is None:
                component_ids = np.full(vals.shape[0], default_component, dtype=np.int64)
            else:
                component_ids = np.asarray(
                    [label_map.get(str(label), default_component) for label in component_labels],
                    dtype=np.int64,
                )
            means = model.means_.reshape(-1)
            stds = self._gmm_stds(model)
            normalized = np.clip(vals.reshape(-1), -0.99, 0.99)
            transformed = normalized * self.gmm_std_scale * stds[component_ids] + means[component_ids]
        elif method == "quantile" and col in self.continuous_scalers:
            normal_vals = np.clip(vals, -5.0, 5.0)
            transformed = self.continuous_scalers[col].inverse_transform(normal_vals).reshape(-1)
        else:
            vmin = self.continuous_space_mins[col]
            vmax = self.continuous_space_maxs[col]
            low = self.minmax_feature_low
            high = self.minmax_feature_high
            scaled = np.clip(vals.reshape(-1), low, high)
            if abs(vmax - vmin) < 1e-12 or abs(high - low) < 1e-12:
                transformed = np.full_like(scaled, fill_value=vmin, dtype=np.float64)
            else:
                transformed = vmin + (scaled - low) * (vmax - vmin) / (high - low)

        restored = self._apply_continuous_inverse_transform(col, transformed)
        restored = np.clip(restored, self.continuous_train_mins[col], self.continuous_train_maxs[col])
        if self.zero_inflation_snap:
            zero_ratio = self.continuous_zero_ratios.get(col, 0.0)
            min_positive = self.continuous_min_positive.get(col)
            if zero_ratio >= self.zero_inflation_threshold and min_positive is not None and min_positive > 0.0:
                snap_threshold = self.zero_snap_factor * float(min_positive)
                restored = np.where(restored < snap_threshold, 0.0, restored)
        if self.continuous_is_integer.get(col, False):
            restored = np.round(restored)
        return restored.astype(np.float64)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        meta = self._check_fitted()
        working_df = self._expand_zero_inflated_columns(df, fitting=False)
        n = len(working_df)
        outputs: List[np.ndarray] = []
        gmm_component_values: Dict[str, np.ndarray] = {}

        for col in meta.continuous_cols:
            if self.continuous_methods.get(col) == "gmm":
                encoded, component_labels = self._encode_gmm_column(col, working_df[col])
                outputs.append(encoded.reshape(n, 1))
                gmm_component_values[self.continuous_gmm_component_cols[col]] = component_labels
            else:
                outputs.append(self._encode_continuous_column(col, working_df[col]).reshape(n, 1))

        for col in meta.categorical_cols:
            raw_values = self._cat_raw_values.get(col, [v for v in meta.categorical_values[col]])
            raw_to_idx = {str(v): i for i, v in enumerate(raw_values)}
            if col in gmm_component_values:
                vals = [str(v) for v in gmm_component_values[col].tolist()]
            else:
                vals = working_df[col].astype(object).where(working_df[col].notna(), "__NAN__").map(lambda x: str(x)).tolist()
            onehot = np.zeros((n, len(raw_values)), dtype=np.float32)
            for i, v in enumerate(vals):
                j = raw_to_idx.get(v, 0)
                onehot[i, j] = 1.0
            outputs.append(onehot)

        if outputs:
            return np.concatenate(outputs, axis=1).astype(np.float32)
        return np.zeros((n, 0), dtype=np.float32)

    def inverse_transform(self, x: np.ndarray) -> pd.DataFrame:
        meta = self._check_fitted()
        if x.ndim != 2 or x.shape[1] != meta.encoded_dim:
            raise ValueError(f"Encoded array shape mismatch: got {x.shape}, expected (*, {meta.encoded_dim})")
        data: Dict[str, List] = {}
        decoded_cats: Dict[str, List[Any]] = {}

        for col, group in zip(meta.categorical_cols, meta.cat_groups):
            logits = x[:, group]
            idx = np.argmax(logits, axis=1)
            raw_values = self._cat_raw_values.get(col, meta.categorical_values[col])
            decoded_cats[col] = [raw_values[int(i)] for i in idx]

        for col, idx in zip(meta.continuous_cols, meta.cont_indices):
            component_labels = None
            if self.continuous_methods.get(col) == "gmm":
                component_labels = decoded_cats.get(self.continuous_gmm_component_cols.get(col, ""))
            val = self.inverse_transform_continuous_array(col, x[:, idx], component_labels=component_labels)
            data[col] = val.tolist()

        data.update(decoded_cats)

        working_out = pd.DataFrame(data)
        out = self._restore_original_dataframe(working_out)
        out = out[meta.original_columns]
        return out

    def _restore_original_dataframe(self, working_df: pd.DataFrame) -> pd.DataFrame:
        meta = self._check_fitted()
        out: Dict[str, List] = {}
        for col in meta.original_columns:
            if col in self.zero_inflated_split_map:
                mapping = self.zero_inflated_split_map[col]
                zero_raw = working_df[mapping["is_zero_col"]]
                zero_num = pd.to_numeric(zero_raw, errors="coerce")
                if zero_num.notna().any():
                    zero_mask = zero_num.fillna(0.0).to_numpy() >= 0.5
                else:
                    zero_mask = zero_raw.astype(str).isin(["1", "true", "True"]).to_numpy()
                val = pd.to_numeric(working_df[mapping["value_col"]], errors="coerce").fillna(0.0).to_numpy(np.float64)
                restored = np.where(zero_mask, 0.0, val)
                out[col] = restored.tolist()
            elif col in self.redundant_restore_map:
                restore_info = self.redundant_restore_map[col]
                source_col = restore_info["source_col"]
                source_series = working_df[source_col] if source_col in working_df.columns else pd.Series(out[source_col])
                source_keys = self._series_to_key_series(source_series).tolist()
                default_value = restore_info.get("default_value", "__NAN__")
                restored = [restore_info["mapping"].get(key, default_value) for key in source_keys]
                out[col] = restored
            else:
                out[col] = working_df[col].tolist()
        return pd.DataFrame(out)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "TabularPreprocessor":
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, TabularPreprocessor):
            raise TypeError(f"Loaded object is not TabularPreprocessor: {type(obj)}")
        obj._ensure_state()
        return obj


class ConditionalSampler:
    """
    CTGAN-style condition sampler.
    c in R^{cat_dim} is one-hot over all categorical one-hot dimensions.
    """

    def __init__(
        self,
        encoded_train: np.ndarray,
        preprocessor: TabularPreprocessor,
        seed: int = 0,
        allowed_columns: Optional[Sequence[str]] = None,
        excluded_columns: Optional[Sequence[str]] = None,
        per_sample_condition: bool = True,
        group_sampling: str = "uniform",
        category_sampling: str = "empirical",
    ):
        self.encoded_train = encoded_train
        self.meta = preprocessor._check_fitted()
        self.rng = np.random.default_rng(seed)
        self.cat_dim = self.meta.cat_dim
        self.cont_dim = self.meta.cont_dim
        self.per_sample_condition = bool(per_sample_condition)
        self.group_sampling = str(group_sampling).lower()
        self.category_sampling = self._normalize_sampling_name(category_sampling, default="empirical")
        self.row_indices_by_cond: List[np.ndarray] = []
        for cond_idx in range(self.cat_dim):
            encoded_idx = self.cont_dim + cond_idx
            rows = np.where(encoded_train[:, encoded_idx] > 0.5)[0]
            self.row_indices_by_cond.append(rows)
        allowed = set(allowed_columns) if allowed_columns is not None else set(self.meta.categorical_cols)
        excluded = set(excluded_columns or [])
        self.active_group_indices = [
            group_idx
            for group_idx, col in enumerate(self.meta.categorical_cols)
            if col in allowed and col not in excluded
        ]
        if self.group_sampling not in {"uniform"}:
            raise ValueError(f"Unsupported group_sampling='{group_sampling}'")
        if self.category_sampling not in {"uniform", "empirical", "log_frequency"}:
            raise ValueError(f"Unsupported category_sampling='{category_sampling}'")
        if self.active_group_indices:
            self.group_probs = np.full(len(self.active_group_indices), 1.0 / len(self.active_group_indices), dtype=np.float64)
        else:
            self.group_probs = np.zeros(0, dtype=np.float64)
        self.category_probs_by_group: Dict[int, np.ndarray] = {}
        for group_idx in self.active_group_indices:
            group_indices = self.meta.cond_groups[group_idx]
            counts = np.array([len(self.row_indices_by_cond[idx]) for idx in group_indices], dtype=np.float64)
            if self.category_sampling == "uniform":
                probs = np.ones_like(counts, dtype=np.float64)
            elif self.category_sampling == "log_frequency":
                probs = np.log1p(counts)
            else:
                probs = counts
            if probs.sum() <= 0:
                probs = np.ones_like(probs, dtype=np.float64)
            self.category_probs_by_group[group_idx] = probs / probs.sum()

    @staticmethod
    def _normalize_sampling_name(value: Optional[str], default: str) -> str:
        if value is None:
            return default
        name = str(value).lower().strip()
        aliases = {
            "log": "log_frequency",
            "logfreq": "log_frequency",
            "log_frequency": "log_frequency",
            "uniform": "uniform",
            "empirical": "empirical",
        }
        return aliases.get(name, default)

    def sample_condition(self, batch_size: int) -> Tuple[Optional[np.ndarray], Optional[Union[int, np.ndarray]]]:
        if self.cat_dim == 0 or len(self.active_group_indices) == 0:
            return None, None
        if not self.per_sample_condition:
            group_local = int(self.rng.choice(len(self.active_group_indices), p=self.group_probs))
            group_idx = self.active_group_indices[group_local]
            group_indices = np.asarray(self.meta.cond_groups[group_idx], dtype=np.int64)
            cond_idx = int(self.rng.choice(group_indices, p=self.category_probs_by_group[group_idx]))
            c = np.zeros((batch_size, self.cat_dim), dtype=np.float32)
            c[:, cond_idx] = 1.0
            return c, cond_idx

        group_choice_local = self.rng.choice(len(self.active_group_indices), size=batch_size, p=self.group_probs)
        cond_idx = np.empty(batch_size, dtype=np.int64)
        for local_group in np.unique(group_choice_local):
            row_mask = group_choice_local == local_group
            group_idx = self.active_group_indices[int(local_group)]
            group_indices = np.asarray(self.meta.cond_groups[group_idx], dtype=np.int64)
            cond_idx[row_mask] = self.rng.choice(
                group_indices,
                size=int(row_mask.sum()),
                p=self.category_probs_by_group[group_idx],
            )
        c = np.zeros((batch_size, self.cat_dim), dtype=np.float32)
        c[np.arange(batch_size), cond_idx] = 1.0
        return c, cond_idx

    def sample_real(self, batch_size: int, cond_idx: Optional[Union[int, np.ndarray]] = None) -> np.ndarray:
        n = self.encoded_train.shape[0]
        if cond_idx is None or self.cat_dim == 0:
            idx = self.rng.integers(0, n, size=batch_size)
            return self.encoded_train[idx]
        if np.isscalar(cond_idx):
            cond_idx_int = int(cond_idx)
            pool = self.row_indices_by_cond[cond_idx_int]
            if len(pool) == 0:
                idx = self.rng.integers(0, n, size=batch_size)
                return self.encoded_train[idx]
            replace = len(pool) < batch_size
            idx = self.rng.choice(pool, size=batch_size, replace=replace)
            return self.encoded_train[idx]

        cond_arr = np.asarray(cond_idx, dtype=np.int64).reshape(-1)
        if cond_arr.shape[0] != batch_size:
            raise ValueError(f"Condition index array has length {cond_arr.shape[0]}, expected {batch_size}")
        sampled_idx = np.empty(batch_size, dtype=np.int64)
        for cond_value in np.unique(cond_arr):
            row_mask = cond_arr == int(cond_value)
            count = int(row_mask.sum())
            pool = self.row_indices_by_cond[int(cond_value)]
            if len(pool) == 0:
                chosen = self.rng.integers(0, n, size=count)
            else:
                chosen = self.rng.choice(pool, size=count, replace=len(pool) < count)
            sampled_idx[row_mask] = chosen
        return self.encoded_train[sampled_idx]


def build_condition_sampler(
    encoded_train: np.ndarray,
    preprocessor: TabularPreprocessor,
    conditioning_cfg: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    target_col: Optional[str] = None,
    mode: str = "train",
) -> ConditionalSampler:
    cfg = conditioning_cfg or {}
    enabled = bool(cfg.get("enabled", True))
    mode_name = str(mode).lower()
    if mode_name not in {"train", "eval"}:
        raise ValueError(f"Unsupported condition sampler mode: {mode}")
    excluded_columns: List[str] = []
    if bool(cfg.get("exclude_target_from_conditioning", True)) and target_col:
        excluded_columns.append(str(target_col))
    excluded_columns.extend(list((getattr(preprocessor, "continuous_gmm_component_cols", {}) or {}).values()))
    if mode_name == "eval":
        group_sampling = str(cfg.get("eval_group_sampling", cfg.get("group_sampling", "uniform")))
        category_sampling = str(cfg.get("eval_category_sampling", "empirical"))
    else:
        group_sampling = str(cfg.get("group_sampling", "uniform"))
        category_sampling = str(cfg.get("category_sampling", "empirical"))
    return ConditionalSampler(
        encoded_train=encoded_train,
        preprocessor=preprocessor,
        seed=seed,
        allowed_columns=[] if not enabled else None,
        excluded_columns=excluded_columns,
        per_sample_condition=bool(cfg.get("per_sample_condition", True)),
        group_sampling=group_sampling,
        category_sampling=category_sampling,
    )


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path)


def try_load_sdgym_dataset(name: str) -> pd.DataFrame:
    try:
        import sdgym  # type: ignore
    except ImportError as e:
        raise ImportError(
            "sdgym is not installed. Install it to use built-in benchmark datasets."
        ) from e

    if not hasattr(sdgym, "load_dataset"):
        raise RuntimeError("Installed sdgym version does not expose load_dataset")
    data = sdgym.load_dataset(name)
    if isinstance(data, tuple):
        data = data[0]
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    return data


def load_dataset(
    dataset_cfg: Dict,
    seed: int,
    preprocessing_cfg: Optional[Dict] = None,
) -> Dict:
    dataset_name = dataset_cfg.get("name", "dataset")
    csv_path = dataset_cfg.get("csv_path")
    sdgym_name = dataset_cfg.get("sdgym_name")
    if csv_path:
        df = load_csv(Path(csv_path))
    elif sdgym_name:
        df = try_load_sdgym_dataset(sdgym_name)
    else:
        raise ValueError(
            f"Dataset '{dataset_name}' needs csv_path or sdgym_name. "
            "Set dataset.csv_path in config."
        )

    target_col = dataset_cfg.get("target_col")
    test_size = float(dataset_cfg.get("test_size", 0.2))
    categorical_cols = dataset_cfg.get("categorical_cols")
    continuous_cols = dataset_cfg.get("continuous_cols")
    infer_cat_threshold = int(dataset_cfg.get("infer_cat_threshold", 20))
    prep_cfg = dict(preprocessing_cfg or {})
    prep_cfg.update(dataset_cfg.get("preprocessing", {}) or {})

    stratify = None
    if target_col is not None and target_col in df.columns and df[target_col].nunique() <= 20:
        stratify = df[target_col]

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    preprocessor = TabularPreprocessor(
        categorical_cols=categorical_cols,
        continuous_cols=continuous_cols,
        infer_cat_threshold=infer_cat_threshold,
        continuous_transform=str(prep_cfg.get("continuous_transform", "quantile")),
        continuous_method_overrides=dict(prep_cfg.get("continuous_method_overrides", {}) or {}),
        quantile_n_quantiles=int(prep_cfg.get("quantile_n_quantiles", 1000)),
        quantile_output_distribution=str(prep_cfg.get("quantile_output_distribution", "uniform")),
        gmm_n_components=int(prep_cfg.get("gmm_n_components", 10)),
        gmm_weight_threshold=float(prep_cfg.get("gmm_weight_threshold", 0.005)),
        gmm_reg_covar=float(prep_cfg.get("gmm_reg_covar", 1e-4)),
        gmm_std_scale=float(prep_cfg.get("gmm_std_scale", 4.0)),
        zero_inflation_snap=bool(prep_cfg.get("zero_inflation_snap", False)),
        zero_inflation_threshold=float(prep_cfg.get("zero_inflation_threshold", 0.8)),
        zero_snap_factor=float(prep_cfg.get("zero_snap_factor", 0.5)),
        discrete_minmax_max_unique=int(prep_cfg.get("discrete_minmax_max_unique", 256)),
        discrete_minmax_unique_ratio=float(prep_cfg.get("discrete_minmax_unique_ratio", 0.02)),
        discrete_minmax_max_span=float(prep_cfg.get("discrete_minmax_max_span", 1000.0)),
        auto_discrete_max_unique=int(prep_cfg.get("auto_discrete_max_unique", 100)),
        auto_discrete_top1_ratio=float(prep_cfg.get("auto_discrete_top1_ratio", 0.15)),
        auto_discrete_top5_ratio=float(prep_cfg.get("auto_discrete_top5_ratio", 0.5)),
        zero_inflated_split_cols=list(prep_cfg.get("zero_inflated_split_cols", []) or []),
        auto_zero_inflated_split=bool(prep_cfg.get("auto_zero_inflated_split", True)),
        auto_zero_split_min_positive_unique=int(prep_cfg.get("auto_zero_split_min_positive_unique", 16)),
        auto_drop_redundant_columns=bool(prep_cfg.get("auto_drop_redundant_columns", True)),
        target_col=target_col,
    ).fit(train_df)

    x_train = preprocessor.transform(train_df)
    x_test = preprocessor.transform(test_df)

    return {
        "dataset_name": dataset_name,
        "train_df": train_df,
        "test_df": test_df,
        "x_train": x_train,
        "x_test": x_test,
        "preprocessor": preprocessor,
        "target_col": target_col,
        "task_type": dataset_cfg.get("task_type"),
    }


# ------------------------------------------------------------------ #
#  Family-aware preprocessing routing                                 #
# ------------------------------------------------------------------ #
#
# The family system controls the *TabularPreprocessor* configuration for
# **internal** models (models trained on encoded x_train in our pipeline).
#
# External baselines (e.g. CTGAN via SDV) call ``synthesizer.fit(train_df)``
# directly on the raw DataFrame with their **own** internal preprocessing
# (mode-specific normalization, etc.).  Our preprocessor is only used for
# evaluation metrics on those baselines, so family preprocessing overrides
# are irrelevant and intentionally skipped for the ``"external"`` family.
#
# Consequence: "FGKAN-GAN uses the same preprocessing as CTGAN" is NOT true
# and never can be — they run entirely different data pipelines.  The family
# system only guarantees that all *internal* models in the same family share
# identical TabularPreprocessor settings.

FGKAN_TABDDPM = "fgkan-TabDDPM"


def canonical_model_name(model_name: str) -> str:
    key = str(model_name).strip()
    lowered = key.lower()
    legacy_key = "fgkan" + "_ddpm"
    if lowered in {"fgkan-tabddpm", "fgkantabddpm", legacy_key}:
        return FGKAN_TABDDPM
    return lowered


MODEL_PREPROCESSING_FAMILIES: Dict[str, str] = {
    # CTGAN family (native pipeline): CTGAN's own DataTransformer handles
    # data encoding internally.  Our TabularPreprocessor is eval-only.
    "ctgan":        "external",
    "fgkan_ctgan":  "external",
    # Internal FG/MLP models — advanced encoding (auto-transform, GMM,
    # zero-inflation splitting, redundant-column dropping).
    # TVAE family: training uses CTGAN's DataTransformer; our TabularPreprocessor
    # is only used for evaluation metadata / discrete-column inference.
    "fgkan_tvae": "tvae_shared",
    "tvae":      "tvae_shared",
    # Internal DDPM models — use dedicated TabDDPMPreprocessor for training.
    # The companion TabularPreprocessor uses the internal_ddpm defaults for
    # evaluation metadata and metric computation.
    FGKAN_TABDDPM: "internal_ddpm",
    "tabddpm":    "internal_ddpm",
}

_ADVANCED_PREPROCESSING: Dict[str, Any] = {
    "continuous_transform": "auto",
    "quantile_n_quantiles": 2000,
    "quantile_output_distribution": "normal",
    "gmm_n_components": 8,
    "gmm_weight_threshold": 0.005,
    "gmm_reg_covar": 1e-4,
    "gmm_std_scale": 4.0,
    "zero_inflation_snap": True,
    "zero_inflation_threshold": 0.8,
    "zero_snap_factor": 0.5,
    "discrete_minmax_max_unique": 256,
    "discrete_minmax_unique_ratio": 0.02,
    "discrete_minmax_max_span": 1000.0,
    "auto_discrete_max_unique": 100,
    "auto_discrete_top1_ratio": 0.15,
    "auto_discrete_top5_ratio": 0.5,
    "zero_inflated_split_cols": [],
    "auto_zero_inflated_split": True,
    "auto_zero_split_min_positive_unique": 16,
    "auto_drop_redundant_columns": True,
}

FAMILY_PREPROCESSING_DEFAULTS: Dict[str, Dict[str, Any]] = {
    # Internal advanced: used by FG-GAN style models.
    "internal_advanced": dict(_ADVANCED_PREPROCESSING),
    # TVAE-family models use CTGAN's DataTransformer for training; no special
    # TabularPreprocessor override is needed beyond the base config.
    "tvae_shared": {},
    # Internal DDPM: TabDDPM-style standard encoding.
    # Quantile-normal continuous transform, no zero-inflation splitting,
    # no redundant column dropping, no auto-discrete.
    # NOTE: This is an *approximation* of the original TabDDPM paper
    # preprocessing.  We reuse TabularPreprocessor configured for quantile-
    # normal rather than a standalone paper-faithful DDPM preprocessor module.
    # The guarantee is: tabddpm and fgkan-TabDDPM see *identical* encoded data.
    "internal_ddpm": {
        "continuous_transform": "quantile",
        "quantile_output_distribution": "normal",
        "quantile_n_quantiles": 1000,
        "continuous_method_overrides": {},
        "auto_zero_inflated_split": False,
        "zero_inflation_snap": False,
        "zero_inflated_split_cols": [],
        "auto_drop_redundant_columns": False,
        "auto_discrete_max_unique": 0,
        "auto_discrete_top1_ratio": 1.0,
        "auto_discrete_top5_ratio": 1.0,
    },
    # External baselines: empty dict — no preprocessing override applied.
    "external": {},
}


def resolve_preprocessing_family(model_name: str) -> str:
    """Return the preprocessing family for a model name.

    Unknown models default to ``"external"`` (no preprocessing override).
    """
    return MODEL_PREPROCESSING_FAMILIES.get(canonical_model_name(model_name), "external")


if __name__ == "__main__":
    df_demo = pd.DataFrame(
        {
            "age": [22, 35, 41, 28],
            "income": [2.1, np.nan, 6.8, 3.0],
            "constant": [5.0, 5.0, 5.0, 5.0],
            "job": ["a", "b", "a", "c"],
            "flag": [1, 0, 1, 1],
        }
    )
    proc = TabularPreprocessor(
        categorical_cols=["job", "flag"],
        continuous_cols=["age", "income", "constant"],
        continuous_transform="quantile",
        quantile_output_distribution="uniform",
        zero_inflation_snap=True,
    ).fit(df_demo)
    enc = proc.transform(df_demo)
    dec = proc.inverse_transform(enc)
    assert enc.shape[0] == len(df_demo)
    assert list(dec.columns) == list(df_demo.columns)
    assert set(dec["job"].unique()) <= {"a", "b", "c"}
    assert np.allclose(dec["constant"].to_numpy(), 5.0)
    print("data sanity check passed")
