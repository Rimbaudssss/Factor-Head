"""Dedicated TabDDPM preprocessor with paper-style semantics.

The official TabDDPM pipeline conceptually stores:
* numerical features in quantile-normalized space
* categorical features as 0-based integer ids

The native DDPM trainer in this repository still expects a packed
``[X_num | X_cat_onehot]`` array for convenience, so this preprocessor exposes
both views:
* ``transform_split(df) -> (x_num, x_cat_int)``
* ``transform(df) -> packed [x_num | x_cat_onehot]``

This keeps the semantics close to the original paper while preserving
compatibility with the existing training/evaluation stack.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer


@dataclass
class TabDDPMMetadata:
    """Column layout info for the TabDDPM preprocessor."""

    original_columns: List[str]
    continuous_cols: List[str]
    categorical_cols: List[str]
    n_num: int
    num_classes: List[int]
    encoded_dim: int
    cont_indices: List[int]
    cat_groups: List[List[int]]
    cat_dim: int
    cond_groups: List[List[int]]
    cat_label_maps: Dict[str, List[Any]]
    feature_specs: Optional[List[Any]] = field(default=None)
    cont_dim: int = 0
    n_features: Optional[int] = None

    @property
    def categorical_values(self) -> Dict[str, List[Any]]:
        return self.cat_label_maps

    def to_dict(self) -> Dict[str, Any]:
        return {
            "encoded_dim": self.encoded_dim,
            "n_num": self.n_num,
            "num_classes": self.num_classes,
            "cont_indices": self.cont_indices,
            "cat_groups": self.cat_groups,
            "n_features": self.n_features,
        }

    def get_feature_specs(self) -> List[Any]:
        return self.feature_specs or []

    def build_feature_to_encoded_map(self) -> List[List[int]]:
        return [list(sp.encoded_indices) for sp in self.get_feature_specs()]

    def build_encoded_to_feature_map(self) -> List[int]:
        mapping = [0] * self.encoded_dim
        for sp in self.get_feature_specs():
            for idx in sp.encoded_indices:
                mapping[idx] = sp.feature_index
        return mapping

    def expand_feature_matrix_to_encoded(self, feat_matrix: np.ndarray) -> np.ndarray:
        e2f = self.build_encoded_to_feature_map()
        return feat_matrix[np.array(e2f)]


class TabDDPMPreprocessor:
    """Paper-style TabDDPM data encoder with compatibility packing."""

    def __init__(
        self,
        categorical_cols: Optional[Sequence[str]] = None,
        continuous_cols: Optional[Sequence[str]] = None,
        n_quantiles: int = 1000,
        target_col: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        self._categorical_cols_given = (
            list(categorical_cols) if categorical_cols is not None else None
        )
        self._continuous_cols_given = list(continuous_cols) if continuous_cols is not None else None
        self.n_quantiles = int(n_quantiles)
        self.target_col = target_col
        self.seed = seed
        self.metadata: Optional[TabDDPMMetadata] = None
        self._qt: Optional[QuantileTransformer] = None
        self._ord: Optional[OrdinalEncoder] = None
        self._cat_max_values: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "TabDDPMPreprocessor":
        cols = list(df.columns)

        if self._categorical_cols_given is not None:
            cat_cols = [c for c in self._categorical_cols_given if c in cols]
        else:
            cat_cols = [
                c
                for c in cols
                if df[c].dtype == "object"
                or df[c].dtype.name == "category"
                or pd.api.types.is_string_dtype(df[c])
            ]
        if self._continuous_cols_given is not None:
            cont_cols = [c for c in self._continuous_cols_given if c in cols]
        else:
            cont_cols = [c for c in cols if c not in cat_cols]

        n_num = len(cont_cols)
        if n_num > 0:
            n_quantiles = max(min(len(df) // 30, self.n_quantiles), 10)
            self._qt = QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution="normal",
                subsample=int(1e9),
                random_state=self.seed,
            )
            num_data = df[cont_cols].values.astype(np.float64)
            num_data = np.nan_to_num(num_data, nan=0.0)
            self._qt.fit(num_data)

        cat_label_maps: Dict[str, List[Any]] = {}
        num_classes: List[int] = []
        if cat_cols:
            self._ord = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.iinfo("int64").max - 3,
                dtype=np.int64,
            )
            cat_train = self._ord.fit_transform(df[cat_cols]).astype(np.int64)
            self._cat_max_values = (
                cat_train.max(axis=0) if cat_train.size else np.zeros(0, dtype=np.int64)
            )
            for col, categories in zip(cat_cols, self._ord.categories_):
                labels = list(categories.tolist())
                cat_label_maps[col] = labels
                num_classes.append(len(labels))

        cont_indices = list(range(n_num))
        offset = n_num
        cond_offset = 0
        cat_groups: List[List[int]] = []
        cond_groups: List[List[int]] = []
        for nc in num_classes:
            cat_groups.append(list(range(offset, offset + nc)))
            cond_groups.append(list(range(cond_offset, cond_offset + nc)))
            offset += nc
            cond_offset += nc
        encoded_dim = offset
        cat_dim = sum(num_classes)

        from types import SimpleNamespace

        feature_specs = []
        feat_idx = 0
        for col in cont_cols:
            feature_specs.append(
                SimpleNamespace(
                    name=col,
                    kind="continuous",
                    encoded_indices=[feat_idx],
                    output_dim=1,
                    feature_index=feat_idx,
                )
            )
            feat_idx += 1

        cat_offset = n_num
        for col, nc in zip(cat_cols, num_classes):
            feature_specs.append(
                SimpleNamespace(
                    name=col,
                    kind="categorical",
                    encoded_indices=list(range(cat_offset, cat_offset + nc)),
                    output_dim=nc,
                    feature_index=feat_idx,
                )
            )
            feat_idx += 1
            cat_offset += nc

        self.metadata = TabDDPMMetadata(
            original_columns=cols,
            continuous_cols=cont_cols,
            categorical_cols=cat_cols,
            n_num=n_num,
            num_classes=num_classes,
            encoded_dim=encoded_dim,
            cont_indices=cont_indices,
            cat_groups=cat_groups,
            cat_dim=cat_dim,
            cond_groups=cond_groups,
            cat_label_maps=cat_label_maps,
            feature_specs=feature_specs,
            cont_dim=n_num,
            n_features=len(feature_specs),
        )
        self._fitted = True
        return self

    def transform_split(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return paper-style split arrays: X_num and integer-coded X_cat."""
        assert self._fitted and self.metadata is not None
        meta = self.metadata

        if meta.n_num > 0:
            num_data = df[meta.continuous_cols].values.astype(np.float64)
            num_data = np.nan_to_num(num_data, nan=0.0)
            x_num = self._qt.transform(num_data).astype(np.float32)
        else:
            x_num = np.zeros((len(df), 0), dtype=np.float32)

        if meta.categorical_cols:
            assert self._ord is not None
            x_cat = self._ord.transform(df[meta.categorical_cols]).astype(np.int64)
            assert self._cat_max_values is not None
            unknown_value = np.iinfo("int64").max - 3
            for col_idx in range(x_cat.shape[1]):
                mask = x_cat[:, col_idx] == unknown_value
                if np.any(mask):
                    x_cat[mask, col_idx] = self._cat_max_values[col_idx] + 1
        else:
            x_cat = np.zeros((len(df), 0), dtype=np.int64)

        return x_num, x_cat

    def pack(self, x_num: np.ndarray, x_cat: np.ndarray) -> np.ndarray:
        """Pack split arrays into the shared `[num | cat_onehot]` layout."""
        assert self._fitted and self.metadata is not None
        meta = self.metadata

        n_rows = x_num.shape[0] if x_num.size else x_cat.shape[0]
        encoded = np.zeros((n_rows, meta.encoded_dim), dtype=np.float32)
        if meta.n_num > 0:
            encoded[:, : meta.n_num] = x_num.astype(np.float32, copy=False)

        for i, col in enumerate(meta.categorical_cols):
            group = meta.cat_groups[i]
            n_classes = len(meta.cat_label_maps[col])
            for row_idx in range(n_rows):
                idx = int(x_cat[row_idx, i]) if x_cat.size else 0
                if 0 <= idx < n_classes:
                    encoded[row_idx, group[idx]] = 1.0
                else:
                    encoded[row_idx, group[0]] = 1.0
        return encoded

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x_num, x_cat = self.transform_split(df)
        return self.pack(x_num, x_cat)

    def inverse_transform(self, x: np.ndarray) -> pd.DataFrame:
        assert self._fitted and self.metadata is not None
        meta = self.metadata
        x = np.asarray(x, dtype=np.float32)
        result: Dict[str, Any] = {}

        if meta.n_num > 0:
            num_encoded = x[:, : meta.n_num].astype(np.float64)
            num_raw = self._qt.inverse_transform(num_encoded)
            for j, col in enumerate(meta.continuous_cols):
                result[col] = num_raw[:, j]

        for i, col in enumerate(meta.categorical_cols):
            group = meta.cat_groups[i]
            cat_idx = np.argmax(x[:, group], axis=1)
            labels = meta.cat_label_maps[col]
            result[col] = [labels[idx] if idx < len(labels) else labels[0] for idx in cat_idx]

        df = pd.DataFrame(result)
        present = [c for c in meta.original_columns if c in df.columns]
        return df[present]

    def save(self, path: Path | str) -> None:
        with open(str(path), "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path | str) -> "TabDDPMPreprocessor":
        with open(str(path), "rb") as f:
            return pickle.load(f)

    def _check_fitted(self):
        assert self._fitted and self.metadata is not None
        return self.metadata

    @property
    def original_continuous_cols(self) -> List[str]:
        return self.metadata.continuous_cols if self.metadata else []

    @property
    def original_categorical_cols(self) -> List[str]:
        return self.metadata.categorical_cols if self.metadata else []

    @property
    def continuous_gmm_component_cols(self) -> Dict[str, str]:
        return {}

    @property
    def categorical_cols(self) -> List[str]:
        return self.metadata.categorical_cols if self.metadata else []

    @property
    def continuous_cols(self) -> List[str]:
        return self.metadata.continuous_cols if self.metadata else []
