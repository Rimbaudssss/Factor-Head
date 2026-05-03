"""CTGAN-aligned core components.

Re-exports CTGAN's own DataTransformer, DataSampler, Discriminator, and
Generator so that ``ctgan`` and ``fgkan_ctgan`` share **identical** data
pipelines, conditional sampling, and discriminator architecture.

Nothing in this file is original — every component is either a direct
re-export or a line-for-line replica of the ``ctgan`` package internals.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# ------------------------------------------------------------------ #
#  Direct re-exports from the ``ctgan`` package                       #
# ------------------------------------------------------------------ #

from ctgan.data_transformer import (  # noqa: F401
    ColumnTransformInfo,
    DataTransformer,
    SpanInfo,
)
from ctgan.data_sampler import DataSampler  # noqa: F401
from ctgan.synthesizers.ctgan import (  # noqa: F401
    Discriminator as CTGANDiscriminator,
    Generator as CTGANGenerator,
)


# ------------------------------------------------------------------ #
#  Helpers                                                            #
# ------------------------------------------------------------------ #

def ctgan_discrete_columns(preprocessor) -> List[str]:
    """Extract discrete (categorical) column names from our preprocessor.

    These are passed to ``DataTransformer.fit(train_df, discrete_columns)``
    so that CTGAN's BayesianGMM is applied only to truly continuous columns.
    """
    from src.metrics import _original_categorical_cols
    return sorted(_original_categorical_cols(preprocessor))


def build_ctgan_feature_specs(
    transformer: DataTransformer,
) -> Tuple[List[Any], List[int], List[List[int]]]:
    """Build FG-compatible feature specs from a fitted DataTransformer.

    Returns
    -------
    feature_specs : list[SimpleNamespace]
        One entry per original column with ``.name`` and ``.output_dim``.
    cont_indices : list[int]
        Flat indices into the encoded vector that use ``tanh`` activation
        (i.e. the normalised continuous value).
    cat_groups : list[list[int]]
        Groups of flat indices that use ``softmax`` activation (mode
        indicators for continuous columns **and** one-hot discrete columns).
    """
    feature_specs: List[Any] = []
    cont_indices: List[int] = []
    cat_groups: List[List[int]] = []
    st = 0
    for col_info in transformer._column_transform_info_list:
        col_name = col_info.column_name
        total_dim = col_info.output_dimensions
        scalar_dim = sum(
            si.dim for si in col_info.output_info if si.activation_fn == "tanh"
        )
        feature_specs.append(SimpleNamespace(
            name=col_name, output_dim=total_dim, scalar_dim=scalar_dim,
        ))

        for span_info in col_info.output_info:
            if span_info.activation_fn == "tanh":
                for j in range(span_info.dim):
                    cont_indices.append(st + j)
                st += span_info.dim
            elif span_info.activation_fn == "softmax":
                cat_groups.append(list(range(st, st + span_info.dim)))
                st += span_info.dim
            else:
                raise ValueError(f"Unexpected activation: {span_info.activation_fn}")

    return feature_specs, cont_indices, cat_groups


class TabularCTGANTransformer:
    """CTGAN-compatible wrapper around ``TabularPreprocessor``.

    The native CTGAN transformer uses a Bayesian-GMM mode indicator for every
    continuous column.  This wrapper keeps the CTGAN training loop, sampler,
    activations, discriminator, and FGKAN generator intact, but replaces that
    encoder with the project's quantile ``TabularPreprocessor``.
    """

    def __init__(self, preprocessor, scale_continuous_to_tanh: bool = True) -> None:
        self.preprocessor = preprocessor
        self.scale_continuous_to_tanh = bool(scale_continuous_to_tanh)
        self.output_info_list: List[List[SpanInfo]] = []
        self._column_transform_info_list: List[ColumnTransformInfo] = []
        self.output_dimensions = 0
        self._build_ctgan_metadata()

    def fit(self, raw_data, discrete_columns=()) -> "TabularCTGANTransformer":
        if getattr(self.preprocessor, "metadata", None) is None:
            self.preprocessor.fit(raw_data)
        self._build_ctgan_metadata()
        return self

    def _build_ctgan_metadata(self) -> None:
        meta = self.preprocessor._check_fitted()
        output_info_list: List[List[SpanInfo]] = []
        column_infos: List[ColumnTransformInfo] = []

        for col in meta.continuous_cols:
            output_info = [SpanInfo(1, "tanh")]
            output_info_list.append(output_info)
            column_infos.append(
                ColumnTransformInfo(
                    column_name=col,
                    column_type="continuous",
                    transform=None,
                    output_info=output_info,
                    output_dimensions=1,
                )
            )

        for col, group in zip(meta.categorical_cols, meta.cat_groups):
            dim = int(len(group))
            output_info = [SpanInfo(dim, "softmax")]
            output_info_list.append(output_info)
            column_infos.append(
                ColumnTransformInfo(
                    column_name=col,
                    column_type="discrete",
                    transform=None,
                    output_info=output_info,
                    output_dimensions=dim,
                )
            )

        self.output_info_list = output_info_list
        self._column_transform_info_list = column_infos
        self.output_dimensions = int(meta.encoded_dim)

    def transform(self, raw_data) -> np.ndarray:
        encoded = self.preprocessor.transform(raw_data).astype(np.float32, copy=True)
        if self.scale_continuous_to_tanh:
            cont_indices = list(self.preprocessor._check_fitted().cont_indices)
            if cont_indices:
                encoded[:, cont_indices] = np.clip(
                    encoded[:, cont_indices] * 2.0 - 1.0,
                    -1.0,
                    1.0,
                )
        return encoded

    def inverse_transform(self, data: np.ndarray, sigmas=None):
        del sigmas
        encoded = np.asarray(data, dtype=np.float32).copy()
        if self.scale_continuous_to_tanh:
            cont_indices = list(self.preprocessor._check_fitted().cont_indices)
            if cont_indices:
                encoded[:, cont_indices] = np.clip(
                    (encoded[:, cont_indices] + 1.0) * 0.5,
                    0.0,
                    1.0,
                )
        return self.preprocessor.inverse_transform(encoded)


class _AdapterMetadata:
    """Pickle-safe metadata container for DataTransformerAdapter."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def get_feature_specs(self):
        return self.feature_specs

    def build_feature_to_encoded_map(self):
        return list(self._feature_to_encoded)

    def build_encoded_to_feature_map(self):
        return list(self._encoded_to_feature)

    def expand_feature_matrix_to_encoded(self, fm):
        return fm[np.array(self._encoded_to_feature)]

    def to_dict(self):
        """Minimal serialisation for checkpoint extras."""
        return {
            "encoded_dim": self.encoded_dim,
            "cont_indices": self.cont_indices,
            "cat_groups": self.cat_groups,
            "n_features": self.n_features,
        }


class DataTransformerAdapter:
    """Adapter making a fitted ``DataTransformer`` look like a preprocessor.

    This lets ``build_vae_from_config`` / ``build_ddpm_from_config`` accept
    a DataTransformer-wrapped object for model construction, without
    modifying those builders' signatures.

    The adapter creates a duck-type-compatible ``metadata`` namespace with
    the fields FG decoders and model builders require.
    """

    def __init__(self, transformer: DataTransformer, discrete_columns: List[str]) -> None:
        self.transformer = transformer
        self.discrete_columns = list(discrete_columns)

        feature_specs, cont_indices, cat_groups = build_ctgan_feature_specs(transformer)
        encoded_dim = transformer.output_dimensions
        cat_dim = sum(len(g) for g in cat_groups)
        cont_dim = len(cont_indices)

        # Derive categorical_cols / continuous_cols from transformer
        continuous_cols = []
        categorical_cols = []
        for col_info in transformer._column_transform_info_list:
            if col_info.column_name in discrete_columns:
                categorical_cols.append(col_info.column_name)
            else:
                continuous_cols.append(col_info.column_name)

        # Build cond_groups (same as cat_groups for softmax columns)
        cond_groups = [list(g) for g in cat_groups]

        # Make feature_specs compatible with get_feature_specs()
        full_specs = []
        for idx, fs in enumerate(feature_specs):
            # Compute encoded_indices for this feature
            col_info = transformer._column_transform_info_list[idx]
            col_start = sum(
                ci.output_dimensions
                for ci in transformer._column_transform_info_list[:idx]
            )
            enc_indices = list(range(col_start, col_start + col_info.output_dimensions))
            kind = "categorical" if col_info.column_name in discrete_columns else "continuous"
            full_specs.append(SimpleNamespace(
                name=fs.name,
                kind=kind,
                output_dim=fs.output_dim,
                encoded_indices=enc_indices,
                feature_index=idx,
            ))

        # Build categorical_values mapping for diagnostics
        categorical_values: Dict[str, list] = {}
        for col_info in transformer._column_transform_info_list:
            if col_info.column_name in discrete_columns:
                ohe = col_info.transform
                if hasattr(ohe, 'dummies'):
                    categorical_values[col_info.column_name] = list(ohe.dummies)
                elif hasattr(ohe, 'categories_'):
                    categorical_values[col_info.column_name] = list(ohe.categories_[0])
                else:
                    categorical_values[col_info.column_name] = list(range(col_info.output_dimensions))

        self.original_continuous_cols = continuous_cols

        # Pre-compute derived maps (lambdas can't be pickled)
        feature_to_encoded = [list(sp.encoded_indices) for sp in full_specs]
        encoded_to_feature = self._encoded_to_feature_map(full_specs, encoded_dim)

        self.metadata = _AdapterMetadata(
            encoded_dim=encoded_dim,
            cont_indices=cont_indices,
            cat_groups=cat_groups,
            cond_groups=cond_groups,
            cat_dim=cat_dim,
            cont_dim=cont_dim,
            continuous_cols=continuous_cols,
            categorical_cols=categorical_cols,
            categorical_values=categorical_values,
            original_columns=continuous_cols + categorical_cols,
            feature_specs=full_specs,
            n_features=len(full_specs),
            _feature_to_encoded=feature_to_encoded,
            _encoded_to_feature=encoded_to_feature,
        )

    @staticmethod
    def _encoded_to_feature_map(specs, encoded_dim: int) -> List[int]:
        mapping = [0] * encoded_dim
        for sp in specs:
            for idx in sp.encoded_indices:
                mapping[idx] = sp.feature_index
        return mapping

    def transform(self, df) -> np.ndarray:
        return self.transformer.transform(df).astype(np.float32)

    def inverse_transform(self, x: np.ndarray, sigmas=None) -> "pd.DataFrame":
        if sigmas is not None:
            return self.transformer.inverse_transform(x, sigmas)
        return self.transformer.inverse_transform(x)

    def _check_fitted(self):
        """Duck-type compatibility with ConditionalSampler."""
        return self.metadata

    @property
    def continuous_gmm_component_cols(self):
        return {}

    def save(self, path) -> None:
        import pickle
        with open(str(path), "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path) -> "DataTransformerAdapter":
        import pickle
        with open(str(path), "rb") as f:
            return pickle.load(f)


# ------------------------------------------------------------------ #
#  Faithful replicas of CTGAN's activation / loss helpers             #
# ------------------------------------------------------------------ #
# These are line-for-line copies of CTGAN._apply_activate and
# CTGAN._cond_loss so that both ``ctgan`` and ``fgkan_ctgan`` go
# through the exact same post-processing path.
# ------------------------------------------------------------------ #

def _gumbel_softmax(logits: torch.Tensor, tau: float = 0.2,
                    hard: bool = False, eps: float = 1e-10,
                    dim: int = -1) -> torch.Tensor:
    """CTGAN's NaN-safe gumbel_softmax (up to 10 retries)."""
    for _ in range(10):
        transformed = F.gumbel_softmax(logits, tau=tau, hard=hard, eps=eps, dim=dim)
        if not torch.isnan(transformed).any():
            return transformed
    raise ValueError("gumbel_softmax returning NaN.")


def apply_activate(
    data: torch.Tensor,
    transformer: DataTransformer,
) -> torch.Tensor:
    """Apply CTGAN's activation to raw generator logits.

    Exact replica of ``CTGAN._apply_activate``.
    """
    data_t: List[torch.Tensor] = []
    st = 0
    for column_info in transformer.output_info_list:
        for span_info in column_info:
            if span_info.activation_fn == "tanh":
                ed = st + span_info.dim
                data_t.append(torch.tanh(data[:, st:ed]))
                st = ed
            elif span_info.activation_fn == "softmax":
                ed = st + span_info.dim
                data_t.append(_gumbel_softmax(data[:, st:ed], tau=0.2))
                st = ed
            else:
                raise ValueError(f"Unexpected activation: {span_info.activation_fn}")
    return torch.cat(data_t, dim=1)


def cond_loss(
    data: torch.Tensor,
    c: torch.Tensor,
    m: torch.Tensor,
    transformer: DataTransformer,
) -> torch.Tensor:
    """Compute CTGAN's conditional cross-entropy loss.

    Exact replica of ``CTGAN._cond_loss``.
    """
    loss: List[torch.Tensor] = []
    st = 0
    st_c = 0
    for column_info in transformer.output_info_list:
        for span_info in column_info:
            if len(column_info) != 1 or span_info.activation_fn != "softmax":
                st += span_info.dim
            else:
                ed = st + span_info.dim
                ed_c = st_c + span_info.dim
                tmp = F.cross_entropy(
                    data[:, st:ed],
                    torch.argmax(c[:, st_c:ed_c], dim=1),
                    reduction="none",
                )
                loss.append(tmp)
                st = ed
                st_c = ed_c
    loss_t = torch.stack(loss, dim=1)
    return (loss_t * m).sum() / data.size(0)
