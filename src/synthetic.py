"""Synthetic tabular data generator with known ground-truth support structure.

Generates data of the form:
  u ~ N(0, I_m)            # latent factors
  x_j = f_j(u) + noise     # observed features

where each feature j depends on a sparse subset of factors determined
by the ground-truth support matrix S_true[j, k] in {0, 1}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ #
#  Response function library                                          #
# ------------------------------------------------------------------ #

def _response_linear(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal() * 2.0
    return w * u


def _response_sin(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    freq = rng.uniform(1.0, 3.0)
    amp = rng.uniform(0.5, 2.0)
    return amp * np.sin(freq * u)


def _response_quadratic(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a = rng.uniform(0.5, 2.0)
    b = rng.standard_normal() * 0.5
    return a * u ** 2 + b * u


def _response_saturation(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scale = rng.uniform(1.0, 3.0)
    return scale * np.tanh(u)


def _response_piecewise(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    bp = rng.uniform(-0.5, 0.5)
    s1 = rng.uniform(0.5, 2.0)
    s2 = rng.uniform(-2.0, -0.5)
    return np.where(u < bp, s1 * (u - bp), s2 * (u - bp))


_RESPONSE_FNS = [
    _response_linear,
    _response_sin,
    _response_quadratic,
    _response_saturation,
    _response_piecewise,
]


# ------------------------------------------------------------------ #
#  Support matrix generation                                          #
# ------------------------------------------------------------------ #

def generate_support_matrix(
    n_features: int,
    m_factors: int,
    min_active: int = 1,
    max_active: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a binary support matrix [n_features, m_factors].

    Each feature depends on min_active..max_active factors.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    S = np.zeros((n_features, m_factors), dtype=np.float64)
    for j in range(n_features):
        n_active = rng.integers(min_active, max_active + 1)
        active_factors = rng.choice(m_factors, size=min(n_active, m_factors), replace=False)
        S[j, active_factors] = 1.0
    return S


# ------------------------------------------------------------------ #
#  Main data generator                                                #
# ------------------------------------------------------------------ #

def generate_synthetic_dataset(
    n_samples: int = 5000,
    n_continuous: int = 12,
    n_categorical: int = 4,
    n_cat_classes: int = 4,
    m_factors: int = 6,
    min_active: int = 1,
    max_active: int = 3,
    noise_std: float = 0.1,
    seed: int = 42,
) -> Dict:
    """Generate a synthetic tabular dataset with known support structure.

    Returns
    -------
    dict with keys:
        df : pd.DataFrame
            The generated data (continuous + categorical columns).
        support_true : np.ndarray [n_features, m_factors]
            Ground-truth binary support matrix.
        feature_names : list[str]
            Original feature names (continuous first, then categorical).
        feature_types : list[str]
            "continuous" or "categorical" for each feature.
        target_col : str
            Name of the classification target (last categorical, or None).
        m_factors : int
        latent_factors : np.ndarray [n_samples, m_factors]
    """
    rng = np.random.default_rng(seed)
    n_features = n_continuous + n_categorical

    # Support matrix
    S_true = generate_support_matrix(n_features, m_factors, min_active, max_active, rng)

    # Latent factors
    U = rng.standard_normal((n_samples, m_factors))

    # Assign response functions to each (feature, factor) pair
    response_assignments = {}
    for j in range(n_features):
        for k in range(m_factors):
            if S_true[j, k] > 0:
                fn = rng.choice(_RESPONSE_FNS)
                response_assignments[(j, k)] = fn

    # Generate continuous features
    cont_names = [f"cont_{i}" for i in range(n_continuous)]
    cont_data = np.zeros((n_samples, n_continuous))
    for j in range(n_continuous):
        signal = np.zeros(n_samples)
        for k in range(m_factors):
            if S_true[j, k] > 0:
                fn = response_assignments[(j, k)]
                signal += fn(U[:, k], rng)
        cont_data[:, j] = signal + noise_std * rng.standard_normal(n_samples)

    # Generate categorical features
    cat_names = [f"cat_{i}" for i in range(n_categorical)]
    cat_data_list = []
    for ci in range(n_categorical):
        j = n_continuous + ci
        logits = np.zeros((n_samples, n_cat_classes))
        for k in range(m_factors):
            if S_true[j, k] > 0:
                # Each active factor contributes a direction in logit space
                direction = rng.standard_normal(n_cat_classes)
                fn = response_assignments[(j, k)]
                logits += np.outer(fn(U[:, k], rng), direction)
        # Add noise and sample
        logits += noise_std * rng.standard_normal(logits.shape)
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        cats = np.array([rng.choice(n_cat_classes, p=p) for p in probs])
        cat_data_list.append(cats)

    # Assemble DataFrame
    df = pd.DataFrame(cont_data, columns=cont_names)
    for ci, name in enumerate(cat_names):
        df[name] = cat_data_list[ci].astype(int)

    feature_names = cont_names + cat_names
    feature_types = ["continuous"] * n_continuous + ["categorical"] * n_categorical

    # Use last categorical as target for TSTR evaluation
    target_col = cat_names[-1] if n_categorical > 0 else None

    return {
        "df": df,
        "support_true": S_true,
        "feature_names": feature_names,
        "feature_types": feature_types,
        "target_col": target_col,
        "m_factors": m_factors,
        "latent_factors": U,
        "n_continuous": n_continuous,
        "n_categorical": n_categorical,
        "n_cat_classes": n_cat_classes,
    }


def save_synthetic_dataset(
    output_dir: Path,
    dataset: Dict,
    save_factors: bool = True,
) -> Path:
    """Save a synthetic dataset to disk.

    Returns the path to the CSV file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "synthetic_data.csv"
    dataset["df"].to_csv(csv_path, index=False)

    # Save support truth
    n_f, m_f = dataset["support_true"].shape
    feat_names = dataset["feature_names"]
    factor_names = [f"k{k}" for k in range(m_f)]
    pd.DataFrame(
        dataset["support_true"],
        index=feat_names,
        columns=factor_names,
    ).to_csv(output_dir / "support_true.csv")

    if save_factors:
        np.save(output_dir / "latent_factors.npy", dataset["latent_factors"])

    return csv_path


if __name__ == "__main__":
    out = generate_synthetic_dataset(n_samples=2000, seed=42)
    print(f"Generated: {out['df'].shape[0]} samples, "
          f"{len(out['feature_names'])} features, "
          f"{out['m_factors']} factors")
    print(f"Support matrix shape: {out['support_true'].shape}")
    print(f"Support density: {out['support_true'].mean():.3f}")
    print(f"Active factors per feature: {out['support_true'].sum(axis=1).mean():.1f}")
    print("OK")
