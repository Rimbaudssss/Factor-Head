"""Compatibility wrapper for the shared TVAE-family trainer.

The repository now uses a single VAE training path in ``src.train_tvae`` for
both the plain ``tvae`` baseline and FG variants such as ``fgkan_tvae``.
This file remains only so older imports do not break.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from .train_tvae import train_fgvae as _train_fgvae

__all__ = ["train_fgvae"]


def train_fgvae(config: Dict, output_dir: Path) -> Dict:
    return _train_fgvae(config, output_dir)
