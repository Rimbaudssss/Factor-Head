"""Compatibility wrapper for the shared TVAE-family trainer.

Re-exports the TVAE-family trainer for archived experiment imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from .train_tvae import train_fgvae as _train_fgvae

__all__ = ["train_fgvae"]


def train_fgvae(config: Dict, output_dir: Path) -> Dict:
    return _train_fgvae(config, output_dir)
