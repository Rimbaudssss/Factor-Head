"""Canonical FG names and compatibility aliases for archived experiments."""

from __future__ import annotations


FG_TABDDPM = "fg_ddpm"

_MODEL_ALIASES = {
    "fg": ("fg", "fgkan", "fg-kan"),
    "fg_ctgan": ("fg_ctgan", "fg-ctgan", "fgkan_ctgan", "fgkan-ctgan"),
    "fg_tvae": ("fg_tvae", "fg-tvae", "fgkan_tvae", "fgkan-tvae"),
    FG_TABDDPM: (
        FG_TABDDPM,
        "fg-tabddpm",
        "fgtabddpm",
        "fgkan_ddpm",
        "fgkan-TabDDPM",
        "fgkan-tabddpm",
        "fgkantabddpm",
    ),
}
_CANONICAL_NAMES = {
    alias.lower(): canonical for canonical, aliases in _MODEL_ALIASES.items() for alias in aliases
}
_DISPLAY_NAMES = {
    "fg": "FG",
    "fg_ctgan": "FG-CTGAN",
    "fg_tvae": "FG-TVAE",
    FG_TABDDPM: "FG-TabDDPM",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
}


def normalize_model_name(name: str) -> str:
    """Return a canonical model ID; unknown IDs are lowercased unchanged."""
    key = str(name).strip().lower()
    return _CANONICAL_NAMES.get(key, key)


def normalize_variant(variant: str) -> str:
    """Normalize the structured decoder variant without changing controls."""
    key = str(variant).strip().lower()
    return "fg" if key in _MODEL_ALIASES["fg"] else key


def display_model_name(name: str) -> str:
    """Return the public label for a canonical or archived model ID."""
    key = normalize_model_name(name)
    return _DISPLAY_NAMES.get(key, key.replace("_", "-").upper())


def model_name_aliases(name: str) -> tuple[str, ...]:
    """List the canonical ID first, followed by archived directory names."""
    key = normalize_model_name(name)
    return _MODEL_ALIASES.get(key, (key,))
