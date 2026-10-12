import csv
import copy
import hashlib
import json
import math
import subprocess
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(obj: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def merge_dict(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def resolve_sample_rows_eval(
    train_cfg: Optional[Dict[str, Any]],
    *,
    train_rows: int,
    fallback_rows: Optional[int] = None,
) -> int:
    value = None if train_cfg is None else train_cfg.get("sample_rows_eval")
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"", "auto", "train", "train_size", "full_train", "all"}:
            value = None
    if value is None:
        return max(1, int(train_rows))
    try:
        resolved = int(math.ceil(float(value)))
    except (TypeError, ValueError):
        return max(1, int(train_rows))
    if resolved <= 0:
        if fallback_rows is not None and int(fallback_rows) > 0:
            return max(1, int(fallback_rows))
        return max(1, int(train_rows))
    return resolved


def get_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def resolve_split_seed(config: Dict[str, Any]) -> int:
    """Resolve the data-split seed independently from model initialization.

    Legacy configurations used ``project.seed`` for both operations.  A
    formal multi-seed benchmark should set ``project.split_seed`` once and
    vary only ``project.seed``/``project.init_seed``; the fallback preserves
    backwards compatibility for existing run configs.
    """
    project_cfg = config.get("project", {})
    if project_cfg.get("split_seed") is not None:
        return int(project_cfg["split_seed"])
    return int(project_cfg.get("seed", 0))


def stable_config_hash(config: Dict[str, Any], length: int = 16) -> str:
    """Return a stable identity for a fully resolved experiment config."""
    payload = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return digest[: max(8, int(length))]


def stable_config_family_hash(config: Dict[str, Any], length: int = 16) -> str:
    """Hash a resolved protocol while ignoring only initialization identity."""
    canonical = copy.deepcopy(config)
    project_cfg = canonical.setdefault("project", {})
    project_cfg.pop("seed", None)
    project_cfg.pop("init_seed", None)
    return stable_config_hash(canonical, length=length)


def get_git_commit(repo_root: Optional[Path] = None) -> str:
    """Return the current commit id, or ``"unknown"`` outside a git checkout."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class CSVLogger:
    def __init__(self, path: Path, fieldnames: Iterable[str]) -> None:
        ensure_dir(path.parent)
        self.path = path
        self.fieldnames = list(fieldnames)
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        self._writer.writeheader()
        self._file.flush()

    def log(self, row: Dict[str, Any]) -> None:
        clean = {k: row.get(k, "") for k in self.fieldnames}
        self._writer.writerow(clean)
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class Timer:
    def __init__(self) -> None:
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0


@dataclass
class AverageMeter:
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def dump_json(obj: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def flatten_metrics(prefix: str, data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_metrics(key, v))
        else:
            out[key] = v
    return out


def count_trainable_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name].data)

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.shadow = state["shadow"]


def save_checkpoint(
    path: Path,
    step: int,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    ema: Optional[EMA],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_dir(path.parent)
    ckpt = {
        "step": step,
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "extra": extra or {},
    }
    torch.save(ckpt, path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def maybe_max_cuda_memory() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def resolve_output_dir(root: Path, dataset: str, model: str, seed: int) -> Path:
    return root / dataset / model / str(seed)


def abs_path(path_like: str, base: Optional[Path] = None) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    if base is None:
        base = Path.cwd()
    return (base / path).resolve()
