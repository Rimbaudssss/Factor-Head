import math
import subprocess
import threading
from pathlib import Path
from typing import Dict, Optional

from src.naming import display_model_name, normalize_model_name


def estimate_epoch_steps(train_rows: int, batch_size: int) -> int:
    safe_batch_size = max(1, int(batch_size))
    return max(1, math.ceil(int(train_rows) / safe_batch_size))


def create_train_diagnostics(
    output_dir: Path,
    *,
    model_name: str,
    dataset_name: str,
    seed: int,
    train_rows: int,
    n_samples: int,
    task_type: Optional[str],
    target_col: Optional[str],
    batch_size: Optional[int] = None,
    epochs: Optional[int] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_dir / "train_diagnostics.txt"
    extra = dict(extra or {})
    steps_per_epoch = None
    total_steps = None
    if batch_size is not None and epochs is not None:
        steps_per_epoch = estimate_epoch_steps(train_rows=train_rows, batch_size=batch_size)
        total_steps = steps_per_epoch * int(epochs)
    with diagnostics_path.open("w", encoding="utf-8") as f:
        f.write(
            f"dataset={dataset_name} seed={seed} model={normalize_model_name(model_name)} "
            f"train_rows={int(train_rows)} synthetic_rows={int(n_samples)} "
            f"task_type={task_type} target_col={target_col}\n"
        )
        f.write(
            f"batch_size={batch_size} epochs={epochs} "
            f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}\n"
        )
        if extra:
            formatted = " ".join(f"{key}={value}" for key, value in sorted(extra.items()))
            f.write(formatted + "\n")
    return diagnostics_path


def append_train_diagnostics(diagnostics_path: Path, message: str) -> None:
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostics_path.open("a", encoding="utf-8") as f:
        f.write(str(message).rstrip() + "\n")


def print_progress(model_name: str, stage: str, **kwargs) -> None:
    details = " ".join(f"{key}={value}" for key, value in kwargs.items() if value is not None)
    prefix = f"[{display_model_name(model_name)}] {stage}"
    if details:
        print(f"{prefix} {details}", flush=True)
    else:
        print(prefix, flush=True)


def run_subprocess_live(
    cmd,
    *,
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    timeout_sec: int,
    label: str,
    log_path: Optional[Path] = None,
) -> int:
    log_file = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8")

    def _relay_output(stream) -> None:
        try:
            for line in iter(stream.readline, ""):
                if line == "":
                    break
                text = line.rstrip()
                print(text, flush=True)
                if log_file is not None:
                    log_file.write(text + "\n")
                    log_file.flush()
        finally:
            try:
                stream.close()
            except Exception:
                pass

    process = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    relay_thread = None
    if process.stdout is not None:
        relay_thread = threading.Thread(target=_relay_output, args=(process.stdout,), daemon=True)
        relay_thread.start()
    try:
        effective_timeout = int(timeout_sec) if int(timeout_sec) > 0 else None
        return process.wait(timeout=effective_timeout)
    except subprocess.TimeoutExpired as e:
        process.kill()
        process.wait()
        raise RuntimeError(f"{label} timed out after {int(timeout_sec)} seconds") from e
    finally:
        if relay_thread is not None:
            relay_thread.join(timeout=2)
        if log_file is not None:
            log_file.close()
