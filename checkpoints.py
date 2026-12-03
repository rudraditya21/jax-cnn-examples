"""Local checkpoint serialization helpers."""

from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

CHECKPOINT_VERSION = 1


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    """Atomically save a trusted local training checkpoint."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=checkpoint_path.parent, prefix=f".{checkpoint_path.name}.", delete=False
        ) as checkpoint_file:
            temp_path = checkpoint_file.name
            pickle.dump({"version": CHECKPOINT_VERSION, **state}, checkpoint_file)
        os.replace(temp_path, checkpoint_path)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint; only load files you trust because pickle is executable."""
    with Path(path).open("rb") as checkpoint_file:
        state = pickle.load(checkpoint_file)
    if not isinstance(state, dict) or state.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported or invalid checkpoint file.")
    return state
