"""Compatibility I/O utilities for WM-811K legacy pickle and ragged binary storage."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


class PandasCompatUnpickler(pickle.Unpickler):
    """Unpickler that maps legacy Pandas 0.x/1.x and NumPy 1.x/2.x paths.

    WM-811K's ``LSWMD.pkl`` was serialized with an early Pandas/Python stack.
    On Python 3.10+ with Pandas 2.x/3.x and NumPy 2.x, raw ``pickle.load`` may
    fail on removed module paths such as ``pandas.indexes.*`` or
    ``pandas.core.indexes.numeric.Int64Index``.
    """

    _LEGACY_INDEX_NAMES = {"Int64Index", "Float64Index", "UInt64Index"}

    def find_class(self, module: str, name: str) -> Any:
        # 1. Legacy pandas.indexes.* -> pandas.core.indexes.*
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes", 1)

        # 2. Removed numeric index subclasses in Pandas 2.0+
        if module == "pandas.core.indexes.numeric" and name in self._LEGACY_INDEX_NAMES:
            return pd.Index
        if module == "pandas.core.indexes.base" and name in self._LEGACY_INDEX_NAMES:
            return pd.Index
        if module == "pandas" and name in self._LEGACY_INDEX_NAMES:
            return pd.Index

        # 3. NumPy 1.x <-> 2.x internal core module rename
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        elif module.startswith("numpy.core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy.core", "numpy._core", 1)

        return super().find_class(module, name)


def load_lswmd_pickle(path: str | Path) -> pd.DataFrame:
    """Safely load ``LSWMD.pkl`` across Pandas 1.x/2.x/3.x and NumPy 1.x/2.x."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"WM-811K pickle not found: {file_path}")

    errors: list[str] = []

    # Fast native path first
    try:
        obj = pd.read_pickle(file_path)
        if isinstance(obj, pd.DataFrame):
            return obj
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pd.read_pickle: {type(exc).__name__}: {exc}")

    # Compatibility unpickler with latin1 encoding (handles Python 2 byte strings)
    for encoding in ("latin1", "bytes"):
        try:
            with file_path.open("rb") as fh:
                obj = PandasCompatUnpickler(fh, encoding=encoding).load()
            if isinstance(obj, pd.DataFrame):
                return obj
        except Exception as exc:  # noqa: BLE001
            errors.append(f"PandasCompatUnpickler({encoding}): {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"Failed to load {file_path} with all pickle loaders:\n  - " + "\n  - ".join(errors)
    )


class RaggedWaferStore:
    """Compact CSR-like memory-mapped storage for variable-sized uint8 wafer maps.

    Avoids holding hundreds of thousands of Python objects in RAM and preserves
    exact original resolutions for Day 2 physics/spectral feature extraction.
    """

    def __init__(self, directory: str | Path, mmap: bool = True) -> None:
        self.directory = Path(directory)
        mode = "r" if mmap else None
        self.wafer_ids: np.ndarray = np.load(self.directory / "raw_wafer_ids.npy", mmap_mode=mode)
        self.shapes: np.ndarray = np.load(self.directory / "raw_shapes.npy", mmap_mode=mode)
        self.offsets: np.ndarray = np.load(self.directory / "raw_offsets.npy", mmap_mode=mode)
        self.data: np.ndarray = np.load(self.directory / "raw_data.npy", mmap_mode=mode)
        self._id_to_pos: dict[int, int] | None = None

    def __len__(self) -> int:
        return int(self.wafer_ids.shape[0])

    def __getitem__(self, idx: int) -> np.ndarray:
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        h, w = int(self.shapes[idx, 0]), int(self.shapes[idx, 1])
        return np.asarray(self.data[start:end], dtype=np.uint8).reshape(h, w)

    def get_by_wafer_id(self, wafer_id: int) -> np.ndarray:
        if self._id_to_pos is None:
            self._id_to_pos = {int(wid): pos for pos, wid in enumerate(self.wafer_ids)}
        return self[self._id_to_pos[int(wafer_id)]]

    @classmethod
    def save(
        cls,
        directory: str | Path,
        wafer_ids: np.ndarray,
        maps: list[np.ndarray],
    ) -> Path:
        """Persist variable-sized 2D uint8 arrays to flat .npy CSR files."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        n = len(maps)
        if len(wafer_ids) != n:
            raise ValueError(f"wafer_ids length ({len(wafer_ids)}) != maps length ({n})")

        shapes = np.empty((n, 2), dtype=np.int16)
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        total_bytes = 0
        for i, arr in enumerate(maps):
            h, w = arr.shape
            shapes[i, 0] = h
            shapes[i, 1] = w
            total_bytes += h * w
            offsets[i + 1] = total_bytes

        flat = np.empty(total_bytes, dtype=np.uint8)
        for i, arr in enumerate(maps):
            start = int(offsets[i])
            end = int(offsets[i + 1])
            flat[start:end] = np.asarray(arr, dtype=np.uint8).ravel()

        np.save(out_dir / "raw_wafer_ids.npy", np.asarray(wafer_ids, dtype=np.int64))
        np.save(out_dir / "raw_shapes.npy", shapes)
        np.save(out_dir / "raw_offsets.npy", offsets)
        np.save(out_dir / "raw_data.npy", flat)
        return out_dir


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return out_path
