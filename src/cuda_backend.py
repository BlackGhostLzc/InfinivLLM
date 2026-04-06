"""
Low-level CUDA runtime helpers for nanovLLM.

This module owns extension loading and thin helpers around the custom
``nanovllm_cuda`` pybind module so Tensor/model code can work with resident
device arrays without importing operator wrappers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Iterable

import numpy as np


def _load_local_extension():
    repo_root = Path(__file__).resolve().parents[1]
    for candidate in sorted((repo_root / "build").glob("nanovllm_cuda*.so")):
        spec = importlib.util.spec_from_file_location("nanovllm_cuda", candidate)
        if spec is None or spec.loader is None:
            continue

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    raise ImportError("nanovllm_cuda extension not found")


try:
    import nanovllm_cuda  # type: ignore[import-not-found]

    CUDA_AVAILABLE = True
except ImportError:
    try:
        nanovllm_cuda = _load_local_extension()
        CUDA_AVAILABLE = True
    except ImportError:
        nanovllm_cuda = None
        CUDA_AVAILABLE = False


def require_cuda_module():
    if not CUDA_AVAILABLE or nanovllm_cuda is None:
        raise RuntimeError(
            "CUDA bindings not available. Build the custom nanovllm_cuda extension first."
        )
    return nanovllm_cuda


def parse_device_index(device: str) -> int:
    if not device.startswith("cuda"):
        raise ValueError(f"Expected a CUDA device, got '{device}'")

    if ":" not in device:
        return 0

    _, index = device.split(":", maxsplit=1)
    return int(index)


def set_device(device: str) -> None:
    require_cuda_module().set_device(parse_device_index(device))


def synchronize(device: str = "cuda:0") -> None:
    set_device(device)
    require_cuda_module().synchronize()


def is_device_array(obj) -> bool:
    module = require_cuda_module()
    return isinstance(obj, module.DeviceArray)


def _normalize_array_dtype(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.float32 or array.dtype == np.int64:
        return np.ascontiguousarray(array)

    if np.issubdtype(array.dtype, np.integer):
        return np.ascontiguousarray(array, dtype=np.int64)

    return np.ascontiguousarray(array, dtype=np.float32)


def from_numpy(array: np.ndarray, device: str = "cuda:0"):
    set_device(device)
    normalized = _normalize_array_dtype(np.asarray(array))
    return require_cuda_module().from_numpy(normalized, parse_device_index(device))


def to_numpy(array):
    if is_device_array(array):
        return array.to_numpy()
    return np.asarray(array)


def reshape(array, shape):
    return array.reshape(tuple(int(dim) for dim in shape))


def transpose(array, axes):
    return require_cuda_module().transpose(array, list(int(axis) for axis in axes))


def repeat_interleave(array, repeats: int, axis: int = 0):
    return require_cuda_module().repeat_interleave(array, int(repeats), int(axis))


def concatenate(arrays: Iterable, axis: int = 0):
    return require_cuda_module().concatenate(list(arrays), int(axis))


def add(lhs, rhs):
    return require_cuda_module().add(lhs, rhs)


def embedding_lookup(weight, indices):
    return require_cuda_module().embedding_lookup(weight, indices)
