"""
Core Tensor abstraction for nanovLLM.

The Tensor class encapsulates data, shape, dtype, and device information across
CPU NumPy arrays and the custom CUDA ``DeviceArray`` objects.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

import numpy as np

from src import cuda_backend


class Tensor:
    """
    A custom Tensor class that manages data and metadata across devices.

    Attributes:
        data: NumPy array on CPU or DeviceArray on CUDA
        shape: tuple of dimensions
        dtype: NumPy dtype
        device: 'cpu' or 'cuda:X' where X is the device index
    """

    def __init__(
        self,
        data: Union[np.ndarray, list, object],
        dtype: Optional[np.dtype] = None,
        device: str = 'cpu',
    ):
        """
        Initialize a Tensor.

        Args:
            data: NumPy array, list, or CUDA DeviceArray to wrap
            dtype: desired data type. If None, preserve array dtype when possible
            device: 'cpu' or 'cuda:0', 'cuda:1', etc.
        """
        if isinstance(data, list):
            data = np.array(data)

        if cuda_backend.CUDA_AVAILABLE and cuda_backend.is_device_array(data):
            if not device.startswith('cuda'):
                raise ValueError("DeviceArray data must use a CUDA device")

            inferred_dtype = np.dtype(data.dtype)
            if dtype is not None and np.dtype(dtype) != inferred_dtype:
                raise ValueError(
                    "CUDA DeviceArray dtype conversion must happen before Tensor construction"
                )

            self.data = data
            self.dtype = inferred_dtype
            self.shape = tuple(int(dim) for dim in data.shape)
            self.device = device
            return

        array = np.asarray(data)
        if dtype is None:
            dtype = array.dtype

        dtype = np.dtype(dtype)
        if array.dtype != dtype:
            array = array.astype(dtype)

        if device.startswith('cuda'):
            if not cuda_backend.CUDA_AVAILABLE:
                raise RuntimeError(
                    "CUDA bindings not available. Build the custom nanovllm_cuda extension first."
                )
            self.data = cuda_backend.from_numpy(array, device=device)
            self.dtype = np.dtype(self.data.dtype)
            self.shape = tuple(int(dim) for dim in self.data.shape)
        elif device == 'cpu':
            self.data = np.ascontiguousarray(array)
            self.dtype = dtype
            self.shape = tuple(array.shape)
        else:
            raise ValueError(f"Unsupported device '{device}'")
        self.device = device

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    def numpy(self) -> np.ndarray:
        """Materialize tensor data on CPU as a NumPy array."""
        if self.device.startswith('cuda'):
            return cuda_backend.to_numpy(self.data)
        return np.asarray(self.data)

    def to(self, device: str) -> 'Tensor':
        """
        Move tensor to a different device (CPU ↔ GPU).

        Args:
            device: target device ('cpu' or 'cuda:X')

        Returns:
            Tensor on the target device
        """
        if device == self.device:
            return self

        if device != 'cpu' and not device.startswith('cuda'):
            raise ValueError(f"Unsupported device '{device}'")

        if device.startswith('cuda') and self.device == 'cpu':
            return Tensor(self.data, dtype=self.dtype, device=device)

        if device == 'cpu' and self.device.startswith('cuda'):
            return Tensor(cuda_backend.to_numpy(self.data), dtype=self.dtype, device='cpu')

        # CUDA -> CUDA device change
        return Tensor(cuda_backend.to_numpy(self.data), dtype=self.dtype, device=device)

    def astype(self, dtype: np.dtype) -> 'Tensor':
        """Cast tensor to a different dtype."""
        dtype = np.dtype(dtype)
        if dtype == self.dtype:
            return self

        return Tensor(self.numpy().astype(dtype), dtype=dtype, device=self.device)

    def clone(self) -> 'Tensor':
        """Create a deep copy of this tensor."""
        if self.device.startswith('cuda'):
            return Tensor(self.numpy().copy(), dtype=self.dtype, device=self.device)
        return Tensor(
            data=self.data.copy(),
            dtype=self.dtype,
            device=self.device,
        )

    def reshape(self, *shape) -> 'Tensor':
        """Return a tensor view with a new shape."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])

        new_shape = tuple(int(dim) for dim in shape)
        if self.device.startswith('cuda'):
            reshaped = cuda_backend.reshape(self.data, new_shape)
            return Tensor(reshaped, dtype=self.dtype, device=self.device)

        return Tensor(
            np.asarray(self.data).reshape(new_shape),
            dtype=self.dtype,
            device=self.device,
        )

    def transpose(self, axes: Sequence[int]) -> 'Tensor':
        """Transpose tensor dimensions."""
        axes = tuple(int(axis) for axis in axes)
        if self.device.startswith('cuda'):
            transposed = cuda_backend.transpose(self.data, axes)
            return Tensor(transposed, dtype=self.dtype, device=self.device)

        return Tensor(
            np.transpose(np.asarray(self.data), axes=axes),
            dtype=self.dtype,
            device=self.device,
        )

    def squeeze(self, axis: Optional[int] = None) -> 'Tensor':
        """Remove dimensions of size 1."""
        if axis is None:
            new_shape = tuple(dim for dim in self.shape if dim != 1)
            if not new_shape:
                new_shape = ()
        else:
            axis = int(axis)
            if self.shape[axis] != 1:
                raise ValueError(f"Cannot squeeze axis {axis} with size {self.shape[axis]}")
            new_shape = self.shape[:axis] + self.shape[axis + 1:]

        return self.reshape(new_shape)

    def repeat_interleave(self, repeats: int, axis: int = 0) -> 'Tensor':
        """Repeat tensor slices along one axis."""
        if self.device.startswith('cuda'):
            repeated = cuda_backend.repeat_interleave(self.data, repeats, axis=axis)
            return Tensor(repeated, dtype=self.dtype, device=self.device)

        return Tensor(
            np.repeat(np.asarray(self.data), repeats, axis=axis),
            dtype=self.dtype,
            device=self.device,
        )

    def __add__(self, other: 'Tensor') -> 'Tensor':
        """Elementwise add with limited broadcasting."""
        if not isinstance(other, Tensor):
            return NotImplemented

        if self.device != other.device:
            raise ValueError(
                f"Cannot add tensors on different devices: {self.device} vs {other.device}"
            )

        if self.device.startswith('cuda'):
            result = cuda_backend.add(self.data, other.data)
            return Tensor(result, dtype=self.dtype, device=self.device)

        return Tensor(
            np.asarray(self.data) + np.asarray(other.data),
            dtype=self.dtype,
            device=self.device,
        )

    @classmethod
    def concat(cls, tensors: Iterable['Tensor'], axis: int = 0) -> 'Tensor':
        """Concatenate tensors along one axis."""
        tensors = list(tensors)
        if not tensors:
            raise ValueError("Tensor.concat requires at least one tensor")

        device = tensors[0].device
        dtype = tensors[0].dtype
        for tensor in tensors:
            if tensor.device != device:
                raise ValueError("All tensors must be on the same device")
            if tensor.dtype != dtype:
                raise ValueError("All tensors must have the same dtype")

        if device.startswith('cuda'):
            result = cuda_backend.concatenate([tensor.data for tensor in tensors], axis=axis)
            return cls(result, dtype=dtype, device=device)

        return cls(
            np.concatenate([np.asarray(tensor.data) for tensor in tensors], axis=axis),
            dtype=dtype,
            device=device,
        )

    @classmethod
    def embedding_lookup(cls, weight: 'Tensor', indices: 'Tensor') -> 'Tensor':
        """Gather embedding rows by token indices."""
        if weight.device != indices.device:
            raise ValueError(
                f"Embedding lookup requires matching devices, got {weight.device} and {indices.device}"
            )

        if weight.device.startswith('cuda'):
            result = cuda_backend.embedding_lookup(weight.data, indices.data)
            return cls(result, dtype=weight.dtype, device=weight.device)

        gathered = np.asarray(weight.data)[np.asarray(indices.data, dtype=np.int64)]
        return cls(gathered, dtype=weight.dtype, device=weight.device)

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self.shape}, dtype={self.dtype.name}, "
            f"device={self.device})"
        )

    def __str__(self) -> str:
        return f"{self.__repr__()}\n{self.numpy()}"
