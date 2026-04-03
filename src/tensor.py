"""
Core Tensor abstraction for nanovLLM.

The Tensor class encapsulates data, shape, dtype, and device information,
providing a unified interface for CPU and GPU operations.
"""

import numpy as np
from typing import Union, List, Tuple, Optional
import copy


class Tensor:
    """
    A custom Tensor class that manages data and metadata across devices.

    Attributes:
        data: numpy array (CPU) or GPU memory buffer
        shape: tuple of dimensions
        dtype: data type (e.g., np.float32)
        device: 'cpu' or 'cuda:X' where X is the device index
    """

    def __init__(
        self,
        data: Union[np.ndarray, list],
        dtype: Optional[np.dtype] = None,
        device: str = 'cpu',
    ):
        """
        Initialize a Tensor.

        Args:
            data: numpy array or list to wrap
            dtype: desired data type. If None, defaults to float32
            device: 'cpu' or 'cuda:0', 'cuda:1', etc.
        """
        # Convert list to numpy array if needed
        if isinstance(data, list):
            data = np.array(data)

        # Set default dtype
        if dtype is None:
            dtype = np.float32

        # Cast to desired dtype if needed
        if data.dtype != dtype:
            data = data.astype(dtype)

        self.data = data
        self.dtype = dtype
        self.shape = tuple(data.shape)
        self.device = device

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

        if device.startswith('cuda'):
            raise NotImplementedError(
                "CUDA transfers will be implemented in Phase 2 with custom kernels"
            )

        if self.device.startswith('cuda') and device == 'cpu':
            raise NotImplementedError(
                "CUDA to CPU transfer will be implemented in Phase 2"
            )

        return self

    def clone(self) -> 'Tensor':
        """Create a deep copy of this tensor."""
        return Tensor(
            data=self.data.copy(),
            dtype=self.dtype,
            device=self.device,
        )

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self.shape}, dtype={self.dtype.__name__}, "
            f"device={self.device})"
        )

    def __str__(self) -> str:
        return f"{self.__repr__()}\n{self.data}"
