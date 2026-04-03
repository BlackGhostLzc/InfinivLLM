"""
Utility functions for LLM operators.

Includes precomputation helpers for efficient kernel execution.
"""

import numpy as np
from typing import Tuple


class RoPEFrequencyComputer:
    """
    Precomputes and caches RoPE (Rotary Positional Embedding) frequencies.

    This allows efficient reuse across multiple tokens in a sequence.
    """

    def __init__(self, dim: int, base: float = 10000.0):
        """
        Initialize RoPE frequency computer.

        Args:
            dim: Feature dimension (must be even)
            base: Base for frequency computation
        """
        if dim % 2 != 0:
            raise ValueError(f"dim must be even, got {dim}")

        self.dim = dim
        self.base = base
        self._cache = {}

    def compute_freqs(self, seq_len: int) -> np.ndarray:
        """
        Compute RoPE frequencies for a sequence.

        Caches results for repeated calls with same seq_len.

        Args:
            seq_len: Sequence length

        Returns:
            Frequency matrix of shape (seq_len, dim)
        """
        if seq_len not in self._cache:
            # Compute inverse frequencies: inv_freq_i = base^(-2i/d)
            inv_freq = 1.0 / (
                self.base
                ** (np.arange(0, self.dim, 2).astype(np.float32) / self.dim)
            )

            # Position indices
            positions = np.arange(seq_len, dtype=np.float32)

            # Outer product: (seq_len, dim/2)
            freqs = np.outer(positions, inv_freq)

            # Duplicate for full dimension: (seq_len, dim)
            freqs_full = np.concatenate([freqs, freqs], axis=-1)

            self._cache[seq_len] = freqs_full

        return self._cache[seq_len]

    def clear_cache(self):
        """Clear cached frequencies."""
        self._cache.clear()


def compute_attention_mask(
    seq_len: int, dtype: np.dtype = np.float32, causal: bool = True
) -> np.ndarray:
    """
    Compute attention mask for autoregressive generation.

    Args:
        seq_len: Sequence length
        dtype: Data type for mask
        causal: If True, create causal (lower triangular) mask

    Returns:
        Attention mask of shape (1, 1, seq_len, seq_len)
        Values: 0 for attended positions, -inf for masked positions
    """
    if causal:
        # Lower triangular matrix (1s on and below diagonal, 0s above)
        mask = np.tril(np.ones((seq_len, seq_len), dtype=dtype))
        # Convert to attention mask: 0 for attend, -inf for mask
        mask = (1 - mask) * np.finfo(dtype).min
    else:
        # No masking
        mask = np.zeros((seq_len, seq_len), dtype=dtype)

    # Add batch and head dimensions: (1, 1, seq_len, seq_len)
    return mask[np.newaxis, np.newaxis, :, :]


def compute_scaling_factor(dim: int) -> float:
    """
    Compute scaling factor for attention.

    Args:
        dim: Attention head dimension

    Returns:
        Scaling factor (typically 1/sqrt(dim))
    """
    return 1.0 / np.sqrt(float(dim))
