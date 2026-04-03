"""
CUDA Operator Implementations for nanovLLM.

This module provides GPU implementations of core operators and integrates
them with the dispatcher system for seamless CPU/GPU switching.

CUDA kernels are exposed via pybind11 bindings (nanovllm_cuda module).
"""

import numpy as np
from src.tensor import Tensor
from src.utils import RoPEFrequencyComputer

# Try to import CUDA bindings
try:
    import nanovllm_cuda
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False
    print("⚠️  CUDA bindings not available. Install via:")
    print("   python setup.py build_ext --inplace")


def cuda_matmul(tensor_a: Tensor, tensor_b: Tensor) -> Tensor:
    """
    Matrix multiplication on GPU using CUDA.

    Args:
        tensor_a: Left operand tensor on GPU
        tensor_b: Right operand tensor on GPU

    Returns:
        Result tensor on GPU
    """
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA bindings not available")

    if tensor_a.device != 'cuda:0' or tensor_b.device != 'cuda:0':
        raise ValueError("Both tensors must be on CUDA device")

    # Call CUDA kernel
    result_data = nanovllm_cuda.matmul(tensor_a.data, tensor_b.data)

    return Tensor(result_data, dtype=tensor_a.dtype, device='cuda:0')


def cuda_rmsnorm(
    tensor: Tensor, weight: Tensor, eps: float = 1e-6
) -> Tensor:
    """
    RMS Normalization on GPU using CUDA.

    Args:
        tensor: Input tensor on GPU of shape (..., d)
        weight: Scale weights on GPU of shape (d,)
        eps: Small constant for numerical stability

    Returns:
        Normalized tensor on GPU
    """
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA bindings not available")

    if tensor.device != 'cuda:0' or weight.device != 'cuda:0':
        raise ValueError("Both tensors must be on CUDA device")

    # Ensure correct shapes
    if tensor.shape[-1] != weight.shape[0]:
        raise ValueError("Weight dimension must match tensor last dimension")

    # Handle different input shapes
    x = tensor.data
    if x.ndim == 2:
        # (seq_len, hidden) -> reshape to (1, seq_len, hidden)
        x = x[np.newaxis, :, :]
        squeeze_output = True
    elif x.ndim == 3:
        # (batch, seq_len, hidden)
        squeeze_output = False
    else:
        raise ValueError("Input must be 2D or 3D")

    # Call CUDA kernel
    result_data = nanovllm_cuda.rmsnorm(x, weight.data, eps)

    if squeeze_output and result_data.ndim == 3:
        result_data = result_data[0]

    return Tensor(result_data, dtype=tensor.dtype, device='cuda:0')


def cuda_rope(
    tensor: Tensor,
    position_ids: Tensor,
    dim: int = None,
    base: float = 10000.0,
) -> Tensor:
    """
    Rotary Positional Embedding on GPU using CUDA.

    Args:
        tensor: Input tensor on GPU of shape (..., seq_len, d)
        position_ids: Position indices on GPU of shape (seq_len,)
        dim: Feature dimension (if None, use last dimension)
        base: Base for frequency computation

    Returns:
        Tensor with positional encoding applied on GPU
    """
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA bindings not available")

    if dim is None:
        dim = tensor.shape[-1]

    # Compute frequencies using CPU helper
    freq_computer = RoPEFrequencyComputer(dim=dim, base=base)
    seq_len = int(position_ids.shape[0])

    # Get CPU frequencies
    freqs = freq_computer.compute_freqs(seq_len)  # (seq_len, dim/2)

    # Precompute cos and sin
    cos_freqs = np.cos(freqs).astype(np.float32)
    sin_freqs = np.sin(freqs).astype(np.float32)

    # Convert to GPU tensors
    cos_tensor = Tensor(cos_freqs, device='cuda:0')
    sin_tensor = Tensor(sin_freqs, device='cuda:0')

    # Reshape input if needed
    x = tensor.data
    if x.ndim == 2:
        # (seq_len, hidden) -> (1, seq_len, hidden)
        x = x[np.newaxis, :, :]
        squeeze_output = True
    elif x.ndim == 3:
        squeeze_output = False
    else:
        raise ValueError("Input must be 2D or 3D")

    # Call CUDA kernel
    result_data = nanovllm_cuda.rope(x, cos_tensor.data, sin_tensor.data)

    if squeeze_output and result_data.ndim == 3:
        result_data = result_data[0]

    return Tensor(result_data, dtype=tensor.dtype, device='cuda:0')


def cuda_swiglu(
    tensor: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    bias: Tensor = None,
) -> Tensor:
    """
    SwiGLU activation on GPU using CUDA.

    Args:
        tensor: Input tensor on GPU
        gate_weight: Gate linear weight on GPU
        up_weight: Up linear weight on GPU
        bias: Optional bias on GPU

    Returns:
        Activated tensor on GPU
    """
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA bindings not available")

    if tensor.device != 'cuda:0':
        raise ValueError("Input tensor must be on CUDA device")

    # Call CUDA kernel
    bias_data = bias.data if bias is not None else None
    result_data = nanovllm_cuda.swiglu(
        tensor.data, gate_weight.data, up_weight.data, bias_data
    )

    return Tensor(result_data, dtype=tensor.dtype, device='cuda:0')


def cuda_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: float = None,
    attention_mask: Tensor = None,
) -> Tensor:
    """
    Scaled dot-product attention on GPU using CUDA.

    Args:
        query: Query tensor on GPU of shape (batch, seq_len, d_k)
        key: Key tensor on GPU of shape (batch, kv_len, d_k)
        value: Value tensor on GPU of shape (batch, kv_len, d_v)
        scale: Attention scale factor
        attention_mask: Optional causal mask

    Returns:
        Attention output on GPU
    """
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA bindings not available")

    if query.device != 'cuda:0':
        raise ValueError("Query tensor must be on CUDA device")

    if scale is None:
        d_k = query.shape[-1]
        scale = 1.0 / np.sqrt(float(d_k))

    # For now, this is a placeholder
    # Full CUDA attention implementation would involve:
    # 1. Compute QK^T (matmul_attention_cuda)
    # 2. Apply scale and mask
    # 3. Apply softmax
    # 4. Multiply by V

    raise NotImplementedError(
        "Full CUDA attention is complex. Use CPU implementation or "
        "implement custom CUDA kernel for your specific use case."
    )


def register_cuda_ops(dispatcher) -> None:
    """
    Register all CUDA operator implementations with the dispatcher.

    Args:
        dispatcher: Dispatcher instance
    """
    if not CUDA_AVAILABLE:
        print("⚠️  CUDA operations not available. Skipping registration.")
        return

    dispatcher.register('matmul', 'cuda', cuda_matmul)
    dispatcher.register('rmsnorm', 'cuda', cuda_rmsnorm)
    dispatcher.register('rope', 'cuda', cuda_rope)
    dispatcher.register('swiglu', 'cuda', cuda_swiglu)
    # Note: attention not fully implemented yet
    # dispatcher.register('attention', 'cuda', cuda_attention)
