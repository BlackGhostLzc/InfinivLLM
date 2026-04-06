"""
CUDA operator implementations backed by resident device arrays.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from src import cuda_backend
from src.tensor import Tensor

CUDA_AVAILABLE = cuda_backend.CUDA_AVAILABLE


def _require_cuda_module():
    return cuda_backend.require_cuda_module()


def _select_device(device: str) -> None:
    cuda_backend.set_device(device)


def _ensure_cuda_tensor(tensor: Tensor, name: str) -> None:
    if not tensor.device.startswith('cuda'):
        raise ValueError(f"{name} must be on a CUDA device")


def _ensure_same_device(reference: Tensor, *others: Tuple[str, Tensor]) -> None:
    for name, tensor in others:
        if tensor.device != reference.device:
            raise ValueError(
                f"Expected {name} to be on {reference.device}, got {tensor.device}"
            )


def cuda_matmul(tensor_a: Tensor, tensor_b: Tensor) -> Tensor:
    """Matrix multiplication on resident CUDA tensors."""
    module = _require_cuda_module()
    _ensure_cuda_tensor(tensor_a, "tensor_a")
    _ensure_cuda_tensor(tensor_b, "tensor_b")
    _ensure_same_device(tensor_a, ("tensor_b", tensor_b))
    _select_device(tensor_a.device)

    if tensor_a.ndim < 2 or tensor_b.ndim != 2:
        raise ValueError("CUDA matmul expects (..., m, k) @ (k, n)")

    leading_shape = tensor_a.shape[:-1]
    a_2d = tensor_a.reshape(-1, tensor_a.shape[-1])
    result = module.matmul(a_2d.data, tensor_b.data)
    output_shape = leading_shape + (tensor_b.shape[1],)
    return Tensor(result, dtype=tensor_a.dtype, device=tensor_a.device).reshape(output_shape)


def cuda_rmsnorm(tensor: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """RMS normalization on resident CUDA tensors."""
    module = _require_cuda_module()
    _ensure_cuda_tensor(tensor, "tensor")
    _ensure_cuda_tensor(weight, "weight")
    _ensure_same_device(tensor, ("weight", weight))
    _select_device(tensor.device)

    if weight.ndim != 1:
        raise ValueError("RMSNorm weight must be 1D")
    if tensor.shape[-1] != weight.shape[0]:
        raise ValueError("Weight dimension must match tensor last dimension")

    hidden_dim = tensor.shape[-1]
    original_shape = tensor.shape
    x = tensor.reshape(1, -1, hidden_dim) if tensor.ndim == 2 else tensor.reshape(-1, tensor.shape[-2], hidden_dim)
    result = module.rmsnorm(x.data, weight.data, float(eps))
    return Tensor(result, dtype=tensor.dtype, device=tensor.device).reshape(original_shape)


def cuda_rope(
    tensor: Tensor,
    position_ids: Tensor,
    dim: Optional[int] = None,
    base: float = 10000.0,
) -> Tensor:
    """Rotary positional embedding on resident CUDA tensors."""
    module = _require_cuda_module()
    _ensure_cuda_tensor(tensor, "tensor")
    _ensure_cuda_tensor(position_ids, "position_ids")
    _ensure_same_device(tensor, ("position_ids", position_ids))
    _select_device(tensor.device)

    if tensor.ndim < 2:
        raise ValueError("CUDA RoPE expects input with shape (..., seq_len, dim)")

    if dim is None:
        dim = tensor.shape[-1]
    if dim != tensor.shape[-1]:
        raise ValueError("CUDA RoPE currently requires dim to match the last dimension")
    if dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be even, got {dim}")

    seq_len = tensor.shape[-2]
    if position_ids.shape[0] != seq_len:
        raise ValueError(
            f"position_ids length {position_ids.shape[0]} does not match seq_len {seq_len}"
        )

    original_shape = tensor.shape
    x = tensor.reshape(-1, seq_len, dim)
    result = module.rope(x.data, position_ids.data, float(base))
    return Tensor(result, dtype=tensor.dtype, device=tensor.device).reshape(original_shape)


def cuda_swiglu(
    tensor: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    bias: Optional[Tensor] = None,
) -> Tensor:
    """SwiGLU activation on resident CUDA tensors."""
    module = _require_cuda_module()
    _ensure_cuda_tensor(tensor, "tensor")
    _ensure_cuda_tensor(gate_weight, "gate_weight")
    _ensure_cuda_tensor(up_weight, "up_weight")
    _ensure_same_device(
        tensor,
        ("gate_weight", gate_weight),
        ("up_weight", up_weight),
    )
    if bias is not None:
        _ensure_cuda_tensor(bias, "bias")
        _ensure_same_device(tensor, ("bias", bias))

    _select_device(tensor.device)

    if gate_weight.ndim != 2 or up_weight.ndim != 2:
        raise ValueError("SwiGLU weights must be 2D")
    if gate_weight.shape != up_weight.shape:
        raise ValueError("gate_weight and up_weight must have identical shapes")
    if tensor.shape[-1] != gate_weight.shape[1]:
        raise ValueError("Input hidden dimension must match weight input dimension")
    if bias is not None and bias.shape != (gate_weight.shape[0],):
        raise ValueError("Bias shape must match the output dimension")

    leading_shape = tensor.shape[:-1]
    x_2d = tensor.reshape(-1, tensor.shape[-1])
    bias_data = None if bias is None else bias.data
    result = module.swiglu(x_2d.data, gate_weight.data, up_weight.data, bias_data)
    output_shape = leading_shape + (gate_weight.shape[0],)
    return Tensor(result, dtype=tensor.dtype, device=tensor.device).reshape(output_shape)


def cuda_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: Optional[float] = None,
    attention_mask: Optional[Tensor] = None,
) -> Tensor:
    """Scaled dot-product attention on resident CUDA tensors."""
    module = _require_cuda_module()
    _ensure_cuda_tensor(query, "query")
    _ensure_cuda_tensor(key, "key")
    _ensure_cuda_tensor(value, "value")
    _ensure_same_device(query, ("key", key), ("value", value))
    if attention_mask is not None:
        _ensure_same_device(query, ("attention_mask", attention_mask))

    _select_device(query.device)

    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("CUDA attention expects query, key, and value to be 3D")

    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        raise ValueError("query, key, and value batch dimensions must match")
    if key.shape[1] != value.shape[1]:
        raise ValueError("key and value sequence lengths must match")
    if query.shape[2] != key.shape[2]:
        raise ValueError("query and key head dimensions must match")

    if scale is None:
        scale = 1.0 / math.sqrt(float(query.shape[-1]))

    scores = Tensor(
        module.matmul_attention(query.data, key.data, float(scale)),
        dtype=query.dtype,
        device=query.device,
    )

    if attention_mask is not None:
        mask = attention_mask
        while mask.ndim > 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        if mask.ndim == 2:
            mask = mask.reshape(1, mask.shape[0], mask.shape[1])
        scores = scores + mask

    weights = Tensor(
        module.softmax(scores.data),
        dtype=query.dtype,
        device=query.device,
    )
    output = module.attention(query.data, key.data, value.data, weights.data)
    return Tensor(output, dtype=query.dtype, device=query.device)


def register_cuda_ops(dispatcher) -> None:
    """Register all CUDA operator implementations with the dispatcher."""
    if not CUDA_AVAILABLE:
        return

    dispatcher.register('matmul', 'cuda', cuda_matmul)
    dispatcher.register('rmsnorm', 'cuda', cuda_rmsnorm)
    dispatcher.register('rope', 'cuda', cuda_rope)
    dispatcher.register('swiglu', 'cuda', cuda_swiglu)
    dispatcher.register('attention', 'cuda', cuda_attention)
