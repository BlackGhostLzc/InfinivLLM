"""
Operator implementations and backend registration for nanovLLM.

CPU implementations serve as the reference path. When the custom CUDA
extension is available, matching CUDA kernels are also registered with the
dispatcher for transparent device-based routing.
"""

import numpy as np
from src.tensor import Tensor
from typing import Tuple
import math


def register_cpu_ops_core(dispatcher) -> None:
    """
    Register enhanced CPU operator implementations with the dispatcher.

    Args:
        dispatcher: Dispatcher instance to register ops with
    """

    def cpu_matmul(tensor_a: Tensor, tensor_b: Tensor) -> Tensor:
        """
        Matrix multiplication on CPU using NumPy.

        Args:
            tensor_a: Left operand tensor
            tensor_b: Right operand tensor

        Returns:
            Result tensor on CPU
        """
        result = np.matmul(tensor_a.data, tensor_b.data)
        return Tensor(result, dtype=tensor_a.dtype, device='cpu')

    dispatcher.register('matmul', 'cpu', cpu_matmul)

    def cpu_rmsnorm(
        tensor: Tensor, weight: Tensor, eps: float = 1e-6
    ) -> Tensor:
        """
        RMS Normalization on CPU (optimized).

        Normalizes across the last dimension, then scales by weight.
        Formula: y = (x / RMS(x)) * weight
        where RMS(x) = sqrt(mean(x^2) + eps)

        Args:
            tensor: Input tensor of shape (..., d)
            weight: Scale weights of shape (d,)
            eps: Small constant for numerical stability

        Returns:
            Normalized tensor of same shape as input
        """
        # Compute RMS across last dimension
        # Keepdims=True preserves dimensions for broadcasting
        rms = np.sqrt(np.mean(tensor.data ** 2, axis=-1, keepdims=True) + eps)
        # Normalize
        normalized = tensor.data / rms
        # Scale by weight
        result = normalized * weight.data
        return Tensor(result, dtype=tensor.dtype, device='cpu')

    dispatcher.register('rmsnorm', 'cpu', cpu_rmsnorm)

    def cpu_rope(
        tensor: Tensor,
        position_ids: Tensor,
        dim: int = None,
        base: float = 10000.0,
    ) -> Tensor:
        """
        Rotary Positional Embedding (RoPE) on CPU.

        Uses the half-split format matching HuggingFace Qwen2/LLaMA:
        features are split into two halves and paired as (x[i], x[i+d/2]).

        Args:
            tensor: Input tensor of shape (..., seq_len, d)
            position_ids: Position indices of shape (seq_len,)
            dim: Feature dimension (if None, use last dimension)
            base: Base for frequency computation (default: 10000)

        Returns:
            Tensor with positional encoding applied, same shape as input
        """
        if dim is None:
            dim = tensor.shape[-1]

        half_dim = dim // 2

        # Precompute frequencies: inv_freq_i = base^(-2i/d) for i in [0, d/2)
        inv_freq = 1.0 / (base ** (np.arange(0, dim, 2).astype(np.float32) / dim))

        # Position-frequency product: (seq_len, d/2)
        positions = position_ids.data.astype(np.float32)
        freqs = np.outer(positions, inv_freq)

        cos_freqs = np.cos(freqs)  # (seq_len, d/2)
        sin_freqs = np.sin(freqs)  # (seq_len, d/2)

        # Split features into two halves (HF half-split format)
        x = tensor.data[..., :dim]
        x1 = x[..., :half_dim]   # (..., seq_len, d/2)
        x2 = x[..., half_dim:]   # (..., seq_len, d/2)

        # Apply rotation: pairs (x[i], x[i+d/2]) with frequency inv_freq[i]
        # new_x1 = x1 * cos - x2 * sin
        # new_x2 = x2 * cos + x1 * sin
        new_x1 = x1 * cos_freqs - x2 * sin_freqs
        new_x2 = x2 * cos_freqs + x1 * sin_freqs

        result = np.concatenate([new_x1, new_x2], axis=-1)

        return Tensor(result, dtype=tensor.dtype, device='cpu')

    dispatcher.register('rope', 'cpu', cpu_rope)

    def cpu_swiglu(
        tensor: Tensor, gate_weight: Tensor, up_weight: Tensor, bias: Tensor = None
    ) -> Tensor:
        """
        SwiGLU activation function: Swish * Gate Linear Unit.

        Used in Qwen2 MLP layers as an alternative to ReLU-based activations.

        Formula:
            gate = linear(x, gate_weight, bias)
            up = linear(x, up_weight)
            output = swish(gate) * up
            where swish(x) = x * sigmoid(x)

        Args:
            tensor: Input tensor of shape (..., in_features)
            gate_weight: Gate linear weight of shape (out_features, in_features)
            up_weight: Up linear weight of shape (out_features, in_features)
            bias: Optional bias of shape (out_features,)

        Returns:
            Activated tensor of shape (..., out_features)
        """
        # Compute gate and up projections
        # MatMul: (..., in) @ (out, in).T = (..., out)
        gate = np.matmul(tensor.data, gate_weight.data.T)
        up = np.matmul(tensor.data, up_weight.data.T)

        if bias is not None:
            gate = gate + bias.data

        # Apply Swish activation: swish(x) = x * sigmoid(x)
        sigmoid_gate = 1.0 / (1.0 + np.exp(-gate))
        gated = gate * sigmoid_gate

        # Multiply by up projection
        result = gated * up

        return Tensor(result, dtype=tensor.dtype, device='cpu')

    dispatcher.register('swiglu', 'cpu', cpu_swiglu)

    def cpu_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        scale: float = None,
        attention_mask: Tensor = None,
    ) -> Tensor:
        """
        Scaled dot-product attention (basic implementation).

        Formula: Attention(Q, K, V) = softmax(Q*K^T / sqrt(d_k)) * V

        Args:
            query: Query tensor of shape (batch, seq_len, d_k)
            key: Key tensor of shape (batch, seq_len, d_k)
            value: Value tensor of shape (batch, seq_len, d_v)
            scale: Scale factor (default: 1/sqrt(d_k))
            attention_mask: Optional mask of shape (batch, 1, seq_len, seq_len) or (1, 1, seq_len, seq_len)

        Returns:
            Attention output of shape (batch, seq_len, d_v)
        """
        if scale is None:
            d_k = query.shape[-1]
            scale = 1.0 / math.sqrt(float(d_k))

        # Q * K^T
        # (batch, seq_len, d_k) @ (batch, d_k, seq_len) = (batch, seq_len, seq_len)
        scores = np.matmul(query.data, np.transpose(key.data, axes=(0, 2, 1)))
        scores = scores * scale

        # Apply attention mask if provided
        if attention_mask is not None:
            # Mask might have shape (1, 1, seq_len, seq_len), squeeze extra batch dims
            mask_data = attention_mask.data
            # Remove batch dimension if it's 1
            while mask_data.ndim > 3 and mask_data.shape[0] == 1:
                mask_data = mask_data[0]
            scores = scores + mask_data

        # Softmax along last dimension
        # Subtract max for numerical stability
        scores_max = np.max(scores, axis=-1, keepdims=True)
        scores_exp = np.exp(scores - scores_max)
        attn_weights = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True)

        # Multiply by V
        output = np.matmul(attn_weights, value.data)

        return Tensor(output, dtype=query.dtype, device='cpu')

    dispatcher.register('attention', 'cpu', cpu_attention)


def register_all_backends(dispatcher) -> None:
    """
    Register all backend implementations with the dispatcher.

    Args:
        dispatcher: Dispatcher instance
    """
    register_cpu_ops_core(dispatcher)

    try:
        from src.operators.cuda_ops import register_cuda_ops
    except ImportError:
        return

    register_cuda_ops(dispatcher)
