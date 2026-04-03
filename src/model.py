"""
Qwen2 Model Architecture Implementation.

This module implements the Qwen2ForCausalLM model using the operators,
memory management, and scheduler infrastructure from Phases 1-4.

Core components:
- Parameter: Learnable weight wrapper
- Qwen2Attention: Multi-head self-attention with RoPE
- Qwen2MLP: Feed-forward network with SwiGLU
- Qwen2RMSNorm: RMS Normalization layer
- Qwen2Block: Transformer block (attention + MLP)
- Qwen2ForCausalLM: Full model architecture
"""

import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
import math

from src.tensor import Tensor
from src.dispatcher import dispatcher
from src.block_manager import BlockSpaceManager, Sequence
from src.utils import RoPEFrequencyComputer, compute_attention_mask, compute_scaling_factor


@dataclass
class Qwen2Config:
    """Configuration for Qwen2ForCausalLM model."""
    vocab_size: int = 151936  # DeepSeek vocabulary size
    hidden_size: int = 1536   # Qwen-1.5B hidden dimension
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2  # Grouped query attention
    intermediate_size: int = 4864  # SwiGLU expanded dimension
    max_position_embeddings: int = 32768
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict] = None
    attention_dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02


class Parameter:
    """
    Learnable parameter wrapper for model weights.

    Encapsulates weight data, shape, and dtype information.
    Provides a clean interface for weight access and updates.
    """

    def __init__(
        self,
        data: np.ndarray,
        name: str = "",
        dtype: np.dtype = np.float32,
        device: str = 'cpu',
    ):
        """
        Initialize a Parameter.

        Args:
            data: NumPy array containing weight values
            name: Parameter name for debugging
            dtype: Data type (typically float32)
            device: Device location ('cpu' or 'cuda:X')
        """
        self.name = name
        self.data = data.astype(dtype) if data.dtype != dtype else data
        self.dtype = dtype
        self.device = device
        self.shape = tuple(data.shape)

    def to_tensor(self) -> Tensor:
        """Convert parameter to Tensor for operations."""
        return Tensor(self.data, dtype=self.dtype, device=self.device)

    def __repr__(self) -> str:
        return f"Parameter({self.name}, shape={self.shape}, dtype={self.dtype.__name__})"


class Qwen2RMSNorm:
    """
    RMS Normalization layer for Qwen2.

    Normalizes input using RMS and applies learned scaling.
    Formula: y = (x / RMS(x)) * weight
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, device: str = 'cpu'):
        """
        Initialize RMSNorm layer.

        Args:
            hidden_size: Dimension to normalize over (last dimension)
            eps: Small epsilon for numerical stability
            device: Device location
        """
        self.hidden_size = hidden_size
        self.eps = eps
        self.device = device

        # Learnable scale parameter (initialized to ones)
        weight_data = np.ones(hidden_size, dtype=np.float32)
        self.weight = Parameter(weight_data, name="ln_weight", device=device)

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply RMS normalization.

        Args:
            x: Input tensor of shape (..., hidden_size)

        Returns:
            Normalized tensor of same shape
        """
        return dispatcher.dispatch('rmsnorm', x, self.weight.to_tensor(), eps=self.eps)


class Qwen2Attention:
    """
    Multi-head self-attention with Rotary Positional Embeddings (RoPE).

    Implements scaled dot-product attention:
    Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V

    Supports:
    - Rotary positional embeddings for position encoding
    - Grouped query attention (GQA) for efficiency
    - Paged KV cache for continuous batching
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int = None,
        rope_theta: float = 10000.0,
        device: str = 'cpu',
    ):
        """
        Initialize attention layer.

        Args:
            hidden_size: Model hidden dimension
            num_attention_heads: Number of attention heads
            num_key_value_heads: Number of KV heads (default: same as query heads)
            rope_theta: Base for RoPE frequency computation
            device: Device location
        """
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.device = device
        self.rope_theta = rope_theta

        # Scaling factor for attention scores
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # Pre-compute RoPE frequencies
        self.rope_computer = RoPEFrequencyComputer(
            dim=self.head_dim,
            base=rope_theta
        )

        # Linear projections
        # Q: (hidden_size) -> (hidden_size)
        self.q_proj = Parameter(
            np.random.randn(hidden_size, hidden_size).astype(np.float32) * 0.02,
            name="q_proj",
            device=device
        )

        # K, V: (hidden_size) -> (num_key_value_heads * head_dim)
        kv_size = self.num_key_value_heads * self.head_dim
        self.k_proj = Parameter(
            np.random.randn(hidden_size, kv_size).astype(np.float32) * 0.02,
            name="k_proj",
            device=device
        )
        self.v_proj = Parameter(
            np.random.randn(hidden_size, kv_size).astype(np.float32) * 0.02,
            name="v_proj",
            device=device
        )

        # Output projection
        self.o_proj = Parameter(
            np.random.randn(hidden_size, hidden_size).astype(np.float32) * 0.02,
            name="o_proj",
            device=device
        )

        # Biases for Q, K, V projections (Qwen2 has biases on qkv but not o_proj)
        self.q_proj_bias = Parameter(
            np.zeros(hidden_size, dtype=np.float32),
            name="q_proj_bias",
            device=device
        )
        self.k_proj_bias = Parameter(
            np.zeros(kv_size, dtype=np.float32),
            name="k_proj_bias",
            device=device
        )
        self.v_proj_bias = Parameter(
            np.zeros(kv_size, dtype=np.float32),
            name="v_proj_bias",
            device=device
        )

    def _reshape_for_heads(self, tensor: Tensor, num_heads: int) -> Tensor:
        """
        Reshape tensor from (..., seq_len, d) to (..., seq_len, num_heads, head_dim).

        Args:
            tensor: Input tensor
            num_heads: Number of attention heads

        Returns:
            Reshaped tensor
        """
        *batch_shape, seq_len, hidden = tensor.shape
        head_dim = hidden // num_heads

        # Reshape: (..., seq_len, hidden) -> (..., seq_len, num_heads, head_dim)
        new_shape = tuple(batch_shape) + (seq_len, num_heads, head_dim)
        reshaped = Tensor(
            tensor.data.reshape(new_shape),
            dtype=tensor.dtype,
            device=tensor.device
        )
        return reshaped

    def _apply_rope(
        self,
        tensor: Tensor,
        position_ids: Tensor,
        num_heads: int,
    ) -> Tensor:
        """
        Apply Rotary Positional Embeddings to query/key tensors per-head.

        RoPE must be applied with dim=head_dim (not the full concatenated hidden dim),
        so we reshape to isolate each head before applying.

        Args:
            tensor: Q or K tensor of shape (batch, seq_len, num_heads * head_dim)
            position_ids: Position indices of shape (seq_len,)
            num_heads: Number of heads in this tensor (num_attention_heads for Q,
                       num_key_value_heads for K)

        Returns:
            Tensor with RoPE applied, same shape as input
        """
        batch, seq_len, hidden = tensor.shape
        head_dim = hidden // num_heads

        # Reshape to per-head: (batch, seq, num_heads, head_dim)
        # -> (batch * num_heads, seq, head_dim)
        reshaped = tensor.data.reshape(batch, seq_len, num_heads, head_dim)
        reshaped = reshaped.transpose(0, 2, 1, 3).reshape(batch * num_heads, seq_len, head_dim)

        tensor_reshaped = Tensor(reshaped, dtype=tensor.dtype, device=tensor.device)
        roped = dispatcher.dispatch('rope', tensor_reshaped, position_ids, dim=head_dim)

        # Reshape back to (batch, seq, num_heads * head_dim)
        result = roped.data.reshape(batch, num_heads, seq_len, head_dim)
        result = result.transpose(0, 2, 1, 3).reshape(batch, seq_len, hidden)
        return Tensor(result, dtype=tensor.dtype, device=tensor.device)

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass for multi-head attention.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_size)
            position_ids: Position indices of shape (seq_len,)
            attention_mask: Optional causal mask of shape (1, 1, seq_len, seq_len)
            kv_cache: Optional (k_cache, v_cache) tuple for incremental decoding

        Returns:
            Tuple of (attention_output, (new_k_cache, new_v_cache))
            - attention_output: Shape (batch, seq_len, hidden_size)
            - new_k_cache, new_v_cache: Updated KV caches
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Project to Q, K, V
        # (batch, seq_len, hidden) @ (hidden, hidden) = (batch, seq_len, hidden)
        q = dispatcher.dispatch('matmul', hidden_states, self.q_proj.to_tensor())
        q = Tensor(q.data + self.q_proj_bias.data, dtype=q.dtype, device=q.device)

        # (batch, seq_len, hidden) @ (hidden, kv_size) = (batch, seq_len, kv_size)
        kv_size = self.num_key_value_heads * self.head_dim
        k = dispatcher.dispatch('matmul', hidden_states, self.k_proj.to_tensor())
        k = Tensor(k.data + self.k_proj_bias.data, dtype=k.dtype, device=k.device)
        v = dispatcher.dispatch('matmul', hidden_states, self.v_proj.to_tensor())
        v = Tensor(v.data + self.v_proj_bias.data, dtype=v.dtype, device=v.device)

        # Apply RoPE to Q and K (per-head, with dim=head_dim)
        q = self._apply_rope(q, position_ids, self.num_attention_heads)
        k = self._apply_rope(k, position_ids, self.num_key_value_heads)

        # Handle KV cache for incremental decoding
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            # Concatenate with cached KV
            k = Tensor(
                np.concatenate([k_cache.data, k.data], axis=1),
                dtype=k.dtype,
                device=k.device
            )
            v = Tensor(
                np.concatenate([v_cache.data, v.data], axis=1),
                dtype=v.dtype,
                device=v.device
            )

        # Reshape Q, K, V for multi-head attention
        # (batch, seq_len, hidden) -> (batch, seq_len, num_heads, head_dim)
        q_shape = q.data.reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim)
        k_shape = k.data.reshape(batch_size, -1, self.num_key_value_heads, self.head_dim)
        v_shape = v.data.reshape(batch_size, -1, self.num_key_value_heads, self.head_dim)

        # For multi-head attention, reshape into (batch * num_heads, seq_len, head_dim)
        # This allows us to use the 3D attention operator
        batch_size_expanded = batch_size * self.num_attention_heads
        k_len = k_shape.shape[1]

        q_mh = q_shape.transpose(0, 2, 1, 3).reshape(batch_size_expanded, seq_len, self.head_dim)

        # For K and V, reshape by key-value heads
        k_mh_base = k_shape.transpose(0, 2, 1, 3).reshape(
            batch_size * self.num_key_value_heads, k_len, self.head_dim
        )
        v_mh_base = v_shape.transpose(0, 2, 1, 3).reshape(
            batch_size * self.num_key_value_heads, k_len, self.head_dim
        )

        # Handle grouped query attention: repeat K/V if needed
        if self.num_key_value_heads < self.num_attention_heads:
            # Repeat K and V to match number of query heads
            repeat_factor = self.num_attention_heads // self.num_key_value_heads
            k_mh = np.repeat(k_mh_base, repeat_factor, axis=0)
            v_mh = np.repeat(v_mh_base, repeat_factor, axis=0)
        else:
            k_mh = k_mh_base
            v_mh = v_mh_base

        # Wrap in tensors for dispatcher
        q_mh_tensor = Tensor(q_mh, dtype=q.dtype, device=q.device)
        k_mh_tensor = Tensor(k_mh, dtype=k.dtype, device=k.device)
        v_mh_tensor = Tensor(v_mh, dtype=v.dtype, device=v.device)

        # Compute attention
        attn_output_mh = dispatcher.dispatch(
            'attention',
            q_mh_tensor,
            k_mh_tensor,
            v_mh_tensor,
            scale=self.scale,
            attention_mask=attention_mask,
        )

        # Reshape back to (batch, seq_len, num_heads, head_dim) then flatten to (batch, seq_len, hidden_size)
        attn_shape = attn_output_mh.data.reshape(
            batch_size, self.num_attention_heads, seq_len, self.head_dim
        ).transpose(0, 2, 1, 3)  # (batch, seq_len, num_heads, head_dim)

        # Flatten back to 3D: (batch, seq_len, hidden_size)
        attn_flattened = attn_shape.reshape(batch_size, seq_len, -1)
        attn_tensor = Tensor(attn_flattened, dtype=attn_output_mh.dtype, device=attn_output_mh.device)

        # Output projection: (batch, seq_len, hidden_size) @ (hidden_size, hidden_size)
        output = dispatcher.dispatch('matmul', attn_tensor, self.o_proj.to_tensor())

        # Return output and updated KV cache
        new_kv_cache = (k, v)
        return output, new_kv_cache


class Qwen2MLP:
    """
    Feed-Forward Network layer with SwiGLU activation.

    Implements: FFN(x) = (SwiGLU(x, W_gate, W_up)) @ W_down

    Where SwiGLU(x, W_gate, W_up) = (x @ W_gate) * swish((x @ W_gate)) * (x @ W_up)
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        device: str = 'cpu',
    ):
        """
        Initialize MLP layer.

        Args:
            hidden_size: Input/output dimension
            intermediate_size: Intermediate dimension after expansion
            device: Device location
        """
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.device = device

        # SwiGLU projections
        # gate_proj and up_proj expand: (hidden_size) -> (intermediate_size)
        # Shape: (intermediate_size, hidden_size) for swiglu operator compatibility
        self.gate_proj = Parameter(
            np.random.randn(intermediate_size, hidden_size).astype(np.float32) * 0.02,
            name="gate_proj",
            device=device
        )
        self.up_proj = Parameter(
            np.random.randn(intermediate_size, hidden_size).astype(np.float32) * 0.02,
            name="up_proj",
            device=device
        )

        # Output projection: (intermediate_size) -> (hidden_size)
        # Shape: (intermediate_size, hidden_size) for matmul compatibility
        self.down_proj = Parameter(
            np.random.randn(intermediate_size, hidden_size).astype(np.float32) * 0.02,
            name="down_proj",
            device=device
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """
        Forward pass for MLP.

        Args:
            hidden_states: Input tensor of shape (..., hidden_size)

        Returns:
            Output tensor of shape (..., hidden_size)
        """
        # SwiGLU activation: swish(gate) * up
        # Uses the swiglu operator from Phase 2
        activated = dispatcher.dispatch(
            'swiglu',
            hidden_states,
            self.gate_proj.to_tensor(),
            self.up_proj.to_tensor(),
        )

        # Output projection: (..., intermediate_size) @ (intermediate_size, hidden_size)
        output = dispatcher.dispatch('matmul', activated, self.down_proj.to_tensor())

        return output


class Qwen2Block:
    """
    Transformer block combining attention and feed-forward network.

    Architecture:
    x -> LayerNorm -> Attention -> Residual Add -> x
    x -> LayerNorm -> MLP -> Residual Add -> x
    """

    def __init__(
        self,
        config: Qwen2Config,
        device: str = 'cpu',
    ):
        """
        Initialize transformer block.

        Args:
            config: Qwen2Config instance
            device: Device location
        """
        self.hidden_size = config.hidden_size
        self.device = device

        # Pre-normalization layers
        self.input_layernorm = Qwen2RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            device=device
        )
        self.post_attention_layernorm = Qwen2RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            device=device
        )

        # Attention and MLP
        self.self_attn = Qwen2Attention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            rope_theta=config.rope_theta,
            device=device,
        )
        self.mlp = Qwen2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            device=device,
        )

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass for transformer block.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_size)
            position_ids: Position indices
            attention_mask: Optional causal mask
            kv_cache: Optional cached KV values

        Returns:
            Tuple of (output, (new_k_cache, new_v_cache))
        """
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm.forward(hidden_states)
        attn_output, new_kv_cache = self.self_attn.forward(
            hidden_states,
            position_ids,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )
        hidden_states = Tensor(
            residual.data + attn_output.data,
            dtype=residual.dtype,
            device=residual.device
        )

        # Feed-forward with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm.forward(hidden_states)
        mlp_output = self.mlp.forward(hidden_states)
        hidden_states = Tensor(
            residual.data + mlp_output.data,
            dtype=residual.dtype,
            device=residual.device
        )

        return hidden_states, new_kv_cache


class Qwen2ForCausalLM:
    """
    Qwen2 Causal Language Model for token generation.

    Architecture:
    - Token embedding
    - Position embedding (via RoPE in attention layers)
    - Stack of transformer blocks
    - Language modeling head (projection to vocab)

    Supports continuous batching with paged KV cache.
    """

    def __init__(
        self,
        config: Qwen2Config,
        device: str = 'cpu',
        block_manager: Optional[BlockSpaceManager] = None,
    ):
        """
        Initialize Qwen2 model.

        Args:
            config: Qwen2Config instance
            device: Device location
            block_manager: Optional BlockSpaceManager for KV cache
        """
        self.config = config
        self.device = device
        self.block_manager = block_manager

        # Embeddings
        self.embed_tokens = Parameter(
            np.random.randn(config.vocab_size, config.hidden_size).astype(np.float32) * 0.02,
            name="embed_tokens",
            device=device
        )

        # Transformer blocks
        self.layers = [
            Qwen2Block(config, device=device)
            for _ in range(config.num_hidden_layers)
        ]

        # Final normalization
        self.norm = Qwen2RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            device=device
        )

        # Language modeling head
        self.lm_head = Parameter(
            np.random.randn(config.hidden_size, config.vocab_size).astype(np.float32) * 0.02,
            name="lm_head",
            device=device
        )

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[List[Tuple[Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, List[Tuple[Tensor, Tensor]]]:
        """
        Forward pass through the model.

        Args:
            input_ids: Token indices of shape (batch, seq_len)
            position_ids: Position indices of shape (seq_len,). If None, defaults to [0, 1, ..., seq_len-1]
            attention_mask: Optional causal mask of shape (1, 1, seq_len, seq_len)
            kv_cache: Optional list of cached KV pairs from previous steps

        Returns:
            Tuple of (logits, new_kv_cache)
            - logits: Shape (batch, seq_len, vocab_size)
            - new_kv_cache: List of updated KV caches for each layer
        """
        batch_size, seq_len = input_ids.shape

        # Default position IDs if not provided
        if position_ids is None:
            position_ids = Tensor(
                np.arange(seq_len, dtype=np.int64),
                device=self.device
            )

        # Token embedding lookup (index into embedding table)
        # input_ids: (batch, seq_len) -> hidden_states: (batch, seq_len, hidden_size)
        token_indices = input_ids.data.astype(np.int64)  # Ensure indices are int64
        hidden_states_data = self.embed_tokens.data[token_indices]  # Index lookup
        hidden_states = Tensor(hidden_states_data, dtype=self.embed_tokens.dtype, device=self.device)

        # Compute causal attention mask for autoregressive generation
        if attention_mask is None and seq_len > 1:
            attention_mask = Tensor(
                compute_attention_mask(seq_len),
                device=self.device
            )

        # Pass through transformer blocks
        new_kv_cache = []
        for i, layer in enumerate(self.layers):
            layer_kv_cache = kv_cache[i] if kv_cache is not None else None
            hidden_states, layer_new_kv = layer.forward(
                hidden_states,
                position_ids,
                attention_mask=attention_mask,
                kv_cache=layer_kv_cache,
            )
            new_kv_cache.append(layer_new_kv)

        # Final normalization
        hidden_states = self.norm.forward(hidden_states)

        # Language modeling head: (batch, seq_len, hidden_size) @ (hidden_size, vocab_size)
        logits = dispatcher.dispatch('matmul', hidden_states, self.lm_head.to_tensor())

        return logits, new_kv_cache

    def get_num_parameters(self) -> int:
        """
        Calculate total number of parameters in the model.

        Returns:
            Total parameter count
        """
        total = 0

        # Embedding parameters
        total += np.prod(self.embed_tokens.shape)

        # Attention and MLP parameters
        for layer in self.layers:
            # Attention
            total += np.prod(layer.self_attn.q_proj.shape)
            total += np.prod(layer.self_attn.k_proj.shape)
            total += np.prod(layer.self_attn.v_proj.shape)
            total += np.prod(layer.self_attn.o_proj.shape)
            total += np.prod(layer.self_attn.q_proj_bias.shape)
            total += np.prod(layer.self_attn.k_proj_bias.shape)
            total += np.prod(layer.self_attn.v_proj_bias.shape)

            # MLP
            total += np.prod(layer.mlp.gate_proj.shape)
            total += np.prod(layer.mlp.up_proj.shape)
            total += np.prod(layer.mlp.down_proj.shape)

            # Layer norms (just scale parameters)
            total += np.prod(layer.input_layernorm.weight.shape)
            total += np.prod(layer.post_attention_layernorm.weight.shape)

        # Final norm and LM head
        total += np.prod(self.norm.weight.shape)
        total += np.prod(self.lm_head.shape)

        return total

    def to_device(self, device: str) -> 'Qwen2ForCausalLM':
        """
        Move model to a different device.

        Args:
            device: Target device ('cpu' or 'cuda:X')

        Returns:
            Self (for chaining)
        """
        # Update device for all parameters
        self.embed_tokens.device = device
        self.embed_tokens.data = self.embed_tokens.to_tensor().to(device).data

        for layer in self.layers:
            layer.self_attn.device = device
            layer.mlp.device = device
            layer.input_layernorm.device = device
            layer.post_attention_layernorm.device = device

            # Update attention parameters
            layer.self_attn.q_proj.device = device
            layer.self_attn.k_proj.device = device
            layer.self_attn.v_proj.device = device
            layer.self_attn.o_proj.device = device
            layer.self_attn.q_proj_bias.device = device
            layer.self_attn.k_proj_bias.device = device
            layer.self_attn.v_proj_bias.device = device

            # Update MLP parameters
            layer.mlp.gate_proj.device = device
            layer.mlp.up_proj.device = device
            layer.mlp.down_proj.device = device

            # Update norm parameters
            layer.input_layernorm.weight.device = device
            layer.post_attention_layernorm.weight.device = device

        self.norm.device = device
        self.norm.weight.device = device
        self.lm_head.device = device
        self.device = device

        return self

    def __repr__(self) -> str:
        """Model summary string."""
        num_params = self.get_num_parameters()
        return (
            f"Qwen2ForCausalLM(\n"
            f"  vocab_size={self.config.vocab_size},\n"
            f"  hidden_size={self.config.hidden_size},\n"
            f"  num_hidden_layers={self.config.num_hidden_layers},\n"
            f"  num_attention_heads={self.config.num_attention_heads},\n"
            f"  num_parameters={num_params:,}\n"
            f")"
        )
