"""
Paged Attention operator for efficient KV cache memory management.

PagedAttention allows attention to work with block-allocated KV cache,
enabling continuous batching with memory sharing across sequences.
"""

import numpy as np
import math
from src.tensor import Tensor
from src.block_manager import BlockSpaceManager


def cpu_paged_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_manager: BlockSpaceManager,
    seq_id: int,
    scale: float = None,
    attention_mask: Tensor = None,
) -> Tensor:
    """
    Scaled dot-product attention with paged KV cache.

    In a real implementation, this would:
    1. Traverse block allocation for the sequence
    2. Gather KV from physical blocks (non-contiguous memory)
    3. Compute attention scores
    4. Apply attention weights

    For now, this is a reference implementation that assumes
    KV cache is already gathered.

    Args:
        query: Query tensor of shape (batch, seq_len, d_k)
        key_cache: Complete key cache of shape (batch, total_tokens, d_k)
        value_cache: Complete value cache of shape (batch, total_tokens, d_v)
        block_manager: BlockSpaceManager for memory tracking
        seq_id: Sequence ID for block lookup
        scale: Attention scale factor (default: 1/sqrt(d_k))
        attention_mask: Optional causal mask

    Returns:
        Attention output of shape (batch, seq_len, d_v)
    """
    if scale is None:
        d_k = query.shape[-1]
        scale = 1.0 / math.sqrt(float(d_k))

    # Verify sequence exists in block manager
    if seq_id not in block_manager.sequences:
        raise ValueError(f"Sequence {seq_id} not found in block manager")

    # Get sequence
    seq = block_manager.sequences[seq_id]
    total_tokens = seq.total_tokens()

    # Use only the tokens allocated for this sequence
    # In reality, this would be gathered from blocks
    key_data = key_cache.data[:, :total_tokens, :]
    value_data = value_cache.data[:, :total_tokens, :]

    # Compute attention scores
    scores = np.matmul(query.data, np.transpose(key_data, axes=(0, 2, 1)))
    scores = scores * scale

    # Apply mask if provided
    if attention_mask is not None:
        mask_data = attention_mask.data
        # Remove batch dimensions if they are 1
        while mask_data.ndim > 2 and mask_data.shape[0] == 1:
            mask_data = mask_data[0]

        # Slice mask to match query length if needed
        # mask should be (total_len, total_len), we need (query_len, total_len)
        if mask_data.ndim == 2 and mask_data.shape[0] > query.shape[1]:
            # Take only the last query_len rows of the mask
            mask_data = mask_data[-query.shape[1]:, :]

        scores = scores + mask_data

    # Softmax
    scores_max = np.max(scores, axis=-1, keepdims=True)
    scores_exp = np.exp(scores - scores_max)
    attn_weights = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True)

    # Apply attention
    output = np.matmul(attn_weights, value_data)

    return Tensor(output, dtype=query.dtype, device='cpu')


def register_paged_attention(dispatcher):
    """
    Register paged attention operator with dispatcher.

    Args:
        dispatcher: Dispatcher instance
    """
    dispatcher.register('paged_attention', 'cpu', cpu_paged_attention)
