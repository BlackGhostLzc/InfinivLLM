"""
Memory management for Paged KV Cache.

This module implements BlockSpaceManager for efficient memory allocation
and token slot scheduling in continuous batching scenarios.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
from enum import Enum
import numpy as np


class AllocStatus(Enum):
    """Status of a memory block."""
    FREE = "free"
    ALLOCATED = "allocated"


@dataclass
class Block:
    """
    A physical memory block in the block space.

    Each block stores a fixed number of tokens' KV cache.
    """
    block_id: int
    block_size: int  # Tokens per block (e.g., 16)
    num_blocks: int  # Total number of physical blocks

    def __post_init__(self):
        """Initialize block tracking."""
        self.ref_count = 0  # Number of sequences referencing this block
        self.status = AllocStatus.FREE
        self.token_ids: List[int] = []  # Token IDs stored in this block

    def is_full(self) -> bool:
        """Check if block has no free slots."""
        return len(self.token_ids) >= self.block_size

    def num_free_tokens(self) -> int:
        """Get number of free token slots in this block."""
        return self.block_size - len(self.token_ids)

    def append_tokens(self, num_tokens: int) -> bool:
        """
        Try to append tokens to this block.

        Args:
            num_tokens: Number of tokens to append

        Returns:
            True if successful, False if block full
        """
        if len(self.token_ids) + num_tokens > self.block_size:
            return False
        self.token_ids.extend(range(len(self.token_ids), len(self.token_ids) + num_tokens))
        return True


@dataclass
class Sequence:
    """
    Represents a single request being processed (e.g., one conversation).

    Tracks which blocks store this sequence's KV cache.
    """
    seq_id: int
    prompt_len: int  # Length of initial prompt

    def __post_init__(self):
        self.kv_blocks: List[int] = []  # Block IDs holding this sequence's KV
        self.tokens_generated: int = 0
        self.is_finished: bool = False

    def total_tokens(self) -> int:
        """Total tokens processed so far (prompt + generated)."""
        return self.prompt_len + self.tokens_generated

    def append_block(self, block_id: int):
        """Add a block to this sequence's KV cache."""
        self.kv_blocks.append(block_id)

    def clear_blocks(self):
        """Release all blocks (for sequence cleanup)."""
        self.kv_blocks.clear()


@dataclass
class SequenceGroup:
    """
    Groups related sequences (e.g., beam search candidates).

    Manages prefilling and decoding phases for related requests.
    """
    group_id: int
    sequences: List[Sequence] = field(default_factory=list)

    def add_sequence(self, seq: Sequence):
        """Add a sequence to this group."""
        self.sequences.append(seq)

    def get_total_tokens(self) -> int:
        """Total tokens across all sequences in group."""
        return sum(seq.total_tokens() for seq in self.sequences)

    def all_finished(self) -> bool:
        """Check if all sequences in group are finished."""
        return all(seq.is_finished for seq in self.sequences)


class BlockSpaceManager:
    """
    Memory manager for Paged KV Cache using block-level allocation.

    Inspired by vLLM's approach:
    - Divide KV cache into fixed-size blocks
    - Allocate blocks to sequences on demand
    - Support copy-on-write for efficient memory sharing (prefix caching)
    - Track reference counts to know when blocks can be freed
    """

    def __init__(
        self,
        block_size: int = 16,
        num_blocks: int = 1024,
        hidden_dim: int = 768,
        num_heads: int = 12,
    ):
        """
        Initialize BlockSpaceManager.

        Args:
            block_size: Number of tokens per block (e.g., 16)
            num_blocks: Total number of physical blocks (e.g., 1024)
            hidden_dim: Hidden dimension for KV cache
            num_heads: Number of attention heads
        """
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Initialize blocks
        self.blocks: Dict[int, Block] = {
            i: Block(i, block_size, num_blocks)
            for i in range(num_blocks)
        }

        # Track sequences
        self.sequences: Dict[int, Sequence] = {}
        self.groups: Dict[int, SequenceGroup] = {}

        # Free block tracking
        self.free_blocks: Set[int] = set(range(num_blocks))

    def allocate_block(self) -> Optional[int]:
        """
        Allocate a free block.

        Returns:
            Block ID if available, None if no free blocks
        """
        if not self.free_blocks:
            return None

        block_id = self.free_blocks.pop()
        block = self.blocks[block_id]
        block.status = AllocStatus.ALLOCATED
        block.ref_count = 1
        return block_id

    def free_block(self, block_id: int):
        """
        Release a block back to the free pool.

        Args:
            block_id: Block ID to free
        """
        block = self.blocks[block_id]
        block.status = AllocStatus.FREE
        block.token_ids.clear()
        block.ref_count = 0
        self.free_blocks.add(block_id)

    def allocate_sequence(
        self, seq_id: int, prompt_len: int
    ) -> Sequence:
        """
        Create a new sequence and allocate initial blocks.

        Args:
            seq_id: Unique sequence identifier
            prompt_len: Length of initial prompt

        Returns:
            Allocated Sequence object
        """
        seq = Sequence(seq_id, prompt_len)
        self.sequences[seq_id] = seq

        # Allocate blocks for prompt
        remaining = prompt_len
        while remaining > 0:
            block_id = self.allocate_block()
            if block_id is None:
                # Cleanup on failure
                self.free_sequence(seq_id)
                return None

            seq.append_block(block_id)
            allocated = min(remaining, self.block_size)
            self.blocks[block_id].append_tokens(allocated)
            remaining -= allocated

        return seq

    def allocate_tokens(self, seq_id: int, num_tokens: int) -> bool:
        """
        Allocate blocks for new tokens (decoding phase).

        Args:
            seq_id: Sequence ID
            num_tokens: Number of tokens to allocate

        Returns:
            True if allocation successful, False if out of memory
        """
        if seq_id not in self.sequences:
            return False

        seq = self.sequences[seq_id]
        remaining = num_tokens

        # Try to append to last block first
        if seq.kv_blocks:
            last_block_id = seq.kv_blocks[-1]
            last_block = self.blocks[last_block_id]

            if not last_block.is_full():
                space = last_block.num_free_tokens()
                allocated = min(space, remaining)
                if allocated > 0:
                    last_block.append_tokens(allocated)
                    seq.tokens_generated += allocated
                    remaining -= allocated

        # Allocate new blocks for remaining tokens
        while remaining > 0:
            block_id = self.allocate_block()
            if block_id is None:
                return False  # Out of memory

            seq.append_block(block_id)
            allocated = min(remaining, self.block_size)
            if not self.blocks[block_id].append_tokens(allocated):
                # This shouldn't happen, but just in case
                return False
            seq.tokens_generated += allocated
            remaining -= allocated

        return True

    def free_sequence(self, seq_id: int):
        """
        Release all blocks for a sequence.

        Args:
            seq_id: Sequence ID
        """
        if seq_id not in self.sequences:
            return

        seq = self.sequences[seq_id]
        for block_id in seq.kv_blocks:
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count <= 0:
                self.free_block(block_id)

        seq.clear_blocks()
        del self.sequences[seq_id]

    def get_memory_usage(self) -> Dict[str, int]:
        """
        Get current memory usage statistics.

        Returns:
            Dictionary with usage metrics
        """
        allocated_blocks = sum(
            1 for block in self.blocks.values()
            if block.status == AllocStatus.ALLOCATED
        )

        total_tokens_allocated = allocated_blocks * self.block_size
        total_tokens_free = len(self.free_blocks) * self.block_size

        return {
            'allocated_blocks': allocated_blocks,
            'free_blocks': len(self.free_blocks),
            'total_blocks': self.num_blocks,
            'allocated_tokens': total_tokens_allocated,
            'free_tokens': total_tokens_free,
            'num_sequences': len(self.sequences),
        }

    def can_fit_sequence(self, seq_len: int) -> bool:
        """
        Check if a new sequence can fit in memory.

        Args:
            seq_len: Total sequence length

        Returns:
            True if memory is available
        """
        blocks_needed = (seq_len + self.block_size - 1) // self.block_size
        return len(self.free_blocks) >= blocks_needed

    def get_block_allocation_for_sequence(self, seq_id: int) -> List[int]:
        """
        Get block IDs allocated to a sequence.

        Args:
            seq_id: Sequence ID

        Returns:
            List of block IDs
        """
        if seq_id not in self.sequences:
            return []
        return self.sequences[seq_id].kv_blocks


def simulate_paged_kv_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    block_manager: BlockSpaceManager,
    seq_id: int,
    scale: float = None,
) -> np.ndarray:
    """
    Simulate attention with paged KV cache.

    In practice, this would access blocks from block_manager's memory pool.
    For testing, we use the full KV directly.

    Args:
        query: Query tensor of shape (batch, seq_len, d_k)
        key: Key tensor of shape (batch, total_tokens, d_k)
        value: Value tensor of shape (batch, total_tokens, d_v)
        block_manager: BlockSpaceManager instance
        seq_id: Sequence ID
        scale: Attention scale factor

    Returns:
        Attention output
    """
    if scale is None:
        d_k = query.shape[-1]
        scale = 1.0 / np.sqrt(float(d_k))

    # Get blocks for this sequence
    block_ids = block_manager.get_block_allocation_for_sequence(seq_id)
    if not block_ids:
        return np.zeros_like(query)

    # Standard attention (in real impl, read from block memory)
    scores = np.matmul(query, np.transpose(key, axes=(0, 2, 1)))
    scores = scores * scale

    # Softmax
    scores_max = np.max(scores, axis=-1, keepdims=True)
    scores_exp = np.exp(scores - scores_max)
    attn_weights = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True)

    # Apply attention
    output = np.matmul(attn_weights, value)
    return output
