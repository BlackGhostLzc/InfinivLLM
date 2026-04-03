"""
Unit tests for Phase 3: Memory Management & Paged Attention.

Tests validate BlockSpaceManager and PagedAttention functionality
for continuous batching with efficient memory management.
"""

import sys
import numpy as np
from pathlib import Path
import math

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tensor import Tensor
from src.block_manager import (
    BlockSpaceManager,
    Sequence,
    SequenceGroup,
    Block,
    AllocStatus,
)
from src.paged_attention import register_paged_attention
from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.utils import compute_attention_mask


class TestBlockAllocation:
    """Test suite for block allocation in BlockSpaceManager."""

    def test_block_initialization(self):
        """Test BlockSpaceManager initialization."""
        manager = BlockSpaceManager(
            block_size=16,
            num_blocks=256,
            hidden_dim=768,
            num_heads=12,
        )

        assert len(manager.blocks) == 256
        assert len(manager.free_blocks) == 256
        assert len(manager.sequences) == 0

        print("  ✓ test_block_initialization passed")

    def test_block_allocation(self):
        """Test allocating individual blocks."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        block_id = manager.allocate_block()
        assert block_id is not None
        assert block_id in range(256)

        block = manager.blocks[block_id]
        assert block.status == AllocStatus.ALLOCATED
        assert block.ref_count == 1

        print("  ✓ test_block_allocation passed")

    def test_block_freeing(self):
        """Test freeing allocated blocks."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        block_id = manager.allocate_block()
        assert block_id not in manager.free_blocks

        manager.free_block(block_id)
        assert block_id in manager.free_blocks
        assert manager.blocks[block_id].status == AllocStatus.FREE

        print("  ✓ test_block_freeing passed")

    def test_out_of_memory(self):
        """Test behavior when out of blocks."""
        manager = BlockSpaceManager(block_size=16, num_blocks=4)

        # Allocate all blocks
        block_ids = []
        for _ in range(4):
            block_id = manager.allocate_block()
            assert block_id is not None
            block_ids.append(block_id)

        # Try to allocate when empty
        block_id = manager.allocate_block()
        assert block_id is None

        print("  ✓ test_out_of_memory passed")


class TestSequenceAllocation:
    """Test suite for sequence allocation and token management."""

    def test_sequence_creation(self):
        """Test creating a new sequence."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        seq = manager.allocate_sequence(seq_id=0, prompt_len=32)

        assert seq.seq_id == 0
        assert seq.prompt_len == 32
        assert seq.tokens_generated == 0
        assert len(seq.kv_blocks) > 0  # Should have allocated blocks

        print("  ✓ test_sequence_creation passed")

    def test_prompt_allocation(self):
        """Test allocating blocks for prompt tokens."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        # Allocate prompt of 32 tokens (needs 2 blocks)
        seq = manager.allocate_sequence(seq_id=0, prompt_len=32)

        assert len(seq.kv_blocks) == 2
        assert seq.total_tokens() == 32

        print("  ✓ test_prompt_allocation passed")

    def test_decode_token_allocation(self):
        """Test allocating tokens during decoding phase."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        # Allocate with 14 tokens (fits in 1 block with 2 free slots)
        seq = manager.allocate_sequence(seq_id=0, prompt_len=14)
        initial_blocks = len(seq.kv_blocks)

        # Add 1 token (should fit in existing block)
        success = manager.allocate_tokens(seq.seq_id, num_tokens=1)
        assert success
        assert seq.tokens_generated == 1
        assert len(seq.kv_blocks) == initial_blocks  # No new block needed

        # Add 1 more token (should fit in existing block)
        success = manager.allocate_tokens(seq.seq_id, num_tokens=1)
        assert success
        assert seq.tokens_generated == 2
        assert len(seq.kv_blocks) == initial_blocks  # Still no new block

        # Add 1 more token (need new block, since 14+2 = 16 which fills block)
        success = manager.allocate_tokens(seq.seq_id, num_tokens=1)
        assert success
        assert seq.tokens_generated == 3
        assert len(seq.kv_blocks) == initial_blocks + 1  # New block allocated

        print("  ✓ test_decode_token_allocation passed")

    def test_sequence_cleanup(self):
        """Test freeing a sequence's blocks."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        seq = manager.allocate_sequence(seq_id=0, prompt_len=32)
        allocated_blocks = len(seq.kv_blocks)
        initial_free = len(manager.free_blocks)

        manager.free_sequence(seq.seq_id)

        assert seq.seq_id not in manager.sequences
        assert len(manager.free_blocks) == initial_free + allocated_blocks

        print("  ✓ test_sequence_cleanup passed")


class TestMemoryTracking:
    """Test suite for memory usage tracking."""

    def test_memory_usage_empty(self):
        """Test memory usage when no sequences allocated."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        usage = manager.get_memory_usage()

        assert usage['allocated_blocks'] == 0
        assert usage['free_blocks'] == 256
        assert usage['num_sequences'] == 0

        print("  ✓ test_memory_usage_empty passed")

    def test_memory_usage_after_allocation(self):
        """Test memory usage after allocating sequences."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        # Allocate 2 sequences of 32 tokens each (2 blocks each)
        manager.allocate_sequence(seq_id=0, prompt_len=32)
        manager.allocate_sequence(seq_id=1, prompt_len=32)

        usage = manager.get_memory_usage()

        assert usage['allocated_blocks'] == 4
        assert usage['free_blocks'] == 252
        assert usage['num_sequences'] == 2

        print("  ✓ test_memory_usage_after_allocation passed")

    def test_can_fit_sequence(self):
        """Test checking if sequence can fit in available memory."""
        manager = BlockSpaceManager(block_size=16, num_blocks=4)

        # Can fit 64-token sequence
        assert manager.can_fit_sequence(64)

        # Allocate 64 tokens (4 blocks)
        manager.allocate_sequence(seq_id=0, prompt_len=64)

        # Cannot fit another 64-token sequence
        assert not manager.can_fit_sequence(64)

        print("  ✓ test_can_fit_sequence passed")


class TestSequenceGroup:
    """Test suite for sequence grouping (e.g., beam search)."""

    def test_sequence_group_creation(self):
        """Test creating a sequence group."""
        group = SequenceGroup(group_id=0)

        seq1 = Sequence(seq_id=0, prompt_len=32)
        seq2 = Sequence(seq_id=1, prompt_len=32)

        group.add_sequence(seq1)
        group.add_sequence(seq2)

        assert len(group.sequences) == 2
        assert group.get_total_tokens() == 64

        print("  ✓ test_sequence_group_creation passed")

    def test_sequence_group_completion(self):
        """Test checking if group is complete."""
        group = SequenceGroup(group_id=0)

        seq1 = Sequence(seq_id=0, prompt_len=32)
        seq2 = Sequence(seq_id=1, prompt_len=32)

        group.add_sequence(seq1)
        group.add_sequence(seq2)

        assert not group.all_finished()

        seq1.is_finished = True
        assert not group.all_finished()

        seq2.is_finished = True
        assert group.all_finished()

        print("  ✓ test_sequence_group_completion passed")


class TestPagedAttention:
    """Test suite for paged attention operator."""

    def test_paged_attention_basic(self):
        """Test basic paged attention computation."""
        register_all_backends(dispatcher)
        register_paged_attention(dispatcher)

        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        # Allocate a sequence
        seq = manager.allocate_sequence(seq_id=0, prompt_len=32)
        manager.allocate_tokens(seq.seq_id, num_tokens=8)  # Add 8 decode tokens

        # Create attention tensors
        batch_size = 1
        query_len = 8  # New decode tokens
        total_len = seq.total_tokens()
        d_k = 64

        query = Tensor(
            np.random.randn(batch_size, query_len, d_k).astype(np.float32),
            device='cpu'
        )
        key_cache = Tensor(
            np.random.randn(batch_size, total_len + 100, d_k).astype(np.float32),
            device='cpu'
        )
        value_cache = Tensor(
            np.random.randn(batch_size, total_len + 100, d_k).astype(np.float32),
            device='cpu'
        )

        # Compute paged attention
        from src.paged_attention import cpu_paged_attention

        result = cpu_paged_attention(
            query, key_cache, value_cache, manager, seq.seq_id
        )

        assert result.shape == (batch_size, query_len, d_k)
        assert result.device == 'cpu'

        print("  ✓ test_paged_attention_basic passed")

    def test_paged_attention_with_mask(self):
        """Test paged attention with causal masking."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        seq = manager.allocate_sequence(seq_id=0, prompt_len=32)
        manager.allocate_tokens(seq.seq_id, num_tokens=4)

        batch_size = 1
        query_len = 4
        total_len = seq.total_tokens()
        d_k = 64

        query = Tensor(
            np.random.randn(batch_size, query_len, d_k).astype(np.float32),
            device='cpu'
        )
        key_cache = Tensor(
            np.random.randn(batch_size, total_len + 100, d_k).astype(np.float32),
            device='cpu'
        )
        value_cache = Tensor(
            np.random.randn(batch_size, total_len + 100, d_k).astype(np.float32),
            device='cpu'
        )
        mask = Tensor(compute_attention_mask(total_len, causal=True), device='cpu')

        from src.paged_attention import cpu_paged_attention

        result = cpu_paged_attention(
            query, key_cache, value_cache, manager, seq.seq_id,
            attention_mask=mask
        )

        assert result.shape == (batch_size, query_len, d_k)

        print("  ✓ test_paged_attention_with_mask passed")


class TestContinuousBatchingScenario:
    """Integration tests for continuous batching with multiple sequences."""

    def test_multiple_sequences_concurrent(self):
        """Test managing multiple concurrent sequences."""
        manager = BlockSpaceManager(block_size=16, num_blocks=256)

        # Allocate 5 sequences with varying prompt lengths
        seq_ids = []
        for i in range(5):
            prompt_len = 16 * (i + 1)  # 16, 32, 48, 64, 80
            seq = manager.allocate_sequence(seq_id=i, prompt_len=prompt_len)
            seq_ids.append(seq.seq_id)

        usage = manager.get_memory_usage()
        assert usage['num_sequences'] == 5
        assert usage['allocated_blocks'] > 0

        # Generate tokens for each sequence
        for seq_id in seq_ids:
            success = manager.allocate_tokens(seq_id, num_tokens=1)
            assert success

        # Check memory state
        usage = manager.get_memory_usage()
        assert usage['allocated_tokens'] > 0

        print("  ✓ test_multiple_sequences_concurrent passed")

    def test_sequence_preemption_and_resumption(self):
        """Test freezing/thawing sequences (for memory management)."""
        manager = BlockSpaceManager(block_size=16, num_blocks=64)

        # Create sequence
        seq = manager.allocate_sequence(seq_id=0, prompt_len=32)
        blocks_before = len(seq.kv_blocks)

        # Simulate sequence pause (for now, just track state)
        seq.is_finished = False

        # Resume with new tokens
        success = manager.allocate_tokens(seq.seq_id, num_tokens=4)
        assert success

        # Finish sequence
        seq.is_finished = True
        manager.free_sequence(seq.seq_id)

        assert seq.seq_id not in manager.sequences

        print("  ✓ test_sequence_preemption_and_resumption passed")

    def test_memory_fragmentation(self):
        """Test memory fragmentation with allocate/deallocate patterns."""
        manager = BlockSpaceManager(block_size=16, num_blocks=16)

        # Allocate sequences
        seqs = []
        for i in range(4):
            seq = manager.allocate_sequence(seq_id=i, prompt_len=32)
            seqs.append(seq)

        initial_free = len(manager.free_blocks)

        # Free alternating sequences (fragmentation)
        for seq in seqs[::2]:
            manager.free_sequence(seq.seq_id)

        # Should have freed blocks available
        assert len(manager.free_blocks) > initial_free

        # Can still allocate
        new_seq = manager.allocate_sequence(seq_id=100, prompt_len=16)
        assert len(new_seq.kv_blocks) > 0

        print("  ✓ test_memory_fragmentation passed")


def run_all_tests():
    """Run all Phase 3 tests."""
    print("=" * 70)
    print("Running Phase 3 Tests: Memory Management & Paged Attention")
    print("=" * 70)

    # Block allocation tests
    print("\n[Block Allocation Tests]")
    test_block = TestBlockAllocation()
    test_block.test_block_initialization()
    test_block.test_block_allocation()
    test_block.test_block_freeing()
    test_block.test_out_of_memory()

    # Sequence allocation tests
    print("\n[Sequence Allocation Tests]")
    test_seq = TestSequenceAllocation()
    test_seq.test_sequence_creation()
    test_seq.test_prompt_allocation()
    test_seq.test_decode_token_allocation()
    test_seq.test_sequence_cleanup()

    # Memory tracking tests
    print("\n[Memory Tracking Tests]")
    test_mem = TestMemoryTracking()
    test_mem.test_memory_usage_empty()
    test_mem.test_memory_usage_after_allocation()
    test_mem.test_can_fit_sequence()

    # Sequence group tests
    print("\n[Sequence Group Tests]")
    test_group = TestSequenceGroup()
    test_group.test_sequence_group_creation()
    test_group.test_sequence_group_completion()

    # Paged attention tests
    print("\n[Paged Attention Tests]")
    test_attn = TestPagedAttention()
    test_attn.test_paged_attention_basic()
    test_attn.test_paged_attention_with_mask()

    # Continuous batching scenario tests
    print("\n[Continuous Batching Scenario Tests]")
    test_scenario = TestContinuousBatchingScenario()
    test_scenario.test_multiple_sequences_concurrent()
    test_scenario.test_sequence_preemption_and_resumption()
    test_scenario.test_memory_fragmentation()

    print("\n" + "=" * 70)
    print("✅ All Phase 3 tests passed!")
    print("=" * 70)


if __name__ == '__main__':
    run_all_tests()
