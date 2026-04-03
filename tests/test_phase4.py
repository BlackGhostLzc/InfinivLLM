"""
Unit tests for Phase 4: The Scheduler (Continuous Batching & Prefix Caching).

Tests validate RadixTree, PrefixCacheManager, and ContinuousBatchingScheduler.
"""

import sys
import numpy as np
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.prefix_cache import RadixTree, PrefixCacheManager, simulate_prefix_caching_benefit
from src.scheduler import (
    ContinuousBatchingScheduler, SchedulingRequest, SequenceState,
    simulate_continuous_batching
)
from src.block_manager import BlockSpaceManager


class TestRadixTree:
    """Tests for RadixTree prefix caching."""

    def test_tree_initialization(self):
        """Test RadixTree initialization."""
        tree = RadixTree()
        assert tree.root is not None
        assert tree.total_nodes == 0
        assert tree.cached_blocks == 0
        print("  ✓ test_tree_initialization passed")

    def test_insert_and_lookup(self):
        """Test inserting and looking up tokens."""
        tree = RadixTree()

        tokens = [1, 2, 3, 4, 5]
        block_id = 10
        tree.insert(tokens, block_id)

        result = tree.lookup(tokens)
        assert result is not None
        assert result[0] == block_id
        assert result[1] == 5  # token count

        print("  ✓ test_insert_and_lookup passed")

    def test_longest_prefix_match(self):
        """Test finding longest matching prefix."""
        tree = RadixTree()

        # Insert several sequences
        tokens1 = [1, 2, 3, 4, 5]
        tokens2 = [1, 2, 3, 4]
        tokens3 = [1, 2]

        tree.insert(tokens1, 10)
        tree.insert(tokens2, 20)
        tree.insert(tokens3, 30)

        # Look for longest prefix of [1, 2, 3, 4, 5]
        result = tree.find_longest_prefix([1, 2, 3, 4, 5])
        assert result is not None
        assert result[1] == 5  # Should match longest (5 tokens)

        print("  ✓ test_longest_prefix_match passed")

    def test_cache_stats(self):
        """Test cache statistics."""
        tree = RadixTree()

        for i in range(5):
            tokens = list(range(i, i + 4))
            tree.insert(tokens, i)

        stats = tree.get_stats()
        assert 'total_nodes' in stats
        assert 'cached_blocks' in stats
        assert stats['cached_blocks'] > 0

        print("  ✓ test_cache_stats passed")


class TestPrefixCacheManager:
    """Tests for PrefixCacheManager."""

    def test_manager_initialization(self):
        """Test PrefixCacheManager initialization."""
        manager = PrefixCacheManager()
        assert manager.tree is not None
        assert len(manager.prompt_cache) == 0
        print("  ✓ test_manager_initialization passed")

    def test_register_and_lookup_prompt(self):
        """Test registering and looking up prompts."""
        manager = PrefixCacheManager()

        seq_id = 0
        tokens = [1, 2, 3, 4, 5]
        block_id = 10

        manager.register_prompt(seq_id, tokens, block_id)

        # Should find matching prefix
        result = manager.find_matching_prefix(tokens)
        assert result is not None

        print("  ✓ test_register_and_lookup_prompt passed")

    def test_prefix_reuse_detection(self):
        """Test detecting reusable prefixes."""
        manager = PrefixCacheManager()

        seq1_tokens = [1, 2, 3, 4, 5]
        seq2_tokens = [1, 2, 3, 4, 5, 6, 7]  # Shares prefix with seq1

        manager.register_prompt(0, seq1_tokens, 10)

        # seq2 should be able to reuse blocks from seq1
        can_reuse = manager.can_reuse_blocks(seq2_tokens, 0)
        assert can_reuse

        print("  ✓ test_prefix_reuse_detection passed")

    def test_cache_statistics(self):
        """Test cache statistics."""
        manager = PrefixCacheManager()

        for i in range(5):
            tokens = [1, 2, 3, 4, 5]
            manager.register_prompt(i, tokens, i + 10)

        stats = manager.get_cache_stats()
        assert 'cached_blocks' in stats
        assert stats['cached_blocks'] > 0

        print("  ✓ test_cache_statistics passed")


class TestScheduler:
    """Tests for ContinuousBatchingScheduler."""

    def test_scheduler_initialization(self):
        """Test scheduler initialization."""
        block_manager = BlockSpaceManager(block_size=16, num_blocks=256)
        scheduler = ContinuousBatchingScheduler(
            block_manager, max_batch_size=32, prefill_batch_size=8
        )

        assert scheduler.block_manager is not None
        assert scheduler.prefix_cache is not None
        assert len(scheduler.waiting_queue) == 0
        assert len(scheduler.sequences) == 0

        print("  ✓ test_scheduler_initialization passed")

    def test_add_request(self):
        """Test adding requests to scheduler."""
        block_manager = BlockSpaceManager(block_size=16, num_blocks=256)
        scheduler = ContinuousBatchingScheduler(block_manager)

        request = SchedulingRequest(seq_id=0, prompt=[1, 2, 3, 4, 5], max_tokens=100)
        seq_id = scheduler.add_request(request)

        assert seq_id == 0
        assert len(scheduler.waiting_queue) == 1
        assert scheduler.total_requests == 1

        print("  ✓ test_add_request passed")

    def test_schedule_step(self):
        """Test scheduler step execution."""
        block_manager = BlockSpaceManager(block_size=16, num_blocks=256)
        scheduler = ContinuousBatchingScheduler(block_manager, max_batch_size=32)

        # Add request
        request = SchedulingRequest(seq_id=0, prompt=[1, 2, 3, 4, 5, 6, 7, 8], max_tokens=10)
        scheduler.add_request(request)

        # Schedule step
        prefill_batch, decode_batch = scheduler.schedule_step()

        # Should allocate to prefill
        assert len(scheduler.waiting_queue) == 0  # Request processed
        assert 0 in scheduler.sequences  # Sequence created

        print("  ✓ test_schedule_step passed")

    def test_process_tokens(self):
        """Test token processing."""
        block_manager = BlockSpaceManager(block_size=16, num_blocks=256)
        scheduler = ContinuousBatchingScheduler(block_manager)

        # Add and schedule request
        request = SchedulingRequest(seq_id=0, prompt=[1, 2, 3], max_tokens=5)
        scheduler.add_request(request)
        prefill_batch, decode_batch = scheduler.schedule_step()

        # Process tokens
        initial_tokens = scheduler.total_tokens_processed
        tokens_processed = scheduler.process_tokens(prefill_batch, decode_batch)

        assert tokens_processed > 0
        assert scheduler.total_tokens_processed > initial_tokens

        print("  ✓ test_process_tokens passed")

    def test_multiple_sequences(self):
        """Test scheduling multiple concurrent sequences."""
        block_manager = BlockSpaceManager(block_size=16, num_blocks=256)
        scheduler = ContinuousBatchingScheduler(block_manager, max_batch_size=32)

        # Add multiple requests
        for i in range(5):
            request = SchedulingRequest(
                seq_id=i,
                prompt=[1, 2, 3, 4, 5],
                max_tokens=10
            )
            scheduler.add_request(request)

        # Schedule
        prefill_batch, decode_batch = scheduler.schedule_step()

        # All should fit
        assert len(scheduler.sequences) == 5
        assert scheduler.total_requests == 5

        print("  ✓ test_multiple_sequences passed")

    def test_scheduler_status(self):
        """Test scheduler status reporting."""
        block_manager = BlockSpaceManager(block_size=16, num_blocks=256)
        scheduler = ContinuousBatchingScheduler(block_manager)

        request = SchedulingRequest(seq_id=0, prompt=[1, 2, 3], max_tokens=5)
        scheduler.add_request(request)

        status = scheduler.get_status()

        assert 'waiting_queue_size' in status
        assert 'total_requests' in status
        assert 'memory_usage' in status
        assert status['total_requests'] == 1

        print("  ✓ test_scheduler_status passed")


class TestContinuousBatchingBenefits:
    """Tests simulating continuous batching benefits."""

    def test_prefix_caching_savings(self):
        """Test prefix caching memory savings."""
        result = simulate_prefix_caching_benefit(
            num_sequences=10,
            avg_prompt_len=512,
            reuse_rate=0.5
        )

        assert 'memory_without_caching' in result
        assert 'memory_with_caching' in result
        assert 'savings_percentage' in result

        # With reuse, should save memory
        assert result['memory_with_caching'] < result['memory_without_caching']
        assert result['savings_percentage'] > 0

        print(f"  ✓ Prefix caching savings: {result['savings_percentage']:.1f}%")

    def test_continuous_batching_throughput(self):
        """Test continuous batching throughput simulation."""
        result = simulate_continuous_batching(
            num_requests=100,
            avg_prompt_len=512,
            max_tokens=256,
            batch_size=32
        )

        assert 'total_tokens' in result
        assert 'total_time_steps' in result
        assert 'throughput_tokens_per_step' in result

        assert result['total_tokens'] > 0
        assert result['throughput_tokens_per_step'] > 0

        print(f"  ✓ Throughput: {result['throughput_tokens_per_step']:.0f} tokens/step")


def run_all_tests():
    """Run all Phase 4 tests."""
    print("=" * 70)
    print("Running Phase 4 Tests: The Scheduler")
    print("=" * 70)

    # RadixTree tests
    print("\n[RadixTree Tests]")
    test_tree = TestRadixTree()
    test_tree.test_tree_initialization()
    test_tree.test_insert_and_lookup()
    test_tree.test_longest_prefix_match()
    test_tree.test_cache_stats()

    # PrefixCacheManager tests
    print("\n[PrefixCacheManager Tests]")
    test_cache = TestPrefixCacheManager()
    test_cache.test_manager_initialization()
    test_cache.test_register_and_lookup_prompt()
    test_cache.test_prefix_reuse_detection()
    test_cache.test_cache_statistics()

    # Scheduler tests
    print("\n[Scheduler Tests]")
    test_sched = TestScheduler()
    test_sched.test_scheduler_initialization()
    test_sched.test_add_request()
    test_sched.test_schedule_step()
    test_sched.test_process_tokens()
    test_sched.test_multiple_sequences()
    test_sched.test_scheduler_status()

    # Continuous batching simulation tests
    print("\n[Continuous Batching Simulation Tests]")
    test_sim = TestContinuousBatchingBenefits()
    test_sim.test_prefix_caching_savings()
    test_sim.test_continuous_batching_throughput()

    print("\n" + "=" * 70)
    print("✅ All Phase 4 tests passed!")
    print("=" * 70)


if __name__ == '__main__':
    run_all_tests()
