"""
Continuous Batching Scheduler for nanovLLM.

This module implements the core scheduling logic for inference:
- Request queue management
- Token scheduling (prefill vs decode)
- Sequence state transitions
- Memory-aware scheduling
- Prefix cache integration
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple
from collections import deque
import time

from src.block_manager import BlockSpaceManager, Sequence, SequenceGroup
from src.prefix_cache import PrefixCacheManager


class SequenceState(Enum):
    """States a sequence can be in during inference."""
    WAITING = "waiting"  # Request received, not scheduled
    PREFILL = "prefill"  # Processing prompt/context
    DECODE = "decode"    # Generating one token at a time
    SWAPPED = "swapped"  # Paused, waiting for memory
    FINISHED = "finished"  # Generation complete


@dataclass
class SchedulingRequest:
    """A request to process a sequence."""
    seq_id: int
    prompt: List[int]  # Token IDs
    max_tokens: int  # Maximum tokens to generate
    prompt_len: int = field(init=False)

    def __post_init__(self):
        self.prompt_len = len(self.prompt)


@dataclass
class ScheduledSequence:
    """Scheduled sequence with state tracking."""
    seq_id: int
    prompt_len: int
    max_tokens: int
    state: SequenceState = SequenceState.WAITING
    tokens_generated: int = 0
    blocks_allocated: int = 0
    created_time: float = field(default_factory=time.time)


class ContinuousBatchingScheduler:
    """
    Scheduler for continuous batching inference.

    Manages:
    - Request queue
    - Sequence scheduling
    - Memory allocation
    - Prefill/decode phases
    - Sequence state transitions
    """

    def __init__(
        self,
        block_manager: BlockSpaceManager,
        max_batch_size: int = 32,
        prefill_batch_size: int = 8,
    ):
        """
        Initialize scheduler.

        Args:
            block_manager: BlockSpaceManager for memory
            max_batch_size: Maximum sequences in decode batch
            prefill_batch_size: Maximum sequences in prefill batch
        """
        self.block_manager = block_manager
        self.prefix_cache = PrefixCacheManager()
        self.max_batch_size = max_batch_size
        self.prefill_batch_size = prefill_batch_size

        # Request queue
        self.waiting_queue: deque = deque()

        # Active sequences
        self.sequences: Dict[int, ScheduledSequence] = {}
        self.groups: Dict[int, SequenceGroup] = {}

        # Batches
        self.prefill_batch: List[int] = []  # seq_ids in prefill phase
        self.decode_batch: List[int] = []  # seq_ids in decode phase
        self.swapped_batch: List[int] = []  # seq_ids swapped out

        # Metrics
        self.total_requests = 0
        self.total_tokens_processed = 0

    def add_request(self, request: SchedulingRequest) -> int:
        """
        Add a new inference request.

        Args:
            request: SchedulingRequest

        Returns:
            Sequence ID
        """
        self.waiting_queue.append(request)
        self.total_requests += 1
        return request.seq_id

    def _try_allocate_sequence(self, request: SchedulingRequest) -> bool:
        """
        Try to allocate memory for a sequence.

        Args:
            request: SchedulingRequest

        Returns:
            True if allocation successful
        """
        # Check if prompt fits in memory
        if not self.block_manager.can_fit_sequence(request.prompt_len):
            return False

        # Try to find matching prefix for reuse
        prefix_match = self.prefix_cache.find_matching_prefix(request.prompt)

        if prefix_match is not None:
            # Reuse existing prefix
            block_id, matched_len = prefix_match
            # In real implementation: link to existing blocks
            # For now: allocate remaining tokens
            remaining_tokens = request.prompt_len - matched_len
            if remaining_tokens > 0:
                success = self.block_manager.can_fit_sequence(remaining_tokens)
                if not success:
                    return False
        else:
            # Allocate new blocks for full prompt
            if not self.block_manager.can_fit_sequence(request.prompt_len):
                return False

        # Allocate the sequence
        seq = self.block_manager.allocate_sequence(
            seq_id=request.seq_id,
            prompt_len=request.prompt_len
        )

        if seq is None:
            return False

        # Track in scheduler
        scheduled = ScheduledSequence(
            seq_id=request.seq_id,
            prompt_len=request.prompt_len,
            max_tokens=request.max_tokens,
            state=SequenceState.PREFILL,
        )
        self.sequences[request.seq_id] = scheduled

        # Register in prefix cache
        self.prefix_cache.register_prompt(
            request.seq_id, request.prompt,
            seq.kv_blocks[0] if seq.kv_blocks else -1
        )

        return True

    def schedule_step(self) -> Tuple[List[int], List[int]]:
        """
        Execute one scheduling step.

        Transitions sequences through prefill/decode phases.

        Returns:
            Tuple of (prefill_batch, decode_batch)
        """
        # Process waiting queue
        while self.waiting_queue and len(self.sequences) < self.max_batch_size:
            request = self.waiting_queue.popleft()

            if self._try_allocate_sequence(request):
                self.prefill_batch.append(request.seq_id)
            else:
                # Put back in queue if can't allocate
                self.waiting_queue.appendleft(request)
                break

        # Transition sequences from prefill to decode
        newly_finished_prefill = []
        for seq_id in self.prefill_batch:
            if seq_id in self.sequences:
                seq = self.sequences[seq_id]
                # In real system: check if prefill complete
                # For now: mark as transitioning
                seq.state = SequenceState.DECODE
                newly_finished_prefill.append(seq_id)

        # Move to decode batch
        for seq_id in newly_finished_prefill:
            if seq_id in self.prefill_batch:
                self.prefill_batch.remove(seq_id)
            if seq_id not in self.decode_batch and len(self.decode_batch) < self.max_batch_size:
                self.decode_batch.append(seq_id)

        # Remove finished sequences
        finished = []
        for seq_id in self.decode_batch:
            if seq_id in self.sequences:
                seq = self.sequences[seq_id]
                if seq.tokens_generated >= seq.max_tokens:
                    seq.state = SequenceState.FINISHED
                    finished.append(seq_id)

        for seq_id in finished:
            self.decode_batch.remove(seq_id)
            self.block_manager.free_sequence(seq_id)
            del self.sequences[seq_id]

        return (self.prefill_batch.copy(), self.decode_batch.copy())

    def process_tokens(self, prefill_batch: List[int], decode_batch: List[int]) -> int:
        """
        Process one token for all sequences in batches.

        Args:
            prefill_batch: Sequences in prefill phase
            decode_batch: Sequences in decode phase

        Returns:
            Total tokens processed
        """
        tokens_processed = 0

        # Prefill processes full prompt at once
        for seq_id in prefill_batch:
            if seq_id in self.sequences:
                seq = self.sequences[seq_id]
                tokens_processed += seq.prompt_len
                seq.state = SequenceState.DECODE

        # Decode processes 1 token per sequence
        for seq_id in decode_batch:
            if seq_id in self.sequences:
                seq = self.sequences[seq_id]
                success = self.block_manager.allocate_tokens(seq_id, 1)
                if success:
                    seq.tokens_generated += 1
                    tokens_processed += 1
                else:
                    # Out of memory, swap out
                    seq.state = SequenceState.SWAPPED
                    if seq_id in self.decode_batch:
                        self.decode_batch.remove(seq_id)
                    self.swapped_batch.append(seq_id)

        self.total_tokens_processed += tokens_processed
        return tokens_processed

    def get_status(self) -> Dict:
        """Get current scheduler status."""
        return {
            'waiting_queue_size': len(self.waiting_queue),
            'prefill_batch_size': len(self.prefill_batch),
            'decode_batch_size': len(self.decode_batch),
            'swapped_batch_size': len(self.swapped_batch),
            'total_sequences': len(self.sequences),
            'total_tokens_processed': self.total_tokens_processed,
            'total_requests': self.total_requests,
            'cache_stats': self.prefix_cache.get_cache_stats(),
            'memory_usage': self.block_manager.get_memory_usage(),
        }

    def get_sequence_state(self, seq_id: int) -> Optional[SequenceState]:
        """Get state of a sequence."""
        if seq_id in self.sequences:
            return self.sequences[seq_id].state
        return None


def simulate_continuous_batching(
    num_requests: int,
    avg_prompt_len: int = 512,
    max_tokens: int = 256,
    batch_size: int = 32,
) -> Dict:
    """
    Simulate continuous batching performance.

    Args:
        num_requests: Number of requests to process
        avg_prompt_len: Average prompt length
        max_tokens: Max tokens to generate per request
        batch_size: Batch size

    Returns:
        Performance metrics
    """
    total_tokens = num_requests * (avg_prompt_len + max_tokens)
    prefill_tokens = num_requests * avg_prompt_len
    decode_tokens = num_requests * max_tokens

    # With batching: can process multiple sequences in parallel
    prefill_batches = (num_requests + batch_size - 1) // batch_size
    prefill_time = prefill_batches  # Each batch takes 1 step

    # Decode: can pipeline across multiple batches
    decode_steps = max_tokens
    decode_time = decode_steps

    total_time = prefill_time + decode_time
    throughput = total_tokens / total_time if total_time > 0 else 0

    return {
        'total_tokens': total_tokens,
        'prefill_tokens': prefill_tokens,
        'decode_tokens': decode_tokens,
        'total_time_steps': total_time,
        'throughput_tokens_per_step': throughput,
        'avg_latency_steps': total_time / num_requests if num_requests > 0 else 0,
    }
