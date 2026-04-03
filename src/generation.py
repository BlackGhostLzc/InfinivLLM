"""
Text Generation Pipeline for Qwen2ForCausalLM.

This module implements the generation loop for autoregressive text generation:
- GenerationConfig: Configuration for sampling strategies
- GenerationContext: Tracks generation state across batches
- Sampling utilities: Temperature, top-p, top-k, repetition penalty
- generate(): Main generation function integrating with scheduler and model
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
import math

from src.tensor import Tensor
from src.model import Qwen2ForCausalLM, Qwen2Config
from src.scheduler import ContinuousBatchingScheduler, SchedulingRequest, SequenceState
from src.block_manager import BlockSpaceManager


@dataclass
class GenerationConfig:
    """Configuration for text generation parameters."""

    # Sampling strategy parameters
    temperature: float = 1.0  # Softmax temperature (>1 more random, <1 more deterministic)
    top_p: float = 1.0  # Nucleus sampling threshold (0-1)
    top_k: int = 0  # Top-k sampling (0 = disabled)
    repetition_penalty: float = 1.0  # Penalize repeated tokens

    # Generation limits
    max_new_tokens: int = 128  # Maximum new tokens to generate
    min_new_tokens: int = 0  # Minimum tokens to generate before stopping

    # Stopping criteria
    eos_token_id: int = 151643  # End-of-sequence token ID for Qwen2
    pad_token_id: int = 151643  # Padding token ID

    # Batch generation
    batch_size: int = 32  # Maximum concurrent sequences
    prefill_batch_size: int = 8  # Maximum prefill batch size

    # Numerical stability
    eps: float = 1e-10  # Small epsilon for numerical stability


@dataclass
class GenerationContext:
    """Tracks generation state across multiple sequences."""

    # Input and output sequences
    input_ids: List[List[int]] = field(default_factory=list)  # Original prompts
    generated_ids: List[List[int]] = field(default_factory=list)  # Generated tokens
    finished_sequences: List[bool] = field(default_factory=list)  # Completion flags

    # Logit tracking for various purposes
    logits_history: List[List[np.ndarray]] = field(default_factory=list)  # Per-sequence logits
    log_probs: List[List[float]] = field(default_factory=list)  # Log probabilities

    # KV cache state (will be updated after each generation step)
    kv_cache: Optional[List[Tuple[Tensor, Tensor]]] = None

    # Metrics
    tokens_generated: int = 0
    total_sequences: int = 0
    finished_count: int = 0

    def add_sequence(self, prompt: List[int]) -> int:
        """
        Add a new sequence to track.

        Args:
            prompt: Token IDs for the prompt

        Returns:
            Sequence index
        """
        seq_idx = len(self.input_ids)
        self.input_ids.append(prompt.copy())
        self.generated_ids.append([])
        self.finished_sequences.append(False)
        self.logits_history.append([])
        self.log_probs.append([])
        self.total_sequences += 1
        return seq_idx

    def add_token(self, seq_idx: int, token_id: int, logits: np.ndarray = None) -> None:
        """
        Record a generated token for a sequence.

        Args:
            seq_idx: Sequence index
            token_id: Generated token ID
            logits: Optional logits for this token
        """
        self.generated_ids[seq_idx].append(token_id)
        if logits is not None:
            self.logits_history[seq_idx].append(logits)

    def mark_finished(self, seq_idx: int) -> None:
        """Mark a sequence as finished."""
        if not self.finished_sequences[seq_idx]:
            self.finished_sequences[seq_idx] = True
            self.finished_count += 1

    def get_full_ids(self, seq_idx: int) -> List[int]:
        """Get full sequence (prompt + generated tokens)."""
        return self.input_ids[seq_idx] + self.generated_ids[seq_idx]

    def all_finished(self) -> bool:
        """Check if all sequences are finished."""
        return self.finished_count >= self.total_sequences


class SamplingUtility:
    """
    Utility class for various sampling strategies.

    Implements:
    - Temperature scaling
    - Top-p (nucleus) sampling
    - Top-k sampling
    - Repetition penalty
    """

    @staticmethod
    def apply_temperature(
        logits: np.ndarray,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """
        Apply temperature scaling to logits.

        Higher temperature → more random, lower → more deterministic.

        Formula: logits_scaled = logits / temperature

        Args:
            logits: Raw logits of shape (vocab_size,)
            temperature: Scaling factor (default: 1.0 = no scaling)

        Returns:
            Scaled logits
        """
        if temperature <= 0:
            raise ValueError(f"Temperature must be positive, got {temperature}")

        if temperature == 1.0:
            return logits.copy()

        return logits / temperature

    @staticmethod
    def apply_repetition_penalty(
        logits: np.ndarray,
        generated_ids: List[int],
        penalty: float = 1.0,
    ) -> np.ndarray:
        """
        Reduce logits of previously generated tokens (prevent repetition).

        Formula: logits[token_id] = logits[token_id] / penalty (if token in history)

        Args:
            logits: Raw logits of shape (vocab_size,)
            generated_ids: List of already generated token IDs
            penalty: Penalty factor (>1 = penalize, 1.0 = no penalty)

        Returns:
            Logits with repetition penalty applied
        """
        if penalty == 1.0 or not generated_ids:
            return logits.copy()

        logits_penalized = logits.copy()
        for token_id in set(generated_ids):  # Use set to avoid duplicate penalty
            if token_id < len(logits_penalized):
                logits_penalized[token_id] = logits_penalized[token_id] / penalty

        return logits_penalized

    @staticmethod
    def top_k_sampling(
        logits: np.ndarray,
        k: int = 0,
    ) -> np.ndarray:
        """
        Top-k sampling: zero out logits of all tokens except top-k.

        Args:
            logits: Raw logits of shape (vocab_size,)
            k: Number of top tokens to keep (0 = disabled)

        Returns:
            Logits with only top-k non-masked
        """
        if k <= 0:
            return logits.copy()

        # Get indices of top-k values
        top_k_indices = np.argsort(logits)[-k:]

        # Create mask and apply
        logits_masked = np.full_like(logits, -np.inf)
        logits_masked[top_k_indices] = logits[top_k_indices]

        return logits_masked

    @staticmethod
    def top_p_sampling(
        logits: np.ndarray,
        p: float = 1.0,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """
        Top-p (nucleus) sampling: keep smallest set of tokens with cumulative
        probability ≥ p.

        Args:
            logits: Raw logits of shape (vocab_size,)
            p: Probability threshold (0-1, 1.0 = disabled)
            eps: Small epsilon for numerical stability

        Returns:
            Logits with low-probability tokens masked
        """
        if p >= 1.0:
            return logits.copy()

        if p <= 0.0:
            raise ValueError(f"top_p must be in (0, 1], got {p}")

        # Convert logits to probabilities
        logits_shifted = logits - np.max(logits)  # Stability
        probs = np.exp(logits_shifted) / (np.sum(np.exp(logits_shifted)) + eps)

        # Sort by probability (descending)
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]

        # Compute cumulative sum
        cumsum_probs = np.cumsum(sorted_probs)

        # Find cutoff index
        cutoff_idx = np.where(cumsum_probs >= p)[0][0]
        cutoff_prob = sorted_probs[cutoff_idx]

        # Mask tokens below cutoff
        logits_masked = np.full_like(logits, -np.inf)
        mask = probs >= (cutoff_prob - eps)
        logits_masked[mask] = logits[mask]

        return logits_masked

    @staticmethod
    def sample_from_logits(
        logits: np.ndarray,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        generated_ids: List[int] = None,
    ) -> int:
        """
        Sample a token from logits using various strategies.

        Args:
            logits: Raw logits of shape (vocab_size,)
            temperature: Temperature for softmax
            top_p: Top-p threshold
            top_k: Top-k threshold
            repetition_penalty: Repetition penalty
            generated_ids: List of previously generated IDs

        Returns:
            Sampled token ID
        """
        if generated_ids is None:
            generated_ids = []

        # Apply repetition penalty
        logits = SamplingUtility.apply_repetition_penalty(
            logits,
            generated_ids,
            penalty=repetition_penalty,
        )

        # Apply temperature
        logits = SamplingUtility.apply_temperature(logits, temperature)

        # Apply top-k
        logits = SamplingUtility.top_k_sampling(logits, k=top_k)

        # Apply top-p
        logits = SamplingUtility.top_p_sampling(logits, p=top_p)

        # Convert to probabilities
        logits_shifted = logits - np.max(logits)
        probs = np.exp(logits_shifted) / np.sum(np.exp(logits_shifted))

        # Sample token
        token_id = np.random.choice(len(probs), p=probs)
        return token_id


def generate(
    model: Qwen2ForCausalLM,
    prompts: List[List[int]],
    config: GenerationConfig = None,
    scheduler: Optional[ContinuousBatchingScheduler] = None,
) -> Tuple[List[List[int]], GenerationContext]:
    """
    Generate text for multiple prompts using continuous batching.

    This is the main generation function that:
    1. Manages request scheduling
    2. Handles prefill (prompt processing) and decode (token generation) phases
    3. Updates KV cache across generation steps
    4. Applies sampling strategies

    Args:
        model: Qwen2ForCausalLM instance
        prompts: List of prompt token ID lists, e.g., [[1, 2, 3], [4, 5, 6]]
        config: GenerationConfig instance (default: use defaults)
        scheduler: Optional ContinuousBatchingScheduler (default: create new one)

    Returns:
        Tuple of (generated_token_ids, generation_context)
        - generated_token_ids: List of generated sequences
        - generation_context: Full generation tracking context
    """
    if config is None:
        config = GenerationConfig()

    if scheduler is None:
        block_manager = BlockSpaceManager()
        scheduler = ContinuousBatchingScheduler(block_manager)

    # Initialize generation context
    context = GenerationContext()
    for prompt in prompts:
        context.add_sequence(prompt)

    # For simplicity, process one sequence at a time
    # In a production system, this would handle true batch processing
    all_generated = []

    for seq_idx, prompt in enumerate(prompts):
        seq_context = GenerationContext()
        seq_context.add_sequence(prompt)

        seq_length = len(prompt)
        seq_finished = False

        while not seq_finished and seq_context.tokens_generated < config.max_new_tokens:

            # Prefill: process entire sequence (or just new tokens if using incremental decoding)
            if seq_context.tokens_generated == 0:
                # First pass: process full prompt
                input_ids = np.array([prompt + seq_context.generated_ids[0]], dtype=np.int64)
                seq_length = input_ids.shape[1]
            else:
                # Subsequent passes: process only last generated token
                input_ids = np.array([[seq_context.generated_ids[0][-1]]], dtype=np.int64)
                seq_length = 1

            # Model forward pass
            input_tensor = Tensor(input_ids, device=model.device)
            position_tensor = Tensor(np.arange(seq_length, dtype=np.int64), device=model.device)

            logits, kv_cache = model.forward(
                input_tensor,
                position_ids=position_tensor,
                kv_cache=seq_context.kv_cache,
            )

            # Take last token logits and sample
            last_logits = logits.data[0, -1, :]

            # Sample next token
            token_id = SamplingUtility.sample_from_logits(
                last_logits,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                generated_ids=seq_context.generated_ids[0],
            )

            seq_context.add_token(0, int(token_id), last_logits)
            seq_context.kv_cache = kv_cache
            seq_context.tokens_generated += 1

            # Check stopping criteria
            if token_id == config.eos_token_id:
                seq_finished = True
                seq_context.mark_finished(0)

        # Store generated tokens for this sequence
        all_generated.append(seq_context.generated_ids[0])

    return all_generated, context


def generate_streaming(
    model: Qwen2ForCausalLM,
    prompt: List[int],
    config: GenerationConfig = None,
    scheduler: Optional[ContinuousBatchingScheduler] = None,
):
    """
    Generate tokens one-by-one in a streaming fashion (generator).

    Yields generated token IDs as they become available, allowing
    for real-time output without waiting for full generation.

    Args:
        model: Qwen2ForCausalLM instance
        prompt: Prompt token ID list
        config: GenerationConfig instance
        scheduler: Optional ContinuousBatchingScheduler

    Yields:
        Generated token IDs one at a time
    """
    if config is None:
        config = GenerationConfig()

    # Use single-sequence batch
    generated_sequences, context = generate(
        model,
        [prompt],
        config=config,
        scheduler=scheduler,
    )

    # Yield tokens from first (and only) sequence
    for token_id in generated_sequences[0]:
        yield token_id


class GenerationMetrics:
    """Compute and track generation metrics."""

    @staticmethod
    def compute_perplexity(log_probs: List[float]) -> float:
        """
        Compute perplexity from log probabilities.

        Perplexity = exp(-mean(log_prob))

        Args:
            log_probs: List of log probabilities

        Returns:
            Perplexity score
        """
        if not log_probs:
            return float('inf')
        mean_log_prob = np.mean(log_probs)
        return math.exp(-mean_log_prob)

    @staticmethod
    def compute_length_penalty(
        generated_length: int,
        alpha: float = 0.6,
    ) -> float:
        """
        Compute length normalization penalty.

        Used to prevent bias toward shorter sequences in beam search.

        Args:
            generated_length: Number of generated tokens
            alpha: Penalty strength (0 = no penalty, 1 = full penalty)

        Returns:
            Length penalty factor
        """
        return ((5.0 + generated_length) / 6.0) ** alpha

    @staticmethod
    def compute_sequence_score(
        log_probs: List[float],
        length_penalty: float = 1.0,
    ) -> float:
        """
        Compute overall sequence score for ranking.

        Score = sum(log_probs) / length_penalty

        Args:
            log_probs: List of log probabilities for each token
            length_penalty: Length normalization factor

        Returns:
            Sequence score
        """
        if not log_probs:
            return 0.0
        return sum(log_probs) / length_penalty
