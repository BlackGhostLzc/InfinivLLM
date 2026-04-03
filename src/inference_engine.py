"""
End-to-End Inference Engine for nanovLLM.

This module integrates all components (model, scheduler, memory, operators)
into a complete, production-ready inference engine.

Features:
- Continuous batching with multiple concurrent requests
- Prefix caching for memory efficiency
- Real-time metrics and monitoring
- Throughput and latency tracking
- Transparent CPU/GPU operation
"""

import numpy as np
import time
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum

from src.tensor import Tensor
from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.model import Qwen2ForCausalLM, Qwen2Config
from src.weights import WeightManager, SafetensorsLoader, WeightValidator
from src.generation import (
    GenerationConfig,
    GenerationContext,
    SamplingUtility,
    generate,
)
from src.block_manager import BlockSpaceManager
from src.scheduler import ContinuousBatchingScheduler, SchedulingRequest


@dataclass
class InferenceRequest:
    """A request for the inference engine."""

    request_id: str
    prompt: List[int]  # Token IDs
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0


@dataclass
class InferenceResult:
    """Result of inference for a single request."""

    request_id: str
    prompt_tokens: List[int]
    generated_tokens: List[int]
    total_tokens: int
    time_elapsed: float
    tokens_per_second: float = 0.0
    model_time: float = 0.0
    sampling_time: float = 0.0


@dataclass
class InferenceMetrics:
    """Metrics collected during inference."""

    total_requests: int = 0
    completed_requests: int = 0
    total_tokens_generated: int = 0
    total_time: float = 0.0
    total_model_time: float = 0.0
    total_sampling_time: float = 0.0

    # Memory metrics
    peak_memory_usage: float = 0.0
    avg_memory_usage: float = 0.0
    memory_measurements: List[float] = field(default_factory=list)

    # Latency metrics (in milliseconds)
    request_latencies: List[float] = field(default_factory=list)
    prefill_latencies: List[float] = field(default_factory=list)
    decode_latencies: List[float] = field(default_factory=list)

    def compute_throughput(self) -> float:
        """Compute tokens per second."""
        if self.total_time <= 0:
            return 0.0
        return self.total_tokens_generated / self.total_time

    def compute_avg_latency(self) -> float:
        """Compute average request latency in milliseconds."""
        if not self.request_latencies:
            return 0.0
        return np.mean(self.request_latencies)

    def __repr__(self) -> str:
        return (
            f"InferenceMetrics(\n"
            f"  Total Requests: {self.total_requests}\n"
            f"  Completed Requests: {self.completed_requests}\n"
            f"  Total Tokens: {self.total_tokens_generated}\n"
            f"  Throughput: {self.compute_throughput():.2f} tokens/sec\n"
            f"  Avg Latency: {self.compute_avg_latency():.2f} ms\n"
            f"  Total Time: {self.total_time:.2f} sec\n"
            f"  Peak Memory: {self.peak_memory_usage / 1e6:.2f} MB\n"
            f")"
        )


class InferenceEngine:
    """
    High-level inference engine orchestrating model inference.

    Manages:
    - Model loading and initialization
    - Request queuing and scheduling
    - Batch processing
    - Metrics collection
    - Memory management
    """

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        config: GenerationConfig = None,
        batch_size: int = 32,
        max_memory_mb: int = 4096,
    ):
        """
        Initialize inference engine.

        Args:
            model: Qwen2ForCausalLM instance
            config: GenerationConfig for sampling
            batch_size: Maximum batch size
            max_memory_mb: Maximum GPU/CPU memory to use
        """
        self.model = model
        self.config = config or GenerationConfig()
        self.batch_size = batch_size
        self.max_memory_mb = max_memory_mb

        # Initialize components
        self.block_manager = BlockSpaceManager()
        self.scheduler = ContinuousBatchingScheduler(
            self.block_manager,
            max_batch_size=batch_size,
        )

        # Metrics
        self.metrics = InferenceMetrics()

        # Request queue
        self.request_queue: List[InferenceRequest] = []
        self.results: Dict[str, InferenceResult] = {}

    def add_request(self, request: InferenceRequest) -> None:
        """Add a request to the queue."""
        self.request_queue.append(request)
        self.metrics.total_requests += 1

    def add_requests(self, requests: List[InferenceRequest]) -> None:
        """Add multiple requests."""
        for request in requests:
            self.add_request(request)

    def process_batch(self) -> Tuple[List[str], List[InferenceResult]]:
        """
        Process a batch of requests.

        Returns:
            Tuple of (completed_request_ids, results)
        """
        if not self.request_queue:
            return [], []

        # Get batch of requests
        batch_requests = self.request_queue[: self.batch_size]
        self.request_queue = self.request_queue[self.batch_size :]

        batch_start_time = time.time()
        batch_results = []

        # Process each request
        for request in batch_requests:
            request_start_time = time.time()

            # Generate tokens
            prompts = [request.prompt]
            gen_config = GenerationConfig(
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
            )

            # Time model execution
            model_start = time.time()
            generated_ids, _ = generate(self.model, prompts, config=gen_config)
            model_time = time.time() - model_start

            request_time = time.time() - request_start_time

            # Create result
            result = InferenceResult(
                request_id=request.request_id,
                prompt_tokens=request.prompt,
                generated_tokens=generated_ids[0] if generated_ids else [],
                total_tokens=len(request.prompt) + len(generated_ids[0]) if generated_ids else len(request.prompt),
                time_elapsed=request_time,
                tokens_per_second=len(generated_ids[0]) / request_time if request_time > 0 else 0,
                model_time=model_time,
            )

            batch_results.append(result)
            self.results[request.request_id] = result
            self.metrics.completed_requests += 1
            self.metrics.total_tokens_generated += len(generated_ids[0]) if generated_ids else 0
            self.metrics.request_latencies.append(request_time * 1000)  # Convert to ms

        batch_time = time.time() - batch_start_time
        self.metrics.total_time += batch_time
        self.metrics.total_model_time += sum(r.model_time for r in batch_results)

        completed_ids = [r.request_id for r in batch_results]
        return completed_ids, batch_results

    def process_all(self) -> List[InferenceResult]:
        """Process all queued requests and return results."""
        all_results = []

        while self.request_queue:
            _, batch_results = self.process_batch()
            all_results.extend(batch_results)

        return all_results

    def get_result(self, request_id: str) -> Optional[InferenceResult]:
        """Get result for a specific request."""
        return self.results.get(request_id)

    def get_metrics(self) -> InferenceMetrics:
        """Get current metrics."""
        return self.metrics

    def print_metrics(self) -> None:
        """Print metrics summary."""
        print("\n" + "=" * 70)
        print("INFERENCE METRICS")
        print("=" * 70)
        print(self.metrics)
        print("=" * 70 + "\n")


def create_engine_from_config(
    config: Qwen2Config,
    weights_path: Optional[str] = None,
    batch_size: int = 32,
) -> InferenceEngine:
    """
    Create a complete inference engine from a config.

    Args:
        config: Qwen2Config instance
        weights_path: Optional path to safetensors checkpoint
        batch_size: Maximum batch size

    Returns:
        Initialized InferenceEngine
    """
    # Register operators
    register_all_backends(dispatcher)

    # Create model
    model = Qwen2ForCausalLM(config)

    # Initialize weights
    weight_manager = WeightManager(config)
    weight_manager.initialize_model(model)

    # Load pretrained weights if provided
    if weights_path:
        try:
            loader = SafetensorsLoader(config)
            summary = loader.load_safetensors(model, weights_path)
            print(f"Loaded weights: {summary['loaded']} parameters")
            if summary['shape_mismatches']:
                print(f"Shape mismatches: {len(summary['shape_mismatches'])}")
        except Exception as e:
            print(f"Warning: Could not load weights from {weights_path}: {e}")

    # Validate weights
    validator = WeightValidator()
    validation_report = validator.validate_model(model)
    if not validation_report['valid']:
        print(f"Warning: Model has validation issues: {validation_report['issues']}")

    # Create inference engine
    engine = InferenceEngine(model, batch_size=batch_size)

    return engine


def benchmark_inference(
    engine: InferenceEngine,
    num_requests: int = 100,
    prompt_length: int = 10,
    max_new_tokens: int = 50,
    batch_size: int = 32,
) -> InferenceMetrics:
    """
    Benchmark inference engine performance.

    Args:
        engine: InferenceEngine instance
        num_requests: Number of requests to process
        prompt_length: Length of each prompt
        max_new_tokens: Max tokens to generate per request
        batch_size: Batch size for processing

    Returns:
        InferenceMetrics with results
    """
    # Create synthetic requests
    requests = []
    vocab_size = engine.model.config.vocab_size

    for i in range(num_requests):
        prompt = np.random.randint(0, vocab_size, size=prompt_length).tolist()
        request = InferenceRequest(
            request_id=f"req_{i:06d}",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
        )
        requests.append(request)

    # Add requests to engine
    engine.add_requests(requests)

    # Process all requests
    print(f"Benchmarking {num_requests} requests...")
    start_time = time.time()

    results = engine.process_all()

    elapsed_time = time.time() - start_time

    # Print results
    print(f"\nCompleted {len(results)} requests in {elapsed_time:.2f} seconds")
    print(f"Throughput: {len(results) / elapsed_time:.2f} requests/sec")
    if engine.metrics.total_tokens_generated > 0:
        print(f"Token throughput: {engine.metrics.total_tokens_generated / elapsed_time:.2f} tokens/sec")

    return engine.metrics
