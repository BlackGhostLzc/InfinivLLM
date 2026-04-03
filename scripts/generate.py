#!/usr/bin/env python3
"""
Demonstration script for nanovLLM end-to-end inference.

This script demonstrates:
1. Model initialization and weight loading
2. Inference engine setup
3. Batch processing with continuous batching
4. Performance metrics collection
5. Various sampling strategies

Run with:
    python scripts/generate.py
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.model import Qwen2Config, Qwen2ForCausalLM
from src.weights import WeightManager, WeightValidator
from src.inference_engine import (
    InferenceRequest,
    create_engine_from_config,
    benchmark_inference,
)


def demo_basic_inference():
    """Demonstrate basic single-request inference."""
    print("\n" + "=" * 70)
    print("DEMO 1: Basic Single-Request Inference")
    print("=" * 70)

    # Initialize components
    register_all_backends(dispatcher)

    config = Qwen2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
    )

    engine = create_engine_from_config(config, batch_size=1)

    print(f"\nModel Config:")
    print(f"  Vocab Size: {config.vocab_size}")
    print(f"  Hidden Size: {config.hidden_size}")
    print(f"  Num Layers: {config.num_hidden_layers}")
    print(f"  Parameters: {engine.model.get_num_parameters():,}")

    # Create request
    prompt = [1, 2, 3, 4, 5]
    request = InferenceRequest(
        request_id="demo_001",
        prompt=prompt,
        max_new_tokens=10,
        temperature=1.0,
        top_p=1.0,
    )

    print(f"\nRequest:")
    print(f"  ID: {request.request_id}")
    print(f"  Prompt: {prompt}")
    print(f"  Max Tokens: {request.max_new_tokens}")
    print(f"  Temperature: {request.temperature}")

    # Process
    engine.add_request(request)
    results = engine.process_all()

    result = results[0]
    print(f"\nResult:")
    print(f"  Generated Tokens: {len(result.generated_tokens)}")
    print(f"  Total Tokens: {result.total_tokens}")
    print(f"  Time Elapsed: {result.time_elapsed:.3f}s")
    print(f"  Tokens/sec: {result.tokens_per_second:.2f}")


def demo_batch_processing():
    """Demonstrate batch processing with multiple requests."""
    print("\n" + "=" * 70)
    print("DEMO 2: Batch Processing (Continuous Batching)")
    print("=" * 70)

    register_all_backends(dispatcher)

    config = Qwen2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
    )

    engine = create_engine_from_config(config, batch_size=4)

    print(f"\nBatch Configuration:")
    print(f"  Batch Size: {engine.batch_size}")
    print(f"  Max Memory: {engine.max_memory_mb} MB")

    # Create multiple requests with different prompt lengths
    requests = [
        InferenceRequest(
            request_id=f"batch_req_{i:03d}",
            prompt=[j % 50 for j in range(3 + i)],  # Variable prompt length
            max_new_tokens=5,
            temperature=0.7,
        )
        for i in range(6)
    ]

    print(f"\nRequests:")
    for req in requests:
        print(f"  {req.request_id}: prompt_len={len(req.prompt)}, max_tokens={req.max_new_tokens}")

    # Process with continuous batching
    engine.add_requests(requests)

    print(f"\nProcessing {len(requests)} requests with batch size {engine.batch_size}...")
    results = engine.process_all()

    print(f"\nResults:")
    for result in results:
        print(f"  {result.request_id}: {len(result.generated_tokens)} tokens generated in {result.time_elapsed:.3f}s")

    # Print metrics
    metrics = engine.get_metrics()
    print(f"\nMetrics:")
    print(f"  Total Requests: {metrics.total_requests}")
    print(f"  Completed: {metrics.completed_requests}")
    print(f"  Total Time: {metrics.total_time:.3f}s")
    print(f"  Throughput: {metrics.compute_throughput():.2f} tokens/sec")
    print(f"  Avg Latency: {metrics.compute_avg_latency():.2f} ms")


def demo_sampling_strategies():
    """Demonstrate different sampling strategies."""
    print("\n" + "=" * 70)
    print("DEMO 3: Sampling Strategies")
    print("=" * 70)

    register_all_backends(dispatcher)

    config = Qwen2Config(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
    )

    engine = create_engine_from_config(config, batch_size=2)

    sampling_configs = [
        ("Greedy (T=0.1)", 0.1, 1.0, 0),
        ("Balanced (T=0.7)", 0.7, 1.0, 0),
        ("Random (T=1.5)", 1.5, 1.0, 0),
        ("Top-p (T=1.0, p=0.9)", 1.0, 0.9, 0),
        ("Top-k (T=1.0, k=10)", 1.0, 1.0, 10),
    ]

    print("\nSampling Configurations:")
    for name, temp, top_p, top_k in sampling_configs:
        request = InferenceRequest(
            request_id=name.lower().replace(" ", "_").replace("(", "").replace(")", ""),
            prompt=[1, 2, 3],
            max_new_tokens=3,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
        )
        engine.add_request(request)

        print(f"\n  {name}:")
        print(f"    Temperature: {temp}")
        print(f"    Top-p: {top_p}")
        print(f"    Top-k: {top_k}")

    # Process all
    results = engine.process_all()

    print("\n\nResults:")
    for result in results:
        print(f"  {result.request_id}")
        print(f"    Generated: {result.generated_tokens}")
        print(f"    Time: {result.time_elapsed:.3f}s")


def demo_performance_benchmark():
    """Demonstrate performance benchmarking."""
    print("\n" + "=" * 70)
    print("DEMO 4: Performance Benchmark")
    print("=" * 70)

    register_all_backends(dispatcher)

    # Small model for fast benchmarking
    config = Qwen2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=256,
    )

    engine = create_engine_from_config(config, batch_size=4)

    print(f"\nBenchmark Configuration:")
    print(f"  Model: Qwen-64D-1L")
    print(f"  Num Requests: 10")
    print(f"  Prompt Length: 5")
    print(f"  Max Tokens: 8")

    # Run benchmark
    metrics = benchmark_inference(
        engine,
        num_requests=10,
        prompt_length=5,
        max_new_tokens=8,
        batch_size=4,
    )

    # Print detailed metrics
    print(f"\n\nDetailed Metrics:")
    print(f"  Total Requests: {metrics.total_requests}")
    print(f"  Completed Requests: {metrics.completed_requests}")
    print(f"  Total Tokens: {metrics.total_tokens_generated}")
    print(f"  Total Time: {metrics.total_time:.3f}s")
    print(f"  Request Throughput: {metrics.compute_throughput() / 8:.2f} req/sec")
    print(f"  Token Throughput: {metrics.compute_throughput():.2f} tokens/sec")
    print(f"  Avg Latency: {metrics.compute_avg_latency():.2f} ms")


def demo_weight_validation():
    """Demonstrate weight validation."""
    print("\n" + "=" * 70)
    print("DEMO 5: Weight Initialization & Validation")
    print("=" * 70)

    register_all_backends(dispatcher)

    config = Qwen2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=256,
    )

    model = Qwen2ForCausalLM(config)

    # Initialize weights
    manager = WeightManager(config)
    manager.initialize_model(model)

    print(f"\nModel Initialization:")
    print(f"  Total Parameters: {model.get_num_parameters():,}")
    print(f"  Hidden Size: {config.hidden_size}")
    print(f"  Num Layers: {config.num_hidden_layers}")

    # Validate weights
    validator = WeightValidator()
    report = validator.validate_model(model)

    print(f"\nWeight Validation Report:")
    print(f"  Valid: {report['valid']}")
    print(f"  Total Parameters: {report['total_parameters']:,}")
    print(f"  NaN Count: {report['nan_count']}")
    print(f"  Inf Count: {report['inf_count']}")

    if report['issues']:
        print(f"  Issues:")
        for issue in report['issues']:
            print(f"    - {issue}")
    else:
        print(f"  ✅ No issues found!")


def main():
    """Run all demonstrations."""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "nanovLLM: End-to-End Inference Demo" + " " * 20 + "║")
    print("╚" + "=" * 68 + "╝")

    try:
        demo_basic_inference()
        demo_weight_validation()
        demo_batch_processing()
        demo_sampling_strategies()
        demo_performance_benchmark()

        print("\n" + "=" * 70)
        print("✅ All demonstrations completed successfully!")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"\n❌ Error during demonstration: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
