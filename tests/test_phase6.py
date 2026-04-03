"""
Unit tests for Phase 6: End-to-End Pipeline.

Tests cover:
- Inference engine initialization
- Request queuing and batching
- Metrics collection
- End-to-end generation
- Performance benchmarking
"""

import sys
import numpy as np
from pathlib import Path
import time

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.model import Qwen2Config, Qwen2ForCausalLM
from src.inference_engine import (
    InferenceRequest,
    InferenceEngine,
    InferenceMetrics,
    create_engine_from_config,
    benchmark_inference,
)


class TestInferenceRequest:
    """Test suite for InferenceRequest."""

    def test_request_creation(self):
        """Test basic request creation."""
        prompt = [1, 2, 3, 4, 5]
        request = InferenceRequest(
            request_id="test_001",
            prompt=prompt,
            max_new_tokens=50,
        )

        assert request.request_id == "test_001"
        assert request.prompt == prompt
        assert request.max_new_tokens == 50
        print("  ✓ test_request_creation passed")

    def test_request_with_sampling_params(self):
        """Test request with custom sampling parameters."""
        request = InferenceRequest(
            request_id="test_002",
            prompt=[1, 2, 3],
            max_new_tokens=100,
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.2,
        )

        assert request.temperature == 0.8
        assert request.top_p == 0.95
        assert request.top_k == 50
        assert request.repetition_penalty == 1.2
        print("  ✓ test_request_with_sampling_params passed")


class TestInferenceMetrics:
    """Test suite for InferenceMetrics."""

    def test_metrics_initialization(self):
        """Test metrics initialization."""
        metrics = InferenceMetrics()

        assert metrics.total_requests == 0
        assert metrics.completed_requests == 0
        assert metrics.total_tokens_generated == 0
        assert metrics.total_time == 0.0
        print("  ✓ test_metrics_initialization passed")

    def test_metrics_throughput(self):
        """Test throughput calculation."""
        metrics = InferenceMetrics()
        metrics.total_tokens_generated = 1000
        metrics.total_time = 10.0

        throughput = metrics.compute_throughput()
        assert abs(throughput - 100.0) < 0.01  # 100 tokens/sec
        print("  ✓ test_metrics_throughput passed")

    def test_metrics_latency(self):
        """Test latency calculation."""
        metrics = InferenceMetrics()
        metrics.request_latencies = [10.0, 20.0, 30.0]  # ms

        avg_latency = metrics.compute_avg_latency()
        assert abs(avg_latency - 20.0) < 0.01  # 20 ms average
        print("  ✓ test_metrics_latency passed")


class TestInferenceEngine:
    """Test suite for InferenceEngine."""

    def test_engine_initialization(self):
        """Test engine initialization."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)

        engine = InferenceEngine(model, batch_size=8)

        assert engine.model == model
        assert engine.batch_size == 8
        assert engine.metrics.total_requests == 0
        print("  ✓ test_engine_initialization passed")

    def test_add_single_request(self):
        """Test adding a single request."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)
        engine = InferenceEngine(model)

        request = InferenceRequest(
            request_id="req_001",
            prompt=[1, 2, 3],
            max_new_tokens=10,
        )

        engine.add_request(request)

        assert len(engine.request_queue) == 1
        assert engine.metrics.total_requests == 1
        print("  ✓ test_add_single_request passed")

    def test_add_multiple_requests(self):
        """Test adding multiple requests."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)
        engine = InferenceEngine(model)

        requests = [
            InferenceRequest(request_id=f"req_{i}", prompt=[i, i + 1], max_new_tokens=10)
            for i in range(5)
        ]

        engine.add_requests(requests)

        assert len(engine.request_queue) == 5
        assert engine.metrics.total_requests == 5
        print("  ✓ test_add_multiple_requests passed")

    def test_process_batch(self):
        """Test processing a batch of requests."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)
        engine = InferenceEngine(model, batch_size=3)

        # Add requests
        for i in range(3):
            request = InferenceRequest(
                request_id=f"req_{i:03d}",
                prompt=[1, 2],
                max_new_tokens=2,
                temperature=0.1,
            )
            engine.add_request(request)

        # Process batch
        completed_ids, results = engine.process_batch()

        assert len(completed_ids) == 3
        assert len(results) == 3
        assert engine.metrics.completed_requests == 3
        assert engine.metrics.total_tokens_generated > 0
        print("  ✓ test_process_batch passed")

    def test_process_all(self):
        """Test processing all requests."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)
        engine = InferenceEngine(model, batch_size=2)

        # Add multiple requests
        num_requests = 5
        for i in range(num_requests):
            request = InferenceRequest(
                request_id=f"req_{i:03d}",
                prompt=[1, 2],
                max_new_tokens=2,
            )
            engine.add_request(request)

        # Process all
        results = engine.process_all()

        assert len(results) == num_requests
        assert engine.metrics.completed_requests == num_requests
        assert len(engine.request_queue) == 0
        print("  ✓ test_process_all passed")

    def test_get_result(self):
        """Test retrieving a specific result."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)
        engine = InferenceEngine(model)

        # Add and process request
        request = InferenceRequest(
            request_id="special_req",
            prompt=[1, 2],
            max_new_tokens=2,
        )
        engine.add_request(request)
        engine.process_batch()

        # Retrieve result
        result = engine.get_result("special_req")

        assert result is not None
        assert result.request_id == "special_req"
        print("  ✓ test_get_result passed")

    def test_metrics_collection(self):
        """Test that metrics are collected correctly."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)
        engine = InferenceEngine(model)

        # Process requests
        for i in range(2):
            request = InferenceRequest(
                request_id=f"req_{i}",
                prompt=[1, 2],
                max_new_tokens=2,
            )
            engine.add_request(request)

        engine.process_all()

        metrics = engine.get_metrics()
        assert metrics.total_requests == 2
        assert metrics.completed_requests == 2
        assert metrics.total_time > 0
        assert len(metrics.request_latencies) == 2
        print("  ✓ test_metrics_collection passed")


class TestEngineCreation:
    """Test suite for engine creation utilities."""

    def test_create_engine_from_config(self):
        """Test creating engine from config."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=256,
        )

        engine = create_engine_from_config(config, batch_size=8)

        assert isinstance(engine, InferenceEngine)
        assert engine.batch_size == 8
        assert engine.model is not None
        print("  ✓ test_create_engine_from_config passed")


class TestBenchmarking:
    """Test suite for benchmarking utilities."""

    def test_benchmark_small_workload(self):
        """Test benchmarking with small workload."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )

        engine = create_engine_from_config(config, batch_size=2)

        # Run small benchmark
        metrics = benchmark_inference(
            engine,
            num_requests=2,
            prompt_length=3,
            max_new_tokens=2,
            batch_size=2,
        )

        assert metrics.total_requests == 2
        assert metrics.completed_requests == 2
        assert metrics.compute_throughput() > 0
        print("  ✓ test_benchmark_small_workload passed")


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_complete_inference_pipeline(self):
        """Test complete inference pipeline."""
        register_all_backends(dispatcher)

        # Setup
        config = Qwen2Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        engine = create_engine_from_config(config, batch_size=2)

        # Create requests
        requests = [
            InferenceRequest(
                request_id=f"e2e_req_{i}",
                prompt=[1, 2, 3],
                max_new_tokens=5,
                temperature=0.7,
                top_p=0.9,
            )
            for i in range(3)
        ]

        # Process
        engine.add_requests(requests)
        results = engine.process_all()

        # Verify
        assert len(results) == 3
        for result in results:
            assert result.total_tokens > 0
            assert result.time_elapsed > 0
            assert len(result.generated_tokens) > 0

        # Check metrics
        metrics = engine.get_metrics()
        assert metrics.completed_requests == 3
        assert metrics.total_tokens_generated > 0

        print("  ✓ test_complete_inference_pipeline passed")


# ============================================================================
# Main test runner
# ============================================================================

def run_all_tests():
    """Run all Phase 6 tests."""
    test_classes = [
        TestInferenceRequest,
        TestInferenceMetrics,
        TestInferenceEngine,
        TestEngineCreation,
        TestBenchmarking,
        TestEndToEnd,
    ]

    total_tests = 0
    passed_tests = 0

    print("\n" + "=" * 70)
    print("PHASE 6: END-TO-END PIPELINE TEST SUITE")
    print("=" * 70 + "\n")

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        test_instance = test_class()

        # Get all test methods
        test_methods = [method for method in dir(test_instance) if method.startswith("test_")]

        for test_method in test_methods:
            total_tests += 1
            try:
                getattr(test_instance, test_method)()
                passed_tests += 1
            except Exception as e:
                print(f"  ✗ {test_method} failed: {str(e)}")

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed_tests}/{total_tests} tests passed")
    print("=" * 70 + "\n")

    if passed_tests == total_tests:
        print("🎉 ALL TESTS PASSED!")
    else:
        print(f"⚠️  {total_tests - passed_tests} test(s) failed")

    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
