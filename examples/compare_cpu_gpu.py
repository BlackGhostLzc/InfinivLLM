#!/usr/bin/env python3
"""
CPU vs GPU timing comparison for nanovLLM with real model weights.

This script benchmarks the current implementation on the same prompt using:
- CPU dispatcher kernels
- Custom CUDA dispatcher kernels

It reports:
- Prefill latency (single forward on the full prompt)
- Greedy decode latency for a small fixed number of steps
- CPU/GPU last-token logit drift on the prompt

Note: GPU timings explicitly synchronize around each measured region so the
reported latency reflects actual CUDA execution rather than queued launches.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dispatcher import dispatcher
from src.model import Qwen2Config, Qwen2ForCausalLM
from src.operators import register_cpu_ops_core
from src.operators.cuda_ops import CUDA_AVAILABLE, register_cuda_ops
from src import cuda_backend
from src.tensor import Tensor
from src.weights import SafetensorsLoader


MODEL_DIR = Path("/home/lzc/models/DeepSeek-R1-Distill-Qwen-1.5B")
BENCHMARK_QUESTION = "什么是机器学习?"
PROMPT_IDS = np.array([[106582, 102182, 100134, 30]], dtype=np.int64)
PREFILL_WARMUP_RUNS = 1
PREFILL_MEASURE_RUNS = 1
DECODE_STEPS = 5


def register_benchmark_backends() -> None:
    """Register both CPU and CUDA backends for side-by-side comparison."""
    dispatcher.ops_registry = {}
    register_cpu_ops_core(dispatcher)

    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA backend is not available for benchmarking.")

    register_cuda_ops(dispatcher)


def load_config(model_dir: Path) -> Qwen2Config:
    """Load Qwen2 config from a checkpoint directory."""
    with open(model_dir / "config.json") as f:
        config_dict = json.load(f)

    return Qwen2Config(
        vocab_size=config_dict["vocab_size"],
        hidden_size=config_dict["hidden_size"],
        num_hidden_layers=config_dict["num_hidden_layers"],
        num_attention_heads=config_dict["num_attention_heads"],
        intermediate_size=config_dict["intermediate_size"],
        num_key_value_heads=config_dict.get(
            "num_key_value_heads",
            config_dict["num_attention_heads"],
        ),
        max_position_embeddings=config_dict.get("max_position_embeddings", 2048),
    )


def load_real_model(model_dir: Path) -> Qwen2ForCausalLM:
    """Load real checkpoint weights into a model."""
    config = load_config(model_dir)
    model = Qwen2ForCausalLM(config, device="cpu")
    loader = SafetensorsLoader(config)
    summary = loader.load_safetensors(model, str(model_dir / "model.safetensors"))

    if summary["errors"]:
        raise RuntimeError(f"Weight loading errors: {summary['errors'][:3]}")
    if summary["shape_mismatches"]:
        raise RuntimeError(
            f"Weight shape mismatches: {summary['shape_mismatches'][:3]}"
        )

    return model


def benchmark_prefill(
    model: Qwen2ForCausalLM,
    prompt_ids: np.ndarray,
    device: str,
    warmup_runs: int = PREFILL_WARMUP_RUNS,
    measure_runs: int = PREFILL_MEASURE_RUNS,
) -> dict:
    """Benchmark a full-prompt forward pass on one device."""
    model.to_device(device)
    input_tensor = Tensor(prompt_ids.copy(), device=device)
    use_cuda = device.startswith("cuda")

    for _ in range(warmup_runs):
        model.forward(input_tensor)
        if use_cuda:
            cuda_backend.synchronize(device)

    times = []
    last_logits = None
    for _ in range(measure_runs):
        start = time.perf_counter()
        logits, _ = model.forward(input_tensor)
        if use_cuda:
            cuda_backend.synchronize(device)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        last_logits = logits.numpy()[0, -1].copy()

    return {
        "avg_ms": float(np.mean(times) * 1000.0),
        "min_ms": float(np.min(times) * 1000.0),
        "max_ms": float(np.max(times) * 1000.0),
        "last_logits": last_logits,
    }


def benchmark_greedy_decode(
    model: Qwen2ForCausalLM,
    prompt_ids: np.ndarray,
    device: str,
    decode_steps: int = DECODE_STEPS,
) -> dict:
    """
    Benchmark the current autoregressive loop using deterministic greedy decode.

    Greedy decode avoids sampling noise so CPU and GPU results remain comparable.
    """
    model.to_device(device)
    current_ids = prompt_ids[0].copy()
    generated_ids = []
    use_cuda = device.startswith("cuda")

    start = time.perf_counter()
    for _ in range(decode_steps):
        input_tensor = Tensor(
            np.array([current_ids], dtype=np.int64),
            device=device,
        )
        logits, _ = model.forward(input_tensor)
        if use_cuda:
            cuda_backend.synchronize(device)
        next_token = int(np.argmax(logits.numpy()[0, -1, :]))
        generated_ids.append(next_token)
        current_ids = np.append(current_ids, next_token)
    elapsed = time.perf_counter() - start

    return {
        "total_ms": float(elapsed * 1000.0),
        "per_token_ms": float((elapsed / decode_steps) * 1000.0),
        "tokens_per_sec": float(decode_steps / elapsed),
        "generated_ids": generated_ids,
    }


def format_speedup(cpu_ms: float, gpu_ms: float) -> str:
    """Format CPU/GPU speed ratio."""
    if gpu_ms <= 0:
        return "n/a"
    return f"{cpu_ms / gpu_ms:.2f}x"


def compare_cpu_gpu() -> None:
    """Run the real-weight CPU vs GPU timing comparison."""
    print("\n" + "=" * 100)
    print(" " * 22 + "nanovLLM CPU vs GPU Timing Comparison")
    print("=" * 100)
    print(f"Question: {BENCHMARK_QUESTION}")
    print(f"Prompt IDs: {PROMPT_IDS[0].tolist()}")
    print(f"Decode Steps: {DECODE_STEPS}")
    print()

    register_benchmark_backends()

    print("[1] Loading model and checkpoint...")
    load_start = time.perf_counter()
    model = load_real_model(MODEL_DIR)
    load_elapsed = time.perf_counter() - load_start
    print(f"    Model loaded in {load_elapsed:.2f}s")
    print(f"    Parameters: {model.get_num_parameters():,}")
    print()

    print("[2] Benchmarking prefill latency...")
    cpu_prefill = benchmark_prefill(model, PROMPT_IDS, "cpu")
    gpu_prefill = benchmark_prefill(model, PROMPT_IDS, "cuda:0")

    logits_diff = np.abs(cpu_prefill["last_logits"] - gpu_prefill["last_logits"])
    print(f"    CPU prefill: {cpu_prefill['avg_ms']:.2f} ms")
    print(f"    GPU prefill: {gpu_prefill['avg_ms']:.2f} ms")
    print(
        f"    Prefill speedup (CPU/GPU): "
        f"{format_speedup(cpu_prefill['avg_ms'], gpu_prefill['avg_ms'])}"
    )
    print(f"    Last-token logits max diff: {float(logits_diff.max()):.6f}")
    print(f"    Last-token logits mean diff: {float(logits_diff.mean()):.6f}")
    print()

    print("[3] Benchmarking greedy decode latency...")
    cpu_decode = benchmark_greedy_decode(model, PROMPT_IDS, "cpu")
    gpu_decode = benchmark_greedy_decode(model, PROMPT_IDS, "cuda:0")

    print(f"    CPU decode total: {cpu_decode['total_ms']:.2f} ms")
    print(f"    CPU decode per token: {cpu_decode['per_token_ms']:.2f} ms")
    print(f"    CPU throughput: {cpu_decode['tokens_per_sec']:.2f} tokens/sec")
    print()
    print(f"    GPU decode total: {gpu_decode['total_ms']:.2f} ms")
    print(f"    GPU decode per token: {gpu_decode['per_token_ms']:.2f} ms")
    print(f"    GPU throughput: {gpu_decode['tokens_per_sec']:.2f} tokens/sec")
    print()
    print(
        f"    Decode speedup (CPU/GPU): "
        f"{format_speedup(cpu_decode['total_ms'], gpu_decode['total_ms'])}"
    )
    print(f"    CPU greedy tokens: {cpu_decode['generated_ids']}")
    print(f"    GPU greedy tokens: {gpu_decode['generated_ids']}")
    print(f"    Greedy tokens identical: {cpu_decode['generated_ids'] == gpu_decode['generated_ids']}")
    print()

    print("[4] Summary")
    print(f"    Prefill CPU/GPU speedup: {format_speedup(cpu_prefill['avg_ms'], gpu_prefill['avg_ms'])}")
    print(f"    Decode CPU/GPU speedup: {format_speedup(cpu_decode['total_ms'], gpu_decode['total_ms'])}")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    try:
        compare_cpu_gpu()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
