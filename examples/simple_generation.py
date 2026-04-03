#!/usr/bin/env python3
"""
Simple Text Generation Example for nanovLLM

This script demonstrates basic text generation with output inspection.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.model import Qwen2Config, Qwen2ForCausalLM
from src.weights import WeightManager
from src.generation import GenerationConfig, SamplingUtility
from src.tensor import Tensor


def simple_generation_test():
    """Simple test of text generation."""
    print("\n" + "=" * 70)
    print("nanovLLM Text Generation Example")
    print("=" * 70)

    # Initialize
    register_all_backends(dispatcher)

    # Create small model for fast testing
    config = Qwen2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
    )

    print(f"\nModel Config:")
    print(f"  Vocab Size: {config.vocab_size}")
    print(f"  Hidden Size: {config.hidden_size}")
    print(f"  Num Layers: {config.num_hidden_layers}")
    print(f"  Num Heads: {config.num_attention_heads}")

    # Create and initialize model
    model = Qwen2ForCausalLM(config)
    manager = WeightManager(config)
    manager.initialize_model(model)

    print(f"\nModel Created:")
    print(f"  Parameters: {model.get_num_parameters():,}")

    # Test 1: Simple forward pass
    print("\n" + "-" * 70)
    print("Test 1: Simple Forward Pass")
    print("-" * 70)

    prompt_ids = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)
    input_tensor = Tensor(prompt_ids, device=model.device)

    logits, kv_cache = model.forward(input_tensor)

    print(f"\nInput Shape: {input_tensor.shape}")
    print(f"Output Logits Shape: {logits.shape}")
    print(f"First 10 logits (position 0): {logits.data[0, 0, :10]}")
    print(f"Logits range: [{logits.data.min():.3f}, {logits.data.max():.3f}]")

    # Test 2: Token sampling
    print("\n" + "-" * 70)
    print("Test 2: Token Sampling")
    print("-" * 70)

    logits_for_sampling = logits.data[0, -1, :]  # Last position
    print(f"\nSampling from logits shape: {logits_for_sampling.shape}")

    # Different sampling strategies
    sampling_configs = [
        ("Greedy (T=0.1)", 0.1, 1.0, 0),
        ("Balanced (T=0.7)", 0.7, 1.0, 0),
        ("Top-p (T=1.0, p=0.9)", 1.0, 0.9, 0),
        ("Top-k (T=1.0, k=10)", 1.0, 1.0, 10),
    ]

    generated_ids = [1, 2, 3, 4, 5]

    for name, temp, top_p, top_k in sampling_configs:
        sampled_token = SamplingUtility.sample_from_logits(
            logits_for_sampling,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=1.0,
            generated_ids=generated_ids,
        )
        prob = np.exp(logits_for_sampling[sampled_token] - logits_for_sampling.max())
        prob = prob / np.exp(logits_for_sampling - logits_for_sampling.max()).sum()

        print(f"\n  {name}")
        print(f"    Sampled Token: {sampled_token}")
        print(f"    Probability: {prob:.4f}")

    # Test 3: Multi-step generation
    print("\n" + "-" * 70)
    print("Test 3: Multi-Step Generation")
    print("-" * 70)

    print(f"\nStarting prompt: {prompt_ids[0].tolist()}")
    current_ids = prompt_ids[0].copy()

    print("\nGenerating 5 more tokens...\n")

    for step in range(5):
        # Forward pass
        input_tensor = Tensor(np.array([current_ids], dtype=np.int64), device=model.device)
        logits, kv_cache = model.forward(input_tensor)

        # Sample last token
        last_logits = logits.data[0, -1, :]
        next_token = SamplingUtility.sample_from_logits(
            last_logits,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.0,
            generated_ids=current_ids.tolist(),
        )

        # Get probability
        logits_normalized = last_logits - last_logits.max()
        probs = np.exp(logits_normalized) / np.exp(logits_normalized).sum()
        prob = probs[next_token]

        # Add to sequence
        current_ids = np.append(current_ids, next_token)

        print(f"  Step {step + 1}:")
        print(f"    Generated Token: {next_token}")
        print(f"    Probability: {prob:.4f}")
        print(f"    Full Sequence: {current_ids.tolist()}")

    print(f"\nFinal Sequence: {current_ids.tolist()}")
    print(f"Total Tokens: {len(current_ids)}")

    # Test 4: Output analysis
    print("\n" + "-" * 70)
    print("Test 4: Output Quality Checks")
    print("-" * 70)

    # Check for numerical issues
    has_nan = np.isnan(logits.data).any()
    has_inf = np.isinf(logits.data).any()

    print(f"\n✓ No NaN values: {not has_nan}")
    print(f"✓ No Inf values: {not has_inf}")

    # Check logits distribution
    logits_mean = logits.data.mean()
    logits_std = logits.data.std()
    print(f"✓ Logits Mean: {logits_mean:.4f}")
    print(f"✓ Logits Std: {logits_std:.4f}")

    # Check softmax produces valid probabilities
    last_logits = logits.data[0, -1, :]
    logits_normalized = last_logits - last_logits.max()
    probs = np.exp(logits_normalized) / np.exp(logits_normalized).sum()
    prob_sum = probs.sum()

    print(f"✓ Probabilities sum to 1.0: {abs(prob_sum - 1.0) < 1e-5}")
    print(f"  Actual sum: {prob_sum:.6f}")

    # Token distribution
    print(f"\n✓ Top 5 most likely tokens:")
    top_indices = np.argsort(probs)[-5:][::-1]
    for idx, token_idx in enumerate(top_indices):
        print(f"    {idx + 1}. Token {token_idx}: {probs[token_idx]:.4f}")

    print("\n" + "=" * 70)
    print("✅ Generation Test Complete!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    try:
        simple_generation_test()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
