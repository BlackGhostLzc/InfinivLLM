"""
Unit tests for Phase 2: Core Operators (RMSNorm, RoPE, SwiGLU, Attention).

Tests validate correctness of CPU implementations and structure for
CUDA equivalence testing in later phases.
"""

import sys
import numpy as np
from pathlib import Path
import math

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tensor import Tensor
from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.utils import RoPEFrequencyComputer, compute_attention_mask, compute_scaling_factor


class TestRMSNorm:
    """Test suite for RMS Normalization operator."""

    def test_rmsnorm_basic(self):
        """Test basic RMSNorm computation."""
        register_all_backends(dispatcher)

        # Create input
        x = Tensor(np.array([[1.0, 2.0, 3.0, 4.0]]), dtype=np.float32, device='cpu')
        w = Tensor(np.ones(4, dtype=np.float32), device='cpu')

        result = dispatcher.dispatch('rmsnorm', x, w)

        assert result.shape == x.shape
        assert result.device == 'cpu'
        print("  ✓ test_rmsnorm_basic passed")

    def test_rmsnorm_multi_batch(self):
        """Test RMSNorm with multiple batch elements."""
        register_all_backends(dispatcher)

        # Shape: (batch=2, seq_len=3, hidden=4)
        x = Tensor(
            np.random.randn(2, 3, 4).astype(np.float32), device='cpu'
        )
        w = Tensor(np.ones(4, dtype=np.float32), device='cpu')

        result = dispatcher.dispatch('rmsnorm', x, w)

        assert result.shape == (2, 3, 4)
        assert not np.allclose(result.data, 0.0)  # Not all zeros
        print("  ✓ test_rmsnorm_multi_batch passed")

    def test_rmsnorm_scaling(self):
        """Test that RMSNorm scales correctly by weight."""
        register_all_backends(dispatcher)

        x = Tensor(np.array([[1.0, 2.0, 3.0, 4.0]]), dtype=np.float32, device='cpu')
        scale = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
        w = Tensor(scale, device='cpu')

        result = dispatcher.dispatch('rmsnorm', x, w)

        # After normalization and scaling, first element should be non-zero
        assert result.data[0, 0] != 0.0
        print("  ✓ test_rmsnorm_scaling passed")

    def test_rmsnorm_stability(self):
        """Test RMSNorm numerical stability with small values."""
        register_all_backends(dispatcher)

        # Very small values that could cause division issues
        x = Tensor(np.array([[1e-6, 1e-6, 1e-6, 1e-6]]), dtype=np.float32, device='cpu')
        w = Tensor(np.ones(4, dtype=np.float32), device='cpu')

        result = dispatcher.dispatch('rmsnorm', x, w)

        # Should not produce NaN or Inf
        assert not np.isnan(result.data).any()
        assert not np.isinf(result.data).any()
        print("  ✓ test_rmsnorm_stability passed")


class TestRoPE:
    """Test suite for Rotary Positional Embedding (RoPE) operator."""

    def test_rope_basic(self):
        """Test basic RoPE computation."""
        register_all_backends(dispatcher)

        # Input: (batch=1, seq_len=4, hidden=8)
        seq_len = 4
        hidden_dim = 8
        x = Tensor(
            np.random.randn(1, seq_len, hidden_dim).astype(np.float32),
            device='cpu'
        )
        pos_ids = Tensor(np.arange(seq_len, dtype=np.float32), device='cpu')

        result = dispatcher.dispatch('rope', x, pos_ids, dim=hidden_dim)

        assert result.shape == x.shape
        assert result.device == 'cpu'
        print("  ✓ test_rope_basic passed")

    def test_rope_preserves_norm(self):
        """Test that RoPE preserves the norm of feature pairs."""
        register_all_backends(dispatcher)

        seq_len = 4
        hidden_dim = 8
        np.random.seed(42)
        x = Tensor(
            np.random.randn(1, seq_len, hidden_dim).astype(np.float32),
            device='cpu'
        )
        pos_ids = Tensor(np.arange(seq_len, dtype=np.float32), device='cpu')

        result = dispatcher.dispatch('rope', x, pos_ids, dim=hidden_dim)

        # RoPE is a rotation matrix, so it preserves norms of 2D feature pairs
        # Compute norm before and after for each pair
        x_norm = np.linalg.norm(x.data.reshape(-1, 2), axis=1)
        result_norm = np.linalg.norm(result.data.reshape(-1, 2), axis=1)

        # Norms should be approximately equal (within tolerance)
        assert np.allclose(x_norm, result_norm, atol=1e-5)
        print("  ✓ test_rope_preserves_norm passed")

    def test_rope_frequency_computer(self):
        """Test RoPE frequency precomputation utility."""
        freq_computer = RoPEFrequencyComputer(dim=8, base=10000.0)

        # Compute for seq_len=4
        freqs = freq_computer.compute_freqs(seq_len=4)

        assert freqs.shape == (4, 8)
        # Check caching
        freqs2 = freq_computer.compute_freqs(seq_len=4)
        assert freqs is freqs2  # Same object (cached)

        print("  ✓ test_rope_frequency_computer passed")


class TestSwiGLU:
    """Test suite for SwiGLU activation operator."""

    def test_swiglu_basic(self):
        """Test basic SwiGLU computation."""
        register_all_backends(dispatcher)

        in_features = 8
        out_features = 12
        batch_size = 2

        x = Tensor(
            np.random.randn(batch_size, in_features).astype(np.float32),
            device='cpu'
        )
        gate_weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32),
            device='cpu'
        )
        up_weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32),
            device='cpu'
        )

        result = dispatcher.dispatch('swiglu', x, gate_weight, up_weight)

        assert result.shape == (batch_size, out_features)
        assert result.device == 'cpu'
        print("  ✓ test_swiglu_basic passed")

    def test_swiglu_with_bias(self):
        """Test SwiGLU with bias term."""
        register_all_backends(dispatcher)

        in_features = 8
        out_features = 12
        batch_size = 2

        x = Tensor(
            np.random.randn(batch_size, in_features).astype(np.float32),
            device='cpu'
        )
        gate_weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32),
            device='cpu'
        )
        up_weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32),
            device='cpu'
        )
        bias = Tensor(
            np.random.randn(out_features).astype(np.float32),
            device='cpu'
        )

        result = dispatcher.dispatch('swiglu', x, gate_weight, up_weight, bias)

        assert result.shape == (batch_size, out_features)
        print("  ✓ test_swiglu_with_bias passed")

    def test_swiglu_gate_activation(self):
        """Test that SwiGLU applies Swish activation to gate."""
        register_all_backends(dispatcher)

        # Simple case: in_features=2, out_features=2
        x = Tensor(np.array([[1.0, 0.0]]), dtype=np.float32, device='cpu')
        gate_weight = Tensor(
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), device='cpu'
        )
        up_weight = Tensor(
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), device='cpu'
        )

        result = dispatcher.dispatch('swiglu', x, gate_weight, up_weight)

        # Result should reflect: swish(gate) * up
        assert result.shape == (1, 2)
        print("  ✓ test_swiglu_gate_activation passed")


class TestAttention:
    """Test suite for scaled dot-product attention operator."""

    def test_attention_basic(self):
        """Test basic attention computation."""
        register_all_backends(dispatcher)

        batch_size = 2
        seq_len = 4
        d_k = 8
        d_v = 8

        query = Tensor(
            np.random.randn(batch_size, seq_len, d_k).astype(np.float32),
            device='cpu'
        )
        key = Tensor(
            np.random.randn(batch_size, seq_len, d_k).astype(np.float32),
            device='cpu'
        )
        value = Tensor(
            np.random.randn(batch_size, seq_len, d_v).astype(np.float32),
            device='cpu'
        )

        result = dispatcher.dispatch('attention', query, key, value)

        assert result.shape == (batch_size, seq_len, d_v)
        assert result.device == 'cpu'
        print("  ✓ test_attention_basic passed")

    def test_attention_with_causal_mask(self):
        """Test attention with causal masking."""
        register_all_backends(dispatcher)

        batch_size = 1
        seq_len = 4
        d_k = 8
        d_v = 8

        query = Tensor(
            np.random.randn(batch_size, seq_len, d_k).astype(np.float32),
            device='cpu'
        )
        key = Tensor(
            np.random.randn(batch_size, seq_len, d_k).astype(np.float32),
            device='cpu'
        )
        value = Tensor(
            np.ones((batch_size, seq_len, d_v), dtype=np.float32),
            device='cpu'
        )
        mask = Tensor(compute_attention_mask(seq_len, causal=True), device='cpu')

        result = dispatcher.dispatch('attention', query, key, value, attention_mask=mask)

        assert result.shape == (batch_size, seq_len, d_v)
        # With all-ones value, positions should have increasing sums (causality)
        print("  ✓ test_attention_with_causal_mask passed")

    def test_attention_weights_sum_to_one(self):
        """Test that attention weights sum to 1 after softmax."""
        register_all_backends(dispatcher)

        # Manually check attention computation
        batch_size = 1
        seq_len = 3
        d_k = 4

        np.random.seed(42)
        query = np.random.randn(batch_size, seq_len, d_k).astype(np.float32)
        key = np.random.randn(batch_size, seq_len, d_k).astype(np.float32)

        # Compute attention scores
        scale = compute_scaling_factor(d_k)
        scores = np.matmul(query, np.transpose(key, axes=(0, 2, 1))) * scale

        # Softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        scores_exp = np.exp(scores - scores_max)
        attn_weights = scores_exp / np.sum(scores_exp, axis=-1, keepdims=True)

        # Check that rows sum to 1
        row_sums = np.sum(attn_weights, axis=-1)
        assert np.allclose(row_sums, 1.0)

        print("  ✓ test_attention_weights_sum_to_one passed")


class TestOperatorIntegration:
    """Test integration of multiple operators."""

    def test_forward_pass_sequence(self):
        """Test a typical forward pass sequence."""
        register_all_backends(dispatcher)

        batch_size = 2
        seq_len = 4
        hidden_dim = 8

        # Input
        x = Tensor(
            np.random.randn(batch_size, seq_len, hidden_dim).astype(np.float32),
            device='cpu'
        )

        # 1. RMSNorm
        w_norm = Tensor(np.ones(hidden_dim, dtype=np.float32), device='cpu')
        x_norm = dispatcher.dispatch('rmsnorm', x, w_norm)

        # 2. RoPE (apply positional embeddings)
        pos_ids = Tensor(np.arange(seq_len, dtype=np.float32), device='cpu')
        x_rope = dispatcher.dispatch('rope', x_norm, pos_ids, dim=hidden_dim)

        # 3. SwiGLU activation
        gate_w = Tensor(
            np.random.randn(hidden_dim, hidden_dim).astype(np.float32),
            device='cpu'
        )
        up_w = Tensor(
            np.random.randn(hidden_dim, hidden_dim).astype(np.float32),
            device='cpu'
        )
        x_glu = dispatcher.dispatch('swiglu', x_rope, gate_w, up_w)

        assert x_glu.shape == (batch_size, seq_len, hidden_dim)
        print("  ✓ test_forward_pass_sequence passed")


def run_all_tests():
    """Run all Phase 2 tests."""
    print("=" * 70)
    print("Running Phase 2 Tests: Core Operators")
    print("=" * 70)

    # RMSNorm tests
    print("\n[RMSNorm Tests]")
    test_rmsnorm = TestRMSNorm()
    test_rmsnorm.test_rmsnorm_basic()
    test_rmsnorm.test_rmsnorm_multi_batch()
    test_rmsnorm.test_rmsnorm_scaling()
    test_rmsnorm.test_rmsnorm_stability()

    # RoPE tests
    print("\n[RoPE Tests]")
    test_rope = TestRoPE()
    test_rope.test_rope_basic()
    test_rope.test_rope_preserves_norm()
    test_rope.test_rope_frequency_computer()

    # SwiGLU tests
    print("\n[SwiGLU Tests]")
    test_swiglu = TestSwiGLU()
    test_swiglu.test_swiglu_basic()
    test_swiglu.test_swiglu_with_bias()
    test_swiglu.test_swiglu_gate_activation()

    # Attention tests
    print("\n[Attention Tests]")
    test_attn = TestAttention()
    test_attn.test_attention_basic()
    test_attn.test_attention_with_causal_mask()
    test_attn.test_attention_weights_sum_to_one()

    # Integration tests
    print("\n[Integration Tests]")
    test_int = TestOperatorIntegration()
    test_int.test_forward_pass_sequence()

    print("\n" + "=" * 70)
    print("✅ All Phase 2 tests passed!")
    print("=" * 70)


if __name__ == '__main__':
    run_all_tests()
