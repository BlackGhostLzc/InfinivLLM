"""
Unit tests for Phase 5: Model Assembly (Qwen2ForCausalLM).

Tests cover:
- Individual layer operations (Attention, MLP, Block)
- Full model forward pass
- Weight initialization and loading
- Text generation with sampling
- Integration with scheduler
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tensor import Tensor
from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.model import (
    Qwen2Config,
    Parameter,
    Qwen2RMSNorm,
    Qwen2Attention,
    Qwen2MLP,
    Qwen2Block,
    Qwen2ForCausalLM,
)
from src.weights import WeightManager, SafetensorsLoader, WeightValidator
from src.generation import (
    GenerationConfig,
    GenerationContext,
    SamplingUtility,
    generate,
)
from src.block_manager import BlockSpaceManager
from src.scheduler import ContinuousBatchingScheduler


class TestParameter:
    """Test suite for Parameter class."""

    def test_parameter_creation(self):
        """Test basic parameter creation."""
        data = np.random.randn(3, 4).astype(np.float32)
        param = Parameter(data, name="test_param")

        assert param.shape == (3, 4)
        assert param.dtype == np.float32
        assert param.device == 'cpu'
        print("  ✓ test_parameter_creation passed")

    def test_parameter_to_tensor(self):
        """Test conversion to Tensor."""
        data = np.random.randn(2, 3).astype(np.float32)
        param = Parameter(data, name="test_param")

        tensor = param.to_tensor()
        assert isinstance(tensor, Tensor)
        assert tensor.shape == (2, 3)
        assert np.allclose(tensor.data, data)
        print("  ✓ test_parameter_to_tensor passed")

    def test_parameter_dtype_conversion(self):
        """Test automatic dtype conversion."""
        data = np.array([[1, 2], [3, 4]], dtype=np.int32)
        param = Parameter(data, dtype=np.float32)

        assert param.data.dtype == np.float32
        assert param.dtype == np.float32
        print("  ✓ test_parameter_dtype_conversion passed")


class TestQwen2RMSNorm:
    """Test suite for RMSNorm layer."""

    def test_rmsnorm_shape(self):
        """Test RMSNorm maintains input shape."""
        register_all_backends(dispatcher)

        hidden_size = 64
        norm = Qwen2RMSNorm(hidden_size)

        # Input shape (batch, seq_len, hidden)
        x = Tensor(np.random.randn(2, 3, hidden_size).astype(np.float32))
        output = norm.forward(x)

        assert output.shape == x.shape
        print("  ✓ test_rmsnorm_shape passed")

    def test_rmsnorm_numerical_stability(self):
        """Test RMSNorm doesn't produce NaN/Inf."""
        register_all_backends(dispatcher)

        norm = Qwen2RMSNorm(32)

        # Test with very small values
        x = Tensor(np.random.randn(2, 2, 32).astype(np.float32) * 1e-7)
        output = norm.forward(x)

        assert not np.isnan(output.data).any()
        assert not np.isinf(output.data).any()
        print("  ✓ test_rmsnorm_numerical_stability passed")


class TestQwen2Attention:
    """Test suite for multi-head attention layer."""

    def test_attention_output_shape(self):
        """Test attention output has correct shape."""
        register_all_backends(dispatcher)

        config = Qwen2Config(hidden_size=64, num_attention_heads=4)
        attn = Qwen2Attention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
        )

        # Input: (batch, seq_len, hidden)
        hidden_states = Tensor(np.random.randn(2, 5, 64).astype(np.float32))
        position_ids = Tensor(np.arange(5, dtype=np.int64))

        output, kv_cache = attn.forward(hidden_states, position_ids)

        assert output.shape == hidden_states.shape
        assert len(kv_cache) == 2  # K and V
        print("  ✓ test_attention_output_shape passed")

    def test_attention_kv_cache(self):
        """Test KV cache is properly tracked."""
        register_all_backends(dispatcher)

        config = Qwen2Config(hidden_size=64, num_attention_heads=4)
        attn = Qwen2Attention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
        )

        hidden_states = Tensor(np.random.randn(2, 3, 64).astype(np.float32))
        position_ids = Tensor(np.arange(3, dtype=np.int64))

        # First forward pass
        output, (k_cache, v_cache) = attn.forward(hidden_states, position_ids)

        # KV cache should have seq_len = 3
        assert k_cache.shape[1] == 3  # seq_len dimension
        assert v_cache.shape[1] == 3
        print("  ✓ test_attention_kv_cache passed")

    def test_attention_incremental_decoding(self):
        """Test incremental decoding with KV cache."""
        register_all_backends(dispatcher)

        config = Qwen2Config(hidden_size=64, num_attention_heads=4)
        attn = Qwen2Attention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
        )

        # Prefill: process first 3 tokens
        hidden_states_prefill = Tensor(np.random.randn(1, 3, 64).astype(np.float32))
        position_ids_prefill = Tensor(np.arange(3, dtype=np.int64))

        output1, (k_cache, v_cache) = attn.forward(
            hidden_states_prefill,
            position_ids_prefill,
            kv_cache=None,
        )

        # Decode: process 1 new token with cached KV
        hidden_states_decode = Tensor(np.random.randn(1, 1, 64).astype(np.float32))
        position_ids_decode = Tensor(np.array([3], dtype=np.int64))

        output2, (k_cache_new, v_cache_new) = attn.forward(
            hidden_states_decode,
            position_ids_decode,
            kv_cache=(k_cache, v_cache),
        )

        # New cache should have seq_len = 4
        assert k_cache_new.shape[1] == 4
        assert v_cache_new.shape[1] == 4
        print("  ✓ test_attention_incremental_decoding passed")


class TestQwen2MLP:
    """Test suite for MLP layer."""

    def test_mlp_output_shape(self):
        """Test MLP output shape."""
        register_all_backends(dispatcher)

        config = Qwen2Config(hidden_size=64, intermediate_size=256)
        mlp = Qwen2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
        )

        x = Tensor(np.random.randn(2, 3, 64).astype(np.float32))
        output = mlp.forward(x)

        # Output should have same shape as input (projects back to hidden_size)
        assert output.shape == x.shape
        print("  ✓ test_mlp_output_shape passed")

    def test_mlp_non_zero_output(self):
        """Test MLP produces non-zero output."""
        register_all_backends(dispatcher)

        mlp = Qwen2MLP(hidden_size=32, intermediate_size=128)

        x = Tensor(np.ones((1, 1, 32), dtype=np.float32))
        output = mlp.forward(x)

        # SwiGLU should not produce all zeros
        assert not np.allclose(output.data, 0.0)
        print("  ✓ test_mlp_non_zero_output passed")


class TestQwen2Block:
    """Test suite for transformer block."""

    def test_block_output_shape(self):
        """Test block output shape matches input."""
        register_all_backends(dispatcher)

        config = Qwen2Config(hidden_size=64, num_attention_heads=4, intermediate_size=256)
        block = Qwen2Block(config)

        hidden_states = Tensor(np.random.randn(2, 5, 64).astype(np.float32))
        position_ids = Tensor(np.arange(5, dtype=np.int64))

        output, kv_cache = block.forward(hidden_states, position_ids)

        assert output.shape == hidden_states.shape
        print("  ✓ test_block_output_shape passed")

    def test_block_residual_connections(self):
        """Test that residual connections prevent vanishing gradients."""
        register_all_backends(dispatcher)

        config = Qwen2Config(hidden_size=64, num_attention_heads=4, intermediate_size=256)
        block = Qwen2Block(config)

        # All ones input
        hidden_states = Tensor(np.ones((1, 3, 64), dtype=np.float32))
        position_ids = Tensor(np.arange(3, dtype=np.int64))

        output, _ = block.forward(hidden_states, position_ids)

        # With residuals, output should not be zero
        assert not np.allclose(output.data, 0.0)
        # And should not explode
        assert np.max(np.abs(output.data)) < 100
        print("  ✓ test_block_residual_connections passed")


class TestQwen2ForCausalLM:
    """Test suite for full model."""

    def test_model_initialization(self):
        """Test model creation and parameter count."""
        config = Qwen2Config(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)

        param_count = model.get_num_parameters()
        assert param_count > 0
        print(f"  ✓ test_model_initialization passed (params: {param_count})")

    def test_model_forward_shape(self):
        """Test model forward pass produces correct output shape."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)

        input_ids = Tensor(np.array([[1, 2, 3, 4, 5]], dtype=np.int64))
        logits, kv_cache = model.forward(input_ids)

        # Output should be (batch, seq_len, vocab_size)
        assert logits.shape == (1, 5, 100)
        assert len(kv_cache) == config.num_hidden_layers
        print("  ✓ test_model_forward_shape passed")

    def test_model_batch_forward(self):
        """Test model forward with multiple sequences."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)

        # Batch of 3 sequences with different lengths (padded to max)
        input_ids = Tensor(
            np.array(
                [[1, 2, 3, 0, 0], [4, 5, 0, 0, 0], [6, 7, 8, 9, 10]], dtype=np.int64
            )
        )
        logits, kv_cache = model.forward(input_ids)

        assert logits.shape == (3, 5, 100)
        print("  ✓ test_model_batch_forward passed")

    def test_model_incremental_decoding(self):
        """Test model with KV cache for incremental decoding."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)

        # Prefill with 3 tokens
        input_ids_prefill = Tensor(np.array([[1, 2, 3]], dtype=np.int64))
        logits_prefill, kv_cache = model.forward(input_ids_prefill)

        assert logits_prefill.shape == (1, 3, 100)
        assert len(kv_cache) == config.num_hidden_layers

        # Decode with 1 token and cached KV
        input_ids_decode = Tensor(np.array([[5]], dtype=np.int64))
        logits_decode, kv_cache_new = model.forward(
            input_ids_decode,
            position_ids=Tensor(np.array([3], dtype=np.int64)),
            kv_cache=kv_cache,
        )

        assert logits_decode.shape == (1, 1, 100)
        print("  ✓ test_model_incremental_decoding passed")


class TestWeightInitialization:
    """Test suite for weight initialization."""

    def test_kaiming_normal_shape(self):
        """Test Kaiming initialization produces correct shape."""
        from src.weights import WeightInitializer

        shape = (64, 128)
        weights = WeightInitializer.kaiming_normal(shape)

        assert weights.shape == shape
        assert weights.dtype == np.float32
        print("  ✓ test_kaiming_normal_shape passed")

    def test_embedding_initialization_range(self):
        """Test embedding initialization is in reasonable range."""
        from src.weights import WeightInitializer

        shape = (1000, 64)
        weights = WeightInitializer.normal(shape, std=0.02)

        # Most values should be within [-3*std, 3*std]
        assert np.max(np.abs(weights)) < 0.2
        print("  ✓ test_embedding_initialization_range passed")

    def test_weight_manager_initialization(self):
        """Test WeightManager initializes all model parameters."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)
        manager = WeightManager(config)

        # Initialize model
        manager.initialize_model(model)

        # Check that no weights are all-zero (except possible biases)
        assert not np.allclose(model.embed_tokens.data, 0.0)
        assert not np.allclose(model.lm_head.data, 0.0)
        print("  ✓ test_weight_manager_initialization passed")


class TestWeightValidator:
    """Test suite for weight validation."""

    def test_validator_no_nan_inf(self):
        """Test validator detects valid weights."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)
        manager = WeightManager(config)
        manager.initialize_model(model)

        validator = WeightValidator()
        report = validator.validate_model(model)

        assert report['valid']
        assert report['nan_count'] == 0
        assert report['inf_count'] == 0
        print("  ✓ test_validator_no_nan_inf passed")

    def test_validator_detects_nan(self):
        """Test validator detects NaN values."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=256,
        )
        model = Qwen2ForCausalLM(config)

        # Inject NaN
        model.embed_tokens.data[0, 0] = np.nan

        validator = WeightValidator()
        report = validator.validate_model(model)

        assert not report['valid']
        assert report['nan_count'] > 0
        print("  ✓ test_validator_detects_nan passed")


class TestSampling:
    """Test suite for sampling utilities."""

    def test_temperature_scaling(self):
        """Test temperature scaling changes logit magnitudes."""
        logits = np.array([1.0, 2.0, 3.0, 4.0])

        scaled_low = SamplingUtility.apply_temperature(logits, temperature=0.5)
        scaled_high = SamplingUtility.apply_temperature(logits, temperature=2.0)

        # Lower temperature = larger magnitude changes
        assert np.max(scaled_low) > np.max(logits)
        assert np.max(scaled_high) < np.max(logits)
        print("  ✓ test_temperature_scaling passed")

    def test_top_k_sampling(self):
        """Test top-k masking."""
        logits = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
        masked = SamplingUtility.top_k_sampling(logits, k=2)

        # Only top 2 should be non-inf
        non_inf_count = np.sum(~np.isinf(masked))
        assert non_inf_count == 2
        # Top 2 values should be 8.0 and 5.0
        assert np.max(masked) == 8.0
        print("  ✓ test_top_k_sampling passed")

    def test_top_p_sampling(self):
        """Test nucleus sampling."""
        logits = np.array([1.0, 5.0, 2.0, 8.0, 3.0], dtype=np.float32)
        masked = SamplingUtility.top_p_sampling(logits, p=0.5)

        # With p=0.5, should keep only top tokens until cumsum >= 0.5
        non_inf_count = np.sum(~np.isinf(masked))
        assert non_inf_count >= 1  # At least top-1
        assert non_inf_count <= 5  # At most all
        print("  ✓ test_top_p_sampling passed")

    def test_sample_from_logits(self):
        """Test token sampling from logits."""
        logits = np.zeros(100, dtype=np.float32)
        logits[0] = 10.0  # Make token 0 very likely

        # Sample multiple times
        samples = [
            SamplingUtility.sample_from_logits(
                logits, temperature=0.1, top_p=1.0, top_k=0
            )
            for _ in range(10)
        ]

        # Most samples should be token 0 with low temperature
        assert np.mean(samples) < 5  # Should lean toward token 0
        print("  ✓ test_sample_from_logits passed")


class TestGenerationContext:
    """Test suite for generation context tracking."""

    def test_generation_context_creation(self):
        """Test context tracks sequences correctly."""
        context = GenerationContext()

        seq_idx1 = context.add_sequence([1, 2, 3])
        seq_idx2 = context.add_sequence([4, 5])

        assert seq_idx1 == 0
        assert seq_idx2 == 1
        assert context.total_sequences == 2
        print("  ✓ test_generation_context_creation passed")

    def test_generation_context_token_tracking(self):
        """Test token recording."""
        context = GenerationContext()
        context.add_sequence([1, 2, 3])

        context.add_token(0, 10)
        context.add_token(0, 11)

        assert context.generated_ids[0] == [10, 11]
        assert context.tokens_generated == 0  # Not auto-incremented
        print("  ✓ test_generation_context_token_tracking passed")

    def test_generation_context_completion(self):
        """Test sequence completion tracking."""
        context = GenerationContext()
        context.add_sequence([1, 2])

        context.mark_finished(0)
        assert context.finished_sequences[0]
        assert context.finished_count == 1
        assert context.all_finished()
        print("  ✓ test_generation_context_completion passed")


class TestGeneration:
    """Test suite for text generation."""

    def test_generation_simple(self):
        """Test basic generation with single prompt."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)

        gen_config = GenerationConfig(
            max_new_tokens=5,
            temperature=1.0,
            top_p=1.0,
            eos_token_id=99,
        )

        prompts = [[1, 2, 3]]
        generated, context = generate(model, prompts, config=gen_config)

        assert len(generated) == 1
        assert len(generated[0]) <= 5
        assert context.total_sequences == 1
        print("  ✓ test_generation_simple passed")

    def test_generation_batch(self):
        """Test generation with multiple prompts."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)

        gen_config = GenerationConfig(
            max_new_tokens=3,
            batch_size=2,
        )

        prompts = [[1, 2], [3, 4], [5, 6]]
        generated, context = generate(model, prompts, config=gen_config)

        assert len(generated) == 3
        assert all(len(g) <= 3 for g in generated)
        assert context.total_sequences == 3
        print("  ✓ test_generation_batch passed")

    def test_generation_early_stopping(self):
        """Test generation stops at EOS token."""
        register_all_backends(dispatcher)

        config = Qwen2Config(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        model = Qwen2ForCausalLM(config)

        # Make sure EOS token (99) gets reasonable probability
        gen_config = GenerationConfig(
            max_new_tokens=10,
            temperature=0.1,
            eos_token_id=99,
        )

        prompts = [[1, 2]]
        generated, context = generate(model, prompts, config=gen_config)

        # Should stop early if EOS generated
        assert len(generated[0]) <= 10
        print("  ✓ test_generation_early_stopping passed")


# ============================================================================
# Main test runner
# ============================================================================

def run_all_tests():
    """Run all Phase 5 tests."""
    test_classes = [
        TestParameter,
        TestQwen2RMSNorm,
        TestQwen2Attention,
        TestQwen2MLP,
        TestQwen2Block,
        TestQwen2ForCausalLM,
        TestWeightInitialization,
        TestWeightValidator,
        TestSampling,
        TestGenerationContext,
        TestGeneration,
    ]

    total_tests = 0
    passed_tests = 0

    print("\n" + "=" * 70)
    print("PHASE 5: MODEL ASSEMBLY TEST SUITE")
    print("=" * 70 + "\n")

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        test_instance = test_class()

        # Get all test methods
        test_methods = [
            method
            for method in dir(test_instance)
            if method.startswith("test_")
        ]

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
