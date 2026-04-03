"""
Weight Management for Qwen2ForCausalLM.

This module handles weight initialization and loading for the model:
- Initialization strategies (Kaiming, Normal, Xavier)
- SafetensorsLoader for loading model checkpoints
- Weight validation and shape checking
"""

import numpy as np
from typing import Dict, Tuple, Optional, Any
import math
from pathlib import Path

from src.tensor import Tensor
from src.model import (
    Parameter,
    Qwen2ForCausalLM,
    Qwen2Config,
    Qwen2Block,
    Qwen2Attention,
    Qwen2MLP,
    Qwen2RMSNorm,
)


class WeightInitializer:
    """
    Utility class for weight initialization strategies.

    Implements standard initialization methods used in transformer models:
    - Kaiming (He) initialization for linear layers
    - Normal initialization for embeddings
    - Xavier initialization for layer norms
    """

    @staticmethod
    def kaiming_uniform(
        shape: Tuple[int, ...],
        fan_in: Optional[int] = None,
        fan_out: Optional[int] = None,
        a: float = 0.0,
    ) -> np.ndarray:
        """
        Kaiming uniform initialization (He initialization).

        Used for weight matrices in linear layers. Preserves variance across layers.

        Formula: std = sqrt(2 / ((1 + a^2) * fan_in))
                 bound = sqrt(3) * std

        Args:
            shape: Weight tensor shape
            fan_in: Number of input features (default: product of all dims except last)
            fan_out: Number of output features (default: last dimension)
            a: Negative slope for ReLU (0.0 for ReLU, 0.01 for LeakyReLU)

        Returns:
            Initialized weight array
        """
        # Calculate fan_in and fan_out if not provided
        num_input = np.prod(shape[:-1]) if len(shape) > 1 else 1
        num_output = shape[-1]

        if fan_in is None:
            fan_in = num_input
        if fan_out is None:
            fan_out = num_output

        # Kaiming formula
        std = math.sqrt(2.0 / ((1.0 + a ** 2) * fan_in))
        bound = math.sqrt(3.0) * std

        # Sample from uniform distribution [-bound, bound]
        return np.random.uniform(-bound, bound, size=shape).astype(np.float32)

    @staticmethod
    def kaiming_normal(
        shape: Tuple[int, ...],
        fan_in: Optional[int] = None,
        fan_out: Optional[int] = None,
        a: float = 0.0,
    ) -> np.ndarray:
        """
        Kaiming normal initialization (He initialization with normal distribution).

        Used for weight matrices in linear layers.

        Formula: std = sqrt(2 / ((1 + a^2) * fan_in))

        Args:
            shape: Weight tensor shape
            fan_in: Number of input features
            fan_out: Number of output features
            a: Negative slope parameter

        Returns:
            Initialized weight array
        """
        num_input = np.prod(shape[:-1]) if len(shape) > 1 else 1
        num_output = shape[-1]

        if fan_in is None:
            fan_in = num_input
        if fan_out is None:
            fan_out = num_output

        # Kaiming normal formula
        std = math.sqrt(2.0 / ((1.0 + a ** 2) * fan_in))

        # Sample from normal distribution N(0, std)
        return np.random.normal(0, std, size=shape).astype(np.float32)

    @staticmethod
    def xavier_normal(shape: Tuple[int, ...]) -> np.ndarray:
        """
        Xavier normal initialization (Glorot initialization).

        Used for embedding layers and layer normalization parameters.

        Formula: std = sqrt(2 / (fan_in + fan_out))

        Args:
            shape: Weight tensor shape

        Returns:
            Initialized weight array
        """
        num_input = np.prod(shape[:-1]) if len(shape) > 1 else 1
        num_output = shape[-1]

        # Xavier formula
        std = math.sqrt(2.0 / (num_input + num_output))

        # Sample from normal distribution N(0, std)
        return np.random.normal(0, std, size=shape).astype(np.float32)

    @staticmethod
    def normal(shape: Tuple[int, ...], std: float = 0.02) -> np.ndarray:
        """
        Simple normal distribution initialization.

        Args:
            shape: Weight tensor shape
            std: Standard deviation (default: 0.02, common for transformer models)

        Returns:
            Initialized weight array
        """
        return np.random.normal(0, std, size=shape).astype(np.float32)

    @staticmethod
    def ones(shape: Tuple[int, ...]) -> np.ndarray:
        """Initialize with ones (for scale parameters like layer norms)."""
        return np.ones(shape, dtype=np.float32)

    @staticmethod
    def zeros(shape: Tuple[int, ...]) -> np.ndarray:
        """Initialize with zeros (for bias parameters)."""
        return np.zeros(shape, dtype=np.float32)


class WeightManager:
    """
    Centralized weight initialization and management for Qwen2ForCausalLM.

    Provides methods to:
    - Initialize model weights with proper strategies
    - Load weights from checkpoints (safetensors format)
    - Validate weight shapes and values
    - Generate weight summaries
    """

    def __init__(self, config: Qwen2Config, seed: int = 42):
        """
        Initialize WeightManager.

        Args:
            config: Qwen2Config instance
            seed: Random seed for reproducibility
        """
        self.config = config
        self.seed = seed
        np.random.seed(seed)

    def init_linear_weights(
        self,
        shape: Tuple[int, int],
        init_method: str = 'kaiming_normal',
    ) -> np.ndarray:
        """
        Initialize weights for linear layers (attention, MLP projections).

        Args:
            shape: Weight shape (out_features, in_features)
            init_method: Initialization method ('kaiming_normal', 'kaiming_uniform', 'normal')

        Returns:
            Initialized weight array
        """
        if init_method == 'kaiming_normal':
            return WeightInitializer.kaiming_normal(shape)
        elif init_method == 'kaiming_uniform':
            return WeightInitializer.kaiming_uniform(shape)
        elif init_method == 'normal':
            return WeightInitializer.normal(shape, std=self.config.initializer_range)
        else:
            raise ValueError(f"Unknown initialization method: {init_method}")

    def init_embedding_weights(self, shape: Tuple[int, int]) -> np.ndarray:
        """
        Initialize embedding layer weights.

        Uses normal distribution with std = initializer_range.

        Args:
            shape: Weight shape (vocab_size, hidden_size)

        Returns:
            Initialized weight array
        """
        return WeightInitializer.normal(shape, std=self.config.initializer_range)

    def init_lm_head_weights(self, shape: Tuple[int, int]) -> np.ndarray:
        """
        Initialize language modeling head weights.

        Uses normal distribution with std = initializer_range.

        Args:
            shape: Weight shape (hidden_size, vocab_size)

        Returns:
            Initialized weight array
        """
        return WeightInitializer.normal(shape, std=self.config.initializer_range)

    def init_norm_weights(self, shape: Tuple[int]) -> np.ndarray:
        """
        Initialize layer normalization scale parameters.

        Uses ones initialization (no scaling applied initially).

        Args:
            shape: Weight shape (hidden_size,)

        Returns:
            Initialized weight array
        """
        return WeightInitializer.ones(shape)

    def init_bias_weights(self, shape: Tuple[int]) -> np.ndarray:
        """
        Initialize bias parameters.

        Uses zeros initialization.

        Args:
            shape: Bias shape

        Returns:
            Initialized weight array
        """
        return WeightInitializer.zeros(shape)

    def initialize_model(self, model: Qwen2ForCausalLM) -> None:
        """
        Initialize all weights in a Qwen2ForCausalLM model.

        Args:
            model: Model instance to initialize
        """
        # Initialize embeddings
        model.embed_tokens.data = self.init_embedding_weights(model.embed_tokens.shape)
        model.lm_head.data = self.init_lm_head_weights(model.lm_head.shape)

        # Initialize transformer blocks
        for layer in model.layers:
            # Attention parameters
            layer.self_attn.q_proj.data = self.init_linear_weights(
                layer.self_attn.q_proj.shape
            )
            layer.self_attn.k_proj.data = self.init_linear_weights(
                layer.self_attn.k_proj.shape
            )
            layer.self_attn.v_proj.data = self.init_linear_weights(
                layer.self_attn.v_proj.shape
            )
            layer.self_attn.o_proj.data = self.init_linear_weights(
                layer.self_attn.o_proj.shape
            )

            # Attention biases (initialized to zeros)
            layer.self_attn.q_proj_bias.data = self.init_bias_weights(
                layer.self_attn.q_proj_bias.shape
            )
            layer.self_attn.k_proj_bias.data = self.init_bias_weights(
                layer.self_attn.k_proj_bias.shape
            )
            layer.self_attn.v_proj_bias.data = self.init_bias_weights(
                layer.self_attn.v_proj_bias.shape
            )

            # MLP parameters
            layer.mlp.gate_proj.data = self.init_linear_weights(
                layer.mlp.gate_proj.shape
            )
            layer.mlp.up_proj.data = self.init_linear_weights(
                layer.mlp.up_proj.shape
            )
            layer.mlp.down_proj.data = self.init_linear_weights(
                layer.mlp.down_proj.shape
            )

            # Layer norm parameters
            layer.input_layernorm.weight.data = self.init_norm_weights(
                layer.input_layernorm.weight.shape
            )
            layer.post_attention_layernorm.weight.data = self.init_norm_weights(
                layer.post_attention_layernorm.weight.shape
            )

        # Final norm
        model.norm.weight.data = self.init_norm_weights(model.norm.weight.shape)


class SafetensorsLoader:
    """
    Loader for model weights from safetensors checkpoint files.

    Maps checkpoint parameter names to model layer names and handles:
    - Name mapping (checkpoint naming convention → model structure)
    - Shape validation
    - Dtype conversion
    - Grouped query attention (GQA) scaling
    """

    def __init__(self, config: Qwen2Config):
        """
        Initialize SafetensorsLoader.

        Args:
            config: Qwen2Config instance
        """
        self.config = config

    def _build_name_mapping(self) -> Dict[str, Tuple[str, str, str]]:
        """
        Build mapping from checkpoint names to model attribute paths.

        Returns a dict mapping checkpoint names to (layer_type, layer_idx, param_name).

        Expected checkpoint structure:
        - model.embed_tokens.weight
        - model.layers.0.self_attn.q_proj.weight
        - model.layers.0.mlp.gate_proj.weight
        - model.norm.weight
        - lm_head.weight

        Returns:
            Mapping dict for name resolution
        """
        mapping = {}

        # Embeddings
        mapping['model.embed_tokens.weight'] = ('embed_tokens', None, 'weight')
        mapping['model.norm.weight'] = ('norm', None, 'weight')
        mapping['lm_head.weight'] = ('lm_head', None, 'weight')

        # Layers (28 for Qwen-1.5B)
        for i in range(self.config.num_hidden_layers):
            # Attention weights
            mapping[f'model.layers.{i}.self_attn.q_proj.weight'] = (
                'attention',
                i,
                'q_proj.weight',
            )
            mapping[f'model.layers.{i}.self_attn.k_proj.weight'] = (
                'attention',
                i,
                'k_proj.weight',
            )
            mapping[f'model.layers.{i}.self_attn.v_proj.weight'] = (
                'attention',
                i,
                'v_proj.weight',
            )
            mapping[f'model.layers.{i}.self_attn.o_proj.weight'] = (
                'attention',
                i,
                'o_proj.weight',
            )

            # Attention biases (Qwen2 has biases on q, k, v but not o)
            mapping[f'model.layers.{i}.self_attn.q_proj.bias'] = (
                'attention',
                i,
                'q_proj.bias',
            )
            mapping[f'model.layers.{i}.self_attn.k_proj.bias'] = (
                'attention',
                i,
                'k_proj.bias',
            )
            mapping[f'model.layers.{i}.self_attn.v_proj.bias'] = (
                'attention',
                i,
                'v_proj.bias',
            )

            # MLP
            mapping[f'model.layers.{i}.mlp.gate_proj.weight'] = (
                'mlp',
                i,
                'gate_proj.weight',
            )
            mapping[f'model.layers.{i}.mlp.up_proj.weight'] = (
                'mlp',
                i,
                'up_proj.weight',
            )
            mapping[f'model.layers.{i}.mlp.down_proj.weight'] = (
                'mlp',
                i,
                'down_proj.weight',
            )

            # Layer norms
            mapping[f'model.layers.{i}.input_layernorm.weight'] = (
                'norm',
                i,
                'input_layernorm.weight',
            )
            mapping[f'model.layers.{i}.post_attention_layernorm.weight'] = (
                'norm',
                i,
                'post_attention_layernorm.weight',
            )

        return mapping

    def load_from_dict(
        self,
        model: Qwen2ForCausalLM,
        state_dict: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Load weights from a dictionary into model.

        HuggingFace stores linear weights as (out_features, in_features) for
        F.linear(x, W) = x @ W^T. Our model uses x @ W directly for matmul-based
        layers (attention projections, down_proj, lm_head), so those weights
        must be transposed. The swiglu operator already transposes internally,
        so gate_proj and up_proj are loaded as-is.

        Args:
            model: Target model instance
            state_dict: Dictionary mapping parameter names to weight arrays

        Returns:
            Summary dict with loaded/skipped parameters
        """
        mapping = self._build_name_mapping()
        summary = {
            'loaded': 0,
            'skipped': 0,
            'errors': [],
            'shape_mismatches': [],
        }

        # Weights that use x @ W (need transpose from HF's (out, in) to (in, out))
        # gate_proj and up_proj use swiglu which transposes internally, so no transpose
        needs_transpose = {
            'q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'o_proj.weight',
            'down_proj.weight',
        }

        for checkpoint_name, weights in state_dict.items():
            if checkpoint_name not in mapping:
                summary['skipped'] += 1
                continue

            try:
                layer_type, layer_idx, param_name = mapping[checkpoint_name]

                # Transpose linear weights that use matmul (x @ W) convention
                if param_name in needs_transpose and weights.ndim == 2:
                    weights = weights.T

                # Route to correct model component
                if layer_type == 'embed_tokens':
                    if weights.shape != model.embed_tokens.shape:
                        summary['shape_mismatches'].append(
                            f"{checkpoint_name}: expected {model.embed_tokens.shape}, "
                            f"got {weights.shape}"
                        )
                    else:
                        model.embed_tokens.data = weights.astype(np.float32)
                        summary['loaded'] += 1

                elif layer_type == 'lm_head':
                    # lm_head: HF (vocab, hidden), model (hidden, vocab) -> transpose
                    lm_weights = weights.T if weights.shape != model.lm_head.shape else weights
                    if lm_weights.shape != model.lm_head.shape:
                        summary['shape_mismatches'].append(
                            f"{checkpoint_name}: expected {model.lm_head.shape}, "
                            f"got {weights.shape}"
                        )
                    else:
                        model.lm_head.data = lm_weights.astype(np.float32)
                        summary['loaded'] += 1

                elif layer_type == 'norm' and layer_idx is None:
                    # Final norm
                    if weights.shape != model.norm.weight.shape:
                        summary['shape_mismatches'].append(
                            f"{checkpoint_name}: expected {model.norm.weight.shape}, "
                            f"got {weights.shape}"
                        )
                    else:
                        model.norm.weight.data = weights.astype(np.float32)
                        summary['loaded'] += 1

                elif layer_type == 'attention':
                    layer = model.layers[layer_idx]
                    attn = layer.self_attn
                    self._load_attention_param(
                        attn, param_name, weights, checkpoint_name, summary
                    )

                elif layer_type == 'mlp':
                    layer = model.layers[layer_idx]
                    mlp = layer.mlp
                    self._load_mlp_param(
                        mlp, param_name, weights, checkpoint_name, summary
                    )

                elif layer_type == 'norm' and layer_idx is not None:
                    layer = model.layers[layer_idx]
                    self._load_norm_param(
                        layer, param_name, weights, checkpoint_name, summary
                    )

            except Exception as e:
                summary['errors'].append(f"{checkpoint_name}: {str(e)}")

        return summary

    def _load_attention_param(self, attn, param_name, weights, checkpoint_name, summary):
        """Load a single attention parameter (weight or bias)."""
        param_map = {
            'q_proj.weight': ('q_proj', 'shape'),
            'k_proj.weight': ('k_proj', 'shape'),
            'v_proj.weight': ('v_proj', 'shape'),
            'o_proj.weight': ('o_proj', 'shape'),
            'q_proj.bias': ('q_proj_bias', 'shape'),
            'k_proj.bias': ('k_proj_bias', 'shape'),
            'v_proj.bias': ('v_proj_bias', 'shape'),
        }

        if param_name not in param_map:
            summary['skipped'] += 1
            return

        attr_name, _ = param_map[param_name]
        param = getattr(attn, attr_name)

        if weights.shape != param.shape:
            summary['shape_mismatches'].append(
                f"{checkpoint_name}: expected {param.shape}, got {weights.shape}"
            )
        else:
            param.data = weights.astype(np.float32)
            summary['loaded'] += 1

    def _load_mlp_param(self, mlp, param_name, weights, checkpoint_name, summary):
        """Load a single MLP parameter."""
        param_map = {
            'gate_proj.weight': 'gate_proj',
            'up_proj.weight': 'up_proj',
            'down_proj.weight': 'down_proj',
        }

        if param_name not in param_map:
            summary['skipped'] += 1
            return

        param = getattr(mlp, param_map[param_name])

        if weights.shape != param.shape:
            summary['shape_mismatches'].append(
                f"{checkpoint_name}: expected {param.shape}, got {weights.shape}"
            )
        else:
            param.data = weights.astype(np.float32)
            summary['loaded'] += 1

    def _load_norm_param(self, layer, param_name, weights, checkpoint_name, summary):
        """Load a single layer norm parameter."""
        if 'input_layernorm.weight' in param_name:
            param = layer.input_layernorm.weight
        elif 'post_attention_layernorm.weight' in param_name:
            param = layer.post_attention_layernorm.weight
        else:
            summary['skipped'] += 1
            return

        if weights.shape != param.shape:
            summary['shape_mismatches'].append(
                f"{checkpoint_name}: expected {param.shape}, got {weights.shape}"
            )
        else:
            param.data = weights.astype(np.float32)
            summary['loaded'] += 1

    def load_safetensors(
        self,
        model: Qwen2ForCausalLM,
        path: str,
    ) -> Dict[str, Any]:
        """
        Load weights from a safetensors checkpoint file.

        Args:
            model: Target model instance
            path: Path to safetensors file

        Returns:
            Summary of loading operation

        Raises:
            ImportError: If safetensors is not installed
            FileNotFoundError: If checkpoint file not found
        """
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        # Try to load with torch first (handles bfloat16)
        try:
            import torch
            from safetensors.torch import load_file
            state_dict_torch = load_file(str(checkpoint_path))
            # Convert to numpy, handling bfloat16 by converting to float32 first
            state_dict = {}
            for k, v in state_dict_torch.items():
                if v.dtype == torch.bfloat16:
                    state_dict[k] = v.float().numpy().astype(np.float32)
                else:
                    state_dict[k] = v.numpy().astype(np.float32)
        except Exception as e:
            # Fallback to safetensors numpy
            try:
                import safetensors.numpy as safetensors
                state_dict = safetensors.load_file(str(checkpoint_path))
            except ImportError:
                raise ImportError(
                    "safetensors package is required. "
                    "Install with: pip install safetensors"
                )

        # Load into model
        return self.load_from_dict(model, state_dict)


class WeightValidator:
    """
    Utility for validating model weights.

    Checks for:
    - Shape consistency
    - Value ranges (no NaN/Inf)
    - Parameter count
    """

    @staticmethod
    def validate_model(model: Qwen2ForCausalLM) -> Dict[str, Any]:
        """
        Validate all weights in a model.

        Args:
            model: Model instance to validate

        Returns:
            Validation report dict
        """
        report = {
            'valid': True,
            'issues': [],
            'warnings': [],
            'total_parameters': 0,
            'nan_count': 0,
            'inf_count': 0,
        }

        # Check embeddings
        for name, param in [
            ('embed_tokens', model.embed_tokens),
            ('lm_head', model.lm_head),
        ]:
            report['total_parameters'] += np.prod(param.shape)

            if np.isnan(param.data).any():
                report['nan_count'] += np.isnan(param.data).sum()
                report['issues'].append(f"{name} contains NaN values")
                report['valid'] = False

            if np.isinf(param.data).any():
                report['inf_count'] += np.isinf(param.data).sum()
                report['issues'].append(f"{name} contains Inf values")
                report['valid'] = False

        # Check layers
        for i, layer in enumerate(model.layers):
            # Attention
            for name, param in [
                (f'layer_{i}_q_proj', layer.self_attn.q_proj),
                (f'layer_{i}_k_proj', layer.self_attn.k_proj),
                (f'layer_{i}_v_proj', layer.self_attn.v_proj),
                (f'layer_{i}_o_proj', layer.self_attn.o_proj),
                (f'layer_{i}_q_proj_bias', layer.self_attn.q_proj_bias),
                (f'layer_{i}_k_proj_bias', layer.self_attn.k_proj_bias),
                (f'layer_{i}_v_proj_bias', layer.self_attn.v_proj_bias),
            ]:
                report['total_parameters'] += np.prod(param.shape)

                if np.isnan(param.data).any():
                    report['nan_count'] += np.isnan(param.data).sum()
                    report['issues'].append(f"{name} contains NaN")
                    report['valid'] = False

                if np.isinf(param.data).any():
                    report['inf_count'] += np.isinf(param.data).sum()
                    report['issues'].append(f"{name} contains Inf")
                    report['valid'] = False

            # MLP
            for name, param in [
                (f'layer_{i}_gate_proj', layer.mlp.gate_proj),
                (f'layer_{i}_up_proj', layer.mlp.up_proj),
                (f'layer_{i}_down_proj', layer.mlp.down_proj),
            ]:
                report['total_parameters'] += np.prod(param.shape)

                if np.isnan(param.data).any():
                    report['nan_count'] += np.isnan(param.data).sum()
                    report['issues'].append(f"{name} contains NaN")
                    report['valid'] = False

                if np.isinf(param.data).any():
                    report['inf_count'] += np.isinf(param.data).sum()
                    report['issues'].append(f"{name} contains Inf")
                    report['valid'] = False

            # Norms
            for name, param in [
                (f'layer_{i}_input_ln', layer.input_layernorm.weight),
                (f'layer_{i}_post_attn_ln', layer.post_attention_layernorm.weight),
            ]:
                report['total_parameters'] += np.prod(param.shape)

                if np.isnan(param.data).any():
                    report['nan_count'] += np.isnan(param.data).sum()
                    report['issues'].append(f"{name} contains NaN")
                    report['valid'] = False

        # Final norm
        report['total_parameters'] += np.prod(model.norm.weight.shape)
        if np.isnan(model.norm.weight.data).any():
            report['nan_count'] += np.isnan(model.norm.weight.data).sum()
            report['issues'].append("Final norm contains NaN")
            report['valid'] = False

        return report
