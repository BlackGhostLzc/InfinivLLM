# Quick Start Guide: Using nanovLLM Operators

## Registering Backends

```python
from src.dispatcher import dispatcher
from src.operators import register_all_backends

# Register all CPU operators
register_all_backends(dispatcher)

# Verify registration
print(dispatcher.get_registered_ops())
# Output: {'matmul': ['cpu'], 'rmsnorm': ['cpu'], 'rope': ['cpu'], 
#          'swiglu': ['cpu'], 'attention': ['cpu']}
```

## Basic Operations

### MatMul
```python
from src.tensor import Tensor
import numpy as np

a = Tensor(np.array([[1, 2], [3, 4]]), dtype=np.float32, device='cpu')
b = Tensor(np.array([[5, 6], [7, 8]]), dtype=np.float32, device='cpu')

result = dispatcher.dispatch('matmul', a, b)
print(result.data)
# [[19, 22],
#  [43, 50]]
```

### RMSNorm
```python
# Normalize across last dimension
x = Tensor(np.random.randn(2, 3, 768), device='cpu')  # (batch, seq, hidden)
weight = Tensor(np.ones(768), device='cpu')

normalized = dispatcher.dispatch('rmsnorm', x, weight, eps=1e-6)
print(normalized.shape)  # (2, 3, 768)
```

### RoPE (Rotary Positional Embedding)
```python
# Add positional information to token embeddings
x = Tensor(np.random.randn(1, 4, 64), device='cpu')  # (batch, seq, hidden)
pos_ids = Tensor(np.arange(4, dtype=np.float32), device='cpu')

x_with_pos = dispatcher.dispatch('rope', x, pos_ids, dim=64, base=10000.0)
print(x_with_pos.shape)  # (1, 4, 64)
```

**Using RoPE Frequency Precomputation:**
```python
from src.utils import RoPEFrequencyComputer

freq_computer = RoPEFrequencyComputer(dim=64, base=10000.0)

# First call: computes frequencies
freqs_4 = freq_computer.compute_freqs(seq_len=4)  # (4, 64)

# Second call: returns cached result
freqs_4_again = freq_computer.compute_freqs(seq_len=4)  # Same object
assert freqs_4 is freqs_4_again  # True (cached)

# Different sequence length: computes new
freqs_8 = freq_computer.compute_freqs(seq_len=8)  # (8, 64)
```

### SwiGLU Activation
```python
# MLP with SwiGLU gate
x = Tensor(np.random.randn(2, 4096), device='cpu')  # (batch, input_dim)
gate_weight = Tensor(np.random.randn(11008, 4096), device='cpu')
up_weight = Tensor(np.random.randn(11008, 4096), device='cpu')
bias = Tensor(np.zeros(11008), device='cpu')

output = dispatcher.dispatch('swiglu', x, gate_weight, up_weight, bias)
print(output.shape)  # (2, 11008)
```

**Mathematical Formula:**
```
gate = x @ gate_weight^T + bias
up = x @ up_weight^T
output = swish(gate) * up
where swish(x) = x * sigmoid(x)
```

### Scaled Dot-Product Attention
```python
from src.utils import compute_attention_mask, compute_scaling_factor

batch_size, seq_len, d_k, d_v = 2, 4, 64, 64

# Create Q, K, V
query = Tensor(np.random.randn(batch_size, seq_len, d_k), device='cpu')
key = Tensor(np.random.randn(batch_size, seq_len, d_k), device='cpu')
value = Tensor(np.random.randn(batch_size, seq_len, d_v), device='cpu')

# Option 1: Basic attention (no masking)
result = dispatcher.dispatch('attention', query, key, value)
print(result.shape)  # (batch_size, seq_len, d_v)

# Option 2: With causal masking (for autoregressive generation)
mask = Tensor(compute_attention_mask(seq_len, causal=True), device='cpu')
result = dispatcher.dispatch('attention', query, key, value, attention_mask=mask)

# Option 3: With custom scaling
scale = compute_scaling_factor(d_k)
result = dispatcher.dispatch('attention', query, key, value, scale=scale)
```

**Causal Mask Explanation:**
```python
# For seq_len=4, causal mask prevents attending to future tokens:
# Position 0: can attend to [0]
# Position 1: can attend to [0, 1]
# Position 2: can attend to [0, 1, 2]
# Position 3: can attend to [0, 1, 2, 3]
#
# Implemented as lower triangular matrix in attention weights
```

## Forward Pass Example

Typical sequence of operations in a Transformer block:

```python
def transformer_block_forward(x, position_ids):
    """Single Transformer block forward pass."""
    
    # Layer norm before attention
    x = dispatcher.dispatch('rmsnorm', x, norm_weight_1, eps=1e-6)
    
    # Add position embeddings
    x = dispatcher.dispatch('rope', x, position_ids, dim=hidden_dim)
    
    # Multi-head attention (simplified: single head)
    attn_out = dispatcher.dispatch(
        'attention',
        query=x,
        key=x,
        value=x,
        attention_mask=mask
    )
    
    # Residual connection
    x = x + attn_out
    
    # Layer norm before FFN
    x = dispatcher.dispatch('rmsnorm', x, norm_weight_2, eps=1e-6)
    
    # SwiGLU activation
    ffn_out = dispatcher.dispatch(
        'swiglu',
        x,
        gate_weight=w_gate,
        up_weight=w_up,
        bias=b_gate
    )
    
    # Residual connection
    x = x + ffn_out
    
    return x
```

## Device Management (CPU only in Phase 2)

```python
# Create tensor on CPU
t = Tensor(data, device='cpu')

# Check device
print(t.device)  # 'cpu'

# Clone (independent copy)
t_copy = t.clone()

# To GPU (will be implemented in Phase 3)
# t_gpu = t.to('cuda:0')  # Not yet implemented
```

## Common Issues & Solutions

### Issue: Shape Mismatch in MatMul
```python
# ❌ Wrong: (3, 4) @ (3, 4) - inner dimensions don't match
a = Tensor(np.random.randn(3, 4), device='cpu')
b = Tensor(np.random.randn(3, 4), device='cpu')
result = dispatcher.dispatch('matmul', a, b)  # Error!

# ✅ Correct: (3, 4) @ (4, 5) = (3, 5)
a = Tensor(np.random.randn(3, 4), device='cpu')
b = Tensor(np.random.randn(4, 5), device='cpu')
result = dispatcher.dispatch('matmul', a, b)  # OK
```

### Issue: Dimension Mismatch in RMSNorm
```python
# ❌ Wrong: weight shape doesn't match last dimension
x = Tensor(np.random.randn(2, 3, 768), device='cpu')
w = Tensor(np.ones(512), device='cpu')  # Should be 768, not 512
result = dispatcher.dispatch('rmsnorm', x, w)  # Error!

# ✅ Correct: weight matches last dimension
w = Tensor(np.ones(768), device='cpu')
result = dispatcher.dispatch('rmsnorm', x, w)  # OK
```

### Issue: Unsupported Device
```python
# ❌ CUDA not supported yet in Phase 2
t = Tensor(data, device='cuda:0')
result = dispatcher.dispatch('matmul', t, t)  # Error!

# ✅ Use CPU
t = Tensor(data, device='cpu')
result = dispatcher.dispatch('matmul', t, t)  # OK
```

## Performance Notes

- **RMSNorm:** O(N) complexity, optimized with NumPy broadcasting
- **RoPE:** Frequency precomputation is cached for efficiency
- **SwiGLU:** Uses two linear projections + element-wise operations
- **Attention:** O(N²) for sequence dimension (quadratic complexity)

**Phase 3 will provide CUDA kernels with 10-100x speedup**

## Testing Your Code

```python
# Run all tests
python tests/test_phase1.py
python tests/test_phase2.py

# Run specific test
python -m pytest tests/test_phase2.py::TestRoPE::test_rope_basic -v
```

---

For more details, see:
- Phase 1 Summary: `PHASE1_SUMMARY.md`
- Phase 2 Summary: `PHASE2_SUMMARY.md`
- Full Documentation: `README.md`
