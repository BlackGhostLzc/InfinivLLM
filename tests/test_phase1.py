"""
Unit tests for Phase 1: Foundation (Tensor and Dispatcher).
"""

import sys
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tensor import Tensor
from src.dispatcher import dispatcher
from src.operators import register_all_backends


def test_tensor_creation():
    """Test basic tensor creation with different input types."""
    # From list
    t1 = Tensor([1, 2, 3], dtype=np.float32, device='cpu')
    assert t1.shape == (3,)
    assert t1.dtype == np.float32
    assert t1.device == 'cpu'

    # From numpy array
    arr = np.array([[1, 2, 3], [4, 5, 6]])
    t2 = Tensor(arr, dtype=np.float32, device='cpu')
    assert t2.shape == (2, 3)

    print("✓ test_tensor_creation passed")


def test_tensor_device_routing():
    """Test tensor device identification and parsing."""
    cpu_tensor = Tensor([1, 2, 3], device='cpu')
    assert cpu_tensor.device == 'cpu'

    cuda_tensor = Tensor([1, 2, 3], device='cuda:0')
    assert cuda_tensor.device == 'cuda:0'

    print("✓ test_tensor_device_routing passed")


def test_tensor_dtype_conversion():
    """Test automatic dtype conversion."""
    # Create from int, convert to float32
    t = Tensor([1, 2, 3], dtype=np.float32)
    assert t.data.dtype == np.float32
    assert isinstance(t.data[0], (np.floating, float))

    print("✓ test_tensor_dtype_conversion passed")


def test_tensor_clone():
    """Test tensor cloning creates independent copy."""
    original = Tensor(np.array([1.0, 2.0, 3.0]), device='cpu')
    cloned = original.clone()

    # Modify original
    original.data[0] = 999.0

    # Cloned should be unaffected
    assert cloned.data[0] == 1.0

    print("✓ test_tensor_clone passed")


def test_dispatcher_registration():
    """Test dispatcher registration and basic operation dispatch."""
    # Register CPU ops
    register_all_backends(dispatcher)

    # Verify ops are registered
    registered = dispatcher.get_registered_ops()
    assert 'matmul' in registered
    assert 'rmsnorm' in registered
    assert 'cpu' in registered['matmul']
    assert 'cpu' in registered['rmsnorm']

    print("✓ test_dispatcher_registration passed")


def test_dispatcher_matmul():
    """Test matrix multiplication through dispatcher."""
    register_all_backends(dispatcher)

    a = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32, device='cpu')
    b = Tensor([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32, device='cpu')

    result = dispatcher.dispatch('matmul', a, b)

    expected = np.matmul(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[5.0, 6.0], [7.0, 8.0]])
    )

    assert np.allclose(result.data, expected)
    assert result.device == 'cpu'
    assert result.dtype == np.float32

    print("✓ test_dispatcher_matmul passed")


def test_dispatcher_rmsnorm():
    """Test RMSNorm operation through dispatcher."""
    register_all_backends(dispatcher)

    # Create test tensors
    np.random.seed(42)
    x = Tensor(
        np.random.randn(2, 4).astype(np.float32),
        dtype=np.float32,
        device='cpu'
    )
    w = Tensor(
        np.ones(4, dtype=np.float32),
        dtype=np.float32,
        device='cpu'
    )

    result = dispatcher.dispatch('rmsnorm', x, w)

    assert result.shape == x.shape
    assert result.device == 'cpu'
    assert result.dtype == np.float32

    # Verify that result is not all zeros (sanity check)
    assert not np.allclose(result.data, 0.0)
    # Verify output has expected shape and reasonable values
    assert result.data.shape == x.shape

    print("✓ test_dispatcher_rmsnorm passed")


def test_dispatcher_device_routing():
    """Test dispatcher correctly routes to CPU device."""
    register_all_backends(dispatcher)

    a = Tensor([[1.0, 2.0]], dtype=np.float32, device='cpu')
    b = Tensor([[3.0], [4.0]], dtype=np.float32, device='cpu')

    # Should work for CPU (matmul: (1, 2) x (2, 1) = (1, 1))
    result = dispatcher.dispatch('matmul', a, b)
    assert result is not None
    assert result.shape == (1, 1)

    print("✓ test_dispatcher_device_routing passed")


def test_dispatcher_missing_op():
    """Test dispatcher error handling for unregistered operations."""
    register_all_backends(dispatcher)

    tensor = Tensor([1, 2, 3], device='cpu')

    try:
        dispatcher.dispatch('nonexistent_op', tensor)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "not registered" in str(e)

    print("✓ test_dispatcher_missing_op passed")


def test_dispatcher_unsupported_device():
    """Test dispatcher error handling for unsupported devices."""
    register_all_backends(dispatcher)

    cuda_tensor = Tensor([1, 2, 3], device='cuda:0')

    try:
        dispatcher.dispatch('matmul', cuda_tensor, cuda_tensor)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "not implemented for device" in str(e)

    print("✓ test_dispatcher_unsupported_device passed")


def run_all_tests():
    """Run all Phase 1 tests."""
    print("=" * 60)
    print("Running Phase 1 Tests: Foundation (Tensor & Dispatcher)")
    print("=" * 60)

    test_tensor_creation()
    test_tensor_device_routing()
    test_tensor_dtype_conversion()
    test_tensor_clone()
    test_dispatcher_registration()
    test_dispatcher_matmul()
    test_dispatcher_rmsnorm()
    test_dispatcher_device_routing()
    test_dispatcher_missing_op()
    test_dispatcher_unsupported_device()

    print("=" * 60)
    print("✅ All Phase 1 tests passed!")
    print("=" * 60)


if __name__ == '__main__':
    run_all_tests()
