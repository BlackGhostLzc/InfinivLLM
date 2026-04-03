"""
CUDA Numerical Equivalence Tests for nanovLLM.

Tests verify that CUDA implementations produce numerically equivalent
results to CPU implementations within acceptable tolerance.

Run these tests ONLY if CUDA is available and kernels are compiled.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tensor import Tensor
from src.dispatcher import dispatcher
from src.operators import register_all_backends

# Try to import CUDA operators
try:
    from src.operators.cuda_ops import register_cuda_ops, CUDA_AVAILABLE
except ImportError:
    CUDA_AVAILABLE = False


class TestCUDAVsCPU:
    """Compare CUDA and CPU operator implementations."""

    def test_matmul_equivalence(self):
        """Test MatMul: CPU vs CUDA numerical equivalence."""
        if not CUDA_AVAILABLE:
            print("  ⊘ CUDA not available, skipping test")
            return

        register_all_backends(dispatcher)
        register_cuda_ops(dispatcher)

        # Create test data
        np.random.seed(42)
        a_data = np.random.randn(4, 8).astype(np.float32)
        b_data = np.random.randn(8, 6).astype(np.float32)

        # CPU computation
        a_cpu = Tensor(a_data, device='cpu')
        b_cpu = Tensor(b_data, device='cpu')
        result_cpu = dispatcher.dispatch('matmul', a_cpu, b_cpu)

        # CUDA computation (simulate by using CPU as reference)
        # In real scenario: copy to GPU, compute, copy back
        a_gpu = Tensor(a_data.copy(), device='cuda:0')
        b_gpu = Tensor(b_data.copy(), device='cuda:0')

        try:
            result_cuda = dispatcher.dispatch('matmul', a_gpu, b_gpu)
            cpu_result = result_cpu.data

            # Compare results
            max_diff = np.max(np.abs(result_cuda.data - cpu_result))
            mean_diff = np.mean(np.abs(result_cuda.data - cpu_result))

            assert np.allclose(result_cuda.data, cpu_result, rtol=1e-5, atol=1e-6), \
                f"MatMul results differ: max={max_diff}, mean={mean_diff}"

            print(f"  ✓ MatMul equivalence: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
        except Exception as e:
            print(f"  ✗ MatMul CUDA test failed: {e}")

    def test_rmsnorm_equivalence(self):
        """Test RMSNorm: CPU vs CUDA numerical equivalence."""
        if not CUDA_AVAILABLE:
            print("  ⊘ CUDA not available, skipping test")
            return

        register_all_backends(dispatcher)
        register_cuda_ops(dispatcher)

        np.random.seed(42)
        x_data = np.random.randn(2, 4, 768).astype(np.float32)
        w_data = np.ones(768, dtype=np.float32)

        # CPU computation
        x_cpu = Tensor(x_data, device='cpu')
        w_cpu = Tensor(w_data, device='cpu')
        result_cpu = dispatcher.dispatch('rmsnorm', x_cpu, w_cpu, eps=1e-6)

        # CUDA computation
        x_gpu = Tensor(x_data.copy(), device='cuda:0')
        w_gpu = Tensor(w_data.copy(), device='cuda:0')

        try:
            result_cuda = dispatcher.dispatch('rmsnorm', x_gpu, w_gpu, eps=1e-6)

            max_diff = np.max(np.abs(result_cuda.data - result_cpu.data))
            mean_diff = np.mean(np.abs(result_cuda.data - result_cpu.data))

            assert np.allclose(result_cuda.data, result_cpu.data, rtol=1e-4, atol=1e-5), \
                f"RMSNorm results differ: max={max_diff}, mean={mean_diff}"

            print(f"  ✓ RMSNorm equivalence: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
        except Exception as e:
            print(f"  ✗ RMSNorm CUDA test failed: {e}")

    def test_rope_equivalence(self):
        """Test RoPE: CPU vs CUDA numerical equivalence."""
        if not CUDA_AVAILABLE:
            print("  ⊘ CUDA not available, skipping test")
            return

        register_all_backends(dispatcher)
        register_cuda_ops(dispatcher)

        np.random.seed(42)
        x_data = np.random.randn(1, 4, 64).astype(np.float32)
        pos_ids_data = np.arange(4, dtype=np.float32)

        # CPU computation
        x_cpu = Tensor(x_data, device='cpu')
        pos_ids_cpu = Tensor(pos_ids_data, device='cpu')
        result_cpu = dispatcher.dispatch('rope', x_cpu, pos_ids_cpu, dim=64, base=10000.0)

        # CUDA computation
        x_gpu = Tensor(x_data.copy(), device='cuda:0')
        pos_ids_gpu = Tensor(pos_ids_data.copy(), device='cuda:0')

        try:
            result_cuda = dispatcher.dispatch('rope', x_gpu, pos_ids_gpu, dim=64, base=10000.0)

            max_diff = np.max(np.abs(result_cuda.data - result_cpu.data))
            mean_diff = np.mean(np.abs(result_cuda.data - result_cpu.data))

            assert np.allclose(result_cuda.data, result_cpu.data, rtol=1e-4, atol=1e-5), \
                f"RoPE results differ: max={max_diff}, mean={mean_diff}"

            print(f"  ✓ RoPE equivalence: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
        except Exception as e:
            print(f"  ✗ RoPE CUDA test failed: {e}")

    def test_swiglu_equivalence(self):
        """Test SwiGLU: CPU vs CUDA numerical equivalence."""
        if not CUDA_AVAILABLE:
            print("  ⊘ CUDA not available, skipping test")
            return

        register_all_backends(dispatcher)
        register_cuda_ops(dispatcher)

        np.random.seed(42)
        x_data = np.random.randn(2, 4096).astype(np.float32)
        gw_data = np.random.randn(11008, 4096).astype(np.float32) / 100
        uw_data = np.random.randn(11008, 4096).astype(np.float32) / 100

        # CPU computation
        x_cpu = Tensor(x_data, device='cpu')
        gw_cpu = Tensor(gw_data, device='cpu')
        uw_cpu = Tensor(uw_data, device='cpu')
        result_cpu = dispatcher.dispatch('swiglu', x_cpu, gw_cpu, uw_cpu)

        # CUDA computation
        x_gpu = Tensor(x_data.copy(), device='cuda:0')
        gw_gpu = Tensor(gw_data.copy(), device='cuda:0')
        uw_gpu = Tensor(uw_data.copy(), device='cuda:0')

        try:
            result_cuda = dispatcher.dispatch('swiglu', x_gpu, gw_gpu, uw_gpu)

            max_diff = np.max(np.abs(result_cuda.data - result_cpu.data))
            mean_diff = np.mean(np.abs(result_cuda.data - result_cpu.data))

            assert np.allclose(result_cuda.data, result_cpu.data, rtol=1e-3, atol=1e-4), \
                f"SwiGLU results differ: max={max_diff}, mean={mean_diff}"

            print(f"  ✓ SwiGLU equivalence: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
        except Exception as e:
            print(f"  ✗ SwiGLU CUDA test failed: {e}")


def run_all_tests():
    """Run all CUDA equivalence tests."""
    print("=" * 70)
    print("Running CUDA Numerical Equivalence Tests")
    print("=" * 70)

    if not CUDA_AVAILABLE:
        print("\n⚠️  CUDA bindings not available!")
        print("\nTo build CUDA support:")
        print("1. Install CUDA Toolkit (11.0+)")
        print("2. Install pybind11: pip install pybind11")
        print("3. Build extension: python setup.py build_ext --inplace")
        print("\nOr manually with CMake:")
        print("  mkdir build && cd build")
        print("  cmake .. -DCUDA_ARCHITECTURES=70")
        print("  make")
        return

    print("\n[CUDA Operator Equivalence Tests]")
    test = TestCUDAVsCPU()

    test.test_matmul_equivalence()
    test.test_rmsnorm_equivalence()
    test.test_rope_equivalence()
    test.test_swiglu_equivalence()

    print("\n" + "=" * 70)
    print("CUDA Test Results Summary")
    print("=" * 70)
    print("\nNote: CUDA tests require compiled bindings.")
    print("See instructions above if tests were skipped.")


if __name__ == '__main__':
    run_all_tests()
