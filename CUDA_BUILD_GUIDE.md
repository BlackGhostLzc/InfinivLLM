# Building CUDA Support for nanovLLM

This guide explains how to compile the CUDA kernels for nanovLLM and integrate them with the Python framework.

## Prerequisites

### 1. CUDA Toolkit (11.0 or later)
```bash
# Check if CUDA is installed
nvcc --version

# If not installed, download from:
# https://developer.nvidia.com/cuda-downloads

# On Ubuntu/Debian:
sudo apt-get install nvidia-cuda-toolkit
```

### 2. cuDNN (Optional, but recommended)
```bash
# Download from: https://developer.nvidia.com/cudnn
# Extract to /usr/local/cuda/
tar -xzf cudnn-*.tar.gz
sudo cp cuda/include/* /usr/local/cuda/include/
sudo cp cuda/lib64/* /usr/local/cuda/lib64/
```

### 3. Python Development Headers
```bash
# On Ubuntu/Debian:
sudo apt-get install python3-dev

# On macOS:
xcode-select --install
```

### 4. CMake (3.10+)
```bash
# Check version
cmake --version

# If not installed:
sudo apt-get install cmake
# or
brew install cmake
```

### 5. pybind11
```bash
pip install pybind11
```

## Build Instructions

### Option A: Using CMake (Recommended)

```bash
# Navigate to project root
cd nanovLLM

# Create build directory
mkdir build
cd build

# Configure with CUDA support
cmake .. \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
  -DCUDA_ARCHITECTURES="70;75;80;86"

# Note: Adjust CUDA_ARCHITECTURES for your GPU:
# - 70: Tesla V100
# - 75: RTX 2080, A100 (older gen)
# - 80: A100, RTX 3090
# - 86: RTX 4090
# Find your GPU: https://en.wikipedia.org/wiki/CUDA#GPUs_supported

# Build
make

# The compiled module will be in:
# build/nanovllm_cuda.so (Linux)
# build/nanovllm_cuda.cpython-*.so (with Python version)
```

### Option B: Using setup.py

```bash
cd nanovLLM
python setup.py build_ext --inplace
```

### Option C: Manual Compilation

```bash
# Navigate to project root
cd nanovLLM

# Compile CUDA kernels to object files
nvcc -c src/kernels/cuda_kernels/kernels.cu -o kernels.o \
  -arch=sm_80 -O3 --compiler-options "-fPIC"

# Compile C++ bindings
g++ -c src/kernels/cuda_kernels/bindings.cpp -o bindings.o \
  -fPIC \
  -I/usr/local/cuda/include \
  $(python3-config --includes) \
  $(python3 -m pybind11 --includes)

# Link into shared library
g++ -shared kernels.o bindings.o -o nanovllm_cuda.so \
  -L/usr/local/cuda/lib64 -lcudart

# Move to Python package
mv nanovllm_cuda.so src/
```

## Verification

After building, verify the installation:

```bash
python3 -c "import nanovllm_cuda; print('✓ CUDA module loaded successfully')"
```

Run numerical equivalence tests:

```bash
python3 tests/test_cuda_equivalence.py
```

## Architecture-Specific Compilation

### NVIDIA A100 (Recommended for Production)
```bash
cmake .. -DCUDA_ARCHITECTURES="80"
```

### NVIDIA A10 / RTX 4090
```bash
cmake .. -DCUDA_ARCHITECTURES="86"
```

### NVIDIA V100 (AWS, GCP)
```bash
cmake .. -DCUDA_ARCHITECTURES="70"
```

### NVIDIA RTX 2080 / 3080
```bash
cmake .. -DCUDA_ARCHITECTURES="75;80"
```

## Troubleshooting

### Issue: "CUDA not found"
```bash
# Set CUDA path explicitly
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

### Issue: "pybind11 not found"
```bash
pip install pybind11
# Or specify explicitly in CMake:
# cmake .. -DPYBIND11_DIR=$(python -m pybind11 --cmake)
```

### Issue: "Compute capability mismatch"
Check your GPU's compute capability:
```bash
cuda-memtest --stress
# Or use: nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader
```

Then rebuild with correct architecture:
```bash
rm -rf build/
mkdir build && cd build
cmake .. -DCUDA_ARCHITECTURES="XX" # Replace XX with your compute capability
make
```

### Issue: "CUDA out of memory during tests"
The numerical equivalence tests load large matrices into GPU memory. If you get OOM errors:

1. Test with smaller tensors (modify test data size)
2. Use a GPU with more memory
3. Run tests one at a time

## Performance Optimization

### For Development (Debug Mode)
```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
```

### For Production (Maximum Performance)
```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHITECTURES="80;86"
```

## Using the CUDA Operators

Once built, use the CUDA kernels via the dispatcher:

```python
from src.dispatcher import dispatcher
from src.operators import register_all_backends
from src.operators.cuda_ops import register_cuda_ops

# Register both CPU and CUDA backends
register_all_backends(dispatcher)
register_cuda_ops(dispatcher)

# Create tensors on GPU
from src.tensor import Tensor
import numpy as np

a_data = np.random.randn(100, 100).astype(np.float32)
a = Tensor(a_data, device='cuda:0')

# Dispatcher automatically routes to CUDA
result = dispatcher.dispatch('rmsnorm', a, weight)
```

## Benchmarking

To benchmark CPU vs CUDA performance:

```python
import time
import numpy as np
from src.tensor import Tensor
from src.dispatcher import dispatcher

# Setup
register_all_backends(dispatcher)
register_cuda_ops(dispatcher)

# Create large test matrix
size = (1024, 1024)
data = np.random.randn(*size).astype(np.float32)

# CPU benchmark
a_cpu = Tensor(data, device='cpu')
b_cpu = Tensor(data, device='cpu')
start = time.time()
for _ in range(10):
    dispatcher.dispatch('matmul', a_cpu, b_cpu)
cpu_time = time.time() - start

# CUDA benchmark
a_gpu = Tensor(data, device='cuda:0')
b_gpu = Tensor(data, device='cuda:0')
import torch
torch.cuda.synchronize()  # Ensure GPU is ready
start = time.time()
for _ in range(10):
    dispatcher.dispatch('matmul', a_gpu, b_gpu)
torch.cuda.synchronize()  # Wait for GPU to finish
cuda_time = time.time() - start

print(f"CPU time: {cpu_time:.4f}s")
print(f"CUDA time: {cuda_time:.4f}s")
print(f"Speedup: {cpu_time/cuda_time:.2f}x")
```

## Next Steps

After successful compilation:

1. Run numerical equivalence tests: `python3 tests/test_cuda_equivalence.py`
2. Benchmark CPU vs CUDA performance
3. Integrate CUDA operators into Phase 4 scheduler
4. Optimize kernel implementations for your specific GPU

## Kernel Optimization (Advanced)

The current CUDA kernels are basic implementations. For production use, optimize by:

1. **Using Shared Memory**
   - Reduces global memory bandwidth
   - Improves cache locality

2. **Using Tensor Cores**
   - Hardware acceleration for matrix operations
   - Available on compute capability 7.0+

3. **Using cuBLAS/cuDNN**
   - Highly optimized vendor libraries
   - Better performance than custom kernels

4. **Fusing Operations**
   - Combine multiple kernels
   - Reduce memory transfers

Example optimized RMSNorm with shared memory:
```cuda
__global__ void rmsnorm_optimized_kernel(...) {
    __shared__ float shared_rms[BLOCK_SIZE];
    // Use shared memory for reduction
    // Improve memory access patterns
}
```

## References

- CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- CUDA Best Practices: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- pybind11 Documentation: https://pybind11.readthedocs.io/
- cuBLAS Documentation: https://docs.nvidia.com/cuda/cublas/

---

**Status**: Basic CUDA kernels implemented. Production optimization pending.
