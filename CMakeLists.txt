cmake_minimum_required(VERSION 3.10)
project(nanovllm_cuda CUDA CXX)

# Find required packages
find_package(CUDA REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# CUDA settings
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_70 -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_70 -O3")

# Source files
set(SOURCES
    src/kernels/cuda_kernels/kernels.cu
    src/kernels/cuda_kernels/bindings.cpp
)

# Create the extension module
pybind11_add_module(nanovllm_cuda ${SOURCES})
target_include_directories(nanovllm_cuda PRIVATE ${CUDA_INCLUDE_DIRS})

# Link CUDA runtime
target_link_libraries(nanovllm_cuda PRIVATE ${CUDA_LIBRARIES})

# CUDA-specific settings
set_target_properties(nanovllm_cuda PROPERTIES
    CUDA_ARCHITECTURES "70;75;80;86"
    CUDA_SEPARABLE_COMPILATION ON
)
