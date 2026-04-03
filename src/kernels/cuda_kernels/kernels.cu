/*
CUDA Kernel Implementations for nanovLLM Core Operators

This file contains basic but functional CUDA kernels for:
- Matrix Multiplication (MatMul)
- RMS Normalization (RMSNorm)
- Rotary Positional Embedding (RoPE)
- SwiGLU Activation
- Scaled Dot-Product Attention

Note: These are educational implementations. Production kernels would be
highly optimized with shared memory, tensor cores, etc.
*/

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d code=%d, reason: %s\n", \
                    __FILE__, __LINE__, error, cudaGetErrorString(error)); \
            exit(1); \
        } \
    } while(0)

#define BLOCK_SIZE 256

// ============================================================================
// MatMul Kernel: C = A @ B
// A: (m, k), B: (k, n), C: (m, n)
// ============================================================================

__global__ void matmul_kernel(
    const float* A, const float* B, float* C,
    int m, int k, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] = sum;
    }
}

void matmul_cuda(
    const float* d_A, const float* d_B, float* d_C,
    int m, int k, int n)
{
    dim3 blockDim(16, 16);
    dim3 gridDim((n + blockDim.x - 1) / blockDim.x,
                 (m + blockDim.y - 1) / blockDim.y);

    matmul_kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, m, k, n);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// RMSNorm Kernel: y = (x / RMS(x)) * weight
// Normalizes across last dimension
// ============================================================================

__global__ void rmsnorm_kernel(
    const float* x, const float* weight, float* y,
    int batch, int seq_len, int hidden_dim, float eps)
{
    // Each block processes one sequence position
    int b = blockIdx.x;
    int s = blockIdx.y;

    if (b >= batch || s >= seq_len) return;

    // Compute RMS for this position
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float val = x[(b * seq_len + s) * hidden_dim + d];
        sum_sq += val * val;
    }

    // Reduce sum_sq across threads
    __shared__ float shared_sum[BLOCK_SIZE];
    shared_sum[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float rms = sqrtf(shared_sum[0] / hidden_dim + eps);

    // Normalize and scale
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float val = x[(b * seq_len + s) * hidden_dim + d];
        y[(b * seq_len + s) * hidden_dim + d] = (val / rms) * weight[d];
    }
}

void rmsnorm_cuda(
    const float* d_x, const float* d_weight, float* d_y,
    int batch, int seq_len, int hidden_dim, float eps)
{
    dim3 gridDim(batch, seq_len);
    dim3 blockDim(BLOCK_SIZE);

    rmsnorm_kernel<<<gridDim, blockDim>>>(d_x, d_weight, d_y, batch, seq_len, hidden_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// RoPE Kernel: Apply rotation matrices for positional encoding
// Rotates pairs of features using precomputed cos/sin
// ============================================================================

__global__ void rope_kernel(
    const float* x, const float* cos_freqs, const float* sin_freqs,
    float* y, int batch, int seq_len, int hidden_dim)
{
    int b = blockIdx.z;
    int s = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || s >= seq_len || d >= hidden_dim / 2) return;

    int idx = (b * seq_len + s) * hidden_dim + d * 2;
    int freq_idx = s * (hidden_dim / 2) + d;

    float x0 = x[idx];
    float x1 = x[idx + 1];
    float cos_val = cos_freqs[freq_idx];
    float sin_val = sin_freqs[freq_idx];

    // Apply 2D rotation matrix
    y[idx] = x0 * cos_val - x1 * sin_val;
    y[idx + 1] = x0 * sin_val + x1 * cos_val;
}

void rope_cuda(
    const float* d_x, const float* d_cos_freqs, const float* d_sin_freqs,
    float* d_y, int batch, int seq_len, int hidden_dim)
{
    dim3 blockDim(256);
    dim3 gridDim((hidden_dim / 2 + blockDim.x - 1) / blockDim.x, seq_len, batch);

    rope_kernel<<<gridDim, blockDim>>>(d_x, d_cos_freqs, d_sin_freqs, d_y,
                                       batch, seq_len, hidden_dim);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// SwiGLU Kernel: output = swish(gate) * up
// ============================================================================

__global__ void swiglu_kernel(
    const float* x, const float* gate_weight, const float* up_weight,
    const float* bias, float* y,
    int batch, int in_features, int out_features)
{
    int b = blockIdx.x;
    int o = threadIdx.x;

    if (b >= batch || o >= out_features) return;

    // Compute gate projection
    float gate_val = (bias != nullptr) ? bias[o] : 0.0f;
    for (int i = 0; i < in_features; i++) {
        gate_val += x[b * in_features + i] * gate_weight[o * in_features + i];
    }

    // Compute up projection
    float up_val = 0.0f;
    for (int i = 0; i < in_features; i++) {
        up_val += x[b * in_features + i] * up_weight[o * in_features + i];
    }

    // Apply Swish: swish(x) = x * sigmoid(x)
    float sigmoid_gate = 1.0f / (1.0f + expf(-gate_val));
    float swished = gate_val * sigmoid_gate;

    y[b * out_features + o] = swished * up_val;
}

void swiglu_cuda(
    const float* d_x, const float* d_gate_weight, const float* d_up_weight,
    const float* d_bias, float* d_y,
    int batch, int in_features, int out_features)
{
    for (int b = 0; b < batch; b++) {
        swiglu_kernel<<<1, out_features>>>(d_x, d_gate_weight, d_up_weight,
                                           d_bias, d_y, batch, in_features, out_features);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Softmax Kernel: Used by attention
// ============================================================================

__global__ void softmax_kernel(
    const float* scores, float* weights,
    int batch, int seq_len, int kv_len)
{
    int b = blockIdx.x;
    int q = blockIdx.y;

    if (b >= batch || q >= seq_len) return;

    int start_idx = (b * seq_len + q) * kv_len;

    // Find max for numerical stability
    float max_val = -1e9f;
    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        max_val = fmaxf(max_val, scores[start_idx + k]);
    }

    __shared__ float shared_max;
    if (threadIdx.x == 0) shared_max = max_val;
    __syncthreads();

    // Compute exp and sum
    float sum_exp = 0.0f;
    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        float exp_val = expf(scores[start_idx + k] - shared_max);
        weights[start_idx + k] = exp_val;
        sum_exp += exp_val;
    }

    // Reduce sum_exp
    __shared__ float shared_sum;
    __syncthreads();
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();

    atomicAdd(&shared_sum, sum_exp);
    __syncthreads();

    // Normalize
    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        weights[start_idx + k] /= shared_sum;
    }
}

void softmax_cuda(
    const float* d_scores, float* d_weights,
    int batch, int seq_len, int kv_len)
{
    dim3 gridDim(batch, seq_len);
    dim3 blockDim(BLOCK_SIZE);

    softmax_kernel<<<gridDim, blockDim>>>(d_scores, d_weights, batch, seq_len, kv_len);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Attention Kernel: Compute scaled dot-product attention
// Q: (batch, seq_len, d_k), K,V: (batch, kv_len, d_k)
// ============================================================================

__global__ void attention_kernel(
    const float* Q, const float* K, const float* V,
    const float* attn_weights, float* output,
    int batch, int seq_len, int kv_len, int d_k)
{
    int b = blockIdx.z;
    int q = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || q >= seq_len || d >= d_k) return;

    float sum = 0.0f;
    for (int k = 0; k < kv_len; k++) {
        int weight_idx = (b * seq_len + q) * kv_len + k;
        int v_idx = (b * kv_len + k) * d_k + d;
        sum += attn_weights[weight_idx] * V[v_idx];
    }

    int out_idx = (b * seq_len + q) * d_k + d;
    output[out_idx] = sum;
}

void attention_cuda(
    const float* d_Q, const float* d_K, const float* d_V,
    const float* d_attn_weights, float* d_output,
    int batch, int seq_len, int kv_len, int d_k)
{
    dim3 blockDim(256);
    dim3 gridDim((d_k + blockDim.x - 1) / blockDim.x, seq_len, batch);

    attention_kernel<<<gridDim, blockDim>>>(d_Q, d_K, d_V, d_attn_weights,
                                            d_output, batch, seq_len, kv_len, d_k);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Utility: Matrix multiplication for attention scores QK^T
// ============================================================================

__global__ void matmul_attention_kernel(
    const float* Q, const float* K, float* scores,
    float scale, int batch, int seq_len, int kv_len, int d_k)
{
    int b = blockIdx.z;
    int q = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || q >= seq_len || k >= kv_len) return;

    float sum = 0.0f;
    for (int d = 0; d < d_k; d++) {
        int q_idx = (b * seq_len + q) * d_k + d;
        int k_idx = (b * kv_len + k) * d_k + d;
        sum += Q[q_idx] * K[k_idx];
    }

    int score_idx = (b * seq_len + q) * kv_len + k;
    scores[score_idx] = sum * scale;
}

void matmul_attention_cuda(
    const float* d_Q, const float* d_K, float* d_scores,
    float scale, int batch, int seq_len, int kv_len, int d_k)
{
    dim3 blockDim(256);
    dim3 gridDim((kv_len + blockDim.x - 1) / blockDim.x, seq_len, batch);

    matmul_attention_kernel<<<gridDim, blockDim>>>(d_Q, d_K, d_scores,
                                                   scale, batch, seq_len, kv_len, d_k);
    CUDA_CHECK(cudaGetLastError());
}
