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
#include <stdint.h>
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
// Uses the half-split layout matching the CPU reference implementation:
// (x[i], x[i + hidden_dim / 2]) are rotated together.
// ============================================================================

__global__ void rope_kernel(
    const float* x, const int64_t* position_ids,
    float* y, int batch, int seq_len, int hidden_dim, float base)
{
    int b = blockIdx.z;
    int s = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    int half_dim = hidden_dim / 2;
    if (b >= batch || s >= seq_len || d >= half_dim) return;

    int base_idx = (b * seq_len + s) * hidden_dim;
    float position = static_cast<float>(position_ids[s]);
    float exponent = (2.0f * d) / hidden_dim;
    float inv_freq = powf(base, -exponent);
    float angle = position * inv_freq;
    float x0 = x[base_idx + d];
    float x1 = x[base_idx + d + half_dim];
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    // Apply 2D rotation matrix
    y[base_idx + d] = x0 * cos_val - x1 * sin_val;
    y[base_idx + d + half_dim] = x1 * cos_val + x0 * sin_val;
}

void rope_cuda(
    const float* d_x, const int64_t* d_position_ids,
    float* d_y, int batch, int seq_len, int hidden_dim, float base)
{
    dim3 blockDim(256);
    dim3 gridDim((hidden_dim / 2 + blockDim.x - 1) / blockDim.x, seq_len, batch);

    rope_kernel<<<gridDim, blockDim>>>(d_x, d_position_ids, d_y,
                                       batch, seq_len, hidden_dim, base);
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
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;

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
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((out_features + blockDim.x - 1) / blockDim.x, batch);

    swiglu_kernel<<<gridDim, blockDim>>>(d_x, d_gate_weight, d_up_weight,
                                         d_bias, d_y, batch, in_features, out_features);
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
    float max_val = -INFINITY;
    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        max_val = fmaxf(max_val, scores[start_idx + k]);
    }

    __shared__ float shared_max[BLOCK_SIZE];
    shared_max[threadIdx.x] = max_val;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_max[threadIdx.x] = fmaxf(
                shared_max[threadIdx.x],
                shared_max[threadIdx.x + stride]
            );
        }
        __syncthreads();
    }

    float row_max = shared_max[0];

    // Compute exp and sum
    float sum_exp = 0.0f;
    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        float exp_val = expf(scores[start_idx + k] - row_max);
        weights[start_idx + k] = exp_val;
        sum_exp += exp_val;
    }

    // Reduce sum_exp
    __shared__ float shared_sum[BLOCK_SIZE];
    shared_sum[threadIdx.x] = sum_exp;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float row_sum = shared_sum[0];

    // Normalize
    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        weights[start_idx + k] /= row_sum;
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
    int batch, int seq_len, int kv_len, int d_v)
{
    int b = blockIdx.z;
    int q = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || q >= seq_len || d >= d_v) return;

    float sum = 0.0f;
    for (int k = 0; k < kv_len; k++) {
        int weight_idx = (b * seq_len + q) * kv_len + k;
        int v_idx = (b * kv_len + k) * d_v + d;
        sum += attn_weights[weight_idx] * V[v_idx];
    }

    int out_idx = (b * seq_len + q) * d_v + d;
    output[out_idx] = sum;
}

void attention_cuda(
    const float* d_Q, const float* d_K, const float* d_V,
    const float* d_attn_weights, float* d_output,
    int batch, int seq_len, int kv_len, int d_v)
{
    dim3 blockDim(256);
    dim3 gridDim((d_v + blockDim.x - 1) / blockDim.x, seq_len, batch);

    attention_kernel<<<gridDim, blockDim>>>(d_Q, d_K, d_V, d_attn_weights,
                                            d_output, batch, seq_len, kv_len, d_v);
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

// ============================================================================
// Utility kernels for resident tensor transforms
// ============================================================================

__global__ void add_broadcast_kernel(
    const float* A, const float* B, float* C, int numel,
    int o0, int o1, int o2, int o3,
    int a0, int a1, int a2, int a3,
    int as0, int as1, int as2, int as3,
    int b0, int b1, int b2, int b3,
    int bs0, int bs1, int bs2, int bs3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    int dims[4] = {o0, o1, o2, o3};
    int coords[4] = {0, 0, 0, 0};
    int tmp = idx;

    for (int i = 3; i >= 0; --i) {
        coords[i] = tmp % dims[i];
        tmp /= dims[i];
    }

    int a_idx =
        ((a0 == 1 ? 0 : coords[0]) * as0) +
        ((a1 == 1 ? 0 : coords[1]) * as1) +
        ((a2 == 1 ? 0 : coords[2]) * as2) +
        ((a3 == 1 ? 0 : coords[3]) * as3);

    int b_idx =
        ((b0 == 1 ? 0 : coords[0]) * bs0) +
        ((b1 == 1 ? 0 : coords[1]) * bs1) +
        ((b2 == 1 ? 0 : coords[2]) * bs2) +
        ((b3 == 1 ? 0 : coords[3]) * bs3);

    C[idx] = A[a_idx] + B[b_idx];
}

void add_broadcast_cuda(
    const float* d_A, const float* d_B, float* d_C, int numel,
    int o0, int o1, int o2, int o3,
    int a0, int a1, int a2, int a3,
    int as0, int as1, int as2, int as3,
    int b0, int b1, int b2, int b3,
    int bs0, int bs1, int bs2, int bs3)
{
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((numel + blockDim.x - 1) / blockDim.x);

    add_broadcast_kernel<<<gridDim, blockDim>>>(
        d_A, d_B, d_C, numel,
        o0, o1, o2, o3,
        a0, a1, a2, a3,
        as0, as1, as2, as3,
        b0, b1, b2, b3,
        bs0, bs1, bs2, bs3
    );
    CUDA_CHECK(cudaGetLastError());
}

__global__ void transpose_kernel(
    const float* input, float* output, int numel,
    int o0, int o1, int o2, int o3,
    int is0, int is1, int is2, int is3,
    int ax0, int ax1, int ax2, int ax3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    int dims[4] = {o0, o1, o2, o3};
    int coords[4] = {0, 0, 0, 0};
    int input_coords[4] = {0, 0, 0, 0};
    int tmp = idx;

    for (int i = 3; i >= 0; --i) {
        coords[i] = tmp % dims[i];
        tmp /= dims[i];
    }

    input_coords[ax0] = coords[0];
    input_coords[ax1] = coords[1];
    input_coords[ax2] = coords[2];
    input_coords[ax3] = coords[3];

    int input_idx =
        input_coords[0] * is0 +
        input_coords[1] * is1 +
        input_coords[2] * is2 +
        input_coords[3] * is3;

    output[idx] = input[input_idx];
}

void transpose_cuda(
    const float* d_input, float* d_output, int numel,
    int o0, int o1, int o2, int o3,
    int is0, int is1, int is2, int is3,
    int ax0, int ax1, int ax2, int ax3)
{
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((numel + blockDim.x - 1) / blockDim.x);

    transpose_kernel<<<gridDim, blockDim>>>(
        d_input, d_output, numel,
        o0, o1, o2, o3,
        is0, is1, is2, is3,
        ax0, ax1, ax2, ax3
    );
    CUDA_CHECK(cudaGetLastError());
}

__global__ void embedding_lookup_kernel(
    const float* weights, const int64_t* indices, float* output,
    int num_indices, int hidden_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_indices * hidden_dim;
    if (idx >= total) return;

    int row = idx / hidden_dim;
    int col = idx % hidden_dim;
    int64_t token_id = indices[row];

    output[idx] = weights[token_id * hidden_dim + col];
}

void embedding_lookup_cuda(
    const float* d_weights, const int64_t* d_indices, float* d_output,
    int num_indices, int hidden_dim)
{
    int total = num_indices * hidden_dim;
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim((total + blockDim.x - 1) / blockDim.x);

    embedding_lookup_kernel<<<gridDim, blockDim>>>(
        d_weights, d_indices, d_output, num_indices, hidden_dim
    );
    CUDA_CHECK(cudaGetLastError());
}
