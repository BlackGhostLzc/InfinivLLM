/*
PyBind11 Bindings for nanovLLM CUDA Kernels

Exposes C++ CUDA kernel wrappers to Python via pybind11.
*/

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <cstring>

namespace py = pybind11;

// Forward declarations of CUDA kernel functions
void matmul_cuda(const float* d_A, const float* d_B, float* d_C, int m, int k, int n);
void rmsnorm_cuda(const float* d_x, const float* d_weight, float* d_y,
                  int batch, int seq_len, int hidden_dim, float eps);
void rope_cuda(const float* d_x, const float* d_cos_freqs, const float* d_sin_freqs,
               float* d_y, int batch, int seq_len, int hidden_dim);
void swiglu_cuda(const float* d_x, const float* d_gate_weight, const float* d_up_weight,
                 const float* d_bias, float* d_y,
                 int batch, int in_features, int out_features);
void matmul_attention_cuda(const float* d_Q, const float* d_K, float* d_scores,
                          float scale, int batch, int seq_len, int kv_len, int d_k);
void softmax_cuda(const float* d_scores, float* d_weights,
                  int batch, int seq_len, int kv_len);
void attention_cuda(const float* d_Q, const float* d_K, const float* d_V,
                   const float* d_attn_weights, float* d_output,
                   int batch, int seq_len, int kv_len, int d_k);

// ============================================================================
// Python Wrapper Functions
// ============================================================================

py::array_t<float> py_matmul(
    py::array_t<float> A, py::array_t<float> B)
{
    // Get array info
    auto buf_A = A.request();
    auto buf_B = B.request();
    auto shape_A = A.shape();
    auto shape_B = B.shape();

    if (shape_A.size() < 2 || shape_B.size() < 2) {
        throw std::runtime_error("Input arrays must be at least 2D");
    }

    int m = shape_A[shape_A.size() - 2];
    int k = shape_A[shape_A.size() - 1];
    int n = shape_B[shape_B.size() - 1];

    if (k != shape_B[shape_B.size() - 2]) {
        throw std::runtime_error("Incompatible dimensions for matmul");
    }

    // Allocate output
    py::array_t<float> C({m, n});
    auto buf_C = C.request();

    // Copy input to GPU
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, m * k * sizeof(float));
    cudaMalloc(&d_B, k * n * sizeof(float));
    cudaMalloc(&d_C, m * n * sizeof(float));

    cudaMemcpy(d_A, buf_A.ptr, m * k * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, buf_B.ptr, k * n * sizeof(float), cudaMemcpyHostToDevice);

    // Call CUDA kernel
    matmul_cuda(d_A, d_B, d_C, m, k, n);

    // Copy result back
    cudaMemcpy(buf_C.ptr, d_C, m * n * sizeof(float), cudaMemcpyDeviceToHost);

    // Free GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return C;
}

py::array_t<float> py_rmsnorm(
    py::array_t<float> x, py::array_t<float> weight, float eps)
{
    auto buf_x = x.request();
    auto buf_w = weight.request();
    auto shape_x = x.shape();

    if (shape_x.size() < 2) {
        throw std::runtime_error("Input must be at least 2D");
    }

    int batch = shape_x[0];
    int seq_len = shape_x[1];
    int hidden_dim = shape_x[2];

    if (hidden_dim != weight.shape(0)) {
        throw std::runtime_error("Weight dimension must match hidden dimension");
    }

    py::array_t<float> y(shape_x);
    auto buf_y = y.request();

    float *d_x, *d_w, *d_y;
    int total_size = batch * seq_len * hidden_dim;
    int weight_size = hidden_dim;

    cudaMalloc(&d_x, total_size * sizeof(float));
    cudaMalloc(&d_w, weight_size * sizeof(float));
    cudaMalloc(&d_y, total_size * sizeof(float));

    cudaMemcpy(d_x, buf_x.ptr, total_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, buf_w.ptr, weight_size * sizeof(float), cudaMemcpyHostToDevice);

    rmsnorm_cuda(d_x, d_w, d_y, batch, seq_len, hidden_dim, eps);

    cudaMemcpy(buf_y.ptr, d_y, total_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_y);

    return y;
}

py::array_t<float> py_rope(
    py::array_t<float> x, py::array_t<float> cos_freqs, py::array_t<float> sin_freqs)
{
    auto buf_x = x.request();
    auto buf_cos = cos_freqs.request();
    auto buf_sin = sin_freqs.request();
    auto shape_x = x.shape();

    int batch = shape_x[0];
    int seq_len = shape_x[1];
    int hidden_dim = shape_x[2];

    py::array_t<float> y(shape_x);
    auto buf_y = y.request();

    float *d_x, *d_cos, *d_sin, *d_y;
    int x_size = batch * seq_len * hidden_dim;
    int freq_size = seq_len * (hidden_dim / 2);

    cudaMalloc(&d_x, x_size * sizeof(float));
    cudaMalloc(&d_cos, freq_size * sizeof(float));
    cudaMalloc(&d_sin, freq_size * sizeof(float));
    cudaMalloc(&d_y, x_size * sizeof(float));

    cudaMemcpy(d_x, buf_x.ptr, x_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cos, buf_cos.ptr, freq_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin, buf_sin.ptr, freq_size * sizeof(float), cudaMemcpyHostToDevice);

    rope_cuda(d_x, d_cos, d_sin, d_y, batch, seq_len, hidden_dim);

    cudaMemcpy(buf_y.ptr, d_y, x_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_cos);
    cudaFree(d_sin);
    cudaFree(d_y);

    return y;
}

py::array_t<float> py_swiglu(
    py::array_t<float> x, py::array_t<float> gate_weight, py::array_t<float> up_weight,
    py::object bias_obj)
{
    auto buf_x = x.request();
    auto buf_gw = gate_weight.request();
    auto buf_uw = up_weight.request();
    auto shape_x = x.shape();

    int batch = shape_x[0];
    int in_features = shape_x[1];
    int out_features = gate_weight.shape(0);

    py::array_t<float> y({batch, out_features});
    auto buf_y = y.request();

    float *d_x, *d_gw, *d_uw, *d_bias, *d_y;
    int x_size = batch * in_features;
    int w_size = out_features * in_features;
    int y_size = batch * out_features;

    cudaMalloc(&d_x, x_size * sizeof(float));
    cudaMalloc(&d_gw, w_size * sizeof(float));
    cudaMalloc(&d_uw, w_size * sizeof(float));
    cudaMalloc(&d_y, y_size * sizeof(float));

    cudaMemcpy(d_x, buf_x.ptr, x_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gw, buf_gw.ptr, w_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_uw, buf_uw.ptr, w_size * sizeof(float), cudaMemcpyHostToDevice);

    d_bias = nullptr;
    if (!bias_obj.is_none()) {
        auto bias = bias_obj.cast<py::array_t<float>>();
        auto buf_bias = bias.request();
        cudaMalloc(&d_bias, out_features * sizeof(float));
        cudaMemcpy(d_bias, buf_bias.ptr, out_features * sizeof(float), cudaMemcpyHostToDevice);
    }

    swiglu_cuda(d_x, d_gw, d_uw, d_bias, d_y, batch, in_features, out_features);

    cudaMemcpy(buf_y.ptr, d_y, y_size * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_x);
    cudaFree(d_gw);
    cudaFree(d_uw);
    if (d_bias) cudaFree(d_bias);
    cudaFree(d_y);

    return y;
}

// ============================================================================
// PyBind11 Module Definition
// ============================================================================

PYBIND11_MODULE(nanovllm_cuda, m) {
    m.doc() = "nanovLLM CUDA kernel bindings";

    m.def("matmul", &py_matmul, "Matrix multiplication on GPU");
    m.def("rmsnorm", &py_rmsnorm, "RMS normalization on GPU",
          py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6);
    m.def("rope", &py_rope, "Rotary positional embedding on GPU");
    m.def("swiglu", &py_swiglu, "SwiGLU activation on GPU",
          py::arg("x"), py::arg("gate_weight"), py::arg("up_weight"), py::arg("bias") = py::none());
}
