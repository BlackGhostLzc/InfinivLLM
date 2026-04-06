/*
PyBind11 Bindings for nanovLLM CUDA Kernels

Exposes resident CUDA device arrays to Python so model weights and intermediates
can remain on device across operator calls.
*/

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t error = call;                                               \
        if (error != cudaSuccess) {                                             \
            throw std::runtime_error(                                           \
                std::string("CUDA error: ") + cudaGetErrorString(error));       \
        }                                                                       \
    } while (0)

// Forward declarations of CUDA kernel functions
void matmul_cuda(const float* d_A, const float* d_B, float* d_C, int m, int k, int n);
void rmsnorm_cuda(
    const float* d_x,
    const float* d_weight,
    float* d_y,
    int batch,
    int seq_len,
    int hidden_dim,
    float eps
);
void rope_cuda(
    const float* d_x,
    const int64_t* d_position_ids,
    float* d_y,
    int batch,
    int seq_len,
    int hidden_dim,
    float base
);
void swiglu_cuda(
    const float* d_x,
    const float* d_gate_weight,
    const float* d_up_weight,
    const float* d_bias,
    float* d_y,
    int batch,
    int in_features,
    int out_features
);
void matmul_attention_cuda(
    const float* d_Q,
    const float* d_K,
    float* d_scores,
    float scale,
    int batch,
    int seq_len,
    int kv_len,
    int d_k
);
void softmax_cuda(const float* d_scores, float* d_weights, int batch, int seq_len, int kv_len);
void attention_cuda(
    const float* d_Q,
    const float* d_K,
    const float* d_V,
    const float* d_attn_weights,
    float* d_output,
    int batch,
    int seq_len,
    int kv_len,
    int d_v
);
void add_broadcast_cuda(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int numel,
    int o0,
    int o1,
    int o2,
    int o3,
    int a0,
    int a1,
    int a2,
    int a3,
    int as0,
    int as1,
    int as2,
    int as3,
    int b0,
    int b1,
    int b2,
    int b3,
    int bs0,
    int bs1,
    int bs2,
    int bs3
);
void transpose_cuda(
    const float* d_input,
    float* d_output,
    int numel,
    int o0,
    int o1,
    int o2,
    int o3,
    int is0,
    int is1,
    int is2,
    int is3,
    int ax0,
    int ax1,
    int ax2,
    int ax3
);
void embedding_lookup_cuda(
    const float* d_weights,
    const int64_t* d_indices,
    float* d_output,
    int num_indices,
    int hidden_dim
);

namespace {

enum class ScalarType {
    Float32,
    Int64,
};

const char* dtype_name(ScalarType dtype) {
    switch (dtype) {
        case ScalarType::Float32:
            return "float32";
        case ScalarType::Int64:
            return "int64";
        default:
            throw std::runtime_error("Unsupported scalar type");
    }
}

size_t element_size(ScalarType dtype) {
    switch (dtype) {
        case ScalarType::Float32:
            return sizeof(float);
        case ScalarType::Int64:
            return sizeof(int64_t);
        default:
            throw std::runtime_error("Unsupported scalar type");
    }
}

template <typename T>
py::array_t<T> allocate_host_array(const std::vector<ssize_t>& shape) {
    return py::array_t<T>(py::array::ShapeContainer(shape.begin(), shape.end()));
}

size_t numel_of_shape(const std::vector<ssize_t>& shape) {
    size_t total = 1;
    for (ssize_t dim : shape) {
        if (dim < 0) {
            throw std::runtime_error("Shape dimensions must be non-negative");
        }
        total *= static_cast<size_t>(dim);
    }
    return total;
}

std::vector<ssize_t> parse_shape(const py::handle& shape_obj) {
    std::vector<ssize_t> shape;
    if (py::isinstance<py::int_>(shape_obj)) {
        shape.push_back(py::cast<ssize_t>(shape_obj));
        return shape;
    }

    for (const py::handle& item : shape_obj) {
        shape.push_back(py::cast<ssize_t>(item));
    }
    return shape;
}

std::vector<ssize_t> resolve_reshape_shape(
    const std::vector<ssize_t>& current_shape,
    std::vector<ssize_t> requested_shape
) {
    const size_t current_numel = numel_of_shape(current_shape);
    ssize_t infer_index = -1;
    size_t known_numel = 1;

    for (size_t i = 0; i < requested_shape.size(); ++i) {
        const ssize_t dim = requested_shape[i];
        if (dim == -1) {
            if (infer_index != -1) {
                throw std::runtime_error("Only one reshape dimension can be -1");
            }
            infer_index = static_cast<ssize_t>(i);
            continue;
        }
        if (dim < 0) {
            throw std::runtime_error("Reshape dimensions must be >= -1");
        }
        known_numel *= static_cast<size_t>(dim);
    }

    if (infer_index != -1) {
        if (known_numel == 0 || current_numel % known_numel != 0) {
            throw std::runtime_error("Cannot infer reshape dimension");
        }
        requested_shape[static_cast<size_t>(infer_index)] =
            static_cast<ssize_t>(current_numel / known_numel);
    }

    if (numel_of_shape(requested_shape) != current_numel) {
        throw std::runtime_error("Reshape changes the number of elements");
    }

    return requested_shape;
}

int normalize_axis(int axis, size_t ndim) {
    if (axis < 0) {
        axis += static_cast<int>(ndim);
    }
    if (axis < 0 || axis >= static_cast<int>(ndim)) {
        throw std::runtime_error("Axis out of range");
    }
    return axis;
}

std::vector<int> normalize_axes(const std::vector<int>& axes, size_t ndim) {
    if (axes.size() != ndim) {
        throw std::runtime_error("Number of axes must match tensor rank");
    }

    std::vector<int> normalized;
    std::vector<bool> seen(ndim, false);
    normalized.reserve(ndim);
    for (int axis : axes) {
        int resolved = axis;
        if (resolved < 0) {
            resolved += static_cast<int>(ndim);
        }
        if (resolved < 0 || resolved >= static_cast<int>(ndim) || seen[resolved]) {
            throw std::runtime_error("Invalid transpose axes");
        }
        seen[resolved] = true;
        normalized.push_back(resolved);
    }
    return normalized;
}

std::vector<ssize_t> broadcast_shape(
    const std::vector<ssize_t>& lhs,
    const std::vector<ssize_t>& rhs
) {
    const size_t ndim = std::max(lhs.size(), rhs.size());
    std::vector<ssize_t> output(ndim, 1);

    for (size_t i = 0; i < ndim; ++i) {
        const ssize_t lhs_dim = i < ndim - lhs.size() ? 1 : lhs[i - (ndim - lhs.size())];
        const ssize_t rhs_dim = i < ndim - rhs.size() ? 1 : rhs[i - (ndim - rhs.size())];
        if (lhs_dim != rhs_dim && lhs_dim != 1 && rhs_dim != 1) {
            throw std::runtime_error("Shapes are not broadcast-compatible");
        }
        output[i] = std::max(lhs_dim, rhs_dim);
    }

    return output;
}

std::vector<int> pad_shape4(const std::vector<ssize_t>& shape) {
    if (shape.size() > 4) {
        throw std::runtime_error("CUDA tensor transform kernels support up to 4D tensors");
    }

    std::vector<int> padded(4, 1);
    const size_t shift = 4 - shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
        padded[shift + i] = static_cast<int>(shape[i]);
    }
    return padded;
}

std::vector<int> row_major_strides_padded4(const std::vector<ssize_t>& shape) {
    std::vector<int> padded_shape = pad_shape4(shape);
    std::vector<int> strides(4, 1);
    int running = 1;
    for (int i = 3; i >= 0; --i) {
        strides[i] = running;
        running *= padded_shape[i];
    }
    return strides;
}

std::vector<int> pad_axes4(const std::vector<int>& axes, size_t ndim) {
    if (ndim > 4) {
        throw std::runtime_error("CUDA transpose supports up to 4D tensors");
    }

    const int shift = 4 - static_cast<int>(ndim);
    std::vector<int> padded;
    padded.reserve(4);
    for (int axis = 0; axis < shift; ++axis) {
        padded.push_back(axis);
    }
    for (int axis : axes) {
        padded.push_back(axis + shift);
    }
    return padded;
}

std::vector<ssize_t> permute_shape(
    const std::vector<ssize_t>& shape,
    const std::vector<int>& axes
) {
    std::vector<ssize_t> output;
    output.reserve(shape.size());
    for (int axis : axes) {
        output.push_back(shape[static_cast<size_t>(axis)]);
    }
    return output;
}

struct DeviceStorage {
    void* ptr = nullptr;
    size_t bytes = 0;
    int device_index = 0;
    ScalarType dtype = ScalarType::Float32;

    ~DeviceStorage() {
        if (ptr == nullptr) {
            return;
        }

        int previous_device = -1;
        cudaGetDevice(&previous_device);
        if (cudaSetDevice(device_index) == cudaSuccess) {
            cudaFree(ptr);
        }
        if (previous_device >= 0) {
            cudaSetDevice(previous_device);
        }
    }
};

class DeviceArray {
public:
    DeviceArray(std::shared_ptr<DeviceStorage> storage, std::vector<ssize_t> shape)
        : storage_(std::move(storage)), shape_(std::move(shape)) {
        const size_t expected_bytes = numel() * element_size(dtype());
        if (expected_bytes != storage_->bytes) {
            throw std::runtime_error("DeviceArray shape does not match storage size");
        }
    }

    const std::vector<ssize_t>& shape() const { return shape_; }
    size_t ndim() const { return shape_.size(); }
    size_t numel() const { return numel_of_shape(shape_); }
    size_t nbytes() const { return numel() * element_size(dtype()); }
    int device_index() const { return storage_->device_index; }
    ScalarType dtype() const { return storage_->dtype; }

    void* raw_ptr() const { return storage_->ptr; }

    template <typename T>
    T* data_as() const {
        return static_cast<T*>(storage_->ptr);
    }

    std::shared_ptr<DeviceArray> reshape(const std::vector<ssize_t>& requested_shape) const {
        return std::make_shared<DeviceArray>(
            storage_,
            resolve_reshape_shape(shape_, requested_shape)
        );
    }

    py::object to_numpy() const {
        CUDA_CHECK(cudaSetDevice(device_index()));

        if (dtype() == ScalarType::Float32) {
            py::array_t<float> host = allocate_host_array<float>(shape_);
            if (nbytes() > 0) {
                CUDA_CHECK(cudaMemcpy(
                    host.mutable_data(),
                    data_as<float>(),
                    nbytes(),
                    cudaMemcpyDeviceToHost
                ));
            }
            return std::move(host);
        }

        py::array_t<int64_t> host = allocate_host_array<int64_t>(shape_);
        if (nbytes() > 0) {
            CUDA_CHECK(cudaMemcpy(
                host.mutable_data(),
                data_as<int64_t>(),
                nbytes(),
                cudaMemcpyDeviceToHost
            ));
        }
        return std::move(host);
    }

private:
    std::shared_ptr<DeviceStorage> storage_;
    std::vector<ssize_t> shape_;
};

using DeviceArrayPtr = std::shared_ptr<DeviceArray>;

DeviceArrayPtr allocate_device_array(
    ScalarType dtype,
    const std::vector<ssize_t>& shape,
    int device_index
) {
    auto storage = std::make_shared<DeviceStorage>();
    storage->bytes = numel_of_shape(shape) * element_size(dtype);
    storage->device_index = device_index;
    storage->dtype = dtype;

    CUDA_CHECK(cudaSetDevice(device_index));
    if (storage->bytes > 0) {
        CUDA_CHECK(cudaMalloc(&storage->ptr, storage->bytes));
    }

    return std::make_shared<DeviceArray>(storage, shape);
}

void require_same_device(const DeviceArrayPtr& lhs, const DeviceArrayPtr& rhs) {
    if (lhs->device_index() != rhs->device_index()) {
        throw std::runtime_error("CUDA arrays must be on the same device");
    }
}

void require_float32(const DeviceArrayPtr& array, const std::string& name) {
    if (array->dtype() != ScalarType::Float32) {
        throw std::runtime_error(name + " must be float32");
    }
}

void require_int64(const DeviceArrayPtr& array, const std::string& name) {
    if (array->dtype() != ScalarType::Int64) {
        throw std::runtime_error(name + " must be int64");
    }
}

void py_set_device(int device_index) {
    CUDA_CHECK(cudaSetDevice(device_index));
}

void py_synchronize() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

DeviceArrayPtr py_from_numpy(py::array array, int device_index) {
    py::buffer_info info = array.request();
    std::vector<ssize_t> shape(info.shape.begin(), info.shape.end());

    ScalarType dtype;
    if (py::dtype::of<float>().is(array.dtype())) {
        dtype = ScalarType::Float32;
    } else if (py::dtype::of<int64_t>().is(array.dtype())) {
        dtype = ScalarType::Int64;
    } else {
        throw std::runtime_error("from_numpy only supports float32 and int64 arrays");
    }

    DeviceArrayPtr device_array = allocate_device_array(dtype, shape, device_index);
    if (device_array->nbytes() > 0) {
        CUDA_CHECK(cudaMemcpy(
            device_array->raw_ptr(),
            info.ptr,
            device_array->nbytes(),
            cudaMemcpyHostToDevice
        ));
    }
    return device_array;
}

DeviceArrayPtr py_matmul(const DeviceArrayPtr& A, const DeviceArrayPtr& B) {
    require_same_device(A, B);
    require_float32(A, "A");
    require_float32(B, "B");

    if (A->ndim() != 2 || B->ndim() != 2) {
        throw std::runtime_error("matmul expects two 2D arrays");
    }

    const int m = static_cast<int>(A->shape()[0]);
    const int k = static_cast<int>(A->shape()[1]);
    const int b_k = static_cast<int>(B->shape()[0]);
    const int n = static_cast<int>(B->shape()[1]);
    if (k != b_k) {
        throw std::runtime_error("Incompatible dimensions for matmul");
    }

    CUDA_CHECK(cudaSetDevice(A->device_index()));
    DeviceArrayPtr C = allocate_device_array(
        ScalarType::Float32,
        {A->shape()[0], B->shape()[1]},
        A->device_index()
    );
    matmul_cuda(A->data_as<float>(), B->data_as<float>(), C->data_as<float>(), m, k, n);
    return C;
}

DeviceArrayPtr py_rmsnorm(const DeviceArrayPtr& x, const DeviceArrayPtr& weight, float eps) {
    require_same_device(x, weight);
    require_float32(x, "x");
    require_float32(weight, "weight");

    if (x->ndim() != 3) {
        throw std::runtime_error("rmsnorm expects a 3D input tensor");
    }
    if (weight->ndim() != 1) {
        throw std::runtime_error("rmsnorm weight must be 1D");
    }
    if (weight->shape()[0] != x->shape()[2]) {
        throw std::runtime_error("Weight dimension must match hidden dimension");
    }

    const int batch = static_cast<int>(x->shape()[0]);
    const int seq_len = static_cast<int>(x->shape()[1]);
    const int hidden_dim = static_cast<int>(x->shape()[2]);

    CUDA_CHECK(cudaSetDevice(x->device_index()));
    DeviceArrayPtr y = allocate_device_array(ScalarType::Float32, x->shape(), x->device_index());
    rmsnorm_cuda(
        x->data_as<float>(),
        weight->data_as<float>(),
        y->data_as<float>(),
        batch,
        seq_len,
        hidden_dim,
        eps
    );
    return y;
}

DeviceArrayPtr py_rope(
    const DeviceArrayPtr& x,
    const DeviceArrayPtr& position_ids,
    float base
) {
    require_same_device(x, position_ids);
    require_float32(x, "x");
    require_int64(position_ids, "position_ids");

    if (x->ndim() != 3) {
        throw std::runtime_error("rope expects a 3D input tensor");
    }
    if (position_ids->ndim() != 1) {
        throw std::runtime_error("position_ids must be 1D");
    }
    if (x->shape()[1] != position_ids->shape()[0]) {
        throw std::runtime_error("position_ids length must match seq_len");
    }
    if (x->shape()[2] % 2 != 0) {
        throw std::runtime_error("rope hidden dimension must be even");
    }

    const int batch = static_cast<int>(x->shape()[0]);
    const int seq_len = static_cast<int>(x->shape()[1]);
    const int hidden_dim = static_cast<int>(x->shape()[2]);

    CUDA_CHECK(cudaSetDevice(x->device_index()));
    DeviceArrayPtr y = allocate_device_array(ScalarType::Float32, x->shape(), x->device_index());
    rope_cuda(
        x->data_as<float>(),
        position_ids->data_as<int64_t>(),
        y->data_as<float>(),
        batch,
        seq_len,
        hidden_dim,
        base
    );
    return y;
}

DeviceArrayPtr py_swiglu(
    const DeviceArrayPtr& x,
    const DeviceArrayPtr& gate_weight,
    const DeviceArrayPtr& up_weight,
    py::object bias_obj
) {
    require_same_device(x, gate_weight);
    require_same_device(x, up_weight);
    require_float32(x, "x");
    require_float32(gate_weight, "gate_weight");
    require_float32(up_weight, "up_weight");

    if (x->ndim() != 2) {
        throw std::runtime_error("swiglu expects a 2D input tensor");
    }
    if (gate_weight->ndim() != 2 || up_weight->ndim() != 2) {
        throw std::runtime_error("swiglu weights must be 2D");
    }
    if (gate_weight->shape() != up_weight->shape()) {
        throw std::runtime_error("swiglu weight shapes must match");
    }
    if (gate_weight->shape()[1] != x->shape()[1]) {
        throw std::runtime_error("swiglu input dimension mismatch");
    }

    DeviceArrayPtr bias;
    if (!bias_obj.is_none()) {
        bias = bias_obj.cast<DeviceArrayPtr>();
        require_same_device(x, bias);
        require_float32(bias, "bias");
        if (bias->ndim() != 1 || bias->shape()[0] != gate_weight->shape()[0]) {
            throw std::runtime_error("swiglu bias must be 1D and match out_features");
        }
    }

    const int batch = static_cast<int>(x->shape()[0]);
    const int in_features = static_cast<int>(x->shape()[1]);
    const int out_features = static_cast<int>(gate_weight->shape()[0]);

    CUDA_CHECK(cudaSetDevice(x->device_index()));
    DeviceArrayPtr y = allocate_device_array(
        ScalarType::Float32,
        {x->shape()[0], gate_weight->shape()[0]},
        x->device_index()
    );
    swiglu_cuda(
        x->data_as<float>(),
        gate_weight->data_as<float>(),
        up_weight->data_as<float>(),
        bias ? bias->data_as<float>() : nullptr,
        y->data_as<float>(),
        batch,
        in_features,
        out_features
    );
    return y;
}

DeviceArrayPtr py_matmul_attention(
    const DeviceArrayPtr& Q,
    const DeviceArrayPtr& K,
    float scale
) {
    require_same_device(Q, K);
    require_float32(Q, "Q");
    require_float32(K, "K");

    if (Q->ndim() != 3 || K->ndim() != 3) {
        throw std::runtime_error("matmul_attention expects 3D tensors");
    }
    if (Q->shape()[0] != K->shape()[0] || Q->shape()[2] != K->shape()[2]) {
        throw std::runtime_error("matmul_attention query/key dimension mismatch");
    }

    const int batch = static_cast<int>(Q->shape()[0]);
    const int seq_len = static_cast<int>(Q->shape()[1]);
    const int kv_len = static_cast<int>(K->shape()[1]);
    const int d_k = static_cast<int>(Q->shape()[2]);

    CUDA_CHECK(cudaSetDevice(Q->device_index()));
    DeviceArrayPtr scores = allocate_device_array(
        ScalarType::Float32,
        {Q->shape()[0], Q->shape()[1], K->shape()[1]},
        Q->device_index()
    );
    matmul_attention_cuda(
        Q->data_as<float>(),
        K->data_as<float>(),
        scores->data_as<float>(),
        scale,
        batch,
        seq_len,
        kv_len,
        d_k
    );
    return scores;
}

DeviceArrayPtr py_softmax(const DeviceArrayPtr& scores) {
    require_float32(scores, "scores");

    if (scores->ndim() != 3) {
        throw std::runtime_error("softmax expects a 3D tensor");
    }

    const int batch = static_cast<int>(scores->shape()[0]);
    const int seq_len = static_cast<int>(scores->shape()[1]);
    const int kv_len = static_cast<int>(scores->shape()[2]);

    CUDA_CHECK(cudaSetDevice(scores->device_index()));
    DeviceArrayPtr weights = allocate_device_array(
        ScalarType::Float32,
        scores->shape(),
        scores->device_index()
    );
    softmax_cuda(
        scores->data_as<float>(),
        weights->data_as<float>(),
        batch,
        seq_len,
        kv_len
    );
    return weights;
}

DeviceArrayPtr py_attention(
    const DeviceArrayPtr& Q,
    const DeviceArrayPtr& K,
    const DeviceArrayPtr& V,
    const DeviceArrayPtr& attn_weights
) {
    require_same_device(Q, K);
    require_same_device(Q, V);
    require_same_device(Q, attn_weights);
    require_float32(Q, "Q");
    require_float32(K, "K");
    require_float32(V, "V");
    require_float32(attn_weights, "attn_weights");

    if (Q->ndim() != 3 || K->ndim() != 3 || V->ndim() != 3 || attn_weights->ndim() != 3) {
        throw std::runtime_error("attention expects 3D tensors");
    }
    if (Q->shape()[0] != K->shape()[0] || Q->shape()[0] != V->shape()[0]) {
        throw std::runtime_error("attention batch dimensions must match");
    }
    if (Q->shape()[2] != K->shape()[2]) {
        throw std::runtime_error("attention query/key dimensions must match");
    }
    if (K->shape()[1] != V->shape()[1]) {
        throw std::runtime_error("attention key/value sequence lengths must match");
    }
    if (attn_weights->shape()[0] != Q->shape()[0] ||
        attn_weights->shape()[1] != Q->shape()[1] ||
        attn_weights->shape()[2] != K->shape()[1]) {
        throw std::runtime_error("attention weights shape must be (batch, seq_len, kv_len)");
    }

    const int batch = static_cast<int>(Q->shape()[0]);
    const int seq_len = static_cast<int>(Q->shape()[1]);
    const int kv_len = static_cast<int>(K->shape()[1]);
    const int d_v = static_cast<int>(V->shape()[2]);

    CUDA_CHECK(cudaSetDevice(Q->device_index()));
    DeviceArrayPtr output = allocate_device_array(
        ScalarType::Float32,
        {Q->shape()[0], Q->shape()[1], V->shape()[2]},
        Q->device_index()
    );
    attention_cuda(
        Q->data_as<float>(),
        K->data_as<float>(),
        V->data_as<float>(),
        attn_weights->data_as<float>(),
        output->data_as<float>(),
        batch,
        seq_len,
        kv_len,
        d_v
    );
    return output;
}

DeviceArrayPtr py_add(const DeviceArrayPtr& lhs, const DeviceArrayPtr& rhs) {
    require_same_device(lhs, rhs);
    require_float32(lhs, "lhs");
    require_float32(rhs, "rhs");

    std::vector<ssize_t> output_shape = broadcast_shape(lhs->shape(), rhs->shape());
    CUDA_CHECK(cudaSetDevice(lhs->device_index()));
    DeviceArrayPtr output = allocate_device_array(
        ScalarType::Float32,
        output_shape,
        lhs->device_index()
    );

    const std::vector<int> out_dims = pad_shape4(output_shape);
    const std::vector<int> lhs_dims = pad_shape4(lhs->shape());
    const std::vector<int> lhs_strides = row_major_strides_padded4(lhs->shape());
    const std::vector<int> rhs_dims = pad_shape4(rhs->shape());
    const std::vector<int> rhs_strides = row_major_strides_padded4(rhs->shape());

    add_broadcast_cuda(
        lhs->data_as<float>(),
        rhs->data_as<float>(),
        output->data_as<float>(),
        static_cast<int>(output->numel()),
        out_dims[0],
        out_dims[1],
        out_dims[2],
        out_dims[3],
        lhs_dims[0],
        lhs_dims[1],
        lhs_dims[2],
        lhs_dims[3],
        lhs_strides[0],
        lhs_strides[1],
        lhs_strides[2],
        lhs_strides[3],
        rhs_dims[0],
        rhs_dims[1],
        rhs_dims[2],
        rhs_dims[3],
        rhs_strides[0],
        rhs_strides[1],
        rhs_strides[2],
        rhs_strides[3]
    );
    return output;
}

DeviceArrayPtr py_transpose(const DeviceArrayPtr& input, const std::vector<int>& axes) {
    require_float32(input, "input");

    const std::vector<int> normalized_axes = normalize_axes(axes, input->ndim());
    const std::vector<ssize_t> output_shape = permute_shape(input->shape(), normalized_axes);
    const std::vector<int> padded_output_shape = pad_shape4(output_shape);
    const std::vector<int> input_strides = row_major_strides_padded4(input->shape());
    const std::vector<int> padded_axes = pad_axes4(normalized_axes, input->ndim());

    CUDA_CHECK(cudaSetDevice(input->device_index()));
    DeviceArrayPtr output = allocate_device_array(
        ScalarType::Float32,
        output_shape,
        input->device_index()
    );
    transpose_cuda(
        input->data_as<float>(),
        output->data_as<float>(),
        static_cast<int>(output->numel()),
        padded_output_shape[0],
        padded_output_shape[1],
        padded_output_shape[2],
        padded_output_shape[3],
        input_strides[0],
        input_strides[1],
        input_strides[2],
        input_strides[3],
        padded_axes[0],
        padded_axes[1],
        padded_axes[2],
        padded_axes[3]
    );
    return output;
}

DeviceArrayPtr py_repeat_interleave(const DeviceArrayPtr& input, int repeats, int axis) {
    if (repeats < 0) {
        throw std::runtime_error("repeats must be non-negative");
    }

    const int normalized_axis = normalize_axis(axis, input->ndim());
    std::vector<ssize_t> output_shape = input->shape();
    output_shape[static_cast<size_t>(normalized_axis)] *= repeats;

    CUDA_CHECK(cudaSetDevice(input->device_index()));
    DeviceArrayPtr output = allocate_device_array(
        input->dtype(),
        output_shape,
        input->device_index()
    );
    if (input->numel() == 0 || repeats == 0) {
        return output;
    }

    const size_t elem_size = element_size(input->dtype());
    size_t inner = 1;
    for (size_t i = static_cast<size_t>(normalized_axis + 1); i < input->ndim(); ++i) {
        inner *= static_cast<size_t>(input->shape()[i]);
    }
    size_t outer = 1;
    for (int i = 0; i < normalized_axis; ++i) {
        outer *= static_cast<size_t>(input->shape()[static_cast<size_t>(i)]);
    }

    const size_t axis_dim = static_cast<size_t>(input->shape()[static_cast<size_t>(normalized_axis)]);
    const size_t output_axis_dim = static_cast<size_t>(output_shape[static_cast<size_t>(normalized_axis)]);
    const size_t slice_bytes = inner * elem_size;

    char* dst = static_cast<char*>(output->raw_ptr());
    const char* src = static_cast<const char*>(input->raw_ptr());

    for (size_t outer_idx = 0; outer_idx < outer; ++outer_idx) {
        const size_t src_outer_offset = outer_idx * axis_dim * inner;
        const size_t dst_outer_offset = outer_idx * output_axis_dim * inner;
        for (size_t axis_idx = 0; axis_idx < axis_dim; ++axis_idx) {
            const char* src_ptr = src + (src_outer_offset + axis_idx * inner) * elem_size;
            for (int repeat_idx = 0; repeat_idx < repeats; ++repeat_idx) {
                char* dst_ptr = dst +
                    (dst_outer_offset + (axis_idx * static_cast<size_t>(repeats) +
                    static_cast<size_t>(repeat_idx)) * inner) * elem_size;
                CUDA_CHECK(cudaMemcpy(dst_ptr, src_ptr, slice_bytes, cudaMemcpyDeviceToDevice));
            }
        }
    }
    return output;
}

DeviceArrayPtr py_concatenate(const py::list& arrays, int axis) {
    if (arrays.empty()) {
        throw std::runtime_error("concatenate requires at least one array");
    }

    std::vector<DeviceArrayPtr> inputs;
    inputs.reserve(arrays.size());
    for (const py::handle& item : arrays) {
        inputs.push_back(item.cast<DeviceArrayPtr>());
    }

    const DeviceArrayPtr& first = inputs.front();
    const int normalized_axis = normalize_axis(axis, first->ndim());

    std::vector<ssize_t> output_shape = first->shape();
    output_shape[static_cast<size_t>(normalized_axis)] = 0;

    for (const DeviceArrayPtr& input : inputs) {
        require_same_device(first, input);
        if (input->dtype() != first->dtype()) {
            throw std::runtime_error("All arrays passed to concatenate must have the same dtype");
        }
        if (input->ndim() != first->ndim()) {
            throw std::runtime_error("All arrays passed to concatenate must have the same rank");
        }

        for (size_t dim = 0; dim < first->ndim(); ++dim) {
            if (static_cast<int>(dim) == normalized_axis) {
                continue;
            }
            if (input->shape()[dim] != first->shape()[dim]) {
                throw std::runtime_error(
                    "All arrays passed to concatenate must match on non-concatenated dimensions"
                );
            }
        }

        output_shape[static_cast<size_t>(normalized_axis)] +=
            input->shape()[static_cast<size_t>(normalized_axis)];
    }

    CUDA_CHECK(cudaSetDevice(first->device_index()));
    DeviceArrayPtr output = allocate_device_array(
        first->dtype(),
        output_shape,
        first->device_index()
    );
    if (output->numel() == 0) {
        return output;
    }

    const size_t elem_size = element_size(first->dtype());
    size_t inner = 1;
    for (size_t i = static_cast<size_t>(normalized_axis + 1); i < first->ndim(); ++i) {
        inner *= static_cast<size_t>(first->shape()[i]);
    }
    size_t outer = 1;
    for (int i = 0; i < normalized_axis; ++i) {
        outer *= static_cast<size_t>(first->shape()[static_cast<size_t>(i)]);
    }

    const size_t output_axis_dim = static_cast<size_t>(output_shape[static_cast<size_t>(normalized_axis)]);
    char* dst = static_cast<char*>(output->raw_ptr());

    for (size_t outer_idx = 0; outer_idx < outer; ++outer_idx) {
        size_t dst_axis_offset = 0;
        for (const DeviceArrayPtr& input : inputs) {
            const size_t input_axis_dim =
                static_cast<size_t>(input->shape()[static_cast<size_t>(normalized_axis)]);
            const size_t chunk_elems = input_axis_dim * inner;
            const char* src_ptr = static_cast<const char*>(input->raw_ptr()) +
                (outer_idx * chunk_elems) * elem_size;
            char* dst_ptr = dst +
                (outer_idx * output_axis_dim * inner + dst_axis_offset * inner) * elem_size;
            CUDA_CHECK(cudaMemcpy(
                dst_ptr,
                src_ptr,
                chunk_elems * elem_size,
                cudaMemcpyDeviceToDevice
            ));
            dst_axis_offset += input_axis_dim;
        }
    }

    return output;
}

DeviceArrayPtr py_embedding_lookup(const DeviceArrayPtr& weight, const DeviceArrayPtr& indices) {
    require_same_device(weight, indices);
    require_float32(weight, "weight");
    require_int64(indices, "indices");

    if (weight->ndim() != 2) {
        throw std::runtime_error("embedding weight must be 2D");
    }

    std::vector<ssize_t> output_shape = indices->shape();
    output_shape.push_back(weight->shape()[1]);

    CUDA_CHECK(cudaSetDevice(weight->device_index()));
    DeviceArrayPtr output = allocate_device_array(
        ScalarType::Float32,
        output_shape,
        weight->device_index()
    );
    embedding_lookup_cuda(
        weight->data_as<float>(),
        indices->data_as<int64_t>(),
        output->data_as<float>(),
        static_cast<int>(indices->numel()),
        static_cast<int>(weight->shape()[1])
    );
    return output;
}

}  // namespace

PYBIND11_MODULE(nanovllm_cuda, m) {
    m.doc() = "nanovLLM CUDA kernel bindings with resident device arrays";

    py::class_<DeviceArray, DeviceArrayPtr>(m, "DeviceArray")
        .def_property_readonly("shape", [](const DeviceArray& self) {
            py::tuple shape(self.shape().size());
            for (size_t i = 0; i < self.shape().size(); ++i) {
                shape[i] = py::int_(self.shape()[i]);
            }
            return shape;
        })
        .def_property_readonly("dtype", [](const DeviceArray& self) {
            return std::string(dtype_name(self.dtype()));
        })
        .def_property_readonly("ndim", &DeviceArray::ndim)
        .def_property_readonly("device_index", &DeviceArray::device_index)
        .def("reshape", [](const DeviceArray& self, const py::handle& shape) {
            return self.reshape(parse_shape(shape));
        })
        .def("to_numpy", &DeviceArray::to_numpy)
        .def("__array__", [](const DeviceArray& self) {
            return self.to_numpy();
        })
        .def("__getitem__", [](const DeviceArray& self, py::object index) {
            return self.to_numpy().attr("__getitem__")(index);
        })
        .def("min", [](const DeviceArray& self) {
            return self.to_numpy().attr("min")();
        })
        .def("max", [](const DeviceArray& self) {
            return self.to_numpy().attr("max")();
        })
        .def("mean", [](const DeviceArray& self) {
            return self.to_numpy().attr("mean")();
        })
        .def("std", [](const DeviceArray& self) {
            return self.to_numpy().attr("std")();
        })
        .def("__repr__", [](const DeviceArray& self) {
            std::ostringstream oss;
            oss << "DeviceArray(shape=(";
            for (size_t i = 0; i < self.shape().size(); ++i) {
                if (i > 0) {
                    oss << ", ";
                }
                oss << self.shape()[i];
            }
            oss << "), dtype=" << dtype_name(self.dtype())
                << ", device=cuda:" << self.device_index() << ")";
            return oss.str();
        });

    m.def("set_device", &py_set_device, "Set the active CUDA device", py::arg("device_index"));
    m.def("synchronize", &py_synchronize, "Synchronize the active CUDA device");
    m.def(
        "from_numpy",
        &py_from_numpy,
        "Upload a NumPy array to device memory",
        py::arg("array"),
        py::arg("device_index") = 0
    );
    m.def("matmul", &py_matmul, "Matrix multiplication on GPU");
    m.def(
        "rmsnorm",
        &py_rmsnorm,
        "RMS normalization on GPU",
        py::arg("x"),
        py::arg("weight"),
        py::arg("eps") = 1e-6f
    );
    m.def(
        "rope",
        &py_rope,
        "Rotary positional embedding on GPU",
        py::arg("x"),
        py::arg("position_ids"),
        py::arg("base") = 10000.0f
    );
    m.def(
        "swiglu",
        &py_swiglu,
        "SwiGLU activation on GPU",
        py::arg("x"),
        py::arg("gate_weight"),
        py::arg("up_weight"),
        py::arg("bias") = py::none()
    );
    m.def(
        "matmul_attention",
        &py_matmul_attention,
        "Compute scaled attention scores QK^T on GPU",
        py::arg("Q"),
        py::arg("K"),
        py::arg("scale")
    );
    m.def("softmax", &py_softmax, "Apply softmax on GPU", py::arg("scores"));
    m.def(
        "attention",
        &py_attention,
        "Apply attention weights to values on GPU",
        py::arg("Q"),
        py::arg("K"),
        py::arg("V"),
        py::arg("attn_weights")
    );
    m.def("add", &py_add, "Elementwise add with broadcasting on GPU", py::arg("lhs"), py::arg("rhs"));
    m.def(
        "transpose",
        &py_transpose,
        "Transpose a resident GPU tensor",
        py::arg("input"),
        py::arg("axes")
    );
    m.def(
        "repeat_interleave",
        &py_repeat_interleave,
        "Repeat slices along an axis on GPU",
        py::arg("input"),
        py::arg("repeats"),
        py::arg("axis") = 0
    );
    m.def(
        "concatenate",
        &py_concatenate,
        "Concatenate resident GPU tensors",
        py::arg("arrays"),
        py::arg("axis") = 0
    );
    m.def(
        "embedding_lookup",
        &py_embedding_lookup,
        "Gather embedding rows on GPU",
        py::arg("weight"),
        py::arg("indices")
    );
}
