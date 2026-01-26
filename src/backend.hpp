#pragma once

#include "buffer.hpp"
#include "tensor.hpp"
#include <cstddef>

namespace tl {

enum class Op {
    MatVec,
    Add,
    Mul,
    RmsNorm,
    Rope,
    Silu,
    Softmax,
    DequantQ4_0,
};

struct Backend {
    virtual ~Backend() = default;
    virtual const char* name() const = 0;
    virtual BufferType* host_buffer_type() = 0;
    virtual BufferType* device_buffer_type() = 0;

    virtual Result<void> tensor_set(Tensor& t, const void* data, size_t offset, size_t size) = 0;
    virtual Result<void> tensor_get(const Tensor& t, void* data, size_t offset, size_t size) = 0;
    virtual Result<void> tensor_copy(const Tensor& src, Tensor& dst) = 0;

    virtual Result<void> synchronize() = 0;
    virtual bool supports_op(Op op) const = 0;

    // Core ops
    virtual Result<void> mat_vec(Tensor& out, const Tensor& mat, const Tensor& vec) = 0;
    virtual Result<void> add(Tensor& out, const Tensor& a, const Tensor& b) = 0;
    virtual Result<void> mul(Tensor& out, const Tensor& a, const Tensor& b) = 0;
    virtual Result<void> rms_norm(Tensor& out, const Tensor& x, const Tensor& weight, float eps) = 0;
    virtual Result<void> rope(Tensor& out, const Tensor& x, int pos, float theta) = 0;
    virtual Result<void> silu(Tensor& out, const Tensor& x) = 0;
    virtual Result<void> softmax(Tensor& out, const Tensor& x) = 0;
    virtual Result<void> dequant_q4_0(Tensor& out, const Tensor& x) = 0;
};

} // namespace tl
