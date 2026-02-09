#pragma once

#include "buffer.hpp"
#include "tensor.hpp"
#include <cstddef>
#include <span>

namespace tl {

enum class Op {
    MatVec,
    MatVecQ4_0,
    MatVecQ6_K,
    Add,
    Mul,
    RmsNorm,
    Rope,
    Silu,
    Softmax,
    TempSoftmax,
    DequantQ4_0,
    GetRows,
    CopyRow,
    AttnScore,
    AttnOutput,
    Argmax,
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

    virtual Result<void> dispatch(Op op, std::span<Buffer*> buffers,
                                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                                  const void* push_data = nullptr, size_t push_size = 0) = 0;
};

} // namespace tl
