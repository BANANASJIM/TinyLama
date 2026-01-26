#pragma once

#include "buffer.hpp"
#include "tensor.hpp"
#include <cstddef>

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

    // Core ops
    virtual Result<void> mat_vec(Tensor& out, const Tensor& mat, const Tensor& vec) = 0;
    virtual Result<void> add(Tensor& out, const Tensor& a, const Tensor& b) = 0;
    virtual Result<void> mul(Tensor& out, const Tensor& a, const Tensor& b) = 0;
    virtual Result<void> rms_norm(Tensor& out, const Tensor& x, const Tensor& weight, float eps) = 0;
    virtual Result<void> rope(Tensor& out, const Tensor& x, int pos, int head_dim, float theta) = 0;
    virtual Result<void> silu(Tensor& out, const Tensor& x) = 0;
    virtual Result<void> softmax(Tensor& out, const Tensor& x) = 0;
    virtual Result<void> temp_softmax(Tensor& out, const Tensor& x, float temperature) = 0;
    virtual Result<void> dequant_q4_0(Tensor& out, const Tensor& x) = 0;

    // Inference ops
    virtual Result<void> get_rows(Tensor& out, const Tensor& embd, int row) = 0;
    virtual Result<void> copy_row(Tensor& dst, const Tensor& src, int pos) = 0;
    virtual Result<void> attn_score(Tensor& scores, const Tensor& q, const Tensor& k_cache,
                                    int head, int kv_head, int head_dim, int seq_len) = 0;
    virtual Result<void> attn_output(Tensor& out, const Tensor& att, const Tensor& v_cache,
                                     int head, int kv_head, int head_dim, int seq_len) = 0;
    virtual Result<void> argmax(Tensor& out, const Tensor& x) = 0;
};

} // namespace tl
