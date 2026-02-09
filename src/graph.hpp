#pragma once

#include "backend.hpp"
#include <variant>
#include <vector>

namespace tl {

struct RmsNormParams { float eps; };
struct RopeParams { int pos; int head_dim; float theta; };
struct AttnParams { int head; int kv_head; int head_dim; int seq_len; };
struct RowParams { int row; };
struct TempParams { float temperature; };
using OpParams = std::variant<std::monostate, RmsNormParams, RopeParams, AttnParams, RowParams, TempParams>;

struct OpNode {
    Op type;
    std::vector<Tensor*> inputs;
    std::vector<Tensor*> outputs;
    Backend* device;
    OpParams params;
};

struct Graph {
    std::vector<OpNode> ops;

    void mat_vec(Tensor& out, const Tensor& mat, const Tensor& vec, Backend* dev);
    void add(Tensor& out, const Tensor& a, const Tensor& b, Backend* dev);
    void mul(Tensor& out, const Tensor& a, const Tensor& b, Backend* dev);
    void rms_norm(Tensor& out, const Tensor& x, const Tensor& w, float eps, Backend* dev);
    void rope(Tensor& out, const Tensor& x, int pos, int head_dim, float theta, Backend* dev);
    void silu(Tensor& out, const Tensor& x, Backend* dev);
    void softmax(Tensor& out, const Tensor& x, Backend* dev);
    void get_rows(Tensor& out, const Tensor& embd, int row, Backend* dev);
    void copy_row(Tensor& dst, const Tensor& src, int pos, Backend* dev);
    void attn_score(Tensor& scores, const Tensor& q, const Tensor& k_cache,
                    int head, int kv_head, int head_dim, int seq_len, Backend* dev);
    void attn_output(Tensor& out, const Tensor& att, const Tensor& v_cache,
                     int head, int kv_head, int head_dim, int seq_len, Backend* dev);

    void clear() { ops.clear(); }
    Result<void> execute();
};

} // namespace tl
