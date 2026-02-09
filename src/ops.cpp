#include "ops.hpp"

namespace tl::ops {

Result<void> add(Backend& b, Tensor& out, const Tensor& a, const Tensor& c) {
    std::array<Buffer*, 3> bufs = {a.buffer, c.buffer, out.buffer};
    uint32_t n = uint32_t(a.nelements());
    uint32_t gx = (n + 63) / 64;
    return b.dispatch(Op::Add, bufs, gx);
}

Result<void> mul(Backend& b, Tensor& out, const Tensor& a, const Tensor& c) {
    std::array<Buffer*, 3> bufs = {a.buffer, c.buffer, out.buffer};
    uint32_t n = uint32_t(a.nelements());
    uint32_t gx = (n + 63) / 64;
    return b.dispatch(Op::Mul, bufs, gx);
}

Result<void> silu(Backend& b, Tensor& out, const Tensor& x) {
    std::array<Buffer*, 2> bufs = {x.buffer, out.buffer};
    uint32_t n = uint32_t(x.nelements());
    uint32_t gx = (n + 63) / 64;
    return b.dispatch(Op::Silu, bufs, gx);
}

Result<void> softmax(Backend& b, Tensor& out, const Tensor& x) {
    std::array<Buffer*, 2> bufs = {x.buffer, out.buffer};
    uint32_t n = uint32_t(x.nelements());
    return b.dispatch(Op::Softmax, bufs, 1, 1, 1, &n, sizeof(n));
}

Result<void> temp_softmax(Backend& b, Tensor& out, const Tensor& x, float temperature) {
    std::array<Buffer*, 2> bufs = {x.buffer, out.buffer};
    struct { uint32_t n; float temperature; } push = {uint32_t(x.nelements()), temperature};
    return b.dispatch(Op::TempSoftmax, bufs, 1, 1, 1, &push, sizeof(push));
}

Result<void> argmax(Backend& b, Tensor& out, const Tensor& x) {
    std::array<Buffer*, 2> bufs = {x.buffer, out.buffer};
    uint32_t n = uint32_t(x.nelements());
    return b.dispatch(Op::Argmax, bufs, 1, 1, 1, &n, sizeof(n));
}

Result<void> dequant_q4_0(Backend& b, Tensor& out, const Tensor& x) {
    std::array<Buffer*, 2> bufs = {x.buffer, out.buffer};
    uint32_t n_blocks = uint32_t(x.nelements() / 32);
    uint32_t gx = (n_blocks + 63) / 64;
    return b.dispatch(Op::DequantQ4_0, bufs, gx, 1, 1, &n_blocks, sizeof(n_blocks));
}

Result<void> mat_vec(Backend& b, Tensor& out, const Tensor& mat, const Tensor& vec) {
    std::array<Buffer*, 3> bufs = {mat.buffer, vec.buffer, out.buffer};
    struct { uint32_t rows, cols; } push = {uint32_t(mat.ne[1]), uint32_t(mat.ne[0])};

    Op op;
    uint32_t gx;
    if (mat.type == TensorType::Q4_0) {
        op = Op::MatVecQ4_0;
        gx = push.rows;
    } else if (mat.type == TensorType::Q6_K) {
        op = Op::MatVecQ6_K;
        gx = push.rows;
    } else {
        op = Op::MatVec;
        gx = (push.rows + 63) / 64;
    }
    return b.dispatch(op, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> rms_norm(Backend& b, Tensor& out, const Tensor& x, const Tensor& weight, float eps) {
    std::array<Buffer*, 3> bufs = {x.buffer, weight.buffer, out.buffer};
    struct { uint32_t n; float eps; } push = {uint32_t(x.nelements()), eps};
    return b.dispatch(Op::RmsNorm, bufs, 1, 1, 1, &push, sizeof(push));
}

Result<void> rope(Backend& b, Tensor& out, const Tensor& x, int pos, int head_dim, float theta) {
    std::array<Buffer*, 2> bufs = {x.buffer, out.buffer};
    struct { uint32_t dim; uint32_t head_dim; uint32_t pos; float theta; } push =
        {uint32_t(x.ne[0]), uint32_t(head_dim), uint32_t(pos), theta};
    uint32_t n_pairs = uint32_t(x.ne[0]) / 2;
    uint32_t gx = (n_pairs + 63) / 64;
    return b.dispatch(Op::Rope, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> get_rows(Backend& b, Tensor& out, const Tensor& embd, int row) {
    std::array<Buffer*, 2> bufs = {embd.buffer, out.buffer};
    struct { uint32_t row, dim; } push = {uint32_t(row), uint32_t(out.ne[0])};
    uint32_t gx = (uint32_t(out.ne[0]) + 31) / 32;
    return b.dispatch(Op::GetRows, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> copy_row(Backend& b, Tensor& dst, const Tensor& src, int pos) {
    std::array<Buffer*, 2> bufs = {src.buffer, dst.buffer};
    struct { uint32_t pos, dim; } push = {uint32_t(pos), uint32_t(src.ne[0])};
    uint32_t gx = (uint32_t(src.ne[0]) + 63) / 64;
    return b.dispatch(Op::CopyRow, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> attn_score(Backend& b, Tensor& scores, const Tensor& q, const Tensor& k_cache,
                        int head, int kv_head, int head_dim, int seq_len) {
    std::array<Buffer*, 3> bufs = {q.buffer, k_cache.buffer, scores.buffer};
    struct { uint32_t head, kv_head, head_dim, seq_len, kv_dim; } push =
        {uint32_t(head), uint32_t(kv_head), uint32_t(head_dim),
         uint32_t(seq_len), uint32_t(k_cache.ne[1])};
    return b.dispatch(Op::AttnScore, bufs, uint32_t(seq_len), 1, 1, &push, sizeof(push));
}

Result<void> attn_output(Backend& b, Tensor& out, const Tensor& att, const Tensor& v_cache,
                         int head, int kv_head, int head_dim, int seq_len) {
    std::array<Buffer*, 3> bufs = {att.buffer, v_cache.buffer, out.buffer};
    struct { uint32_t head, kv_head, head_dim, seq_len, kv_dim; } push =
        {uint32_t(head), uint32_t(kv_head), uint32_t(head_dim),
         uint32_t(seq_len), uint32_t(v_cache.ne[1])};
    return b.dispatch(Op::AttnOutput, bufs, uint32_t(head_dim), 1, 1, &push, sizeof(push));
}

} // namespace tl::ops
