#include "graph.hpp"
#include "ops.hpp"

namespace tl {

void Graph::mat_vec(Tensor& out, const Tensor& mat, const Tensor& vec, Backend* dev) {
    ops.push_back({Op::MatVec, {const_cast<Tensor*>(&mat), const_cast<Tensor*>(&vec)}, {&out}, dev, {}});
}

void Graph::add(Tensor& out, const Tensor& a, const Tensor& b, Backend* dev) {
    ops.push_back({Op::Add, {const_cast<Tensor*>(&a), const_cast<Tensor*>(&b)}, {&out}, dev, {}});
}

void Graph::mul(Tensor& out, const Tensor& a, const Tensor& b, Backend* dev) {
    ops.push_back({Op::Mul, {const_cast<Tensor*>(&a), const_cast<Tensor*>(&b)}, {&out}, dev, {}});
}

void Graph::rms_norm(Tensor& out, const Tensor& x, const Tensor& w, float eps, Backend* dev) {
    ops.push_back({Op::RmsNorm, {const_cast<Tensor*>(&x), const_cast<Tensor*>(&w)}, {&out}, dev, RmsNormParams{eps}});
}

void Graph::rope(Tensor& out, const Tensor& x, int pos, int head_dim, float theta, Backend* dev) {
    ops.push_back({Op::Rope, {const_cast<Tensor*>(&x)}, {&out}, dev, RopeParams{pos, head_dim, theta}});
}

void Graph::silu(Tensor& out, const Tensor& x, Backend* dev) {
    ops.push_back({Op::Silu, {const_cast<Tensor*>(&x)}, {&out}, dev, {}});
}

void Graph::softmax(Tensor& out, const Tensor& x, Backend* dev) {
    ops.push_back({Op::Softmax, {const_cast<Tensor*>(&x)}, {&out}, dev, {}});
}

void Graph::get_rows(Tensor& out, const Tensor& embd, int row, Backend* dev) {
    ops.push_back({Op::GetRows, {const_cast<Tensor*>(&embd)}, {&out}, dev, RowParams{row}});
}

void Graph::copy_row(Tensor& dst, const Tensor& src, int pos, Backend* dev) {
    ops.push_back({Op::CopyRow, {const_cast<Tensor*>(&src)}, {&dst}, dev, RowParams{pos}});
}

void Graph::attn_score(Tensor& scores, const Tensor& q, const Tensor& k_cache,
                       int head, int kv_head, int head_dim, int seq_len, Backend* dev) {
    ops.push_back({Op::AttnScore, {const_cast<Tensor*>(&q), const_cast<Tensor*>(&k_cache)}, {&scores}, dev,
                   AttnParams{head, kv_head, head_dim, seq_len}});
}

void Graph::attn_output(Tensor& out, const Tensor& att, const Tensor& v_cache,
                        int head, int kv_head, int head_dim, int seq_len, Backend* dev) {
    ops.push_back({Op::AttnOutput, {const_cast<Tensor*>(&att), const_cast<Tensor*>(&v_cache)}, {&out}, dev,
                   AttnParams{head, kv_head, head_dim, seq_len}});
}

Result<void> Graph::execute() {
    for (auto& op : ops) {
        Result<void> r;
        switch (op.type) {
        case Op::MatVec:
        case Op::MatVecQ4_0:
        case Op::MatVecQ6_K:
            r = ops::mat_vec(*op.device, *op.outputs[0], *op.inputs[0], *op.inputs[1]);
            break;
        case Op::Add:
            r = ops::add(*op.device, *op.outputs[0], *op.inputs[0], *op.inputs[1]);
            break;
        case Op::Mul:
            r = ops::mul(*op.device, *op.outputs[0], *op.inputs[0], *op.inputs[1]);
            break;
        case Op::RmsNorm: {
            auto& p = std::get<RmsNormParams>(op.params);
            r = ops::rms_norm(*op.device, *op.outputs[0], *op.inputs[0], *op.inputs[1], p.eps);
            break;
        }
        case Op::Rope: {
            auto& p = std::get<RopeParams>(op.params);
            r = ops::rope(*op.device, *op.outputs[0], *op.inputs[0], p.pos, p.head_dim, p.theta);
            break;
        }
        case Op::Silu:
            r = ops::silu(*op.device, *op.outputs[0], *op.inputs[0]);
            break;
        case Op::Softmax:
            r = ops::softmax(*op.device, *op.outputs[0], *op.inputs[0]);
            break;
        case Op::GetRows: {
            auto& p = std::get<RowParams>(op.params);
            r = ops::get_rows(*op.device, *op.outputs[0], *op.inputs[0], p.row);
            break;
        }
        case Op::CopyRow: {
            auto& p = std::get<RowParams>(op.params);
            r = ops::copy_row(*op.device, *op.outputs[0], *op.inputs[0], p.row);
            break;
        }
        case Op::AttnScore: {
            auto& p = std::get<AttnParams>(op.params);
            r = ops::attn_score(*op.device, *op.outputs[0], *op.inputs[0], *op.inputs[1], p.head, p.kv_head, p.head_dim, p.seq_len);
            break;
        }
        case Op::AttnOutput: {
            auto& p = std::get<AttnParams>(op.params);
            r = ops::attn_output(*op.device, *op.outputs[0], *op.inputs[0], *op.inputs[1], p.head, p.kv_head, p.head_dim, p.seq_len);
            break;
        }
        default:
            return err("Unsupported op in graph");
        }
        if (!r) return r;
    }
    return {};
}

} // namespace tl
