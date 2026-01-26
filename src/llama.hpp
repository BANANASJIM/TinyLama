#pragma once

#include "gguf.hpp"
#include "vk_backend.hpp"
#include <vector>

namespace tl {

struct LlamaConfig {
    uint32_t dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t vocab_size = 0;
    uint32_t max_seq_len = 512;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;

    uint32_t head_dim() const { return dim / n_heads; }
    uint32_t kv_dim() const { return head_dim() * n_kv_heads; }

    static Result<LlamaConfig> from_gguf(const gguf::GGUFFile& f);
};

struct LlamaLayer {
    Tensor attn_norm;      // (dim,)
    Tensor wq, wk, wv, wo; // attention weights
    Tensor ffn_norm;       // (dim,)
    Tensor w1, w2, w3;     // ffn weights
};

struct LlamaModel {
    LlamaConfig config;
    VulkanBackend* backend = nullptr;

    Tensor tok_embd;       // (vocab_size, dim)
    Tensor output_norm;    // (dim,)
    Tensor output;         // (vocab_size, dim)
    std::vector<LlamaLayer> layers;

    // KV cache (per layer)
    std::vector<Tensor> k_cache;  // (max_seq_len, kv_dim)
    std::vector<Tensor> v_cache;

    // Scratch tensors for forward pass
    Tensor x, xb, xb2;     // (dim,)
    Tensor q, k, v;        // query/key/value
    Tensor att;            // attention scores
    Tensor hb, hb2;        // hidden state

    std::vector<VulkanBuffer*> buffers;

    static Result<LlamaModel> load(const gguf::GGUFFile& f, VulkanBackend& backend);

    Result<void> forward(int token, int pos, std::vector<float>& logits);

private:
    Result<Tensor> load_tensor(const gguf::GGUFFile& f, const char* name);
    Result<Tensor> alloc_tensor(TensorType type, std::initializer_list<int64_t> dims);
    VulkanBuffer* alloc_and_track(size_t size, bool device_local);
};

inline Result<LlamaConfig> LlamaConfig::from_gguf(const gguf::GGUFFile& f) {
    LlamaConfig c;

    auto get_u32 = [&](const char* key) -> std::optional<uint32_t> {
        return f.get_meta<uint32_t>(key);
    };
    auto get_f32 = [&](const char* key) -> std::optional<float> {
        return f.get_meta<float>(key);
    };

    if (auto v = get_u32("llama.embedding_length"))    c.dim = *v;
    else return err("Missing llama.embedding_length");

    if (auto v = get_u32("llama.feed_forward_length")) c.hidden_dim = *v;
    else return err("Missing llama.feed_forward_length");

    if (auto v = get_u32("llama.block_count"))         c.n_layers = *v;
    else return err("Missing llama.block_count");

    if (auto v = get_u32("llama.attention.head_count")) c.n_heads = *v;
    else return err("Missing llama.attention.head_count");

    if (auto v = get_u32("llama.attention.head_count_kv")) c.n_kv_heads = *v;
    else c.n_kv_heads = c.n_heads;

    if (auto arch = f.get_string("general.architecture"); arch && *arch != "llama")
        return err("Unsupported architecture: " + *arch);

    // Vocab size from token_embd tensor
    if (auto* t = f.get_tensor("token_embd.weight"))
        c.vocab_size = uint32_t(t->dims[1]);
    else
        return err("Missing token_embd.weight");

    if (auto v = get_f32("llama.rope.freq_base"))      c.rope_theta = *v;
    if (auto v = get_f32("llama.attention.layer_norm_rms_epsilon")) c.norm_eps = *v;

    return c;
}

inline VulkanBuffer* LlamaModel::alloc_and_track(size_t size, bool device_local) {
    auto buf = backend->alloc_buffer(size, device_local);
    if (!buf) return nullptr;
    buffers.push_back(*buf);
    return *buf;
}

inline Result<Tensor> LlamaModel::alloc_tensor(TensorType type, std::initializer_list<int64_t> dims) {
    Tensor t;
    t.type = type;
    size_t i = 0;
    for (auto d : dims) t.ne[i++] = d;
    t.compute_strides();

    auto* buf = alloc_and_track(t.nbytes(), true);
    if (!buf) return err("Failed to allocate tensor");
    t.buffer = buf;
    return t;
}

inline Result<Tensor> LlamaModel::load_tensor(const gguf::GGUFFile& f, const char* name) {
    auto* info = f.get_tensor(name);
    if (!info) return err(std::string("Tensor not found: ") + name);

    Tensor t;
    t.name = name;
    t.type = static_cast<TensorType>(static_cast<uint32_t>(info->type));
    for (size_t i = 0; i < info->dims.size() && i < 4; ++i)
        t.ne[i] = int64_t(info->dims[i]);
    t.compute_strides();

    auto* buf = alloc_and_track(t.nbytes(), true);
    if (!buf) return err("Failed to allocate buffer for " + std::string(name));
    t.buffer = buf;

    auto data = f.get_tensor_data(*info);
    if (auto r = backend->upload(*buf, data.data(), t.nbytes()); !r)
        return std::unexpected(r.error());

    return t;
}

inline Result<LlamaModel> LlamaModel::load(const gguf::GGUFFile& f, VulkanBackend& be) {
    auto cfg = LlamaConfig::from_gguf(f);
    if (!cfg) return std::unexpected(cfg.error());

    LlamaModel m;
    m.config = *cfg;
    m.backend = &be;

    // Load embeddings and output
    if (auto t = m.load_tensor(f, "token_embd.weight")) m.tok_embd = *t;
    else return std::unexpected(t.error());

    if (auto t = m.load_tensor(f, "output_norm.weight")) m.output_norm = *t;
    else return std::unexpected(t.error());

    // output might share weights with token_embd
    if (f.get_tensor("output.weight")) {
        if (auto t = m.load_tensor(f, "output.weight")) m.output = *t;
        else return std::unexpected(t.error());
    } else {
        m.output = m.tok_embd;  // weight tying
    }

    // Load layers
    m.layers.resize(cfg->n_layers);
    for (uint32_t i = 0; i < cfg->n_layers; ++i) {
        auto& layer = m.layers[i];
        auto blk = [i](const char* suffix) {
            return "blk." + std::to_string(i) + "." + suffix;
        };

        if (auto t = m.load_tensor(f, blk("attn_norm.weight").c_str())) layer.attn_norm = *t;
        else return std::unexpected(t.error());

        if (auto t = m.load_tensor(f, blk("attn_q.weight").c_str())) layer.wq = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor(f, blk("attn_k.weight").c_str())) layer.wk = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor(f, blk("attn_v.weight").c_str())) layer.wv = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor(f, blk("attn_output.weight").c_str())) layer.wo = *t;
        else return std::unexpected(t.error());

        if (auto t = m.load_tensor(f, blk("ffn_norm.weight").c_str())) layer.ffn_norm = *t;
        else return std::unexpected(t.error());

        if (auto t = m.load_tensor(f, blk("ffn_gate.weight").c_str())) layer.w1 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor(f, blk("ffn_down.weight").c_str())) layer.w2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor(f, blk("ffn_up.weight").c_str())) layer.w3 = *t;
        else return std::unexpected(t.error());
    }

    // Allocate KV cache
    auto kv_dim = cfg->kv_dim();
    for (uint32_t i = 0; i < cfg->n_layers; ++i) {
        if (auto t = m.alloc_tensor(TensorType::F32, {int64_t(cfg->max_seq_len), int64_t(kv_dim)}))
            m.k_cache.push_back(*t);
        else return std::unexpected(t.error());

        if (auto t = m.alloc_tensor(TensorType::F32, {int64_t(cfg->max_seq_len), int64_t(kv_dim)}))
            m.v_cache.push_back(*t);
        else return std::unexpected(t.error());
    }

    // Allocate scratch tensors
    auto dim = int64_t(cfg->dim);
    auto hidden = int64_t(cfg->hidden_dim);

    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.x = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.xb = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.xb2 = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.q = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {int64_t(kv_dim)})) m.k = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {int64_t(kv_dim)})) m.v = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {int64_t(cfg->max_seq_len)})) m.att = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {hidden})) m.hb = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {hidden})) m.hb2 = *t;
    else return std::unexpected(t.error());

    return m;
}

inline Result<void> LlamaModel::forward(int token, int pos, std::vector<float>& logits) {
    auto& c = config;

    // Token embedding: x = tok_embd[token]
    // TODO: implement proper embedding lookup (copy row from tok_embd to x)
    (void)token;

    // For each layer
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto& layer = layers[l];

        // Attention norm
        if (auto r = backend->rms_norm(xb, x, layer.attn_norm, c.norm_eps); !r)
            return std::unexpected(r.error());

        // Q, K, V projections
        if (auto r = backend->mat_vec(q, layer.wq, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(k, layer.wk, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(v, layer.wv, xb); !r) return std::unexpected(r.error());

        // RoPE
        if (auto r = backend->rope(q, q, pos, c.rope_theta); !r) return std::unexpected(r.error());
        if (auto r = backend->rope(k, k, pos, c.rope_theta); !r) return std::unexpected(r.error());

        // Cache K, V at position pos
        // (simplified - would need proper cache indexing)

        // Attention (simplified - single head for now)
        // att = softmax(Q @ K^T / sqrt(head_dim))
        // xb = att @ V

        // Output projection
        if (auto r = backend->mat_vec(xb2, layer.wo, xb); !r) return std::unexpected(r.error());

        // Residual
        if (auto r = backend->add(x, x, xb2); !r) return std::unexpected(r.error());

        // FFN norm
        if (auto r = backend->rms_norm(xb, x, layer.ffn_norm, c.norm_eps); !r)
            return std::unexpected(r.error());

        // FFN: SwiGLU
        if (auto r = backend->mat_vec(hb, layer.w1, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(hb2, layer.w3, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->silu(hb, hb); !r) return std::unexpected(r.error());
        if (auto r = backend->mul(hb, hb, hb2); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(xb, layer.w2, hb); !r) return std::unexpected(r.error());

        // Residual
        if (auto r = backend->add(x, x, xb); !r) return std::unexpected(r.error());
    }

    // Final norm
    if (auto r = backend->rms_norm(x, x, output_norm, c.norm_eps); !r)
        return std::unexpected(r.error());

    // Output projection to logits
    // For now, download x and compute logits on CPU (simplified)
    logits.resize(c.vocab_size);

    if (auto r = backend->synchronize(); !r) return std::unexpected(r.error());

    return {};
}

} // namespace tl
