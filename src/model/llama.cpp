#include "llama.hpp"
#include <algorithm>
#include <cstring>
#include <print>
#include <random>

namespace tl {

LlamaModel::~LlamaModel() {
    for (auto* buf : buffers)
        if (backend) backend->free_buffer(buf);
}

Result<LlamaConfig> LlamaConfig::from_gguf(const gguf::GGUFFile& f) {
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

    if (auto* t = f.get_tensor("token_embd.weight"))
        c.vocab_size = static_cast<uint32_t>(t->dims[1]);
    else
        return err("Missing token_embd.weight");

    if (auto v = get_f32("llama.rope.freq_base"))      c.rope_theta = *v;
    if (auto v = get_f32("llama.attention.layer_norm_rms_epsilon")) c.norm_eps = *v;

    return c;
}

VulkanBuffer* LlamaModel::alloc_and_track(size_t size, bool device_local) {
    auto buf = backend->alloc_buffer(size, device_local);
    if (!buf) return nullptr;
    buffers.push_back(*buf);
    return *buf;
}

Result<Tensor> LlamaModel::alloc_tensor(TensorType type, std::initializer_list<int64_t> dims) {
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

Result<Tensor> LlamaModel::load_tensor(const gguf::GGUFFile& f, const char* name) {
    auto* info = f.get_tensor(name);
    if (!info) return err(std::string("Tensor not found: ") + name);

    Tensor t;
    t.name = name;
    t.type = static_cast<TensorType>(static_cast<uint32_t>(info->type));
    for (size_t i = 0; i < info->dims.size() && i < 4; ++i)
        t.ne[i] = static_cast<int64_t>(info->dims[i]);
    t.compute_strides();

    auto* buf = alloc_and_track(t.nbytes(), true);
    if (!buf) return err("Failed to allocate buffer for " + std::string(name));
    t.buffer = buf;

    auto data = f.get_tensor_data(*info);
    if (auto r = backend->upload(*buf, data.data(), t.nbytes()); !r)
        return std::unexpected(r.error());

    return t;
}

Result<LlamaModel> LlamaModel::load(const gguf::GGUFFile& f, VulkanBackend& be) {
    auto cfg = LlamaConfig::from_gguf(f);
    if (!cfg) return std::unexpected(cfg.error());

    LlamaModel m;
    m.config = *cfg;
    m.backend = &be;

    if (auto t = m.load_tensor(f, "token_embd.weight")) m.tok_embd = *t;
    else return std::unexpected(t.error());

    if (auto t = m.load_tensor(f, "output_norm.weight")) m.output_norm = *t;
    else return std::unexpected(t.error());

    if (auto* info = f.get_tensor("output.weight")) {
        auto type = static_cast<TensorType>(static_cast<uint32_t>(info->type));
        if (type == TensorType::Q4_0 || type == TensorType::F32 || type == TensorType::F16 ||
            type == TensorType::Q6_K) {
            if (auto t = m.load_tensor(f, "output.weight")) m.output = *t;
            else return std::unexpected(t.error());
        } else {
            std::println(stderr, "Note: output.weight is {} (unsupported), using tok_embd",
                         type_name(type));
            m.output = m.tok_embd;
        }
    } else {
        m.output = m.tok_embd;
    }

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

    auto kv_dim = cfg->kv_dim();
    for (uint32_t i = 0; i < cfg->n_layers; ++i) {
        if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(cfg->max_seq_len), static_cast<int64_t>(kv_dim)}))
            m.k_cache.push_back(*t);
        else return std::unexpected(t.error());

        if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(cfg->max_seq_len), static_cast<int64_t>(kv_dim)}))
            m.v_cache.push_back(*t);
        else return std::unexpected(t.error());
    }

    auto dim = static_cast<int64_t>(cfg->dim);
    auto hidden = static_cast<int64_t>(cfg->hidden_dim);

    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.x = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.xb = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.xb2 = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {dim})) m.q = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(kv_dim)})) m.k = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(kv_dim)})) m.v = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(cfg->max_seq_len)})) m.att = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {hidden})) m.hb = *t;
    else return std::unexpected(t.error());
    if (auto t = m.alloc_tensor(TensorType::F32, {hidden})) m.hb2 = *t;
    else return std::unexpected(t.error());

    if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(cfg->vocab_size)})) m.logits = *t;
    else return std::unexpected(t.error());

    if (auto t = m.alloc_tensor(TensorType::F32, {static_cast<int64_t>(cfg->vocab_size)})) m.probs = *t;
    else return std::unexpected(t.error());

    auto tok_buf = m.backend->alloc_buffer(sizeof(uint32_t), false);
    if (!tok_buf) return err("Failed to alloc next_tok buffer");
    m.buffers.push_back(*tok_buf);
    m.next_tok.type = TensorType::F32;
    m.next_tok.ne = {1, 1, 1, 1};
    m.next_tok.buffer = *tok_buf;
    m.next_tok.compute_strides();

    return m;
}

Result<void> LlamaModel::forward(int token, int pos) {
    auto& c = config;

    if (auto r = backend->get_rows(x, tok_embd, token); !r)
        return std::unexpected(r.error());

    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto& layer = layers[l];

        if (auto r = backend->rms_norm(xb, x, layer.attn_norm, c.norm_eps); !r)
            return std::unexpected(r.error());

        if (auto r = backend->mat_vec(q, layer.wq, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(k, layer.wk, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(v, layer.wv, xb); !r) return std::unexpected(r.error());

        int hd = static_cast<int>(c.head_dim());
        if (auto r = backend->rope(q, q, pos, hd, c.rope_theta); !r) return std::unexpected(r.error());
        if (auto r = backend->rope(k, k, pos, hd, c.rope_theta); !r) return std::unexpected(r.error());

        if (auto r = backend->copy_row(k_cache[l], k, pos); !r) return std::unexpected(r.error());
        if (auto r = backend->copy_row(v_cache[l], v, pos); !r) return std::unexpected(r.error());

        int seq_len = pos + 1;
        for (uint32_t h = 0; h < c.n_heads; ++h) {
            int kv_h = static_cast<int>(h * c.n_kv_heads / c.n_heads);
            int head_dim = static_cast<int>(c.head_dim());

            if (auto r = backend->attn_score(att, q, k_cache[l], static_cast<int>(h), kv_h, head_dim, seq_len); !r)
                return std::unexpected(r.error());

            Tensor att_slice = att;
            att_slice.ne[0] = seq_len;
            if (auto r = backend->softmax(att_slice, att_slice); !r)
                return std::unexpected(r.error());

            if (auto r = backend->attn_output(xb, att_slice, v_cache[l], static_cast<int>(h), kv_h, head_dim, seq_len); !r)
                return std::unexpected(r.error());
        }

        if (auto r = backend->mat_vec(xb2, layer.wo, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->add(x, x, xb2); !r) return std::unexpected(r.error());

        if (auto r = backend->rms_norm(xb, x, layer.ffn_norm, c.norm_eps); !r)
            return std::unexpected(r.error());

        if (auto r = backend->mat_vec(hb, layer.w1, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(hb2, layer.w3, xb); !r) return std::unexpected(r.error());
        if (auto r = backend->silu(hb, hb); !r) return std::unexpected(r.error());
        if (auto r = backend->mul(hb, hb, hb2); !r) return std::unexpected(r.error());
        if (auto r = backend->mat_vec(xb, layer.w2, hb); !r) return std::unexpected(r.error());

        if (auto r = backend->add(x, x, xb); !r) return std::unexpected(r.error());
    }

    if (auto r = backend->rms_norm(x, x, output_norm, c.norm_eps); !r)
        return std::unexpected(r.error());

    if (auto r = backend->mat_vec(logits, output, x); !r)
        return std::unexpected(r.error());

    return {};
}

Result<std::vector<int>> LlamaModel::generate(const std::vector<int>& prompt, int max_tokens, int eos_id,
                                              const SamplingParams& params) {
    std::vector<int> result;
    std::vector<int> history = prompt;
    std::random_device rd;
    std::mt19937 rng(rd());

    auto sample_token = [&]() -> int {
        auto n = static_cast<size_t>(config.vocab_size);

        // Download logits to CPU
        std::vector<float> logits_data(n);
        auto* logits_buf = static_cast<VulkanBuffer*>(logits.buffer);
        if (auto r = backend->download(*logits_buf, logits_data.data(), n * sizeof(float)); !r)
            return -1;

        // Apply repetition penalty on logits (before softmax)
        for (int tok : history) {
            if (tok >= 0 && static_cast<size_t>(tok) < n) {
                auto idx = static_cast<size_t>(tok);
                if (logits_data[idx] > 0)
                    logits_data[idx] /= params.rep_penalty;
                else
                    logits_data[idx] *= params.rep_penalty;
            }
        }

        // Temperature scaling + softmax on CPU
        float max_logit = *std::max_element(logits_data.begin(), logits_data.end());
        float sum_exp = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            logits_data[i] = std::exp((logits_data[i] - max_logit) / params.temperature);
            sum_exp += logits_data[i];
        }
        for (size_t i = 0; i < n; ++i)
            logits_data[i] /= sum_exp;

        // Top-K filtering
        std::vector<std::pair<float, int>> candidates(n);
        for (size_t i = 0; i < n; ++i)
            candidates[i] = {logits_data[i], static_cast<int>(i)};

        size_t top_k_count = params.top_k > 0 ? std::min(static_cast<size_t>(params.top_k), n) : n;
        std::partial_sort(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(top_k_count),
                          candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
        candidates.resize(top_k_count);

        // Renormalize
        float sum = 0.0f;
        for (auto& [p, _] : candidates) sum += p;
        for (auto& [p, _] : candidates) p /= sum;

        // Sample
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float rand_val = dist(rng);
        float cumsum = 0.0f;
        for (auto& [p, id] : candidates) {
            cumsum += p;
            if (rand_val <= cumsum) return id;
        }
        return candidates.back().second;
    };

    // Prefill: process prompt
    for (size_t i = 0; i < prompt.size(); ++i) {
        if (auto r = forward(prompt[i], static_cast<int>(i)); !r)
            return std::unexpected(r.error());
        if (auto r = backend->synchronize(); !r)
            return std::unexpected(r.error());
    }

    int token = sample_token();
    if (token < 0) return err("Sampling failed");
    int pos = static_cast<int>(prompt.size());

    while (static_cast<int>(result.size()) < max_tokens && token != eos_id) {
        result.push_back(token);
        history.push_back(token);

        if (auto r = forward(token, pos++); !r)
            return std::unexpected(r.error());
        if (auto r = backend->synchronize(); !r)
            return std::unexpected(r.error());

        token = sample_token();
        if (token < 0) return err("Sampling failed");
    }

    return result;
}

} // namespace tl
