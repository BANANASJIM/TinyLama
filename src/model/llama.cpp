#include "llama.hpp"
#include <algorithm>
#include <cstring>
#include <print>
#include <random>

namespace tl {

LlamaModel::~LlamaModel() {
    for (auto* buf : buffers)
        if (backend) backend->free_buffer(buf);
    for (auto* buf : buffers2)
        if (backend2) backend2->free_buffer(buf);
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
    return alloc_and_track_on(size, device_local, backend);
}

VulkanBuffer* LlamaModel::alloc_and_track_on(size_t size, bool device_local, VulkanBackend* b) {
    auto buf = b->alloc_buffer(size, device_local);
    if (!buf) return nullptr;
    if (b == backend)
        buffers.push_back(*buf);
    else
        buffers2.push_back(*buf);
    return *buf;
}

Result<Tensor> LlamaModel::alloc_tensor(TensorType type, std::initializer_list<int64_t> dims) {
    return alloc_tensor_on(type, dims, backend);
}

Result<Tensor> LlamaModel::alloc_tensor_on(TensorType type, std::initializer_list<int64_t> dims, VulkanBackend* b) {
    Tensor t;
    t.type = type;
    size_t i = 0;
    for (auto d : dims) t.ne[i++] = d;
    t.compute_strides();

    auto* buf = alloc_and_track_on(t.nbytes(), true, b);
    if (!buf) return err("Failed to allocate tensor");
    t.buffer = buf;
    return t;
}

Result<Tensor> LlamaModel::load_tensor(const gguf::GGUFFile& f, const char* name) {
    return load_tensor_on(f, name, backend);
}

Result<Tensor> LlamaModel::load_tensor_on(const gguf::GGUFFile& f, const char* name, VulkanBackend* b) {
    auto* info = f.get_tensor(name);
    if (!info) return err(std::string("Tensor not found: ") + name);

    Tensor t;
    t.name = name;
    t.type = static_cast<TensorType>(static_cast<uint32_t>(info->type));
    for (size_t i = 0; i < info->dims.size() && i < 4; ++i)
        t.ne[i] = static_cast<int64_t>(info->dims[i]);
    t.compute_strides();

    auto* buf = alloc_and_track_on(t.nbytes(), true, b);
    if (!buf) return err("Failed to allocate buffer for " + std::string(name));
    t.buffer = buf;

    auto data = f.get_tensor_data(*info);
    if (auto r = b->upload(*buf, data.data(), t.nbytes()); !r)
        return std::unexpected(r.error());

    return t;
}

Result<LlamaModel> LlamaModel::load(const gguf::GGUFFile& f, VulkanBackend& be,
                                    VulkanBackend* be2, uint32_t split) {
    auto cfg = LlamaConfig::from_gguf(f);
    if (!cfg) return std::unexpected(cfg.error());

    LlamaModel m;
    m.config = *cfg;
    m.backend = &be;
    m.backend2 = be2;
    m.split_layer = be2 ? split : 0;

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
        auto* b = m.backend_for(i);
        auto& layer = m.layers[i];
        auto blk = [i](const char* suffix) {
            return "blk." + std::to_string(i) + "." + suffix;
        };
        if (auto t = m.load_tensor_on(f, blk("attn_norm.weight").c_str(), b)) layer.attn_norm = *t;
        else return std::unexpected(t.error());

        if (auto t = m.load_tensor_on(f, blk("attn_q.weight").c_str(), b)) layer.wq = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor_on(f, blk("attn_k.weight").c_str(), b)) layer.wk = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor_on(f, blk("attn_v.weight").c_str(), b)) layer.wv = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor_on(f, blk("attn_output.weight").c_str(), b)) layer.wo = *t;
        else return std::unexpected(t.error());

        if (auto t = m.load_tensor_on(f, blk("ffn_norm.weight").c_str(), b)) layer.ffn_norm = *t;
        else return std::unexpected(t.error());

        if (auto t = m.load_tensor_on(f, blk("ffn_gate.weight").c_str(), b)) layer.w1 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor_on(f, blk("ffn_down.weight").c_str(), b)) layer.w2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.load_tensor_on(f, blk("ffn_up.weight").c_str(), b)) layer.w3 = *t;
        else return std::unexpected(t.error());
    }

    auto kv_dim = cfg->kv_dim();
    for (uint32_t i = 0; i < cfg->n_layers; ++i) {
        auto* b = m.backend_for(i);
        if (auto t = m.alloc_tensor_on(TensorType::F32, {static_cast<int64_t>(cfg->max_seq_len), static_cast<int64_t>(kv_dim)}, b))
            m.k_cache.push_back(*t);
        else return std::unexpected(t.error());

        if (auto t = m.alloc_tensor_on(TensorType::F32, {static_cast<int64_t>(cfg->max_seq_len), static_cast<int64_t>(kv_dim)}, b))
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

    // Allocate GPU1 intermediate tensors if split
    if (be2) {
        if (auto t = m.alloc_tensor_on(TensorType::F32, {dim}, be2)) m.x2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {dim}, be2)) m.xb_2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {dim}, be2)) m.xb2_2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {dim}, be2)) m.q2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {static_cast<int64_t>(kv_dim)}, be2)) m.k2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {static_cast<int64_t>(kv_dim)}, be2)) m.v2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {static_cast<int64_t>(cfg->max_seq_len)}, be2)) m.att2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {hidden}, be2)) m.hb_2 = *t;
        else return std::unexpected(t.error());
        if (auto t = m.alloc_tensor_on(TensorType::F32, {hidden}, be2)) m.hb2_2 = *t;
        else return std::unexpected(t.error());

        m.staging.resize(static_cast<size_t>(dim));
    }

    return m;
}

Result<void> LlamaModel::forward(int token, int pos) {
    auto& c = config;

    // Select tensors based on GPU
    auto select = [&](uint32_t l) -> std::tuple<Backend*, Tensor&, Tensor&, Tensor&,
                                                 Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&> {
        if (backend2 && l >= split_layer)
            return {backend2, x2, xb_2, xb2_2, q2, k2, v2, att2, hb_2, hb2_2};
        return {backend, x, xb, xb2, q, k, v, att, hb, hb2};
    };

    if (auto r = backend->get_rows(x, tok_embd, token); !r)
        return std::unexpected(r.error());

    for (uint32_t l = 0; l < c.n_layers; ++l) {
        // Transfer at split boundary
        if (backend2 && l == split_layer) {
            if (auto r = backend->synchronize(); !r) return std::unexpected(r.error());
            if (auto r = backend->tensor_get(x, staging.data(), 0, staging.size() * sizeof(float)); !r)
                return std::unexpected(r.error());
            if (auto r = backend2->tensor_set(x2, staging.data(), 0, staging.size() * sizeof(float)); !r)
                return std::unexpected(r.error());
        }

        auto [b, cur_x, cur_xb, cur_xb2, cur_q, cur_k, cur_v, cur_att, cur_hb, cur_hb2] = select(l);
        auto& layer = layers[l];

        if (auto r = b->rms_norm(cur_xb, cur_x, layer.attn_norm, c.norm_eps); !r)
            return std::unexpected(r.error());

        if (auto r = b->mat_vec(cur_q, layer.wq, cur_xb); !r) return std::unexpected(r.error());
        if (auto r = b->mat_vec(cur_k, layer.wk, cur_xb); !r) return std::unexpected(r.error());
        if (auto r = b->mat_vec(cur_v, layer.wv, cur_xb); !r) return std::unexpected(r.error());

        int hd = static_cast<int>(c.head_dim());
        if (auto r = b->rope(cur_q, cur_q, pos, hd, c.rope_theta); !r) return std::unexpected(r.error());
        if (auto r = b->rope(cur_k, cur_k, pos, hd, c.rope_theta); !r) return std::unexpected(r.error());

        if (auto r = b->copy_row(k_cache[l], cur_k, pos); !r) return std::unexpected(r.error());
        if (auto r = b->copy_row(v_cache[l], cur_v, pos); !r) return std::unexpected(r.error());

        int seq_len = pos + 1;
        for (uint32_t h = 0; h < c.n_heads; ++h) {
            int kv_h = static_cast<int>(h * c.n_kv_heads / c.n_heads);
            int head_dim = static_cast<int>(c.head_dim());

            if (auto r = b->attn_score(cur_att, cur_q, k_cache[l], static_cast<int>(h), kv_h, head_dim, seq_len); !r)
                return std::unexpected(r.error());

            Tensor att_slice = cur_att;
            att_slice.ne[0] = seq_len;
            if (auto r = b->softmax(att_slice, att_slice); !r)
                return std::unexpected(r.error());

            if (auto r = b->attn_output(cur_xb, att_slice, v_cache[l], static_cast<int>(h), kv_h, head_dim, seq_len); !r)
                return std::unexpected(r.error());
        }

        if (auto r = b->mat_vec(cur_xb2, layer.wo, cur_xb); !r) return std::unexpected(r.error());
        if (auto r = b->add(cur_x, cur_x, cur_xb2); !r) return std::unexpected(r.error());

        if (auto r = b->rms_norm(cur_xb, cur_x, layer.ffn_norm, c.norm_eps); !r)
            return std::unexpected(r.error());

        if (auto r = b->mat_vec(cur_hb, layer.w1, cur_xb); !r) return std::unexpected(r.error());
        if (auto r = b->mat_vec(cur_hb2, layer.w3, cur_xb); !r) return std::unexpected(r.error());
        if (auto r = b->silu(cur_hb, cur_hb); !r) return std::unexpected(r.error());
        if (auto r = b->mul(cur_hb, cur_hb, cur_hb2); !r) return std::unexpected(r.error());
        if (auto r = b->mat_vec(cur_xb, layer.w2, cur_hb); !r) return std::unexpected(r.error());

        if (auto r = b->add(cur_x, cur_x, cur_xb); !r) return std::unexpected(r.error());
    }

    // Transfer back to GPU0 if we ended on GPU1
    if (backend2 && split_layer < c.n_layers) {
        if (auto r = backend2->synchronize(); !r) return std::unexpected(r.error());
        if (auto r = backend2->tensor_get(x2, staging.data(), 0, staging.size() * sizeof(float)); !r)
            return std::unexpected(r.error());
        if (auto r = backend->tensor_set(x, staging.data(), 0, staging.size() * sizeof(float)); !r)
            return std::unexpected(r.error());
    }

    // Final norm and logits always on GPU0 (where output_norm/output live)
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

        // Download logits from GPU0 (always where logits live)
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

    auto sync_all = [&]() -> Result<void> {
        if (auto r = backend->synchronize(); !r) return r;
        if (backend2) {
            if (auto r = backend2->synchronize(); !r) return r;
        }
        return {};
    };

    // Prefill: process prompt
    for (size_t i = 0; i < prompt.size(); ++i) {
        if (auto r = forward(prompt[i], static_cast<int>(i)); !r)
            return std::unexpected(r.error());
        if (auto r = sync_all(); !r)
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
        if (auto r = sync_all(); !r)
            return std::unexpected(r.error());

        token = sample_token();
        if (token < 0) return err("Sampling failed");
    }

    return result;
}

} // namespace tl
