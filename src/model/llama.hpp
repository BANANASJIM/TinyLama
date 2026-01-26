#pragma once

#include "../gguf.hpp"
#include "../vk_backend.hpp"
#include <vector>

namespace tl {

struct SamplingParams {
    float temperature = 0.7f;
    int top_k = 40;
    float rep_penalty = 1.1f;
};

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
    Tensor attn_norm;
    Tensor wq, wk, wv, wo;
    Tensor ffn_norm;
    Tensor w1, w2, w3;
};

struct LlamaModel {
    LlamaConfig config;
    VulkanBackend* backend = nullptr;

    Tensor tok_embd;
    Tensor output_norm;
    Tensor output;
    std::vector<LlamaLayer> layers;

    std::vector<Tensor> k_cache;
    std::vector<Tensor> v_cache;

    Tensor x, xb, xb2;
    Tensor q, k, v;
    Tensor att;
    Tensor hb, hb2;
    Tensor logits;
    Tensor probs;
    Tensor next_tok;

    std::vector<VulkanBuffer*> buffers;

    static Result<LlamaModel> load(const gguf::GGUFFile& f, VulkanBackend& backend);
    ~LlamaModel();
    LlamaModel() = default;
    LlamaModel(LlamaModel&&) = default;
    LlamaModel& operator=(LlamaModel&&) = default;

    Result<void> forward(int token, int pos);
    Result<std::vector<int>> generate(const std::vector<int>& prompt, int max_tokens, int eos_id,
                                      const SamplingParams& params = {});

private:
    Result<Tensor> load_tensor(const gguf::GGUFFile& f, const char* name);
    Result<Tensor> alloc_tensor(TensorType type, std::initializer_list<int64_t> dims);
    VulkanBuffer* alloc_and_track(size_t size, bool device_local);
};

} // namespace tl
