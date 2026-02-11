#include "gguf.hpp"
#include "model/llama.hpp"
#include "tokenizer.hpp"
#include "vk_backend.hpp"
#ifdef TL_USE_CUDA
#include "cu_backend.hpp"
#endif

#include <cstdlib>
#include <cstring>
#include <print>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::println("Usage: {} <model.gguf> [prompt] [--split N] [--cuda]", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    std::string prompt;
    uint32_t split_layer = 0;
    bool use_cuda = false;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--split") == 0 && i + 1 < argc) {
            split_layer = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--cuda") == 0) {
            use_cuda = true;
        } else if (argv[i][0] != '-') {
            prompt = argv[i];
        }
    }

    std::println("[1] Opening GGUF file...");
    auto result = gguf::GGUFFile::open(model_path);
    if (!result) {
        std::println("Error: {}", result.error());
        return 1;
    }

    std::println("[2] GGUF loaded");
    result->print_summary();

    // Check rope parameters
    if (auto theta = result->get_meta<float>("llama.rope.freq_base"))
        std::println("llama.rope.freq_base = {}", *theta);
    if (auto eps = result->get_meta<float>("llama.attention.layer_norm_rms_epsilon"))
        std::println("llama.attention.layer_norm_rms_epsilon = {}", *eps);

    std::println("[3] Creating tokenizer...");
    auto tok = tinylama::Tokenizer::from_gguf(*result);
    if (!tok) {
        std::println("Tokenizer error: {}", tok.error());
        return 1;
    }

    std::println("Tokenizer: vocab_size={}, bos={}, eos={}",
                 tok->vocab_size(), tok->bos_id(), tok->eos_id());

    std::println("[4] Creating backend...");

    // Use a variant to hold the concrete backend (value semantics, no heap)
    std::optional<tl::VulkanBackend> vk_backend, vk_backend2;
#ifdef TL_USE_CUDA
    std::optional<tl::CudaBackend> cu_backend;
#endif
    tl::Backend* be = nullptr;
    tl::Backend* be2 = nullptr;

    if (use_cuda) {
#ifdef TL_USE_CUDA
        auto b = tl::CudaBackend::create(0);
        if (!b) { std::println("Failed to create CUDA backend: {}", b.error()); return 1; }
        cu_backend = std::move(*b);
        be = &*cu_backend;
#else
        std::println("CUDA support not compiled (TL_USE_CUDA=OFF)"); return 1;
#endif
    } else {
        auto b = tl::VulkanBackend::create(0);
        if (!b) { std::println("Failed to create Vulkan backend: {}", b.error()); return 1; }
        vk_backend = std::move(*b);
        be = &*vk_backend;

        if (split_layer > 0) {
            auto b2 = tl::VulkanBackend::create(1);
            if (!b2) { std::println("Failed to create Vulkan backend 1: {}", b2.error()); return 1; }
            vk_backend2 = std::move(*b2);
            be2 = &*vk_backend2;
        }
    }

    std::println("[5] Backend: {}{}", be->name(),
                 be2 ? std::string(" + ") + be2->name() : "");

    std::println("[6] Loading model...");
    auto model = tl::LlamaModel::load(*result, *be, be2, split_layer);
    if (!model) {
        std::println("Failed to load model: {}", model.error());
        return 1;
    }

    std::println("[7] Model loaded: dim={}, layers={}, heads={}, kv_heads={}, head_dim={}, vocab={}",
                 model->config.dim, model->config.n_layers,
                 model->config.n_heads, model->config.n_kv_heads,
                 model->config.head_dim(), model->config.vocab_size);
    std::println("    tok_embd: type={}, dims=[{}, {}]",
                 type_name(model->tok_embd.type), model->tok_embd.ne[0], model->tok_embd.ne[1]);
    std::println("    output: type={}, dims=[{}, {}]",
                 type_name(model->output.type), model->output.ne[0], model->output.ne[1]);
    auto& L0 = model->layers[0];
    std::println("    Layer 0 wq: dims=[{}, {}], wk: dims=[{}, {}], wv: dims=[{}, {}], wo: dims=[{}, {}]",
                 L0.wq.ne[0], L0.wq.ne[1], L0.wk.ne[0], L0.wk.ne[1],
                 L0.wv.ne[0], L0.wv.ne[1], L0.wo.ne[0], L0.wo.ne[1]);

    auto prompt_ids = tok->encode(prompt);
    std::print("[8] Prompt: \"{}\" -> tokens: [", prompt);
    for (size_t i = 0; i < prompt_ids.size(); ++i)
        std::print("{}{}", prompt_ids[i], i + 1 < prompt_ids.size() ? ", " : "");
    std::println("]");

    std::println("[9] Generating...");
    auto generated = model->generate(prompt_ids, 50, tok->eos_id());
    if (!generated) {
        std::println("Generation failed: {}", generated.error());
        return 1;
    }

    std::print("Generated IDs: [");
    for (size_t i = 0; i < generated->size(); ++i) {
        std::print("{}", (*generated)[i]);
        if (i + 1 < generated->size()) std::print(", ");
    }
    std::println("]");

    std::println("Token details:");
    for (size_t i = 0; i < std::min(generated->size(), size_t(5)); ++i) {
        auto id = (*generated)[i];
        std::vector<int> single = {id};
        std::println("  {} -> \"{}\"", id, tok->decode(single));
    }

    auto full_ids = prompt_ids;
    full_ids.insert(full_ids.end(), generated->begin(), generated->end());
    std::println("Output: \"{}\"", tok->decode(full_ids));

    return 0;
}
