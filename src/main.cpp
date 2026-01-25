#include "gguf.hpp"
#include "tokenizer.hpp"
#include "vk_backend.hpp"

#include <array>
#include <fstream>
#include <print>

static std::vector<std::byte> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto size = f.tellg();
    f.seekg(0);
    std::vector<std::byte> data(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(data.data()), size);
    return data;
}

int main(int argc, char* argv[]) {
    std::println("=== Vulkan Devices ===");
    for (const auto& dev : gpu::VulkanDevice::enumerate())
        std::println("  {} ({} MB)", dev.name, dev.totalMemory / 1024 / 1024);

    if (auto dev = gpu::VulkanDevice::create(0)) {
        // Test upload/download
        auto buf = dev->alloc(16, gpu::MemoryType::Device);
        if (buf) {
            std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
            (void)dev->upload(*buf, std::as_bytes(std::span(data)));
            auto result = dev->download(*buf, 16);
            if (result) {
                auto out = std::span(reinterpret_cast<const float*>(result->data()), 4);
                std::println("  Upload/Download: [{}, {}, {}, {}]", out[0], out[1], out[2], out[3]);
            }
            dev->free(*buf);
        }

        // Test compute shader
        auto spirv = read_file("shaders/add.spv");
        if (!spirv.empty()) {
            auto shader = dev->load_shader(spirv);
            auto layout = dev->create_layout(3);
            auto pipeline = dev->create_pipeline(*shader, *layout);
            auto pool = dev->create_desc_pool(*layout, 1);
            auto ds = dev->alloc_desc_set(*pool, *layout);

            constexpr size_t N = 64;
            auto buf_a = dev->alloc(N * sizeof(float), gpu::MemoryType::Device);
            auto buf_b = dev->alloc(N * sizeof(float), gpu::MemoryType::Device);
            auto buf_c = dev->alloc(N * sizeof(float), gpu::MemoryType::Device);

            std::array<float, N> a, b;
            for (size_t i = 0; i < N; ++i) { a[i] = static_cast<float>(i); b[i] = static_cast<float>(i * 2); }
            (void)dev->upload(*buf_a, std::as_bytes(std::span(a)));
            (void)dev->upload(*buf_b, std::as_bytes(std::span(b)));

            std::array<gpu::VulkanDevice::Buffer*, 3> bufs = {&*buf_a, &*buf_b, &*buf_c};
            dev->update_desc_set(*ds, bufs);
            (void)dev->dispatch(*pipeline, *layout, *ds, 1, 1, 1);
            (void)dev->sync();

            auto result = dev->download(*buf_c, N * sizeof(float));
            if (result) {
                auto c = std::span(reinterpret_cast<const float*>(result->data()), N);
                std::println("  Compute: c[0]={}, c[63]={} (expect 0, 189)", c[0], c[63]);
            }

            dev->free(*buf_a); dev->free(*buf_b); dev->free(*buf_c);
            dev->destroy_desc_pool(*pool);
            dev->destroy_pipeline(*pipeline);
            dev->destroy_layout(*layout);
            dev->unload_shader(*shader);
        }
    }
    std::println("");

    if (argc < 2) {
        std::println("Usage: {} <model.gguf>", argv[0]);
        return 1;
    }

    auto result = gguf::GGUFFile::open(argv[1]);
    if (!result) {
        std::println("Error: {}", result.error());
        return 1;
    }

    result->print_summary();

    auto tok = tinylama::Tokenizer::from_gguf(*result);
    if (!tok) {
        std::println("Tokenizer error: {}", tok.error());
        return 1;
    }

    std::println("\nTokenizer: vocab_size={}, bos={}, eos={}",
                 tok->vocab_size(), tok->bos_id(), tok->eos_id());

    std::string_view test_text = "Hello world";
    auto ids = tok->encode(test_text);
    auto decoded = tok->decode(ids);

    std::println("Input: \"{}\"", test_text);
    std::print("IDs: [");
    for (size_t i = 0; i < ids.size(); ++i)
        std::print("{}{}", ids[i], i + 1 < ids.size() ? ", " : "");
    std::println("]");
    std::println("Decoded: \"{}\"", decoded);

    return 0;
}
