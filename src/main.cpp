#include "gguf.hpp"
#include "tokenizer.hpp"
#include "vk_backend.hpp"

#include <array>
#include <print>

int main(int argc, char* argv[]) {
    std::println("=== Vulkan Backend Test ===");

    if (auto backend = tl::VulkanBackend::create(0)) {
        std::println("  Backend: {}", backend->name());

        // Test buffer alloc/upload/download
        auto buf = backend->device_buffer_type()->alloc(16);
        if (buf) {
            std::array<float, 4> data = {1.0f, 2.0f, 3.0f, 4.0f};
            auto* vbuf = static_cast<tl::VulkanBuffer*>(*buf);
            (void)backend->upload(*vbuf, data.data(), sizeof(data));

            std::array<float, 4> result{};
            (void)backend->download(*vbuf, result.data(), sizeof(result));
            std::println("  Upload/Download: [{}, {}, {}, {}]", result[0], result[1], result[2], result[3]);

            backend->device_buffer_type()->free(*buf);
        }

        // Test tensor ops with add shader
        if (backend->supports_op(tl::Op::Add)) {
            constexpr size_t N = 64;
            auto buf_a = backend->alloc_buffer(N * sizeof(float), true);
            auto buf_b = backend->alloc_buffer(N * sizeof(float), true);
            auto buf_c = backend->alloc_buffer(N * sizeof(float), true);

            if (buf_a && buf_b && buf_c) {
                std::array<float, N> a{}, b{};
                for (size_t i = 0; i < N; ++i) { a[i] = float(i); b[i] = float(i * 2); }
                (void)backend->upload(**buf_a, a.data(), sizeof(a));
                (void)backend->upload(**buf_b, b.data(), sizeof(b));

                tl::Tensor ta, tb, tc;
                ta.type = tb.type = tc.type = tl::TensorType::F32;
                ta.ne = tb.ne = tc.ne = {int64_t(N), 1, 1, 1};
                ta.buffer = *buf_a; tb.buffer = *buf_b; tc.buffer = *buf_c;
                ta.compute_strides(); tb.compute_strides(); tc.compute_strides();

                (void)backend->add(tc, ta, tb);
                (void)backend->synchronize();

                std::array<float, N> c{};
                (void)backend->download(**buf_c, c.data(), sizeof(c));
                std::println("  Add: c[0]={}, c[63]={} (expect 0, 189)", c[0], c[63]);

                backend->free_buffer(*buf_a);
                backend->free_buffer(*buf_b);
                backend->free_buffer(*buf_c);
            }
        }
    } else {
        std::println("  Failed to create backend: {}", backend.error());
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
