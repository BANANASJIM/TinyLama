#include "gguf.hpp"
#include "tokenizer.hpp"

#include <print>

int main(int argc, char* argv[]) {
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
