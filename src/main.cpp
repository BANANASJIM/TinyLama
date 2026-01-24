#include "gguf.hpp"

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
    return 0;
}
