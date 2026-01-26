#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>

using namespace Catch::Matchers;

// Shader's f16_to_f32 logic (exact copy)
float f16_to_f32(uint32_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;

    uint32_t result;
    if (exp == 0) {
        result = sign;
    } else if (exp == 31) {
        result = sign | 0x7F800000 | (mant << 13);
    } else {
        result = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }

    float f;
    std::memcpy(&f, &result, sizeof(f));
    return f;
}

// Create f16 bits from float (for test setup)
uint16_t f32_to_f16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));

    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = int32_t(((bits >> 23) & 0xFF)) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3FF;

    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00);
    return uint16_t(sign | (uint32_t(exp) << 10) | mant);
}

// Q4_0 block: 18 bytes = 2 (f16 scale) + 16 (32 x 4-bit quants)
constexpr size_t Q4_0_BLOCK_SIZE = 18;

struct Q4_0Block {
    uint8_t data[Q4_0_BLOCK_SIZE];

    void set_scale(float scale) {
        uint16_t h = f32_to_f16(scale);
        data[0] = h & 0xFF;
        data[1] = (h >> 8) & 0xFF;
    }

    float get_scale() const {
        uint16_t h = data[0] | (uint16_t(data[1]) << 8);
        return f16_to_f32(h);
    }

    // Q4_0 layout: qs[j] low nibble = value[j], qs[j] high nibble = value[j+16]
    void set_quant(size_t idx, uint8_t val) {
        size_t byte_idx = idx < 16 ? (2 + idx) : (2 + idx - 16);
        if (idx < 16) {
            data[byte_idx] = uint8_t((data[byte_idx] & 0xF0) | (val & 0x0F));
        } else {
            data[byte_idx] = uint8_t((data[byte_idx] & 0x0F) | ((val & 0x0F) << 4));
        }
    }

    uint8_t get_quant(size_t idx) const {
        size_t byte_idx = idx < 16 ? (2 + idx) : (2 + idx - 16);
        return idx < 16 ? uint8_t(data[byte_idx] & 0x0F) : uint8_t(data[byte_idx] >> 4);
    }

    float dequant(size_t idx) const {
        return (float(get_quant(idx)) - 8.0f) * get_scale();
    }
};

// Simulate ByteAddressBuffer.Load() - reads 4-byte aligned uint32
uint32_t byte_address_load(const std::vector<uint8_t>& buffer, uint32_t byte_addr) {
    uint32_t aligned = byte_addr & ~3u;
    uint32_t result = 0;
    for (uint32_t i = 0; i < 4 && aligned + i < buffer.size(); i++) {
        result |= uint32_t(buffer[aligned + i]) << (i * 8);
    }
    return result;
}

TEST_CASE("f16_to_f32 conversion", "[q4_0]") {
    SECTION("normal values") {
        REQUIRE_THAT(f16_to_f32(f32_to_f16(1.0f)), WithinRel(1.0f, 0.001f));
        REQUIRE_THAT(f16_to_f32(f32_to_f16(0.5f)), WithinRel(0.5f, 0.001f));
        REQUIRE_THAT(f16_to_f32(f32_to_f16(-2.0f)), WithinRel(-2.0f, 0.001f));
        REQUIRE_THAT(f16_to_f32(f32_to_f16(0.001f)), WithinRel(0.001f, 0.01f));
    }

    SECTION("zero") {
        REQUIRE(f16_to_f32(0x0000) == 0.0f);
        REQUIRE(f16_to_f32(0x8000) == -0.0f);
    }

    SECTION("special") {
        REQUIRE(std::isinf(f16_to_f32(0x7C00)));  // +inf
        REQUIRE(std::isinf(f16_to_f32(0xFC00)));  // -inf
        REQUIRE(std::isnan(f16_to_f32(0x7C01)));  // nan
    }
}

TEST_CASE("Q4_0 block dequantization", "[q4_0]") {
    Q4_0Block block{};
    block.set_scale(0.5f);

    SECTION("quant storage and retrieval") {
        for (int i = 0; i < 32; i++) {
            block.set_quant(i, i % 16);
        }
        for (int i = 0; i < 32; i++) {
            REQUIRE(block.get_quant(i) == i % 16);
        }
    }

    SECTION("dequantization math") {
        block.set_quant(0, 8);  // centered -> 0
        block.set_quant(1, 15); // max -> (15-8)*0.5 = 3.5
        block.set_quant(2, 0);  // min -> (0-8)*0.5 = -4.0

        REQUIRE_THAT(block.dequant(0), WithinAbs(0.0f, 0.001f));
        REQUIRE_THAT(block.dequant(1), WithinAbs(3.5f, 0.001f));
        REQUIRE_THAT(block.dequant(2), WithinAbs(-4.0f, 0.001f));
    }
}

TEST_CASE("Q4_0 ByteAddressBuffer read simulation", "[q4_0]") {
    // Simulate what get_rows.slang does
    constexpr uint32_t dim = 64;  // 2 Q4_0 blocks
    constexpr uint32_t row = 0;

    std::vector<Q4_0Block> blocks(2);
    blocks[0].set_scale(1.0f);
    blocks[1].set_scale(2.0f);
    for (int i = 0; i < 32; i++) {
        blocks[0].set_quant(i, 8);  // all zeros
        blocks[1].set_quant(i, 9);  // all (9-8)*2 = 2.0
    }

    // Pack into byte buffer
    std::vector<uint8_t> buffer;
    for (auto& b : blocks) {
        buffer.insert(buffer.end(), b.data, b.data + Q4_0_BLOCK_SIZE);
    }

    SECTION("shader logic simulation") {
        std::vector<float> output(dim);

        for (uint32_t i = 0; i < dim; i++) {
            uint32_t global_idx = row * dim + i;
            uint32_t block_idx = global_idx / 32;
            uint32_t in_block = global_idx % 32;
            uint32_t block_offset = block_idx * 18;

            // Read f16 scale
            uint32_t word0 = byte_address_load(buffer, block_offset & ~3u);
            uint32_t shift0 = (block_offset & 3u) * 8;
            float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);

            // Q4_0 layout: low nibble = values 0-15, high nibble = values 16-31
            uint32_t byte_idx = in_block < 16 ? in_block : in_block - 16;
            uint32_t nibble_shift = in_block < 16 ? 0 : 4;

            uint32_t byte_addr = block_offset + 2 + byte_idx;
            uint32_t word = byte_address_load(buffer, byte_addr & ~3u);
            uint32_t byte_shift = (byte_addr & 3u) * 8;
            uint32_t nibble = (word >> (byte_shift + nibble_shift)) & 0xF;

            output[i] = (float(nibble) - 8.0f) * scale;
        }

        for (uint32_t i = 0; i < 32; i++) {
            REQUIRE_THAT(output[i], WithinAbs(0.0f, 0.001f));
        }
        for (uint32_t i = 32; i < 64; i++) {
            REQUIRE_THAT(output[i], WithinAbs(2.0f, 0.001f));
        }
    }
}

TEST_CASE("Q4_0 mat_vec simulation", "[q4_0]") {
    // Small matrix: 2 rows x 64 cols (2 blocks per row)
    constexpr uint32_t rows = 2;
    constexpr uint32_t cols = 64;

    std::vector<Q4_0Block> blocks(4);  // 2 rows * 2 blocks

    // Row 0: all 1.0
    blocks[0].set_scale(1.0f / 7.0f);
    blocks[1].set_scale(1.0f / 7.0f);
    for (int i = 0; i < 32; i++) {
        blocks[0].set_quant(i, 15);  // (15-8) * (1/7) = 1.0
        blocks[1].set_quant(i, 15);
    }

    // Row 1: all -1.0
    blocks[2].set_scale(1.0f / 7.0f);
    blocks[3].set_scale(1.0f / 7.0f);
    for (int i = 0; i < 32; i++) {
        blocks[2].set_quant(i, 1);   // (1-8) * (1/7) = -1.0
        blocks[3].set_quant(i, 1);
    }

    std::vector<uint8_t> buffer;
    for (auto& b : blocks) {
        buffer.insert(buffer.end(), b.data, b.data + Q4_0_BLOCK_SIZE);
    }

    std::vector<float> x(cols, 1.0f);
    std::vector<float> y(rows, 0.0f);

    // Simulate mat_vec shader (single-threaded version)
    for (uint32_t row = 0; row < rows; row++) {
        float sum = 0.0f;
        for (uint32_t col = 0; col < cols; col++) {
            uint32_t global_idx = row * cols + col;
            uint32_t block_idx = global_idx / 32;
            uint32_t in_block = global_idx % 32;
            uint32_t block_offset = block_idx * 18;

            uint32_t word0 = byte_address_load(buffer, block_offset & ~3u);
            uint32_t shift0 = (block_offset & 3u) * 8;
            float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);

            // Q4_0 layout: low nibble = values 0-15, high nibble = values 16-31
            uint32_t byte_idx = in_block < 16 ? in_block : in_block - 16;
            uint32_t nibble_shift = in_block < 16 ? 0 : 4;

            uint32_t byte_addr = block_offset + 2 + byte_idx;
            uint32_t word = byte_address_load(buffer, byte_addr & ~3u);
            uint32_t byte_shift = (byte_addr & 3u) * 8;
            uint32_t nibble = (word >> (byte_shift + nibble_shift)) & 0xF;

            float w = (float(nibble) - 8.0f) * scale;
            sum += w * x[col];
        }
        y[row] = sum;
    }

    // Row 0: 64 * 1.0 * 1.0 = 64
    // Row 1: 64 * (-1.0) * 1.0 = -64
    REQUIRE_THAT(y[0], WithinRel(64.0f, 0.01f));
    REQUIRE_THAT(y[1], WithinRel(-64.0f, 0.01f));
}

TEST_CASE("Q4_0 block alignment edge cases", "[q4_0]") {
    // Test that ByteAddressBuffer alignment works correctly
    // when block_offset is not 4-byte aligned

    std::vector<Q4_0Block> blocks(3);
    blocks[0].set_scale(1.0f);
    blocks[1].set_scale(2.0f);
    blocks[2].set_scale(3.0f);

    for (int b = 0; b < 3; b++) {
        for (int i = 0; i < 32; i++) {
            blocks[b].set_quant(i, 10);
        }
    }

    std::vector<uint8_t> buffer;
    for (auto& b : blocks) {
        buffer.insert(buffer.end(), b.data, b.data + Q4_0_BLOCK_SIZE);
    }

    // Block offsets: 0, 18, 36
    // 0 is 4-aligned
    // 18 = 16 + 2, so (18 & 3) = 2
    // 36 = 32 + 4, so (36 & 3) = 0

    SECTION("block 0 (offset 0, aligned)") {
        uint32_t block_offset = 0;
        uint32_t word0 = byte_address_load(buffer, block_offset & ~3u);
        uint32_t shift0 = (block_offset & 3u) * 8;
        float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);
        REQUIRE_THAT(scale, WithinRel(1.0f, 0.001f));
    }

    SECTION("block 1 (offset 18, misaligned)") {
        uint32_t block_offset = 18;
        uint32_t word0 = byte_address_load(buffer, block_offset & ~3u);
        uint32_t shift0 = (block_offset & 3u) * 8;
        float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);
        REQUIRE_THAT(scale, WithinRel(2.0f, 0.001f));
    }

    SECTION("block 2 (offset 36, aligned)") {
        uint32_t block_offset = 36;
        uint32_t word0 = byte_address_load(buffer, block_offset & ~3u);
        uint32_t shift0 = (block_offset & 3u) * 8;
        float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);
        REQUIRE_THAT(scale, WithinRel(3.0f, 0.001f));
    }
}
