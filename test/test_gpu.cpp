#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "../src/vk_backend.hpp"
#include <cmath>
#include <cstring>
#include <vector>

using namespace Catch::Matchers;
using namespace tl;

// Q4_0 block utilities (same as test_q4_0.cpp)
constexpr size_t Q4_0_BLOCK_SIZE = 18;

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

struct Q4_0Block {
    uint8_t data[Q4_0_BLOCK_SIZE]{};

    void set_scale(float scale) {
        uint16_t h = f32_to_f16(scale);
        data[0] = h & 0xFF;
        data[1] = (h >> 8) & 0xFF;
    }

    // Q4_0: qs[j] low nibble = value[j], high nibble = value[j+16]
    void set_quant(size_t idx, uint8_t val) {
        size_t byte_idx = idx < 16 ? (2 + idx) : (2 + idx - 16);
        if (idx < 16)
            data[byte_idx] = uint8_t((data[byte_idx] & 0xF0) | (val & 0x0F));
        else
            data[byte_idx] = uint8_t((data[byte_idx] & 0x0F) | ((val & 0x0F) << 4));
    }
};

TEST_CASE("GPU get_rows Q4_0", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    constexpr uint32_t dim = 64;
    constexpr uint32_t vocab = 4;

    // Create Q4_0 embedding table: vocab x dim = 4 x 64
    // Each row = 2 blocks (64/32)
    std::vector<Q4_0Block> blocks(vocab * 2);
    for (uint32_t row = 0; row < vocab; ++row) {
        for (int b = 0; b < 2; ++b) {
            auto& blk = blocks[row * 2 + b];
            blk.set_scale(float(row + 1) * 0.1f);
            for (int i = 0; i < 32; ++i)
                blk.set_quant(size_t(i), 8 + uint8_t(row));  // quant = 8 + row -> dequant = row * scale
        }
    }

    // Upload to GPU
    std::vector<uint8_t> q4_data;
    for (auto& b : blocks)
        q4_data.insert(q4_data.end(), b.data, b.data + Q4_0_BLOCK_SIZE);

    auto embd_buf = backend->alloc_buffer(q4_data.size(), true);
    REQUIRE(embd_buf);
    REQUIRE(backend->upload(**embd_buf, q4_data.data(), q4_data.size()));

    auto out_buf = backend->alloc_buffer(dim * sizeof(float), true);
    REQUIRE(out_buf);

    Tensor embd, out;
    embd.type = TensorType::Q4_0;
    embd.ne = {int64_t(dim), int64_t(vocab), 1, 1};
    embd.compute_strides();
    embd.buffer = *embd_buf;

    out.type = TensorType::F32;
    out.ne = {int64_t(dim), 1, 1, 1};
    out.compute_strides();
    out.buffer = *out_buf;

    SECTION("token 0") {
        REQUIRE(backend->get_rows(out, embd, 0));
        REQUIRE(backend->synchronize());

        std::vector<float> result(dim);
        REQUIRE(backend->tensor_get(out, result.data(), 0, dim * sizeof(float)));

        // Row 0: quant=8, scale=0.1, dequant = (8-8)*0.1 = 0
        for (uint32_t i = 0; i < dim; ++i)
            REQUIRE_THAT(result[i], WithinAbs(0.0f, 0.01f));
    }

    SECTION("token 1") {
        REQUIRE(backend->get_rows(out, embd, 1));
        REQUIRE(backend->synchronize());

        std::vector<float> result(dim);
        REQUIRE(backend->tensor_get(out, result.data(), 0, dim * sizeof(float)));

        // Row 1: quant=9, scale=0.2, dequant = (9-8)*0.2 = 0.2
        for (uint32_t i = 0; i < dim; ++i)
            REQUIRE_THAT(result[i], WithinAbs(0.2f, 0.01f));
    }

    SECTION("token 3") {
        REQUIRE(backend->get_rows(out, embd, 3));
        REQUIRE(backend->synchronize());

        std::vector<float> result(dim);
        REQUIRE(backend->tensor_get(out, result.data(), 0, dim * sizeof(float)));

        // Row 3: quant=11, scale=0.4, dequant = (11-8)*0.4 = 1.2
        for (uint32_t i = 0; i < dim; ++i)
            REQUIRE_THAT(result[i], WithinAbs(1.2f, 0.01f));
    }

    backend->free_buffer(*embd_buf);
    backend->free_buffer(*out_buf);
}

TEST_CASE("GPU mat_vec_q4_0", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    constexpr uint32_t rows = 4;
    constexpr uint32_t cols = 64;  // 2 blocks per row

    // Create Q4_0 matrix: rows x cols
    std::vector<Q4_0Block> blocks(rows * 2);
    for (uint32_t row = 0; row < rows; ++row) {
        for (int b = 0; b < 2; ++b) {
            auto& blk = blocks[row * 2 + b];
            blk.set_scale(1.0f / 7.0f);
            for (int i = 0; i < 32; ++i) {
                // Row 0: all 1.0, Row 1: all -1.0, Row 2: all 0.0, Row 3: all 2.0
                int quant = (row == 0) ? 15 : (row == 1) ? 1 : (row == 2) ? 8 : 15;
                blk.set_quant(size_t(i), uint8_t(quant));
            }
        }
    }

    std::vector<uint8_t> mat_data;
    for (auto& b : blocks)
        mat_data.insert(mat_data.end(), b.data, b.data + Q4_0_BLOCK_SIZE);

    auto mat_buf = backend->alloc_buffer(mat_data.size(), true);
    REQUIRE(mat_buf);
    REQUIRE(backend->upload(**mat_buf, mat_data.data(), mat_data.size()));

    std::vector<float> x_data(cols, 1.0f);
    auto x_buf = backend->alloc_buffer(cols * sizeof(float), true);
    REQUIRE(x_buf);
    REQUIRE(backend->upload(**x_buf, x_data.data(), cols * sizeof(float)));

    auto y_buf = backend->alloc_buffer(rows * sizeof(float), true);
    REQUIRE(y_buf);

    Tensor mat, x, y;
    mat.type = TensorType::Q4_0;
    mat.ne = {int64_t(cols), int64_t(rows), 1, 1};
    mat.compute_strides();
    mat.buffer = *mat_buf;

    x.type = TensorType::F32;
    x.ne = {int64_t(cols), 1, 1, 1};
    x.compute_strides();
    x.buffer = *x_buf;

    y.type = TensorType::F32;
    y.ne = {int64_t(rows), 1, 1, 1};
    y.compute_strides();
    y.buffer = *y_buf;

    REQUIRE(backend->mat_vec(y, mat, x));
    REQUIRE(backend->synchronize());

    std::vector<float> result(rows);
    REQUIRE(backend->tensor_get(y, result.data(), 0, rows * sizeof(float)));

    // Row 0: 64 * 1.0 * 1.0 = 64
    REQUIRE_THAT(result[0], WithinRel(64.0f, 0.01f));
    // Row 1: 64 * (-1.0) * 1.0 = -64
    REQUIRE_THAT(result[1], WithinRel(-64.0f, 0.01f));
    // Row 2: 64 * 0.0 * 1.0 = 0
    REQUIRE_THAT(result[2], WithinAbs(0.0f, 0.01f));
    // Row 3: 64 * 2.0 * 1.0 = 128 (but scale is 1/7, quant 15 -> (15-8)/7 = 1.0)
    REQUIRE_THAT(result[3], WithinRel(64.0f, 0.01f));

    backend->free_buffer(*mat_buf);
    backend->free_buffer(*x_buf);
    backend->free_buffer(*y_buf);
}

TEST_CASE("GPU RoPE", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    constexpr uint32_t dim = 128;  // 2 heads x 64 head_dim
    constexpr uint32_t head_dim = 64;

    std::vector<float> x_data(dim);
    for (uint32_t i = 0; i < dim; ++i) x_data[i] = float(i) / float(dim);

    auto x_buf = backend->alloc_buffer(dim * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(dim * sizeof(float), true);
    REQUIRE(x_buf);
    REQUIRE(y_buf);
    REQUIRE(backend->upload(**x_buf, x_data.data(), dim * sizeof(float)));

    Tensor x, y;
    x.type = TensorType::F32;
    x.ne = {dim, 1, 1, 1};
    x.compute_strides();
    x.buffer = *x_buf;

    y.type = TensorType::F32;
    y.ne = {dim, 1, 1, 1};
    y.compute_strides();
    y.buffer = *y_buf;

    SECTION("position 0 - no rotation") {
        REQUIRE(backend->rope(y, x, 0, head_dim, 10000.0f));
        REQUIRE(backend->synchronize());

        std::vector<float> result(dim);
        REQUIRE(backend->tensor_get(y, result.data(), 0, dim * sizeof(float)));

        // At pos=0, angle=0, cos=1, sin=0, so output should equal input
        for (uint32_t i = 0; i < dim; ++i)
            REQUIRE_THAT(result[i], WithinAbs(x_data[i], 0.0001f));
    }

    SECTION("position 1 - verify rotation formula") {
        REQUIRE(backend->rope(y, x, 1, head_dim, 10000.0f));
        REQUIRE(backend->synchronize());

        std::vector<float> result(dim);
        REQUIRE(backend->tensor_get(y, result.data(), 0, dim * sizeof(float)));

        // Manually compute expected for first head, first pair (i=0)
        uint32_t half = head_dim / 2;  // 32
        float freq = std::pow(10000.0f, -float(0) / float(head_dim));  // 1.0
        float angle = 1.0f * freq;  // pos * freq = 1.0
        float cos_t = std::cos(angle);
        float sin_t = std::sin(angle);

        float x0 = x_data[0];  // 0/128
        float x1 = x_data[half];  // 32/128
        float expected_y0 = x0 * cos_t - x1 * sin_t;
        float expected_y1 = x0 * sin_t + x1 * cos_t;

        REQUIRE_THAT(result[0], WithinAbs(expected_y0, 0.001f));
        REQUIRE_THAT(result[half], WithinAbs(expected_y1, 0.001f));
    }

    backend->free_buffer(*x_buf);
    backend->free_buffer(*y_buf);
}

TEST_CASE("GPU softmax", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
    auto buf = backend->alloc_buffer(x_data.size() * sizeof(float), false);
    REQUIRE(buf);
    REQUIRE(backend->upload(**buf, x_data.data(), x_data.size() * sizeof(float)));

    Tensor x;
    x.type = TensorType::F32;
    x.ne = {int64_t(x_data.size()), 1, 1, 1};
    x.compute_strides();
    x.buffer = *buf;

    REQUIRE(backend->softmax(x, x));
    REQUIRE(backend->synchronize());

    std::vector<float> result(x_data.size());
    REQUIRE(backend->tensor_get(x, result.data(), 0, x_data.size() * sizeof(float)));

    // Verify softmax properties
    float sum = 0;
    for (auto v : result) sum += v;
    REQUIRE_THAT(sum, WithinAbs(1.0f, 0.0001f));

    // Verify monotonicity (result[i+1] > result[i])
    for (size_t i = 0; i < result.size() - 1; ++i)
        REQUIRE(result[i + 1] > result[i]);

    backend->free_buffer(*buf);
}

TEST_CASE("GPU RMS norm", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> w_data = {1.0f, 1.0f, 1.0f, 1.0f};

    auto x_buf = backend->alloc_buffer(x_data.size() * sizeof(float), true);
    auto w_buf = backend->alloc_buffer(w_data.size() * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(x_data.size() * sizeof(float), true);
    REQUIRE(x_buf);
    REQUIRE(w_buf);
    REQUIRE(y_buf);
    REQUIRE(backend->upload(**x_buf, x_data.data(), x_data.size() * sizeof(float)));
    REQUIRE(backend->upload(**w_buf, w_data.data(), w_data.size() * sizeof(float)));

    Tensor x, w, y;
    x.type = TensorType::F32;
    x.ne = {int64_t(x_data.size()), 1, 1, 1};
    x.compute_strides();
    x.buffer = *x_buf;

    w.type = TensorType::F32;
    w.ne = {int64_t(w_data.size()), 1, 1, 1};
    w.compute_strides();
    w.buffer = *w_buf;

    y.type = TensorType::F32;
    y.ne = {int64_t(x_data.size()), 1, 1, 1};
    y.compute_strides();
    y.buffer = *y_buf;

    REQUIRE(backend->rms_norm(y, x, w, 1e-5f));
    REQUIRE(backend->synchronize());

    std::vector<float> result(x_data.size());
    REQUIRE(backend->tensor_get(y, result.data(), 0, x_data.size() * sizeof(float)));

    // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.739
    float rms = std::sqrt((1 + 4 + 9 + 16) / 4.0f);
    for (size_t i = 0; i < result.size(); ++i) {
        float expected = x_data[i] / rms;
        REQUIRE_THAT(result[i], WithinAbs(expected, 0.001f));
    }

    backend->free_buffer(*x_buf);
    backend->free_buffer(*w_buf);
    backend->free_buffer(*y_buf);
}

TEST_CASE("GPU attention score", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    constexpr int n_heads = 2;
    constexpr int head_dim = 4;
    constexpr int kv_dim = head_dim;  // 1 kv head for simplicity
    constexpr int seq_len = 3;

    // Q vector: [n_heads * head_dim] = [8]
    std::vector<float> q_data(n_heads * head_dim);
    for (int h = 0; h < n_heads; ++h)
        for (int i = 0; i < head_dim; ++i)
            q_data[size_t(h * head_dim + i)] = float(h + 1);  // head 0: all 1s, head 1: all 2s

    // K cache: [seq_len, kv_dim] = [3, 4]
    std::vector<float> k_cache_data(seq_len * kv_dim);
    for (int pos = 0; pos < seq_len; ++pos)
        for (int i = 0; i < kv_dim; ++i)
            k_cache_data[size_t(pos * kv_dim + i)] = float(pos + 1);  // pos 0: 1s, pos 1: 2s, pos 2: 3s

    auto q_buf = backend->alloc_buffer(q_data.size() * sizeof(float), true);
    auto k_buf = backend->alloc_buffer(k_cache_data.size() * sizeof(float), true);
    auto scores_buf = backend->alloc_buffer(seq_len * sizeof(float), true);
    REQUIRE(q_buf);
    REQUIRE(k_buf);
    REQUIRE(scores_buf);
    REQUIRE(backend->upload(**q_buf, q_data.data(), q_data.size() * sizeof(float)));
    REQUIRE(backend->upload(**k_buf, k_cache_data.data(), k_cache_data.size() * sizeof(float)));

    Tensor q, k_cache, scores;
    q.type = TensorType::F32;
    q.ne = {n_heads * head_dim, 1, 1, 1};
    q.compute_strides();
    q.buffer = *q_buf;

    k_cache.type = TensorType::F32;
    k_cache.ne = {seq_len, kv_dim, 1, 1};  // ne[0]=max_seq_len, ne[1]=kv_dim
    k_cache.compute_strides();
    k_cache.buffer = *k_buf;

    scores.type = TensorType::F32;
    scores.ne = {seq_len, 1, 1, 1};
    scores.compute_strides();
    scores.buffer = *scores_buf;

    SECTION("head 0") {
        REQUIRE(backend->attn_score(scores, q, k_cache, 0, 0, head_dim, seq_len));
        REQUIRE(backend->synchronize());

        std::vector<float> result(seq_len);
        REQUIRE(backend->tensor_get(scores, result.data(), 0, seq_len * sizeof(float)));

        // Head 0 Q = [1,1,1,1], K at pos i = [i+1, i+1, i+1, i+1]
        // score[i] = dot(Q, K[i]) / sqrt(4) = 4*(i+1) / 2 = 2*(i+1)
        for (int i = 0; i < seq_len; ++i)
            REQUIRE_THAT(result[size_t(i)], WithinAbs(2.0f * float(i + 1), 0.01f));
    }

    SECTION("head 1") {
        REQUIRE(backend->attn_score(scores, q, k_cache, 1, 0, head_dim, seq_len));
        REQUIRE(backend->synchronize());

        std::vector<float> result(seq_len);
        REQUIRE(backend->tensor_get(scores, result.data(), 0, seq_len * sizeof(float)));

        // Head 1 Q = [2,2,2,2], K at pos i = [i+1, i+1, i+1, i+1]
        // score[i] = dot(Q, K[i]) / sqrt(4) = 4*2*(i+1) / 2 = 4*(i+1)
        for (int i = 0; i < seq_len; ++i)
            REQUIRE_THAT(result[size_t(i)], WithinAbs(4.0f * float(i + 1), 0.01f));
    }

    backend->free_buffer(*q_buf);
    backend->free_buffer(*k_buf);
    backend->free_buffer(*scores_buf);
}

TEST_CASE("GPU attention output", "[gpu]") {
    auto backend = VulkanBackend::create(0);
    REQUIRE(backend);

    constexpr int n_heads = 2;
    constexpr int head_dim = 4;
    constexpr int kv_dim = head_dim;
    constexpr int seq_len = 3;

    // Attention weights after softmax: [seq_len]
    std::vector<float> att_data = {0.1f, 0.3f, 0.6f};  // sum = 1

    // V cache: [seq_len, kv_dim]
    std::vector<float> v_cache_data(seq_len * kv_dim);
    for (int pos = 0; pos < seq_len; ++pos)
        for (int i = 0; i < kv_dim; ++i)
            v_cache_data[size_t(pos * kv_dim + i)] = float(pos + 1);

    // Output: [n_heads * head_dim]
    std::vector<float> out_data(n_heads * head_dim, 0.0f);

    auto att_buf = backend->alloc_buffer(att_data.size() * sizeof(float), true);
    auto v_buf = backend->alloc_buffer(v_cache_data.size() * sizeof(float), true);
    auto out_buf = backend->alloc_buffer(out_data.size() * sizeof(float), true);
    REQUIRE(att_buf);
    REQUIRE(v_buf);
    REQUIRE(out_buf);
    REQUIRE(backend->upload(**att_buf, att_data.data(), att_data.size() * sizeof(float)));
    REQUIRE(backend->upload(**v_buf, v_cache_data.data(), v_cache_data.size() * sizeof(float)));

    Tensor att, v_cache, out;
    att.type = TensorType::F32;
    att.ne = {seq_len, 1, 1, 1};
    att.compute_strides();
    att.buffer = *att_buf;

    v_cache.type = TensorType::F32;
    v_cache.ne = {seq_len, kv_dim, 1, 1};  // ne[0]=max_seq_len, ne[1]=kv_dim
    v_cache.compute_strides();
    v_cache.buffer = *v_buf;

    out.type = TensorType::F32;
    out.ne = {n_heads * head_dim, 1, 1, 1};
    out.compute_strides();
    out.buffer = *out_buf;

    REQUIRE(backend->attn_output(out, att, v_cache, 0, 0, head_dim, seq_len));
    REQUIRE(backend->synchronize());

    std::vector<float> result(n_heads * head_dim);
    REQUIRE(backend->tensor_get(out, result.data(), 0, out_data.size() * sizeof(float)));

    // Expected: sum_i att[i] * V[i] = 0.1*1 + 0.3*2 + 0.6*3 = 0.1 + 0.6 + 1.8 = 2.5
    for (int i = 0; i < head_dim; ++i)
        REQUIRE_THAT(result[size_t(i)], WithinAbs(2.5f, 0.01f));

    backend->free_buffer(*att_buf);
    backend->free_buffer(*v_buf);
    backend->free_buffer(*out_buf);
}
