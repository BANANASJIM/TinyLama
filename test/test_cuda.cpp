#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "../src/cu_backend.hpp"
#include "../src/ops.hpp"
#include <cmath>
#include <vector>

using namespace Catch::Matchers;
using namespace tl;

TEST_CASE("CUDA add", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t n = 256;
    std::vector<float> a(n), b(n), expected(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = float(i) * 0.1f;
        b[i] = float(i) * 0.2f;
        expected[i] = a[i] + b[i];
    }

    auto a_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto b_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto c_buf = backend->alloc_buffer(n * sizeof(float), true);
    REQUIRE(a_buf);
    REQUIRE(b_buf);
    REQUIRE(c_buf);

    REQUIRE(backend->upload(**a_buf, a.data(), n * sizeof(float)));
    REQUIRE(backend->upload(**b_buf, b.data(), n * sizeof(float)));

    Tensor ta, tb, tc;
    ta.type = tb.type = tc.type = TensorType::F32;
    ta.ne = tb.ne = tc.ne = {int64_t(n), 1, 1, 1};
    ta.compute_strides(); tb.compute_strides(); tc.compute_strides();
    ta.buffer = *a_buf; tb.buffer = *b_buf; tc.buffer = *c_buf;

    REQUIRE(ops::add(*backend, tc, ta, tb));
    REQUIRE(backend->synchronize());

    std::vector<float> result(n);
    REQUIRE(backend->download(**c_buf, result.data(), n * sizeof(float)));

    for (size_t i = 0; i < n; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-5f));
}

TEST_CASE("CUDA mul", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t n = 256;
    std::vector<float> a(n), b(n), expected(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = float(i) * 0.1f;
        b[i] = float(i) * 0.2f + 1.0f;
        expected[i] = a[i] * b[i];
    }

    auto a_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto b_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto c_buf = backend->alloc_buffer(n * sizeof(float), true);
    REQUIRE(a_buf);

    REQUIRE(backend->upload(**a_buf, a.data(), n * sizeof(float)));
    REQUIRE(backend->upload(**b_buf, b.data(), n * sizeof(float)));

    Tensor ta, tb, tc;
    ta.type = tb.type = tc.type = TensorType::F32;
    ta.ne = tb.ne = tc.ne = {int64_t(n), 1, 1, 1};
    ta.compute_strides(); tb.compute_strides(); tc.compute_strides();
    ta.buffer = *a_buf; tb.buffer = *b_buf; tc.buffer = *c_buf;

    REQUIRE(ops::mul(*backend, tc, ta, tb));
    REQUIRE(backend->synchronize());

    std::vector<float> result(n);
    REQUIRE(backend->download(**c_buf, result.data(), n * sizeof(float)));

    for (size_t i = 0; i < n; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-5f));
}

TEST_CASE("CUDA silu", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t n = 256;
    std::vector<float> x(n), expected(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = float(i) * 0.1f - 12.8f;
        expected[i] = x[i] / (1.0f + std::exp(-x[i]));
    }

    auto x_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(n * sizeof(float), true);
    REQUIRE(x_buf);

    REQUIRE(backend->upload(**x_buf, x.data(), n * sizeof(float)));

    Tensor tx, ty;
    tx.type = ty.type = TensorType::F32;
    tx.ne = ty.ne = {int64_t(n), 1, 1, 1};
    tx.compute_strides(); ty.compute_strides();
    tx.buffer = *x_buf; ty.buffer = *y_buf;

    REQUIRE(ops::silu(*backend, ty, tx));
    REQUIRE(backend->synchronize());

    std::vector<float> result(n);
    REQUIRE(backend->download(**y_buf, result.data(), n * sizeof(float)));

    for (size_t i = 0; i < n; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-4f));
}

TEST_CASE("CUDA softmax", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t n = 64;
    std::vector<float> x(n), expected(n);
    for (size_t i = 0; i < n; ++i)
        x[i] = float(i) * 0.1f;

    float max_val = *std::max_element(x.begin(), x.end());
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += std::exp(x[i] - max_val);
    for (size_t i = 0; i < n; ++i) expected[i] = std::exp(x[i] - max_val) / sum;

    auto x_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(n * sizeof(float), true);
    REQUIRE(x_buf);

    REQUIRE(backend->upload(**x_buf, x.data(), n * sizeof(float)));

    Tensor tx, ty;
    tx.type = ty.type = TensorType::F32;
    tx.ne = ty.ne = {int64_t(n), 1, 1, 1};
    tx.compute_strides(); ty.compute_strides();
    tx.buffer = *x_buf; ty.buffer = *y_buf;

    REQUIRE(ops::softmax(*backend, ty, tx));
    REQUIRE(backend->synchronize());

    std::vector<float> result(n);
    REQUIRE(backend->download(**y_buf, result.data(), n * sizeof(float)));

    for (size_t i = 0; i < n; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-4f));
}

TEST_CASE("CUDA rms_norm", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t n = 256;
    constexpr float eps = 1e-5f;
    std::vector<float> x(n), w(n), expected(n);

    float sum_sq = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = float(i) * 0.01f - 1.28f;
        w[i] = 1.0f + float(i) * 0.001f;
        sum_sq += x[i] * x[i];
    }
    float rms = 1.0f / std::sqrt(sum_sq / float(n) + eps);
    for (size_t i = 0; i < n; ++i)
        expected[i] = x[i] * rms * w[i];

    auto x_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto w_buf = backend->alloc_buffer(n * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(n * sizeof(float), true);
    REQUIRE(x_buf);

    REQUIRE(backend->upload(**x_buf, x.data(), n * sizeof(float)));
    REQUIRE(backend->upload(**w_buf, w.data(), n * sizeof(float)));

    Tensor tx, tw, ty;
    tx.type = tw.type = ty.type = TensorType::F32;
    tx.ne = tw.ne = ty.ne = {int64_t(n), 1, 1, 1};
    tx.compute_strides(); tw.compute_strides(); ty.compute_strides();
    tx.buffer = *x_buf; tw.buffer = *w_buf; ty.buffer = *y_buf;

    REQUIRE(ops::rms_norm(*backend, ty, tx, tw, eps));
    REQUIRE(backend->synchronize());

    std::vector<float> result(n);
    REQUIRE(backend->download(**y_buf, result.data(), n * sizeof(float)));

    for (size_t i = 0; i < n; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-4f));
}

TEST_CASE("CUDA mat_vec", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t rows = 64, cols = 128;
    std::vector<float> A(rows * cols), x(cols), expected(rows, 0.0f);

    for (size_t i = 0; i < rows * cols; ++i) A[i] = float(i % 10) * 0.1f;
    for (size_t i = 0; i < cols; ++i) x[i] = float(i) * 0.01f;

    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            expected[r] += A[r * cols + c] * x[c];

    auto A_buf = backend->alloc_buffer(rows * cols * sizeof(float), true);
    auto x_buf = backend->alloc_buffer(cols * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(rows * sizeof(float), true);
    REQUIRE(A_buf);

    REQUIRE(backend->upload(**A_buf, A.data(), rows * cols * sizeof(float)));
    REQUIRE(backend->upload(**x_buf, x.data(), cols * sizeof(float)));

    Tensor tA, tx, ty;
    tA.type = tx.type = ty.type = TensorType::F32;
    tA.ne = {int64_t(cols), int64_t(rows), 1, 1};
    tx.ne = {int64_t(cols), 1, 1, 1};
    ty.ne = {int64_t(rows), 1, 1, 1};
    tA.compute_strides(); tx.compute_strides(); ty.compute_strides();
    tA.buffer = *A_buf; tx.buffer = *x_buf; ty.buffer = *y_buf;

    REQUIRE(ops::mat_vec(*backend, ty, tA, tx));
    REQUIRE(backend->synchronize());

    std::vector<float> result(rows);
    REQUIRE(backend->download(**y_buf, result.data(), rows * sizeof(float)));

    for (size_t i = 0; i < rows; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-3f));
}

TEST_CASE("CUDA rope", "[cuda]") {
    auto backend = CudaBackend::create(0);
    REQUIRE(backend);

    constexpr size_t dim = 64;
    constexpr int head_dim = 64;
    constexpr int pos = 5;
    constexpr float theta = 10000.0f;

    std::vector<float> x(dim), expected(dim);
    for (size_t i = 0; i < dim; ++i) x[i] = float(i) * 0.1f;

    for (size_t pair = 0; pair < dim / 2; ++pair) {
        size_t k = pair % (head_dim / 2);
        float freq = std::pow(theta, -float(2 * k) / float(head_dim));
        float angle = float(pos) * freq;
        float cos_t = std::cos(angle);
        float sin_t = std::sin(angle);
        size_t idx = pair * 2;
        expected[idx]     = x[idx] * cos_t - x[idx + 1] * sin_t;
        expected[idx + 1] = x[idx] * sin_t + x[idx + 1] * cos_t;
    }

    auto x_buf = backend->alloc_buffer(dim * sizeof(float), true);
    auto y_buf = backend->alloc_buffer(dim * sizeof(float), true);
    REQUIRE(x_buf);

    REQUIRE(backend->upload(**x_buf, x.data(), dim * sizeof(float)));

    Tensor tx, ty;
    tx.type = ty.type = TensorType::F32;
    tx.ne = ty.ne = {int64_t(dim), 1, 1, 1};
    tx.compute_strides(); ty.compute_strides();
    tx.buffer = *x_buf; ty.buffer = *y_buf;

    REQUIRE(ops::rope(*backend, ty, tx, pos, head_dim, theta));
    REQUIRE(backend->synchronize());

    std::vector<float> result(dim);
    REQUIRE(backend->download(**y_buf, result.data(), dim * sizeof(float)));

    for (size_t i = 0; i < dim; ++i)
        REQUIRE_THAT(result[i], WithinRel(expected[i], 1e-4f));
}
