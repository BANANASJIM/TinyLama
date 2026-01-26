#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace tl {

enum class TensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    BF16 = 30,
};

constexpr size_t type_size(TensorType t) {
    switch (t) {
    case TensorType::F32:  return 4;
    case TensorType::F16:  return 2;
    case TensorType::BF16: return 2;
    case TensorType::Q4_0: return 18;   // block of 32: 2 bytes scale + 16 bytes quants
    case TensorType::Q4_1: return 20;
    case TensorType::Q5_0: return 22;
    case TensorType::Q5_1: return 24;
    case TensorType::Q8_0: return 34;   // block of 32: 2 bytes scale + 32 bytes quants
    case TensorType::Q8_1: return 36;
    case TensorType::Q2_K: return 84;   // block of 256
    case TensorType::Q3_K: return 110;
    case TensorType::Q4_K: return 144;
    case TensorType::Q5_K: return 176;
    case TensorType::Q6_K: return 210;  // block of 256
    default:               return 0;
    }
}

constexpr size_t block_size(TensorType t) {
    switch (t) {
    case TensorType::F32:
    case TensorType::F16:
    case TensorType::BF16: return 1;
    case TensorType::Q4_0:
    case TensorType::Q4_1:
    case TensorType::Q5_0:
    case TensorType::Q5_1:
    case TensorType::Q8_0:
    case TensorType::Q8_1: return 32;
    case TensorType::Q2_K:
    case TensorType::Q3_K:
    case TensorType::Q4_K:
    case TensorType::Q5_K:
    case TensorType::Q6_K: return 256;
    default:               return 1;
    }
}

constexpr const char* type_name(TensorType t) {
    switch (t) {
    case TensorType::F32:  return "F32";
    case TensorType::F16:  return "F16";
    case TensorType::BF16: return "BF16";
    case TensorType::Q4_0: return "Q4_0";
    case TensorType::Q4_1: return "Q4_1";
    case TensorType::Q5_0: return "Q5_0";
    case TensorType::Q5_1: return "Q5_1";
    case TensorType::Q8_0: return "Q8_0";
    case TensorType::Q8_1: return "Q8_1";
    case TensorType::Q2_K: return "Q2_K";
    case TensorType::Q3_K: return "Q3_K";
    case TensorType::Q4_K: return "Q4_K";
    case TensorType::Q5_K: return "Q5_K";
    case TensorType::Q6_K: return "Q6_K";
    default:               return "unknown";
    }
}

struct Buffer;

struct Tensor {
    TensorType type = TensorType::F32;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};  // dimensions
    std::array<size_t, 4> nb = {0, 0, 0, 0};   // strides (bytes)
    Buffer* buffer = nullptr;
    size_t offset = 0;
    std::string name;

    size_t nelements() const {
        return size_t(ne[0]) * size_t(ne[1]) * size_t(ne[2]) * size_t(ne[3]);
    }

    size_t nbytes() const {
        auto bs = block_size(type);
        auto ts = type_size(type);
        return (nelements() / bs) * ts;
    }

    void compute_strides() {
        auto ts = type_size(type);
        auto bs = block_size(type);
        nb[0] = ts / bs;
        nb[1] = nb[0] * size_t(ne[0]);
        nb[2] = nb[1] * size_t(ne[1]);
        nb[3] = nb[2] * size_t(ne[2]);
    }
};

} // namespace tl
