#pragma once

#include <expected>
#include <string>

namespace gpu {

template <typename T>
using Result = std::expected<T, std::string>;

inline auto err(std::string msg) { return std::unexpected(std::move(msg)); }

enum class MemoryType { Device, Staging };

enum class Backend { Vulkan, CUDA };

struct DeviceInfo {
    Backend backend;
    std::string name;
    size_t totalMemory;
    size_t computeUnits;
    size_t maxThreadsPerUnit;
};

} // namespace gpu
