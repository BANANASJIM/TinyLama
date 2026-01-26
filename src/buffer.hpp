#pragma once

#include <cstddef>
#include <expected>
#include <string>

namespace tl {

template <typename T>
using Result = std::expected<T, std::string>;

inline auto err(std::string msg) { return std::unexpected(std::move(msg)); }

struct Backend;

struct BufferType {
    virtual ~BufferType() = default;
    virtual const char* name() const = 0;
    virtual size_t alignment() const = 0;
    virtual Result<struct Buffer*> alloc(size_t size) = 0;
    virtual void free(struct Buffer* buf) = 0;
    virtual bool supports_backend(Backend* backend) const = 0;
};

struct Buffer {
    virtual ~Buffer() = default;
    virtual size_t size() const = 0;
    virtual void* data() = 0;  // nullptr for device-only buffers
    virtual BufferType* type() const = 0;
};

} // namespace tl
