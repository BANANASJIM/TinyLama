#pragma once

#include "backend.hpp"
#include <cuda.h>
#include <span>
#include <unordered_map>
#include <vector>

namespace tl {

struct CudaBuffer : Buffer {
    CUdeviceptr ptr = 0;
    size_t m_size = 0;
    void* host_ptr = nullptr;
    struct CudaBufferType* m_type = nullptr;
    bool is_device = true;

    size_t size() const override { return m_size; }
    void* data() override { return host_ptr; }
    BufferType* type() const override;
};

struct CudaBackend;

struct CudaBufferType : BufferType {
    CudaBackend* backend = nullptr;
    bool is_device = false;

    const char* name() const override { return is_device ? "cuda_device" : "cuda_host"; }
    size_t alignment() const override { return 256; }
    Result<Buffer*> alloc(size_t size) override;
    void free(Buffer* buf) override;
    bool supports_backend(Backend* b) const override;
};

struct CudaBackend : Backend {
    static Result<CudaBackend> create(uint32_t device_idx = 0);

    const char* name() const override { return "cuda"; }
    BufferType* host_buffer_type() override { return &m_host_buffer_type; }
    BufferType* device_buffer_type() override { return &m_device_buffer_type; }

    Result<void> tensor_set(Tensor& t, const void* data, size_t offset, size_t size) override;
    Result<void> tensor_get(const Tensor& t, void* data, size_t offset, size_t size) override;
    Result<void> tensor_copy(const Tensor& src, Tensor& dst) override;
    Result<void> synchronize() override;
    bool supports_op(Op op) const override;

    Result<void> dispatch(Op op, std::span<Buffer*> buffers,
                          uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                          const void* push_data = nullptr, size_t push_size = 0) override;

    ~CudaBackend();
    CudaBackend(CudaBackend&&) noexcept;
    CudaBackend& operator=(CudaBackend&&) noexcept;
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    Result<CudaBuffer*> alloc_buffer(size_t size, bool device_local);
    void free_buffer(CudaBuffer* buf);
    Result<void> upload(CudaBuffer& dst, const void* src, size_t size);
    Result<void> download(const CudaBuffer& src, void* dst, size_t size, size_t src_offset = 0);

private:
    CudaBackend() = default;
    void init_modules();

    CUdevice m_device = 0;
    CUcontext m_context = nullptr;

    CudaBufferType m_host_buffer_type;
    CudaBufferType m_device_buffer_type;

    std::unordered_map<Op, CUmodule> m_modules;
    std::unordered_map<Op, CUfunction> m_functions;
};

} // namespace tl
