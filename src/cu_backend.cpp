#include "cu_backend.hpp"
#include <cstring>
#include <fstream>
#include <print>

namespace tl {

BufferType* CudaBuffer::type() const { return m_type; }

Result<Buffer*> CudaBufferType::alloc(size_t size) {
    auto buf = backend->alloc_buffer(size, is_device);
    if (!buf) return std::unexpected(buf.error());
    return *buf;
}

void CudaBufferType::free(Buffer* buf) {
    backend->free_buffer(static_cast<CudaBuffer*>(buf));
}

bool CudaBufferType::supports_backend(Backend* b) const {
    return b == static_cast<Backend*>(backend);
}

static std::vector<char> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto size = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<char> data(size);
    f.read(data.data(), std::streamsize(size));
    return data;
}

Result<CudaBackend> CudaBackend::create(uint32_t idx) {
    CudaBackend dev;

    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(res, &msg);
        return err(std::string("cuInit failed: ") + (msg ? msg : "unknown"));
    }

    int device_count = 0;
    res = cuDeviceGetCount(&device_count);
    if (res != CUDA_SUCCESS || idx >= static_cast<uint32_t>(device_count))
        return err("Device index out of range");

    res = cuDeviceGet(&dev.m_device, static_cast<int>(idx));
    if (res != CUDA_SUCCESS)
        return err("cuDeviceGet failed");

    CUctxCreateParams ctx_params = {};
    res = cuCtxCreate(&dev.m_context, &ctx_params, 0, dev.m_device);
    if (res != CUDA_SUCCESS)
        return err("cuCtxCreate failed");

    dev.m_host_buffer_type.backend = &dev;
    dev.m_host_buffer_type.is_device = false;
    dev.m_device_buffer_type.backend = &dev;
    dev.m_device_buffer_type.is_device = true;

    dev.init_modules();
    return dev;
}

CudaBackend::~CudaBackend() {
    if (m_context) {
        for (auto& [op, mod] : m_modules)
            if (mod) cuModuleUnload(mod);
        cuCtxDestroy(m_context);
    }
}

CudaBackend::CudaBackend(CudaBackend&& o) noexcept
    : m_device(o.m_device), m_context(o.m_context)
    , m_modules(std::move(o.m_modules)), m_functions(std::move(o.m_functions)) {
    o.m_context = nullptr;
    m_host_buffer_type.backend = this;
    m_device_buffer_type.backend = this;
    m_device_buffer_type.is_device = true;
}

CudaBackend& CudaBackend::operator=(CudaBackend&& o) noexcept {
    if (this != &o) { this->~CudaBackend(); new (this) CudaBackend(std::move(o)); }
    return *this;
}

Result<CudaBuffer*> CudaBackend::alloc_buffer(size_t size, bool device_local) {
    if (size == 0) return err("Cannot allocate zero-size buffer");

    auto* buf = new CudaBuffer();
    buf->m_size = size;
    buf->is_device = device_local;
    buf->m_type = device_local ? &m_device_buffer_type : &m_host_buffer_type;

    CUresult res;
    if (device_local) {
        res = cuMemAlloc(&buf->ptr, size);
    } else {
        res = cuMemAllocHost(&buf->host_ptr, size);
        buf->ptr = reinterpret_cast<CUdeviceptr>(buf->host_ptr);
    }

    if (res != CUDA_SUCCESS) {
        delete buf;
        return err("CUDA memory allocation failed");
    }

    return buf;
}

void CudaBackend::free_buffer(CudaBuffer* buf) {
    if (!buf) return;
    if (buf->is_device) {
        cuMemFree(buf->ptr);
    } else {
        cuMemFreeHost(buf->host_ptr);
    }
    delete buf;
}

Result<void> CudaBackend::upload(CudaBuffer& dst, const void* src, size_t size) {
    if (size > dst.m_size)
        return err("Upload size exceeds buffer");

    if (!dst.is_device) {
        std::memcpy(dst.host_ptr, src, size);
        return {};
    }

    CUresult res = cuMemcpyHtoD(dst.ptr, src, size);
    if (res != CUDA_SUCCESS)
        return err("cuMemcpyHtoD failed");
    return {};
}

Result<void> CudaBackend::download(const CudaBuffer& src, void* dst, size_t size, size_t src_offset) {
    if (src_offset + size > src.m_size) size = src.m_size - src_offset;

    if (!src.is_device) {
        std::memcpy(dst, static_cast<const char*>(src.host_ptr) + src_offset, size);
        return {};
    }

    CUresult res = cuMemcpyDtoH(dst, src.ptr + src_offset, size);
    if (res != CUDA_SUCCESS)
        return err("cuMemcpyDtoH failed");
    return {};
}

Result<void> CudaBackend::tensor_set(Tensor& t, const void* data, size_t offset, size_t size) {
    if (!t.buffer) return err("Tensor has no buffer");
    auto* buf = static_cast<CudaBuffer*>(t.buffer);
    return upload(*buf, static_cast<const char*>(data) + offset, size);
}

Result<void> CudaBackend::tensor_get(const Tensor& t, void* data, size_t offset, size_t size) {
    if (!t.buffer) return err("Tensor has no buffer");
    auto* buf = static_cast<CudaBuffer*>(t.buffer);
    return download(*buf, data, size, t.offset + offset);
}

Result<void> CudaBackend::tensor_copy(const Tensor& src, Tensor& dst) {
    if (!src.buffer || !dst.buffer) return err("Tensor has no buffer");

    auto* src_buf = static_cast<CudaBuffer*>(src.buffer);
    auto* dst_buf = static_cast<CudaBuffer*>(dst.buffer);

    CUresult res = cuMemcpyDtoD(dst_buf->ptr + dst.offset, src_buf->ptr + src.offset, src.nbytes());
    if (res != CUDA_SUCCESS)
        return err("cuMemcpyDtoD failed");
    return {};
}

Result<void> CudaBackend::synchronize() {
    CUresult res = cuCtxSynchronize();
    if (res != CUDA_SUCCESS)
        return err("cuCtxSynchronize failed");
    return {};
}

bool CudaBackend::supports_op(Op op) const {
    return m_functions.contains(op);
}

void CudaBackend::init_modules() {
    struct PtxDef { Op op; const char* path; const char* func; };
    PtxDef ptx_files[] = {
        {Op::Add, "shaders/add.ptx", "kernel_add"},
        {Op::Mul, "shaders/mul.ptx", "kernel_mul"},
        {Op::Silu, "shaders/silu.ptx", "kernel_silu"},
        {Op::RmsNorm, "shaders/rms_norm.ptx", "kernel_rms_norm"},
        {Op::Softmax, "shaders/softmax.ptx", "kernel_softmax"},
        {Op::TempSoftmax, "shaders/temp_softmax.ptx", "kernel_temp_softmax"},
        {Op::MatVec, "shaders/mat_vec.ptx", "kernel_mat_vec"},
        {Op::MatVecQ4_0, "shaders/mat_vec_q4_0.ptx", "kernel_mat_vec_q4_0"},
        {Op::MatVecQ6_K, "shaders/mat_vec_q6_k.ptx", "kernel_mat_vec_q6_k"},
        {Op::Rope, "shaders/rope.ptx", "kernel_rope"},
        {Op::DequantQ4_0, "shaders/dequant_q4_0.ptx", "kernel_dequant_q4_0"},
        {Op::GetRows, "shaders/get_rows.ptx", "kernel_get_rows"},
        {Op::CopyRow, "shaders/copy_row.ptx", "kernel_copy_row"},
        {Op::AttnScore, "shaders/attn_score.ptx", "kernel_attn_score"},
        {Op::AttnOutput, "shaders/attn_output.ptx", "kernel_attn_output"},
        {Op::Argmax, "shaders/argmax.ptx", "kernel_argmax"},
    };

    for (auto& def : ptx_files) {
        auto ptx = read_file(def.path);
        if (ptx.empty()) continue;

        CUmodule mod = nullptr;
        CUresult res = cuModuleLoadData(&mod, ptx.data());
        if (res != CUDA_SUCCESS) continue;

        CUfunction func = nullptr;
        res = cuModuleGetFunction(&func, mod, def.func);
        if (res != CUDA_SUCCESS) {
            cuModuleUnload(mod);
            continue;
        }

        m_modules[def.op] = mod;
        m_functions[def.op] = func;
    }

    std::println("CUDA backend: loaded {} ops", m_functions.size());
}

Result<void> CudaBackend::dispatch(Op op, std::span<Buffer*> buffers,
                                   uint32_t gx, uint32_t gy, uint32_t gz,
                                   const void* push_data, size_t push_size) {
    auto fit = m_functions.find(op);
    if (fit == m_functions.end())
        return err("Op not supported by CUDA backend");

    // Collect buffer pointers as float* for kernel args
    std::vector<void*> ptrs;
    ptrs.reserve(buffers.size());
    for (auto* buf : buffers) {
        auto* cuda_buf = static_cast<CudaBuffer*>(buf);
        ptrs.push_back(reinterpret_cast<void*>(cuda_buf->ptr));
    }

    // Build kernel arguments: buffer pointers followed by push constants
    std::vector<void*> args;
    args.reserve(buffers.size() + 8);
    for (auto& ptr : ptrs)
        args.push_back(&ptr);

    // Add push constants as individual arguments based on Op type
    // Each push constant field becomes a separate kernel argument
    std::vector<uint32_t> push_u32;
    std::vector<float> push_f32;
    if (push_data && push_size > 0) {
        size_t n_u32 = push_size / sizeof(uint32_t);
        auto* data = static_cast<const uint32_t*>(push_data);
        for (size_t i = 0; i < n_u32; ++i) {
            push_u32.push_back(data[i]);
        }
        for (auto& v : push_u32)
            args.push_back(&v);
    }

    // Select block size based on op
    uint32_t block_size = 64;
    switch (op) {
        case Op::RmsNorm:
        case Op::Softmax:
        case Op::TempSoftmax:
        case Op::MatVec:
        case Op::MatVecQ4_0:
        case Op::DequantQ4_0:
        case Op::Argmax:
            block_size = 256;
            break;
        default:
            block_size = 64;
    }

    CUresult res = cuLaunchKernel(
        fit->second,
        gx, gy, gz,
        block_size, 1, 1,
        0, nullptr,
        args.data(), nullptr
    );

    if (res != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(res, &msg);
        return err(std::string("cuLaunchKernel failed: ") + (msg ? msg : "unknown"));
    }

    return {};
}

} // namespace tl
