#include "vk_backend.hpp"
#include <cstring>
#include <fstream>
#include <print>

namespace tl {

BufferType* VulkanBuffer::type() const { return m_type; }

Result<Buffer*> VulkanBufferType::alloc(size_t size) {
    auto buf = backend->alloc_buffer(size, is_device);
    if (!buf) return std::unexpected(buf.error());
    return *buf;
}

void VulkanBufferType::free(Buffer* buf) {
    backend->free_buffer(static_cast<VulkanBuffer*>(buf));
}

bool VulkanBufferType::supports_backend(Backend* b) const {
    return b == static_cast<Backend*>(backend);
}

static std::vector<std::byte> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto size = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<std::byte> data(size);
    f.read(reinterpret_cast<char*>(data.data()), std::streamsize(size));
    return data;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        std::println(stderr, "[Vulkan] {}", data->pMessage);
    return VK_FALSE;
}

Result<VulkanBackend> VulkanBackend::create(uint32_t idx) {
    VulkanBackend dev;

    vk::ApplicationInfo app_info("TinyLama", 1, "TinyLama", 1, VK_API_VERSION_1_3);

#ifdef NDEBUG
    vk::InstanceCreateInfo inst_info({}, &app_info);
#else
    const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
    const char* exts[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
    vk::InstanceCreateInfo inst_info({}, &app_info, 1, layers, 1, exts);
#endif

    try {
        dev.m_instance = vk::createInstance(inst_info);
    } catch (const vk::SystemError& e) {
        return err(std::string("Instance: ") + e.what());
    }

#ifndef NDEBUG
    auto create_debug = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        dev.m_instance.getProcAddr("vkCreateDebugUtilsMessengerEXT"));
    if (create_debug) {
        VkDebugUtilsMessengerCreateInfoEXT dbg_info{};
        dbg_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dbg_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                   VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbg_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        dbg_info.pfnUserCallback = debug_callback;
        create_debug(dev.m_instance, &dbg_info, nullptr, &dev.m_debug_messenger);
    }
#endif

    auto devices = dev.m_instance.enumeratePhysicalDevices();
    if (idx >= devices.size())
        return err("Device index out of range");
    dev.m_phys_device = devices[idx];

    auto queues = dev.m_phys_device.getQueueFamilyProperties();
    for (uint32_t i = 0; i < queues.size(); ++i) {
        if (queues[i].queueFlags & vk::QueueFlagBits::eCompute) {
            dev.m_queue_family = i;
            break;
        }
    }

    float priority = 1.0f;
    vk::DeviceQueueCreateInfo queue_info({}, dev.m_queue_family, 1, &priority);
    vk::DeviceCreateInfo dev_info({}, queue_info);
    try {
        dev.m_device = dev.m_phys_device.createDevice(dev_info);
    } catch (const vk::SystemError& e) {
        return err(std::string("Device: ") + e.what());
    }

    dev.m_queue = dev.m_device.getQueue(dev.m_queue_family, 0);

    vk::CommandPoolCreateInfo pool_info(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, dev.m_queue_family);
    dev.m_cmd_pool = dev.m_device.createCommandPool(pool_info);

    vk::CommandBufferAllocateInfo alloc_info(dev.m_cmd_pool, vk::CommandBufferLevel::ePrimary, 1);
    dev.m_cmd_buf = dev.m_device.allocateCommandBuffers(alloc_info)[0];

    dev.m_host_buffer_type.backend = &dev;
    dev.m_host_buffer_type.is_device = false;
    dev.m_device_buffer_type.backend = &dev;
    dev.m_device_buffer_type.is_device = true;

    dev.init_pipelines();
    dev.m_fence = dev.m_device.createFence({});
    return dev;
}

VulkanBackend::~VulkanBackend() {
    if (m_device) {
        m_device.waitIdle();
        for (auto& [op, p] : m_pipelines)
            if (p.handle) m_device.destroyPipeline(p.handle);
        for (auto& [op, l] : m_layouts) {
            if (l.layout) m_device.destroyPipelineLayout(l.layout);
            if (l.desc_layout) m_device.destroyDescriptorSetLayout(l.desc_layout);
        }
        if (m_desc_pool.pool) m_device.destroyDescriptorPool(m_desc_pool.pool);
        if (m_fence) m_device.destroyFence(m_fence);
        if (m_cmd_pool) m_device.destroyCommandPool(m_cmd_pool);
        m_device.destroy();
    }
    if (m_debug_messenger) {
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            m_instance.getProcAddr("vkDestroyDebugUtilsMessengerEXT"));
        if (destroy) destroy(m_instance, m_debug_messenger, nullptr);
    }
    if (m_instance) m_instance.destroy();
}

VulkanBackend::VulkanBackend(VulkanBackend&& o) noexcept
    : m_instance(o.m_instance), m_debug_messenger(o.m_debug_messenger)
    , m_phys_device(o.m_phys_device), m_device(o.m_device)
    , m_queue(o.m_queue), m_cmd_pool(o.m_cmd_pool), m_cmd_buf(o.m_cmd_buf)
    , m_queue_family(o.m_queue_family), m_pipelines(std::move(o.m_pipelines))
    , m_layouts(std::move(o.m_layouts)), m_desc_pool(o.m_desc_pool)
    , m_fence(o.m_fence), m_recording(o.m_recording), m_pending_ds(std::move(o.m_pending_ds)) {
    o.m_instance = nullptr;
    o.m_debug_messenger = VK_NULL_HANDLE;
    o.m_device = nullptr;
    o.m_desc_pool = {};
    o.m_fence = nullptr;
    o.m_recording = false;
    m_host_buffer_type.backend = this;
    m_device_buffer_type.backend = this;
    m_device_buffer_type.is_device = true;
}

VulkanBackend& VulkanBackend::operator=(VulkanBackend&& o) noexcept {
    if (this != &o) { this->~VulkanBackend(); new (this) VulkanBackend(std::move(o)); }
    return *this;
}

Result<uint32_t> VulkanBackend::find_memory_type(uint32_t filter, vk::MemoryPropertyFlags props) {
    auto mem = m_phys_device.getMemoryProperties();
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
        if ((filter & (1 << i)) && (mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return err("No suitable memory type");
}

Result<VulkanBuffer*> VulkanBackend::alloc_buffer(size_t size, bool device_local) {
    if (size == 0) return err("Cannot allocate zero-size buffer");
    auto buf = new VulkanBuffer();
    buf->m_size = size;
    buf->m_type = device_local ? &m_device_buffer_type : &m_host_buffer_type;

    vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer
                               | vk::BufferUsageFlagBits::eTransferSrc
                               | vk::BufferUsageFlagBits::eTransferDst;

    buf->handle = m_device.createBuffer({{}, size, usage});
    auto req = m_device.getBufferMemoryRequirements(buf->handle);

    vk::MemoryPropertyFlags mem_flags = device_local
        ? vk::MemoryPropertyFlagBits::eDeviceLocal
        : vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

    auto mem_type = find_memory_type(req.memoryTypeBits, mem_flags);
    if (!mem_type) {
        m_device.destroyBuffer(buf->handle);
        delete buf;
        return std::unexpected(mem_type.error());
    }

    buf->memory = m_device.allocateMemory({req.size, *mem_type});
    m_device.bindBufferMemory(buf->handle, buf->memory, 0);

    if (!device_local)
        buf->mapped = m_device.mapMemory(buf->memory, 0, size);

    return buf;
}

void VulkanBackend::free_buffer(VulkanBuffer* buf) {
    if (!buf) return;
    if (buf->mapped) m_device.unmapMemory(buf->memory);
    m_device.destroyBuffer(buf->handle);
    m_device.freeMemory(buf->memory);
    delete buf;
}

Result<void> VulkanBackend::upload(VulkanBuffer& dst, const void* src, size_t size) {
    if (size > dst.m_size)
        return err("Upload size exceeds buffer");

    if (dst.mapped) {
        std::memcpy(dst.mapped, src, size);
        return {};
    }

    if (auto r = synchronize(); !r) return r;

    auto staging = alloc_buffer(size, false);
    if (!staging) return std::unexpected(staging.error());

    std::memcpy((*staging)->mapped, src, size);

    m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_cmd_buf.copyBuffer((*staging)->handle, dst.handle, vk::BufferCopy(0, 0, size));
    m_cmd_buf.end();

    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf));
    m_queue.waitIdle();
    m_cmd_buf.reset();

    free_buffer(*staging);
    return {};
}

Result<void> VulkanBackend::download(const VulkanBuffer& src, void* dst, size_t size, size_t src_offset) {
    if (src_offset + size > src.m_size) size = src.m_size - src_offset;

    if (src.mapped) {
        std::memcpy(dst, static_cast<const char*>(src.mapped) + src_offset, size);
        return {};
    }

    if (auto r = synchronize(); !r) return r;

    auto staging = alloc_buffer(size, false);
    if (!staging) return std::unexpected(staging.error());

    m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_cmd_buf.copyBuffer(src.handle, (*staging)->handle, vk::BufferCopy(src_offset, 0, size));
    m_cmd_buf.end();

    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf));
    m_queue.waitIdle();
    m_cmd_buf.reset();

    std::memcpy(dst, (*staging)->mapped, size);
    free_buffer(*staging);
    return {};
}

Result<void> VulkanBackend::tensor_set(Tensor& t, const void* data, size_t offset, size_t size) {
    if (!t.buffer) return err("Tensor has no buffer");
    auto* vbuf = static_cast<VulkanBuffer*>(t.buffer);
    return upload(*vbuf, static_cast<const char*>(data) + offset, size);
}

Result<void> VulkanBackend::tensor_get(const Tensor& t, void* data, size_t offset, size_t size) {
    if (!t.buffer) return err("Tensor has no buffer");
    auto* vbuf = static_cast<VulkanBuffer*>(t.buffer);
    return download(*vbuf, data, size, t.offset + offset);
}

Result<void> VulkanBackend::tensor_copy(const Tensor& src, Tensor& dst) {
    if (!src.buffer || !dst.buffer) return err("Tensor has no buffer");

    if (auto r = synchronize(); !r) return r;

    auto* src_buf = static_cast<VulkanBuffer*>(src.buffer);
    auto* dst_buf = static_cast<VulkanBuffer*>(dst.buffer);

    m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_cmd_buf.copyBuffer(src_buf->handle, dst_buf->handle,
                         vk::BufferCopy(src.offset, dst.offset, src.nbytes()));
    m_cmd_buf.end();

    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf));
    m_queue.waitIdle();
    m_cmd_buf.reset();
    return {};
}

Result<void> VulkanBackend::synchronize() {
    if (!m_recording) return {};

    m_cmd_buf.end();
    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf), m_fence);

    if (m_device.waitForFences(m_fence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess)
        return err("Fence wait failed");

    m_device.resetFences(m_fence);
    m_cmd_buf.reset();

    if (!m_pending_ds.empty()) {
        m_device.freeDescriptorSets(m_desc_pool.pool, m_pending_ds);
        m_pending_ds.clear();
    }

    m_recording = false;
    return {};
}

bool VulkanBackend::supports_op(Op op) const {
    return m_pipelines.contains(op);
}

Result<VulkanBackend::Shader> VulkanBackend::load_shader(std::span<const std::byte> spirv) {
    Shader s{};
    vk::ShaderModuleCreateInfo info({}, spirv.size(),
        reinterpret_cast<const uint32_t*>(spirv.data()));
    try {
        s.module = m_device.createShaderModule(info);
    } catch (const vk::SystemError& e) {
        return err(std::string("Shader: ") + e.what());
    }
    return s;
}

Result<VulkanBackend::PipelineLayout> VulkanBackend::create_layout(uint32_t binding_count, uint32_t push_size) {
    PipelineLayout l{};
    std::vector<vk::DescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t i = 0; i < binding_count; ++i)
        bindings[i] = {i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute};

    l.desc_layout = m_device.createDescriptorSetLayout({{}, bindings});

    if (push_size > 0) {
        vk::PushConstantRange push_range{vk::ShaderStageFlagBits::eCompute, 0, push_size};
        l.layout = m_device.createPipelineLayout({{}, 1, &l.desc_layout, 1, &push_range});
    } else {
        l.layout = m_device.createPipelineLayout({{}, 1, &l.desc_layout, 0, nullptr});
    }
    return l;
}

Result<VulkanBackend::Pipeline> VulkanBackend::create_pipeline(const Shader& s, const PipelineLayout& l) {
    Pipeline p{};
    vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, s.module, "main");
    auto result = m_device.createComputePipeline(nullptr, {{}, stage, l.layout});
    if (result.result != vk::Result::eSuccess)
        return err("Failed to create pipeline");
    p.handle = result.value;
    return p;
}

Result<VulkanBackend::DescriptorSet> VulkanBackend::alloc_desc_set(const PipelineLayout& l) {
    DescriptorSet ds{};
    auto sets = m_device.allocateDescriptorSets({m_desc_pool.pool, l.desc_layout});
    ds.set = sets[0];
    return ds;
}

void VulkanBackend::update_desc_set(DescriptorSet& ds, std::span<VulkanBuffer*> buffers) {
    std::vector<vk::DescriptorBufferInfo> infos;
    std::vector<vk::WriteDescriptorSet> writes;
    for (size_t i = 0; i < buffers.size(); ++i)
        infos.push_back({buffers[i]->handle, 0, buffers[i]->m_size});
    for (size_t i = 0; i < buffers.size(); ++i)
        writes.push_back({ds.set, static_cast<uint32_t>(i), 0,
            vk::DescriptorType::eStorageBuffer, {}, infos[i]});
    m_device.updateDescriptorSets(writes, {});
}

void VulkanBackend::init_pipelines() {
    vk::DescriptorPoolSize pool_size(vk::DescriptorType::eStorageBuffer, 65536);
    m_desc_pool.pool = m_device.createDescriptorPool(
        {vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 16384, pool_size});

    struct ShaderDef { Op op; const char* path; uint32_t bindings; uint32_t push_size; };
    ShaderDef shaders[] = {
        {Op::Add, "shaders/add.spv", 3, 0},
        {Op::Mul, "shaders/mul.spv", 3, 0},
        {Op::MatVec, "shaders/mat_vec.spv", 3, 8},
        {Op::MatVecQ4_0, "shaders/mat_vec_q4_0.spv", 3, 8},
        {Op::MatVecQ6_K, "shaders/mat_vec_q6_k.spv", 3, 8},
        {Op::RmsNorm, "shaders/rms_norm.spv", 3, 8},
        {Op::Rope, "shaders/rope.spv", 2, 16},
        {Op::Silu, "shaders/silu.spv", 2, 0},
        {Op::Softmax, "shaders/softmax.spv", 2, 4},
        {Op::TempSoftmax, "shaders/temp_softmax.spv", 2, 8},
        {Op::DequantQ4_0, "shaders/dequant_q4_0.spv", 2, 4},
        {Op::GetRows, "shaders/get_rows.spv", 2, 8},
        {Op::CopyRow, "shaders/copy_row.spv", 2, 8},
        {Op::AttnScore, "shaders/attn_score.spv", 3, 20},
        {Op::AttnOutput, "shaders/attn_output.spv", 3, 20},
        {Op::Argmax, "shaders/argmax.spv", 2, 4},
    };

    for (auto& def : shaders) {
        auto spirv = read_file(def.path);
        if (spirv.empty()) continue;

        auto shader = load_shader(spirv);
        if (!shader) continue;

        auto layout = create_layout(def.bindings, def.push_size);
        if (!layout) {
            m_device.destroyShaderModule(shader->module);
            continue;
        }

        auto pipeline = create_pipeline(*shader, *layout);
        m_device.destroyShaderModule(shader->module);
        if (!pipeline) {
            m_device.destroyPipelineLayout(layout->layout);
            m_device.destroyDescriptorSetLayout(layout->desc_layout);
            continue;
        }

        m_layouts[def.op] = *layout;
        m_pipelines[def.op] = *pipeline;
    }
}

Result<void> VulkanBackend::dispatch(Op op, std::span<VulkanBuffer*> buffers, uint32_t gx, uint32_t gy, uint32_t gz,
                                     const void* push_data, size_t push_size) {
    auto pit = m_pipelines.find(op);
    auto lit = m_layouts.find(op);
    if (pit == m_pipelines.end() || lit == m_layouts.end())
        return err("Op not supported");

    auto ds = alloc_desc_set(lit->second);
    if (!ds) return std::unexpected(ds.error());

    update_desc_set(*ds, buffers);

    if (!m_recording) {
        m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        m_recording = true;
    }

    m_cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, pit->second.handle);
    m_cmd_buf.bindDescriptorSets(vk::PipelineBindPoint::eCompute, lit->second.layout, 0, ds->set, {});
    if (push_data && push_size > 0)
        m_cmd_buf.pushConstants(lit->second.layout, vk::ShaderStageFlagBits::eCompute, 0, uint32_t(push_size), push_data);
    m_cmd_buf.dispatch(gx, gy, gz);

    vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
    m_cmd_buf.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                               vk::PipelineStageFlagBits::eComputeShader, {}, barrier, {}, {});

    m_pending_ds.push_back(ds->set);
    return {};
}

// Op implementations

Result<void> VulkanBackend::mat_vec(Tensor& out, const Tensor& mat, const Tensor& vec) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* mat_buf = static_cast<VulkanBuffer*>(mat.buffer);
    auto* vec_buf = static_cast<VulkanBuffer*>(vec.buffer);
    std::array<VulkanBuffer*, 3> bufs = {mat_buf, vec_buf, out_buf};

    struct { uint32_t rows, cols; } push = {uint32_t(mat.ne[1]), uint32_t(mat.ne[0])};

    Op op;
    uint32_t gx;
    if (mat.type == TensorType::Q4_0) {
        op = Op::MatVecQ4_0;
        gx = push.rows;  // one workgroup per row
    } else if (mat.type == TensorType::Q6_K) {
        op = Op::MatVecQ6_K;
        gx = push.rows;  // one workgroup per row
    } else {
        op = Op::MatVec;
        gx = (push.rows + 63) / 64;
    }
    return dispatch(op, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::add(Tensor& out, const Tensor& a, const Tensor& b) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* a_buf = static_cast<VulkanBuffer*>(a.buffer);
    auto* b_buf = static_cast<VulkanBuffer*>(b.buffer);
    std::array<VulkanBuffer*, 3> bufs = {a_buf, b_buf, out_buf};

    uint32_t n = uint32_t(a.nelements());
    uint32_t gx = (n + 63) / 64;  // shader uses 64 threads per workgroup
    return dispatch(Op::Add, bufs, gx);
}

Result<void> VulkanBackend::mul(Tensor& out, const Tensor& a, const Tensor& b) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* a_buf = static_cast<VulkanBuffer*>(a.buffer);
    auto* b_buf = static_cast<VulkanBuffer*>(b.buffer);
    std::array<VulkanBuffer*, 3> bufs = {a_buf, b_buf, out_buf};

    uint32_t n = uint32_t(a.nelements());
    uint32_t gx = (n + 63) / 64;
    return dispatch(Op::Mul, bufs, gx);
}

Result<void> VulkanBackend::rms_norm(Tensor& out, const Tensor& x, const Tensor& weight, float eps) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    auto* w_buf = static_cast<VulkanBuffer*>(weight.buffer);
    std::array<VulkanBuffer*, 3> bufs = {x_buf, w_buf, out_buf};

    struct { uint32_t n; float eps; } push = {uint32_t(x.nelements()), eps};
    return dispatch(Op::RmsNorm, bufs, 1, 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::rope(Tensor& out, const Tensor& x, int pos, int head_dim, float theta) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    std::array<VulkanBuffer*, 2> bufs = {x_buf, out_buf};

    struct { uint32_t dim; uint32_t head_dim; uint32_t pos; float theta; } push =
        {uint32_t(x.ne[0]), uint32_t(head_dim), uint32_t(pos), theta};
    uint32_t n_pairs = uint32_t(x.ne[0]) / 2;
    uint32_t gx = (n_pairs + 63) / 64;
    return dispatch(Op::Rope, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::silu(Tensor& out, const Tensor& x) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    std::array<VulkanBuffer*, 2> bufs = {x_buf, out_buf};

    uint32_t n = uint32_t(x.nelements());
    uint32_t gx = (n + 63) / 64;
    return dispatch(Op::Silu, bufs, gx);
}

Result<void> VulkanBackend::softmax(Tensor& out, const Tensor& x) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    std::array<VulkanBuffer*, 2> bufs = {x_buf, out_buf};

    uint32_t n = uint32_t(x.nelements());
    return dispatch(Op::Softmax, bufs, 1, 1, 1, &n, sizeof(n));
}

Result<void> VulkanBackend::temp_softmax(Tensor& out, const Tensor& x, float temperature) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    std::array<VulkanBuffer*, 2> bufs = {x_buf, out_buf};

    struct { uint32_t n; float temperature; } push = {uint32_t(x.nelements()), temperature};
    return dispatch(Op::TempSoftmax, bufs, 1, 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::dequant_q4_0(Tensor& out, const Tensor& x) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    std::array<VulkanBuffer*, 2> bufs = {x_buf, out_buf};

    uint32_t n_blocks = uint32_t(x.nelements() / 32);
    uint32_t gx = (n_blocks + 63) / 64;
    return dispatch(Op::DequantQ4_0, bufs, gx, 1, 1, &n_blocks, sizeof(n_blocks));
}

Result<void> VulkanBackend::get_rows(Tensor& out, const Tensor& embd, int row) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* embd_buf = static_cast<VulkanBuffer*>(embd.buffer);
    std::array<VulkanBuffer*, 2> bufs = {embd_buf, out_buf};

    struct { uint32_t row, dim; } push = {uint32_t(row), uint32_t(out.ne[0])};
    uint32_t gx = (uint32_t(out.ne[0]) + 31) / 32;
    return dispatch(Op::GetRows, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::copy_row(Tensor& dst, const Tensor& src, int pos) {
    auto* dst_buf = static_cast<VulkanBuffer*>(dst.buffer);
    auto* src_buf = static_cast<VulkanBuffer*>(src.buffer);
    std::array<VulkanBuffer*, 2> bufs = {src_buf, dst_buf};

    struct { uint32_t pos, dim; } push = {uint32_t(pos), uint32_t(src.ne[0])};
    uint32_t gx = (uint32_t(src.ne[0]) + 63) / 64;
    return dispatch(Op::CopyRow, bufs, gx, 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::attn_score(Tensor& scores, const Tensor& q, const Tensor& k_cache,
                                       int head, int kv_head, int head_dim, int seq_len) {
    auto* scores_buf = static_cast<VulkanBuffer*>(scores.buffer);
    auto* q_buf = static_cast<VulkanBuffer*>(q.buffer);
    auto* k_buf = static_cast<VulkanBuffer*>(k_cache.buffer);
    std::array<VulkanBuffer*, 3> bufs = {q_buf, k_buf, scores_buf};

    struct { uint32_t head, kv_head, head_dim, seq_len, kv_dim; } push =
        {uint32_t(head), uint32_t(kv_head), uint32_t(head_dim),
         uint32_t(seq_len), uint32_t(k_cache.ne[1])};
    return dispatch(Op::AttnScore, bufs, uint32_t(seq_len), 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::attn_output(Tensor& out, const Tensor& att, const Tensor& v_cache,
                                        int head, int kv_head, int head_dim, int seq_len) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* att_buf = static_cast<VulkanBuffer*>(att.buffer);
    auto* v_buf = static_cast<VulkanBuffer*>(v_cache.buffer);
    std::array<VulkanBuffer*, 3> bufs = {att_buf, v_buf, out_buf};

    struct { uint32_t head, kv_head, head_dim, seq_len, kv_dim; } push =
        {uint32_t(head), uint32_t(kv_head), uint32_t(head_dim),
         uint32_t(seq_len), uint32_t(v_cache.ne[1])};
    return dispatch(Op::AttnOutput, bufs, uint32_t(head_dim), 1, 1, &push, sizeof(push));
}

Result<void> VulkanBackend::argmax(Tensor& out, const Tensor& x) {
    auto* out_buf = static_cast<VulkanBuffer*>(out.buffer);
    auto* x_buf = static_cast<VulkanBuffer*>(x.buffer);
    std::array<VulkanBuffer*, 2> bufs = {x_buf, out_buf};

    uint32_t n = uint32_t(x.nelements());
    return dispatch(Op::Argmax, bufs, 1, 1, 1, &n, sizeof(n));
}

} // namespace tl
