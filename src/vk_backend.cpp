#include "vk_backend.hpp"

namespace gpu {

auto VulkanDevice::enumerate() -> std::vector<DeviceInfo> {
    std::vector<DeviceInfo> result;

    vk::ApplicationInfo app_info("TinyLama", 1, "TinyLama", 1, VK_API_VERSION_1_3);
    vk::InstanceCreateInfo inst_info({}, &app_info);

    vk::Instance instance;
    try {
        instance = vk::createInstance(inst_info);
    } catch (...) {
        return result;
    }

    for (const auto& dev : instance.enumeratePhysicalDevices()) {
        auto props = dev.getProperties();
        auto mem = dev.getMemoryProperties();

        size_t total = 0;
        for (uint32_t i = 0; i < mem.memoryHeapCount; ++i)
            if (mem.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
                total += mem.memoryHeaps[i].size;

        result.push_back({
            .backend = Backend::Vulkan,
            .name = props.deviceName.data(),
            .totalMemory = total,
            .computeUnits = props.limits.maxComputeWorkGroupCount[0],
            .maxThreadsPerUnit = props.limits.maxComputeWorkGroupSize[0],
        });
    }

    instance.destroy();
    return result;
}

auto VulkanDevice::create(uint32_t idx) -> Result<VulkanDevice> {
    VulkanDevice dev;

    // Instance
    vk::ApplicationInfo app_info("TinyLama", 1, "TinyLama", 1, VK_API_VERSION_1_3);
    vk::InstanceCreateInfo inst_info({}, &app_info);
    try {
        dev.m_instance = vk::createInstance(inst_info);
    } catch (const vk::SystemError& e) {
        return err(std::string("Instance: ") + e.what());
    }

    // Physical device
    auto devices = dev.m_instance.enumeratePhysicalDevices();
    if (idx >= devices.size())
        return err("Device index out of range");
    dev.m_phys_device = devices[idx];

    // Queue family
    auto queues = dev.m_phys_device.getQueueFamilyProperties();
    for (uint32_t i = 0; i < queues.size(); ++i) {
        if (queues[i].queueFlags & vk::QueueFlagBits::eCompute) {
            dev.m_queue_family = i;
            break;
        }
    }

    // Logical device
    float priority = 1.0f;
    vk::DeviceQueueCreateInfo queue_info({}, dev.m_queue_family, 1, &priority);
    vk::DeviceCreateInfo dev_info({}, queue_info);
    try {
        dev.m_device = dev.m_phys_device.createDevice(dev_info);
    } catch (const vk::SystemError& e) {
        return err(std::string("Device: ") + e.what());
    }

    dev.m_queue = dev.m_device.getQueue(dev.m_queue_family, 0);

    // Command pool & buffer
    vk::CommandPoolCreateInfo pool_info(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, dev.m_queue_family);
    dev.m_cmd_pool = dev.m_device.createCommandPool(pool_info);

    vk::CommandBufferAllocateInfo alloc_info(dev.m_cmd_pool, vk::CommandBufferLevel::ePrimary, 1);
    dev.m_cmd_buf = dev.m_device.allocateCommandBuffers(alloc_info)[0];

    return dev;
}

VulkanDevice::~VulkanDevice() {
    if (m_device) {
        m_device.waitIdle();
        if (m_cmd_pool) m_device.destroyCommandPool(m_cmd_pool);
        m_device.destroy();
    }
    if (m_instance) m_instance.destroy();
}

VulkanDevice::VulkanDevice(VulkanDevice&& o) noexcept
    : m_instance(o.m_instance), m_phys_device(o.m_phys_device), m_device(o.m_device)
    , m_queue(o.m_queue), m_cmd_pool(o.m_cmd_pool), m_cmd_buf(o.m_cmd_buf)
    , m_queue_family(o.m_queue_family) {
    o.m_instance = nullptr;
    o.m_device = nullptr;
}

VulkanDevice& VulkanDevice::operator=(VulkanDevice&& o) noexcept {
    if (this != &o) { this->~VulkanDevice(); new (this) VulkanDevice(std::move(o)); }
    return *this;
}

auto VulkanDevice::find_memory_type(uint32_t filter, vk::MemoryPropertyFlags props) -> Result<uint32_t> {
    auto mem = m_phys_device.getMemoryProperties();
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
        if ((filter & (1 << i)) && (mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return err("No suitable memory type");
}

auto VulkanDevice::alloc(size_t size, MemoryType type) -> Result<Buffer> {
    Buffer buf{};
    buf.size = size;

    vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer
                               | vk::BufferUsageFlagBits::eTransferSrc
                               | vk::BufferUsageFlagBits::eTransferDst;

    buf.handle = m_device.createBuffer({{}, size, usage});

    auto req = m_device.getBufferMemoryRequirements(buf.handle);

    vk::MemoryPropertyFlags mem_flags = (type == MemoryType::Device)
        ? vk::MemoryPropertyFlagBits::eDeviceLocal
        : vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

    auto mem_type = find_memory_type(req.memoryTypeBits, mem_flags);
    if (!mem_type) {
        m_device.destroyBuffer(buf.handle);
        return std::unexpected(mem_type.error());
    }

    buf.memory = m_device.allocateMemory({req.size, *mem_type});
    m_device.bindBufferMemory(buf.handle, buf.memory, 0);

    if (type == MemoryType::Staging)
        buf.mapped = m_device.mapMemory(buf.memory, 0, size);

    return buf;
}

void VulkanDevice::free(Buffer& buf) {
    if (!buf.handle) return;
    if (buf.mapped) m_device.unmapMemory(buf.memory);
    m_device.destroyBuffer(buf.handle);
    m_device.freeMemory(buf.memory);
    buf = {};
}

auto VulkanDevice::upload(Buffer& dst, std::span<const std::byte> src) -> Result<void> {
    if (src.size() > dst.size)
        return err("Upload size exceeds buffer");

    if (dst.mapped) {
        std::memcpy(dst.mapped, src.data(), src.size());
        return {};
    }

    // Use staging buffer
    auto staging = alloc(src.size(), MemoryType::Staging);
    if (!staging) return std::unexpected(staging.error());

    std::memcpy(staging->mapped, src.data(), src.size());

    m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_cmd_buf.copyBuffer(staging->handle, dst.handle, vk::BufferCopy(0, 0, src.size()));
    m_cmd_buf.end();

    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf));
    m_queue.waitIdle();

    free(*staging);
    return {};
}

auto VulkanDevice::download(const Buffer& src, size_t size) -> Result<std::vector<std::byte>> {
    if (size > src.size) size = src.size;

    std::vector<std::byte> result(size);

    if (src.mapped) {
        std::memcpy(result.data(), src.mapped, size);
        return result;
    }

    // Use staging buffer
    auto staging = alloc(size, MemoryType::Staging);
    if (!staging) return std::unexpected(staging.error());

    m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_cmd_buf.copyBuffer(src.handle, staging->handle, vk::BufferCopy(0, 0, size));
    m_cmd_buf.end();

    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf));
    m_queue.waitIdle();

    std::memcpy(result.data(), staging->mapped, size);
    free(*staging);
    return result;
}

auto VulkanDevice::load_shader(std::span<const std::byte> spirv) -> Result<Shader> {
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

void VulkanDevice::unload_shader(Shader& s) {
    if (s.module) m_device.destroyShaderModule(s.module);
    s = {};
}

auto VulkanDevice::create_layout(uint32_t binding_count) -> Result<PipelineLayout> {
    PipelineLayout l{};
    std::vector<vk::DescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t i = 0; i < binding_count; ++i)
        bindings[i] = {i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute};

    l.desc_layout = m_device.createDescriptorSetLayout({{}, bindings});
    l.layout = m_device.createPipelineLayout({{}, l.desc_layout});
    return l;
}

void VulkanDevice::destroy_layout(PipelineLayout& l) {
    if (l.layout) m_device.destroyPipelineLayout(l.layout);
    if (l.desc_layout) m_device.destroyDescriptorSetLayout(l.desc_layout);
    l = {};
}

auto VulkanDevice::create_pipeline(const Shader& s, const PipelineLayout& l) -> Result<Pipeline> {
    Pipeline p{};
    vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, s.module, "main");
    auto result = m_device.createComputePipeline(nullptr, {{}, stage, l.layout});
    if (result.result != vk::Result::eSuccess)
        return err("Failed to create pipeline");
    p.handle = result.value;
    return p;
}

void VulkanDevice::destroy_pipeline(Pipeline& p) {
    if (p.handle) m_device.destroyPipeline(p.handle);
    p = {};
}

auto VulkanDevice::create_desc_pool(const PipelineLayout& l, uint32_t max_sets) -> Result<DescriptorPool> {
    (void)l;
    DescriptorPool dp{};
    vk::DescriptorPoolSize size(vk::DescriptorType::eStorageBuffer, 8 * max_sets);
    dp.pool = m_device.createDescriptorPool(
        {vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, max_sets, size});
    return dp;
}

void VulkanDevice::destroy_desc_pool(DescriptorPool& p) {
    if (p.pool) m_device.destroyDescriptorPool(p.pool);
    p = {};
}

auto VulkanDevice::alloc_desc_set(DescriptorPool& pool, const PipelineLayout& l) -> Result<DescriptorSet> {
    DescriptorSet ds{};
    auto sets = m_device.allocateDescriptorSets({pool.pool, l.desc_layout});
    ds.set = sets[0];
    return ds;
}

void VulkanDevice::update_desc_set(DescriptorSet& ds, std::span<Buffer*> buffers) {
    std::vector<vk::DescriptorBufferInfo> infos;
    std::vector<vk::WriteDescriptorSet> writes;
    for (size_t i = 0; i < buffers.size(); ++i)
        infos.push_back({buffers[i]->handle, 0, buffers[i]->size});
    for (size_t i = 0; i < buffers.size(); ++i)
        writes.push_back({ds.set, static_cast<uint32_t>(i), 0,
            vk::DescriptorType::eStorageBuffer, {}, infos[i]});
    m_device.updateDescriptorSets(writes, {});
}

auto VulkanDevice::dispatch(Pipeline& p, const PipelineLayout& l, DescriptorSet& ds,
                            uint32_t gx, uint32_t gy, uint32_t gz) -> Result<void> {
    m_cmd_buf.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_cmd_buf.bindPipeline(vk::PipelineBindPoint::eCompute, p.handle);
    m_cmd_buf.bindDescriptorSets(vk::PipelineBindPoint::eCompute, l.layout, 0, ds.set, {});
    m_cmd_buf.dispatch(gx, gy, gz);
    m_cmd_buf.end();
    m_queue.submit(vk::SubmitInfo({}, {}, m_cmd_buf));
    return {};
}

auto VulkanDevice::sync() -> Result<void> {
    m_queue.waitIdle();
    return {};
}

} // namespace gpu
