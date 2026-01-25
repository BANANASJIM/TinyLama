#pragma once

#include "device.hpp"
#include <span>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace gpu {

struct VulkanDevice {
    struct Buffer {
        vk::Buffer handle;
        vk::DeviceMemory memory;
        size_t size = 0;
        void* mapped = nullptr;
    };

    struct Shader {
        vk::ShaderModule module;
    };

    struct PipelineLayout {
        vk::DescriptorSetLayout desc_layout;
        vk::PipelineLayout layout;
    };

    struct Pipeline {
        vk::Pipeline handle;
    };

    struct DescriptorPool {
        vk::DescriptorPool pool;
    };

    struct DescriptorSet {
        vk::DescriptorSet set;
    };

    static auto enumerate() -> std::vector<DeviceInfo>;
    static auto create(uint32_t idx = 0) -> Result<VulkanDevice>;

    auto alloc(size_t size, MemoryType type) -> Result<Buffer>;
    void free(Buffer& buf);

    auto upload(Buffer& dst, std::span<const std::byte> src) -> Result<void>;
    auto download(const Buffer& src, size_t size) -> Result<std::vector<std::byte>>;

    auto load_shader(std::span<const std::byte> spirv) -> Result<Shader>;
    void unload_shader(Shader& s);

    auto create_layout(uint32_t binding_count) -> Result<PipelineLayout>;
    void destroy_layout(PipelineLayout& l);

    auto create_pipeline(const Shader& s, const PipelineLayout& l) -> Result<Pipeline>;
    void destroy_pipeline(Pipeline& p);

    auto create_desc_pool(const PipelineLayout& l, uint32_t max_sets) -> Result<DescriptorPool>;
    void destroy_desc_pool(DescriptorPool& p);
    auto alloc_desc_set(DescriptorPool& pool, const PipelineLayout& l) -> Result<DescriptorSet>;
    void update_desc_set(DescriptorSet& ds, std::span<Buffer*> buffers);

    auto dispatch(Pipeline& p, const PipelineLayout& l, DescriptorSet& ds,
                  uint32_t gx, uint32_t gy, uint32_t gz) -> Result<void>;
    auto sync() -> Result<void>;

    ~VulkanDevice();
    VulkanDevice(VulkanDevice&&) noexcept;
    VulkanDevice& operator=(VulkanDevice&&) noexcept;
    VulkanDevice(const VulkanDevice&) = delete;
    VulkanDevice& operator=(const VulkanDevice&) = delete;

private:
    VulkanDevice() = default;

    vk::Instance m_instance;
    vk::PhysicalDevice m_phys_device;
    vk::Device m_device;
    vk::Queue m_queue;
    vk::CommandPool m_cmd_pool;
    vk::CommandBuffer m_cmd_buf;
    uint32_t m_queue_family = 0;

    auto find_memory_type(uint32_t filter, vk::MemoryPropertyFlags props) -> Result<uint32_t>;
};

} // namespace gpu
