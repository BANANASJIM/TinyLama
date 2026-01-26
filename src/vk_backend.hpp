#pragma once

#include "backend.hpp"
#include <span>
#include <unordered_map>
#include <vulkan/vulkan.hpp>

namespace tl {

struct VulkanBuffer : Buffer {
    vk::Buffer handle;
    vk::DeviceMemory memory;
    size_t m_size = 0;
    void* mapped = nullptr;
    struct VulkanBufferType* m_type = nullptr;

    size_t size() const override { return m_size; }
    void* data() override { return mapped; }
    BufferType* type() const override;
};

struct VulkanBackend;

struct VulkanBufferType : BufferType {
    VulkanBackend* backend = nullptr;
    bool is_device = false;

    const char* name() const override { return is_device ? "vulkan_device" : "vulkan_host"; }
    size_t alignment() const override { return 256; }
    Result<Buffer*> alloc(size_t size) override;
    void free(Buffer* buf) override;
    bool supports_backend(Backend* b) const override;
};

struct VulkanBackend : Backend {
    struct Shader { vk::ShaderModule module; };
    struct PipelineLayout { vk::DescriptorSetLayout desc_layout; vk::PipelineLayout layout; };
    struct Pipeline { vk::Pipeline handle; };
    struct DescriptorPool { vk::DescriptorPool pool; };
    struct DescriptorSet { vk::DescriptorSet set; };

    static Result<VulkanBackend> create(uint32_t device_idx = 0);

    const char* name() const override { return "vulkan"; }
    BufferType* host_buffer_type() override { return &m_host_buffer_type; }
    BufferType* device_buffer_type() override { return &m_device_buffer_type; }

    Result<void> tensor_set(Tensor& t, const void* data, size_t offset, size_t size) override;
    Result<void> tensor_get(const Tensor& t, void* data, size_t offset, size_t size) override;
    Result<void> tensor_copy(const Tensor& src, Tensor& dst) override;
    Result<void> synchronize() override;
    bool supports_op(Op op) const override;

    Result<void> mat_vec(Tensor& out, const Tensor& mat, const Tensor& vec) override;
    Result<void> add(Tensor& out, const Tensor& a, const Tensor& b) override;
    Result<void> mul(Tensor& out, const Tensor& a, const Tensor& b) override;
    Result<void> rms_norm(Tensor& out, const Tensor& x, const Tensor& weight, float eps) override;
    Result<void> rope(Tensor& out, const Tensor& x, int pos, int head_dim, float theta) override;
    Result<void> silu(Tensor& out, const Tensor& x) override;
    Result<void> softmax(Tensor& out, const Tensor& x) override;
    Result<void> temp_softmax(Tensor& out, const Tensor& x, float temperature) override;
    Result<void> dequant_q4_0(Tensor& out, const Tensor& x) override;

    Result<void> get_rows(Tensor& out, const Tensor& embd, int row) override;
    Result<void> copy_row(Tensor& dst, const Tensor& src, int pos) override;
    Result<void> attn_score(Tensor& scores, const Tensor& q, const Tensor& k_cache,
                            int head, int kv_head, int head_dim, int seq_len) override;
    Result<void> attn_output(Tensor& out, const Tensor& att, const Tensor& v_cache,
                             int head, int kv_head, int head_dim, int seq_len) override;
    Result<void> argmax(Tensor& out, const Tensor& x) override;

    ~VulkanBackend();
    VulkanBackend(VulkanBackend&&) noexcept;
    VulkanBackend& operator=(VulkanBackend&&) noexcept;
    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    Result<VulkanBuffer*> alloc_buffer(size_t size, bool device_local);
    void free_buffer(VulkanBuffer* buf);
    Result<void> upload(VulkanBuffer& dst, const void* src, size_t size);
    Result<void> download(const VulkanBuffer& src, void* dst, size_t size, size_t src_offset = 0);

private:
    VulkanBackend() = default;
    void init_pipelines();

    vk::Instance m_instance;
    VkDebugUtilsMessengerEXT m_debug_messenger = VK_NULL_HANDLE;
    vk::PhysicalDevice m_phys_device;
    vk::Device m_device;
    vk::Queue m_queue;
    vk::CommandPool m_cmd_pool;
    vk::CommandBuffer m_cmd_buf;
    uint32_t m_queue_family = 0;

    VulkanBufferType m_host_buffer_type;
    VulkanBufferType m_device_buffer_type;

    std::unordered_map<Op, Pipeline> m_pipelines;
    std::unordered_map<Op, PipelineLayout> m_layouts;
    DescriptorPool m_desc_pool{};

    vk::Fence m_fence;
    bool m_recording = false;
    std::vector<vk::DescriptorSet> m_pending_ds;

    Result<uint32_t> find_memory_type(uint32_t filter, vk::MemoryPropertyFlags props);
    Result<Shader> load_shader(std::span<const std::byte> spirv);
    Result<PipelineLayout> create_layout(uint32_t binding_count, uint32_t push_size = 0);
    Result<Pipeline> create_pipeline(const Shader& s, const PipelineLayout& l);
    Result<DescriptorSet> alloc_desc_set(const PipelineLayout& l);
    void update_desc_set(DescriptorSet& ds, std::span<VulkanBuffer*> buffers);
    Result<void> dispatch(Op op, std::span<VulkanBuffer*> buffers, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                          const void* push_data = nullptr, size_t push_size = 0);
};

} // namespace tl
