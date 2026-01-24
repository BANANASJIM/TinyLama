#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <fcntl.h>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <variant>
#include <vector>

namespace gguf {

template <typename T>
using Result = std::expected<T, std::string>;

using Unit = std::monostate;

inline auto err(std::string msg) {
    return std::unexpected(std::move(msg));
}

constexpr uint32_t GGUF_MAGIC = 0x46554747;
constexpr uint32_t GGUF_VERSION = 3;
constexpr size_t GGUF_DEFAULT_ALIGNMENT = 32;

enum class MetaType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12
};

enum class TensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
};

struct MappedFile {
    void* data = nullptr;
    size_t size = 0;

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept : data(other.data), size(other.size) {
        other.data = nullptr;
        other.size = 0;
    }

    MappedFile& operator=(MappedFile&& other) noexcept {
        if (this != &other) {
            if (data)
                munmap(data, size);
            data = other.data;
            size = other.size;
            other.data = nullptr;
            other.size = 0;
        }
        return *this;
    }

    ~MappedFile() {
        if (data)
            munmap(data, size);
    }

    static Result<MappedFile> open(const char* path) {
        int fd = ::open(path, O_RDONLY);
        if (fd == -1)
            return err("Failed to open file");

        struct stat st;
        if (fstat(fd, &st) == -1) {
            ::close(fd);
            return err("Failed to stat file");
        }

        auto file_size = static_cast<size_t>(st.st_size);
        void* ptr = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);

        if (ptr == MAP_FAILED)
            return err("Failed to mmap file");

        MappedFile mf;
        mf.data = ptr;
        mf.size = file_size;
        return mf;
    }

    std::span<const std::byte> span() const {
        return {reinterpret_cast<const std::byte*>(data), size};
    }
};

class Reader {
    std::span<const std::byte> data_;
    size_t offset_ = 0;

public:
    explicit Reader(std::span<const std::byte> data) : data_(data) {}

    size_t offset() const { return offset_; }
    size_t remaining() const { return data_.size() - offset_; }

    template <typename T>
    Result<T> read() {
        if (remaining() < sizeof(T))
            return err("Unexpected EOF");

        T value;
        std::memcpy(&value, data_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return value;
    }

    Result<std::string> read_string() {
        auto len = read<uint64_t>();
        if (!len)
            return std::unexpected(len.error());

        if (remaining() < *len)
            return err("String truncated");

        std::string s(reinterpret_cast<const char*>(data_.data() + offset_), *len);
        offset_ += *len;
        return s;
    }

    void skip(size_t n) { offset_ += n; }

    void align_to(size_t alignment) {
        offset_ = (offset_ + alignment - 1) & ~(alignment - 1);
    }
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    TensorType type;
    uint64_t offset;
};

using MetaValue = std::variant<
    uint8_t, int8_t, uint16_t, int16_t,
    uint32_t, int32_t, uint64_t, int64_t,
    float, double, bool, std::string,
    std::vector<std::string>, std::vector<float>, std::vector<int32_t>>;

class GGUFFile {
    MappedFile file_;
    uint32_t version_ = 0;
    uint64_t tensor_count_ = 0;
    uint64_t metadata_count_ = 0;
    size_t tensor_data_offset_ = 0;

    std::unordered_map<std::string, MetaValue> metadata_;
    std::unordered_map<std::string, TensorInfo> tensors_;

public:
    static Result<GGUFFile> open(const char* path) {
        auto file = MappedFile::open(path);
        if (!file)
            return std::unexpected(file.error());

        Reader r(file->span());

        auto magic = r.read<uint32_t>();
        if (!magic || *magic != GGUF_MAGIC)
            return err("Invalid GGUF magic");

        auto version = r.read<uint32_t>();
        if (!version || *version != GGUF_VERSION)
            return err("Unsupported GGUF version");

        auto tensor_count = r.read<uint64_t>();
        auto metadata_count = r.read<uint64_t>();
        if (!tensor_count || !metadata_count)
            return err("Failed to read header");

        GGUFFile gguf;
        gguf.file_ = std::move(*file);
        gguf.version_ = *version;
        gguf.tensor_count_ = *tensor_count;
        gguf.metadata_count_ = *metadata_count;

        if (auto res = gguf.parse_metadata(r); !res)
            return std::unexpected(res.error());

        if (auto res = gguf.parse_tensors(r); !res)
            return std::unexpected(res.error());

        r.align_to(GGUF_DEFAULT_ALIGNMENT);
        gguf.tensor_data_offset_ = r.offset();

        return gguf;
    }

    template <typename T>
    std::optional<T> get_meta(std::string_view key) const {
        auto it = metadata_.find(std::string(key));
        if (it == metadata_.end())
            return std::nullopt;
        if (auto* p = std::get_if<T>(&it->second))
            return *p;
        return std::nullopt;
    }

    std::optional<std::string> get_string(std::string_view key) const {
        return get_meta<std::string>(key);
    }

    std::optional<uint32_t> get_u32(std::string_view key) const {
        return get_meta<uint32_t>(key);
    }

    const TensorInfo* get_tensor(std::string_view name) const {
        auto it = tensors_.find(std::string(name));
        return it != tensors_.end() ? &it->second : nullptr;
    }

    std::span<const std::byte> get_tensor_data(const TensorInfo& info) const {
        return file_.span().subspan(tensor_data_offset_ + info.offset);
    }

    void print_summary() const {
        std::println("GGUF Version: {}", version_);
        std::println("Tensor Count: {}", tensor_count_);
        std::println("Metadata Count: {}", metadata_count_);
        if (auto arch = get_string("general.architecture"))
            std::println("Architecture: {}", *arch);
        if (auto name = get_string("general.name"))
            std::println("Model Name: {}", *name);
    }

private:
    Result<MetaValue> parse_array(Reader& r) {
        auto elem_type = r.read<uint32_t>();
        auto count = r.read<uint64_t>();
        if (!elem_type || !count)
            return err("Failed to read array header");

        switch (static_cast<MetaType>(*elem_type)) {
        case MetaType::STRING: {
            std::vector<std::string> arr;
            arr.reserve(*count);
            for (uint64_t i = 0; i < *count; ++i) {
                auto s = r.read_string();
                if (!s)
                    return std::unexpected(s.error());
                arr.push_back(std::move(*s));
            }
            return arr;
        }
        case MetaType::FLOAT32: {
            std::vector<float> arr;
            arr.reserve(*count);
            for (uint64_t i = 0; i < *count; ++i) {
                auto v = r.read<float>();
                if (!v)
                    return std::unexpected(v.error());
                arr.push_back(*v);
            }
            return arr;
        }
        case MetaType::INT32: {
            std::vector<int32_t> arr;
            arr.reserve(*count);
            for (uint64_t i = 0; i < *count; ++i) {
                auto v = r.read<int32_t>();
                if (!v)
                    return std::unexpected(v.error());
                arr.push_back(*v);
            }
            return arr;
        }
        default:
            return err("Unsupported array type");
        }
    }

    Result<MetaValue> parse_meta_value(Reader& r, MetaType type) {
        switch (type) {
        case MetaType::UINT8:   { auto v = r.read<uint8_t>();  return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::INT8:    { auto v = r.read<int8_t>();   return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::UINT16:  { auto v = r.read<uint16_t>(); return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::INT16:   { auto v = r.read<int16_t>();  return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::UINT32:  { auto v = r.read<uint32_t>(); return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::INT32:   { auto v = r.read<int32_t>();  return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::UINT64:  { auto v = r.read<uint64_t>(); return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::INT64:   { auto v = r.read<int64_t>();  return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::FLOAT32: { auto v = r.read<float>();    return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::FLOAT64: { auto v = r.read<double>();   return v ? Result<MetaValue>(*v) : std::unexpected(v.error()); }
        case MetaType::BOOL:    { auto v = r.read<uint8_t>();  return v ? Result<MetaValue>(static_cast<bool>(*v)) : std::unexpected(v.error()); }
        case MetaType::STRING:  { auto v = r.read_string();    return v ? Result<MetaValue>(std::move(*v)) : std::unexpected(v.error()); }
        case MetaType::ARRAY:   return parse_array(r);
        default:                return err("Unknown metadata type");
        }
    }

    Result<Unit> parse_metadata(Reader& r) {
        for (uint64_t i = 0; i < metadata_count_; ++i) {
            auto key = r.read_string();
            if (!key)
                return std::unexpected(key.error());

            auto type = r.read<uint32_t>();
            if (!type)
                return std::unexpected(type.error());

            auto value = parse_meta_value(r, static_cast<MetaType>(*type));
            if (!value)
                return std::unexpected(value.error());

            metadata_[std::move(*key)] = std::move(*value);
        }
        return Unit{};
    }

    Result<Unit> parse_tensors(Reader& r) {
        for (uint64_t i = 0; i < tensor_count_; ++i) {
            TensorInfo info;

            auto name = r.read_string();
            if (!name)
                return std::unexpected(name.error());
            info.name = std::move(*name);

            auto n_dims = r.read<uint32_t>();
            if (!n_dims)
                return std::unexpected(n_dims.error());

            info.dims.reserve(*n_dims);
            for (uint32_t d = 0; d < *n_dims; ++d) {
                auto dim = r.read<uint64_t>();
                if (!dim)
                    return std::unexpected(dim.error());
                info.dims.push_back(*dim);
            }

            auto type = r.read<uint32_t>();
            if (!type)
                return std::unexpected(type.error());
            info.type = static_cast<TensorType>(*type);

            auto offset = r.read<uint64_t>();
            if (!offset)
                return std::unexpected(offset.error());
            info.offset = *offset;

            tensors_[info.name] = std::move(info);
        }
        return Unit{};
    }
};

inline const char* tensor_type_name(TensorType t) {
    switch (t) {
    case TensorType::F32:  return "F32";
    case TensorType::F16:  return "F16";
    case TensorType::Q4_0: return "Q4_0";
    case TensorType::Q8_0: return "Q8_0";
    default:               return "unknown";
    }
}

} // namespace gguf
