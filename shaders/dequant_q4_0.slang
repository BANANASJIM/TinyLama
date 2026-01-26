// Q4_0: 32 values per block = 2 bytes (f16 scale) + 16 bytes (32 x 4-bit)
// Layout: qs[j] low nibble = value[j], qs[j] high nibble = value[j+16]
[[vk::binding(0)]] ByteAddressBuffer input;
[[vk::binding(1)]] RWStructuredBuffer<float> output;

struct Params { uint num_blocks; };
[[vk::push_constant]] Params params;

static const uint Q4_0_BLOCK_SIZE = 18;

float f16_to_f32(uint h) {
    uint sign = (h & 0x8000) << 16;
    uint exp = (h >> 10) & 0x1F;
    uint mant = h & 0x3FF;
    if (exp == 0) return asfloat(sign);
    if (exp == 31) return asfloat(sign | 0x7F800000 | (mant << 13));
    return asfloat(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint block_id = tid.x / 32;
    uint in_block = tid.x % 32;
    if (block_id >= params.num_blocks) return;

    uint block_offset = block_id * Q4_0_BLOCK_SIZE;

    // Read f16 scale (bytes 0-1)
    uint word0 = input.Load(block_offset & ~3u);
    uint shift0 = (block_offset & 3u) * 8;
    float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);

    // Q4_0 layout: low nibble = values 0-15, high nibble = values 16-31
    uint byte_idx = in_block < 16 ? in_block : in_block - 16;
    uint nibble_shift = in_block < 16 ? 0 : 4;

    uint byte_addr = block_offset + 2 + byte_idx;
    uint word = input.Load(byte_addr & ~3u);
    uint byte_shift = (byte_addr & 3u) * 8;
    uint nibble = (word >> (byte_shift + nibble_shift)) & 0xF;

    output[tid.x] = (float(nibble) - 8.0) * scale;
}
