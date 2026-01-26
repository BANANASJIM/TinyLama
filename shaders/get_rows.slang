// Extract row (token embedding) from Q4_0 embedding table
// GGUF stores row-major: dims=[dim, vocab] means each token is a contiguous row
[[vk::binding(0)]] ByteAddressBuffer embd;          // Q4_0 embedding
[[vk::binding(1)]] RWStructuredBuffer<float> out;   // F32 output (dim,)

struct Params { uint row; uint dim; };
[[vk::push_constant]] Params params;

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
    uint token = params.row;
    uint dim = params.dim;
    uint i = tid.x;
    if (i >= dim) return;

    // Row-major: token's embedding is contiguous, element = token * dim + i
    uint global_idx = token * dim + i;
    uint block_idx = global_idx / 32;
    uint in_block = global_idx % 32;

    uint block_offset = block_idx * 18;

    // Read f16 scale (bytes 0-1)
    uint word0 = embd.Load(block_offset & ~3u);
    uint shift0 = (block_offset & 3u) * 8;
    float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);

    // Q4_0 layout: low nibble = values 0-15, high nibble = values 16-31
    uint byte_idx = in_block < 16 ? in_block : in_block - 16;
    uint nibble_shift = in_block < 16 ? 0 : 4;

    uint byte_addr = block_offset + 2 + byte_idx;
    uint word = embd.Load(byte_addr & ~3u);
    uint byte_shift = (byte_addr & 3u) * 8;
    uint nibble = (word >> (byte_shift + nibble_shift)) & 0xF;

    out[i] = (float(nibble) - 8.0) * scale;
}
