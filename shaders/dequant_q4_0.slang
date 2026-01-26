// Q4_0: 32 values per block = 2 bytes (f16 scale) + 16 bytes (32 x 4-bit)
[[vk::binding(0)]] RWStructuredBuffer<uint> input;   // packed Q4_0 data
[[vk::binding(1)]] RWStructuredBuffer<float> output;
[[vk::binding(2)]] RWStructuredBuffer<uint> params;  // [0]=num_blocks

[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID) {
    uint block_id = tid.x / 32;
    uint in_block = tid.x % 32;
    if (block_id >= params[0]) return;

    // Block layout: 18 bytes = half(2) + uint8[16]
    // Read as uint: 5 uints cover 20 bytes, we use 18
    uint base = block_id * 5; // 18 bytes ≈ 5 uints (20 bytes, pad 2)

    // Extract f16 scale from first 2 bytes
    uint word0 = input[base];
    uint scale_bits = word0 & 0xFFFF;
    float scale = f16tof32(scale_bits);

    // Extract 4-bit value
    uint byte_idx = 2 + (in_block / 2);  // skip 2 bytes of scale
    uint word_idx = base + (byte_idx / 4);
    uint shift = (byte_idx % 4) * 8 + (in_block % 2) * 4;
    uint nibble = (input[word_idx] >> shift) & 0xF;

    output[tid.x] = (float(nibble) - 8.0) * scale;
}
