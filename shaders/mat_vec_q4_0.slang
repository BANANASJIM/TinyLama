// Matrix-vector multiplication with Q4_0 quantized matrix
// y = A_q4 * x where A is stored row-major (GGUF convention)
// A.dims = [cols, rows] meaning: ne[0]=cols (contiguous), ne[1]=rows
// Storage: A[row][col] = A_data[row * cols + col]
[[vk::binding(0)]] ByteAddressBuffer A;            // Q4_0 packed data
[[vk::binding(1)]] RWStructuredBuffer<float> x;    // input vector (cols,)
[[vk::binding(2)]] RWStructuredBuffer<float> y;    // output vector (rows,)

struct Params { uint rows; uint cols; };
[[vk::push_constant]] Params params;

float f16_to_f32(uint h) {
    uint sign = (h & 0x8000) << 16;
    uint exp = (h >> 10) & 0x1F;
    uint mant = h & 0x3FF;
    if (exp == 0) return asfloat(sign);
    if (exp == 31) return asfloat(sign | 0x7F800000 | (mant << 13));
    return asfloat(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

static const uint BLOCK_SIZE = 256;
groupshared float shared[BLOCK_SIZE];

[numthreads(BLOCK_SIZE, 1, 1)]
void main(uint3 gid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    uint rows = params.rows;
    uint cols = params.cols;
    uint row = wgid.x;
    uint lid = gid.x;

    if (row >= rows) return;

    // Row-major: element [row, col] = data[row * cols + col]
    // Each thread processes a subset of columns
    float sum = 0.0;
    for (uint col = lid; col < cols; col += BLOCK_SIZE) {
        uint global_idx = row * cols + col;
        uint block_idx = global_idx / 32;
        uint in_block = global_idx % 32;

        uint block_offset = block_idx * 18;

        // Read f16 scale
        uint word0 = A.Load(block_offset & ~3u);
        uint shift0 = (block_offset & 3u) * 8;
        float scale = f16_to_f32((word0 >> shift0) & 0xFFFF);

        // Q4_0 layout: low nibble = values 0-15, high nibble = values 16-31
        uint byte_idx = in_block < 16 ? in_block : in_block - 16;
        uint nibble_shift = in_block < 16 ? 0 : 4;

        uint byte_addr = block_offset + 2 + byte_idx;
        uint word = A.Load(byte_addr & ~3u);
        uint byte_shift = (byte_addr & 3u) * 8;
        uint nibble = (word >> (byte_shift + nibble_shift)) & 0xF;

        float w = (float(nibble) - 8.0) * scale;
        sum += w * x[col];
    }
    shared[lid] = sum;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0)
        y[row] = shared[0];
}
