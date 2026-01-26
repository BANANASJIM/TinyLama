// Matrix-vector multiplication with Q6_K quantized matrix
// Q6_K block: 256 values in 210 bytes
// Layout: ql[128] + qh[64] + scales[16] + d(f16)
[[vk::binding(0)]] ByteAddressBuffer A;            // Q6_K packed data
[[vk::binding(1)]] RWStructuredBuffer<float> x;    // input vector (cols,)
[[vk::binding(2)]] RWStructuredBuffer<float> y;    // output vector (rows,)

struct Params { uint rows; uint cols; };
[[vk::push_constant]] Params params;

float f16_to_f32(uint h) {
    uint sign = (h & 0x8000) << 16;
    uint exp = (h >> 10) & 0x1F;
    uint mant = h & 0x3FF;
    if (exp == 0) {
        if (mant == 0) return asfloat(sign);  // zero
        // Denormal: 2^(-14) * (mant/1024)
        float val = float(mant) * (1.0 / 1024.0) * 6.103515625e-05;  // 2^(-14)
        return (sign != 0) ? -val : val;
    }
    if (exp == 31) return asfloat(sign | 0x7F800000 | (mant << 13));
    return asfloat(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

static const uint QK_K = 256;
static const uint BLOCK_BYTES = 210;  // bytes per Q6_K block
static const uint THREADS = 64;
groupshared float shared[THREADS];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    uint rows = params.rows;
    uint cols = params.cols;
    uint row = wgid.x;
    uint lid = gid.x;

    if (row >= rows) return;

    uint blocks_per_row = cols / QK_K;
    float sum = 0.0;

    // Each thread processes some blocks
    for (uint blk = lid; blk < blocks_per_row; blk += THREADS) {
        uint global_blk = row * blocks_per_row + blk;
        uint block_offset = global_blk * BLOCK_BYTES;
        uint col_base = blk * QK_K;

        // Read d (f16 at offset 128+64+16 = 208)
        uint d_addr = block_offset + 208;
        uint d_word = A.Load(d_addr & ~3u);
        uint d_shift = (d_addr & 3u) * 8;
        float d = f16_to_f32((d_word >> d_shift) & 0xFFFF);

        // Process 256 values in two 128-value chunks
        for (uint n = 0; n < 2; ++n) {
            uint ql_base = block_offset + n * 64;      // ql: 64 bytes per chunk
            uint qh_base = block_offset + 128 + n * 32; // qh: 32 bytes per chunk
            uint sc_base = block_offset + 192 + n * 8;  // scales: 8 bytes per chunk

            // Process 32 values at a time, outputs to 4 positions (l, l+32, l+64, l+96)
            for (uint l = 0; l < 32; ++l) {
                uint is = l / 16;  // scale index within chunk (0 or 1)

                // Read ql[l] and ql[l+32]
                uint ql_addr0 = ql_base + l;
                uint ql_addr1 = ql_base + l + 32;
                uint ql_word0 = A.Load(ql_addr0 & ~3u);
                uint ql_word1 = A.Load(ql_addr1 & ~3u);
                uint ql0 = (ql_word0 >> ((ql_addr0 & 3u) * 8)) & 0xFF;
                uint ql1 = (ql_word1 >> ((ql_addr1 & 3u) * 8)) & 0xFF;

                // Read qh[l]
                uint qh_addr = qh_base + l;
                uint qh_word = A.Load(qh_addr & ~3u);
                uint qh = (qh_word >> ((qh_addr & 3u) * 8)) & 0xFF;

                // Read scales
                uint sc_addr0 = sc_base + is;
                uint sc_addr2 = sc_base + is + 2;
                uint sc_addr4 = sc_base + is + 4;
                uint sc_addr6 = sc_base + is + 6;
                uint sc_word0 = A.Load(sc_addr0 & ~3u);
                uint sc_word2 = A.Load(sc_addr2 & ~3u);
                uint sc_word4 = A.Load(sc_addr4 & ~3u);
                uint sc_word6 = A.Load(sc_addr6 & ~3u);
                // Scales are signed int8, use two's complement conversion
                int sc0_raw = int((sc_word0 >> ((sc_addr0 & 3u) * 8)) & 0xFF);
                int sc2_raw = int((sc_word2 >> ((sc_addr2 & 3u) * 8)) & 0xFF);
                int sc4_raw = int((sc_word4 >> ((sc_addr4 & 3u) * 8)) & 0xFF);
                int sc6_raw = int((sc_word6 >> ((sc_addr6 & 3u) * 8)) & 0xFF);
                int sc0 = sc0_raw >= 128 ? sc0_raw - 256 : sc0_raw;
                int sc2 = sc2_raw >= 128 ? sc2_raw - 256 : sc2_raw;
                int sc4 = sc4_raw >= 128 ? sc4_raw - 256 : sc4_raw;
                int sc6 = sc6_raw >= 128 ? sc6_raw - 256 : sc6_raw;

                // Dequantize 4 values
                int q1 = int((ql0 & 0xF) | ((qh >> 0) & 3) << 4) - 32;
                int q2 = int((ql1 & 0xF) | ((qh >> 2) & 3) << 4) - 32;
                int q3 = int((ql0 >> 4) | ((qh >> 4) & 3) << 4) - 32;
                int q4 = int((ql1 >> 4) | ((qh >> 6) & 3) << 4) - 32;

                float w1 = d * float(sc0) * float(q1);
                float w2 = d * float(sc2) * float(q2);
                float w3 = d * float(sc4) * float(q3);
                float w4 = d * float(sc6) * float(q4);

                uint idx = col_base + n * 128;
                sum += w1 * x[idx + l];
                sum += w2 * x[idx + l + 32];
                sum += w3 * x[idx + l + 64];
                sum += w4 * x[idx + l + 96];
            }
        }
    }

    shared[lid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // Parallel reduction
    for (uint s = THREADS / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0)
        y[row] = shared[0];
}
