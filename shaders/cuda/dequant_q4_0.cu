__device__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    if (exp == 0) return __int_as_float(sign);
    if (exp == 31) return __int_as_float(sign | 0x7F800000 | (mant << 13));
    return __int_as_float(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

extern "C" __global__ void kernel_dequant_q4_0(const unsigned char* input, float* output, unsigned int num_blocks) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int block_id = tid / 32;
    unsigned int in_block = tid % 32;
    if (block_id >= num_blocks) return;

    const unsigned char* block = input + block_id * 18;
    float scale = f16_to_f32(*reinterpret_cast<const unsigned short*>(block));

    unsigned int byte_idx = in_block < 16 ? in_block : in_block - 16;
    unsigned int nibble_shift = in_block < 16 ? 0 : 4;
    unsigned int nibble = (block[2 + byte_idx] >> nibble_shift) & 0xF;

    output[tid] = (float(nibble) - 8.0f) * scale;
}
