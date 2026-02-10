__device__ float f16_to_f32_mv(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    if (exp == 0) return __int_as_float(sign);
    if (exp == 31) return __int_as_float(sign | 0x7F800000 | (mant << 13));
    return __int_as_float(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

extern "C" __global__ void kernel_mat_vec_q4_0(const unsigned char* A, float* x, float* y,
                                                unsigned int rows, unsigned int cols) {
    __shared__ float shared[256];
    unsigned int row = blockIdx.x;
    unsigned int lid = threadIdx.x;

    if (row >= rows) return;

    float sum = 0.0f;
    for (unsigned int col = lid; col < cols; col += 256) {
        unsigned int global_idx = row * cols + col;
        unsigned int block_idx = global_idx / 32;
        unsigned int in_block = global_idx % 32;

        const unsigned char* block = A + block_idx * 18;
        float scale = f16_to_f32_mv(*reinterpret_cast<const unsigned short*>(block));

        unsigned int byte_idx = in_block < 16 ? in_block : in_block - 16;
        unsigned int nibble_shift = in_block < 16 ? 0 : 4;
        unsigned int nibble = (block[2 + byte_idx] >> nibble_shift) & 0xF;

        float w = (float(nibble) - 8.0f) * scale;
        sum += w * x[col];
    }
    shared[lid] = sum;
    __syncthreads();

    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }

    if (lid == 0) y[row] = shared[0];
}
