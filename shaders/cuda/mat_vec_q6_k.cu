__device__ float f16_to_f32_q6(unsigned short h) {
    unsigned int sign = (h & 0x8000) << 16;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    if (exp == 0) {
        if (mant == 0) return __int_as_float(sign);
        float val = float(mant) * (1.0f / 1024.0f) * 6.103515625e-05f;
        return (sign != 0) ? -val : val;
    }
    if (exp == 31) return __int_as_float(sign | 0x7F800000 | (mant << 13));
    return __int_as_float(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

extern "C" __global__ void kernel_mat_vec_q6_k(const unsigned char* A, float* x, float* y,
                                                unsigned int rows, unsigned int cols) {
    __shared__ float shared[64];
    unsigned int row = blockIdx.x;
    unsigned int lid = threadIdx.x;

    if (row >= rows) return;

    const unsigned int QK_K = 256;
    const unsigned int BLOCK_BYTES = 210;
    unsigned int blocks_per_row = cols / QK_K;
    float sum = 0.0f;

    for (unsigned int blk = lid; blk < blocks_per_row; blk += 64) {
        unsigned int global_blk = row * blocks_per_row + blk;
        const unsigned char* block = A + global_blk * BLOCK_BYTES;
        unsigned int col_base = blk * QK_K;

        float d = f16_to_f32_q6(*reinterpret_cast<const unsigned short*>(block + 208));

        for (unsigned int n = 0; n < 2; ++n) {
            const unsigned char* ql = block + n * 64;
            const unsigned char* qh = block + 128 + n * 32;
            const signed char* sc = reinterpret_cast<const signed char*>(block + 192 + n * 8);

            for (unsigned int l = 0; l < 32; ++l) {
                unsigned int is = l / 16;
                unsigned char ql0 = ql[l];
                unsigned char ql1 = ql[l + 32];
                unsigned char qh_val = qh[l];

                int q1 = int((ql0 & 0xF) | ((qh_val >> 0) & 3) << 4) - 32;
                int q2 = int((ql1 & 0xF) | ((qh_val >> 2) & 3) << 4) - 32;
                int q3 = int((ql0 >> 4) | ((qh_val >> 4) & 3) << 4) - 32;
                int q4 = int((ql1 >> 4) | ((qh_val >> 6) & 3) << 4) - 32;

                float w1 = d * float(sc[is]) * float(q1);
                float w2 = d * float(sc[is + 2]) * float(q2);
                float w3 = d * float(sc[is + 4]) * float(q3);
                float w4 = d * float(sc[is + 6]) * float(q4);

                unsigned int idx = col_base + n * 128;
                sum += w1 * x[idx + l];
                sum += w2 * x[idx + l + 32];
                sum += w3 * x[idx + l + 64];
                sum += w4 * x[idx + l + 96];
            }
        }
    }

    shared[lid] = sum;
    __syncthreads();

    for (unsigned int s = 32; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }

    if (lid == 0) y[row] = shared[0];
}
