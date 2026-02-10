extern "C" __global__ void kernel_rope(float* x, float* y, unsigned int dim, unsigned int head_dim, unsigned int pos, float theta) {
    unsigned int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n_pairs = dim / 2;
    if (pair_idx >= n_pairs) return;

    unsigned int k = pair_idx % (head_dim / 2);
    float freq = powf(theta, -float(2 * k) / float(head_dim));
    float angle = float(pos) * freq;
    float cos_t = cosf(angle);
    float sin_t = sinf(angle);

    unsigned int idx = pair_idx * 2;
    float x0 = x[idx];
    float x1 = x[idx + 1];

    y[idx]     = x0 * cos_t - x1 * sin_t;
    y[idx + 1] = x0 * sin_t + x1 * cos_t;
}
