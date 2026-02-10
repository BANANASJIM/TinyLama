extern "C" __global__ void kernel_attn_score(float* q, float* k_cache, float* scores,
    unsigned int head, unsigned int kv_head, unsigned int head_dim, unsigned int seq_len, unsigned int kv_dim) {
    __shared__ float shared[64];
    unsigned int pos = blockIdx.x;
    unsigned int lid = threadIdx.x;

    if (pos >= seq_len) return;

    unsigned int q_offset = head * head_dim;
    unsigned int k_offset = pos * kv_dim + kv_head * head_dim;

    float sum = 0.0f;
    for (unsigned int i = lid; i < head_dim; i += 64)
        sum += q[q_offset + i] * k_cache[k_offset + i];
    shared[lid] = sum;
    __syncthreads();

    for (unsigned int s = 32; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }

    if (lid == 0) scores[pos] = shared[0] / sqrtf(float(head_dim));
}
