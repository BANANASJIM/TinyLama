extern "C" __global__ void kernel_attn_output(float* att, float* v_cache, float* out,
    unsigned int head, unsigned int kv_head, unsigned int head_dim, unsigned int seq_len, unsigned int kv_dim) {
    __shared__ float shared[64];
    unsigned int d = blockIdx.x;
    unsigned int lid = threadIdx.x;

    if (d >= head_dim) return;

    unsigned int out_idx = head * head_dim + d;
    unsigned int v_col = kv_head * head_dim + d;

    float sum = 0.0f;
    for (unsigned int pos = lid; pos < seq_len; pos += 64)
        sum += att[pos] * v_cache[pos * kv_dim + v_col];
    shared[lid] = sum;
    __syncthreads();

    for (unsigned int s = 32; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }

    if (lid == 0) out[out_idx] = shared[0];
}
