extern "C" __global__ void kernel_temp_softmax(float* x, float* y, unsigned int n, float temperature) {
    __shared__ float shared[256];
    unsigned int lid = threadIdx.x;

    float local_max = -3.402823466e+38f;
    for (unsigned int i = lid; i < n; i += 256)
        local_max = fmaxf(local_max, x[i] / temperature);
    shared[lid] = local_max;
    __syncthreads();

    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (lid < s) shared[lid] = fmaxf(shared[lid], shared[lid + s]);
        __syncthreads();
    }
    float max_val = shared[0];

    float local_sum = 0.0f;
    for (unsigned int i = lid; i < n; i += 256)
        local_sum += expf(x[i] / temperature - max_val);
    shared[lid] = local_sum;
    __syncthreads();

    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }
    float sum_exp = shared[0];

    for (unsigned int i = lid; i < n; i += 256)
        y[i] = expf(x[i] / temperature - max_val) / sum_exp;
}
