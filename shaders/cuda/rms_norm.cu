extern "C" __global__ void kernel_rms_norm(float* x, float* w, float* y, unsigned int n, float eps) {
    __shared__ float shared[256];
    unsigned int lid = threadIdx.x;

    float sum_sq = 0.0f;
    for (unsigned int i = lid; i < n; i += 256)
        sum_sq += x[i] * x[i];
    shared[lid] = sum_sq;
    __syncthreads();

    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }

    float rms = rsqrtf(shared[0] / float(n) + eps);
    for (unsigned int i = lid; i < n; i += 256)
        y[i] = x[i] * rms * w[i];
}
