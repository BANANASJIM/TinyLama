extern "C" __global__ void kernel_silu(float* x, float* y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float v = x[idx];
    y[idx] = v / (1.0f + expf(-v));
}
