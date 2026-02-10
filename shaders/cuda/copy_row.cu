extern "C" __global__ void kernel_copy_row(float* src, float* dst, unsigned int pos, unsigned int dim) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    dst[pos * dim + i] = src[i];
}
