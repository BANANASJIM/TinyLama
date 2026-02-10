extern "C" __global__ void kernel_mat_vec(float* A, float* x, float* y, unsigned int rows, unsigned int cols) {
    __shared__ float shared[256];
    unsigned int row = blockIdx.x;
    unsigned int lid = threadIdx.x;

    if (row >= rows) return;

    float sum = 0.0f;
    for (unsigned int i = lid; i < cols; i += 256)
        sum += A[row * cols + i] * x[i];
    shared[lid] = sum;
    __syncthreads();

    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (lid < s) shared[lid] += shared[lid + s];
        __syncthreads();
    }

    if (lid == 0) y[row] = shared[0];
}
