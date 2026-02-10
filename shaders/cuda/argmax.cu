extern "C" __global__ void kernel_argmax(float* x, unsigned int* out, unsigned int n) {
    __shared__ float shared_val[256];
    __shared__ unsigned int shared_idx[256];
    unsigned int lid = threadIdx.x;

    float local_max = -3.402823466e+38f;
    unsigned int local_idx = 0;
    for (unsigned int i = lid; i < n; i += 256) {
        float v = x[i];
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }
    shared_val[lid] = local_max;
    shared_idx[lid] = local_idx;
    __syncthreads();

    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (lid < s && shared_val[lid + s] > shared_val[lid]) {
            shared_val[lid] = shared_val[lid + s];
            shared_idx[lid] = shared_idx[lid + s];
        }
        __syncthreads();
    }

    if (lid == 0) out[0] = shared_idx[0];
}
