[[vk::binding(0)]] RWStructuredBuffer<float> A;  // rows x cols, row-major
[[vk::binding(1)]] RWStructuredBuffer<float> x;  // cols
[[vk::binding(2)]] RWStructuredBuffer<float> y;  // rows
[[vk::binding(3)]] RWStructuredBuffer<uint> params; // [0]=rows, [1]=cols

static const uint BLOCK_SIZE = 256;
groupshared float shared[BLOCK_SIZE];

[numthreads(BLOCK_SIZE, 1, 1)]
void main(uint3 gid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    uint rows = params[0];
    uint cols = params[1];
    uint row = wgid.x;
    uint lid = gid.x;

    if (row >= rows) return;

    // Each thread accumulates partial dot product
    float sum = 0.0;
    for (uint i = lid; i < cols; i += BLOCK_SIZE)
        sum += A[row * cols + i] * x[i];
    shared[lid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // Reduce within workgroup
    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0)
        y[row] = shared[0];
}
