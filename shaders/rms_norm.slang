[[vk::binding(0)]] RWStructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<float> w;
[[vk::binding(2)]] RWStructuredBuffer<float> y;
[[vk::binding(3)]] RWStructuredBuffer<uint> params; // [0]=n, [1]=eps_bits

static const uint BLOCK_SIZE = 256;
groupshared float shared[BLOCK_SIZE];

[numthreads(BLOCK_SIZE, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID) {
    uint n = params[0];
    float eps = asfloat(params[1]);
    uint lid = gid.x;

    // Each thread accumulates sum of squares for strided elements
    float sum_sq = 0.0;
    for (uint i = lid; i < n; i += BLOCK_SIZE)
        sum_sq += x[i] * x[i];
    shared[lid] = sum_sq;
    GroupMemoryBarrierWithGroupSync();

    // Parallel reduction
    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    // Normalize
    float rms = rsqrt(shared[0] / float(n) + eps);
    for (uint i = lid; i < n; i += BLOCK_SIZE)
        y[i] = x[i] * rms * w[i];
}
