// Find index of maximum value
[[vk::binding(0)]] RWStructuredBuffer<float> x;      // (n,)
[[vk::binding(1)]] RWStructuredBuffer<uint> out;     // (1,) output index

struct Params { uint n; };
[[vk::push_constant]] Params params;

static const uint BLOCK_SIZE = 256;
groupshared float shared_val[BLOCK_SIZE];
groupshared uint shared_idx[BLOCK_SIZE];

[numthreads(BLOCK_SIZE, 1, 1)]
void main(uint3 gid : SV_GroupThreadID) {
    uint n = params.n;
    uint lid = gid.x;

    // Find local max
    float local_max = -3.402823466e+38f;
    uint local_idx = 0;
    for (uint i = lid; i < n; i += BLOCK_SIZE) {
        float v = x[i];
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }
    shared_val[lid] = local_max;
    shared_idx[lid] = local_idx;
    GroupMemoryBarrierWithGroupSync();

    // Reduce to find global max
    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s && shared_val[lid + s] > shared_val[lid]) {
            shared_val[lid] = shared_val[lid + s];
            shared_idx[lid] = shared_idx[lid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0)
        out[0] = shared_idx[0];
}
