// Temperature-scaled softmax: y = softmax(x / temperature)
[[vk::binding(0)]] RWStructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<float> y;

struct Params { uint n; float temperature; };
[[vk::push_constant]] Params params;

static const uint BLOCK_SIZE = 256;
groupshared float shared[BLOCK_SIZE];

[numthreads(BLOCK_SIZE, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID) {
    uint n = params.n;
    float temp = params.temperature;
    uint lid = gid.x;

    // Pass 1: Find max (after temperature scaling)
    float local_max = -3.402823466e+38f;
    for (uint i = lid; i < n; i += BLOCK_SIZE)
        local_max = max(local_max, x[i] / temp);
    shared[lid] = local_max;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] = max(shared[lid], shared[lid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float max_val = shared[0];

    // Pass 2: Sum exp(x/temp - max)
    float local_sum = 0.0;
    for (uint i = lid; i < n; i += BLOCK_SIZE)
        local_sum += exp(x[i] / temp - max_val);
    shared[lid] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float sum_exp = shared[0];

    // Normalize
    for (uint i = lid; i < n; i += BLOCK_SIZE)
        y[i] = exp(x[i] / temp - max_val) / sum_exp;
}
