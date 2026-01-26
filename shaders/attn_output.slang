// Compute attention weighted output: sum_i(att[i] * V_cache[i, kv_head])
[[vk::binding(0)]] RWStructuredBuffer<float> att;     // (seq_len,) after softmax
[[vk::binding(1)]] RWStructuredBuffer<float> v_cache; // (max_seq_len, kv_dim)
[[vk::binding(2)]] RWStructuredBuffer<float> out;     // (dim,)

struct Params { uint head; uint kv_head; uint head_dim; uint seq_len; uint kv_dim; };
[[vk::push_constant]] Params params;

static const uint BLOCK_SIZE = 64;
groupshared float shared[BLOCK_SIZE];

[numthreads(BLOCK_SIZE, 1, 1)]
void main(uint3 gid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    uint head = params.head;
    uint kv_head = params.kv_head;
    uint head_dim = params.head_dim;
    uint seq_len = params.seq_len;
    uint kv_dim = params.kv_dim;

    uint d = wgid.x;  // which dimension within head
    uint lid = gid.x;
    if (d >= head_dim) return;

    // Output index for this head's dimension
    uint out_idx = head * head_dim + d;
    // V column index
    uint v_col = kv_head * head_dim + d;

    // Accumulate weighted sum across positions
    float sum = 0.0;
    for (uint pos = lid; pos < seq_len; pos += BLOCK_SIZE)
        sum += att[pos] * v_cache[pos * kv_dim + v_col];
    shared[lid] = sum;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0)
        out[out_idx] = shared[0];
}
