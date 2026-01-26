// Compute attention scores: Q_head @ K_cache^T / sqrt(head_dim)
[[vk::binding(0)]] RWStructuredBuffer<float> q;       // (dim,) full Q vector
[[vk::binding(1)]] RWStructuredBuffer<float> k_cache; // (max_seq_len, kv_dim)
[[vk::binding(2)]] RWStructuredBuffer<float> scores;  // (seq_len,)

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

    uint pos = wgid.x;
    uint lid = gid.x;
    if (pos >= seq_len) return;

    // Q starts at head * head_dim
    uint q_offset = head * head_dim;
    // K row at position pos starts at pos * kv_dim + kv_head * head_dim
    uint k_offset = pos * kv_dim + kv_head * head_dim;

    // Compute dot product with reduction
    float sum = 0.0;
    for (uint i = lid; i < head_dim; i += BLOCK_SIZE)
        sum += q[q_offset + i] * k_cache[k_offset + i];
    shared[lid] = sum;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (lid < s)
            shared[lid] += shared[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0)
        scores[pos] = shared[0] / sqrt(float(head_dim));
}
