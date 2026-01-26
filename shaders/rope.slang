// RoPE: Rotary Position Embedding (standard style, pairs adjacent elements)
[[vk::binding(0)]] RWStructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<float> y;

struct Params { uint dim; uint head_dim; uint pos; float theta; };
[[vk::push_constant]] Params params;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint dim = params.dim;
    uint head_dim = params.head_dim;
    uint pos = params.pos;
    float base = params.theta;

    // Each thread handles one pair (2k, 2k+1)
    uint pair_idx = tid.x;
    uint n_pairs = dim / 2;
    if (pair_idx >= n_pairs) return;

    uint head = (pair_idx * 2) / head_dim;
    uint k = pair_idx % (head_dim / 2);  // pair index within head

    // theta = pos * base^(-2k/head_dim)
    float freq = pow(base, -float(2 * k) / float(head_dim));
    float angle = float(pos) * freq;
    float cos_t = cos(angle);
    float sin_t = sin(angle);

    uint idx = pair_idx * 2;
    float x0 = x[idx];
    float x1 = x[idx + 1];

    y[idx]     = x0 * cos_t - x1 * sin_t;
    y[idx + 1] = x0 * sin_t + x1 * cos_t;
}
