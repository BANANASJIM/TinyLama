// RoPE: Rotary Position Embedding (neox style, used by LLaMA)
// Applied independently to each head: pairs x[i] with x[i + head_dim/2]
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
    uint i = tid.x;

    if (i >= dim) return;

    uint head = i / head_dim;
    uint idx_in_head = i % head_dim;
    uint half_head = head_dim / 2;

    // Only process first half of each head, it will write both halves
    if (idx_in_head >= half_head) return;

    // theta = pos * base^(-2*idx_in_head/head_dim)
    float freq = pow(base, -float(2 * idx_in_head) / float(head_dim));
    float angle = float(pos) * freq;
    float cos_t = cos(angle);
    float sin_t = sin(angle);

    uint base_idx = head * head_dim + idx_in_head;
    float x0 = x[base_idx];
    float x1 = x[base_idx + half_head];

    y[base_idx] = x0 * cos_t - x1 * sin_t;
    y[base_idx + half_head] = x0 * sin_t + x1 * cos_t;
}
