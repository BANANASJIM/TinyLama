// Copy F32 vector to a specific row in cache
[[vk::binding(0)]] RWStructuredBuffer<float> src;   // (dim,)
[[vk::binding(1)]] RWStructuredBuffer<float> dst;   // (max_seq_len, dim)

struct Params { uint pos; uint dim; };
[[vk::push_constant]] Params params;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint pos = params.pos;
    uint dim = params.dim;
    uint i = tid.x;
    if (i >= dim) return;

    dst[pos * dim + i] = src[i];
}
