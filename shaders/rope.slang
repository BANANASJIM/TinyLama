[[vk::binding(0)]] RWStructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<float> y;
[[vk::binding(2)]] RWStructuredBuffer<uint> params; // [0]=dim, [1]=pos, [2]=base_bits

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint dim = params[0];
    uint pos = params[1];
    float base = asfloat(params[2]);
    uint half_dim = dim / 2;
    uint i = tid.x;

    if (i >= half_dim) return;

    // theta = pos * base^(-2i/dim)
    float freq = pow(base, -float(2 * i) / float(dim));
    float theta = float(pos) * freq;
    float cos_t = cos(theta);
    float sin_t = sin(theta);

    float x0 = x[i];
    float x1 = x[i + half_dim];

    // Rotate pair
    y[i] = x0 * cos_t - x1 * sin_t;
    y[i + half_dim] = x0 * sin_t + x1 * cos_t;
}
