[[vk::binding(0)]] RWStructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<float> y;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float v = x[tid.x];
    y[tid.x] = v / (1.0 + exp(-v));
}
