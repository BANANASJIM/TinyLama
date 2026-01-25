[[vk::binding(0)]] RWStructuredBuffer<float> a;
[[vk::binding(1)]] RWStructuredBuffer<float> b;
[[vk::binding(2)]] RWStructuredBuffer<float> c;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    c[tid.x] = a[tid.x] + b[tid.x];
}
