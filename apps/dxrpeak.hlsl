// dxrpeak.hlsl — DXR inline RayQuery saturation (compute dispatch).
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> outBuf : register(u0);
cbuffer Push : register(b0) { uint loops; }
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    float ox = 85.0f + float(idx % 1024u) * 0.01f;
    float oy = 85.0f + float((idx / 1024u) % 1024u) * 0.01f;
    float3 origin = float3(ox, oy, 10.0f);
    float3 dir = float3(0.0f, 0.0f, -1.0f);
    uint miss = 0u;
    uint hit = 0u;
    uint cs = 0u;
    for (uint it = 0u; it < loops; ++it)
    {
        RayQuery<RAY_FLAG_NONE> q;
        RayDesc rd;
        rd.Origin = origin;
        rd.TMin = 0.0f;
        rd.Direction = dir;
        rd.TMax = 10000.0f;
        q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFFu, rd);
        while (q.Proceed()) {}
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            hit++;
        else
            miss++;
        cs += hit * 2654435761u + it;
    }
    outBuf[idx * 4u + 0u] = miss;
    outBuf[idx * 4u + 1u] = cs;
    outBuf[idx * 4u + 2u] = hit;
    outBuf[idx * 4u + 3u] = 0u;
}