// raygen_sat.cu — minimal saturation raygen (separate module for rtpeak_demo).
// Same program names/payload layout as raygen.cu so RTPipeline can load it,
// but the raygen body is ONLY the saturation loop: no other branch code, so
// register allocation and occupancy reflect the loop alone.
#include <optix.h>
#include <optix_device.h>
#include <cuda_runtime.h>
#include "params.hpp"

extern "C" __constant__ LaunchParams c_params;

extern "C" __global__ void __raygen__rg()
{
    const unsigned int idx   = optixGetLaunchIndex().x;
    const unsigned int loops = c_params.reserved ? c_params.reserved : 1u;
    float ox, oy;
    if ( ( c_params.flags & rtcc::kFlagSatHitOrigin ) != 0u )
    {
        ox = 10.0f + static_cast<float>( idx & 1023u ) * 0.001f;
        oy = 10.0f + static_cast<float>( ( idx >> 10 ) & 1023u ) * 0.001f;
    }
    else if ( ( c_params.flags & rtcc::kFlagSatIdentOrigin ) != 0u )
    {
        ox = 90.5f;
        oy = 90.5f;
    }
    else
    {
        ox = 85.0f + static_cast<float>( idx % 1024u ) * 0.01f;
        oy = 85.0f + static_cast<float>( ( idx / 1024u ) % 1024u ) * 0.01f;
    }
    const float3 origin = make_float3( ox, oy, 10.0f );
    const float3 dir    = make_float3( 0.0f, 0.0f, -1.0f );
    unsigned int missCount = 0u;
    unsigned int checksum  = 0u;
    for ( unsigned int it = 0u; it < loops; ++it )
    {
        unsigned int p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u;
        optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                    OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, p0, p1, p2, p3, p4, p5 );
        missCount += ( p0 == 0u ) ? 1u : 0u;
        checksum += p0 * 0x9E3779B1u + ( p1 >> 3 ) + ( p3 >> 7 ) + it;
    }
    rtcc::MinimalResult out{};
    out.hit        = missCount;
    out.primId     = checksum;
    out.instanceId = loops;
    out.t          = 0.0f;
    reinterpret_cast<rtcc::MinimalResult*>( c_params.results )[idx] = out;
}

extern "C" __global__ void __miss__ms()
{
    optixSetPayload_0( 0u );
    optixSetPayload_1( 0u );
    optixSetPayload_2( 0u );
    optixSetPayload_3( 0u );
    optixSetPayload_4( 0u );
    optixSetPayload_5( 0u );
}

extern "C" __global__ void __closesthit__ch()
{
    optixSetPayload_0( 1u );
    optixSetPayload_1( optixGetPrimitiveIndex() );
    optixSetPayload_2( optixGetInstanceId() );
    optixSetPayload_3( __float_as_uint( optixGetRayTmax() ) );
    optixSetPayload_4( 0u );
    optixSetPayload_5( 0u );
}