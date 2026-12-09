// raygen_sat1.cu — minimal saturation raygen with ONE payload value.
// Same program names as raygen.cu; loaded with numPayloadValues=1 pipeline.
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
    if ( ( c_params.flags & rtcc::kFlagSatCullFront ) != 0u )
    {
        for ( unsigned int it = 0u; it < loops; ++it )
        {
            unsigned int p0 = 0u;
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES, 0u, 0u, 0u, p0 );
            missCount += ( p0 == 0u ) ? 1u : 0u;
            checksum += p0 * 0x9E3779B1u + it;
        }
    }
    else if ( ( c_params.flags & rtcc::kFlagSatHitObject ) != 0u )
    {
        for ( unsigned int it = 0u; it < loops; ++it )
        {
            optixTraverse( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                           OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u );
            const unsigned int hit = optixHitObjectIsHit() ? 1u : 0u;
            missCount += ( hit == 0u ) ? 1u : 0u;
            checksum += hit * 0x9E3779B1u + it;
        }
    }
    else if ( ( c_params.flags & rtcc::kFlagSatUnroll4 ) != 0u )
    {
        unsigned int it = 0u;
        for ( ; it + 4u <= loops; it += 4u )
        {
            unsigned int pa = 0u, pb = 0u, pc = 0u, pd = 0u;
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, pa );
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, pb );
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, pc );
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, pd );
            missCount += ( pa == 0u ) ? 1u : 0u;
            missCount += ( pb == 0u ) ? 1u : 0u;
            missCount += ( pc == 0u ) ? 1u : 0u;
            missCount += ( pd == 0u ) ? 1u : 0u;
            checksum += pa * 0x9E3779B1u + pb * 0x85EBCA6Bu + pc * 0x27D4EB2Fu + pd * 0x165667B1u + it;
        }
        for ( ; it < loops; ++it )
        {
            unsigned int p0 = 0u;
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, p0 );
            missCount += ( p0 == 0u ) ? 1u : 0u;
            checksum += p0 * 0x9E3779B1u + it;
        }
    }
    else
    {
        for ( unsigned int it = 0u; it < loops; ++it )
        {
            unsigned int p0 = 0u;
            optixTrace( c_params.handle, origin, dir, 0.0f, 10000.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, p0 );
            missCount += ( p0 == 0u ) ? 1u : 0u;
            checksum += p0 * 0x9E3779B1u + it;
        }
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
}

extern "C" __global__ void __closesthit__ch()
{
    optixSetPayload_0( 1u );
}