// raygen.cu — the entire device side of RTCoreCompute v1.
//
// Division of labor (honest accounting):
//   RT cores (fixed function) : BVH traversal, ray/AABB tests, ray/triangle
//                               intersection for built-in triangle geometry.
//   SMs (these programs)      : load ray, call optixTrace, package payload /
//                               hit attributes into the results buffer.
//   CPU                       : setup, submission, retrieval only.
// No custom intersection program: intersection is the built-in triangle path.
#include <optix.h>
#include <optix_device.h>
#include <cuda_runtime.h>
#include "params.hpp"

extern "C" __constant__ LaunchParams c_params;

// Payload layout (6 uints):
//   p0 hit flag | p1 primitive index | p2 instance id
//   p3 t (float bits) | p4 baryU (float bits) | p5 baryV (float bits)

extern "C" __global__ void __raygen__rg()
{
    const unsigned int idx = optixGetLaunchIndex().x;
    float3 origin, dir;
    float  tmin_ = 0.0f, tmax_ = 1e30f;
    if ( ( c_params.flags & rtcc::kFlagCompactRays ) != 0u )
    {
        const rtcc::PackedRay24 pr = reinterpret_cast<const rtcc::PackedRay24*>( c_params.rays )[idx];
        origin = make_float3( pr.origin[0], pr.origin[1], pr.origin[2] );
        dir    = make_float3( pr.direction[0], pr.direction[1], pr.direction[2] );
    }
    else
    {
        const rtcc::RayInput r = c_params.rays[idx];
        origin = make_float3( r.origin[0], r.origin[1], r.origin[2] );
        dir    = make_float3( r.direction[0], r.direction[1], r.direction[2] );
        tmin_  = r.tmin;
        tmax_  = r.tmax;
    }

    unsigned int p0 = 0u, p1 = rtcc::kNoId, p2 = rtcc::kNoId, p3 = 0u, p4 = 0u, p5 = 0u;
    if ( ( c_params.flags & rtcc::kFlagHitObject ) != 0u )
    {
        optixTraverse( c_params.handle, origin, dir, tmin_, tmax_, 0.0f, 0xFFu,
                       OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u );
        if ( optixHitObjectIsHit() )
        {
            p0 = 1u;
            p1 = optixHitObjectGetPrimitiveIndex();
            p2 = optixHitObjectGetInstanceId();
            p3 = __float_as_uint( optixHitObjectGetRayTmax() );
            const float2 b = optixHitObjectGetTriangleBarycentrics();
            p4 = __float_as_uint( b.x );
            p5 = __float_as_uint( b.y );
        }
        else
        {
            p0 = 0u; p1 = rtcc::kNoId; p2 = rtcc::kNoId; p3 = __float_as_uint( -1.0f );
        }
    }
    else
    {
        optixTrace( c_params.handle, origin, dir, tmin_, tmax_, 0.0f, 0xFFu,
                    OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, p0, p1, p2, p3, p4, p5 );
    }

    if ( ( c_params.flags & rtcc::kFlagPacked8 ) != 0u )
    {
        rtcc::Packed8Result pk{};
        pk.packed = ( p0 != 0u ) ? ( 0x80000000u | ( p1 & 0x7FFFFFFFu ) ) : 0u;
        pk.t      = __uint_as_float( p3 );
        reinterpret_cast<rtcc::Packed8Result*>( c_params.results )[idx] = pk;
        return;
    }
    if ( ( c_params.flags & rtcc::kFlagMinimalResults ) != 0u )
    {
        rtcc::MinimalResult m{};
        m.hit        = p0;
        m.primId     = p1;
        m.instanceId = p2;
        m.t          = __uint_as_float( p3 );
        reinterpret_cast<rtcc::MinimalResult*>( c_params.results )[idx] = m;
        return;
    }
    rtcc::HitResult out{};
    out.hit        = p0;
    out.primId     = p1;
    out.instanceId = p2;
    out.reserved   = 0u;
    out.t          = __uint_as_float( p3 );
    out.baryU      = __uint_as_float( p4 );
    out.baryV      = __uint_as_float( p5 );
    out.reservedF  = 0.0f;
    c_params.results[idx] = out;
}

extern "C" __global__ void __miss__ms()
{
    optixSetPayload_0( 0u );
    optixSetPayload_1( rtcc::kNoId );
    optixSetPayload_2( rtcc::kNoId );
    optixSetPayload_3( __float_as_uint( -1.0f ) );
    optixSetPayload_4( 0u );
    optixSetPayload_5( 0u );
}

extern "C" __global__ void __closesthit__ch()
{
    optixSetPayload_0( 1u );
    optixSetPayload_1( optixGetPrimitiveIndex() );
    optixSetPayload_2( optixGetInstanceId() );
    optixSetPayload_3( __float_as_uint( optixGetRayTmax() ) );
    const float2 bary = optixGetTriangleBarycentrics();
    optixSetPayload_4( __float_as_uint( bary.x ) );
    optixSetPayload_5( __float_as_uint( bary.y ) );
}