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
    if ( ( c_params.flags & rtcc::kFlagSaturationLoop ) != 0u )
    {
        // Saturation loop: `reserved` independent traces per thread, procedural
        // origins, no ray/result memory traffic except one 16B slot per thread.
        // Direction (0,0,-1) from z=+10. Miss origin: x,y in [85,96) so x+y>100
        // (outside the (0,0)-(100,0)-(0,100) saturation triangle at every z slab).
        // Hit origin: x,y in [10,11) (inside). Accumulators depend on every
        // payload word, so no trace can be optimized away.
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
        else if ( ( c_params.flags & rtcc::kFlagSatRandomOrigin ) != 0u )
        {
            unsigned long long s = static_cast<unsigned long long>( idx ) * 0x9E3779B97F4A7C15ull + 0x1234567ull;
            auto next01 = [&]() {
                s += 0x9E3779B97F4A7C15ull;
                unsigned long long x = s;
                x = ( x ^ ( x >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
                x = ( x ^ ( x >> 27 ) ) * 0x94D049BB133111EBull;
                x ^= x >> 31;
                return static_cast<float>( x >> 40 ) * ( 1.0f / 16777216.0f );
            };
            ox = 85.0f + 11.0f * next01();
            oy = 85.0f + 11.0f * next01();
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
            unsigned int p0 = 0u, p1 = rtcc::kNoId, p2 = rtcc::kNoId, p3 = 0u, p4 = 0u, p5 = 0u;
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
        return;
    }
    const unsigned int ridx = c_params.sortedIdx ? c_params.sortedIdx[idx] : idx;
    float3 origin, dir;
    float  tmin_ = 0.0f, tmax_ = 1e30f;
    if ( ( c_params.flags & rtcc::kFlagProceduralRays ) != 0u )
    {
        unsigned long long s = static_cast<unsigned long long>( c_params.reserved ) * 0x9E3779B97F4A7C15ull +
                               static_cast<unsigned long long>( idx ) + 0x9E3779B97F4A7C15ull;
        auto next01 = [&]() {
            s += 0x9E3779B97F4A7C15ull;
            unsigned long long x = s;
            x = ( x ^ ( x >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
            x = ( x ^ ( x >> 27 ) ) * 0x94D049BB133111EBull;
            x ^= x >> 31;
            return static_cast<float>( x >> 40 ) * ( 1.0f / 16777216.0f );
        };
        origin = make_float3( -10.0f + 120.0f * next01(), -10.0f + 120.0f * next01(), -5.0f + 115.0f * next01() );
        float dx = 2.0f * next01() - 1.0f, dy = 2.0f * next01() - 1.0f, dz = 2.0f * next01() - 1.0f;
        const float len = sqrtf( dx * dx + dy * dy + dz * dz ) + 1e-9f;
        dir   = make_float3( dx / len, dy / len, dz / len );
        tmin_ = 0.0f;
        tmax_ = 1000.0f;
    }
    else if ( ( c_params.flags & rtcc::kFlagCompactRays ) != 0u )
    {
        const rtcc::PackedRay24 pr = reinterpret_cast<const rtcc::PackedRay24*>( c_params.rays )[ridx];
        origin = make_float3( pr.origin[0], pr.origin[1], pr.origin[2] );
        dir    = make_float3( pr.direction[0], pr.direction[1], pr.direction[2] );
    }
    else if ( ( c_params.flags & rtcc::kFlagStreamingCache ) != 0u )
    {
        const float4 a = __ldcs( reinterpret_cast<const float4*>( &c_params.rays[ridx] ) );
        const float4 b = __ldcs( reinterpret_cast<const float4*>( &c_params.rays[ridx] ) + 1 );
        origin = make_float3( a.x, a.y, a.z );
        tmin_  = a.w;
        dir    = make_float3( b.x, b.y, b.z );
        tmax_  = b.w;
    }
    else
    {
        const rtcc::RayInput r = c_params.rays[ridx];
        origin = make_float3( r.origin[0], r.origin[1], r.origin[2] );
        dir    = make_float3( r.direction[0], r.direction[1], r.direction[2] );
        tmin_  = r.tmin;
        tmax_  = r.tmax;
    }

    if ( ( c_params.flags & rtcc::kFlagReorderPre ) != 0u )
    {
        auto quant6 = []( float v ) {
            float t = ( v + 16.0f ) / 288.0f;
            t = t < 0.0f ? 0.0f : ( t > 1.0f ? 1.0f : t );
            return static_cast<unsigned int>( t * 63.0f );
        };
        unsigned int hint = ( ( dir.x > 0.0f ) ? 4u : 0u ) | ( ( dir.y > 0.0f ) ? 2u : 0u ) | ( ( dir.z > 0.0f ) ? 1u : 0u );
        hint = ( hint << 18 ) | ( quant6( origin.x ) << 12 ) | ( quant6( origin.y ) << 6 ) | quant6( origin.z );
        optixReorder( hint, 21u );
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

    if ( ( c_params.flags & rtcc::kFlagTwoBounce ) != 0u && p0 != 0u )
    {
        // second dependent trace addressed by first hit's instanceId (next-cell pointer)
        unsigned int q0 = 0u, q1 = rtcc::kNoId, q2 = rtcc::kNoId, q3 = 0u, q4 = 0u, q5 = 0u;
        const float3 o2 = make_float3( static_cast<float>( p2 ) + 0.5f, 0.25f, 3.0f );
        if ( ( c_params.flags & rtcc::kFlagReorderPost ) != 0u )
            optixReorder();
        optixTrace( c_params.handle, o2, make_float3( 0.0f, 0.0f, -1.0f ), 0.0f, 10.0f, 0.0f, 0xFFu,
                    OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, q0, q1, q2, q3, q4, q5 );
        if ( q0 != 0u )
        {
            p1 = q2; // second hop instanceId -> primId slot
            p3 = q3; // second hop t
        }
        else
        {
            p0 = 0u;
        }
    }

    if ( ( c_params.flags & rtcc::kFlagDeviceChase ) != 0u && p0 != 0u )
    {
        for ( unsigned int hop = 1; hop < c_params.reserved; ++hop )
        {
            unsigned int q0 = 0u, q1 = rtcc::kNoId, q2 = rtcc::kNoId, q3 = 0u, q4 = 0u, q5 = 0u;
            const float3 o2 = make_float3( static_cast<float>( p2 ) + 0.5f, 0.25f, 3.0f );
            optixTrace( c_params.handle, o2, make_float3( 0.0f, 0.0f, -1.0f ), 0.0f, 10.0f, 0.0f, 0xFFu,
                        OPTIX_RAY_FLAG_NONE, 0u, 0u, 0u, q0, q1, q2, q3, q4, q5 );
            if ( q0 == 0u ) { p0 = 0u; break; }
            p2 = q2;
            p1 = q1;
            p3 = q3;
        }
    }

    if ( ( c_params.flags & rtcc::kFlagReorderPost ) != 0u )
        optixReorder();

    if ( ( c_params.flags & rtcc::kFlagPacked8 ) != 0u )
    {
        rtcc::Packed8Result pk{};
        pk.packed = ( p0 != 0u ) ? ( 0x80000000u | ( p1 & 0x7FFFFFFFu ) ) : 0u;
        pk.t      = __uint_as_float( p3 );
        if ( ( c_params.flags & rtcc::kFlagStreamingCache ) != 0u )
            __stcs( reinterpret_cast<float2*>( c_params.results ) + ridx, *reinterpret_cast<float2*>( &pk.packed ) );
        else
            reinterpret_cast<rtcc::Packed8Result*>( c_params.results )[ridx] = pk;
        return;
    }
    if ( ( c_params.flags & rtcc::kFlagMinimalResults ) != 0u )
    {
        rtcc::MinimalResult m{};
        m.hit        = p0;
        m.primId     = p1;
        m.instanceId = p2;
        m.t          = __uint_as_float( p3 );
        if ( ( c_params.flags & rtcc::kFlagStreamingCache ) != 0u )
            __stcs( reinterpret_cast<float4*>( c_params.results ) + ridx, *reinterpret_cast<float4*>( &m.hit ) );
        else
            reinterpret_cast<rtcc::MinimalResult*>( c_params.results )[ridx] = m;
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
    if ( ( c_params.flags & rtcc::kFlagStreamingCache ) != 0u )
    {
        __stcs( reinterpret_cast<float4*>( &c_params.results[ridx] ),
                make_float4( __uint_as_float( out.hit ), __uint_as_float( out.primId ), __uint_as_float( out.instanceId ), __uint_as_float( out.reserved ) ) );
        __stcs( reinterpret_cast<float4*>( &c_params.results[ridx] ) + 1,
                make_float4( out.t, out.baryU, out.baryV, out.reservedF ) );
    }
    else
        c_params.results[ridx] = out;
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