// types.hpp — shared host/device data layouts for RTCoreCompute.
// These structs are the ONLY contract between host submission code and the
// OptiX device programs. Keep them free of OptiX types.
#pragma once
#include <cstdint>

namespace rtcc
{

// One ray to trace. `direction` need not be normalized; t values are in units
// of the direction parameter (hit point = origin + t * direction), matching
// OptiX semantics. Kept 32-byte aligned for coalesced device loads.
struct alignas( 32 ) RayInput
{
    float origin[3];
    float tmin;
    float direction[3];
    float tmax;

    static RayInput make( float ox, float oy, float oz, float dx, float dy, float dz, float tmin_, float tmax_ )
    {
        RayInput r{};
        r.origin[0] = ox; r.origin[1] = oy; r.origin[2] = oz;
        r.direction[0] = dx; r.direction[1] = dy; r.direction[2] = dz;
        r.tmin = tmin_; r.tmax = tmax_;
        return r;
    }
};
static_assert( sizeof( RayInput ) == 32, "RayInput layout" );

// One ray result, written by the ray-generation program from payload values
// produced by the miss/closest-hit programs (fixed-function intersection in
// RT hardware; packaging on SMs). On miss: hit=0, primId/instanceId=0xFFFFFFFF,
// t=-1. baryU/baryV are the hit triangle barycentric coordinates (weights of
// vertex 1 and vertex 2; hit = v0 + u*(v1-v0) + v*(v2-v0)).
struct alignas( 32 ) HitResult
{
    std::uint32_t hit;        // 1 = hit, 0 = miss
    std::uint32_t primId;     // optixGetPrimitiveIndex()
    std::uint32_t instanceId; // optixGetInstanceId()
    std::uint32_t reserved;
    float         t;          // optixGetRayTmax() at closest hit
    float         baryU;
    float         baryV;
    float         reservedF;
};
static_assert( sizeof( HitResult ) == 32, "HitResult layout" );

// Minimal result (16 B/ray): hit + ids + t only, no barycentrics/reserved.
// Selected per launch via LaunchParams::flags bit 0 (kFlagMinimalResults).
// Halves result-write traffic vs HitResult; the measured question of Phase 2
// is whether that bandwidth saving shows up as throughput.
struct alignas( 16 ) MinimalResult
{
    std::uint32_t hit;
    std::uint32_t primId;
    std::uint32_t instanceId;
    float         t;
};
static_assert( sizeof( MinimalResult ) == 16, "MinimalResult layout" );

// Packed result (8 B/ray): packed = hit<<31 | primId (31 bits); t as float.
// On miss packed==0. instanceId is NOT stored (see kFlagPacked8).
struct alignas( 8 ) Packed8Result
{
    std::uint32_t packed;
    float         t;
};
static_assert( sizeof( Packed8Result ) == 8, "Packed8Result layout" );

// Compact ray (24 B): origin+direction only, no tmin/tmax (see kFlagCompactRays).
struct alignas( 8 ) PackedRay24
{
    float origin[3];
    float direction[3];
};
static_assert( sizeof( PackedRay24 ) == 24, "PackedRay24 layout" );

constexpr std::uint32_t kFlagMinimalResults = 1u << 0;
// Bit 3: compact 24B rays (origin+direction only; kernel uses tmin=0, tmax=+inf).
constexpr std::uint32_t kFlagCompactRays = 1u << 3;
// Bit 8: procedural rays generated in-kernel from launch index + params.reserved
// seed (splitmix64). Ray buffer is not read. Only for formula-generated ray sets.
constexpr std::uint32_t kFlagProceduralRays = 1u << 8;
// Bit 9: two-bounce - after first hit, trace a second probe ray at the cell
// named by the first hit's instanceId; result primId=second id, instanceId=first id.
constexpr std::uint32_t kFlagTwoBounce = 1u << 9;
// Bit 10: device chase - loop traces in-kernel following instanceId pointers;
// LaunchParams::reserved carries the hop count (including the first trace).
constexpr std::uint32_t kFlagDeviceChase = 1u << 10;
// Bit 5: streaming cache hints (__ldcs rays / __stcs results).
constexpr std::uint32_t kFlagStreamingCache = 1u << 5;
// Bit 6: optixReorder(hint) before trace (coherence-hint based grouping).
constexpr std::uint32_t kFlagReorderPre = 1u << 6;
// Bit 7: optixReorder() after trace (hit-object based grouping).
constexpr std::uint32_t kFlagReorderPost = 1u << 7;
// Bit 1: packed-8B results (hit<<31 | primId[30:0], t). Drops instanceId and
// barycentrics: only valid for flat-scene prim-only consumers. Checked first.
constexpr std::uint32_t kFlagPacked8 = 1u << 1;
// Bit 11: saturation loop - each thread traces `reserved` procedural rays
// (fixed direction -z, origin derived from launch index) inside one launch,
// writing only a per-thread miss count + checksum (MinimalResult slot).
// Bit 12 selects the origin: clear = outside the saturation triangle
// (x+y>100, misses every primitive), set = inside (hits the closest slab).
constexpr std::uint32_t kFlagSaturationLoop = 1u << 11;
constexpr std::uint32_t kFlagSatHitOrigin   = 1u << 12;
// Bit 13: saturation miss-origin from a per-thread hash (incoherent lanes).
// Bit 14: saturation miss-origin identical for every thread (fully coherent).
constexpr std::uint32_t kFlagSatRandomOrigin = 1u << 13;
constexpr std::uint32_t kFlagSatIdentOrigin  = 1u << 14;
// Bit 15: saturation loop issues 4 independent traces before consuming
// payloads (manual unroll, raygen_sat1.cu only).
// Bit 16: saturation loop uses hit-object traversal (optixTraverse) instead
// of payload optixTrace (raygen_sat1.cu only).
constexpr std::uint32_t kFlagSatUnroll4    = 1u << 15;
constexpr std::uint32_t kFlagSatHitObject  = 1u << 16;
// Bit 17: saturation traces cull front-facing triangles (diagnostic for
// tri-math vs fetch/traversal cost; raygen_sat1.cu only).
constexpr std::uint32_t kFlagSatCullFront  = 1u << 17;
// Bit 18: intersection program atomically increments *(unsigned*)params.rays
// per candidate (raygen_satcust.cu counting validation mode only).
constexpr std::uint32_t kFlagCountCandidates = 1u << 18;
// Bit 2: hit-object trace (DISABLE_CLOSESTHIT, no payload round-trip;
// closest-hit program bound in pipeline but skipped by this path).
constexpr std::uint32_t kFlagHitObject = 1u << 2;

constexpr std::uint32_t kNoId = 0xFFFFFFFFu;

// Launch parameters. Layout-neutral twin of device/params.hpp LaunchParams:
// `handle` is OptixTraversableHandle (a 64-bit device pointer value) on both
// sides. `flags` is reserved for termination-mode experiments (v1: ignored,
// raygen always traces with OPTIX_RAY_FLAG_NONE = true closest hit).
struct alignas( 16 ) LaunchParams
{
    std::uint64_t   handle;
    const RayInput* rays;
    HitResult*      results;
    std::uint32_t   flags;
    std::uint32_t   reserved;
    const std::uint32_t* sortedIdx; // optional indirect index for sorted launches, else nullptr
};
static_assert( sizeof( LaunchParams ) == 48, "LaunchParams layout" ); // 40 used, tail padding from alignas(16)

} // namespace rtcc