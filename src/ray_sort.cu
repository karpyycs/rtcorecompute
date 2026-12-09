// ray_sort.cu — GPU radix sort of rays by (direction octant, origin Morton) key.
// Used to make incoherent ray sets traversal-coherent before an OptiX launch.
// Sorting keys/indices runs on SMs (CUDA); traversal itself stays on RT cores.
#include <cstdint>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include "rtcorecompute/types.hpp"

namespace
{
__device__ __forceinline__ std::uint64_t quant6( float v )
{
    float t = ( v + 10.0f ) / 120.0f;
    t = t < 0.0f ? 0.0f : ( t > 1.0f ? 1.0f : t );
    return static_cast<std::uint64_t>( t * 63.0f );
}

__global__ void computeKeysKernel( const rtcc::RayInput* __restrict__ rays, std::uint64_t* __restrict__ keys,
                                   std::uint32_t* __restrict__ idx, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= n )
        return;
    const rtcc::RayInput r = rays[i];
    const std::uint64_t  x = quant6( r.origin[0] ), y = quant6( r.origin[1] ), z = quant6( r.origin[2] );
    std::uint64_t        m = 0;
    for ( int b = 0; b < 6; ++b )
    {
        m |= ( ( x >> b ) & 1ull ) << ( 3 * b );
        m |= ( ( y >> b ) & 1ull ) << ( 3 * b + 1 );
        m |= ( ( z >> b ) & 1ull ) << ( 3 * b + 2 );
    }
    const std::uint64_t oct =
        static_cast<std::uint64_t>( ( r.direction[0] > 0 ? 4 : 0 ) | ( r.direction[1] > 0 ? 2 : 0 ) | ( r.direction[2] > 0 ? 1 : 0 ) );
    keys[i] = ( oct << 18 ) | m;
    idx[i]  = static_cast<std::uint32_t>( i );
}

__global__ void gatherRaysKernel( const rtcc::RayInput* __restrict__ src, const std::uint32_t* __restrict__ idx,
                                  rtcc::RayInput* __restrict__ dst, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < n )
        dst[i] = src[idx[i]];
}
} // namespace

__global__ void computeInverseKernel( const std::uint32_t* __restrict__ idx, std::uint32_t* __restrict__ inv, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < n )
        inv[idx[i]] = static_cast<std::uint32_t>( i );
}

__global__ void gatherResultsKernel( const rtcc::HitResult* __restrict__ src, const std::uint32_t* __restrict__ idx,
                                     rtcc::HitResult* __restrict__ dst, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < n )
        dst[i] = src[idx[i]];
}
__global__ void computeKeysVariantKernel( const rtcc::RayInput* __restrict__ rays, std::uint64_t* __restrict__ keys,
                                          std::uint32_t* __restrict__ idx, int n, int variant )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= n )
        return;
    const rtcc::RayInput r = rays[i];
    auto q6 = []( float v, float lo, float hi ) {
        float t = ( v - lo ) / ( hi - lo );
        t = t < 0.0f ? 0.0f : ( t > 1.0f ? 1.0f : t );
        return static_cast<std::uint64_t>( t * 63.0f );
    };
    auto morton18 = [&]( float px, float py, float pz ) {
        std::uint64_t x = q6( px, -10.0f, 110.0f ), y = q6( py, -10.0f, 110.0f ), z = q6( pz, -10.0f, 110.0f );
        std::uint64_t m = 0;
        for ( int b = 0; b < 6; ++b )
        {
            m |= ( ( x >> b ) & 1ull ) << ( 3 * b );
            m |= ( ( y >> b ) & 1ull ) << ( 3 * b + 1 );
            m |= ( ( z >> b ) & 1ull ) << ( 3 * b + 2 );
        }
        return m;
    };
    const std::uint64_t oct =
        static_cast<std::uint64_t>( ( r.direction[0] > 0 ? 4 : 0 ) | ( r.direction[1] > 0 ? 2 : 0 ) | ( r.direction[2] > 0 ? 1 : 0 ) );
    std::uint64_t key = 0;
    if ( variant == 1 )
    {
        key = morton18( r.origin[0], r.origin[1], r.origin[2] );
    }
    else if ( variant == 2 )
    {
        key = ( oct << 18 ) | morton18( r.origin[0] + r.direction[0] * 10.0f, r.origin[1] + r.direction[1] * 10.0f,
                                        r.origin[2] + r.direction[2] * 10.0f );
    }
    else if ( variant == 3 )
    {
        // Aila-style interleave of origin and direction bits (6 bits/axis each).
        std::uint64_t ox = q6( r.origin[0], -10.0f, 110.0f ), oy = q6( r.origin[1], -10.0f, 110.0f ), oz = q6( r.origin[2], -10.0f, 110.0f );
        std::uint64_t dx = q6( r.direction[0], -1.0f, 1.0f ), dy = q6( r.direction[1], -1.0f, 1.0f ), dz = q6( r.direction[2], -1.0f, 1.0f );
        std::uint64_t m = 0;
        for ( int b = 0; b < 6; ++b )
        {
            m |= ( ( ox >> b ) & 1ull ) << ( 6 * b );
            m |= ( ( oy >> b ) & 1ull ) << ( 6 * b + 1 );
            m |= ( ( oz >> b ) & 1ull ) << ( 6 * b + 2 );
            m |= ( ( dx >> b ) & 1ull ) << ( 6 * b + 3 );
            m |= ( ( dy >> b ) & 1ull ) << ( 6 * b + 4 );
            m |= ( ( dz >> b ) & 1ull ) << ( 6 * b + 5 );
        }
        key = m;
    }
    else
    {
        key = ( oct << 18 ) | morton18( r.origin[0], r.origin[1], r.origin[2] );
    }
    keys[i] = key;
    idx[i]  = static_cast<std::uint32_t>( i );
}
__global__ void computeKeys32Kernel( const rtcc::RayInput* __restrict__ rays, std::uint32_t* __restrict__ keys,
                                     std::uint32_t* __restrict__ idx, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= n )
        return;
    const rtcc::RayInput r = rays[i];
    auto q6 = []( float v, float lo, float hi ) {
        float t = ( v - lo ) / ( hi - lo );
        t = t < 0.0f ? 0.0f : ( t > 1.0f ? 1.0f : t );
        return static_cast<std::uint32_t>( t * 63.0f );
    };
    const float px = r.origin[0] + r.direction[0] * 10.0f;
    const float py = r.origin[1] + r.direction[1] * 10.0f;
    const float pz = r.origin[2] + r.direction[2] * 10.0f;
    const std::uint32_t x = q6( px, -10.0f, 110.0f ), y = q6( py, -10.0f, 110.0f ), z = q6( pz, -10.0f, 110.0f );
    std::uint32_t m = 0;
    for ( int b = 0; b < 6; ++b )
    {
        m |= ( ( x >> b ) & 1u ) << ( 3 * b );
        m |= ( ( y >> b ) & 1u ) << ( 3 * b + 1 );
        m |= ( ( z >> b ) & 1u ) << ( 3 * b + 2 );
    }
    const std::uint32_t oct =
        static_cast<std::uint32_t>( ( r.direction[0] > 0 ? 4 : 0 ) | ( r.direction[1] > 0 ? 2 : 0 ) | ( r.direction[2] > 0 ? 1 : 0 ) );
    keys[i] = ( oct << 18 ) | m;
    idx[i]  = static_cast<std::uint32_t>( i );
}
void gpuComputeRayKeys( const rtcc::RayInput* rays, std::uint64_t* keys, std::uint32_t* idx, int n, cudaStream_t stream )
{
    // Default key = variant 2 (octant + Morton of ray midpoint origin+dir*10):
    // best launch rate in keyvar benches across two runs (see REPORT_EXTREME).
    const int block = 256;
    computeKeysVariantKernel<<<( n + block - 1 ) / block, block, 0, stream>>>( rays, keys, idx, n, 2 );
}

void gpuRadixSortPairs( std::uint64_t* keysInOut, std::uint32_t* idxInOut, void* tempStorage, std::size_t tempBytes, int n,
                        cudaStream_t stream )
{
    // In-place pair sort via double buffering is handled by CUB ping-pong:
    // sort keysInOut[0..n) -> caller-provided second buffers are encoded by
    // swapping through temp: simplest correct approach used here is
    // SortPairs with distinct in/out buffers managed by the caller through
    // gpuRadixSortPairsPingPong below; this wrapper sorts in place by using
    // tempStorage as the alternate buffers region (caller sized it for
    // 2*(keys+idx) via gpuRadixSortTempBytes).
    auto* altKeys = reinterpret_cast<std::uint64_t*>( tempStorage );
    auto* altIdx  = reinterpret_cast<std::uint32_t*>( altKeys + n );
    void* cubTemp = reinterpret_cast<void*>( altIdx + n );
    std::size_t cubBytes = tempBytes - ( sizeof( std::uint64_t ) * n + sizeof( std::uint32_t ) * n );
    cub::DeviceRadixSort::SortPairs( cubTemp, cubBytes, keysInOut, altKeys, idxInOut, altIdx, n, 0, 64, stream );
    // After one SortPairs call the sorted data lives in the alt buffers;
    // copy back (still on stream, cheap relative to sort passes).
    cudaMemcpyAsync( keysInOut, altKeys, sizeof( std::uint64_t ) * n, cudaMemcpyDefault, stream );
    cudaMemcpyAsync( idxInOut, altIdx, sizeof( std::uint32_t ) * n, cudaMemcpyDefault, stream );
}

std::size_t gpuRadixSortTempBytes( int n )
{
    std::size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs( nullptr, bytes, static_cast<const std::uint64_t*>( nullptr ),
                                     static_cast<std::uint64_t*>( nullptr ), static_cast<const std::uint32_t*>( nullptr ),
                                     static_cast<std::uint32_t*>( nullptr ), n, 0, 64, nullptr );
    return bytes + sizeof( std::uint64_t ) * n + sizeof( std::uint32_t ) * n;
}

void gpuComputeRayKeysVariant( const rtcc::RayInput* rays, std::uint64_t* keys, std::uint32_t* idx, int n, int variant,
                               cudaStream_t stream )
{
    const int block = 256;
    computeKeysVariantKernel<<<( n + block - 1 ) / block, block, 0, stream>>>( rays, keys, idx, n, variant );
}

// No-copyback sort: sorted pairs land in the alt buffers at the front of
// tempStorage ([altKeys n*8][altIdx n*4][cub temp]). Caller reads altIdx via
// gpuSortAltIdx(tempStorage, n). Keys content beyond ordering is unused.
void gpuRadixSortPairsNoCopy( std::uint64_t* keysIn, std::uint32_t* idxIn, void* tempStorage, std::size_t tempBytes, int n,
                              cudaStream_t stream )
{
    auto* altKeys = reinterpret_cast<std::uint64_t*>( tempStorage );
    auto* altIdx  = reinterpret_cast<std::uint32_t*>( altKeys + n );
    void* cubTemp = reinterpret_cast<void*>( altIdx + n );
    std::size_t cubBytes = tempBytes - ( sizeof( std::uint64_t ) * n + sizeof( std::uint32_t ) * n );
    cub::DeviceRadixSort::SortPairs( cubTemp, cubBytes, keysIn, altKeys, idxIn, altIdx, n, 0, 64, stream );
}

void gpuComputeRayKeys32( const rtcc::RayInput* rays, std::uint32_t* keys, std::uint32_t* idx, int n, cudaStream_t stream )
{
    const int block = 256;
    computeKeys32Kernel<<<( n + block - 1 ) / block, block, 0, stream>>>( rays, keys, idx, n );
}

// 32-bit-key no-copyback sort. Temp layout: [altKeys n*4][altIdx n*4][cub temp].
// Sorted indices at gpuSortAltIdx32(tempStorage, n).
void gpuRadixSortPairs32NoCopy( std::uint32_t* keysIn, std::uint32_t* idxIn, void* tempStorage, std::size_t tempBytes, int n,
                                cudaStream_t stream )
{
    auto* altKeys = reinterpret_cast<std::uint32_t*>( tempStorage );
    auto* altIdx  = reinterpret_cast<std::uint32_t*>( altKeys + n );
    void* cubTemp = reinterpret_cast<void*>( altIdx + n );
    std::size_t cubBytes = tempBytes - ( sizeof( std::uint32_t ) * 2 * n );
    cub::DeviceRadixSort::SortPairs( cubTemp, cubBytes, keysIn, altKeys, idxIn, altIdx, n, 0, 21, stream ); // keys are 21-bit by construction
}

std::size_t gpuRadixSortTempBytes32( int n )
{
    std::size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs( nullptr, bytes, static_cast<const std::uint32_t*>( nullptr ),
                                     static_cast<std::uint32_t*>( nullptr ), static_cast<const std::uint32_t*>( nullptr ),
                                     static_cast<std::uint32_t*>( nullptr ), n, 0, 21, nullptr );
    return bytes + sizeof( std::uint32_t ) * 2 * n;
}

void gpuGatherRays( const rtcc::RayInput* src, const std::uint32_t* idx, rtcc::RayInput* dst, int n, cudaStream_t stream )
{
    const int block = 256;
    gatherRaysKernel<<<( n + block - 1 ) / block, block, 0, stream>>>( src, idx, dst, n );
}

void gpuComputeInverse( const std::uint32_t* idx, std::uint32_t* inv, int n, cudaStream_t stream )
{
    const int block = 256;
    computeInverseKernel<<<( n + block - 1 ) / block, block, 0, stream>>>( idx, inv, n );
}

void gpuGatherResults( const rtcc::HitResult* src, const std::uint32_t* idx, rtcc::HitResult* dst, int n, cudaStream_t stream )
{
    const int block = 256;
    gatherResultsKernel<<<( n + block - 1 ) / block, block, 0, stream>>>( src, idx, dst, n );
}