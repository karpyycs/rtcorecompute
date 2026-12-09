#pragma once
// GPU radix sort helpers for ray batches (see src/ray_sort.cu).
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "rtcorecompute/types.hpp"

void gpuComputeRayKeys( const rtcc::RayInput* rays, std::uint64_t* keys, std::uint32_t* idx, int n, cudaStream_t stream );
// Sorts (keys, idx) ascending in place. tempStorage must hold
// gpuRadixSortTempBytes(n) bytes (device allocation owned by caller).
void        gpuRadixSortPairs( std::uint64_t* keysInOut, std::uint32_t* idxInOut, void* tempStorage, std::size_t tempBytes,
                               int n, cudaStream_t stream );
std::size_t gpuRadixSortTempBytes( int n );
void        gpuGatherRays( const rtcc::RayInput* src, const std::uint32_t* idx, rtcc::RayInput* dst, int n, cudaStream_t stream );
void        gpuComputeRayKeysVariant( const rtcc::RayInput* rays, std::uint64_t* keys, std::uint32_t* idx, int n, int variant,
                                    cudaStream_t stream );
// Sorted output lands in tempStorage alt buffers: altIdx = (uint32_t*)tempStorage + 2*n (keys are u64).
inline const std::uint32_t* gpuSortAltIdx( const void* tempStorage, int n )
{
    return reinterpret_cast<const std::uint32_t*>( tempStorage ) + 2 * n;
}
void        gpuRadixSortPairsNoCopy( std::uint64_t* keysIn, std::uint32_t* idxIn, void* tempStorage, std::size_t tempBytes,
                                     int n, cudaStream_t stream );
void        gpuComputeRayKeys32( const rtcc::RayInput* rays, std::uint32_t* keys, std::uint32_t* idx, int n, cudaStream_t stream );
inline const std::uint32_t* gpuSortAltIdx32( const void* tempStorage, int n )
{
    return reinterpret_cast<const std::uint32_t*>( tempStorage ) + n;
}
void        gpuRadixSortPairs32NoCopy( std::uint32_t* keysIn, std::uint32_t* idxIn, void* tempStorage, std::size_t tempBytes,
                                       int n, cudaStream_t stream );
std::size_t gpuRadixSortTempBytes32( int n );
void        gpuComputeInverse( const std::uint32_t* idx, std::uint32_t* inv, int n, cudaStream_t stream );
void        gpuGatherResults( const rtcc::HitResult* src, const std::uint32_t* idx, rtcc::HitResult* dst, int n,
                              cudaStream_t stream );