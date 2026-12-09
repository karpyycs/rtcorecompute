// cuda_query.cu — brute-force CUDA ray/triangle reference kernel (Moller-Trumbore,
// closest hit). This is the comparison baseline for the RT-Core query engine;
// it is NOT part of the RT path and its results are never presented as such.
#include <cuda_runtime.h>
#include <math.h>
#include "rtcorecompute/types.hpp"

__device__ __forceinline__ float3 sub3( const float3& a, const float3& b )
{
    return make_float3( a.x - b.x, a.y - b.y, a.z - b.z );
}
__device__ __forceinline__ float dot3( const float3& a, const float3& b ) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross3( const float3& a, const float3& b )
{
    return make_float3( a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x );
}

__global__ void cudaRaycastKernel( const float* __restrict__ verts, const rtcc::RayInput* __restrict__ rays,
                                   rtcc::HitResult* __restrict__ out, int rayCount, int triCount )
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ( idx >= rayCount )
        return;
    const rtcc::RayInput r = rays[idx];
    const float3         o = make_float3( r.origin[0], r.origin[1], r.origin[2] );
    const float3         d = make_float3( r.direction[0], r.direction[1], r.direction[2] );

    float best = 1e30f, bu = 0.f, bv = 0.f;
    int   bprim = -1;
    for ( int t = 0; t < triCount; ++t )
    {
        const float* v = verts + static_cast<std::size_t>( t ) * 9;
        const float3 v0 = make_float3( v[0], v[1], v[2] );
        const float3 v1 = make_float3( v[3], v[4], v[5] );
        const float3 v2 = make_float3( v[6], v[7], v[8] );
        const float3 e1 = sub3( v1, v0 );
        const float3 e2 = sub3( v2, v0 );
        const float3 p  = cross3( d, e2 );
        const float  det = dot3( e1, p );
        if ( det > -1e-12f && det < 1e-12f )
            continue;
        const float invDet = 1.0f / det;
        const float3 tv = sub3( o, v0 );
        const float  u  = dot3( tv, p ) * invDet;
        if ( u < 0.0f || u > 1.0f )
            continue;
        const float3 q = cross3( tv, e1 );
        const float  vv = dot3( d, q ) * invDet;
        if ( vv < 0.0f || u + vv > 1.0f )
            continue;
        const float tval = dot3( e2, q ) * invDet;
        if ( tval < r.tmin || tval > r.tmax || tval >= best )
            continue;
        best  = tval;
        bu    = u;
        bv    = vv;
        bprim = t;
    }

    rtcc::HitResult h{};
    if ( bprim >= 0 )
    {
        h.hit = 1u; h.primId = static_cast<unsigned int>( bprim ); h.instanceId = 0u; h.t = best; h.baryU = bu; h.baryV = bv;
    }
    else
    {
        h.hit = 0u; h.primId = rtcc::kNoId; h.instanceId = rtcc::kNoId; h.t = -1.0f; h.baryU = 0.f; h.baryV = 0.f;
    }
    out[idx] = h;
}

// Random gather baseline for payload_demo: out[i] = vals[cells[i]].
__global__ void gatherU64Kernel( const unsigned long long* __restrict__ vals, const int* __restrict__ cells,
                                 unsigned long long* __restrict__ out, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < n )
        out[i] = vals[cells[i]];
}

void cudaGatherU64Launch( const unsigned long long* dVals, const int* dCells, unsigned long long* dOut, int n,
                          cudaStream_t stream )
{
    const int block = 256;
    gatherU64Kernel<<<( n + block - 1 ) / block, block, 0, stream>>>( dVals, dCells, dOut, n );
}

// Dependent pointer chase: thread c follows nxt[] for steps iterations.
__global__ void chaseKernel( const int* __restrict__ nxt, const int* __restrict__ starts, int* __restrict__ finals,
                             int nChains, int steps )
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if ( tid >= nChains )
        return;
    int cur = starts[tid];
    for ( int s = 0; s < steps; ++s )
        cur = nxt[cur];
    finals[tid] = cur;
}

void cudaChaseLaunch( const int* dNext, const int* dStarts, int* dFinals, int nChains, int steps, cudaStream_t stream )
{
    chaseKernel<<<( nChains + 255 ) / 256, 256, 0, stream>>>( dNext, dStarts, dFinals, nChains, steps );
}

// Two dependent gathers: a = nxt[starts[i]]; b = nxt[a].
__global__ void twoHopKernel( const int* __restrict__ nxt, const int* __restrict__ starts, int* __restrict__ outA,
                              int* __restrict__ outB, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= n )
        return;
    const int a = nxt[starts[i]];
    outA[i] = a;
    outB[i] = nxt[a];
}

void cudaTwoHopLaunch( const int* dNext, const int* dStarts, int* dA, int* dB, int n, cudaStream_t stream )
{
    const int block = 256;
    twoHopKernel<<<( n + block - 1 ) / block, block, 0, stream>>>( dNext, dStarts, dA, dB, n );
}

// One BFS level over CSR: expand frontierIn nodes, mark unvisited neighbors
// into frontierOut (atomic counter at outCount[0]).
__global__ void bfsLevelKernel( const int* __restrict__ offsets, const int* __restrict__ neighbors,
                                const int* __restrict__ frontierIn, int frontierSize, int* __restrict__ visited,
                                int* __restrict__ frontierOut, int* __restrict__ outCount )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i >= frontierSize )
        return;
    const int node = frontierIn[i];
    for ( int e = offsets[node]; e < offsets[node + 1]; ++e )
    {
        const int nb = neighbors[e];
        if ( atomicExch( &visited[nb], 1 ) == 0 )
        {
            const int pos = atomicAdd( outCount, 1 );
            frontierOut[pos] = nb;
        }
    }
}

void cudaBfsLevelLaunch( const int* dOffsets, const int* dNeighbors, const int* dFrontierIn, int frontierSize,
                         int* dVisited, int* dFrontierOut, int* dOutCount, cudaStream_t stream )
{
    cudaMemsetAsync( dOutCount, 0, sizeof( int ), stream );
    const int block = 256;
    bfsLevelKernel<<<( frontierSize + block - 1 ) / block, block, 0, stream>>>(
        dOffsets, dNeighbors, dFrontierIn, frontierSize, dVisited, dFrontierOut, dOutCount );
}

void cudaRaycastLaunch( const float* dVerts, const rtcc::RayInput* dRays, rtcc::HitResult* dOut, int rayCount,
                        int triCount, cudaStream_t stream )
{
    const int block = 256;
    const int grid  = ( rayCount + block - 1 ) / block;
    cudaRaycastKernel<<<grid, block, 0, stream>>>( dVerts, dRays, dOut, rayCount, triCount );
}