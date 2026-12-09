// Brute-force exact NN (CUDA baseline for nn_demo): one thread per query scans
// all points (xy pairs), returns min squared distance and argmin index.
#include <cuda_runtime.h>
#include <math.h>

__global__ void nnBruteKernel( const float* __restrict__ pts, const float* __restrict__ queries, float* __restrict__ outD,
                               int* __restrict__ outI, int nq, int np )
{
    const int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if ( qi >= nq )
        return;
    const float qx = queries[2 * qi], qy = queries[2 * qi + 1];
    float best = 1e30f;
    int   bi   = -1;
    for ( int i = 0; i < np; ++i )
    {
        const float dx = qx - pts[2 * i], dy = qy - pts[2 * i + 1];
        const float d  = dx * dx + dy * dy;
        if ( d < best ) { best = d; bi = i; }
    }
    outD[qi] = best;
    outI[qi] = bi;
}

void cudaNNBruteLaunch( const float* dPoints, const float* dQueries, float* dDist2, int* dIdx, int nq, int np,
                        cudaStream_t stream )
{
    const int block = 256;
    nnBruteKernel<<<( nq + block - 1 ) / block, block, 0, stream>>>( dPoints, dQueries, dDist2, dIdx, nq, np );
}