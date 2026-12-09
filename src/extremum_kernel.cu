// Column argmax over a flat values table (cols x rows, row-major per column):
// one thread per column scans its row. Natural CUDA formulation baseline.
#include <cuda_runtime.h>

__global__ void columnArgmaxKernel( const float* __restrict__ vals, float* __restrict__ outMax, int* __restrict__ outRow,
                                    int cols, int rows )
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if ( c >= cols )
        return;
    const float* col = vals + static_cast<long long>( c ) * rows;
    float best = col[0];
    int   br   = 0;
    for ( int r = 1; r < rows; ++r )
    {
        if ( col[r] > best ) { best = col[r]; br = r; }
    }
    outMax[c] = best;
    outRow[c] = br;
}

// Top-K per column (K<=8 in registers): insertion into small local arrays.
__global__ void topKKernel( const float* __restrict__ vals, int* __restrict__ out, int cols, int rows, int K )
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if ( c >= cols )
        return;
    const float* col = vals + static_cast<long long>( c ) * rows;
    float bestVal[8];
    int   bestIdx[8];
    for ( int k = 0; k < K; ++k ) { bestVal[k] = -1.0f; bestIdx[k] = -1; }
    for ( int r = 0; r < rows; ++r )
    {
        const float v = col[r];
        if ( v > bestVal[K - 1] )
        {
            int p = K - 1;
            while ( p > 0 && bestVal[p - 1] < v )
            {
                bestVal[p] = bestVal[p - 1];
                bestIdx[p] = bestIdx[p - 1];
                --p;
            }
            bestVal[p] = v;
            bestIdx[p] = r;
        }
    }
    for ( int k = 0; k < K; ++k ) out[static_cast<long long>( c ) * K + k] = bestIdx[k];
}

void cudaTopKLaunch( const float* dVals, int* dOut, int cols, int rows, int K, cudaStream_t stream )
{
    const int block = 256;
    topKKernel<<<( cols + block - 1 ) / block, block, 0, stream>>>( dVals, dOut, cols, rows, K );
}

void cudaColumnArgmaxLaunch( const float* dVals, float* dMax, int* dRow, int cols, int rows, cudaStream_t stream )
{
    const int block = 256;
    columnArgmaxKernel<<<( cols + block - 1 ) / block, block, 0, stream>>>( dVals, dMax, dRow, cols, rows );
}