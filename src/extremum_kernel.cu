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

void cudaColumnArgmaxLaunch( const float* dVals, float* dMax, int* dRow, int cols, int rows, cudaStream_t stream )
{
    const int block = 256;
    columnArgmaxKernel<<<( cols + block - 1 ) / block, block, 0, stream>>>( dVals, dMax, dRow, cols, rows );
}