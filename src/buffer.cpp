#include <stdexcept>
#include <string>
#include "rtcorecompute/buffer.hpp"
#include "rtcorecompute/context.hpp"

namespace rtcc
{

void RTBuffer::ensureCapacity( std::size_t bytes )
{
    if ( bytes <= capacity_ )
        return;
    if ( ptr_ )
        checkCuda( cudaFree( ptr_ ), "cudaFree(RTBuffer grow)" );
    checkCuda( cudaMalloc( &ptr_, bytes ), "cudaMalloc(RTBuffer)" );
    capacity_ = bytes;
}

void RTBuffer::release()
{
    if ( ptr_ )
    {
        cudaFree( ptr_ );
        ptr_ = nullptr;
        capacity_ = 0;
    }
}

static void checkExtent( std::size_t bytes, std::size_t capacity, const char* what )
{
    if ( bytes > capacity )
        throw std::runtime_error( std::string( what ) + ": extent " + std::to_string( bytes ) +
                                  " exceeds capacity " + std::to_string( capacity ) );
}

void RTBuffer::uploadSync( const void* host, std::size_t bytes )
{
    checkExtent( bytes, capacity_, "RTBuffer::uploadSync" );
    if ( bytes )
        checkCuda( cudaMemcpy( ptr_, host, bytes, cudaMemcpyHostToDevice ), "cudaMemcpy H2D" );
}

void RTBuffer::downloadSync( void* host, std::size_t bytes ) const
{
    checkExtent( bytes, capacity_, "RTBuffer::downloadSync" );
    if ( bytes )
        checkCuda( cudaMemcpy( host, ptr_, bytes, cudaMemcpyDeviceToHost ), "cudaMemcpy D2H" );
}

void RTBuffer::uploadAsync( const void* host, std::size_t bytes, cudaStream_t stream )
{
    checkExtent( bytes, capacity_, "RTBuffer::uploadAsync" );
    if ( bytes )
        checkCuda( cudaMemcpyAsync( ptr_, host, bytes, cudaMemcpyHostToDevice, stream ), "cudaMemcpyAsync H2D" );
}

void RTBuffer::downloadAsync( void* host, std::size_t bytes, cudaStream_t stream ) const
{
    checkExtent( bytes, capacity_, "RTBuffer::downloadAsync" );
    if ( bytes )
        checkCuda( cudaMemcpyAsync( host, ptr_, bytes, cudaMemcpyDeviceToHost, stream ), "cudaMemcpyAsync D2H" );
}

void RTBuffer::fillZeroAsync( std::size_t bytes, cudaStream_t stream )
{
    checkExtent( bytes, capacity_, "RTBuffer::fillZeroAsync" );
    if ( bytes )
        checkCuda( cudaMemsetAsync( ptr_, 0, bytes, stream ), "cudaMemsetAsync" );
}

void PinnedBuffer::ensureCapacity( std::size_t bytes )
{
    if ( bytes <= capacity_ )
        return;
    if ( ptr_ )
        checkCuda( cudaFreeHost( ptr_ ), "cudaFreeHost(PinnedBuffer grow)" );
    checkCuda( cudaMallocHost( &ptr_, bytes ), "cudaMallocHost(PinnedBuffer)" );
    capacity_ = bytes;
}

void PinnedBuffer::release()
{
    if ( ptr_ )
    {
        cudaFreeHost( ptr_ );
        ptr_ = nullptr;
        capacity_ = 0;
    }
}

} // namespace rtcc