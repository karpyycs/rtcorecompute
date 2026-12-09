// buffer.hpp — RAII GPU buffers. Buffers are grow-only and reusable: the engine
// never allocates per batch in steady state.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

namespace rtcc
{

class RTBuffer
{
  public:
    RTBuffer() = default;
    explicit RTBuffer( std::size_t bytes ) { ensureCapacity( bytes ); }
    ~RTBuffer() { release(); }
    RTBuffer( const RTBuffer& )            = delete;
    RTBuffer& operator=( const RTBuffer& ) = delete;
    RTBuffer( RTBuffer&& o ) noexcept : ptr_( o.ptr_ ), capacity_( o.capacity_ ) { o.ptr_ = nullptr; o.capacity_ = 0; }
    RTBuffer& operator=( RTBuffer&& o ) noexcept
    {
        if ( this != &o ) { release(); ptr_ = o.ptr_; capacity_ = o.capacity_; o.ptr_ = nullptr; o.capacity_ = 0; }
        return *this;
    }

    // Grow-only reservation. Existing contents are not preserved on growth.
    void ensureCapacity( std::size_t bytes );
    void release();

    void*       data() { return ptr_; }
    const void* data() const { return ptr_; }
    template <typename T> T* dataAs() { return static_cast<T*>( ptr_ ); }
    std::size_t capacity() const { return capacity_; }

    // Blocking copies (implicitly synchronize the default/current stream usage
    // via cudaMemcpy on the legacy default stream semantics of the runtime).
    void uploadSync( const void* host, std::size_t bytes );
    void downloadSync( void* host, std::size_t bytes ) const;

    // Stream-ordered async copies. `extentBytes` is clamped to capacity.
    void uploadAsync( const void* host, std::size_t bytes, cudaStream_t stream );
    void downloadAsync( void* host, std::size_t bytes, cudaStream_t stream ) const;

    void fillZeroAsync( std::size_t bytes, cudaStream_t stream );

  private:
    void*       ptr_      = nullptr;
    std::size_t capacity_ = 0;
};

// Pinned (page-locked) host buffer for fast async transfers.
class PinnedBuffer
{
  public:
    PinnedBuffer() = default;
    explicit PinnedBuffer( std::size_t bytes ) { ensureCapacity( bytes ); }
    ~PinnedBuffer() { release(); }
    PinnedBuffer( const PinnedBuffer& )            = delete;
    PinnedBuffer& operator=( const PinnedBuffer& ) = delete;

    void ensureCapacity( std::size_t bytes );
    void release();

    void*       data() { return ptr_; }
    const void* data() const { return ptr_; }
    template <typename T> T* dataAs() { return static_cast<T*>( ptr_ ); }
    std::size_t capacity() const { return capacity_; }

  private:
    void*       ptr_      = nullptr;
    std::size_t capacity_ = 0;
};

} // namespace rtcc