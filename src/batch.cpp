// batch.cpp — see batch.hpp. Timing: submit = host wall around enqueue work,
// gpu = CUDA events bracketing upload+launch on the stream, download = host
// wall around the result transfer. The three are never merged into one number.
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include "rtcorecompute/batch.hpp"
#include "rtccquery/ray_sort.hpp"

namespace rtcc
{
namespace
{
double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}
} // namespace

RayEngine::RayEngine( RTContext& ctx, RTPipeline& pipeline ) : ctx_( ctx ), pipeline_( pipeline ) {}
RayEngine::~RayEngine() = default;

void RayEngine::ensureRayCapacity( std::size_t rays, bool minimal )
{
    rays_.ensureCapacity( rays * sizeof( RayInput ) );
    results_.ensureCapacity( rays * ( minimal ? sizeof( MinimalResult ) : sizeof( HitResult ) ) );
}

void RayEngine::uploadRaysAsync( const RayInput* hostRays, std::size_t count, cudaStream_t stream )
{
    ensureRayCapacity( count );
    rays_.uploadAsync( hostRays, count * sizeof( RayInput ), stream );
}

void RayEngine::launchBatch( OptixTraversableHandle handle, std::size_t count, cudaStream_t stream, std::uint32_t flags )
{
    LaunchParams params{};
    params.handle  = static_cast<std::uint64_t>( handle );
    params.rays    = rayDevicePtr();
    params.results = resultDevicePtr();
    params.flags   = flags;
    params.reserved = 0;
    pipeline_.launch( stream, params, static_cast<unsigned int>( count ) );
}

void RayEngine::downloadResultsSync( HitResult* hostOut, std::size_t count )
{
    results_.downloadSync( hostOut, count * sizeof( HitResult ) );
}

void RayEngine::downloadMinimalSync( MinimalResult* hostOut, std::size_t count )
{
    results_.downloadSync( hostOut, count * sizeof( MinimalResult ) );
}

void RayEngine::downloadPackedSync( Packed8Result* hostOut, std::size_t count )
{
    results_.downloadSync( hostOut, count * sizeof( Packed8Result ) );
}

RayEngine::Submission RayEngine::submit( OptixTraversableHandle handle, const RayInput* hostRays, std::size_t count, std::uint32_t flags )
{
    if ( inFlight_ )
        throw std::runtime_error( "RayEngine::submit: a submission is already in flight (v1 is single-submission)" );
    ensureRayCapacity( count );
    Submission sub;
    sub.count = count;
    checkCuda( cudaEventCreate( &sub.startEvent ), "cudaEventCreate(start)" );
    checkCuda( cudaEventCreate( &sub.endEvent ), "cudaEventCreate(end)" );

    const auto t0 = std::chrono::steady_clock::now();
    const CUstream stream = ctx_.stream();
    checkCuda( cudaEventRecord( sub.startEvent, stream ), "cudaEventRecord(start)" );
    uploadRaysAsync( hostRays, count, stream );
    launchBatch( handle, count, stream, flags );
    checkCuda( cudaEventRecord( sub.endEvent, stream ), "cudaEventRecord(end)" );
    lastStats_.submitMs = wallMs( t0 );
    lastStats_.rays     = count;
    sub.active          = true;
    inFlight_           = true;
    return sub;
}

void RayEngine::wait( Submission& sub )
{
    if ( !sub.active )
        return;
    checkCuda( cudaEventSynchronize( sub.endEvent ), "cudaEventSynchronize" );
    float ms = 0.0f;
    checkCuda( cudaEventElapsedTime( &ms, sub.startEvent, sub.endEvent ), "cudaEventElapsedTime" );
    lastStats_.gpuMs = ms;
    cudaEventDestroy( sub.startEvent );
    cudaEventDestroy( sub.endEvent );
    sub.startEvent = sub.endEvent = nullptr;
    sub.active                    = false;
    inFlight_                     = false;
}

void RayEngine::retrieve( Submission& sub, HitResult* hostOut )
{
    const std::size_t count = sub.count;
    if ( sub.active )
        wait( sub );
    const auto t0 = std::chrono::steady_clock::now();
    staging_.ensureCapacity( count * sizeof( HitResult ) );
    const CUstream stream = ctx_.stream();
    results_.downloadAsync( staging_.data(), count * sizeof( HitResult ), stream );
    checkCuda( cudaStreamSynchronize( stream ), "cudaStreamSynchronize(retrieve)" );
    std::memcpy( hostOut, staging_.data(), count * sizeof( HitResult ) );
    lastStats_.downloadMs = wallMs( t0 );
}

BatchStats RayEngine::executeSync( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<HitResult>& out )
{
    const auto t0    = std::chrono::steady_clock::now();
    out.resize( rays.size() );
    Submission sub = submit( handle, rays.data(), rays.size() );
    wait( sub );
    const auto td = std::chrono::steady_clock::now();
    downloadResultsSync( out.data(), rays.size() );
    lastStats_.downloadMs = wallMs( td );
    lastStats_.totalMs    = wallMs( t0 );
    return lastStats_;
}

BatchStats RayEngine::executeSyncMinimal( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<MinimalResult>& out )
{
    const auto t0 = std::chrono::steady_clock::now();
    out.resize( rays.size() );
    ensureRayCapacity( rays.size(), true );
    Submission sub = submit( handle, rays.data(), rays.size(), kFlagMinimalResults );
    wait( sub );
    const auto td = std::chrono::steady_clock::now();
    downloadMinimalSync( out.data(), rays.size() );
    lastStats_.downloadMs = wallMs( td );
    lastStats_.totalMs    = wallMs( t0 );
    return lastStats_;
}

BatchStats RayEngine::executeSyncPacked8( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<Packed8Result>& out )
{
    const auto t0 = std::chrono::steady_clock::now();
    out.resize( rays.size() );
    ensureRayCapacity( rays.size(), true );
    Submission sub = submit( handle, rays.data(), rays.size(), kFlagPacked8 );
    wait( sub );
    const auto td = std::chrono::steady_clock::now();
    downloadPackedSync( out.data(), rays.size() );
    lastStats_.downloadMs = wallMs( td );
    lastStats_.totalMs    = wallMs( t0 );
    return lastStats_;
}

BatchStats RayEngine::executeSyncSorted( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<HitResult>& out )
{
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t n = rays.size();
    out.resize( n );
    ensureRayCapacity( n );
    sortKeys_.ensureCapacity( n * sizeof( std::uint32_t ) ); // 32-bit keys (21-bit key space)
    sortIdx_.ensureCapacity( n * sizeof( std::uint32_t ) );
    sortInv_.ensureCapacity( n * sizeof( std::uint32_t ) );
    sortTmp_.ensureCapacity( gpuRadixSortTempBytes32( static_cast<int>( n ) ) );
    sortedRays_.ensureCapacity( n * sizeof( RayInput ) );
    sortedResults_.ensureCapacity( n * sizeof( HitResult ) );

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
    checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
    const CUstream stream = ctx_.stream();
    const auto            ts = std::chrono::steady_clock::now();
    checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
    rays_.uploadAsync( rays.data(), n * sizeof( RayInput ), stream );
    gpuComputeRayKeys32( rayDevicePtr(), sortKeys_.dataAs<std::uint32_t>(), sortIdx_.dataAs<std::uint32_t>(),
                         static_cast<int>( n ), stream );
    gpuRadixSortPairs32NoCopy( sortKeys_.dataAs<std::uint32_t>(), sortIdx_.dataAs<std::uint32_t>(), sortTmp_.data(),
                               sortTmp_.capacity(), static_cast<int>( n ), stream );
    const std::uint32_t* sortedIdx = gpuSortAltIdx32( sortTmp_.data(), static_cast<int>( n ) );
    gpuGatherRays( rayDevicePtr(), sortedIdx, sortedRays_.dataAs<RayInput>(), static_cast<int>( n ), stream );
    LaunchParams params{};
    params.handle  = static_cast<std::uint64_t>( handle );
    params.rays    = sortedRays_.dataAs<RayInput>();
    params.results = resultDevicePtr();
    pipeline_.launch( stream, params, static_cast<unsigned int>( n ) );
    gpuComputeInverse( sortedIdx, sortInv_.dataAs<std::uint32_t>(), static_cast<int>( n ), stream );
    gpuGatherResults( resultDevicePtr(), sortInv_.dataAs<std::uint32_t>(), sortedResults_.dataAs<HitResult>(),
                      static_cast<int>( n ), stream );
    checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
    lastStats_.submitMs = wallMs( ts );
    checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize(sorted)" );
    float gpuMs = 0.f;
    checkCuda( cudaEventElapsedTime( &gpuMs, e0, e1 ), "cudaEventElapsedTime(sorted)" );
    lastStats_.gpuMs = gpuMs;
    cudaEventDestroy( e0 );
    cudaEventDestroy( e1 );
    const auto td = std::chrono::steady_clock::now();
    sortedResults_.downloadSync( out.data(), n * sizeof( HitResult ) );
    lastStats_.downloadMs = wallMs( td );
    lastStats_.totalMs    = wallMs( t0 );
    lastStats_.rays       = n;
    return lastStats_;
}

} // namespace rtcc