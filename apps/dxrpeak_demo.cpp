// dxrpeak_demo.cpp — DXR inline RayQuery saturation via D3D12 (distinct
// driver traversal path from OptiX and Vulkan). Same exact-count trisat
// construction: N huge diagonal triangles stacked in z; miss rays
// (x+y>100) lie inside every triangle AABB and miss every triangle, so
// each ray performs exactly N hardware ray-triangle tests and commits no
// intersection (validated per thread). Device-side loop in HLSL:
// procedural origins, `loops` inline traces/thread. Timing: D3D12
// timestamp query heap around reps dispatches.
#define WIN32_LEAN_AND_MEAN 1
#define NOMINMAX 1
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <nvml.h>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

using Microsoft::WRL::ComPtr;

static void hrCheck( HRESULT hr, const char* what )
{
    if ( FAILED( hr ) )
    {
        char buf[256];
        std::snprintf( buf, sizeof( buf ), "%s: HRESULT 0x%08lX", what, static_cast<unsigned long>( hr ) );
        throw std::runtime_error( buf );
    }
}

namespace
{
double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}

struct ClockSampler
{
    std::atomic<bool> stop { false };
    std::vector<unsigned int> smMHz;
    nvmlDevice_t device = nullptr;
    bool available = false;
    void start()
    {
        if ( nvmlInit() != NVML_SUCCESS ) return;
        if ( nvmlDeviceGetHandleByIndex( 0, &device ) != NVML_SUCCESS ) return;
        available = true;
        stop.store( false );
    }
    void run()
    {
        while ( !stop.load() )
        {
            unsigned int v = 0;
            if ( nvmlDeviceGetClock( device, NVML_CLOCK_SM, NVML_CLOCK_ID_CURRENT, &v ) == NVML_SUCCESS ) smMHz.push_back( v );
            std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
        }
    }
    static double avg( const std::vector<unsigned int>& v )
    {
        if ( v.empty() ) return 0.0;
        double s = 0.0;
        for ( unsigned int x : v ) s += x;
        return s / static_cast<double>( v.size() );
    }
};
} // namespace

int main( int argc, char** argv )
{
    try
    {
        const long long nTri    = argc > 1 ? std::atoll( argv[1] ) : 262144;
        long long       threads = argc > 2 ? std::atoll( argv[2] ) : 65536;
        const long long loops   = argc > 3 ? std::atoll( argv[3] ) : 1;
        const long long reps    = argc > 4 ? std::atoll( argv[4] ) : 2;
        threads = ( threads / 256 ) * 256;
        if ( threads <= 0 || nTri <= 0 ) { std::fprintf( stderr, "bad args\n" ); return 2; }

        ComPtr<IDXGIFactory6> factory;
        hrCheck( CreateDXGIFactory2( 0, IID_PPV_ARGS( &factory ) ), "CreateDXGIFactory2" );
        ComPtr<IDXGIAdapter1> adapter;
        for ( UINT i = 0;; ++i )
        {
            ComPtr<IDXGIAdapter1> cand;
            if ( factory->EnumAdapters1( i, &cand ) == DXGI_ERROR_NOT_FOUND ) break;
            DXGI_ADAPTER_DESC1 desc{};
            hrCheck( cand->GetDesc1( &desc ), "GetDesc1" );
            if ( desc.VendorId == 0x10DE ) { adapter = cand; break; }
            if ( !adapter ) adapter = cand;
        }
        if ( !adapter ) throw std::runtime_error( "no DXGI adapter" );
        ComPtr<ID3D12Device> device;
        for ( D3D_FEATURE_LEVEL fl : { D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 } )
        {
            if ( SUCCEEDED( D3D12CreateDevice( adapter.Get(), fl, IID_PPV_ARGS( &device ) ) ) ) break;
        }
        if ( !device ) throw std::runtime_error( "D3D12CreateDevice failed" );
        {
            D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts{};
            HRESULT hr = device->CheckFeatureSupport( D3D12_FEATURE_D3D12_OPTIONS5, &opts, sizeof( opts ) );
            std::printf( "DXR tier query hr=0x%08lX tier=%d (10=DXR1.0, 11=1.1 inline-capable, 12=1.2)\n",
                         static_cast<unsigned long>( hr ), static_cast<int>( opts.RaytracingTier ) );
            std::fflush( stdout );
        }

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        ComPtr<ID3D12CommandQueue> queue;
        hrCheck( device->CreateCommandQueue( &qd, IID_PPV_ARGS( &queue ) ), "CreateCommandQueue" );
        ComPtr<ID3D12CommandAllocator> alloc;
        hrCheck( device->CreateCommandAllocator( D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS( &alloc ) ), "CreateCommandAllocator" );
        ComPtr<ID3D12GraphicsCommandList> list;
        hrCheck( device->CreateCommandList( 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS( &list ) ), "CreateCommandList" );
        ComPtr<ID3D12Device5> device5;
        hrCheck( device.As( &device5 ), "QueryInterface ID3D12Device5" );
        ComPtr<ID3D12GraphicsCommandList4> list4;
        hrCheck( list.As( &list4 ), "QueryInterface ID3D12GraphicsCommandList4" );
        ComPtr<ID3D12Fence> fence;
        hrCheck( device->CreateFence( 0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS( &fence ) ), "CreateFence" );
        std::uint64_t fenceValue = 0;
        auto submitAndWait = [&]() {
            hrCheck( list->Close(), "Close" );
            ID3D12CommandList* lists[1] = { list.Get() };
            queue->ExecuteCommandLists( 1, lists );
            ++fenceValue;
            hrCheck( queue->Signal( fence.Get(), fenceValue ), "Signal" );
            HANDLE ev = CreateEventA( nullptr, FALSE, FALSE, nullptr );
            hrCheck( fence->SetEventOnCompletion( fenceValue, ev ), "SetEventOnCompletion" );
            WaitForSingleObject( ev, INFINITE );
            CloseHandle( ev );
            hrCheck( alloc->Reset(), "AllocReset" );
            hrCheck( list->Reset( alloc.Get(), nullptr ), "ListReset" );
        };

        auto makeBuffer = [&]( std::uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                              D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE, UINT64 align = 0 ) {
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = heap;
            hp.CreationNodeMask = 1;
            hp.VisibleNodeMask = 1;
            D3D12_RESOURCE_DESC rd{};
            rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rd.Alignment = align;
            rd.Width = align ? ( ( bytes + align - 1 ) / align ) * align : bytes;
            rd.Height = 1;
            rd.DepthOrArraySize = 1;
            rd.MipLevels = 1;
            rd.Format = DXGI_FORMAT_UNKNOWN;
            rd.SampleDesc.Count = 1;
            rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            rd.Flags = flags;
            ComPtr<ID3D12Resource> res;
            hrCheck( device->CreateCommittedResource( &hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS( &res ) ), "CreateCommittedResource" );
            return res;
        };

        const auto buildT0 = std::chrono::steady_clock::now();
        // Vertex buffer (trisat soup, UPLOAD).
        std::vector<float> verts( static_cast<std::size_t>( nTri ) * 9 );
        for ( long long t = 0; t < nTri; ++t )
        {
            const float z = -0.01f * static_cast<float>( t );
            float* v = &verts[static_cast<std::size_t>( t ) * 9];
            v[0] = 0.f; v[1] = 0.f; v[2] = z; v[3] = 100.f; v[4] = 0.f; v[5] = z; v[6] = 0.f; v[7] = 100.f; v[8] = z;
        }
        ComPtr<ID3D12Resource> vertBuf = makeBuffer( verts.size() * sizeof( float ), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ );
        {
            void* p = nullptr;
            hrCheck( vertBuf->Map( 0, nullptr, &p ), "Map verts" );
            std::memcpy( p, verts.data(), verts.size() * sizeof( float ) );
            vertBuf->Unmap( 0, nullptr );
        }
        const D3D12_GPU_VIRTUAL_ADDRESS vertVA = vertBuf->GetGPUVirtualAddress();

        auto buildAS = [&]( D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE type, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputsIn ) {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
            device5->GetRaytracingAccelerationStructurePrebuildInfo( &inputsIn, &info );
            ComPtr<ID3D12Resource> result = makeBuffer( info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                0 /*align*/ );
            ComPtr<ID3D12Resource> scratch = makeBuffer( info.ScratchDataSizeInBytes ? info.ScratchDataSizeInBytes : 1, D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                0 /*align*/ );
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{};
            desc.DestAccelerationStructureData = result->GetGPUVirtualAddress();
            desc.Inputs = inputsIn;
            desc.SourceAccelerationStructureData = 0;
            desc.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
            list4->BuildRaytracingAccelerationStructure( &desc, 0, nullptr );
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
            barrier.UAV.pResource = result.Get();
            list->ResourceBarrier( 1, &barrier );
            struct Built { ComPtr<ID3D12Resource> result; ComPtr<ID3D12Resource> scratch; std::uint64_t bytes = 0; D3D12_GPU_VIRTUAL_ADDRESS va = 0; };
            Built b{ result, scratch, info.ResultDataMaxSizeInBytes, result->GetGPUVirtualAddress() };
            return b;
        };

        // BLAS.
        D3D12_RAYTRACING_GEOMETRY_DESC geomDesc{};
        geomDesc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        geomDesc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        geomDesc.Triangles.Transform3x4 = 0;
        geomDesc.Triangles.IndexFormat = DXGI_FORMAT_UNKNOWN;
        geomDesc.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        geomDesc.Triangles.IndexCount = 0;
        geomDesc.Triangles.VertexCount = static_cast<UINT>( nTri * 3 );
        geomDesc.Triangles.IndexBuffer = 0;
        geomDesc.Triangles.VertexBuffer = { vertVA, sizeof( float ) * 3 };
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS blasInputs{};
        blasInputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        blasInputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        blasInputs.NumDescs = 1;
        blasInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        blasInputs.pGeometryDescs = &geomDesc;
        auto blas = buildAS( D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL, blasInputs );
        submitAndWait();

        // TLAS: one identity instance of BLAS.
        ComPtr<ID3D12Resource> instBuf = makeBuffer( sizeof( D3D12_RAYTRACING_INSTANCE_DESC ), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ );
        {
            D3D12_RAYTRACING_INSTANCE_DESC inst{};
            inst.Transform[0][0] = 1.f; inst.Transform[1][1] = 1.f; inst.Transform[2][2] = 1.f;
            inst.InstanceID = 0;
            inst.InstanceMask = 0xFF;
            inst.InstanceContributionToHitGroupIndex = 0;
            inst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
            inst.AccelerationStructure = blas.va;
            void* p = nullptr;
            hrCheck( instBuf->Map( 0, nullptr, &p ), "Map inst" );
            std::memcpy( p, &inst, sizeof( inst ) );
            instBuf->Unmap( 0, nullptr );
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlasInputs{};
        tlasInputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        tlasInputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        tlasInputs.NumDescs = 1;
        tlasInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        tlasInputs.InstanceDescs = instBuf->GetGPUVirtualAddress();
        auto tlas = buildAS( D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, tlasInputs );
        submitAndWait();
        const double buildMs = wallMs( buildT0 );
        std::printf( "BLAS %lluB TLAS %lluB build wall %.1f ms (excluded)\n",
                     (unsigned long long)blas.bytes, (unsigned long long)tlas.bytes, buildMs );

        // Output + readback + CBV + timestamp buffer.
        ComPtr<ID3D12Resource> outBuf = makeBuffer( static_cast<std::uint64_t>( threads ) * 16, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS );
        ComPtr<ID3D12Resource> readback = makeBuffer( static_cast<std::uint64_t>( threads ) * 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST );
        ComPtr<ID3D12Resource> cbvBuf = makeBuffer( sizeof( std::uint32_t ), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ );
        {
            void* p = nullptr;
            hrCheck( cbvBuf->Map( 0, nullptr, &p ), "Map cbv" );
            *static_cast<std::uint32_t*>( p ) = static_cast<std::uint32_t>( loops );
            cbvBuf->Unmap( 0, nullptr );
        }
        ComPtr<ID3D12Resource> tsBuf = makeBuffer( 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST );
        ComPtr<ID3D12QueryHeap> tsHeap;
        {
            D3D12_QUERY_HEAP_DESC qhd{};
            qhd.Type  = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            qhd.Count = 2;
            hrCheck( device->CreateQueryHeap( &qhd, IID_PPV_ARGS( &tsHeap ) ), "CreateQueryHeap" );
        }
        std::uint64_t tsFreq = 0;
        hrCheck( queue->GetTimestampFrequency( &tsFreq ), "GetTimestampFrequency" );

        // Root signature: [0] SRV t0 (TLAS), [1] UAV table u0 (output), [2] CBV b0 (loops).
        D3D12_DESCRIPTOR_RANGE uavRange{};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 1;
        uavRange.BaseShaderRegister = 0;
        uavRange.RegisterSpace = 0;
        uavRange.OffsetInDescriptorsFromTableStart = 0;
        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[0].Descriptor.ShaderRegister = 0;
        params[0].Descriptor.RegisterSpace = 0;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable.NumDescriptorRanges = 1;
        params[1].DescriptorTable.pDescriptorRanges = &uavRange;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[2].Descriptor.ShaderRegister = 0;
        params[2].Descriptor.RegisterSpace = 0;
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = 3;
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 0;
        rsDesc.pStaticSamplers = nullptr;
        rsDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComPtr<ID3DBlob> rsBlob, rsErr;
        hrCheck( D3D12SerializeRootSignature( &rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &rsErr ), "SerializeRootSignature" );
        ComPtr<ID3D12RootSignature> rootSig;
        hrCheck( device->CreateRootSignature( 0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS( &rootSig ) ), "CreateRootSignature" );

        // Descriptor heap + UAV.
        D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
        heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heapDesc.NumDescriptors = 2;
        heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        ComPtr<ID3D12DescriptorHeap> heap;
        hrCheck( device->CreateDescriptorHeap( &heapDesc, IID_PPV_ARGS( &heap ) ), "CreateDescriptorHeap" );
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
            uav.Format = DXGI_FORMAT_UNKNOWN;
            uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            uav.Buffer.FirstElement = 0;
            uav.Buffer.NumElements = static_cast<UINT>( threads * 4 );
            uav.Buffer.StructureByteStride = sizeof( std::uint32_t );
            device->CreateUnorderedAccessView( outBuf.Get(), nullptr, &uav, heap->GetCPUDescriptorHandleForHeapStart() );
        }

        // DXIL blob.
        std::vector<char> dxil;
        {
            char exePath[MAX_PATH] = {};
            GetModuleFileNameA( nullptr, exePath, MAX_PATH );
            std::string p( exePath );
            p = p.substr( 0, p.find_last_of( "\\/" ) + 1 ) + "dxrpeak.dxil";
            std::ifstream in( p, std::ios::binary | std::ios::ate );
            if ( !in ) throw std::runtime_error( "dxrpeak.dxil not found next to exe: " + p );
            const std::size_t sz = static_cast<std::size_t>( in.tellg() );
            dxil.resize( sz );
            in.seekg( 0 );
            in.read( dxil.data(), sz );
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
        psoDesc.pRootSignature = rootSig.Get();
        psoDesc.CS = { dxil.data(), dxil.size() };
        ComPtr<ID3D12PipelineState> pso;
        hrCheck( device->CreateComputePipelineState( &psoDesc, IID_PPV_ARGS( &pso ) ), "CreateComputePipelineState" );

        // Timing via GPU timestamp queries around the timed dispatches.
        const std::uint32_t workgroups = static_cast<std::uint32_t>( threads / 256 );
        auto recordDispatches = [&]( long long count, bool timed ) {
            list->SetComputeRootSignature( rootSig.Get() );
            list->SetPipelineState( pso.Get() );
            list->SetComputeRootShaderResourceView( 0, tlas.va );
            list->SetComputeRootConstantBufferView( 2, cbvBuf->GetGPUVirtualAddress() );
            ID3D12DescriptorHeap* heaps[1] = { heap.Get() };
            list->SetDescriptorHeaps( 1, heaps );
            list->SetComputeRootDescriptorTable( 1, heap->GetGPUDescriptorHandleForHeapStart() );
            if ( timed ) list->EndQuery( tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0 );
            for ( long long r = 0; r < count; ++r ) list->Dispatch( workgroups, 1, 1 );
            if ( timed )
            {
                list->EndQuery( tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1 );
                list->ResolveQueryData( tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsBuf.Get(), 0 );
            }

        };
        recordDispatches( 2, false );
        submitAndWait();

        ClockSampler sampler;
        sampler.start();
        std::thread samplerThread;
        if ( sampler.available ) samplerThread = std::thread( &ClockSampler::run, &sampler );
        const auto timedT0 = std::chrono::steady_clock::now();
        recordDispatches( reps, true );
        submitAndWait();
        const double totalMsHost = wallMs( timedT0 );
        if ( samplerThread.joinable() ) { sampler.stop.store( true ); samplerThread.join(); }

        double totalMs = totalMsHost; // fallback if timestamps unavailable
        if ( tsFreq > 0 )
        {
            void* p = nullptr;
            hrCheck( tsBuf->Map( 0, nullptr, &p ), "Map timestamps" );
            const std::uint64_t t0 = static_cast<const std::uint64_t*>( p )[0];
            const std::uint64_t t1 = static_cast<const std::uint64_t*>( p )[1];
            tsBuf->Unmap( 0, nullptr );
            totalMs = static_cast<double>( t1 - t0 ) * 1000.0 / static_cast<double>( tsFreq );
        }
        const double msPerRep = totalMs / static_cast<double>( reps );

        // Copy output to readback (separate submission, outside timed region).
        {
            D3D12_RESOURCE_BARRIER b1{};
            b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b1.Transition.pResource = outBuf.Get();
            b1.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            b1.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            list->ResourceBarrier( 1, &b1 );
            list->CopyResource( readback.Get(), outBuf.Get() );
            submitAndWait();
        }
        std::size_t mism = 0;
        {
            void* p = nullptr;
            hrCheck( readback->Map( 0, nullptr, &p ), "Map readback" );
            const std::uint32_t* data = static_cast<const std::uint32_t*>( p );
            for ( long long i = 0; i < threads; ++i )
            {
                if ( data[i * 4 + 0] != static_cast<std::uint32_t>( loops ) || data[i * 4 + 2] != 0 ) ++mism;
            }
            readback->Unmap( 0, nullptr );
        }
        const double raysPerRep = static_cast<double>( threads ) * static_cast<double>( loops );
        const double raysPerS = raysPerRep / ( msPerRep / 1000.0 );
        const double triPerS = raysPerS * static_cast<double>( nTri );
        const double avgMHz = ClockSampler::avg( sampler.smMHz );
        const long long SMs = [] { const char* e = std::getenv( "RTCC_SMS" ); return e ? std::atoll( e ) : 24; }(); // default RTX 4060 (AD107); set RTCC_SMS on other GPUs
        const double perSmClock = avgMHz > 0 ? triPerS / ( static_cast<double>( SMs ) * avgMHz * 1e6 ) : 0.0;
        std::printf( "timed: %.3f ms total (%.3f ms/rep) | %.4g rays/s | %.4g tri-tests/s (exact by construction)\n",
                     totalMs, msPerRep, raysPerS, triPerS );
        std::printf( "clock: avg %.0f MHz (n=%zu) | tri/SM/clock=%.3f (%.1f%% of 4/clk Ada spec) | tri-TF@46=%.3f\n",
                     avgMHz, sampler.smMHz.size(), perSmClock, perSmClock / 4.0 * 100.0, triPerS * 46.0 / 1e12 );
        std::printf( "validation: mismatched threads=%zu/%lld (miss==loops && hit==0) -> %s\n",
                     mism, threads, mism == 0 ? "PASS" : "FAIL" );
        std::fflush( stdout );

        const bool fresh = !std::ifstream( "results/dxrpeak.csv" ).good();
        std::ofstream csv( "results/dxrpeak.csv", std::ios::app );
        if ( fresh )
            csv << "scene,nTri,threads,loops,reps,totalMs,msPerRep,raysPerS,triTestsPerS,avgSmMHz,triPerSmClock,triTF_at46flops,mismatches,notes\n";
        csv << "dxr_trisat_inline," << nTri << "," << threads << "," << loops << "," << reps << "," << totalMs << ","
            << msPerRep << "," << raysPerS << "," << triPerS << "," << avgMHz << "," << perSmClock << ","
            << triPerS * 46.0 / 1e12 << "," << mism << ",D3D12 DXR inline RayQuery BLAS trisat; timestamps; NVML clock\n";

        return mism == 0 ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}