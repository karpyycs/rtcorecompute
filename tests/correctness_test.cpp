// correctness_test.cpp — known-answer tests for the built-in triangle path.
// Every expectation below is derived by hand from the geometry; a failure means
// traversal, payload packaging, or scene construction is wrong. Exit code 0/1.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "rtcorecompute/batch.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/pipeline.hpp"
#include "rtcorecompute/scene.hpp"
#include "rtcorecompute/types.hpp"

using namespace rtcc;

static int g_checks = 0, g_failures = 0;
static void expect( bool cond, const char* msg )
{
    ++g_checks;
    if ( !cond )
    {
        ++g_failures;
        std::printf( "FAIL: %s\n", msg );
    }
}
static bool near( float a, float b, float eps ) { return std::fabs( a - b ) <= eps; }

int main()
{
    try
    {
        RTContext ctx;
        const unsigned int optixVer = OPTIX_VERSION;
        std::printf( "device=%s optix_headers=%u init: cuda=%.3fms optix=%.3fms ctx=%.3fms\n",
                     ctx.deviceName(), optixVer, ctx.initTimings().cudaInitMs,
                     ctx.initTimings().optixInitMs, ctx.initTimings().deviceContextMs );

        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        std::printf( "pipeline: module=%.3fms build=%.3fms\n", pipe.moduleLoadMs(), pipe.buildMs() );
        {
            unsigned int serProp = 0;
            const OptixResult pr = optixDeviceContextGetProperty( ctx.optixContext(), OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING, &serProp, sizeof( serProp ) );
            std::printf( "SER property: result=%d flags=%u (STANDARD=1)\n", static_cast<int>( pr ), serProp );
        }

        RayEngine engine( ctx, pipe );

        // ---- single triangle: A(-1,-1,0) B(1,-1,0) C(0,1,0) ----
        RTScene scene;
        const float tri[9] = { -1,-1,0,  1,-1,0,  0,1,0 };
        scene.buildTriangles( ctx, tri, 3, nullptr, 0 );
        std::printf( "scene: gas=%zuB ias=%zuB build=%.3fms accel=%.3fms\n",
                     scene.gasBytes(), scene.iasBytes(), scene.buildMs(), scene.accelBuildMs() );

        std::vector<RayInput> rays = {
            RayInput::make( 0.0f, 0.0f, 5.0f,  0,0,-1, 0.0f, 100.0f ), // 0 center hit, t=5, bary u=.25 v=.5
            RayInput::make( 5.0f, 0.0f, 5.0f,  0,0,-1, 0.0f, 100.0f ), // 1 miss (outside)
            RayInput::make( 0.0f, 0.0f, 5.0f,  0,0, 1, 0.0f, 100.0f ), // 2 miss (behind)
            RayInput::make( 0.0f, 0.9f, 5.0f,  0,0,-1, 0.0f, 100.0f ), // 3 near-vertex hit
            RayInput::make( 0.0f, 0.0f, 5.0f,  0,0,-1, 6.0f, 100.0f ), // 4 miss (tmin beyond hit)
            RayInput::make( 0.0f, 0.0f, 5.0f,  0,0,-1, 0.0f,   4.0f ), // 5 miss (tmax before hit)
            RayInput::make( 0.0f, 0.0f,-5.0f,  0,0, 1, 0.0f, 100.0f ), // 6 back-face hit (culling off)
        };
        std::vector<HitResult> out;
        BatchStats st = engine.executeSync( scene.handle(), rays, out );
        std::printf( "single-tri stats: submit=%.3fms gpu=%.3fms download=%.3fms total=%.3fms\n",
                     st.submitMs, st.gpuMs, st.downloadMs, st.totalMs );
        expect( out.size() == 7, "result count" );
        expect( out[0].hit == 1 && out[0].primId == 0 && out[0].instanceId == 0, "ray0 hit ids" );
        expect( near( out[0].t, 5.0f, 1e-4f ), "ray0 t" );
        expect( near( out[0].baryU, 0.25f, 1e-5f ) && near( out[0].baryV, 0.5f, 1e-5f ), "ray0 bary" );
        expect( out[1].hit == 0 && out[1].primId == kNoId, "ray1 miss outside" );
        expect( out[2].hit == 0, "ray2 miss behind" );
        expect( out[3].hit == 1, "ray3 near-vertex hit" );
        expect( near( out[3].t, 5.0f, 1e-4f ), "ray3 t" );
        expect( out[4].hit == 0, "ray4 tmin excludes" );
        expect( out[5].hit == 0, "ray5 tmax excludes" );
        expect( out[6].hit == 1 && near( out[6].t, 5.0f, 1e-4f ), "ray6 back-face hit" );

        // ---- async submit/retrieve path (same single ray) ----
        {
            RayEngine::Submission sub = engine.submit( scene.handle(), &rays[0], 1 );
            HitResult one{};
            engine.retrieve( sub, &one );
            expect( one.hit == 1 && near( one.t, 5.0f, 1e-4f ), "async submit/retrieve ray0" );
        }

        // ---- grid scene: 16x16 cells, 2 triangles each, plane z=0, [0,16]^2 ----
        {
            const int G = 16;
            std::vector<float> verts;
            verts.reserve( ( G * G * 2 * 3 ) * 3 );
            std::vector<RayInput> grays;
            auto pushTri = [&]( float ax, float ay, float bx, float by, float cx, float cy ) {
                verts.insert( verts.end(), { ax, ay, 0.0f, bx, by, 0.0f, cx, cy, 0.0f } );
                const float gx = ( ax + bx + cx ) / 3.0f, gy = ( ay + by + cy ) / 3.0f;
                grays.push_back( RayInput::make( gx, gy, 3.0f, 0, 0, -1, 0.0f, 100.0f ) );
            };
            for ( int j = 0; j < G; ++j )
                for ( int i = 0; i < G; ++i )
                {
                    const float x0 = static_cast<float>( i ), x1 = x0 + 1.0f;
                    const float y0 = static_cast<float>( j ), y1 = y0 + 1.0f;
                    pushTri( x0, y0, x1, y0, x1, y1 );
                    pushTri( x0, y0, x1, y1, x0, y1 );
                }
            RTScene grid;
            grid.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0 );
            std::vector<HitResult> gout, gout2;
            engine.executeSync( grid.handle(), grays, gout );
            engine.executeSync( grid.handle(), grays, gout2 );
            expect( gout.size() == grays.size(), "grid result count" );
            bool allOk = true;
            for ( std::size_t i = 0; i < gout.size(); ++i )
            {
                if ( !( gout[i].hit == 1 && gout[i].primId == i && gout[i].instanceId == 0 &&
                        near( gout[i].t, 3.0f, 1e-4f ) ) )
                {
                    allOk = false;
                    std::printf( "grid mismatch ray %zu hit=%u prim=%u inst=%u t=%f\n", i,
                                 gout[i].hit, gout[i].primId, gout[i].instanceId, gout[i].t );
                }
            }
            expect( allOk, "grid: every centroid ray hits its own triangle at t=3" );
            expect( gout.size() == gout2.size() &&
                        std::memcmp( gout.data(), gout2.data(), gout.size() * sizeof( HitResult ) ) == 0,
                    "grid: repeated execution is bit-identical" );
        }

        // ---- instanced scene: 3 instances with ids 7,8,9 ----
        {
            const float one[9] = { 0,0,0, 1,0,0, 0,1,0 };
            std::vector<InstanceSpec> specs;
            const std::uint32_t ids[3] = { 7, 8, 9 };
            for ( int i = 0; i < 3; ++i )
            {
                InstanceSpec s;
                s.translation[0] = 10.0f * i;
                s.id             = ids[i];
                specs.push_back( s );
            }
            RTScene inst;
            inst.buildInstances( ctx, one, specs );
            std::vector<RayInput> irays;
            for ( int i = 0; i < 3; ++i )
                irays.push_back( RayInput::make( 10.0f * i + 0.25f, 0.25f, 4.0f, 0, 0, -1, 0.0f, 100.0f ) );
            std::vector<HitResult> iout;
            engine.executeSync( inst.handle(), irays, iout );
            bool ok = iout.size() == 3;
            for ( int i = 0; i < 3 && ok; ++i )
                ok = iout[i].hit == 1 && iout[i].instanceId == ids[i] && iout[i].primId == 0 &&
                     near( iout[i].t, 4.0f, 1e-4f );
            expect( ok, "instanced: instance ids 7/8/9, prim 0, t=4" );
        }

        // ---- minimal-result mode must agree with full mode on hit/ids/t ----
        {
            std::vector<MinimalResult> mout;
            BatchStats mst = engine.executeSyncMinimal( scene.handle(), rays, mout );
            bool ok = mout.size() == out.size();
            for ( std::size_t i = 0; i < mout.size() && ok; ++i )
                ok = mout[i].hit == out[i].hit && mout[i].primId == out[i].primId &&
                     mout[i].instanceId == out[i].instanceId && mout[i].t == out[i].t;
            expect( ok, "minimal mode matches full mode (hit/prim/instance/t)" );
            std::printf( "minimal stats: submit=%.3fms gpu=%.3fms download=%.3fms\n", mst.submitMs, mst.gpuMs, mst.downloadMs );
        }

        // ---- GPU-sorted execution reproduces unsorted results per ray ----
        {
            std::vector<HitResult> sout;
            engine.executeSyncSorted( scene.handle(), rays, sout );
            bool ok = sout.size() == out.size();
            for ( std::size_t i = 0; i < sout.size() && ok; ++i )
                ok = sout[i].hit == out[i].hit && sout[i].primId == out[i].primId &&
                     sout[i].instanceId == out[i].instanceId && sout[i].t == out[i].t &&
                     sout[i].baryU == out[i].baryU && sout[i].baryV == out[i].baryV;
            expect( ok, "sorted execution matches unsorted per ray" );
        }

        std::printf( "TEST SUMMARY: %d checks, %d failures -> %s\n", g_checks, g_failures,
                     g_failures == 0 ? "PASS" : "FAIL" );
        return g_failures == 0 ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}