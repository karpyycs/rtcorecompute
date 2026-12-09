#pragma once
// Device twin of rtcc::LaunchParams (rtcorecompute/types.hpp). The host uploads
// rtcc::LaunchParams bytes per launch; the device programs read them through
// the __constant__ symbol `c_params` (pipelineLaunchParamsVariableName).
#include <optix.h>
#include <rtcorecompute/types.hpp>

struct LaunchParams
{
    OptixTraversableHandle handle;
    const rtcc::RayInput*  rays;
    rtcc::HitResult*       results;
    unsigned int           flags;
    unsigned int           reserved;
};