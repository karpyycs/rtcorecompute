// vkpeak_demo.cpp — Vulkan rayQuery saturation benchmark (distinct driver
// traversal path from OptiX). Same exact-count trisat construction: N huge
// diagonal triangles stacked in z; miss rays (x+y>100) lie inside every
// triangle AABB and miss every triangle, so each ray performs exactly N
// hardware ray-triangle tests and commits no intersection (validated).
// Device-side loop: procedural origins, `loops` traces/thread, one 16B
// output slot per thread. Timing: timestamp queries around reps dispatches.
#define VK_NO_PROTOTYPES 1
#include <windows.h>
#include <vulkan/vulkan.h>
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

// ---- dynamic Vulkan loading (no import lib needed) ----
static PFN_vkCreateInstance p_vkCreateInstance = nullptr;
static PFN_vkDestroyInstance p_vkDestroyInstance = nullptr;
static PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices = nullptr;
static PFN_vkGetPhysicalDeviceFeatures2 p_vkGetPhysicalDeviceFeatures2 = nullptr;
static PFN_vkGetPhysicalDeviceProperties p_vkGetPhysicalDeviceProperties = nullptr;
static PFN_vkGetPhysicalDeviceMemoryProperties p_vkGetPhysicalDeviceMemoryProperties = nullptr;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties p_vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
static PFN_vkCreateDevice p_vkCreateDevice = nullptr;
static PFN_vkGetDeviceQueue p_vkGetDeviceQueue = nullptr;
static PFN_vkDestroyDevice p_vkDestroyDevice = nullptr;
static PFN_vkAllocateMemory p_vkAllocateMemory = nullptr;
static PFN_vkFreeMemory p_vkFreeMemory = nullptr;
static PFN_vkMapMemory p_vkMapMemory = nullptr;
static PFN_vkUnmapMemory p_vkUnmapMemory = nullptr;
static PFN_vkBindBufferMemory p_vkBindBufferMemory = nullptr;
static PFN_vkCreateBuffer p_vkCreateBuffer = nullptr;
static PFN_vkDestroyBuffer p_vkDestroyBuffer = nullptr;
static PFN_vkGetBufferMemoryRequirements p_vkGetBufferMemoryRequirements = nullptr;
static PFN_vkGetBufferDeviceAddress p_vkGetBufferDeviceAddress = nullptr;
static PFN_vkCreateCommandPool p_vkCreateCommandPool = nullptr;
static PFN_vkDestroyCommandPool p_vkDestroyCommandPool = nullptr;
static PFN_vkAllocateCommandBuffers p_vkAllocateCommandBuffers = nullptr;
static PFN_vkBeginCommandBuffer p_vkBeginCommandBuffer = nullptr;
static PFN_vkResetCommandBuffer p_vkResetCommandBuffer = nullptr;
static PFN_vkEndCommandBuffer p_vkEndCommandBuffer = nullptr;
static PFN_vkQueueSubmit p_vkQueueSubmit = nullptr;
static PFN_vkQueueWaitIdle p_vkQueueWaitIdle = nullptr;
static PFN_vkCmdCopyBuffer p_vkCmdCopyBuffer = nullptr;
static PFN_vkCmdBuildAccelerationStructuresKHR p_vkCmdBuildAccelerationStructuresKHR = nullptr;
static PFN_vkGetAccelerationStructureBuildSizesKHR p_vkGetAccelerationStructureBuildSizesKHR = nullptr;
static PFN_vkCreateAccelerationStructureKHR p_vkCreateAccelerationStructureKHR = nullptr;
static PFN_vkDestroyAccelerationStructureKHR p_vkDestroyAccelerationStructureKHR = nullptr;
static PFN_vkGetAccelerationStructureDeviceAddressKHR p_vkGetAccelerationStructureDeviceAddressKHR = nullptr;
static PFN_vkCreateDescriptorSetLayout p_vkCreateDescriptorSetLayout = nullptr;
static PFN_vkDestroyDescriptorSetLayout p_vkDestroyDescriptorSetLayout = nullptr;
static PFN_vkCreateDescriptorPool p_vkCreateDescriptorPool = nullptr;
static PFN_vkDestroyDescriptorPool p_vkDestroyDescriptorPool = nullptr;
static PFN_vkAllocateDescriptorSets p_vkAllocateDescriptorSets = nullptr;
static PFN_vkUpdateDescriptorSets p_vkUpdateDescriptorSets = nullptr;
static PFN_vkCreateShaderModule p_vkCreateShaderModule = nullptr;
static PFN_vkDestroyShaderModule p_vkDestroyShaderModule = nullptr;
static PFN_vkCreatePipelineLayout p_vkCreatePipelineLayout = nullptr;
static PFN_vkDestroyPipelineLayout p_vkDestroyPipelineLayout = nullptr;
static PFN_vkCreateComputePipelines p_vkCreateComputePipelines = nullptr;
static PFN_vkDestroyPipeline p_vkDestroyPipeline = nullptr;
static PFN_vkCmdBindPipeline p_vkCmdBindPipeline = nullptr;
static PFN_vkCmdBindDescriptorSets p_vkCmdBindDescriptorSets = nullptr;
static PFN_vkCmdDispatch p_vkCmdDispatch = nullptr;
static PFN_vkCmdPushConstants p_vkCmdPushConstants = nullptr;
static PFN_vkCreateQueryPool p_vkCreateQueryPool = nullptr;
static PFN_vkDestroyQueryPool p_vkDestroyQueryPool = nullptr;
static PFN_vkCmdResetQueryPool p_vkCmdResetQueryPool = nullptr;
static PFN_vkCmdWriteTimestamp p_vkCmdWriteTimestamp = nullptr;
static PFN_vkGetQueryPoolResults p_vkGetQueryPoolResults = nullptr;
static PFN_vkGetClusterAccelerationStructureBuildSizesNV p_vkGetClusterAccelerationStructureBuildSizesNV = nullptr;
static PFN_vkCmdBuildClusterAccelerationStructureIndirectNV p_vkCmdBuildClusterAccelerationStructureIndirectNV = nullptr;

static void vkCheck( VkResult r, const char* what )
{
    if ( r != VK_SUCCESS )
        throw std::runtime_error( std::string( what ) + ": VkResult " + std::to_string( static_cast<int>( r ) ) );
}
template <typename T>
static T loadFn( PFN_vkGetInstanceProcAddr get, VkInstance inst, const char* name )
{
    void* p = reinterpret_cast<void*>( get( inst, name ) );
    if ( !p ) throw std::runtime_error( std::string( "missing Vulkan function: " ) + name );
    return reinterpret_cast<T>( p );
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

struct GpuBuffer
{
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

} // namespace

int main( int argc, char** argv )
{
    try
    {
        const long long nTri   = argc > 1 ? std::atoll( argv[1] ) : 262144;
        long long       threads = argc > 2 ? std::atoll( argv[2] ) : 65536;
        const long long loops  = argc > 3 ? std::atoll( argv[3] ) : 1;
        const long long reps   = argc > 4 ? std::atoll( argv[4] ) : 2;
        const long long trisPerCluster = argc > 5 ? std::atoll( argv[5] ) : 85;
        threads = ( threads / 256 ) * 256;
        if ( threads <= 0 || nTri <= 0 ) { std::fprintf( stderr, "bad args\n" ); return 2; }

        HMODULE lib = LoadLibraryA( "vulkan-1.dll" );
        if ( !lib ) throw std::runtime_error( "LoadLibrary vulkan-1.dll failed" );
        auto vkGetInst = reinterpret_cast<PFN_vkGetInstanceProcAddr>( GetProcAddress( lib, "vkGetInstanceProcAddr" ) );
        if ( !vkGetInst ) throw std::runtime_error( "vkGetInstanceProcAddr missing" );
        p_vkCreateInstance = loadFn<PFN_vkCreateInstance>( vkGetInst, nullptr, "vkCreateInstance" );

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "vkpeak";
        appInfo.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &appInfo;
        VkInstance instance = VK_NULL_HANDLE;
        vkCheck( p_vkCreateInstance( &ici, nullptr, &instance ), "vkCreateInstance" );
        p_vkDestroyInstance = loadFn<PFN_vkDestroyInstance>( vkGetInst, instance, "vkDestroyInstance" );
        p_vkEnumeratePhysicalDevices = loadFn<PFN_vkEnumeratePhysicalDevices>( vkGetInst, instance, "vkEnumeratePhysicalDevices" );
        auto cleanupInstance = [&]() { if ( instance ) p_vkDestroyInstance( instance, nullptr ); };

        p_vkGetPhysicalDeviceFeatures2 = loadFn<PFN_vkGetPhysicalDeviceFeatures2>( vkGetInst, instance, "vkGetPhysicalDeviceFeatures2" );
        p_vkGetPhysicalDeviceProperties = loadFn<PFN_vkGetPhysicalDeviceProperties>( vkGetInst, instance, "vkGetPhysicalDeviceProperties" );
        p_vkGetPhysicalDeviceMemoryProperties = loadFn<PFN_vkGetPhysicalDeviceMemoryProperties>( vkGetInst, instance, "vkGetPhysicalDeviceMemoryProperties" );
        p_vkGetPhysicalDeviceQueueFamilyProperties = loadFn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>( vkGetInst, instance, "vkGetPhysicalDeviceQueueFamilyProperties" );
        p_vkCreateDevice = loadFn<PFN_vkCreateDevice>( vkGetInst, instance, "vkCreateDevice" );

        std::uint32_t physCount = 0;
        vkCheck( p_vkEnumeratePhysicalDevices( instance, &physCount, nullptr ), "enum phys" );
        std::vector<VkPhysicalDevice> phys( physCount );
        vkCheck( p_vkEnumeratePhysicalDevices( instance, &physCount, phys.data() ), "enum phys2" );
        VkPhysicalDevice pd = phys[0];
        VkPhysicalDeviceProperties props{};
        p_vkGetPhysicalDeviceProperties( pd, &props );
        std::printf( "device: %s api %u.%u driver %u | timestampPeriod=%.3f ns\n", props.deviceName,
                     VK_VERSION_MAJOR( props.apiVersion ), VK_VERSION_MINOR( props.apiVersion ),
                     props.driverVersion, static_cast<double>( props.limits.timestampPeriod ) );

        VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{};
        rqFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{};
        asFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        asFeat.pNext = &rqFeat;
        VkPhysicalDeviceBufferDeviceAddressFeaturesKHR bdaFeat{};
        bdaFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        bdaFeat.bufferDeviceAddress = VK_TRUE;
        bdaFeat.pNext = &asFeat;
        VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clusFeat{};
        clusFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV;
        clusFeat.clusterAccelerationStructure = VK_TRUE;
        clusFeat.pNext = &bdaFeat;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &clusFeat;
        p_vkGetPhysicalDeviceFeatures2( pd, &feat2 );
        std::printf( "features: rayQuery=%u accelerationStructure=%u bufferDeviceAddress=%u\n",
                     rqFeat.rayQuery ? 1 : 0, asFeat.accelerationStructure ? 1 : 0, bdaFeat.bufferDeviceAddress ? 1 : 0 );
        std::printf( "features: clusterAccelerationStructure=%u\n", clusFeat.clusterAccelerationStructure ? 1 : 0 );
        if ( !clusFeat.clusterAccelerationStructure || !rqFeat.rayQuery || !asFeat.accelerationStructure || !bdaFeat.bufferDeviceAddress )
            throw std::runtime_error( "required Vulkan features unsupported" );

        std::uint32_t qfCount = 0;
        p_vkGetPhysicalDeviceQueueFamilyProperties( pd, &qfCount, nullptr );
        std::vector<VkQueueFamilyProperties> qfs( qfCount );
        p_vkGetPhysicalDeviceQueueFamilyProperties( pd, &qfCount, qfs.data() );
        std::uint32_t queueFamily = UINT32_MAX;
        for ( std::uint32_t i = 0; i < qfCount; ++i )
            if ( qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT ) { queueFamily = i; break; }
        if ( queueFamily == UINT32_MAX ) throw std::runtime_error( "no compute queue family" );

        const char* exts[] = { VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME,
                               VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
                               VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME };
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &clusFeat; // chain: clusFeat -> bdaFeat -> asFeat -> rqFeat
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 5;
        dci.ppEnabledExtensionNames = exts;
        VkDevice device = VK_NULL_HANDLE;
        vkCheck( p_vkCreateDevice( pd, &dci, nullptr, &device ), "vkCreateDevice" );

        auto getDev = [&]( const char* n ) { return reinterpret_cast<void*>( vkGetInst( instance, n ) ); };
        (void)getDev;
        // Device functions via vkGetDeviceProcAddr.
        auto vkGetDev = reinterpret_cast<PFN_vkGetDeviceProcAddr>( GetProcAddress( lib, "vkGetDeviceProcAddr" ) );
        if ( !vkGetDev ) throw std::runtime_error( "vkGetDeviceProcAddr missing" );
        auto loadDev = [&]( const char* n ) {
            void* p = reinterpret_cast<void*>( vkGetDev( device, n ) );
            if ( !p ) throw std::runtime_error( std::string( "missing device function: " ) + n );
            return p;
        };
        p_vkGetDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>( loadDev( "vkGetDeviceQueue" ) );
        p_vkDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>( loadDev( "vkDestroyDevice" ) );
        p_vkAllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>( loadDev( "vkAllocateMemory" ) );
        p_vkFreeMemory = reinterpret_cast<PFN_vkFreeMemory>( loadDev( "vkFreeMemory" ) );
        p_vkMapMemory = reinterpret_cast<PFN_vkMapMemory>( loadDev( "vkMapMemory" ) );
        p_vkUnmapMemory = reinterpret_cast<PFN_vkUnmapMemory>( loadDev( "vkUnmapMemory" ) );
        p_vkBindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>( loadDev( "vkBindBufferMemory" ) );
        p_vkCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>( loadDev( "vkCreateBuffer" ) );
        p_vkDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>( loadDev( "vkDestroyBuffer" ) );
        p_vkGetBufferMemoryRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>( loadDev( "vkGetBufferMemoryRequirements" ) );
        p_vkGetBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>( loadDev( "vkGetBufferDeviceAddress" ) );
        p_vkCreateCommandPool = reinterpret_cast<PFN_vkCreateCommandPool>( loadDev( "vkCreateCommandPool" ) );
        p_vkDestroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>( loadDev( "vkDestroyCommandPool" ) );
        p_vkAllocateCommandBuffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>( loadDev( "vkAllocateCommandBuffers" ) );
        p_vkBeginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>( loadDev( "vkBeginCommandBuffer" ) );
        p_vkResetCommandBuffer = reinterpret_cast<PFN_vkResetCommandBuffer>( loadDev( "vkResetCommandBuffer" ) );
        p_vkEndCommandBuffer = reinterpret_cast<PFN_vkEndCommandBuffer>( loadDev( "vkEndCommandBuffer" ) );
        p_vkQueueSubmit = reinterpret_cast<PFN_vkQueueSubmit>( loadDev( "vkQueueSubmit" ) );
        p_vkQueueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>( loadDev( "vkQueueWaitIdle" ) );
        p_vkCmdCopyBuffer = reinterpret_cast<PFN_vkCmdCopyBuffer>( loadDev( "vkCmdCopyBuffer" ) );
        p_vkCmdBuildAccelerationStructuresKHR = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>( loadDev( "vkCmdBuildAccelerationStructuresKHR" ) );
        p_vkGetAccelerationStructureBuildSizesKHR = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>( loadDev( "vkGetAccelerationStructureBuildSizesKHR" ) );
        p_vkCreateAccelerationStructureKHR = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>( loadDev( "vkCreateAccelerationStructureKHR" ) );
        p_vkDestroyAccelerationStructureKHR = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>( loadDev( "vkDestroyAccelerationStructureKHR" ) );
        p_vkGetAccelerationStructureDeviceAddressKHR = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>( loadDev( "vkGetAccelerationStructureDeviceAddressKHR" ) );
        p_vkCreateDescriptorSetLayout = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>( loadDev( "vkCreateDescriptorSetLayout" ) );
        p_vkDestroyDescriptorSetLayout = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>( loadDev( "vkDestroyDescriptorSetLayout" ) );
        p_vkCreateDescriptorPool = reinterpret_cast<PFN_vkCreateDescriptorPool>( loadDev( "vkCreateDescriptorPool" ) );
        p_vkDestroyDescriptorPool = reinterpret_cast<PFN_vkDestroyDescriptorPool>( loadDev( "vkDestroyDescriptorPool" ) );
        p_vkAllocateDescriptorSets = reinterpret_cast<PFN_vkAllocateDescriptorSets>( loadDev( "vkAllocateDescriptorSets" ) );
        p_vkUpdateDescriptorSets = reinterpret_cast<PFN_vkUpdateDescriptorSets>( loadDev( "vkUpdateDescriptorSets" ) );
        p_vkCreateShaderModule = reinterpret_cast<PFN_vkCreateShaderModule>( loadDev( "vkCreateShaderModule" ) );
        p_vkDestroyShaderModule = reinterpret_cast<PFN_vkDestroyShaderModule>( loadDev( "vkDestroyShaderModule" ) );
        p_vkCreatePipelineLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>( loadDev( "vkCreatePipelineLayout" ) );
        p_vkDestroyPipelineLayout = reinterpret_cast<PFN_vkDestroyPipelineLayout>( loadDev( "vkDestroyPipelineLayout" ) );
        p_vkCreateComputePipelines = reinterpret_cast<PFN_vkCreateComputePipelines>( loadDev( "vkCreateComputePipelines" ) );
        p_vkDestroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>( loadDev( "vkDestroyPipeline" ) );
        p_vkCmdBindPipeline = reinterpret_cast<PFN_vkCmdBindPipeline>( loadDev( "vkCmdBindPipeline" ) );
        p_vkCmdBindDescriptorSets = reinterpret_cast<PFN_vkCmdBindDescriptorSets>( loadDev( "vkCmdBindDescriptorSets" ) );
        p_vkCmdDispatch = reinterpret_cast<PFN_vkCmdDispatch>( loadDev( "vkCmdDispatch" ) );
        p_vkCmdPushConstants = reinterpret_cast<PFN_vkCmdPushConstants>( loadDev( "vkCmdPushConstants" ) );
        p_vkCreateQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>( loadDev( "vkCreateQueryPool" ) );
        p_vkDestroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>( loadDev( "vkDestroyQueryPool" ) );
        p_vkCmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>( loadDev( "vkCmdResetQueryPool" ) );
        p_vkCmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>( loadDev( "vkCmdWriteTimestamp" ) );
        p_vkGetQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>( loadDev( "vkGetQueryPoolResults" ) );
        p_vkGetClusterAccelerationStructureBuildSizesNV = reinterpret_cast<PFN_vkGetClusterAccelerationStructureBuildSizesNV>( loadDev( "vkGetClusterAccelerationStructureBuildSizesNV" ) );
        p_vkCmdBuildClusterAccelerationStructureIndirectNV = reinterpret_cast<PFN_vkCmdBuildClusterAccelerationStructureIndirectNV>( loadDev( "vkCmdBuildClusterAccelerationStructureIndirectNV" ) );

        VkQueue queue = VK_NULL_HANDLE;
        p_vkGetDeviceQueue( device, queueFamily, 0, &queue );

        VkPhysicalDeviceMemoryProperties memProps{};
        p_vkGetPhysicalDeviceMemoryProperties( pd, &memProps );
        auto findMemType = [&]( std::uint32_t typeBits, VkMemoryPropertyFlags want ) {
            for ( std::uint32_t i = 0; i < memProps.memoryTypeCount; ++i )
                if ( ( typeBits & ( 1u << i ) ) && ( memProps.memoryTypes[i].propertyFlags & want ) == want ) return i;
            throw std::runtime_error( "no memory type" );
        };
        auto createBuffer = [&]( VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memWant, bool keepMapped ) {
            GpuBuffer b{};
            b.size = size;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = size;
            bci.usage = usage;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            vkCheck( p_vkCreateBuffer( device, &bci, nullptr, &b.buf ), "createBuffer" );
            VkMemoryRequirements req{};
            p_vkGetBufferMemoryRequirements( device, b.buf, &req );
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = findMemType( req.memoryTypeBits, memWant );
            vkCheck( p_vkAllocateMemory( device, &ai, nullptr, &b.mem ), "allocMem" );
            vkCheck( p_vkBindBufferMemory( device, b.buf, b.mem, 0 ), "bindMem" );
            if ( keepMapped || ( memWant & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ) )
                vkCheck( p_vkMapMemory( device, b.mem, 0, size, 0, &b.mapped ), "mapMem" );
            return b;
        };
        auto destroyBuffer = [&]( GpuBuffer& b ) {
            if ( b.mapped ) p_vkUnmapMemory( device, b.mem );
            if ( b.buf ) p_vkDestroyBuffer( device, b.buf, nullptr );
            if ( b.mem ) p_vkFreeMemory( device, b.mem, nullptr );
            b = {};
        };
        auto bufferAddr = [&]( const GpuBuffer& b ) {
            VkBufferDeviceAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            ai.buffer = b.buf;
            return p_vkGetBufferDeviceAddress( device, &ai );
        };

        VkCommandPoolCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpi.queueFamilyIndex = queueFamily;
        VkCommandPool cmdPool = VK_NULL_HANDLE;
        vkCheck( p_vkCreateCommandPool( device, &cpi, nullptr, &cmdPool ), "cmdPool" );
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = cmdPool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkCheck( p_vkAllocateCommandBuffers( device, &cai, &cmd ), "allocCmd" );
        auto runCmd = [&]( auto&& record ) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkCheck( p_vkResetCommandBuffer( cmd, 0 ), "resetCmd" );
            vkCheck( p_vkBeginCommandBuffer( cmd, &bi ), "beginCmd" );
            record();
            vkCheck( p_vkEndCommandBuffer( cmd ), "endCmd" );
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkCheck( p_vkQueueSubmit( queue, 1, &si, VK_NULL_HANDLE ), "submit" );
            vkCheck( p_vkQueueWaitIdle( queue ), "queueWait" );
        };

        const auto buildT0 = std::chrono::steady_clock::now();
                // Vertex + index data (trisat soup), cluster-local indices, via staging.
        const std::size_t numClustersPre = static_cast<std::size_t>( nTri / trisPerCluster );
        if ( numClustersPre == 0 || trisPerCluster <= 0 || trisPerCluster * 3 > 256 )
            throw std::runtime_error( "bad cluster args: trisPerCluster must be in [1,85] for soup" );
        const std::size_t totalTrisPre = numClustersPre * static_cast<std::size_t>( trisPerCluster );
        std::vector<float> verts( totalTrisPre * 9 );
        for ( std::size_t t = 0; t < totalTrisPre; ++t )
        {
            const float z = -0.01f * static_cast<float>( t );
            float* v = &verts[t * 9];
            v[0] = 0.f; v[1] = 0.f; v[2] = z; v[3] = 100.f; v[4] = 0.f; v[5] = z; v[6] = 0.f; v[7] = 100.f; v[8] = z;
        }
        std::vector<std::uint32_t> indices( totalTrisPre * 3 );
        for ( std::size_t c = 0; c < numClustersPre; ++c )
            for ( std::size_t i = 0; i < static_cast<std::size_t>( trisPerCluster ) * 3; ++i )
                indices[c * static_cast<std::size_t>( trisPerCluster ) * 3 + i] = static_cast<std::uint32_t>( i );
        const VkDeviceSize vertBytes = verts.size() * sizeof( float );
        GpuBuffer staging = createBuffer( vertBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
        std::memcpy( staging.mapped, verts.data(), static_cast<std::size_t>( vertBytes ) );
        GpuBuffer vertexBuf = createBuffer( vertBytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
        GpuBuffer stagingIdx = createBuffer( indices.size() * sizeof( std::uint32_t ), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
        std::memcpy( stagingIdx.mapped, indices.data(), indices.size() * sizeof( std::uint32_t ) );
        GpuBuffer indexBuf = createBuffer( indices.size() * sizeof( std::uint32_t ),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
        runCmd( [&]() {
            VkBufferCopy r1{}; r1.size = vertBytes;
            p_vkCmdCopyBuffer( cmd, staging.buf, vertexBuf.buf, 1, &r1 );
            VkBufferCopy r2{}; r2.size = indices.size() * sizeof( std::uint32_t );
            p_vkCmdCopyBuffer( cmd, stagingIdx.buf, indexBuf.buf, 1, &r2 );
        } );
        const VkDeviceAddress vertAddr = bufferAddr( vertexBuf );
        const VkDeviceAddress idxAddr = bufferAddr( indexBuf );
        destroyBuffer( stagingIdx );

        // BLAS build helper.
        struct AsBuilt { VkAccelerationStructureKHR as = VK_NULL_HANDLE; GpuBuffer storage; GpuBuffer scratch; std::size_t bytes = 0; };
        auto buildAs = [&]( VkAccelerationStructureTypeKHR type, const VkAccelerationStructureGeometryKHR* geom,
                           std::uint32_t primCount ) {
            VkAccelerationStructureBuildGeometryInfoKHR bg{};
            bg.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
            bg.type = type;
            bg.flags = ( std::getenv( "RTCC_VK_FASTTRACE" ) && std::getenv( "RTCC_VK_FASTTRACE" )[0] == '1' )
                ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR : 0;
            bg.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            bg.geometryCount = 1;
            bg.pGeometries = geom;
            VkAccelerationStructureBuildSizesInfoKHR bs{};
            bs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
            p_vkGetAccelerationStructureBuildSizesKHR( device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bg, &primCount, &bs );
            AsBuilt out{};
            out.storage = createBuffer( bs.accelerationStructureSize,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
            out.scratch = createBuffer( bs.buildScratchSize ? bs.buildScratchSize : 1,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
            VkAccelerationStructureCreateInfoKHR aci{};
            aci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
            aci.buffer = out.storage.buf;
            aci.offset = 0;
            aci.size = bs.accelerationStructureSize;
            aci.type = type;
            vkCheck( p_vkCreateAccelerationStructureKHR( device, &aci, nullptr, &out.as ), "createAS" );
            bg.dstAccelerationStructure = out.as;
            bg.scratchData.deviceAddress = bufferAddr( out.scratch );
            VkAccelerationStructureBuildRangeInfoKHR range{};
            range.primitiveCount = primCount;
            range.primitiveOffset = 0;
            range.firstVertex = 0;
            range.transformOffset = 0;
            const VkAccelerationStructureBuildRangeInfoKHR* buildRanges[1] = { &range };
            runCmd( [&]() { p_vkCmdBuildAccelerationStructuresKHR( cmd, 1, &bg, buildRanges ); } );
            out.bytes = static_cast<std::size_t>( bs.accelerationStructureSize );
            return out;
        };

                // --- VK_NV_cluster_acceleration_structure: triangle clusters -> clusters bottom-level AS ---
        const std::size_t numClusters = static_cast<std::size_t>( nTri / trisPerCluster );
        if ( numClusters == 0 || trisPerCluster <= 0 || trisPerCluster * 3 > 256 )
            throw std::runtime_error( "bad cluster args: need trisPerCluster in [1,85] for soup (256 vert limit)" );
        const std::size_t K = static_cast<std::size_t>( trisPerCluster );
        const std::size_t totalTris = numClusters * K;
        VkDeviceAddress blasAddr = 0;
        GpuBuffer clusterDataBuf, clusterScratchBuf, clusterDstAddrBuf, clusterSrcInfoBuf;
        GpuBuffer blDataBuf, blScratchBuf, blDstAddrBuf, blSrcInfoBuf;
        {
            VkClusterAccelerationStructureTriangleClusterInputNV triInput{};
            triInput.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV;
            triInput.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            triInput.maxGeometryIndexValue = 0;
            triInput.maxClusterUniqueGeometryCount = 1;
            triInput.maxClusterTriangleCount = static_cast<std::uint32_t>( K );
            triInput.maxClusterVertexCount = static_cast<std::uint32_t>( K * 3 );
            triInput.maxTotalTriangleCount = static_cast<std::uint32_t>( totalTris );
            triInput.maxTotalVertexCount = static_cast<std::uint32_t>( totalTris * 3 );
            triInput.minPositionTruncateBitCount = 0;
            VkClusterAccelerationStructureInputInfoNV in1{};
            in1.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
            in1.maxAccelerationStructureCount = static_cast<std::uint32_t>( numClusters );
            in1.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            in1.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
            in1.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
            in1.opInput.pTriangleClusters = &triInput;
            VkAccelerationStructureBuildSizesInfoKHR sz1{};
            sz1.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
            p_vkGetClusterAccelerationStructureBuildSizesNV( device, &in1, &sz1 );
            clusterDataBuf = createBuffer( sz1.accelerationStructureSize,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_RAY_TRACING_BIT_NV,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
            clusterScratchBuf = createBuffer( sz1.buildScratchSize ? sz1.buildScratchSize : 1,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
            clusterDstAddrBuf = createBuffer( numClusters * sizeof( std::uint64_t ),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
            clusterSrcInfoBuf = createBuffer( numClusters * sizeof( VkClusterAccelerationStructureBuildTriangleClusterInfoNV ),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
            {
                auto* infos = static_cast<VkClusterAccelerationStructureBuildTriangleClusterInfoNV*>( clusterSrcInfoBuf.mapped );
                for ( std::size_t c = 0; c < numClusters; ++c )
                {
                    auto& info = infos[c];
                    info = {};
                    info.clusterID = static_cast<std::uint32_t>( c );
                    info.clusterFlags = 0;
                    info.triangleCount = static_cast<std::uint32_t>( K );
                    info.vertexCount = static_cast<std::uint32_t>( K * 3 );
                    info.positionTruncateBitCount = 0;
                    info.indexType = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_32BIT_NV;
                    info.opacityMicromapIndexType = 0;
                    info.baseGeometryIndexAndGeometryFlags.geometryIndex = 0;
                    info.baseGeometryIndexAndGeometryFlags.geometryFlags = VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV;
                    info.indexBufferStride = sizeof( std::uint32_t );
                    info.vertexBufferStride = sizeof( float ) * 3;
                    info.geometryIndexAndFlagsBufferStride = 0;
                    info.opacityMicromapIndexBufferStride = 0;
                    info.indexBuffer = idxAddr + c * K * 3 * sizeof( std::uint32_t );
                    info.vertexBuffer = vertAddr + c * K * 3 * sizeof( float ) * 3;
                    info.geometryIndexAndFlagsBuffer = 0;
                    info.opacityMicromapArray = 0;
                    info.opacityMicromapIndexBuffer = 0;
                }
            }
            VkClusterAccelerationStructureCommandsInfoNV cmdInfo1{};
            cmdInfo1.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
            cmdInfo1.input = in1;
            cmdInfo1.dstImplicitData = bufferAddr( clusterDataBuf );
            cmdInfo1.scratchData = bufferAddr( clusterScratchBuf );
            cmdInfo1.dstAddressesArray.deviceAddress = bufferAddr( clusterDstAddrBuf );
            cmdInfo1.dstAddressesArray.size = numClusters * sizeof( std::uint64_t );
            cmdInfo1.dstAddressesArray.stride = sizeof( std::uint64_t );
            cmdInfo1.srcInfosArray.deviceAddress = bufferAddr( clusterSrcInfoBuf );
            cmdInfo1.srcInfosArray.size = numClusters * sizeof( VkClusterAccelerationStructureBuildTriangleClusterInfoNV );
            cmdInfo1.srcInfosArray.stride = sizeof( VkClusterAccelerationStructureBuildTriangleClusterInfoNV );
            runCmd( [&]() { p_vkCmdBuildClusterAccelerationStructureIndirectNV( cmd, &cmdInfo1 ); } );
            std::printf( "[cluster-vk] step1 clusters built: data=%lluB scratch=%lluB\n",
                         (unsigned long long)sz1.accelerationStructureSize, (unsigned long long)sz1.buildScratchSize );
            VkClusterAccelerationStructureClustersBottomLevelInputNV blInput{};
            blInput.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
            blInput.maxTotalClusterCount = static_cast<std::uint32_t>( numClusters );
            blInput.maxClusterCountPerAccelerationStructure = static_cast<std::uint32_t>( numClusters );
            VkClusterAccelerationStructureInputInfoNV in2{};
            in2.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
            in2.maxAccelerationStructureCount = 1;
            in2.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            in2.opType = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
            in2.opMode = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
            in2.opInput.pClustersBottomLevel = &blInput;
            VkAccelerationStructureBuildSizesInfoKHR sz2{};
            sz2.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
            p_vkGetClusterAccelerationStructureBuildSizesNV( device, &in2, &sz2 );
            blDataBuf = createBuffer( sz2.accelerationStructureSize,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_RAY_TRACING_BIT_NV,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
            blScratchBuf = createBuffer( sz2.buildScratchSize ? sz2.buildScratchSize : 1,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
            blDstAddrBuf = createBuffer( sizeof( std::uint64_t ),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
            blSrcInfoBuf = createBuffer( sizeof( VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV ),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
            {
                auto* info = static_cast<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV*>( blSrcInfoBuf.mapped );
                *info = {};
                info->clusterReferencesCount = static_cast<std::uint32_t>( numClusters );
                info->clusterReferencesStride = sizeof( std::uint64_t );
                info->clusterReferences = bufferAddr( clusterDstAddrBuf );
            }
            VkClusterAccelerationStructureCommandsInfoNV cmdInfo2{};
            cmdInfo2.sType = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
            cmdInfo2.input = in2;
            cmdInfo2.dstImplicitData = bufferAddr( blDataBuf );
            cmdInfo2.scratchData = bufferAddr( blScratchBuf );
            cmdInfo2.dstAddressesArray.deviceAddress = bufferAddr( blDstAddrBuf );
            cmdInfo2.dstAddressesArray.size = sizeof( std::uint64_t );
            cmdInfo2.dstAddressesArray.stride = sizeof( std::uint64_t );
            cmdInfo2.srcInfosArray.deviceAddress = bufferAddr( blSrcInfoBuf );
            cmdInfo2.srcInfosArray.size = sizeof( VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV );
            cmdInfo2.srcInfosArray.stride = sizeof( VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV );
            runCmd( [&]() { p_vkCmdBuildClusterAccelerationStructureIndirectNV( cmd, &cmdInfo2 ); } );
            blasAddr = *static_cast<const std::uint64_t*>( blDstAddrBuf.mapped );
            std::printf( "[cluster-vk] step2 bottom-level built: data=%lluB addr=%llu (clusters=%zu K=%zu)\n",
                         (unsigned long long)sz2.accelerationStructureSize, (unsigned long long)blasAddr, numClusters, K );
        }

        // TLAS: single identity instance.
        GpuBuffer instBuf = createBuffer( sizeof( VkAccelerationStructureInstanceKHR ),
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
        {
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform.matrix[0][0] = 1.f; inst.transform.matrix[1][1] = 1.f; inst.transform.matrix[2][2] = 1.f;
            inst.instanceCustomIndex = 0;
            inst.mask = 0xFF;
            inst.instanceShaderBindingTableRecordOffset = 0;
            inst.flags = 0;
            inst.accelerationStructureReference = blasAddr;
            std::memcpy( instBuf.mapped, &inst, sizeof( inst ) );
        }
        VkAccelerationStructureGeometryInstancesDataKHR instData{};
        instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        instData.data.deviceAddress = bufferAddr( instBuf );
        VkAccelerationStructureGeometryKHR tlasGeom{};
        tlasGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlasGeom.geometry.instances = instData;
        AsBuilt tlas = buildAs( VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &tlasGeom, 1 );
        const double buildMs = wallMs( buildT0 );
        std::printf( "BLAS %zuB TLAS %zuB build+copy wall %.1f ms (excluded from timing)\n", static_cast<std::size_t>( blDataBuf.size ), tlas.bytes, buildMs );

        // Descriptors + pipeline.
        GpuBuffer output = createBuffer( static_cast<VkDeviceSize>( threads ) * 16,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false );
        GpuBuffer readback = createBuffer( static_cast<VkDeviceSize>( threads ) * 16,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false );
        VkDescriptorSetLayoutBinding binds[2]{};
        binds[0].binding = 0;
        binds[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        binds[0].descriptorCount = 1;
        binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        binds[1].binding = 1;
        binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[1].descriptorCount = 1;
        binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutBinding* bindPtr = binds;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2;
        dslci.pBindings = bindPtr;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        vkCheck( p_vkCreateDescriptorSetLayout( device, &dslci, nullptr, &dsl ), "dsl" );
        VkDescriptorPoolSize poolSizes[2] = { { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 } };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = poolSizes;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        vkCheck( p_vkCreateDescriptorPool( device, &dpci, nullptr, &dpool ), "dpool" );
        VkDescriptorSetLayout dslArr[1] = { dsl };
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = dslArr;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        vkCheck( p_vkAllocateDescriptorSets( device, &dsai, &dset ), "allocSets" );
        VkWriteDescriptorSetAccelerationStructureKHR asWrite{};
        asWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &tlas.as;
        VkDescriptorBufferInfo bufInfo{};
        bufInfo.buffer = output.buf;
        bufInfo.offset = 0;
        bufInfo.range = VK_WHOLE_SIZE;
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].pNext = &asWrite;
        writes[0].dstSet = dset;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = dset;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &bufInfo;
        p_vkUpdateDescriptorSets( device, 2, writes, 0, nullptr );

        // Shader SPIR-V next to exe.
        std::vector<std::uint32_t> spirv;
        {
            char exePath[MAX_PATH] = {};
            GetModuleFileNameA( nullptr, exePath, MAX_PATH );
            std::string spvPath( exePath );
            spvPath = spvPath.substr( 0, spvPath.find_last_of( "\\/" ) + 1 ) + "vkpeak.spv";
            std::ifstream in( spvPath, std::ios::binary | std::ios::ate );
            if ( !in ) throw std::runtime_error( "vkpeak.spv not found next to exe: " + spvPath );
            const std::size_t sz = static_cast<std::size_t>( in.tellg() );
            spirv.resize( sz / 4 );
            in.seekg( 0 );
            in.read( reinterpret_cast<char*>( spirv.data() ), sz );
        }
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spirv.size() * 4;
        smci.pCode = spirv.data();
        VkShaderModule shaderMod = VK_NULL_HANDLE;
        vkCheck( p_vkCreateShaderModule( device, &smci, nullptr, &shaderMod ), "shaderMod" );
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof( std::uint32_t );
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout playout = VK_NULL_HANDLE;
        vkCheck( p_vkCreatePipelineLayout( device, &plci, nullptr, &playout ), "pipelineLayout" );
        VkPipelineShaderStageCreateInfo ssci{};
        ssci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ssci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ssci.module = shaderMod;
        ssci.pName = "main";
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = ssci;
        cpci.layout = playout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        vkCheck( p_vkCreateComputePipelines( device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline ), "createPipeline" );

        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        VkQueryPool qpool = VK_NULL_HANDLE;
        vkCheck( p_vkCreateQueryPool( device, &qpci, nullptr, &qpool ), "queryPool" );

        const std::uint32_t workgroups = static_cast<std::uint32_t>( threads / 256 );
        const std::uint32_t loops32 = static_cast<std::uint32_t>( loops );
        auto recordDispatch = [&]( bool timed ) {
            if ( timed ) p_vkCmdResetQueryPool( cmd, qpool, 0, 2 );
            if ( timed ) p_vkCmdWriteTimestamp( cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0 );
            p_vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline );
            p_vkCmdBindDescriptorSets( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, nullptr );
            p_vkCmdPushConstants( cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof( loops32 ), &loops32 );
            const long long n = timed ? reps : 2;
            for ( long long r = 0; r < n; ++r ) p_vkCmdDispatch( cmd, workgroups, 1, 1 );
            if ( timed ) p_vkCmdWriteTimestamp( cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1 );
        };
        // Warmup (excluded).
        {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkCheck( p_vkResetCommandBuffer( cmd, 0 ), "resetWarm" );
            vkCheck( p_vkBeginCommandBuffer( cmd, &bi ), "beginWarm" );
            recordDispatch( false );
            vkCheck( p_vkEndCommandBuffer( cmd ), "endWarm" );
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkCheck( p_vkQueueSubmit( queue, 1, &si, VK_NULL_HANDLE ), "submitWarm" );
            vkCheck( p_vkQueueWaitIdle( queue ), "waitWarm" );
        }

        ClockSampler sampler;
        sampler.start();
        std::thread samplerThread;
        if ( sampler.available ) samplerThread = std::thread( &ClockSampler::run, &sampler );
        {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkCheck( p_vkResetCommandBuffer( cmd, 0 ), "resetTimed" );
            vkCheck( p_vkBeginCommandBuffer( cmd, &bi ), "beginTimed" );
            recordDispatch( true );
            vkCheck( p_vkEndCommandBuffer( cmd ), "endTimed" );
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkCheck( p_vkQueueSubmit( queue, 1, &si, VK_NULL_HANDLE ), "submitTimed" );
            vkCheck( p_vkQueueWaitIdle( queue ), "waitTimed" );
        }
        if ( samplerThread.joinable() ) { sampler.stop.store( true ); samplerThread.join(); }
        std::uint64_t ts[2] = { 0, 0 };
        vkCheck( p_vkGetQueryPoolResults( device, qpool, 0, 2, sizeof( ts ), ts, sizeof( std::uint64_t ),
                                          VK_QUERY_RESULT_64_BIT ), "getResults" );
        const double totalMs = static_cast<double>( ts[1] - ts[0] ) * static_cast<double>( props.limits.timestampPeriod ) / 1e6;
        const double msPerRep = totalMs / static_cast<double>( reps );

        {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkCheck( p_vkResetCommandBuffer( cmd, 0 ), "resetReadback" );
            vkCheck( p_vkBeginCommandBuffer( cmd, &bi ), "beginReadback" );
            VkBufferCopy region{};
            region.size = static_cast<VkDeviceSize>( threads ) * 16;
            p_vkCmdCopyBuffer( cmd, output.buf, readback.buf, 1, &region );
            vkCheck( p_vkEndCommandBuffer( cmd ), "endReadback" );
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vkCheck( p_vkQueueSubmit( queue, 1, &si, VK_NULL_HANDLE ), "submitReadback" );
            vkCheck( p_vkQueueWaitIdle( queue ), "waitReadback" );
        }
        const std::uint32_t* outData = static_cast<const std::uint32_t*>( readback.mapped );
        std::size_t mism = 0;
        for ( long long i = 0; i < threads; ++i )
        {
            const std::uint32_t miss = outData[i * 4 + 0];
            const std::uint32_t hit  = outData[i * 4 + 2];
            if ( miss != static_cast<std::uint32_t>( loops ) || hit != 0 ) ++mism;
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

        const bool fresh = !std::ifstream( "results/vkclus.csv" ).good();
        std::ofstream csv( "results/vkclus.csv", std::ios::app );
        if ( fresh )
            csv << "scene,nTri,threads,loops,reps,totalMs,msPerRep,raysPerS,triTestsPerS,avgSmMHz,triPerSmClock,triTF_at46flops,mismatches,notes\n";
        csv << "vk_cluster_rayquery," << nTri << "," << threads << "," << loops << "," << reps << "," << totalMs << ","
            << msPerRep << "," << raysPerS << "," << triPerS << "," << avgMHz << "," << perSmClock << ","
            << triPerS * 46.0 / 1e12 << "," << mism << ",Vulkan rayQuery BLAS trisat; timestamp queries; NVML clock\n";

        // Cleanup (best effort; process exits right after).
        p_vkDestroyPipeline( device, pipeline, nullptr );
        p_vkDestroyShaderModule( device, shaderMod, nullptr );
        p_vkDestroyPipelineLayout( device, playout, nullptr );
        p_vkDestroyQueryPool( device, qpool, nullptr );
        p_vkDestroyDescriptorPool( device, dpool, nullptr );
        p_vkDestroyDescriptorSetLayout( device, dsl, nullptr );
        p_vkDestroyAccelerationStructureKHR( device, tlas.as, nullptr );
        destroyBuffer( blSrcInfoBuf );
        destroyBuffer( blDstAddrBuf );
        destroyBuffer( blScratchBuf );
        destroyBuffer( blDataBuf );
        destroyBuffer( clusterSrcInfoBuf );
        destroyBuffer( clusterDstAddrBuf );
        destroyBuffer( clusterScratchBuf );
        destroyBuffer( clusterDataBuf );
        destroyBuffer( indexBuf );
        destroyBuffer( readback );
        destroyBuffer( output );
        destroyBuffer( instBuf );
        destroyBuffer( tlas.scratch );
        destroyBuffer( tlas.storage );
                destroyBuffer( vertexBuf );
        destroyBuffer( staging );
        p_vkDestroyCommandPool( device, cmdPool, nullptr );
        p_vkDestroyDevice( device, nullptr );
        cleanupInstance();
        return mism == 0 ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}