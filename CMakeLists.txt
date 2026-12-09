cmake_minimum_required(VERSION 3.24)
if(EXISTS "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe")
  set(CMAKE_CUDA_COMPILER "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe" CACHE FILEPATH "CUDA compiler")
endif()
project(RTCoreCompute CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED CUDAToolkit_ROOT AND EXISTS "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5")
  set(CUDAToolkit_ROOT "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5" CACHE PATH "CUDA toolkit root")
endif()
find_package(CUDAToolkit REQUIRED)

add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
endif()

set(OPTIX_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/optix/include)

# --- device PTX: nvcc -ptx, then downgrade .version to 8.8 for the OptiX 9.0.2 JIT ---
find_program(RTCC_NVCC nvcc PATHS ${CUDAToolkit_BIN_DIR} NO_DEFAULT_PATH)
if(NOT RTCC_NVCC)
  set(RTCC_NVCC ${CUDAToolkit_ROOT}/bin/nvcc.exe)
endif()

set(RTCC_PTX_RAW ${CMAKE_BINARY_DIR}/rtcc_raw.ptx)
set(RTCC_PTX ${CMAKE_BINARY_DIR}/rtcc.ptx)
add_custom_command(
  OUTPUT ${RTCC_PTX}
  COMMAND ${RTCC_NVCC} -ptx -arch=compute_89 -O3 -std=c++17
          -I${CMAKE_CURRENT_SOURCE_DIR}/include
          -I${OPTIX_INCLUDE_DIR}
          -DNOMINMAX
          ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen.cu -o ${RTCC_PTX_RAW}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${RTCC_PTX_RAW} -DOUTPUT=${RTCC_PTX}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/device/params.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/include/rtcorecompute/types.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  COMMENT "Compiling raygen.cu to PTX (version downgraded to 8.8)"
  VERBATIM)
add_custom_target(rtcc_ptx ALL DEPENDS ${RTCC_PTX})

# --- minimal saturation PTX (rtpeak_demo only; lean raygen for occupancy test) ---
set(RTCC_SAT_PTX_RAW ${CMAKE_BINARY_DIR}/rtcc_sat_raw.ptx)
set(RTCC_SAT_PTX ${CMAKE_BINARY_DIR}/rtcc_sat.ptx)
add_custom_command(
  OUTPUT ${RTCC_SAT_PTX}
  COMMAND ${RTCC_NVCC} -ptx -arch=compute_89 -O3 -std=c++17
          -I${CMAKE_CURRENT_SOURCE_DIR}/include
          -I${OPTIX_INCLUDE_DIR}
          -DNOMINMAX
          ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_sat.cu -o ${RTCC_SAT_PTX_RAW}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${RTCC_SAT_PTX_RAW} -DOUTPUT=${RTCC_SAT_PTX}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_sat.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/device/params.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/include/rtcorecompute/types.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  COMMENT "Compiling raygen_sat.cu to PTX (version downgraded to 8.8)"
  VERBATIM)
add_custom_target(rtcc_sat_ptx ALL DEPENDS ${RTCC_SAT_PTX})

set(RTCC_SAT1_PTX_RAW ${CMAKE_BINARY_DIR}/rtcc_sat1_raw.ptx)
set(RTCC_SAT1_PTX ${CMAKE_BINARY_DIR}/rtcc_sat1.ptx)
add_custom_command(
  OUTPUT ${RTCC_SAT1_PTX}
  COMMAND ${RTCC_NVCC} -ptx -arch=compute_89 -O3 -std=c++17
          -I${CMAKE_CURRENT_SOURCE_DIR}/include
          -I${OPTIX_INCLUDE_DIR}
          -DNOMINMAX
          ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_sat1.cu -o ${RTCC_SAT1_PTX_RAW}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${RTCC_SAT1_PTX_RAW} -DOUTPUT=${RTCC_SAT1_PTX}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_sat1.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/device/params.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/include/rtcorecompute/types.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  COMMENT "Compiling raygen_sat1.cu to PTX (version downgraded to 8.8)"
  VERBATIM)
add_custom_target(rtcc_sat1_ptx ALL DEPENDS ${RTCC_SAT1_PTX})

set(RTCC_SATDMM_PTX_RAW ${CMAKE_BINARY_DIR}/rtcc_satdmm_raw.ptx)
set(RTCC_SATDMM_PTX ${CMAKE_BINARY_DIR}/rtcc_satdmm.ptx)
add_custom_command(
  OUTPUT ${RTCC_SATDMM_PTX}
  COMMAND ${RTCC_NVCC} -ptx -arch=compute_89 -O3 -std=c++17
          -I${CMAKE_CURRENT_SOURCE_DIR}/include
          -I${OPTIX_INCLUDE_DIR}
          -DNOMINMAX
          ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_satdmm.cu -o ${RTCC_SATDMM_PTX_RAW}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${RTCC_SATDMM_PTX_RAW} -DOUTPUT=${RTCC_SATDMM_PTX}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_satdmm.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/device/params.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/include/rtcorecompute/types.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  COMMENT "Compiling raygen_satdmm.cu to PTX (version downgraded to 8.8)"
  VERBATIM)
add_custom_target(rtcc_satdmm_ptx ALL DEPENDS ${RTCC_SATDMM_PTX})

set(RTCC_SATCUST_PTX_RAW ${CMAKE_BINARY_DIR}/rtcc_satcust_raw.ptx)
set(RTCC_SATCUST_PTX ${CMAKE_BINARY_DIR}/rtcc_satcust.ptx)
add_custom_command(
  OUTPUT ${RTCC_SATCUST_PTX}
  COMMAND ${RTCC_NVCC} -ptx -arch=compute_89 -O3 -std=c++17
          -I${CMAKE_CURRENT_SOURCE_DIR}/include
          -I${OPTIX_INCLUDE_DIR}
          -DNOMINMAX
          ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_satcust.cu -o ${RTCC_SATCUST_PTX_RAW}
  COMMAND ${CMAKE_COMMAND} -DINPUT=${RTCC_SATCUST_PTX_RAW} -DOUTPUT=${RTCC_SATCUST_PTX}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/device/raygen_satcust.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/device/params.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/include/rtcorecompute/types.hpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cmake/downgrade_ptx.cmake
  COMMENT "Compiling raygen_satcust.cu to PTX (version downgraded to 8.8)"
  VERBATIM)
add_custom_target(rtcc_satcust_ptx ALL DEPENDS ${RTCC_SATCUST_PTX})

# --- engine library ---
add_library(rtcc STATIC
  src/context.cpp
  src/buffer.cpp
  src/scene.cpp
  src/pipeline.cpp
  src/batch.cpp
  src/ray_sort.cu)
target_include_directories(rtcc PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OPTIX_INCLUDE_DIR})
if(TARGET CUDA::cudart)
  target_link_libraries(rtcc PUBLIC CUDA::cudart)
endif()
if(TARGET CUDA::cuda_driver)
  target_link_libraries(rtcc PUBLIC CUDA::cuda_driver)
endif()
# OptiX is loaded at RUNTIME, not linked: context.cpp includes optix_stubs.h,
# whose inline wrappers dispatch through the OptiX function table loaded by
# optixInit() via LoadLibrary("nvoptix.dll") / dlopen("libnvoptix.so.1").
# There is intentionally NO link-time OptiX library (verified: the Windows
# binary has no nvoptix import). On Linux the stub loader needs dlopen().
if(NOT WIN32)
  target_link_libraries(rtcc PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_definitions(rtcc PRIVATE CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
set_target_properties(rtcc PROPERTIES CUDA_ARCHITECTURES 89)

function(rtcc_add_executable name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE rtcc)
  add_dependencies(${name} rtcc_ptx)
  add_custom_command(TARGET ${name} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_PTX} $<TARGET_FILE_DIR:${name}>/rtcc.ptx
    COMMENT "Copying rtcc.ptx next to ${name}")
endfunction()

rtcc_add_executable(rtcc_test tests/correctness_test.cpp)
rtcc_add_executable(rtcc_bench benchmarks/bench.cpp)
if(MSVC)
  set_source_files_properties(src/ray_sort.cu PROPERTIES COMPILE_OPTIONS "-Xcompiler=/Zc:preprocessor")
else()
  # GCC does not emit external copies of the extern "C" inline stub wrappers
  # defined in optix_stubs.h (included by context.cpp); MSVC does (COMDAT).
  # Without this, Linux links fail with undefined optix* references from
  # TUs that only see the declarations in optix.h.
  set_source_files_properties(src/context.cpp PROPERTIES COMPILE_OPTIONS "-fkeep-inline-functions")
endif()
target_link_libraries(rtcc_bench PRIVATE CUDA::cudart rtccquery)
target_compile_definitions(rtcc_bench PRIVATE CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
set_target_properties(rtcc_bench PROPERTIES CUDA_ARCHITECTURES 89)

# --- Phase-2 spatial query application (library + demo with CUDA baseline) ---
add_library(rtccquery STATIC src/query_engine.cpp)
target_include_directories(rtccquery PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rtccquery PUBLIC rtcc)

add_executable(spatial_query_demo apps/spatial_query_demo.cpp src/cuda_query.cu)
target_link_libraries(spatial_query_demo PRIVATE rtccquery CUDA::cudart)
set_target_properties(spatial_query_demo PROPERTIES CUDA_ARCHITECTURES 89)
add_dependencies(spatial_query_demo rtcc_ptx)
add_custom_command(TARGET spatial_query_demo POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_PTX} $<TARGET_FILE_DIR:spatial_query_demo>/rtcc.ptx
  COMMENT "Copying rtcc.ptx next to spatial_query_demo")

# --- RT peak saturation microbenchmark (NVML clocks) ---
add_executable(rtpeak_demo apps/rtpeak_demo.cpp)
target_link_libraries(rtpeak_demo PRIVATE rtcc CUDA::cudart)
# NVML: prefer the driver runtime lib (/usr/lib64-nvidia/libnvidia-ml.so on
# Colab) over CUDA stub libs; fall back to toolkit/system search.
find_library(RTCC_NVML_LIB NAMES nvidia-ml libnvidia-ml.so
  PATHS /usr/lib64-nvidia ${CUDAToolkit_ROOT}/lib/x64 NO_DEFAULT_PATH)
if(NOT RTCC_NVML_LIB)
  find_library(RTCC_NVML_LIB NAMES nvidia-ml)
endif()
if(RTCC_NVML_LIB)
  message(STATUS "NVML: ${RTCC_NVML_LIB}")
endif()
if(RTCC_NVML_LIB)
  target_link_libraries(rtpeak_demo PRIVATE ${RTCC_NVML_LIB})
endif()
set_target_properties(rtpeak_demo PROPERTIES CUDA_ARCHITECTURES 89)
add_dependencies(rtpeak_demo rtcc_ptx rtcc_sat_ptx rtcc_sat1_ptx rtcc_satdmm_ptx rtcc_satcust_ptx)
add_custom_command(TARGET rtpeak_demo POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_PTX} $<TARGET_FILE_DIR:rtpeak_demo>/rtcc.ptx
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_SAT_PTX} $<TARGET_FILE_DIR:rtpeak_demo>/rtcc_sat.ptx
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_SAT1_PTX} $<TARGET_FILE_DIR:rtpeak_demo>/rtcc_sat1.ptx
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_SATDMM_PTX} $<TARGET_FILE_DIR:rtpeak_demo>/rtcc_satdmm.ptx
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_SATCUST_PTX} $<TARGET_FILE_DIR:rtpeak_demo>/rtcc_satcust.ptx
  COMMENT "Copying rtcc.ptx/rtcc_sat.ptx/rtcc_sat1.ptx/rtcc_satdmm.ptx/rtcc_satcust.ptx next to rtpeak_demo")

if(WIN32) # Vulkan/DXR apps are Windows-only (dynamic loader + D3D12)
# --- Vulkan rayQuery saturation benchmark (distinct driver path) ---
add_executable(vkpeak_demo apps/vkpeak_demo.cpp)
target_include_directories(vkpeak_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include)
find_library(RTCC_NVML_LIB_VK nvml PATHS ${CUDAToolkit_ROOT}/lib/x64 NO_DEFAULT_PATH)
if(RTCC_NVML_LIB_VK)
  target_link_libraries(vkpeak_demo PRIVATE ${RTCC_NVML_LIB_VK})
endif()
find_program(RTCC_GLSLANG NAMES glslangValidator glslang
  PATHS "C:/Users/Administrator/AppData/Local/Temp/opencode/glslang/bin")
if(RTCC_GLSLANG)
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/vkpeak.spv
    COMMAND ${RTCC_GLSLANG} -V --target-env vulkan1.3 ${CMAKE_CURRENT_SOURCE_DIR}/apps/vkpeak.comp -o ${CMAKE_BINARY_DIR}/vkpeak.spv
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/apps/vkpeak.comp
    COMMENT "Compiling vkpeak.comp to SPIR-V"
    VERBATIM)
  add_custom_target(vkpeak_spv ALL DEPENDS ${CMAKE_BINARY_DIR}/vkpeak.spv)
  add_dependencies(vkpeak_demo vkpeak_spv)
  add_custom_command(TARGET vkpeak_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/vkpeak.spv $<TARGET_FILE_DIR:vkpeak_demo>/vkpeak.spv
    COMMENT "Copying vkpeak.spv next to vkpeak_demo")
else()
  message(WARNING "glslangValidator/glslang not found: vkpeak.spv will not be built (vkpeak_demo needs it at runtime)")
endif()

# --- Vulkan NV cluster-AS saturation benchmark (rayQuery over clusters bottom-level) ---
add_executable(vkclus_demo apps/vkclus_demo.cpp)
target_include_directories(vkclus_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include)
if(RTCC_NVML_LIB_VK)
  target_link_libraries(vkclus_demo PRIVATE ${RTCC_NVML_LIB_VK})
endif()
if(RTCC_GLSLANG)
  add_dependencies(vkclus_demo vkpeak_spv)
  add_custom_command(TARGET vkclus_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/vkpeak.spv $<TARGET_FILE_DIR:vkclus_demo>/vkpeak.spv
    COMMENT "Copying vkpeak.spv next to vkclus_demo")
endif()

# --- Vulkan pipeline-mode custom-AABB saturation benchmark ---
add_executable(vkbox_demo apps/vkbox_demo.cpp)
target_include_directories(vkbox_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan/include)
if(RTCC_NVML_LIB_VK)
  target_link_libraries(vkbox_demo PRIVATE ${RTCC_NVML_LIB_VK})
endif()
if(RTCC_GLSLANG)
  foreach(vkstage rgen rmiss rchit rint)
    add_custom_command(
      OUTPUT ${CMAKE_BINARY_DIR}/vkbox.${vkstage}.spv
      COMMAND ${RTCC_GLSLANG} -V --target-env vulkan1.3 -S ${vkstage} ${CMAKE_CURRENT_SOURCE_DIR}/apps/vkbox.${vkstage} -o ${CMAKE_BINARY_DIR}/vkbox.${vkstage}.spv
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/apps/vkbox.${vkstage}
      COMMENT "Compiling vkbox.${vkstage} to SPIR-V"
      VERBATIM)
  endforeach()
  add_custom_target(vkbox_spv ALL DEPENDS ${CMAKE_BINARY_DIR}/vkbox.rgen.spv ${CMAKE_BINARY_DIR}/vkbox.rmiss.spv ${CMAKE_BINARY_DIR}/vkbox.rchit.spv ${CMAKE_BINARY_DIR}/vkbox.rint.spv)
  add_dependencies(vkbox_demo vkbox_spv)
  add_custom_command(TARGET vkbox_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/vkbox.rgen.spv $<TARGET_FILE_DIR:vkbox_demo>/vkbox.rgen.spv
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/vkbox.rmiss.spv $<TARGET_FILE_DIR:vkbox_demo>/vkbox.rmiss.spv
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/vkbox.rchit.spv $<TARGET_FILE_DIR:vkbox_demo>/vkbox.rchit.spv
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/vkbox.rint.spv $<TARGET_FILE_DIR:vkbox_demo>/vkbox.rint.spv
    COMMENT "Copying vkbox SPIR-V next to vkbox_demo")
endif()

# --- DXR inline RayQuery saturation benchmark (D3D12) ---
add_executable(dxrpeak_demo apps/dxrpeak_demo.cpp)
if(RTCC_NVML_LIB_VK)
  target_link_libraries(dxrpeak_demo PRIVATE ${RTCC_NVML_LIB_VK})
endif()
find_program(RTCC_DXC NAMES dxc
  PATHS "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64" "C:/Program Files (x86)/Windows Kits/10/bin/10.0.19041.0/x64")
if(RTCC_DXC)
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dxrpeak.dxil
    COMMAND ${RTCC_DXC} -T cs_6_5 -E main ${CMAKE_CURRENT_SOURCE_DIR}/apps/dxrpeak.hlsl -Fo ${CMAKE_BINARY_DIR}/dxrpeak.dxil
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/apps/dxrpeak.hlsl
    COMMENT "Compiling dxrpeak.hlsl to DXIL"
    VERBATIM)
  add_custom_target(dxrpeak_dxil ALL DEPENDS ${CMAKE_BINARY_DIR}/dxrpeak.dxil)
  add_dependencies(dxrpeak_demo dxrpeak_dxil)
  add_custom_command(TARGET dxrpeak_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/dxrpeak.dxil $<TARGET_FILE_DIR:dxrpeak_demo>/dxrpeak.dxil
    COMMENT "Copying dxrpeak.dxil next to dxrpeak_demo")
else()
  message(WARNING "dxc not found: dxrpeak.dxil will not be built (dxrpeak_demo needs it at runtime)")
endif()

endif() # WIN32

# --- Research apps (RT-as-computation experiments) ---
foreach(app pointloc_demo extremum_demo nn_demo encoding_demo nn2_demo payload_demo pointpayload_demo pointfield_demo chase_demo twobounce_demo chase2_demo peelk_demo bfs_demo)
  add_executable(${app} apps/${app}.cpp src/cuda_query.cu src/extremum_kernel.cu src/nn_kernel.cu)
  target_link_libraries(${app} PRIVATE rtcc CUDA::cudart)
  set_target_properties(${app} PROPERTIES CUDA_ARCHITECTURES 89)
  add_dependencies(${app} rtcc_ptx)
  add_custom_command(TARGET ${app} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTCC_PTX} $<TARGET_FILE_DIR:${app}>/rtcc.ptx
    COMMENT "Copying rtcc.ptx next to ${app}")
endforeach()