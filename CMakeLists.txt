cmake_minimum_required(VERSION 3.24)
project(RTCoreCompute CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED CUDAToolkit_ROOT AND EXISTS "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5")
  set(CUDAToolkit_ROOT "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5" CACHE PATH "CUDA toolkit root")
endif()
find_package(CUDAToolkit REQUIRED)

add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  add_compile_options(/W4 /permissive-)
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

# --- engine library ---
add_library(rtcc STATIC
  src/context.cpp
  src/buffer.cpp
  src/scene.cpp
  src/pipeline.cpp
  src/batch.cpp)
target_include_directories(rtcc PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OPTIX_INCLUDE_DIR})
if(TARGET CUDA::cudart)
  target_link_libraries(rtcc PUBLIC CUDA::cudart)
endif()
if(TARGET CUDA::cuda_driver)
  target_link_libraries(rtcc PUBLIC CUDA::cuda_driver)
endif()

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