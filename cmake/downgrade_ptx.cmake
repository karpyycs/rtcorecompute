# downgrade_ptx.cmake — rewrite the PTX .version line to 8.8.
# CUDA 13.5 nvcc emits a PTX version the driver-bundled OptiX 9.0.2 JIT rejects
# (OPTIX_ERROR_UNSUPPORTED_ABI_VERSION); 8.8 is accepted on this stack.
if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT)
  message(FATAL_ERROR "downgrade_ptx.cmake needs -DINPUT= -DOUTPUT=")
endif()
file(READ "${INPUT}" _ptx)
string(REGEX REPLACE "\\.version [0-9]+\\.[0-9]+" ".version 8.8" _ptx "${_ptx}")
file(WRITE "${OUTPUT}" "${_ptx}")