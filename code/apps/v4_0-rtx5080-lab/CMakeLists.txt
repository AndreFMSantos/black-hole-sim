add_executable(v4_0-rtx5080-lab main.cu)
target_link_libraries(v4_0-rtx5080-lab PRIVATE bhs_core CUDA::cublas CUDA::cudart)
set_target_properties(v4_0-rtx5080-lab PROPERTIES CUDA_ARCHITECTURES "120")

set(OPTIX_INC "${CMAKE_SOURCE_DIR}/third_party/optix-dev/include")
if(EXISTS "${OPTIX_INC}/optix.h")
  set(OPTIX_PTX "${CMAKE_CURRENT_BINARY_DIR}/optix_debris_device.optixir")
  add_custom_command(
    OUTPUT "${OPTIX_PTX}"
    COMMAND ${CMAKE_CUDA_COMPILER} --optix-ir -arch=sm_120 -O3 -I"${OPTIX_INC}" -o "${OPTIX_PTX}" "${CMAKE_CURRENT_SOURCE_DIR}/optix_debris_device.cu"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/optix_debris_device.cu"
    COMMENT "Compiling OptiX-IR for v4_0-optix-lab"
  )
  add_custom_target(v4_0_optix_ptx DEPENDS "${OPTIX_PTX}")
  add_executable(v4_0-optix-lab optix_debris_host.cu)
  add_dependencies(v4_0-optix-lab v4_0_optix_ptx)
  target_include_directories(v4_0-optix-lab PRIVATE "${OPTIX_INC}")
  target_compile_definitions(v4_0-optix-lab PRIVATE OPTIX_DEBRIS_PTX_PATH="${OPTIX_PTX}")
  target_link_libraries(v4_0-optix-lab PRIVATE CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS})
  set_target_properties(v4_0-optix-lab PROPERTIES CUDA_ARCHITECTURES "120")
endif()

add_executable(v4_0-grmhd-lab grmhd_stencil_lab.cu)
target_link_libraries(v4_0-grmhd-lab PRIVATE CUDA::cudart)
set_target_properties(v4_0-grmhd-lab PROPERTIES CUDA_ARCHITECTURES "120")

add_executable(v4_0-grmhd-solver grmhd_solver.cu)
target_link_libraries(v4_0-grmhd-solver PRIVATE CUDA::cudart)
set_target_properties(v4_0-grmhd-solver PROPERTIES CUDA_ARCHITECTURES "120")

add_executable(v4_0-grsph-lab grsph_lab.cu)
target_link_libraries(v4_0-grsph-lab PRIVATE CUDA::cudart)
set_target_properties(v4_0-grsph-lab PROPERTIES CUDA_ARCHITECTURES "120")
