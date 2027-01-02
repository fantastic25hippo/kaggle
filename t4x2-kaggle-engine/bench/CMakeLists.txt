cmake_minimum_required(VERSION 3.20)
project(t4x2_kaggle_engine_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

if(T4X2_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # Explicit -gencode below pins sm_75 SASS only (no PTX, no other arch).
  set(CMAKE_CUDA_ARCHITECTURES OFF)

  find_package(CUDAToolkit REQUIRED)

  add_executable(microbench_t4x2 microbench_t4x2.cu)
  target_include_directories(microbench_t4x2 PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_options(microbench_t4x2 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
      -O3
      -gencode arch=compute_75,code=sm_75
      --ptxas-options=-v
      --expt-relaxed-constexpr
      -Xcompiler=-O3,-mavx2>
  )
  target_link_libraries(microbench_t4x2 PRIVATE CUDA::cudart Threads::Threads)
endif()

add_executable(l1_cgroup_no_mmap_gate l1_cgroup_no_mmap_gate.cpp)
target_compile_options(l1_cgroup_no_mmap_gate PRIVATE -O3 -mavx2 -pthread)
target_link_libraries(l1_cgroup_no_mmap_gate PRIVATE Threads::Threads)

enable_testing()
set(L1_GATE_CTEST_FILE "${CMAKE_CURRENT_BINARY_DIR}/ctest_l1_gate_16m.bin")
add_custom_command(
  OUTPUT "${L1_GATE_CTEST_FILE}"
  COMMAND dd if=/dev/zero "of=${L1_GATE_CTEST_FILE}" bs=1048576 count=16 status=none
  COMMENT "Generating 16 MiB bounded fixture for l1_cgroup_no_mmap_gate CTest"
  VERBATIM
)
add_custom_target(l1_cgroup_no_mmap_gate_fixture ALL DEPENDS "${L1_GATE_CTEST_FILE}")
add_test(
  NAME l1_cgroup_no_mmap_gate_slice
  COMMAND l1_cgroup_no_mmap_gate
          --path "${L1_GATE_CTEST_FILE}"
          --mode slice
          --slice-bytes 16777216
          --workers 4
          --chunk-bytes 1048576
)
