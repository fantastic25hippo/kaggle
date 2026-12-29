cmake_minimum_required(VERSION 3.24)
project(t4x2_kaggle_engine_bench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# Explicit -gencode below pins sm_75 SASS only (no PTX, no other arch).
set(CMAKE_CUDA_ARCHITECTURES OFF)

find_package(Threads REQUIRED)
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

add_executable(l1_cgroup_no_mmap_gate l1_cgroup_no_mmap_gate.cpp)
target_compile_options(l1_cgroup_no_mmap_gate PRIVATE -O3 -mavx2 -pthread)
target_link_libraries(l1_cgroup_no_mmap_gate PRIVATE Threads::Threads)
