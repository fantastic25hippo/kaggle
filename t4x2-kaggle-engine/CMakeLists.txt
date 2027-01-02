cmake_minimum_required(VERSION 3.20)
project(t4x2_kaggle_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Keep CPU tuning portable (no -march=native) for sm_75 / laptop parity.
set(GGML_NATIVE OFF CACHE BOOL "Disable native CPU tuning (GGML_NATIVE=OFF)" FORCE)
add_compile_definitions(GGML_NATIVE=OFF)

find_program(T4X2_NVCC nvcc)
if(NOT DEFINED T4X2_ENABLE_CUDA)
  if(T4X2_NVCC)
    set(T4X2_ENABLE_CUDA ON CACHE BOOL "Enable CUDA runtime probes and libcuda driver resolution" FORCE)
  else()
    set(T4X2_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA runtime probes and libcuda driver resolution" FORCE)
  endif()
else()
  set(T4X2_ENABLE_CUDA "${T4X2_ENABLE_CUDA}" CACHE BOOL "Enable CUDA runtime probes" FORCE)
endif()

# Explicit T4 driver resolution on Kaggle T4 x2; preserve LD_LIBRARY_PATH at runtime.
set(T4X2_LIBCUDA_PATH "/usr/local/nvidia/lib64/libcuda.so.1" CACHE FILEPATH
    "Explicit libcuda.so.1 driver path for CUDA builds")

if(T4X2_ENABLE_CUDA)
  if(NOT T4X2_NVCC)
    message(FATAL_ERROR "T4X2_ENABLE_CUDA=ON but nvcc was not found in PATH")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "T4 x2 sm_75-only target" FORCE)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES 75)
  find_package(CUDAToolkit REQUIRED)
  if(EXISTS "${T4X2_LIBCUDA_PATH}")
    set(T4X2_RESOLVED_LIBCUDA "${T4X2_LIBCUDA_PATH}")
  else()
    message(FATAL_ERROR "CUDA enabled but driver library not found at ${T4X2_LIBCUDA_PATH}")
  endif()
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
endif()

add_library(t4x2_obs STATIC
  obs/cli.cpp
  obs/telemetry.cpp
  obs/preflight.cpp
  obs/waterfall.cpp
  obs/layer_tap.cpp
  obs/cuda_guard.cpp
)
target_include_directories(t4x2_obs PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/obs")
target_compile_options(t4x2_obs PRIVATE -Wall -Wextra -Wpedantic)
if(T4X2_ENABLE_CUDA)
  target_compile_definitions(t4x2_obs PUBLIC T4X2_ENABLE_CUDA=1)
  target_link_libraries(t4x2_obs PUBLIC CUDA::cudart "${T4X2_RESOLVED_LIBCUDA}")
endif()

enable_testing()
add_executable(obs_tests obs/tests/test_obs.cpp)
target_link_libraries(obs_tests PRIVATE t4x2_obs)
target_compile_options(obs_tests PRIVATE -Wall -Wextra)
add_test(NAME obs_tests COMMAND obs_tests)

# Parallel worktrees add pillars independently; only descend when present so
# merges never need to touch this file.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/CMakeLists.txt")
  add_subdirectory(runtime)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/CMakeLists.txt")
  add_subdirectory(models)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
  # bench/ compiles CUDA microbenchmarks; skip cleanly on CPU-only local hosts.
  find_program(T4X2_BENCH_NVCC nvcc)
  if(T4X2_BENCH_NVCC)
    add_subdirectory(bench)
  else()
    message(STATUS "Skipping bench/ (nvcc not found; CPU-only local build)")
  endif()
endif()

if(TARGET t4x2_runtime AND TARGET t4x2_models)
  add_executable(t4x2-engine src/t4x2_engine_main.cpp)
  target_include_directories(t4x2-engine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/obs"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime"
    "${CMAKE_CURRENT_SOURCE_DIR}/models"
  )
  target_compile_definitions(t4x2-engine PRIVATE T4X2_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(t4x2-engine PRIVATE -Wall -Wextra)
  target_link_libraries(t4x2-engine PRIVATE t4x2_obs t4x2_runtime t4x2_models)

  add_test(NAME t4x2_engine_help COMMAND t4x2-engine --help)
  add_test(NAME t4x2_engine_plan_only_nemochonk
    COMMAND t4x2-engine --plan-only --model nemochonk --ring-mib 1280
            --obs-dir "${CMAKE_CURRENT_BINARY_DIR}/ctest_obs_plan_nemochonk")
  set_tests_properties(t4x2_engine_plan_only_nemochonk PROPERTIES
    PASS_REGULAR_EXPRESSION "-c 4096")
  add_test(NAME t4x2_engine_plan_only_qwen35moe
    COMMAND t4x2-engine --plan-only --model qwen35moe --ring-mib 1280
            --obs-dir "${CMAKE_CURRENT_BINARY_DIR}/ctest_obs_plan_qwen35moe")
  set_tests_properties(t4x2_engine_plan_only_qwen35moe PROPERTIES
    PASS_REGULAR_EXPRESSION "-c 4096")
  add_test(NAME t4x2_engine_plan_only_ctx_below_min
    COMMAND t4x2-engine --plan-only --model nemochonk --ring-mib 1280 --ctx-size 256
            --obs-dir "${CMAKE_CURRENT_BINARY_DIR}/ctest_obs_plan_ctx_min")
  set_tests_properties(t4x2_engine_plan_only_ctx_below_min PROPERTIES
    WILL_FAIL TRUE)
  add_test(NAME t4x2_engine_plan_only_ctx_exceeds_kv_budget
    COMMAND t4x2-engine --plan-only --model nemochonk --ring-mib 1280 --ctx-size 200000
            --obs-dir "${CMAKE_CURRENT_BINARY_DIR}/ctest_obs_plan_ctx_oom")
  set_tests_properties(t4x2_engine_plan_only_ctx_exceeds_kv_budget PROPERTIES
    WILL_FAIL TRUE)
endif()

