cmake_minimum_required(VERSION 3.16)
project(t4x2_runtime CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

option(T4X2_ENABLE_CUDA "Enable pinned cudaHostAlloc / stream_h2d H2D path" OFF)

# Single-source hardware config: parse configs/hardware/t4x2.json at configure
# time with built-in string(JSON ...) and generate t4x2_hardware_config.hpp.
# Zero runtime C++ JSON parser. Override with -DT4X2_HARDWARE_JSON=<path>.
set(T4X2_HARDWARE_JSON "${CMAKE_CURRENT_SOURCE_DIR}/../../configs/hardware/t4x2.json"
    CACHE FILEPATH "Hardware config JSON consumed at CMake configure time")
if(NOT EXISTS "${T4X2_HARDWARE_JSON}")
    message(FATAL_ERROR "T4X2_HARDWARE_JSON not found: ${T4X2_HARDWARE_JSON}")
endif()
file(READ "${T4X2_HARDWARE_JSON}" T4X2_HARDWARE_JSON_TEXT)
foreach(T4X2_HW_FIELD IN ITEMS
        vram_per_gpu_mib vram_safety_headroom_mib engine_cap20_guard_mib
        ring_min_mib pinned_hard_cap_mib host_ram_ceiling_mib host_ram_headroom_mib)
    string(JSON T4X2_HW_${T4X2_HW_FIELD}_RAW ERROR_VARIABLE T4X2_HW_JSON_ERR
           GET "${T4X2_HARDWARE_JSON_TEXT}" ${T4X2_HW_FIELD})
    if(T4X2_HW_JSON_ERR)
        message(FATAL_ERROR
            "T4X2_HARDWARE_JSON ${T4X2_HARDWARE_JSON} missing/invalid required field '${T4X2_HW_FIELD}': ${T4X2_HW_JSON_ERR}")
    endif()
endforeach()
set(T4X2_HW_VRAM_PER_GPU_MIB "${T4X2_HW_vram_per_gpu_mib_RAW}")
set(T4X2_HW_VRAM_SAFETY_HEADROOM_MIB "${T4X2_HW_vram_safety_headroom_mib_RAW}")
set(T4X2_HW_ENGINE_CAP20_GUARD_MIB "${T4X2_HW_engine_cap20_guard_mib_RAW}")
set(T4X2_HW_RING_MIN_MIB "${T4X2_HW_ring_min_mib_RAW}")
set(T4X2_HW_PINNED_HARD_CAP_MIB "${T4X2_HW_pinned_hard_cap_mib_RAW}")
set(T4X2_HW_HOST_RAM_CEILING_MIB "${T4X2_HW_host_ram_ceiling_mib_RAW}")
set(T4X2_HW_HOST_RAM_HEADROOM_MIB "${T4X2_HW_host_ram_headroom_mib_RAW}")
math(EXPR T4X2_HW_SAFETY_CEILING_MIB
     "${T4X2_HW_VRAM_PER_GPU_MIB} - ${T4X2_HW_VRAM_SAFETY_HEADROOM_MIB}")
set(T4X2_GENERATED_HW_HEADER "${CMAKE_CURRENT_BINARY_DIR}/t4x2_hardware_config.hpp")
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/t4x2_hardware_config.hpp.in"
               "${T4X2_GENERATED_HW_HEADER}" @ONLY)

add_library(t4x2_runtime STATIC
    capacity_planner.cpp
    transport.cpp
)
target_sources(t4x2_runtime PRIVATE "${T4X2_GENERATED_HW_HEADER}")
target_include_directories(t4x2_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(t4x2_runtime PUBLIC Threads::Threads)

if(T4X2_ENABLE_CUDA)
    target_compile_definitions(t4x2_runtime PUBLIC T4X2_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(t4x2_runtime PUBLIC CUDA::cudart)
endif()

enable_testing()
add_executable(test_runtime tests/test_runtime.cpp)
target_include_directories(test_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_compile_definitions(test_runtime PRIVATE T4X2_RUNTIME_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(TARGET t4x2_models)
    target_link_libraries(test_runtime PRIVATE t4x2_runtime t4x2_models)
else()
    # Standalone runtime build: runtime tests read descriptors through the model registry.
    file(GLOB T4X2_MODEL_PLUGIN_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/../models/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../models/*/*.cpp"
    )
    list(FILTER T4X2_MODEL_PLUGIN_SOURCES EXCLUDE REGEX "/tests/")
    target_sources(test_runtime PRIVATE ${T4X2_MODEL_PLUGIN_SOURCES})
    target_link_libraries(test_runtime PRIVATE t4x2_runtime)
endif()
add_test(NAME test_runtime COMMAND test_runtime)

add_executable(test_role_doorbell_pipeline tests/test_role_doorbell_pipeline.cpp)
target_include_directories(test_role_doorbell_pipeline PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(test_role_doorbell_pipeline PRIVATE -Wall -Wextra)
target_link_libraries(test_role_doorbell_pipeline PRIVATE Threads::Threads)
add_test(NAME test_role_doorbell_pipeline COMMAND test_role_doorbell_pipeline)

add_executable(bench_role_doorbell_pipeline tests/bench_role_doorbell_pipeline.cpp)
target_include_directories(bench_role_doorbell_pipeline PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(bench_role_doorbell_pipeline PRIVATE -O2 -Wall -Wextra)
target_link_libraries(bench_role_doorbell_pipeline PRIVATE Threads::Threads)
