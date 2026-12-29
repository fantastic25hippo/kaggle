cmake_minimum_required(VERSION 3.16)
project(t4x2_runtime CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

option(T4X2_ENABLE_CUDA "Enable pinned cudaHostAlloc / stream_h2d H2D path" OFF)

add_library(t4x2_runtime STATIC
    parallel_loader.cpp
    capacity_planner.cpp
    pinned_ring.cpp
    tiered_expert_cache.cpp
    transport.cpp
)
target_include_directories(t4x2_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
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
