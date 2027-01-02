cmake_minimum_required(VERSION 3.16)
project(t4x2_models CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(T4X2_WERROR "Treat C++ compiler warnings as errors" OFF)

add_library(t4x2_models STATIC
    registry.cpp
    qwen35moe/qwen35moe_plugin.cpp
    nemochonk/nemochonk_plugin.cpp
)
target_include_directories(t4x2_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_compile_options(t4x2_models PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>
    $<$<AND:$<BOOL:${T4X2_WERROR}>,$<COMPILE_LANGUAGE:CXX>>:-Werror>
)

if(NOT TARGET t4x2_runtime)
    add_subdirectory(../runtime ${CMAKE_CURRENT_BINARY_DIR}/runtime)
endif()

enable_testing()
add_executable(test_models tests/test_models.cpp)
target_include_directories(test_models PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_link_libraries(test_models PRIVATE t4x2_models t4x2_runtime)
target_compile_options(test_models PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>
    $<$<AND:$<BOOL:${T4X2_WERROR}>,$<COMPILE_LANGUAGE:CXX>>:-Werror>
)
add_test(NAME test_models COMMAND test_models)
