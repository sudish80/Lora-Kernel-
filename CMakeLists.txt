cmake_minimum_required(VERSION 3.16)
project(lora_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Which micro-kernel to compile in:
#   native  - best for the build machine (-march=native)
#   avx512  - AVX-512F (Skylake-SP / Ice Lake / Sapphire Rapids / Zen 4+)
#   avx2    - AVX2 + FMA (Haswell+ / Zen 1+)
#   generic - portable C++ (any CPU, including ARM)
set(LORA_ISA "native" CACHE STRING "native | avx512 | avx2 | generic")

find_package(OpenMP REQUIRED COMPONENTS CXX)

if(LORA_ISA STREQUAL "native")
  set(LORA_ISA_FLAGS -march=native)
elseif(LORA_ISA STREQUAL "avx512")
  set(LORA_ISA_FLAGS -mavx512f -mavx2 -mfma)
elseif(LORA_ISA STREQUAL "avx2")
  set(LORA_ISA_FLAGS -mavx2 -mfma)
elseif(LORA_ISA STREQUAL "generic")
  set(LORA_ISA_FLAGS "")
else()
  message(FATAL_ERROR "Unknown LORA_ISA='${LORA_ISA}'")
endif()

set(LORA_SOURCES src/gemm.cpp src/lora.cpp)

add_library(lora_kernels_obj OBJECT ${LORA_SOURCES})
set_target_properties(lora_kernels_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(lora_kernels_obj PUBLIC include PRIVATE src)
target_compile_options(lora_kernels_obj PRIVATE -O3 -Wall -Wextra ${LORA_ISA_FLAGS})
target_link_libraries(lora_kernels_obj PUBLIC OpenMP::OpenMP_CXX)

add_library(lora_kernels STATIC $<TARGET_OBJECTS:lora_kernels_obj>)
target_include_directories(lora_kernels PUBLIC include)
target_link_libraries(lora_kernels PUBLIC OpenMP::OpenMP_CXX)

add_library(lora_kernels_shared SHARED $<TARGET_OBJECTS:lora_kernels_obj>)
set_target_properties(lora_kernels_shared PROPERTIES OUTPUT_NAME lora_kernels)
target_include_directories(lora_kernels_shared PUBLIC include)
target_link_libraries(lora_kernels_shared PUBLIC OpenMP::OpenMP_CXX)

add_executable(test_lora tests/test_lora.cpp)
target_include_directories(test_lora PRIVATE src)
target_compile_options(test_lora PRIVATE -O2 -Wall -Wextra)
target_link_libraries(test_lora PRIVATE lora_kernels)

add_executable(bench_lora bench/bench_lora.cpp)
target_compile_options(bench_lora PRIVATE -O2 -Wall -Wextra)
target_link_libraries(bench_lora PRIVATE lora_kernels)

enable_testing()
add_test(NAME test_lora COMMAND test_lora)

# Before/after comparison and the fine-tuning demo
add_executable(before_after bench/before_after.cpp)
target_compile_options(before_after PRIVATE -O2 ${LORA_ISA_FLAGS})
target_link_libraries(before_after PRIVATE lora_kernels)

add_executable(finetune_demo examples/finetune_demo.cpp)
target_compile_options(finetune_demo PRIVATE -O2 -Wall -Wextra)
target_link_libraries(finetune_demo PRIVATE lora_kernels)
