cmake_minimum_required(VERSION 3.18)
project(QuantumShield VERSION 0.1.0 LANGUAGES C)

include(CTest)
option(QS_ENABLE_CUDA "Build CUDA components when a CUDA compiler is available" ON)
set(QS_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures for QuantumShield targets (empty uses the detected toolchain default)")

add_library(quantumshield_cpu STATIC
    src/math/qs_math.c
    src/math/qs_poly.c
    src/ntt/qs_ntt.c
)
target_include_directories(quantumshield_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(quantumshield_cpu PUBLIC c_std_11)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(quantumshield_cpu PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(BUILD_TESTING)
    add_executable(test_math tests/test_math.c)
    target_link_libraries(test_math PRIVATE quantumshield_cpu)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_math PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    add_test(NAME math_arithmetic COMMAND test_math)

    add_executable(test_poly_ntt tests/test_poly_ntt.c)
    target_link_libraries(test_poly_ntt PRIVATE quantumshield_cpu)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_poly_ntt PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    add_test(NAME polynomial_and_ntt COMMAND test_poly_ntt)
endif()

if(QS_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        if(QS_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "${QS_CUDA_ARCHITECTURES}")
        endif()

        add_library(quantumshield_cuda STATIC
            cuda/math/polynomial.cu
            cuda/ntt/ntt_basic.cu
            cuda/ntt/intt.cu
            cuda/ntt/base_mul.cu
            cuda/kernels/poly_mul.cu
            cuda/runtime/gpu_memory.cu
            cuda/runtime/dispatch.cu
            cuda/runtime/awacs.cu
        )
        target_include_directories(quantumshield_cuda
            PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        )
        target_link_libraries(quantumshield_cuda PUBLIC quantumshield_cpu)
        set_target_properties(quantumshield_cuda PROPERTIES
            CUDA_STANDARD 14
            CUDA_STANDARD_REQUIRED YES
        )

        add_executable(qs_cuda_device_info cuda/runtime/device_info.cu)
        set_target_properties(qs_cuda_device_info PROPERTIES
            CUDA_STANDARD 14
            CUDA_STANDARD_REQUIRED YES
        )

        if(BUILD_TESTING)
            add_executable(test_cuda tests/test_cuda.cu)
            target_include_directories(test_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
            target_link_libraries(test_cuda PRIVATE quantumshield_cuda quantumshield_cpu)
            set_target_properties(test_cuda PROPERTIES
                CUDA_STANDARD 14
                CUDA_STANDARD_REQUIRED YES
            )
            add_test(NAME cuda_correctness COMMAND test_cuda)
            set_tests_properties(cuda_correctness PROPERTIES SKIP_RETURN_CODE 77)
        endif()

        add_executable(qs_cuda_benchmark benchmarks/cuda_benchmark.cu)
        target_include_directories(qs_cuda_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
        target_link_libraries(qs_cuda_benchmark PRIVATE quantumshield_cuda quantumshield_cpu)
        execute_process(COMMAND git rev-parse --short HEAD
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            OUTPUT_VARIABLE QS_SOURCE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(NOT QS_SOURCE_REVISION)
            set(QS_SOURCE_REVISION "unknown")
        endif()
        target_compile_definitions(qs_cuda_benchmark PRIVATE
            QS_SOURCE_REVISION="${QS_SOURCE_REVISION}"
            QS_BUILD_TYPE="$<CONFIG>")
        set_target_properties(qs_cuda_benchmark PROPERTIES
            CUDA_STANDARD 14
            CUDA_STANDARD_REQUIRED YES
        )
    else()
        message(STATUS "CUDA compiler not found; building CPU components only")
    endif()
endif()
