cmake_minimum_required(VERSION 3.18)
project(QuantumShield VERSION 0.1.0 LANGUAGES C)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CTest)
option(QS_ENABLE_CUDA "Build CUDA components when a CUDA compiler is available" ON)
option(QS_ENABLE_OPENMP "Build OpenMP matrix-vector workload when OpenMP is available" ON)
option(QS_ENABLE_MPI "Build MPI matrix-vector workload when MPI is available" ON)
option(QS_ENABLE_OPENACC "Build OpenACC matrix-vector workload (requires GCC OpenACC offload)" OFF)
set(QS_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures for QuantumShield targets (empty uses the detected toolchain default)")

add_library(quantumshield_cpu STATIC
    src/math/qs_math.c
    src/math/qs_poly.c
    src/ntt/qs_ntt.c
)
target_sources(quantumshield_cpu PRIVATE src/math/qs_matvec.c)
target_include_directories(quantumshield_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(quantumshield_cpu PUBLIC c_std_11)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(quantumshield_cpu PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(QS_ENABLE_MPI)
    find_package(MPI COMPONENTS C QUIET)
    if(QS_ENABLE_MPI AND MPI_C_FOUND)
        target_sources(quantumshield_cpu PRIVATE src/math/qs_matvec_mpi.c)
        target_link_libraries(quantumshield_cpu PUBLIC MPI::MPI_C)
        target_compile_definitions(quantumshield_cpu PUBLIC QS_HAVE_MPI=1)
    else()
        message(WARNING "MPI C compiler/runtime not found; MPI workload is disabled")
    endif()
endif()

if(QS_ENABLE_OPENMP)
    find_package(OpenMP COMPONENTS C)
    if(OpenMP_C_FOUND)
        target_link_libraries(quantumshield_cpu PUBLIC OpenMP::OpenMP_C)
        target_compile_definitions(quantumshield_cpu PUBLIC QS_HAVE_OPENMP=1)
    else()
        message(WARNING "OpenMP C runtime not found; OpenMP workload is disabled")
    endif()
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

    add_executable(test_matvec tests/test_matvec.c)
    target_link_libraries(test_matvec PRIVATE quantumshield_cpu)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_matvec PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    add_test(NAME matrix_vector_ntt_vs_schoolbook COMMAND test_matvec)

    if(QS_ENABLE_MPI AND MPI_C_FOUND)
        add_executable(test_matvec_mpi tests/test_matvec_mpi.c)
        target_link_libraries(test_matvec_mpi PRIVATE quantumshield_cpu)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(test_matvec_mpi PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
        endif()
        foreach(QS_MPI_TEST_RANKS 1 2 4)
            add_test(NAME matrix_vector_mpi_${QS_MPI_TEST_RANKS}_ranks
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${QS_MPI_TEST_RANKS}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_matvec_mpi> ${MPIEXEC_POSTFLAGS})
        endforeach()
    endif()
endif()

add_executable(qs_matvec_benchmark benchmarks/matvec_benchmark.c)
target_link_libraries(qs_matvec_benchmark PRIVATE quantumshield_cpu)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(qs_matvec_benchmark PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

if(QS_ENABLE_OPENACC)
    set(QS_OPENACC_FLAGS
        -fopenacc -foffload=nvptx-none
        -foffload-options=nvptx-none=-misa=sm_35
        -foffload-options=nvptx-none=-Wa,--no-verify
        -fcf-protection=none -fno-stack-protector)
    add_library(quantumshield_openacc STATIC src/math/qs_matvec_openacc.c)
    target_include_directories(quantumshield_openacc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(quantumshield_openacc PUBLIC quantumshield_cpu)
    target_compile_options(quantumshield_openacc PRIVATE ${QS_OPENACC_FLAGS})
    # Keep each option as one shell token; both distinct -foffload-options
    # arguments must survive CMake's link-option de-duplication.
    target_link_options(quantumshield_openacc INTERFACE
        "SHELL:-fopenacc"
        "SHELL:-foffload=nvptx-none"
        "SHELL:-foffload-options=nvptx-none=-misa=sm_35"
        "SHELL:-foffload-options=nvptx-none=-Wa,--no-verify"
        "SHELL:-fcf-protection=none"
        "SHELL:-fno-stack-protector")
    target_compile_definitions(quantumshield_openacc PUBLIC QS_HAVE_OPENACC=1)
    target_link_libraries(qs_matvec_benchmark PRIVATE quantumshield_openacc)
    target_compile_options(qs_matvec_benchmark PRIVATE ${QS_OPENACC_FLAGS})
    if(BUILD_TESTING)
        add_executable(test_matvec_openacc tests/test_matvec_openacc.c)
        target_link_libraries(test_matvec_openacc PRIVATE quantumshield_openacc)
        target_compile_options(test_matvec_openacc PRIVATE ${QS_OPENACC_FLAGS})
        add_test(NAME matrix_vector_openacc_device COMMAND test_matvec_openacc)
    endif()
endif()
execute_process(COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE QS_SOURCE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT QS_SOURCE_REVISION)
    set(QS_SOURCE_REVISION "unknown")
endif()
execute_process(COMMAND git status --porcelain
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE QS_SOURCE_DIRTY OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(QS_SOURCE_DIRTY)
    set(QS_SOURCE_DIRTY "true")
else()
    set(QS_SOURCE_DIRTY "false")
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" QS_BUILD_TYPE_UPPER)
set(QS_EFFECTIVE_C_FLAGS "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${QS_BUILD_TYPE_UPPER}}")
if(OpenMP_C_FOUND)
    string(APPEND QS_EFFECTIVE_C_FLAGS " ${OpenMP_C_FLAGS}")
endif()
if(QS_ENABLE_MPI AND MPI_C_FOUND)
    set(QS_MPI_C_FLAGS "${MPI_C_COMPILE_FLAGS}")
    foreach(QS_MPI_C_FLAG IN LISTS MPI_C_COMPILE_OPTIONS)
        string(APPEND QS_MPI_C_FLAGS " ${QS_MPI_C_FLAG}")
    endforeach()
    string(APPEND QS_EFFECTIVE_C_FLAGS " ${QS_MPI_C_FLAGS}")
endif()
string(APPEND QS_EFFECTIVE_C_FLAGS " -Wall -Wextra -Wpedantic -Wconversion -Wshadow")
target_compile_definitions(qs_matvec_benchmark PRIVATE
    QS_SOURCE_REVISION="${QS_SOURCE_REVISION}"
    QS_SOURCE_DIRTY="${QS_SOURCE_DIRTY}"
    QS_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    QS_COMPILER="${CMAKE_C_COMPILER_ID}-${CMAKE_C_COMPILER_VERSION}"
    QS_BUILD_FLAGS="${QS_EFFECTIVE_C_FLAGS}")

if(QS_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        if(QS_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "${QS_CUDA_ARCHITECTURES}")
            set(QS_EFFECTIVE_CUDA_ARCHITECTURES "${QS_CUDA_ARCHITECTURES}")
        else()
            # OFF preserves the CUDA compiler's default architecture selection
            # without passing an empty CUDA_ARCHITECTURES value to any target.
            set(QS_EFFECTIVE_CUDA_ARCHITECTURES OFF)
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
            cuda/runtime/matvec.cu
        )
        target_include_directories(quantumshield_cuda
            PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        )
        target_link_libraries(quantumshield_cuda PUBLIC quantumshield_cpu)
        set_target_properties(quantumshield_cuda PROPERTIES
            CUDA_STANDARD 14
            CUDA_STANDARD_REQUIRED YES
            CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}"
        )
        target_link_libraries(qs_matvec_benchmark PRIVATE quantumshield_cuda)
        set_property(TARGET qs_matvec_benchmark PROPERTY LINKER_LANGUAGE C)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(qs_matvec_benchmark PRIVATE CUDA::cudart)
        target_compile_definitions(qs_matvec_benchmark PRIVATE QS_HAVE_CUDA=1)

        add_executable(qs_cuda_device_info cuda/runtime/device_info.cu)
        set_target_properties(qs_cuda_device_info PROPERTIES
            CUDA_STANDARD 14
            CUDA_STANDARD_REQUIRED YES
            CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}"
        )

        if(BUILD_TESTING)
            add_executable(test_cuda tests/test_cuda.cu)
            target_include_directories(test_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
            target_link_libraries(test_cuda PRIVATE quantumshield_cuda quantumshield_cpu)
            set_target_properties(test_cuda PROPERTIES
                CUDA_STANDARD 14
                CUDA_STANDARD_REQUIRED YES
                CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}"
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
            CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}"
        )
        set_property(TARGET qs_matvec_benchmark PROPERTY
            CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
    else()
        message(STATUS "CUDA compiler not found; building CPU components only")
    endif()
endif()
