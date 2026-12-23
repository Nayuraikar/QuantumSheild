cmake_minimum_required(VERSION 3.18)
project(QuantumShield VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CTest)
option(QS_ENABLE_CUDA "Build CUDA components when a CUDA compiler is available" ON)
option(QS_ENABLE_OPENMP "Build OpenMP matrix-vector workload when OpenMP is available" ON)
option(QS_ENABLE_MPI "Build MPI matrix-vector workload when MPI is available" ON)
option(QS_ENABLE_STAGE1 "Build Stage 1 NTT mapping study" ON)
option(QS_ENABLE_STAGE2 "Build Stage 2 reduction study" ON)
option(QS_ENABLE_STAGE3 "Build Stage 3 matrix generation study" ON)
option(QS_ENABLE_STAGE4 "Build Stage 4 study benchmark" ON)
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

        if(QS_ENABLE_MPI AND MPI_C_FOUND)
            add_library(quantumshield_mpi_cuda STATIC src/math/qs_matvec_mpi_cuda.c)
            target_include_directories(quantumshield_mpi_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
            target_link_libraries(quantumshield_mpi_cuda PUBLIC quantumshield_cpu quantumshield_cuda CUDA::cudart MPI::MPI_C)
            target_compile_definitions(quantumshield_mpi_cuda PUBLIC QS_HAVE_MPI=1 QS_HAVE_CUDA=1)
            target_link_libraries(qs_matvec_benchmark PRIVATE quantumshield_mpi_cuda)
            if(BUILD_TESTING)
                add_executable(test_matvec_mpi_cuda tests/test_matvec_mpi_cuda.c)
                target_link_libraries(test_matvec_mpi_cuda PRIVATE quantumshield_mpi_cuda)
                foreach(QS_MPI_CUDA_RANKS 1 2)
                    add_test(NAME matrix_vector_mpi_cuda_${QS_MPI_CUDA_RANKS}_ranks
                        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${QS_MPI_CUDA_RANKS}
                                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_matvec_mpi_cuda> ${MPIEXEC_POSTFLAGS})
                endforeach()
                set_tests_properties(matrix_vector_mpi_cuda_1_ranks matrix_vector_mpi_cuda_2_ranks
                    PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()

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

        if(QS_ENABLE_STAGE2)
            add_library(quantumshield_stage2_cuda STATIC cuda/stage2/reduction_study.cu)
            target_include_directories(quantumshield_stage2_cuda
                PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage2)
            set_target_properties(quantumshield_stage2_cuda PROPERTIES
                CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
            if(BUILD_TESTING)
                add_executable(test_stage2_cuda tests/test_stage2_cuda.cu)
                target_link_libraries(test_stage2_cuda PRIVATE quantumshield_stage2_cuda quantumshield_cpu CUDA::cudart)
                set_target_properties(test_stage2_cuda PROPERTIES
                    CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                    CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
                add_test(NAME stage2_cuda_reductions COMMAND test_stage2_cuda)
                set_tests_properties(stage2_cuda_reductions PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()

        if(QS_ENABLE_STAGE1)
            add_library(quantumshield_stage1_cuda STATIC cuda/stage1/ntt_mappings.cu)
            target_include_directories(quantumshield_stage1_cuda
                PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage1 ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage2)
            target_link_libraries(quantumshield_stage1_cuda PUBLIC quantumshield_cpu)
            set_target_properties(quantumshield_stage1_cuda PROPERTIES
                CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
            if(BUILD_TESTING)
                add_executable(test_stage1_cuda tests/test_stage1_cuda.cu)
                target_link_libraries(test_stage1_cuda PRIVATE quantumshield_stage1_cuda quantumshield_cpu CUDA::cudart)
                set_target_properties(test_stage1_cuda PROPERTIES
                    CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                    CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
                add_test(NAME stage1_cuda_mappings COMMAND test_stage1_cuda)
                set_tests_properties(stage1_cuda_mappings PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()

        if(QS_ENABLE_STAGE3)
            add_library(quantumshield_stage3_cuda STATIC cuda/stage3/sample_ntt.cu)
            target_include_directories(quantumshield_stage3_cuda
                PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage3 ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage1 ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage2)
            target_link_libraries(quantumshield_stage3_cuda PUBLIC quantumshield_stage3_cpu quantumshield_cpu)
            set_target_properties(quantumshield_stage3_cuda PROPERTIES
                CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
            if(BUILD_TESTING)
                add_executable(test_stage3_cuda tests/test_stage3_cuda.cu)
                target_link_libraries(test_stage3_cuda PRIVATE quantumshield_stage3_cuda quantumshield_stage3_cpu quantumshield_cpu CUDA::cudart)
                set_target_properties(test_stage3_cuda PROPERTIES
                    CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                    CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
                add_test(NAME stage3_cuda_matrix_gen COMMAND test_stage3_cuda)
                set_tests_properties(stage3_cuda_matrix_gen PROPERTIES SKIP_RETURN_CODE 77)
            endif()
        endif()

        if(QS_ENABLE_STAGE4 AND QS_ENABLE_STAGE1 AND QS_ENABLE_STAGE2 AND QS_ENABLE_STAGE3)
            add_executable(qs_study_benchmark
                benchmarks/study_benchmark.c
                cuda/stage4/study_gpu_info.cu)
            target_link_libraries(qs_study_benchmark PRIVATE
                quantumshield_cpu
                quantumshield_cuda
                quantumshield_stage1_cuda
                quantumshield_stage2_cuda
                quantumshield_stage3_cuda
                quantumshield_stage3_cpu
                CUDA::cudart
                m)
            target_compile_definitions(qs_study_benchmark PRIVATE
                QS_SOURCE_REVISION="${QS_SOURCE_REVISION}"
                QS_SOURCE_DIRTY="${QS_SOURCE_DIRTY}"
                QS_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
                QS_COMPILER="${CMAKE_C_COMPILER_ID}-${CMAKE_C_COMPILER_VERSION}")
            set_target_properties(qs_study_benchmark PROPERTIES
                CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED YES
                CUDA_ARCHITECTURES "${QS_EFFECTIVE_CUDA_ARCHITECTURES}")
        endif()
    else()
        message(STATUS "CUDA compiler not found; building CPU components only")
    endif()
endif()

if(QS_ENABLE_STAGE3)
    add_library(quantumshield_stage3_cpu STATIC
        src/symmetric/qs_shake128.c
        src/sampling/qs_sample_ntt.c)
    target_include_directories(quantumshield_stage3_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(quantumshield_stage3_cpu PUBLIC quantumshield_cpu)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(quantumshield_stage3_cpu PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()

    add_library(quantumshield_mlkem_cpu STATIC
        src/symmetric/qs_sha3.c
        src/mlkem/qs_mlkem_ek.c)
    target_include_directories(quantumshield_mlkem_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(quantumshield_mlkem_cpu PUBLIC quantumshield_stage3_cpu quantumshield_cpu)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(quantumshield_mlkem_cpu PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    if(QS_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
        target_link_libraries(quantumshield_mlkem_cpu PUBLIC quantumshield_stage3_cuda quantumshield_cuda CUDA::cudart)
        target_compile_definitions(quantumshield_mlkem_cpu PUBLIC QS_HAVE_CUDA=1)
    endif()

    add_executable(qs_mlkem_ek_benchmark benchmarks/mlkem_ek_benchmark.c)
    target_link_libraries(qs_mlkem_ek_benchmark PRIVATE quantumshield_mlkem_cpu m)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(qs_mlkem_ek_benchmark PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    target_compile_definitions(qs_mlkem_ek_benchmark PRIVATE
        QS_SOURCE_REVISION="${QS_SOURCE_REVISION}"
        QS_SOURCE_DIRTY="${QS_SOURCE_DIRTY}"
        QS_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
        QS_COMPILER="${CMAKE_C_COMPILER_ID}-${CMAKE_C_COMPILER_VERSION}")
endif()

if(BUILD_TESTING)
    if(QS_ENABLE_STAGE2)
        add_executable(test_stage2_host tests/test_stage2_host.cpp)
        target_include_directories(test_stage2_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage2)
        target_link_libraries(test_stage2_host PRIVATE quantumshield_cpu)
        set_target_properties(test_stage2_host PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES)
        add_test(NAME stage2_host_reductions COMMAND test_stage2_host)
    endif()
    if(QS_ENABLE_STAGE1)
        add_executable(test_stage1_host tests/test_stage1_host.cpp)
        target_include_directories(test_stage1_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage1 ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage2)
        target_link_libraries(test_stage1_host PRIVATE quantumshield_cpu)
        set_target_properties(test_stage1_host PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES)
        add_test(NAME stage1_host_mappings COMMAND test_stage1_host)
    endif()
    if(QS_ENABLE_STAGE3)
        add_executable(test_stage3_host tests/test_stage3_host.cpp)
        target_include_directories(test_stage3_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage3 ${CMAKE_CURRENT_SOURCE_DIR}/cuda/stage2)
        target_link_libraries(test_stage3_host PRIVATE quantumshield_stage3_cpu quantumshield_cpu)
        set_target_properties(test_stage3_host PROPERTIES CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES)
        add_test(NAME stage3_host_matrix_gen COMMAND test_stage3_host)

        add_executable(test_mlkem_ek tests/test_mlkem_ek.c)
        target_include_directories(test_mlkem_ek PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_link_libraries(test_mlkem_ek PRIVATE quantumshield_mlkem_cpu)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(test_mlkem_ek PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
        endif()
        add_test(NAME mlkem_ek_acvp_vectors COMMAND test_mlkem_ek)
    endif()
endif()
