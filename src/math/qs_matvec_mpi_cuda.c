#include "qs_matvec.h"
#include "qs_cuda.h"

#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int fail_rank(int rank, const char *reason)
{
    (void)fprintf(stderr, "MPI+CUDA matvec rank %d: %s\n", rank, reason);
    return -1;
}

int qs_matvec_ntt_mpi_cuda(int k, size_t n, uint64_t seed,
                           qs_matvec_result_t *root_out, double *total_ms,
                           double *compute_ms, double *communication_ms,
                           double *cuda_runtime_ms, double *mpi_control_ms)
{
    int rank = 0, ranks = 0, local_rank = 0, devices = 0;
    MPI_Comm local = MPI_COMM_NULL;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) != MPI_SUCCESS ||
        MPI_Comm_size(MPI_COMM_WORLD, &ranks) != MPI_SUCCESS)
        return fail_rank(rank, "MPI communicator query failed");

    const int valid = k >= 2 && k <= QS_MATVEC_MAX_K && n > 0U &&
        (rank != 0 || root_out != NULL) &&
        n <= (size_t)INT32_MAX / sizeof(qs_matvec_key_t) &&
        n <= (size_t)INT32_MAX / sizeof(qs_matvec_result_t);
    int all = 0;
    if (MPI_Allreduce(&valid, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS)
        return fail_rank(rank, "argument validation all-reduce failed");
    if (all == 0) return fail_rank(rank, "invalid arguments or missing root output buffer");

    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                            MPI_INFO_NULL, &local) != MPI_SUCCESS)
        return fail_rank(rank, "shared-memory communicator creation failed");
    if (MPI_Comm_rank(local, &local_rank) != MPI_SUCCESS) {
        (void)MPI_Comm_free(&local);
        return fail_rank(rank, "local rank query failed");
    }
    int gpu_ok = qs_cuda_device_count(&devices) == 0 && local_rank < devices;
    if (gpu_ok) gpu_ok = qs_cuda_set_device(local_rank) == 0;
    (void)MPI_Comm_free(&local);
    if (MPI_Allreduce(&gpu_ok, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS)
        return fail_rank(rank, "GPU availability all-reduce failed");
    if (all == 0) return fail_rank(rank, "no GPU available for this local rank");

    const size_t quotient = n / (size_t)ranks;
    const size_t remainder = n % (size_t)ranks;
    const size_t local_count = quotient + ((size_t)rank < remainder ? 1U : 0U);
    qs_matvec_key_t *root_keys = rank == 0 ? malloc(n * sizeof(*root_keys)) : NULL;
    qs_matvec_key_t *local_keys = local_count ? malloc(local_count * sizeof(*local_keys)) : NULL;
    qs_matvec_result_t *local_results = local_count
        ? malloc(local_count * sizeof(*local_results)) : NULL;
    int *key_counts = rank == 0 ? malloc((size_t)ranks * sizeof(*key_counts)) : NULL;
    int *key_offsets = rank == 0 ? malloc((size_t)ranks * sizeof(*key_offsets)) : NULL;
    int *result_counts = rank == 0 ? malloc((size_t)ranks * sizeof(*result_counts)) : NULL;
    int *result_offsets = rank == 0 ? malloc((size_t)ranks * sizeof(*result_offsets)) : NULL;
    int allocated = (rank != 0 || (root_keys && key_counts && key_offsets &&
                                   result_counts && result_offsets)) &&
                    (local_count == 0U || (local_keys && local_results));
    if (MPI_Allreduce(&allocated, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS) {
        (void)fail_rank(rank, "allocation validation all-reduce failed");
        goto fail;
    }
    if (all == 0) {
        (void)fail_rank(rank, "host allocation failed on one or more ranks");
        goto fail;
    }
    if (rank == 0) {
        size_t key_at = 0U, result_at = 0U;
        for (int process = 0; process < ranks; ++process) {
            const size_t count = quotient + ((size_t)process < remainder ? 1U : 0U);
            key_counts[process] = (int)(count * sizeof(qs_matvec_key_t));
            key_offsets[process] = (int)(key_at * sizeof(qs_matvec_key_t));
            result_counts[process] = (int)(count * sizeof(qs_matvec_result_t));
            result_offsets[process] = (int)(result_at * sizeof(qs_matvec_result_t));
            key_at += count;
            result_at += count;
        }
    }

    int status = 0;
    if (rank == 0 && qs_matvec_generate(root_keys, n, k, seed) != 0) status = -1;
    if (MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD) != MPI_SUCCESS) {
        (void)fail_rank(rank, "input-generation status broadcast failed");
        goto fail;
    }
    if (status != 0) {
        (void)fail_rank(rank, "serial input generation failed on rank 0");
        goto fail;
    }

    const double start = MPI_Wtime();
    double communication = 0.0;
    const double scatter_start = MPI_Wtime();
    if (MPI_Scatterv(root_keys, key_counts, key_offsets, MPI_BYTE, local_keys,
                     (int)(local_count * sizeof(*local_keys)), MPI_BYTE, 0,
                     MPI_COMM_WORLD) != MPI_SUCCESS) {
        status = -1;
        (void)fail_rank(rank, "MPI_Scatterv of key bytes failed");
    }
    communication += MPI_Wtime() - scatter_start;

    qs_cuda_matvec_timing_t timing = {0};
    if (status == 0 && qs_cuda_matvec_ntt(local_keys, local_count, local_results,
                                           &timing) != 0) {
        status = -1;
        (void)fail_rank(rank, "local CUDA matvec failed");
    }
    if (MPI_Allreduce(&status, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS) {
        (void)fail_rank(rank, "CUDA status all-reduce failed");
        goto fail;
    }
    if (all != 0) {
        if (status == 0) (void)fail_rank(rank, "CUDA matvec failed on another rank");
        goto fail;
    }

    const double gather_start = MPI_Wtime();
    if (MPI_Gatherv(local_results, (int)(local_count * sizeof(*local_results)), MPI_BYTE,
                    root_out, result_counts, result_offsets, MPI_BYTE, 0,
                    MPI_COMM_WORLD) != MPI_SUCCESS) {
        status = -1;
        (void)fail_rank(rank, "MPI_Gatherv of result bytes failed");
    }
    communication += MPI_Wtime() - gather_start;
    if (MPI_Allreduce(&status, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS) {
        (void)fail_rank(rank, "gather status all-reduce failed");
        goto fail;
    }
    if (all != 0) {
        if (status == 0) (void)fail_rank(rank, "MPI_Gatherv failed on another rank");
        goto fail;
    }

    double local_total = MPI_Wtime() - start, total = 0.0, compute = 0.0;
    double max_communication = 0.0, local_cuda_runtime = 0.0, max_cuda_runtime = 0.0;
    double local_mpi_control = 0.0, max_mpi_control = 0.0;
    local_cuda_runtime = (timing.end_to_end_ms - timing.device_compute_ms) / 1000.0;
    local_mpi_control = local_total - communication - timing.end_to_end_ms / 1000.0;
    if (local_cuda_runtime < 0.0) local_cuda_runtime = 0.0;
    if (local_mpi_control < 0.0) local_mpi_control = 0.0;
    int reduce_status = MPI_Allreduce(&local_total, &total, 1, MPI_DOUBLE,
                                      MPI_MAX, MPI_COMM_WORLD) == MPI_SUCCESS ? 0 : -1;
    if (MPI_Allreduce(&timing.device_compute_ms, &compute, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS) reduce_status = -1;
    if (MPI_Allreduce(&communication, &max_communication, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS) reduce_status = -1;
    if (MPI_Allreduce(&local_cuda_runtime, &max_cuda_runtime, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS) reduce_status = -1;
    if (MPI_Allreduce(&local_mpi_control, &max_mpi_control, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS) reduce_status = -1;
    if (reduce_status != 0) {
        (void)fail_rank(rank, "timing reductions failed");
        goto fail;
    }
    if (total_ms) *total_ms = total * 1000.0;
    if (compute_ms) *compute_ms = compute;
    if (communication_ms) *communication_ms = max_communication * 1000.0;
    if (cuda_runtime_ms) *cuda_runtime_ms = max_cuda_runtime * 1000.0;
    if (mpi_control_ms) *mpi_control_ms = max_mpi_control * 1000.0;
    free(root_keys); free(local_keys); free(local_results);
    free(key_counts); free(key_offsets); free(result_counts); free(result_offsets);
    return 0;

fail:
    free(root_keys); free(local_keys); free(local_results);
    free(key_counts); free(key_offsets); free(result_counts); free(result_offsets);
    return -1;
}
