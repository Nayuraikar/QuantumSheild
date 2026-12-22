#include "qs_matvec.h"

#include <limits.h>
#include <mpi.h>
#include <stdint.h>
#include <stdlib.h>

static int max_double(double local_value, double *maximum)
{
    return MPI_Allreduce(&local_value, maximum, 1, MPI_DOUBLE, MPI_MAX,
                         MPI_COMM_WORLD) == MPI_SUCCESS ? 0 : -1;
}

int qs_matvec_ntt_mpi(int k, size_t key_count, uint64_t seed,
                      qs_matvec_result_t *root_results,
                      double *total_ms, double *compute_ms,
                      double *communication_ms)
{
    int rank = 0, ranks = 0;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) != MPI_SUCCESS ||
        MPI_Comm_size(MPI_COMM_WORLD, &ranks) != MPI_SUCCESS || ranks < 1) return -1;
    if (total_ms != NULL) *total_ms = 0.0;
    if (compute_ms != NULL) *compute_ms = 0.0;
    if (communication_ms != NULL) *communication_ms = 0.0;

    int valid = k >= 2 && k <= QS_MATVEC_MAX_K && key_count > 0U &&
        (rank != 0 || root_results != NULL);
    if (key_count > (size_t)INT_MAX / sizeof(qs_matvec_key_t) ||
        key_count > (size_t)INT_MAX / sizeof(qs_matvec_result_t)) valid = 0;
    int all_valid = 0;
    if (MPI_Allreduce(&valid, &all_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS ||
        !all_valid) return -1;

    const size_t quotient = key_count / (size_t)ranks;
    const size_t remainder = key_count % (size_t)ranks;
    const size_t local_count = quotient + ((size_t)rank < remainder ? 1U : 0U);
    qs_matvec_key_t *root_keys = rank == 0
        ? (qs_matvec_key_t *)malloc(key_count * sizeof(qs_matvec_key_t)) : NULL;
    qs_matvec_key_t *local_keys = local_count != 0U
        ? (qs_matvec_key_t *)malloc(local_count * sizeof(qs_matvec_key_t)) : NULL;
    qs_matvec_result_t *local_results = local_count != 0U
        ? (qs_matvec_result_t *)malloc(local_count * sizeof(qs_matvec_result_t)) : NULL;
    int allocation_ok = (rank != 0 || root_keys != NULL) &&
        (local_count == 0U || (local_keys != NULL && local_results != NULL));
    int all_allocated = 0;
    if (MPI_Allreduce(&allocation_ok, &all_allocated, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD) != MPI_SUCCESS || !all_allocated) {
        free(root_keys); free(local_keys); free(local_results);
        return -1;
    }

    int *key_counts = rank == 0 ? (int *)malloc((size_t)ranks * sizeof(int)) : NULL;
    int *key_offsets = rank == 0 ? (int *)malloc((size_t)ranks * sizeof(int)) : NULL;
    int *result_counts = rank == 0 ? (int *)malloc((size_t)ranks * sizeof(int)) : NULL;
    int *result_offsets = rank == 0 ? (int *)malloc((size_t)ranks * sizeof(int)) : NULL;
    allocation_ok = rank != 0 || (key_counts != NULL && key_offsets != NULL &&
                                  result_counts != NULL && result_offsets != NULL);
    if (MPI_Allreduce(&allocation_ok, &all_allocated, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD) != MPI_SUCCESS || !all_allocated) {
        free(root_keys); free(local_keys); free(local_results);
        free(key_counts); free(key_offsets); free(result_counts); free(result_offsets);
        return -1;
    }
    if (rank == 0) {
        size_t offset = 0U;
        for (int process = 0; process < ranks; ++process) {
            const size_t process_count = quotient +
                ((size_t)process < remainder ? 1U : 0U);
            key_counts[process] = (int)(process_count * sizeof(qs_matvec_key_t));
            key_offsets[process] = (int)(offset * sizeof(qs_matvec_key_t));
            result_counts[process] = (int)(process_count * sizeof(qs_matvec_result_t));
            result_offsets[process] = (int)(offset * sizeof(qs_matvec_result_t));
            offset += process_count;
        }
    }

    int operation_status = 0;
    if (rank == 0 && qs_matvec_generate(root_keys, key_count, k, seed) != 0)
        operation_status = -1;
    if (MPI_Bcast(&operation_status, 1, MPI_INT, 0, MPI_COMM_WORLD) != MPI_SUCCESS ||
        operation_status != 0) {
        free(root_keys); free(local_keys); free(local_results);
        free(key_counts); free(key_offsets); free(result_counts); free(result_offsets);
        return -1;
    }

    const double total_start = MPI_Wtime();
    if (MPI_Barrier(MPI_COMM_WORLD) != MPI_SUCCESS) operation_status = -1;
    double communication_seconds = 0.0;
    const double scatter_start = MPI_Wtime();
    if (operation_status == 0 && MPI_Scatterv(root_keys, key_counts, key_offsets,
            MPI_BYTE, local_keys, (int)(local_count * sizeof(qs_matvec_key_t)),
            MPI_BYTE, 0, MPI_COMM_WORLD) != MPI_SUCCESS) operation_status = -1;
    communication_seconds += MPI_Wtime() - scatter_start;

    double compute_seconds = 0.0;
    if (operation_status == 0 && local_count != 0U) {
        const double compute_start = MPI_Wtime();
        if (qs_matvec_ntt(local_keys, local_count, local_results) != 0)
            operation_status = -1;
        compute_seconds = MPI_Wtime() - compute_start;
    }
    int all_computed = 0;
    if (MPI_Allreduce(&operation_status, &all_computed, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD) != MPI_SUCCESS || all_computed != 0) {
        free(root_keys); free(local_keys); free(local_results);
        free(key_counts); free(key_offsets); free(result_counts); free(result_offsets);
        return -1;
    }

    const double gather_start = MPI_Wtime();
    if (MPI_Gatherv(local_results, (int)(local_count * sizeof(qs_matvec_result_t)),
            MPI_BYTE, root_results, result_counts, result_offsets, MPI_BYTE,
            0, MPI_COMM_WORLD) != MPI_SUCCESS) operation_status = -1;
    communication_seconds += MPI_Wtime() - gather_start;
    const double total_seconds = MPI_Wtime() - total_start;

    double total_max = 0.0, compute_max = 0.0, communication_max = 0.0;
    int reduce_status = 0;
    if (max_double(total_seconds, &total_max) != 0 ||
        max_double(compute_seconds, &compute_max) != 0 ||
        max_double(communication_seconds, &communication_max) != 0)
        reduce_status = -1;
    if (reduce_status == 0) {
        if (total_ms != NULL) *total_ms = total_max * 1000.0;
        if (compute_ms != NULL) *compute_ms = compute_max * 1000.0;
        if (communication_ms != NULL) *communication_ms = communication_max * 1000.0;
    }

    free(root_keys); free(local_keys); free(local_results);
    free(key_counts); free(key_offsets); free(result_counts); free(result_offsets);
    return operation_status == 0 && reduce_status == 0 ? 0 : -1;
}
