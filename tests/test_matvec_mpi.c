#include "qs_matvec.h"

#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int equal_results(const qs_matvec_result_t *left,
                         const qs_matvec_result_t *right,
                         size_t key_count, int k)
{
    for (size_t key = 0; key < key_count; ++key)
        for (int row = 0; row < k; ++row)
            for (int coefficient = 0; coefficient < 256; ++coefficient)
                if (left[key].value[row].coefficients[coefficient] !=
                    right[key].value[row].coefficients[coefficient]) return 0;
    return 1;
}

int main(int argc, char **argv)
{
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return EXIT_FAILURE;
    int rank = 0, ranks = 0;
    (void)MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    (void)MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const size_t key_counts[] = {17U, 1U};
    int failed = 0;

    for (int k = 2; k <= 4 && !failed; ++k) {
        for (size_t index = 0; index < sizeof(key_counts) / sizeof(key_counts[0]); ++index) {
            const size_t count = key_counts[index];
            const uint64_t seed = UINT64_C(0x4d50494d41545645) ^
                (uint64_t)count ^ (uint64_t)k;
            qs_matvec_result_t *serial = rank == 0
                ? (qs_matvec_result_t *)malloc(count * sizeof(*serial)) : NULL;
            qs_matvec_key_t *keys = rank == 0
                ? (qs_matvec_key_t *)malloc(count * sizeof(*keys)) : NULL;
            int allocation_ok = rank != 0 || (serial != NULL && keys != NULL);
            int all_allocated = 0;
            if (MPI_Allreduce(&allocation_ok, &all_allocated, 1, MPI_INT, MPI_MIN,
                              MPI_COMM_WORLD) != MPI_SUCCESS || !all_allocated) {
                free(serial); free(keys); failed = 1; break;
            }
            if (rank == 0 && (qs_matvec_generate(keys, count, k, seed) != 0 ||
                              qs_matvec_ntt(keys, count, serial) != 0)) failed = 1;
            int global_failed = 0;
            (void)MPI_Allreduce(&failed, &global_failed, 1, MPI_INT, MPI_MAX,
                                MPI_COMM_WORLD);
            if (global_failed) { free(serial); free(keys); failed = 1; break; }

            qs_matvec_result_t *distributed = rank == 0
                ? (qs_matvec_result_t *)malloc(count * sizeof(*distributed)) : NULL;
            allocation_ok = rank != 0 || distributed != NULL;
            if (MPI_Allreduce(&allocation_ok, &all_allocated, 1, MPI_INT, MPI_MIN,
                              MPI_COMM_WORLD) != MPI_SUCCESS || !all_allocated) {
                free(serial); free(keys); free(distributed); failed = 1; break;
            }
            double total_ms = 0.0, compute_ms = 0.0, comm_ms = 0.0;
            const int result = qs_matvec_ntt_mpi(k, count, seed, distributed,
                                                   &total_ms, &compute_ms, &comm_ms);
            if (result != 0) failed = 1;
            if (rank == 0 && !failed && !equal_results(serial, distributed, count, k)) {
                fprintf(stderr, "MPI output mismatch k=%d keys=%zu ranks=%d\n",
                        k, count, ranks);
                failed = 1;
            }
            (void)MPI_Allreduce(&failed, &global_failed, 1, MPI_INT, MPI_MAX,
                                MPI_COMM_WORLD);
            failed = global_failed;
            free(serial); free(keys); free(distributed);
        }
    }

    if (rank == 0 && !failed)
        printf("MPI matrix-vector outputs match serial C for k=2,3,4; ranks=%d (including uneven and more-ranks-than-keys cases).\n",
               ranks);
    (void)MPI_Finalize();
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
