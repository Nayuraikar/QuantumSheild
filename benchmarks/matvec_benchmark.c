#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#include "qs_matvec.h"
#ifdef QS_HAVE_CUDA
#include "qs_cuda.h"
#endif
#ifdef QS_HAVE_MPI
#include <mpi.h>
#endif

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <ctype.h>
#endif

#ifndef QS_SOURCE_REVISION
#define QS_SOURCE_REVISION "unknown"
#endif
#ifndef QS_BUILD_TYPE
#define QS_BUILD_TYPE "unknown"
#endif
#ifndef QS_BUILD_FLAGS
#define QS_BUILD_FLAGS "unknown"
#endif
#ifndef QS_COMPILER
#define QS_COMPILER "unknown"
#endif
#ifndef QS_SOURCE_DIRTY
#define QS_SOURCE_DIRTY "unknown"
#endif

enum { WARMUPS = 5, REPEATS = 30 };
static int benchmark_ranks = 1;
static const size_t key_counts[] = {1U, 16U, 64U, 256U, 1024U, 4096U};

static double now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1.0e9;
}

static int compare_double(const void *left, const void *right)
{
    const double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static void summarize(const double samples[REPEATS], double *median, double *p95)
{
    double ordered[REPEATS];
    memcpy(ordered, samples, sizeof(ordered));
    qsort(ordered, REPEATS, sizeof(ordered[0]), compare_double);
    *median = (ordered[14] + ordered[15]) * 0.5;
    *p95 = ordered[28]; /* nearest-rank ceil(0.95 * 30), one-based rank 29 */
}

static int results_equal(const qs_matvec_result_t *a,
                         const qs_matvec_result_t *b,
                         size_t key_count, int k)
{
    for (size_t key = 0; key < key_count; ++key)
        for (int row = 0; row < k; ++row)
            for (int coefficient = 0; coefficient < 256; ++coefficient)
                if (a[key].value[row].coefficients[coefficient] !=
                    b[key].value[row].coefficients[coefficient]) return 0;
    return 1;
}

static void cpu_identity(char *model, size_t model_capacity, long *logical_cores)
{
    (void)snprintf(model, model_capacity, "unknown");
#if defined(__APPLE__)
    size_t length = model_capacity;
    if (sysctlbyname("machdep.cpu.brand_string", model, &length, NULL, 0) != 0 || length == 0U)
        (void)snprintf(model, model_capacity, "unknown");
    int core_count = 0;
    length = sizeof(core_count);
    if (sysctlbyname("hw.logicalcpu", &core_count, &length, NULL, 0) == 0 && core_count > 0)
        *logical_cores = (long)core_count;
    else
        *logical_cores = 0;
#elif defined(__linux__)
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    *logical_cores = cores > 0 ? cores : 0;
    FILE *cpuinfo = fopen("/proc/cpuinfo", "r");
    if (cpuinfo != NULL) {
        char line[512];
        while (fgets(line, sizeof(line), cpuinfo) != NULL) {
            char *colon = strchr(line, ':');
            if (colon == NULL) continue;
            *colon = '\0';
            char *name = line;
            while (isspace((unsigned char)*name)) ++name;
            size_t name_length = strlen(name);
            while (name_length > 0U && isspace((unsigned char)name[name_length - 1U]))
                name[--name_length] = '\0';
            if (strcmp(name, "model name") == 0 || strcmp(name, "Hardware") == 0 ||
                strcmp(name, "Processor") == 0) {
                char *value = colon + 1;
                while (isspace((unsigned char)*value)) ++value;
                value[strcspn(value, "\r\n")] = '\0';
                (void)snprintf(model, model_capacity, "%s", value);
                break;
            }
        }
        fclose(cpuinfo);
    }
    if (strcmp(model, "unknown") == 0) {
        const char *fallbacks[] = {
            "/sys/devices/virtual/dmi/id/product_name",
            "/sys/devices/virtual/dmi/id/board_name",
            "/proc/device-tree/model"
        };
        for (size_t index = 0; index < sizeof(fallbacks) / sizeof(fallbacks[0]); ++index) {
            FILE *identity = fopen(fallbacks[index], "r");
            if (identity == NULL) continue;
            if (fgets(model, (int)model_capacity, identity) != NULL) {
                model[strcspn(model, "\r\n")] = '\0';
                fclose(identity);
                if (model[0] != '\0') break;
            } else {
                fclose(identity);
            }
        }
    }
#endif
}

static int csv_quoted(FILE *file, const char *value)
{
    if (fputc('"', file) == EOF) return -1;
    for (const char *p = value; *p != '\0'; ++p) {
        if (*p == '"' && fputc('"', file) == EOF) return -1;
        if (fputc(*p, file) == EOF) return -1;
    }
    return fputc('"', file) == EOF ? -1 : 0;
}

static int write_row(FILE *file, const char *method, const char *metric,
                     int k, size_t key_count, int threads, int repeat,
                     const char *status, double seconds, double median, double p95,
                     const char *cpu_model, long logical_cores)
{
    if (fprintf(file, "%s,%s,%d,%zu,%d,%d,%d,", method, metric, k, key_count,
                benchmark_ranks, threads, repeat) < 0) return -1;
    if (strcmp(status, "ok") == 0) {
        if (fprintf(file, "%.9f,%.9f,%.9f,ok,", seconds, median, p95) < 0) return -1;
    } else if (fprintf(file, ",,,%s,", status) < 0) return -1;
    if (csv_quoted(file, cpu_model) != 0 ||
        fprintf(file, ",%ld,\"%s\",%s,\"%s\",\"%s\",\"%s\"\n",
                logical_cores, QS_SOURCE_REVISION, QS_SOURCE_DIRTY, QS_BUILD_TYPE,
                QS_COMPILER, QS_BUILD_FLAGS) < 0) return -1;
    return 0;
}

static int write_samples(FILE *file, const char *method, const char *metric,
                         int k, size_t key_count, int threads,
                         const double samples[REPEATS], const char *cpu_model,
                         long logical_cores)
{
    double median = 0.0, p95 = 0.0;
    summarize(samples, &median, &p95);
    printf("%s %s k=%d keys=%zu threads=%d median=%.3f ms p95=%.3f ms\n",
           method, metric, k, key_count, threads, median * 1000.0, p95 * 1000.0);
    for (int repeat = 0; repeat < REPEATS; ++repeat)
        if (write_row(file, method, metric, k, key_count, threads, repeat, "ok",
                      samples[repeat], median, p95, cpu_model, logical_cores) != 0)
            return -1;
    return 0;
}

static int write_status(FILE *file, const char *method, const char *metric,
                        int k, size_t key_count, int threads, const char *status,
                        const char *cpu_model, long logical_cores)
{
    return write_row(file, method, metric, k, key_count, threads, -1, status,
                     0.0, 0.0, 0.0, cpu_model, logical_cores);
}

static int benchmark_cpu_method(FILE *file, const char *method, int k,
                                size_t key_count, int threads,
                                const qs_matvec_key_t *keys,
                                const qs_matvec_result_t *serial_reference,
                                qs_matvec_result_t *output,
                                const char *cpu_model, long logical_cores)
{
    double samples[REPEATS];
    for (int iteration = 0; iteration < WARMUPS + REPEATS; ++iteration) {
        const double start = now_seconds();
        const int result = strcmp(method, "serial_ntt") == 0
            ? qs_matvec_ntt(keys, key_count, output)
#ifdef QS_HAVE_OPENMP
            : qs_matvec_ntt_openmp(keys, key_count, output, threads);
#else
            : -1;
#endif
        const double elapsed = now_seconds() - start;
        if (result != 0) {
            (void)write_status(file, method, "end_to_end", k, key_count, threads,
                               "execution_failed", cpu_model, logical_cores);
            return -1;
        }
        if (iteration >= WARMUPS) {
            samples[iteration - WARMUPS] = elapsed;
            /* This check follows the stop timestamp and is outside the interval. */
            if (!results_equal(serial_reference, output, key_count, k)) {
                (void)write_status(file, method, "end_to_end", k, key_count,
                                   threads, "correctness_failed", cpu_model, logical_cores);
                return -1;
            }
        }
    }
    return write_samples(file, method, "end_to_end", k, key_count, threads,
                         samples, cpu_model, logical_cores);
}

#ifdef QS_HAVE_CUDA
static int write_cuda_unavailable(FILE *file, int k, size_t key_count,
                                  const char *status, const char *cpu_model,
                                  long logical_cores)
{
    const char *metrics[] = {"host_allocation","packing","device_allocation","compute","h2d","d2h","unpacking","free","transfer","end_to_end"};
    for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i)
        if (write_status(file, "cuda_ntt", metrics[i], k, key_count, 1,
                         status, cpu_model, logical_cores) != 0) return -1;
    return 0;
}
#endif

#ifdef QS_HAVE_OPENACC
static int benchmark_openacc(FILE *file,int k,size_t n,const qs_matvec_key_t *keys,
 const qs_matvec_result_t *reference,qs_matvec_result_t *out,const char *model,long cores) {
 double comp[REPEATS],transfer[REPEATS],total[REPEATS];
 for(int it=0;it<WARMUPS+REPEATS;it++) { double c=0,x=0,t=0;
  if(qs_matvec_openacc(keys,n,out,&c,&x,&t)!=0) goto failed;
  if(it>=WARMUPS){int s=it-WARMUPS;comp[s]=c/1000.;transfer[s]=x/1000.;total[s]=t/1000.;if(!results_equal(reference,out,n,k))goto incorrect;}
 }
 return write_samples(file,"openacc_ntt","compute",k,n,1,comp,model,cores) ||
        write_samples(file,"openacc_ntt","transfer",k,n,1,transfer,model,cores) ||
        write_samples(file,"openacc_ntt","end_to_end",k,n,1,total,model,cores);
incorrect:
 (void)write_status(file,"openacc_ntt","compute",k,n,1,"correctness_failed",model,cores);
 (void)write_status(file,"openacc_ntt","transfer",k,n,1,"correctness_failed",model,cores);
 (void)write_status(file,"openacc_ntt","end_to_end",k,n,1,"correctness_failed",model,cores); return -1;
failed:
 (void)write_status(file,"openacc_ntt","compute",k,n,1,"openacc_execution_failed",model,cores);
 (void)write_status(file,"openacc_ntt","transfer",k,n,1,"openacc_execution_failed",model,cores);
 (void)write_status(file,"openacc_ntt","end_to_end",k,n,1,"openacc_execution_failed",model,cores); return -1;
}
#endif

#ifdef QS_HAVE_MPI
#ifdef QS_HAVE_CUDA
static int benchmark_mpi_cuda(FILE *file,int rank,int k,size_t n,uint64_t seed,
 const qs_matvec_result_t *reference,qs_matvec_result_t *output,const char *model,long cores) {
 int devices=0,local_rank=0,available=qs_cuda_device_count(&devices)==0;
 MPI_Comm local=MPI_COMM_NULL;
 if(MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&local)!=MPI_SUCCESS)return -1;
 (void)MPI_Comm_rank(local,&local_rank);(void)MPI_Comm_free(&local);
 available=available&&local_rank<devices;int all_available=0;
 if(MPI_Allreduce(&available,&all_available,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS)return -1;
 if(!all_available){if(rank==0){const char *m[]={"total","compute","communication","cuda_runtime","mpi_control"};for(int z=0;z<5;z++)(void)write_status(file,"mpi_cuda_ntt",m[z],k,n,1,"cuda_device_unavailable",model,cores);}return 0;}
 double total[REPEATS],compute[REPEATS],communication[REPEATS],cuda_runtime[REPEATS],mpi_control[REPEATS];
 for(int it=0;it<WARMUPS+REPEATS;it++) {
  double t=0,c=0,x=0,cr=0,mc=0;int status=qs_matvec_ntt_mpi_cuda(k,n,seed,rank==0?output:NULL,&t,&c,&x,&cr,&mc);
  if(status!=0){if(rank==0)for(int z=0;z<5;z++){const char *m[]={"total","compute","communication","cuda_runtime","mpi_control"};(void)write_status(file,"mpi_cuda_ntt",m[z],k,n,1,"mpi_cuda_execution_failed",model,cores);}return -1;}
  int correct=1;
  if(it>=WARMUPS){if(rank==0)correct=results_equal(reference,output,n,k);if(MPI_Bcast(&correct,1,MPI_INT,0,MPI_COMM_WORLD)!=MPI_SUCCESS||!correct){if(rank==0)for(int z=0;z<5;z++){const char *m[]={"total","compute","communication","cuda_runtime","mpi_control"};(void)write_status(file,"mpi_cuda_ntt",m[z],k,n,1,"correctness_failed",model,cores);}return -1;}int s=it-WARMUPS;total[s]=t/1000.;compute[s]=c/1000.;communication[s]=x/1000.;cuda_runtime[s]=cr/1000.;mpi_control[s]=mc/1000.;}
 }
 if(rank==0)return write_samples(file,"mpi_cuda_ntt","total",k,n,1,total,model,cores)||write_samples(file,"mpi_cuda_ntt","compute",k,n,1,compute,model,cores)||write_samples(file,"mpi_cuda_ntt","communication",k,n,1,communication,model,cores)||write_samples(file,"mpi_cuda_ntt","cuda_runtime",k,n,1,cuda_runtime,model,cores)||write_samples(file,"mpi_cuda_ntt","mpi_control",k,n,1,mpi_control,model,cores);
 return 0;
}
#endif
static int benchmark_mpi_method(FILE *file, int rank, int k, size_t key_count,
                               uint64_t seed,
                               const qs_matvec_result_t *serial_reference,
                               qs_matvec_result_t *root_output,
                               const char *cpu_model, long logical_cores)
{
    double total[REPEATS], compute[REPEATS], communication[REPEATS];
    for (int iteration = 0; iteration < WARMUPS + REPEATS; ++iteration) {
        double total_ms = 0.0, compute_ms = 0.0, communication_ms = 0.0;
        const int result = qs_matvec_ntt_mpi(k, key_count, seed,
            rank == 0 ? root_output : NULL, &total_ms, &compute_ms, &communication_ms);
        if (result != 0) {
            if (rank == 0) {
                const char *metrics[] = {"total", "compute", "communication"};
                for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i)
                    (void)write_status(file, "mpi_ntt", metrics[i], k, key_count,
                        1, "mpi_execution_failed", cpu_model, logical_cores);
            }
            return -1;
        }
        if (iteration >= WARMUPS) {
            const int sample = iteration - WARMUPS;
            total[sample] = total_ms / 1000.0;
            compute[sample] = compute_ms / 1000.0;
            communication[sample] = communication_ms / 1000.0;
            int correct = 1;
            if (rank == 0)
                correct = results_equal(serial_reference, root_output, key_count, k);
            if (MPI_Bcast(&correct, 1, MPI_INT, 0, MPI_COMM_WORLD) != MPI_SUCCESS || !correct) {
                if (rank == 0) {
                    const char *metrics[] = {"total", "compute", "communication"};
                    for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i)
                        (void)write_status(file, "mpi_ntt", metrics[i], k, key_count,
                            1, "correctness_failed", cpu_model, logical_cores);
                }
                return -1;
            }
        }
    }
    if (rank == 0) {
        if (write_samples(file, "mpi_ntt", "total", k, key_count,
                1, total, cpu_model, logical_cores) != 0 ||
            write_samples(file, "mpi_ntt", "compute", k, key_count,
                1, compute, cpu_model, logical_cores) != 0 ||
            write_samples(file, "mpi_ntt", "communication", k, key_count,
                1, communication, cpu_model, logical_cores) != 0)
            return -1;
    }
    return 0;
}
#endif

int main(int argc, char **argv)
{
#ifdef QS_HAVE_MPI
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return EXIT_FAILURE;
    int rank = 0, ranks = 1;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) != MPI_SUCCESS ||
        MPI_Comm_size(MPI_COMM_WORLD, &ranks) != MPI_SUCCESS) {
        (void)MPI_Finalize(); return EXIT_FAILURE;
    }
    benchmark_ranks = ranks;
#else
    const int rank = 0;
#endif
    const char *csv_path = argc == 3 && strcmp(argv[1], "--output") == 0
        ? argv[2] : "matvec_observations.csv";
    if (argc != 1 && argc != 3) {
        if (rank == 0) fprintf(stderr, "usage: qs_matvec_benchmark [--output CSV]\n");
#ifdef QS_HAVE_MPI
        (void)MPI_Finalize();
#endif
        return EXIT_FAILURE;
    }
    FILE *file = rank == 0 ? fopen(csv_path, "w") : NULL;
    int file_ok = rank != 0 || file != NULL;
#ifdef QS_HAVE_MPI
    (void)MPI_Bcast(&file_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    if (!file_ok) {
        if (rank == 0) perror(csv_path);
#ifdef QS_HAVE_MPI
        (void)MPI_Finalize();
#endif
        return EXIT_FAILURE;
    }
    char cpu_model[256];
    long logical_cores = 0;
    cpu_identity(cpu_model, sizeof(cpu_model), &logical_cores);
    int header_ok = 1;
    if (rank == 0 && fprintf(file, "method,metric,k,key_count,ranks,threads,repeat,seconds,median_seconds,p95_seconds,status,cpu_model,logical_cores,git_commit,git_dirty,build_type,compiler,compiler_flags\n") < 0)
        header_ok = 0;
#ifdef QS_HAVE_MPI
    (void)MPI_Bcast(&header_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    if (!header_ok) {
        if (rank == 0) fclose(file);
#ifdef QS_HAVE_MPI
        (void)MPI_Finalize();
#endif
        return EXIT_FAILURE;
    }
    if (rank == 0)
        printf("compiler=%s (%s) build_type=%s flags=%s git_commit=%s git_dirty=%s cpu=\"%s\" logical_cores=%ld ranks=%d warmups=%d repeats=%d\n",
               __VERSION__, QS_COMPILER, QS_BUILD_TYPE, QS_BUILD_FLAGS, QS_SOURCE_REVISION,
               QS_SOURCE_DIRTY, cpu_model, logical_cores, benchmark_ranks, WARMUPS, REPEATS);

    int overall_status = 0;
    for (int k = 2; k <= 4; ++k) {
        for (size_t count_index = 0;
             count_index < sizeof(key_counts) / sizeof(key_counts[0]); ++count_index) {
            const size_t key_count = key_counts[count_index];
            qs_matvec_key_t *keys = NULL;
            qs_matvec_result_t *serial = NULL, *serial_output = NULL;
#ifdef QS_HAVE_OPENMP
            qs_matvec_result_t *openmp = NULL;
#endif
            int root_ready = 1;
            if (rank == 0) {
                keys = (qs_matvec_key_t *)malloc(key_count * sizeof(*keys));
                serial = (qs_matvec_result_t *)malloc(key_count * sizeof(*serial));
                serial_output = (qs_matvec_result_t *)malloc(key_count * sizeof(*serial_output));
#ifdef QS_HAVE_OPENMP
                openmp = (qs_matvec_result_t *)malloc(key_count * sizeof(*openmp));
                root_ready = openmp != NULL;
#endif
                root_ready = root_ready && keys != NULL && serial != NULL && serial_output != NULL;
            }
#ifdef QS_HAVE_MPI
            (void)MPI_Bcast(&root_ready, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
            if (!root_ready) {
                if (rank == 0) {
                    (void)write_status(file, "serial_ntt", "end_to_end", k, key_count, 1,
                                       "host_memory_unavailable", cpu_model, logical_cores);
#ifdef QS_HAVE_OPENMP
                    for (int threads = 1; threads <= 8; threads *= 2)
                        (void)write_status(file, "openmp_ntt", "end_to_end", k, key_count,
                            threads, "host_memory_unavailable", cpu_model, logical_cores);
#endif
#ifdef QS_HAVE_CUDA
                    (void)write_cuda_unavailable(file, k, key_count, "host_memory_unavailable",
                                                 cpu_model, logical_cores);
#endif
#ifdef QS_HAVE_MPI
                    const char *metrics[] = {"total", "compute", "communication"};
                    for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i)
                        (void)write_status(file, "mpi_ntt", metrics[i], k, key_count,
                            1, "host_memory_unavailable", cpu_model, logical_cores);
#endif
                }
                free(keys); free(serial); free(serial_output);
#ifdef QS_HAVE_OPENMP
                free(openmp);
#endif
                continue;
            }

            int reference_ok = 1;
            const uint64_t seed = UINT64_C(0x514d4154564543) ^
                (uint64_t)key_count ^ (uint64_t)k;
            if (rank == 0 && (qs_matvec_generate(keys, key_count, k, seed) != 0 ||
                              qs_matvec_ntt(keys, key_count, serial) != 0))
                reference_ok = 0;
#ifdef QS_HAVE_MPI
            (void)MPI_Bcast(&reference_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
            if (!reference_ok) {
                if (rank == 0) {
                    (void)write_status(file, "serial_ntt", "end_to_end", k, key_count, 1,
                                       "reference_failed", cpu_model, logical_cores);
#ifdef QS_HAVE_MPI
                    const char *metrics[] = {"total", "compute", "communication"};
                    for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i)
                        (void)write_status(file, "mpi_ntt", metrics[i], k, key_count,
                            1, "reference_failed", cpu_model, logical_cores);
#endif
                }
                free(keys); free(serial); free(serial_output);
#ifdef QS_HAVE_OPENMP
                free(openmp);
#endif
                continue;
            }

            if (rank == 0) {
                if (benchmark_cpu_method(file, "serial_ntt", k, key_count, 1, keys,
                        serial, serial_output, cpu_model, logical_cores) != 0) overall_status = 1;
#ifdef QS_HAVE_OPENMP
                for (int threads = 1; threads <= 8; threads *= 2)
                    if (benchmark_cpu_method(file, "openmp_ntt", k, key_count, threads,
                            keys, serial, openmp, cpu_model, logical_cores) != 0) overall_status = 1;
#endif
#ifdef QS_HAVE_CUDA
                qs_matvec_result_t *gpu = (qs_matvec_result_t *)malloc(key_count * sizeof(*gpu));
                if (gpu == NULL) {
                    (void)write_cuda_unavailable(file, k, key_count, "host_memory_unavailable",
                                                 cpu_model, logical_cores);
                } else if (qs_cuda_matvec_ntt(keys, key_count, gpu, NULL) != 0) {
                    (void)write_cuda_unavailable(file, k, key_count,
                        "cuda_execution_failed_or_device_memory_unavailable", cpu_model, logical_cores);
                } else if (!results_equal(serial, gpu, key_count, k)) {
                    (void)write_cuda_unavailable(file, k, key_count, "correctness_failed",
                                                 cpu_model, logical_cores);
                    overall_status = 1;
                } else {
                    double end_to_end[REPEATS], host_alloc[REPEATS], packing[REPEATS], device_alloc[REPEATS];
                    double compute[REPEATS], h2d[REPEATS], d2h[REPEATS], unpack[REPEATS], frees[REPEATS], transfer[REPEATS];
                    int cuda_failed = 0;
                    const char *cuda_failure_status =
                        "cuda_execution_failed_or_device_memory_unavailable";
                    for (int iteration = 0; iteration < WARMUPS + REPEATS; ++iteration) {
                        qs_cuda_matvec_timing_t timing;
                        const int result = qs_cuda_matvec_ntt(keys, key_count, gpu, &timing);
                        if (result != 0) { cuda_failed = 1; break; }
                        if (iteration >= WARMUPS) {
                            const int sample = iteration - WARMUPS;
                            end_to_end[sample] = timing.end_to_end_ms / 1000.0;
                            host_alloc[sample]=timing.host_allocation_ms/1000.0;
                            packing[sample]=timing.packing_ms/1000.0;
                            device_alloc[sample]=timing.device_allocation_ms/1000.0;
                            compute[sample] = timing.device_compute_ms / 1000.0;
                            h2d[sample] = timing.host_to_device_ms / 1000.0;
                            d2h[sample] = timing.device_to_host_ms / 1000.0;
                            unpack[sample]=timing.unpacking_ms/1000.0;
                            frees[sample]=timing.free_ms/1000.0;
                            transfer[sample] = h2d[sample] + d2h[sample];
                            if (!results_equal(serial, gpu, key_count, k)) {
                                cuda_failure_status = "correctness_failed";
                                cuda_failed = 1; overall_status = 1; break;
                            }
                        }
                    }
                    if (cuda_failed) {
                        (void)write_cuda_unavailable(file, k, key_count, cuda_failure_status,
                                                     cpu_model, logical_cores);
                    } else if (write_samples(file,"cuda_ntt","host_allocation",k,key_count,1,host_alloc,cpu_model,logical_cores)!=0 ||
                               write_samples(file,"cuda_ntt","packing",k,key_count,1,packing,cpu_model,logical_cores)!=0 ||
                               write_samples(file,"cuda_ntt","device_allocation",k,key_count,1,device_alloc,cpu_model,logical_cores)!=0 ||
                               write_samples(file, "cuda_ntt", "compute", k, key_count, 1,
                                compute, cpu_model, logical_cores) != 0 ||
                               write_samples(file, "cuda_ntt", "h2d", k, key_count, 1,
                                h2d, cpu_model, logical_cores) != 0 ||
                               write_samples(file, "cuda_ntt", "d2h", k, key_count, 1,
                                d2h, cpu_model, logical_cores) != 0 ||
                               write_samples(file,"cuda_ntt","unpacking",k,key_count,1,unpack,cpu_model,logical_cores)!=0 ||
                               write_samples(file,"cuda_ntt","free",k,key_count,1,frees,cpu_model,logical_cores)!=0 ||
                               write_samples(file, "cuda_ntt", "transfer", k, key_count, 1,
                                transfer, cpu_model, logical_cores) != 0 ||
                               write_samples(file, "cuda_ntt", "end_to_end", k, key_count, 1,
                                end_to_end, cpu_model, logical_cores) != 0) {
                        overall_status = 1;
                    }
                }
                free(gpu);
#endif
#ifdef QS_HAVE_OPENACC
                qs_matvec_result_t *acc=(qs_matvec_result_t*)malloc(key_count*sizeof(*acc));
                if(acc==NULL||!qs_matvec_openacc_available()) {
                    const char *s=acc==NULL?"host_memory_unavailable":"openacc_device_unavailable";
                    const char *m[]={"compute","transfer","end_to_end"};
                    for(size_t z=0;z<3;z++)(void)write_status(file,"openacc_ntt",m[z],k,key_count,1,s,cpu_model,logical_cores);
                    overall_status=1;
                } else if(benchmark_openacc(file,k,key_count,keys,serial,acc,cpu_model,logical_cores)!=0) overall_status=1;
                free(acc);
#endif
            }
#ifdef QS_HAVE_MPI
            if (benchmark_mpi_method(file, rank, k, key_count, seed, serial,
                    serial_output, cpu_model, logical_cores) != 0 && rank == 0)
                overall_status = 1;
#ifdef QS_HAVE_CUDA
            if (benchmark_mpi_cuda(file,rank,k,key_count,seed,serial,serial_output,
                    cpu_model,logical_cores)!=0&&rank==0)overall_status=1;
#endif
#endif
            free(keys); free(serial); free(serial_output);
#ifdef QS_HAVE_OPENMP
            free(openmp);
#endif
        }
    }
    int final_status = overall_status;
    if (rank == 0) {
        if (fclose(file) != 0) { perror("close CSV"); final_status = EXIT_FAILURE; }
        printf("raw observations: %s\n", csv_path);
    }
#ifdef QS_HAVE_MPI
    (void)MPI_Bcast(&final_status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    (void)MPI_Finalize();
#endif
    return final_status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
