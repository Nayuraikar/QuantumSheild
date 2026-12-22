#include <cuda_runtime.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

int qs_study_gpu_info(char *gpu_model, size_t cap, int *cc_major, int *cc_minor,
                      int *runtime_ver, int *driver_ver)
{
    int dev = 0, count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 ||
        cudaGetDevice(&dev) != cudaSuccess) {
        return -1;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return -1;
    }
    if (gpu_model && cap > 0U) {
        snprintf(gpu_model, cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (runtime_ver) cudaRuntimeGetVersion(runtime_ver);
    if (driver_ver) cudaDriverGetVersion(driver_ver);
    return 0;
}

#ifdef __cplusplus
}
#endif
