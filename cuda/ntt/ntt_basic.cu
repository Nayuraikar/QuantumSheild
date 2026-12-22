#include "../math/modular.cuh"
#include "kernels/qs_cuda_kernels.cuh"

#include <cstdint>
#include <limits>

namespace {

__device__ unsigned int bit_reverse_7(unsigned int value)
{
    unsigned int reversed = 0U;
    for (unsigned int bit = 0U; bit < 7U; ++bit) {
        reversed = (reversed << 1U) | (value & 1U);
        value >>= 1U;
    }
    return reversed;
}

__device__ int32_t modular_power(int32_t base, unsigned int exponent)
{
    int32_t result = 1;
    int32_t factor = base;
    while (exponent != 0U) {
        if ((exponent & 1U) != 0U) {
            result = qs_cuda_detail::mod_mul(result, factor);
        }
        factor = qs_cuda_detail::mod_mul(factor, factor);
        exponent >>= 1U;
    }
    return result;
}

__global__ void forward_stage_kernel(int16_t *coefficients, int length,
                                     unsigned int twiddle_base)
{
    /* One CUDA thread owns one butterfly; every stage is a distinct ordered launch. */
    const int butterfly = static_cast<int>(threadIdx.x);
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const int lower = start + offset;
    const int upper = lower + length;
    const unsigned int twiddle_index = twiddle_base + static_cast<unsigned int>(group);
    const int32_t zeta = modular_power(17, bit_reverse_7(twiddle_index));
    const int32_t lower_value = coefficients[lower];
    const int32_t upper_value = coefficients[upper];
    const int32_t product = qs_cuda_detail::mod_mul(zeta, upper_value);
    coefficients[upper] = static_cast<int16_t>(
        qs_cuda_detail::mod_sub(lower_value, product));
    coefficients[lower] = static_cast<int16_t>(
        qs_cuda_detail::mod_add(lower_value, product));
}

/* One block owns one contiguous 256-coefficient polynomial. */
__global__ void forward_batch_reduce_kernel(const int16_t *input, int16_t *output,
                                            std::size_t batch_count)
{
    const std::size_t polynomial = blockIdx.x;
    const unsigned int coefficient = threadIdx.x;
    if (polynomial < batch_count && coefficient < 256U) {
        const std::size_t index = polynomial * 256U + coefficient;
        output[index] = static_cast<int16_t>(qs_cuda_detail::mod_reduce(input[index]));
    }
}

__global__ void forward_batch_stage_kernel(int16_t *coefficients, int length,
                                           unsigned int twiddle_base,
                                           std::size_t batch_count)
{
    const std::size_t polynomial = blockIdx.x;
    const int butterfly = static_cast<int>(threadIdx.x);
    if (polynomial >= batch_count || butterfly >= 128) return;
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const std::size_t base = polynomial * 256U;
    const std::size_t lower = base + static_cast<std::size_t>(start + offset);
    const std::size_t upper = lower + static_cast<std::size_t>(length);
    const unsigned int twiddle_index = twiddle_base + static_cast<unsigned int>(group);
    const int32_t zeta = modular_power(17, bit_reverse_7(twiddle_index));
    const int32_t lower_value = coefficients[lower];
    const int32_t upper_value = coefficients[upper];
    const int32_t product = qs_cuda_detail::mod_mul(zeta, upper_value);
    coefficients[upper] = static_cast<int16_t>(qs_cuda_detail::mod_sub(lower_value, product));
    coefficients[lower] = static_cast<int16_t>(qs_cuda_detail::mod_add(lower_value, product));
}

__global__ void forward_multi_stage(int16_t *c,int length,unsigned int twiddle,std::size_t count,std::size_t ppb){
 const std::size_t poly=static_cast<std::size_t>(blockIdx.x)*ppb+threadIdx.x/128U;
 const int butterfly=static_cast<int>(threadIdx.x%128U); if(poly>=count)return;
 const int group=butterfly/length,offset=butterfly%length,start=group*2*length;
 const std::size_t base=poly*256U; const unsigned int ti=twiddle+static_cast<unsigned int>(group);
 const int32_t lo=c[base+static_cast<std::size_t>(start+offset)], hi=c[base+static_cast<std::size_t>(start+offset+length)];
 const int32_t prod=qs_cuda_detail::mod_mul(modular_power(17,bit_reverse_7(ti)),hi);
 c[base+static_cast<std::size_t>(start+offset+length)]=static_cast<int16_t>(qs_cuda_detail::mod_sub(lo,prod));
 c[base+static_cast<std::size_t>(start+offset)]=static_cast<int16_t>(qs_cuda_detail::mod_add(lo,prod));
}
__global__ void forward_multi_reduce(const int16_t*in,int16_t*out,std::size_t count,std::size_t ppb){
 const std::size_t p=static_cast<std::size_t>(blockIdx.x)*ppb+threadIdx.x/256U;unsigned c=threadIdx.x%256U;if(p<count)out[p*256U+c]=static_cast<int16_t>(qs_cuda_detail::mod_reduce(in[p*256U+c]));
}

} // namespace

cudaError_t qs_cuda_launch_ntt_forward(const int16_t *input, int16_t *output,
                                       cudaStream_t stream)
{
    cudaError_t status = qs_cuda_launch_poly_reduce(input, output, stream);
    if (status != cudaSuccess) {
        return status;
    }

    unsigned int twiddle_base = 1U;
    for (int length = 128; length >= 2; length /= 2) {
        forward_stage_kernel<<<1, 128, 0U, stream>>>(output, length, twiddle_base);
        status = cudaGetLastError();
        if (status != cudaSuccess) {
            return status;
        }
        twiddle_base += static_cast<unsigned int>(256 / (2 * length));
    }
    return cudaSuccess;
}

cudaError_t qs_cuda_launch_ntt_forward_batch(const int16_t *input, int16_t *output,
                                             std::size_t batch_count,
                                             cudaStream_t stream)
{
    if (batch_count == 0U) return cudaSuccess;
    if (batch_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const dim3 grid(static_cast<unsigned int>(batch_count), 1U, 1U);
    forward_batch_reduce_kernel<<<grid, 256, 0U, stream>>>(input, output, batch_count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    unsigned int twiddle_base = 1U;
    for (int length = 128; length >= 2; length /= 2) {
        forward_batch_stage_kernel<<<grid, 128, 0U, stream>>>(output, length,
                                                              twiddle_base, batch_count);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        twiddle_base += static_cast<unsigned int>(256 / (2 * length));
    }
    return cudaSuccess;
}

cudaError_t qs_cuda_launch_ntt_forward_multi(const int16_t*in,int16_t*out,std::size_t n,std::size_t ppb,cudaStream_t s){
 if(!ppb||ppb>4||ppb*256U>1024U)return cudaErrorInvalidValue;if(!n)return cudaSuccess;
 dim3 grid(static_cast<unsigned>((n+ppb-1)/ppb));forward_multi_reduce<<<grid,static_cast<unsigned>(ppb*256U),0,s>>>(in,out,n,ppb);cudaError_t e=cudaGetLastError();if(e)return e;
 unsigned t=1;for(int len=128;len>=2;len/=2){forward_multi_stage<<<grid,static_cast<unsigned>(ppb*128U),0,s>>>(out,len,t,n,ppb);e=cudaGetLastError();if(e)return e;t+=static_cast<unsigned>(256/(2*len));}return cudaSuccess;
}
