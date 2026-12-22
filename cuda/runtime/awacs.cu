#include "qs_cuda.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <limits>

extern "C" int qs_awacs_validate_configuration(const qs_awacs_workload_t *w,
    const qs_awacs_configuration_t *c)
{
    if(!w||!c||w->operation<QS_AWACS_FORWARD_NTT||w->operation>QS_AWACS_POLY_MULTIPLY||
       w->objective<QS_AWACS_LATENCY||w->objective>QS_AWACS_THROUGHPUT||
       w->polynomial_count==0||w->batch_count!=w->polynomial_count||w->coefficient_count!=256||w->device_id<0||
       !c->supported||!c->validated||c->launch_id!=QS_AWACS_LAUNCH_FIXED_128_256||
       c->polynomials_per_block!=1||c->batch_chunk_size==0||c->batch_chunk_size>w->batch_count||
       (c->variant!=QS_AWACS_SINGLE&&c->variant!=QS_AWACS_BATCH)||
       ((w->batch_count==1)!=(c->variant==QS_AWACS_SINGLE)))return -1;
    if(c->variant==QS_AWACS_SINGLE&&c->batch_chunk_size!=1)return -1;
    char expected[64]; std::snprintf(expected,sizeof(expected),"%s-fixed128x256-c%zu",
        c->variant==QS_AWACS_SINGLE?"single":"batch",c->batch_chunk_size);
    if(std::strcmp(c->configuration_id,expected)!=0)return -1;
    cudaDeviceProp p{}; if(cudaGetDeviceProperties(&p,w->device_id)!=cudaSuccess ||
        c->batch_chunk_size>static_cast<size_t>(p.maxGridSize[0]))return -1;
    return 0;
}

extern "C" int qs_awacs_select_configuration(const qs_awacs_workload_t *w,
    qs_awacs_policy_t policy, qs_awacs_configuration_t *c, qs_awacs_decision_t *d)
{
    if (d) { d->policy=policy; d->policy_name=policy==QS_AWACS_FIXED?"fixed":"rule-based";
        d->policy_version=1; d->fallback_used=0; d->status=-1; d->operation=w?w->operation:QS_AWACS_FORWARD_NTT;
        d->polynomial_count=w?w->polynomial_count:0; d->batch_count=w?w->batch_count:0;
        d->chunk_size=0; d->device_id=w?w->device_id:-1; d->configuration_id[0]='\0'; }
    if (!w || !c || !d || (policy!=QS_AWACS_FIXED && policy!=QS_AWACS_RULE_BASED) ||
        w->operation<QS_AWACS_FORWARD_NTT || w->operation>QS_AWACS_POLY_MULTIPLY ||
        w->objective<QS_AWACS_LATENCY || w->objective>QS_AWACS_THROUGHPUT ||
        w->polynomial_count==0 || w->batch_count!=w->polynomial_count ||
        w->coefficient_count!=256 || w->device_id<0 || w->batch_count>static_cast<size_t>(std::numeric_limits<int>::max())) return -1;
    int count=0; cudaError_t e=cudaGetDeviceCount(&count); if(e!=cudaSuccess || w->device_id>=count) return -1;
    cudaDeviceProp p{}; if(cudaGetDeviceProperties(&p,w->device_id)!=cudaSuccess ||
        p.maxThreadsPerBlock<256 || p.maxGridSize[0]<=0) return -1;
    std::memset(c,0,sizeof(*c)); c->variant=w->batch_count==1?QS_AWACS_SINGLE:QS_AWACS_BATCH;
    c->polynomials_per_block=1; c->launch_id=QS_AWACS_LAUNCH_FIXED_128_256;
    c->batch_chunk_size=w->batch_count<static_cast<size_t>(p.maxGridSize[0])?
        w->batch_count:static_cast<size_t>(p.maxGridSize[0]);
    if(policy==QS_AWACS_RULE_BASED && w->objective==QS_AWACS_THROUGHPUT && w->batch_count>16)
        c->batch_chunk_size=16;
    if(c->batch_chunk_size>static_cast<size_t>(p.maxGridSize[0]))return -1;
    c->supported=1; c->validated=1;
    std::snprintf(c->configuration_id,sizeof(c->configuration_id),"%s-%s-c%u",
        c->variant==QS_AWACS_SINGLE?"single":"batch",
        c->launch_id==QS_AWACS_LAUNCH_FIXED_128_256?"fixed128x256":"unknown",
        static_cast<unsigned>(c->batch_chunk_size));
    if(qs_awacs_validate_configuration(w,c)!=0)return -1;
    d->status=0; d->chunk_size=c->batch_chunk_size;
    std::snprintf(d->configuration_id,sizeof(d->configuration_id),"%s",c->configuration_id); return 0;
}
