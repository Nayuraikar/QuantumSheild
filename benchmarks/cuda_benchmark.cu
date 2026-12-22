#include "qs_cuda.h"
#include "qs_ntt.h"
#include "kernels/qs_cuda_kernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
bool ck(cudaError_t e,const char*w){if(e==cudaSuccess)return true;std::fprintf(stderr,"%s: %s\n",w,cudaGetErrorString(e));return false;}
struct E{cudaEvent_t s=nullptr,t=nullptr;bool init(){return ck(cudaEventCreate(&s),"event")&&ck(cudaEventCreate(&t),"event");}~E(){if(s)cudaEventDestroy(s);if(t)cudaEventDestroy(t);}bool start(){return ck(cudaEventRecord(s),"record start");}bool stop(double&u){float m;return ck(cudaEventRecord(t),"record stop")&&ck(cudaEventSynchronize(t),"sync event")&&ck(cudaEventElapsedTime(&m,s,t),"elapsed")&&(u=m*1000.,true);}};
struct S{double mean,med,sd,mn,mx,p95;};
S summarize(std::vector<double>v){std::sort(v.begin(),v.end());double a=0;for(double x:v)a+=x;double m=a/v.size(),q=0;for(double x:v)q+=(x-m)*(x-m);return{m,(v[(v.size()-1)/2]+v[v.size()/2])/2,std::sqrt(q/v.size()),v.front(),v.back(),v[static_cast<size_t>(std::ceil(.95*v.size()))-1]};}
void report(const char*op,const char*metric,const std::vector<double>&v,int w,int n){S s=summarize(v);std::printf("{\"op\":\"%s\",\"metric\":\"%s\",\"warmup\":%d,\"iterations\":%d,\"unit\":\"us\",\"mean\":%.3f,\"median\":%.3f,\"stddev\":%.3f,\"min\":%.3f,\"max\":%.3f,\"p95\":%.3f}\n",op,metric,w,n,s.mean,s.med,s.sd,s.mn,s.mx,s.p95);}
bool same(const qs_poly_t&a,const qs_poly_t&b,const char*n){for(int i=0;i<256;i++)if(a.coefficients[i]!=b.coefficients[i]){std::fprintf(stderr,"%s mismatch at %d\n",n,i);return false;}return true;}
}
int main(int argc,char**argv){int w=20,n=100;if(argc>1)w=std::atoi(argv[1]);if(argc>2)n=std::atoi(argv[2]);if(w<0||n<100){std::fprintf(stderr,"usage: qs_cuda_benchmark [warmup>=0] [iterations>=100]\n");return 2;}
 int count=0,dev=0;if(qs_cuda_device_count(&count)||!count){std::fprintf(stderr,"CUDA device required\n");return 2;}cudaDeviceProp prop{};int runtime=0,driver=0;if(!ck(cudaGetDevice(&dev),"device")||!ck(cudaGetDeviceProperties(&prop,dev),"properties")||!ck(cudaRuntimeGetVersion(&runtime),"runtime version")||!ck(cudaDriverGetVersion(&driver),"driver version"))return 1;
 qs_poly_t x{},y{},refn{},refp{};for(int i=0;i<256;i++){x.coefficients[i]=(i*19+7)%3329;y.coefficients[i]=(i*31+3)%3329;}if(qs_ntt_forward(&x,&refn)||qs_poly_mul(&x,&y,&refp))return 1;
 qs_poly_t *hx=nullptr,*hy=nullptr,*ho=nullptr;if(!ck(cudaHostAlloc(&hx,sizeof(*hx),0),"pinned host")||!ck(cudaHostAlloc(&hy,sizeof(*hy),0),"pinned host")||!ck(cudaHostAlloc(&ho,sizeof(*ho),0),"pinned host"))return 1;*hx=x;*hy=y;
 int16_t *dx=nullptr,*dy=nullptr,*dout=nullptr,*a=nullptr,*b=nullptr,*prod=nullptr;size_t z=sizeof(qs_poly_t);if(!ck(cudaMalloc(&dx,z),"malloc")||!ck(cudaMalloc(&dy,z),"malloc")||!ck(cudaMalloc(&dout,z),"malloc")||!ck(cudaMalloc(&a,z),"malloc")||!ck(cudaMalloc(&b,z),"malloc")||!ck(cudaMalloc(&prod,z),"malloc"))return 1;
 E e;if(!e.init())return 1;std::vector<double> cn,cp,hn,kn,dn,en,hp,kp,dp,ep;qs_poly_t got{};
 auto cpu=[&](bool poly,std::vector<double>&v){for(int i=0;i<w+n;i++){qs_poly_t o{};auto s=std::chrono::steady_clock::now();int r=poly?qs_poly_mul(&x,&y,&o):qs_ntt_forward(&x,&o);auto t=std::chrono::steady_clock::now();if(r)return false;if(i>=w)v.push_back(std::chrono::duration<double,std::micro>(t-s).count());}return true;};
 auto gpu=[&](bool poly,std::vector<double>&h,std::vector<double>&k,std::vector<double>&d,std::vector<double>&ee){for(int i=0;i<w+n;i++){double hu=0,ku=0,du=0;auto wall=std::chrono::steady_clock::now();if(!e.start()||!ck(cudaMemcpyAsync(dx,hx,z,cudaMemcpyHostToDevice),"H2D x")||(poly&&!ck(cudaMemcpyAsync(dy,hy,z,cudaMemcpyHostToDevice),"H2D y"))||!e.stop(hu))return false;if(!e.start())return false;cudaError_t r=poly?qs_cuda_launch_poly_mul(dx,dy,dout,a,b,prod,nullptr):qs_cuda_launch_ntt_forward(dx,dout,nullptr);if(!ck(r,"kernel sequence")||!e.stop(ku))return false;if(!e.start()||!ck(cudaMemcpyAsync(ho,dout,z,cudaMemcpyDeviceToHost),"D2H")||!e.stop(du))return false;auto end=std::chrono::steady_clock::now();if(i==w){got=*ho;if(!same(poly?refp:refn,got,poly?"poly mul":"NTT"))return false;}if(i>=w){h.push_back(hu);k.push_back(ku);d.push_back(du);ee.push_back(std::chrono::duration<double,std::micro>(end-wall).count());}}return true;};
 if(!cpu(false,cn)||!cpu(true,cp)||!gpu(false,hn,kn,dn,en)||!gpu(true,hp,kp,dp,ep))return 1;
 std::printf("# gpu=%s cc=%d.%d cuda_runtime=%d cuda_driver=%d launch=one block, 128 threads; poly kernel metric is full NTT/base-mul/INTT sequence\n",prop.name,prop.major,prop.minor,runtime,driver);
 report("ntt_forward","cpu",cn,w,n);report("ntt_forward","gpu_h2d",hn,w,n);report("ntt_forward","gpu_kernel_sequence",kn,w,n);report("ntt_forward","gpu_d2h",dn,w,n);report("ntt_forward","gpu_end_to_end",en,w,n);report("poly_mul","cpu",cp,w,n);report("poly_mul","gpu_h2d",hp,w,n);report("poly_mul","gpu_kernel_sequence",kp,w,n);report("poly_mul","gpu_d2h",dp,w,n);report("poly_mul","gpu_end_to_end",ep,w,n);
 cudaFree(dx);cudaFree(dy);cudaFree(dout);cudaFree(a);cudaFree(b);cudaFree(prod);cudaFreeHost(hx);cudaFreeHost(hy);cudaFreeHost(ho);return 0;}
