#include "qs_cuda.h"
#include "qs_ntt.h"
#include "kernels/qs_cuda_kernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifndef QS_SOURCE_REVISION
#define QS_SOURCE_REVISION "unknown"
#endif
#ifndef QS_BUILD_TYPE
#define QS_BUILD_TYPE "unspecified"
#endif

namespace {
bool ck(cudaError_t e,const char*w){if(e==cudaSuccess)return true;std::fprintf(stderr,"%s: %s\n",w,cudaGetErrorString(e));return false;}
struct Events { cudaEvent_t a=nullptr,b=nullptr; ~Events(){if(a)cudaEventDestroy(a);if(b)cudaEventDestroy(b);} bool init(){return ck(cudaEventCreate(&a),"event")&&ck(cudaEventCreate(&b),"event");} bool begin(){return ck(cudaEventRecord(a,0),"event begin");} bool end(double&us){float ms=0;return ck(cudaEventRecord(b,0),"event end")&&ck(cudaEventSynchronize(b),"event synchronize")&&ck(cudaEventElapsedTime(&ms,a,b),"event elapsed")&&(us=ms*1000.0,true);} };
struct Stats { double mean,median,sd,min,max,p95; };
Stats stats(std::vector<double> x){std::sort(x.begin(),x.end());double sum=std::accumulate(x.begin(),x.end(),0.0),m=sum/x.size(),q=0;for(double v:x)q+=(v-m)*(v-m);return{m,(x[(x.size()-1)/2]+x[x.size()/2])/2,std::sqrt(q/x.size()),x.front(),x.back(),x[static_cast<size_t>(std::ceil(.95*x.size()))-1]};}
bool equal(const qs_poly_t&a,const qs_poly_t&b){for(int i=0;i<256;i++)if(a.coefficients[i]!=b.coefficients[i])return false;return true;}
bool equal_batch(const std::vector<qs_poly_t>&a,const std::vector<qs_poly_t>&b){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();i++)if(!equal(a[i],b[i]))return false;return true;}
uint32_t next(uint32_t&x){x^=x<<13U;x^=x>>17U;x^=x<<5U;return x;}
struct Arm {std::string label;qs_awacs_policy_t policy;size_t chunk;bool default_selection;};
struct Case {std::string op;size_t batch;Arm arm;std::vector<qs_poly_t> left,right,reference;};
bool launch_case(const Case&c,int16_t*in,int16_t*right,int16_t*out,int16_t*a,int16_t*b,int16_t*p,size_t chunk){
 for(size_t off=0;off<c.batch;off+=chunk){const size_t n=std::min(chunk,c.batch-off);int16_t*x=in+off*256,*y=right+off*256,*z=out+off*256,*aa=a+off*256,*bb=b+off*256,*pp=p+off*256;cudaError_t e;
  if(c.op=="forward")e=qs_cuda_launch_ntt_forward_batch(x,z,n,0);
  else if(c.op=="inverse")e=qs_cuda_launch_ntt_inverse_batch(x,z,n,0);
  else e=qs_cuda_launch_poly_mul_batch(x,y,z,aa,bb,pp,n,0);
  if(e!=cudaSuccess)return false;
 }return true;
}
int api_case(const Case&c,std::vector<qs_poly_t>&out,qs_awacs_decision_t&d){const size_t chunk=c.arm.default_selection?0:c.arm.chunk;if(c.op=="forward")return qs_cuda_awacs_forward(c.left.data(),out.data(),c.batch,c.arm.policy,QS_AWACS_THROUGHPUT,chunk,&d);if(c.op=="inverse")return qs_cuda_awacs_inverse(c.left.data(),out.data(),c.batch,c.arm.policy,QS_AWACS_THROUGHPUT,chunk,&d);return qs_cuda_awacs_poly_mul(c.left.data(),c.right.data(),out.data(),c.batch,c.arm.policy,QS_AWACS_THROUGHPUT,chunk,&d);}
std::string run_id(){char b[40];std::time_t t=std::time(nullptr);std::tm tmv{};gmtime_r(&t,&tmv);std::strftime(b,sizeof(b),"%Y%m%dT%H%M%SZ",&tmv);return std::string(b)+"-"+std::to_string(static_cast<long long>(getpid()));}
}

int main(int argc,char**argv){
 int warmup=20,iterations=100;std::string outdir;for(int i=1;i<argc;i++){if(!std::strcmp(argv[i],"--warmup")&&i+1<argc)warmup=std::atoi(argv[++i]);else if(!std::strcmp(argv[i],"--iterations")&&i+1<argc)iterations=std::atoi(argv[++i]);else if(!std::strcmp(argv[i],"--output")&&i+1<argc)outdir=argv[++i];else{std::fprintf(stderr,"usage: qs_cuda_benchmark [--warmup N] [--iterations N] [--output DIR]\n");return 2;}}
 if(warmup<0||iterations<1){std::fprintf(stderr,"warmup must be >=0 and iterations >=1\n");return 2;}const std::string id=run_id();if(outdir.empty())outdir="results/awacs-"+id;if(mkdir("results",0755)!=0&&access("results",F_OK)!=0){std::perror("mkdir results");return 1;}if(mkdir(outdir.c_str(),0755)!=0){std::perror("mkdir output directory (must be new)");return 1;}
 int dev=0,count=0,rt=0,driver=0;if(!ck(cudaGetDevice(&dev),"device")||!ck(cudaGetDeviceCount(&count),"device count")||count<=0){std::fprintf(stderr,"CUDA device required\n");return 2;}cudaDeviceProp prop{};if(!ck(cudaGetDeviceProperties(&prop,dev),"properties")||!ck(cudaRuntimeGetVersion(&rt),"runtime")||!ck(cudaDriverGetVersion(&driver),"driver"))return 2;
 char compiler[128];std::snprintf(compiler,sizeof(compiler),"nvcc-%d.%d",__CUDACC_VER_MAJOR__,__CUDACC_VER_MINOR__);const std::string file=outdir+"/observations.csv";FILE*f=std::fopen(file.c_str(),"wx");if(!f){std::perror("create observations.csv");return 1;}
 std::fprintf(f,"run_id,revision,operation,policy,policy_version,configuration_id,batch_size,chunk_size,device_id,gpu_model,compute_capability,cuda_runtime,cuda_driver,compiler,build_type,warmup_count,iteration_count,metric,observation,latency_us,throughput_poly_per_s,amortized_us_per_poly,valid\n");
 std::printf("run=%s output=%s gpu=%s device=%d cc=%d.%d runtime=%d driver=%d compiler=%s revision=%s\n",id.c_str(),outdir.c_str(),prop.name,dev,prop.major,prop.minor,rt,driver,compiler,QS_SOURCE_REVISION);
 const size_t batches[]={1,2,3,4,8,16,17,32,64},chunks[]={1,2,3,4,8,16,32,64};std::vector<Case> cases;
 for(const char*op:{"forward","inverse","poly_mul"})for(size_t n:batches){
  Case base;base.op=op;base.batch=n;base.left.resize(n);base.right.resize(n);base.reference.resize(n);uint32_t seed=0xA71C2026U^static_cast<uint32_t>(n);
  for(size_t p=0;p<n;p++)for(int j=0;j<256;j++){base.left[p].coefficients[j]=static_cast<int16_t>(static_cast<int32_t>(next(seed)%65536U)-32768);base.right[p].coefficients[j]=static_cast<int16_t>(static_cast<int32_t>(next(seed)%65536U)-32768);}
  for(size_t p=0;p<n;p++){int r=!std::strcmp(op,"forward")?qs_ntt_forward(&base.left[p],&base.reference[p]):!std::strcmp(op,"inverse")?qs_ntt_inverse(&base.left[p],&base.reference[p]):qs_poly_mul(&base.left[p],&base.right[p],&base.reference[p]);if(r){std::fprintf(stderr,"CPU reference failed\n");return 1;}}
  for(size_t c:chunks)if(c<=n)cases.push_back(Case{op,n,Arm{c==n?"fixed-explicit-same-config-default":"fixed-explicit",QS_AWACS_FIXED,c,false},base.left,base.right,base.reference});
  cases.push_back(Case{op,n,Arm{"fixed-default",QS_AWACS_FIXED,0,true},base.left,base.right,base.reference});
  cases.push_back(Case{op,n,Arm{n>16?"rule-based":"rule-policy-overhead-same-config",QS_AWACS_RULE_BASED,0,true},base.left,base.right,base.reference});
 }
 // Deterministic Fisher-Yates interleaving, fixed seed; cases remain reproducible.
 uint32_t order_seed=0x51534157U;for(size_t i=cases.size();i>1;i--)std::swap(cases[i-1],cases[next(order_seed)%i]);
 for(Case&c:cases){
  std::vector<qs_poly_t> apiout(c.batch);qs_awacs_decision_t decision{};if(api_case(c,apiout,decision)!=0||!equal_batch(c.reference,apiout)){std::fprintf(stderr,"API correctness invalid: %s %s batch=%zu\n",c.op.c_str(),c.arm.label.c_str(),c.batch);continue;}
  const size_t actual_chunk=decision.chunk_size;const size_t bytes=c.batch*sizeof(qs_poly_t);int16_t *di=nullptr,*dr=nullptr,*doo=nullptr,*a=nullptr,*b=nullptr,*p=nullptr;
  if(!ck(cudaMalloc(&di,bytes),"input allocation")||!ck(cudaMalloc(&dr,bytes),"right allocation")||!ck(cudaMalloc(&doo,bytes),"output allocation")||!ck(cudaMalloc(&a,bytes),"scratch allocation")||!ck(cudaMalloc(&b,bytes),"scratch allocation")||!ck(cudaMalloc(&p,bytes),"scratch allocation")){std::fclose(f);return 1;}
  if(!ck(cudaMemcpy(di,c.left.data(),bytes,cudaMemcpyHostToDevice),"initialize input")||!ck(cudaMemcpy(dr,c.right.data(),bytes,cudaMemcpyHostToDevice),"initialize right")){std::fclose(f);return 1;}
  Events check_event;if(!check_event.init()){std::fclose(f);return 1;}double check_us=0;if(!check_event.begin()||!launch_case(c,di,dr,doo,a,b,p,actual_chunk)||!check_event.end(check_us)||!ck(cudaMemcpy(apiout.data(),doo,bytes,cudaMemcpyDeviceToHost),"kernel verification copy")||!equal_batch(c.reference,apiout)){std::fprintf(stderr,"device-resident correctness invalid: %s batch=%zu chunk=%zu\n",c.op.c_str(),c.batch,actual_chunk);continue;}
  Events ev;if(!ev.init()){std::fclose(f);return 1;}std::vector<double> kernel,api,selector;
  for(int i=0;i<warmup+iterations;i++){
   const auto ss=std::chrono::steady_clock::now();qs_awacs_workload_t w{!std::strcmp(c.op.c_str(),"forward")?QS_AWACS_FORWARD_NTT:!std::strcmp(c.op.c_str(),"inverse")?QS_AWACS_INVERSE_NTT:QS_AWACS_POLY_MULTIPLY,c.batch,c.batch,256,dev,QS_AWACS_THROUGHPUT};qs_awacs_configuration_t cfg{};qs_awacs_decision_t d{};const int sr=qs_awacs_select_configuration(&w,c.arm.policy,&cfg,&d);const auto se=std::chrono::steady_clock::now();if(sr!=0){std::fprintf(stderr,"selector failed\n");return 1;}if(i>=warmup)selector.push_back(std::chrono::duration<double,std::micro>(se-ss).count());
   double ku=0;if(!ev.begin()||!launch_case(c,di,dr,doo,a,b,p,actual_chunk)||!ev.end(ku)){std::fprintf(stderr,"kernel sequence failed\n");return 1;}if(i>=warmup)kernel.push_back(ku);
   const auto as=std::chrono::steady_clock::now();qs_awacs_decision_t ad{};int ar=api_case(c,apiout,ad);const auto ae=std::chrono::steady_clock::now();if(ar!=0||!equal_batch(c.reference,apiout)){std::fprintf(stderr,"API result failed during measurement\n");return 1;}if(i>=warmup)api.push_back(std::chrono::duration<double,std::micro>(ae-as).count());
  }
  auto write_metric=[&](const char*metric,const std::vector<double>&v){Stats s=stats(v);for(size_t j=0;j<v.size();j++){double us=v[j];std::fprintf(f,"%s,%s,%s,%s,%u,%s,%zu,%zu,%d,\"%s\",%d.%d,%d,%d,%s,%s,%d,%d,%s,%zu,%.9f,%.9f,%.9f,1\n",id.c_str(),QS_SOURCE_REVISION,c.op.c_str(),c.arm.label.c_str(),decision.policy_version,decision.configuration_id,c.batch,actual_chunk,dev,prop.name,prop.major,prop.minor,rt,driver,compiler,QS_BUILD_TYPE,warmup,iterations,metric,j,us,1.0e6*c.batch/us,us/c.batch); }std::printf("%s %s batch=%zu chunk=%zu %s mean=%.3fus median=%.3fus sd=%.3fus min=%.3fus max=%.3fus p95=%.3fus\n",c.op.c_str(),c.arm.label.c_str(),c.batch,actual_chunk,metric,s.mean,s.median,s.sd,s.min,s.max,s.p95);};
  write_metric("kernel_sequence",kernel);write_metric("public_api_end_to_end",api);write_metric("selector_latency",selector);
  cudaFree(di);cudaFree(dr);cudaFree(doo);cudaFree(a);cudaFree(b);cudaFree(p);
 }
 std::fclose(f);std::printf("raw observations: %s\n",file.c_str());return 0;
}
