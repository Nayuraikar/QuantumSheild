#include "qs_matvec.h"
#include "qs_cuda.h"
#include <mpi.h>
#include <stdint.h>
#include <stdlib.h>

int qs_matvec_ntt_mpi_cuda(int k,size_t n,uint64_t seed,qs_matvec_result_t *root_out,
 double *total_ms,double *compute_ms,double *communication_ms) {
 int rank=0,ranks=0; MPI_Comm local=MPI_COMM_NULL; int local_rank=0,devices=0;
 if(MPI_Comm_rank(MPI_COMM_WORLD,&rank)!=MPI_SUCCESS||MPI_Comm_size(MPI_COMM_WORLD,&ranks)!=MPI_SUCCESS)return -1;
 int valid=k>=2&&k<=QS_MATVEC_MAX_K&&n>0&&(rank!=0||root_out!=NULL)&&n<=(size_t)INT32_MAX/sizeof(qs_matvec_key_t)&&n<=(size_t)INT32_MAX/sizeof(qs_matvec_result_t);
 int all=0; if(MPI_Allreduce(&valid,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS||!all)return -1;
 if(MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local)!=MPI_SUCCESS)return -1;
 MPI_Comm_rank(local,&local_rank);
 int gpu_ok=qs_cuda_device_count(&devices)==0&&local_rank<devices;
 if(gpu_ok)gpu_ok=qs_cuda_set_device(local_rank)==0;
 MPI_Comm_free(&local);
 if(MPI_Allreduce(&gpu_ok,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS||!all)return -1;
 size_t q=n/(size_t)ranks,rem=n%(size_t)ranks,lc=q+((size_t)rank<rem?1U:0U);
 qs_matvec_key_t *rk=rank==0?malloc(n*sizeof(*rk)):NULL,*lk=lc?malloc(lc*sizeof(*lk)):NULL;
 qs_matvec_result_t *lr=lc?malloc(lc*sizeof(*lr)):NULL;
 int *counts=rank==0?malloc((size_t)ranks*sizeof(int)):NULL,*offsets=rank==0?malloc((size_t)ranks*sizeof(int)):NULL;
 int allocated=(rank!=0||(rk&&counts&&offsets))&&(lc==0||(lk&&lr));
 if(MPI_Allreduce(&allocated,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS||!all)goto fail;
 if(rank==0){size_t at=0;for(int i=0;i<ranks;i++){size_t c=q+((size_t)i<rem?1U:0U);counts[i]=(int)(c*sizeof(*rk));offsets[i]=(int)(at*sizeof(*rk));at+=c;}}
 double start=MPI_Wtime();int status=0;
 if(rank==0&&qs_matvec_generate(rk,n,k,seed)!=0)status=-1;
 if(MPI_Bcast(&status,1,MPI_INT,0,MPI_COMM_WORLD)!=MPI_SUCCESS||status)goto fail;
 double comm_start=MPI_Wtime();
 if(MPI_Scatterv(rk,counts,offsets,MPI_BYTE,lk,(int)(lc*sizeof(*lk)),MPI_BYTE,0,MPI_COMM_WORLD)!=MPI_SUCCESS)status=-1;
 double comm=MPI_Wtime()-comm_start; qs_cuda_matvec_timing_t timing={0};
 if(!status&&qs_cuda_matvec_ntt(lk,lc,lr,&timing)!=0)status=-1;
 if(MPI_Allreduce(&status,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS||!all)goto fail;
 comm_start=MPI_Wtime();
 if(MPI_Gatherv(lr,(int)(lc*sizeof(*lr)),MPI_BYTE,root_out,counts,offsets,MPI_BYTE,0,MPI_COMM_WORLD)!=MPI_SUCCESS)status=-1;
 comm+=MPI_Wtime()-comm_start;
 double local_total=MPI_Wtime()-start,tot=0,comp=0,communication=0;
 if(MPI_Allreduce(&local_total,&tot,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD)!=MPI_SUCCESS||MPI_Allreduce(&timing.device_compute_ms,&comp,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD)!=MPI_SUCCESS||MPI_Allreduce(&comm,&communication,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD)!=MPI_SUCCESS)status=-1;
 if(total_ms)*total_ms=tot*1000.;if(compute_ms)*compute_ms=comp;if(communication_ms)*communication_ms=communication*1000.;
 free(rk);free(lk);free(lr);free(counts);free(offsets);return status;
fail:
 free(rk);free(lk);free(lr);free(counts);free(offsets);return -1;
}
