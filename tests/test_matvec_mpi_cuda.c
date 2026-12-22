#include "qs_matvec.h"
#include "qs_cuda.h"
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc,char **argv) {
 if(MPI_Init(&argc,&argv)!=MPI_SUCCESS)return EXIT_FAILURE;
 int rank=0,ranks=1;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&ranks);
 int count=0,ok=qs_cuda_device_count(&count)==0;
 MPI_Comm local;MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);int local_rank=0;MPI_Comm_rank(local,&local_rank);MPI_Comm_free(&local);
 ok=ok&&local_rank<count;int all_gpu=0;MPI_Allreduce(&ok,&all_gpu,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
 if(!all_gpu){if(rank==0)fprintf(stderr,"MPI+CUDA test requires one visible GPU per local rank\n");MPI_Finalize();return 77;}
 const size_t n=(size_t)(ranks*3+1);int failed=0;
 for(int k=2;k<=4;k++) {
  qs_matvec_result_t *expected=rank==0?malloc(n*sizeof(*expected)):NULL,*actual=rank==0?malloc(n*sizeof(*actual)):NULL;
  int allocated=rank!=0||(expected&&actual),all=0;MPI_Allreduce(&allocated,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  if(!all)failed=1;
  if(!failed&&rank==0){qs_matvec_key_t *keys=malloc(n*sizeof(*keys));if(!keys||qs_matvec_generate(keys,n,k,UINT64_C(0x514d4154564543)^n^(uint64_t)k)||qs_matvec_ntt(keys,n,expected))failed=1;free(keys);}
  MPI_Bcast(&failed,1,MPI_INT,0,MPI_COMM_WORLD);
  double total=0,compute=0,communication=0,cuda_runtime=0,mpi_control=0;
  if(!failed&&qs_matvec_ntt_mpi_cuda(k,n,UINT64_C(0x514d4154564543)^n^(uint64_t)k,actual,&total,&compute,&communication,&cuda_runtime,&mpi_control)!=0)failed=1;
  if(!failed&&rank==0) {
   for(size_t i=0;i<n&&!failed;i++)for(int row=0;row<k&&!failed;row++)for(int c=0;c<256;c++)
    if(expected[i].value[row].coefficients[c]!=actual[i].value[row].coefficients[c]) {
     fprintf(stderr,"MPI+CUDA mismatch rank %d k=%d key=%zu row=%d coefficient=%d\n",rank,k,i,row,c);
     failed=1;break;
    }
  }
  MPI_Bcast(&failed,1,MPI_INT,0,MPI_COMM_WORLD);free(expected);free(actual);if(failed)break;
 }
 if(rank==0&&!failed)printf("MPI+CUDA matches serial C for k=2,3,4 with %d ranks and uneven key counts\n",ranks);
 MPI_Finalize();return failed?EXIT_FAILURE:EXIT_SUCCESS;
}
