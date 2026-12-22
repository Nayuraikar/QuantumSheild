#include "qs_matvec.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

int main(void) {
 const size_t counts[]={1,16,17,256,1024};
 if(!qs_matvec_openacc_available()){fprintf(stderr,"OpenACC device kernel did not execute on an accelerator\n");return EXIT_FAILURE;}
 for(int k=2;k<=4;k++) for(size_t ci=0;ci<sizeof(counts)/sizeof(counts[0]);ci++) {
  size_t n=counts[ci]; qs_matvec_key_t *keys=malloc(n*sizeof(*keys)); qs_matvec_result_t *a=malloc(n*sizeof(*a)),*b=malloc(n*sizeof(*b));
  if(!keys||!a||!b||qs_matvec_generate(keys,n,k,UINT64_C(0x514d4154564543)^n^(uint64_t)k)||qs_matvec_ntt(keys,n,a)) return EXIT_FAILURE;
  if(qs_matvec_openacc(keys,n,b,NULL,NULL,NULL)) return EXIT_FAILURE;
  for(size_t x=0;x<n;x++) for(int r=0;r<k;r++) if(memcmp(&a[x].value[r],&b[x].value[r],sizeof(qs_poly_t))) {fprintf(stderr,"mismatch k=%d keys=%zu\n",k,n);return EXIT_FAILURE;}
  free(keys);free(a);free(b);
 }
 return EXIT_SUCCESS;
}
