#include "qs_matvec.h"
#include "qs_params.h"
#include <openacc.h>
#include <stdint.h>
#include <stddef.h>
#include <time.h>

static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }
static int32_t red(int64_t x) { x %= QS_MODULUS; if (x < 0) x += QS_MODULUS; return (int32_t)x; }
static int32_t mul(int64_t a, int64_t b) { return red(red(a) * (int64_t)red(b)); }
static unsigned br7(unsigned x) { unsigned r=0; for(unsigned i=0;i<7;i++){r=(r<<1)|(x&1U);x>>=1;} return r; }
static int32_t power(int32_t a,unsigned e) { int32_t r=1; while(e){if(e&1U)r=mul(r,a);a=mul(a,a);e>>=1;} return r; }

#pragma acc routine seq
static int32_t d_red(int64_t x) { x %= QS_MODULUS; if(x<0)x+=QS_MODULUS; return (int32_t)x; }
#pragma acc routine seq
static int32_t d_mul(int64_t a,int64_t b) { return d_red(d_red(a)*(int64_t)d_red(b)); }
#pragma acc routine seq
static unsigned d_br7(unsigned x) { unsigned r=0; for(unsigned i=0;i<7;i++){r=(r<<1)|(x&1U);x>>=1;} return r; }
#pragma acc routine seq
static int32_t d_power(int32_t a,unsigned e) { int32_t r=1; while(e){if(e&1U)r=d_mul(r,a);a=d_mul(a,a);e>>=1;} return r; }
#pragma acc routine seq
static void d_ntt(const qs_poly_t *a,const qs_poly_t *b,qs_poly_t *out) {
 int32_t x[256], y[256];
 for(int i=0;i<256;i++){x[i]=d_red(a->coefficients[i]);y[i]=d_red(b->coefficients[i]);}
 unsigned ti=1;
 for(int len=128;len>=2;len/=2) for(int start=0;start<256;start+=2*len){int32_t z=d_power(17,d_br7(ti++));for(int o=0;o<len;o++){int l=start+o,u=l+len;int32_t p=d_mul(z,x[u]),v=x[l];x[u]=(int32_t)d_red(v-p);x[l]=(int32_t)d_red(v+p);p=d_mul(z,y[u]);v=y[l];y[u]=(int32_t)d_red(v-p);y[l]=(int32_t)d_red(v+p);}}
 for(unsigned i=0;i<128;i++){unsigned c=2*i;int32_t g=d_power(17,2*d_br7(i)+1);int32_t a0=x[c],a1=x[c+1],b0=y[c],b1=y[c+1];out->coefficients[c]=(qs_coeff_t)d_red(d_mul(a0,b0)+(int64_t)d_mul(d_mul(a1,b1),g));out->coefficients[c+1]=(qs_coeff_t)d_red(d_mul(a0,b1)+(int64_t)d_mul(a1,b0));}
}

/* Returns -1 when no accelerator is executing the probe kernel. */
int qs_matvec_openacc_available(void) {
 int device=0;
#pragma acc parallel copyout(device)
 { device=acc_on_device(acc_device_not_host); }
 return device;
}

int qs_matvec_openacc(const qs_matvec_key_t *keys,size_t n,qs_matvec_result_t *out,
                      double *compute_ms,double *transfer_ms,double *total_ms) {
 if((!keys||!out)&&n)return -1;
 double total_start=seconds(), t=seconds();
 qs_matvec_key_t *dk=(qs_matvec_key_t*)keys; qs_matvec_result_t *dr=out;
#pragma acc data create(dk[0:n],dr[0:n])
 {
  double h2d_start=seconds();
#pragma acc update device(dk[0:n])
  double h2d=seconds()-h2d_start;
  double compute_start=seconds();
#pragma acc parallel loop present(dk[0:n],dr[0:n])
  for(size_t key=0;key<n;key++) {
   int k=dk[key].k;
   for(int row=0;row<k;row++) {
    for(int c=0;c<256;c++) dr[key].value[row].coefficients[c]=(qs_coeff_t)d_red(dk[key].error[row].coefficients[c]);
    for(int col=0;col<k;col++) { qs_poly_t p; d_ntt(&dk[key].matrix[row][col],&dk[key].secret[col],&p);
     for(int c=0;c<256;c++) dr[key].value[row].coefficients[c]=(qs_coeff_t)d_red((int64_t)dr[key].value[row].coefficients[c]+p.coefficients[c]); }
   }
  }
  double compute=seconds()-compute_start;
  double d2h_start=seconds();
#pragma acc update self(dr[0:n])
  double d2h=seconds()-d2h_start;
  if(compute_ms)*compute_ms=compute*1000.; if(transfer_ms)*transfer_ms=(h2d+d2h)*1000.;
 }
 if(total_ms)*total_ms=(seconds()-total_start)*1000.;
 (void)t; return 0;
}
