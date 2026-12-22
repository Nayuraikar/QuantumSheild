#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 3, NC = 6, NM = 8 };
static const int ks[NK] = {2, 3, 4}, counts[NC] = {1, 16, 64, 256, 1024, 4096};
static const char *names[NM] = {"Serial", "OpenMP best", "CUDA", "MPI 1 rank", "MPI+CUDA 1 rank", "MPI 2 ranks", "MPI+CUDA 2 ranks", "OpenACC"};
static double val[NK][NC][NM];
static int threads[NK][NC];

static int idx(int k) { for (int i=0;i<NK;i++) if (ks[i]==k) return i; return -1; }
static int cidx(int c) { for (int i=0;i<NC;i++) if (counts[i]==c) return i; return -1; }
static void ingest(const char *path, int which) {
  FILE *f=fopen(path,"r"); if(!f){fprintf(stderr,"cannot open %s: %s\n",path,strerror(errno));exit(1);}
  char *line=NULL; size_t cap=0; (void)getline(&line,&cap,f);
  while(getline(&line,&cap,f)>0){
    char *a[18], *save=NULL; int n=0;
    /* CSV fields used here have no embedded commas. */
    save=NULL; char *p=strtok_r(line,",\r\n",&save);
    while(p && n<18){ a[n++]=p; p=strtok_r(NULL,",\r\n",&save); }
    if(n<11 || strcmp(a[10],"ok")) continue;
    int ki=idx(atoi(a[2])), ci=cidx(atoi(a[3])), rank=atoi(a[4]), th=atoi(a[5]);
    if(ki<0||ci<0) continue;
    int mi=-1;
    if(!strcmp(a[1],"end_to_end") && !strcmp(a[0],"serial_ntt") && which==0) mi=0;
    else if(!strcmp(a[1],"end_to_end") && !strcmp(a[0],"openmp_ntt") && which==0){ mi=1; double x=strtod(a[8],NULL)*1000.; if(val[ki][ci][mi]==0||x<val[ki][ci][mi]){val[ki][ci][mi]=x;threads[ki][ci]=th;} continue; }
    else if(!strcmp(a[1],"end_to_end") && !strcmp(a[0],"cuda_ntt") && which==0) mi=2;
    else if(!strcmp(a[1],"total") && !strcmp(a[0],"mpi_ntt") && rank==1 && which==0) mi=3;
    else if(!strcmp(a[1],"total") && !strcmp(a[0],"mpi_cuda_ntt") && rank==1 && which==0) mi=4;
    else if(!strcmp(a[1],"total") && !strcmp(a[0],"mpi_ntt") && rank==2 && which==1) mi=5;
    else if(!strcmp(a[1],"total") && !strcmp(a[0],"mpi_cuda_ntt") && rank==2 && which==1) mi=6;
    if(mi>=0 && val[ki][ci][mi]==0) val[ki][ci][mi]=strtod(a[8],NULL)*1000.;
  }
  free(line); fclose(f);
}
static void svg(int k, const char *path){
  int ki=idx(k); FILE*f=fopen(path,"w");if(!f){perror(path);exit(1);} const double left=78,top=36,w=760,h=390;
  double lo=1e99,hi=0;for(int j=0;j<NC;j++)for(int m=0;m<NM;m++)if(val[ki][j][m]>0){if(val[ki][j][m]<lo)lo=val[ki][j][m];if(val[ki][j][m]>hi)hi=val[ki][j][m];}
  double ymin=pow(10,floor(log10(lo))), ymax=pow(10,ceil(log10(hi))); if(ymin==ymax)ymax*=10;
  fprintf(f,"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"520\" viewBox=\"0 0 900 520\"><rect width=\"100%%\" height=\"100%%\" fill=\"white\"/><text x=450 y=22 text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"17\">k=%d: end-to-end median vs key count</text>",k);
  for(int e=(int)log10(ymin);e<=(int)log10(ymax);e++){double y=top+h-(log10(pow(10,e))-log10(ymin))/(log10(ymax)-log10(ymin))*h;fprintf(f,"<path d=\"M %.1f %.1f H %.1f\" stroke=\"#ddd\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"sans-serif\">10^%d</text>",left,y,left+w,left-8,y+4,e);}
  fprintf(f,"<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"black\"/><text x=450 y=470 text-anchor=\"middle\" font-family=\"sans-serif\">Key count (log scale)</text><text transform=\"translate(18 230) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\">Median milliseconds (log scale)</text>",left,top,left+h, left+w);
  const char*colors[]={"#111111","#2673b8","#d33c32","#38a169","#805ad5","#dd8b00","#008b8b"};
  for(int m=0;m<NM;m++){fprintf(f,"<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"2\" points=\"",colors[m]);for(int j=0;j<NC;j++)if(val[ki][j][m]>0){double x=left+(log10(counts[j])-log10(1.))/(log10(4096.)-log10(1.))*w;double y=top+h-(log10(val[ki][j][m])-log10(ymin))/(log10(ymax)-log10(ymin))*h;fprintf(f,"%.1f,%.1f ",x,y);}fprintf(f,"\"/>");for(int j=0;j<NC;j++)if(val[ki][j][m]>0){double x=left+(log10(counts[j])-log10(1.))/(log10(4096.)-log10(1.))*w;double y=top+h-(log10(val[ki][j][m])-log10(ymin))/(log10(ymax)-log10(ymin))*h;fprintf(f,"<circle cx=\"%.1f\" cy=\"%.1f\" r=\"3\" fill=\"%s\"/>",x,y,colors[m]);}}
  for(int j=0;j<NC;j++){double x=left+(log10(counts[j]))/(log10(4096.))*w;fprintf(f,"<text x=\"%.1f\" y=\"445\" text-anchor=\"middle\" font-size=\"11\" font-family=\"sans-serif\">%d</text>",x,counts[j]);}
  for(int m=0;m<NM;m++){int x=80+(m%4)*200,y=490+(m/4)*18;fprintf(f,"<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"%s\" stroke-width=\"3\"/><text x=\"%d\" y=\"%d\" font-size=\"11\" font-family=\"sans-serif\">%s</text>",x,y-4,x+18,y-4,colors[m],x+23,y,names[m]);}
  fputs("</svg>\n",f);fclose(f);
}
int main(int argc,char**argv){if(argc!=5){fprintf(stderr,"usage: %s ranks1.csv ranks2.csv openacc.csv output-dir\n",argv[0]);return 2;} (void)argv[3];
  ingest(argv[1],0);ingest(argv[2],1);
  /* OpenACC is deliberately excluded from model comparisons; the report includes it as an extra series. */
  FILE *f; char path[1024]; snprintf(path,sizeof path,"%s/results.md",argv[4]);f=fopen(path,"w");if(!f){perror(path);return 1;}
  fputs("| k | Keys | Serial | OpenMP best (threads) | CUDA | MPI 1 rank | MPI+CUDA 1 rank | MPI 2 ranks | MPI+CUDA 2 ranks | OpenACC |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",f);
  /* OpenACC rows come only from the OpenACC CSV. */
  FILE *fa=fopen(argv[3],"r");if(!fa){perror(argv[3]);return 1;}char *line=NULL;size_t cap=0;(void)getline(&line,&cap,fa);while(getline(&line,&cap,fa)>0){char *a[18],*save=NULL;int n=0;char*p=strtok_r(line,",\r\n",&save);while(p&&n<18){a[n++]=p;p=strtok_r(NULL,",\r\n",&save);}if(n<11||strcmp(a[1],"end_to_end")||strcmp(a[10],"ok")||strcmp(a[0],"openacc_ntt"))continue;int i=idx(atoi(a[2])),j=cidx(atoi(a[3]));if(i>=0&&j>=0&&val[i][j][7]==0)val[i][j][7]=strtod(a[8],NULL)*1000.;}free(line);fclose(fa);
  for(int ki=0;ki<NK;ki++)for(int ci=0;ci<NC;ci++){fprintf(f,"| %d | %d",ks[ki],counts[ci]);for(int m=0;m<NM;m++){if(m==1)fprintf(f," | %.3f (%d)",val[ki][ci][m],threads[ki][ci]);else fprintf(f," | %.3f",val[ki][ci][m]);}fprintf(f," |\n");}
  fputs("\nSpeedup at 4096 keys relative to serial (serial median / method median):\n\n| k | OpenMP best | CUDA | MPI 1 rank | MPI+CUDA 1 rank | MPI 2 ranks | MPI+CUDA 2 ranks | OpenACC |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n",f);
  for(int i=0;i<NK;i++){fprintf(f,"| %d |",ks[i]);for(int m=1;m<NM;m++)fprintf(f," %.2fx |",val[i][5][m]>0?val[i][5][0]/val[i][5][m]:0);fprintf(f,"\n");}
  fclose(f);
  for(int i=0;i<NK;i++){snprintf(path,sizeof path,"%s/time-k%d.svg",argv[4],ks[i]);svg(ks[i],path);}
  snprintf(path,sizeof path,"%s/speedup-4096.svg",argv[4]);FILE *g=fopen(path,"w");if(!g){perror(path);return 1;}
  const char *colors[]={"#2673b8","#d33c32","#38a169","#805ad5","#dd8b00","#008b8b","#a83279"};
  fprintf(g,"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"500\" viewBox=\"0 0 900 500\"><rect width=\"100%%\" height=\"100%%\" fill=\"white\"/><text x=450 y=25 text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"17\">Speedup at 4096 keys (serial / method)</text><path d=\"M 80 410 H 840 M 80 45 V 410\" fill=\"none\" stroke=\"black\"/><path d=\"M 80 318 H 840\" stroke=\"#999\" stroke-dasharray=\"5 4\"/><text x=70 y=322 text-anchor=\"end\" font-size=\"11\">1×</text><text transform=\"translate(20 230) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\">Speedup (linear scale)</text>");
  for(int k=0;k<NK;k++){double center=205+k*250;fprintf(g,"<text x=\"%.0f\" y=\"435\" text-anchor=\"middle\" font-family=\"sans-serif\">k=%d</text>",center,ks[k]);for(int m=1;m<NM;m++){double s=val[k][5][m]>0?val[k][5][0]/val[k][5][m]:0;double bh=s*4.3;if(bh>330)bh=330;double x=center-84+(m-1)*24;fprintf(g,"<rect x=\"%.0f\" y=\"%.1f\" width=\"18\" height=\"%.1f\" fill=\"%s\"/><title>k=%d %s: %.2fx</title>",x,410-bh,bh,colors[m-1],ks[k],names[m],s);}}
  for(int m=1;m<NM;m++){int x=80+((m-1)%4)*190,y=465+((m-1)/4)*18;fprintf(g,"<rect x=\"%d\" y=\"%d\" width=\"12\" height=\"12\" fill=\"%s\"/><text x=\"%d\" y=\"%d\" font-size=\"11\" font-family=\"sans-serif\">%s</text>",x,y-10,colors[m-1],x+17,y,names[m]);}
  fputs("</svg>\n",g);fclose(g);return 0;
}
