/* CPU twin of stream_host: int8 matvec over MB of weights, n columns, T threads, for secs.
   usage: cpu_stream [MB] [n] [threads] [secs] */
#include <arm_neon.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <time.h>
static int8_t *W, *X; static int N, ROWS, T; static double SECS; static volatile int stop;
static int32_t *Y; static double gb[16];
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void *work(void *a){ int id=(int)(long)a; int r0=ROWS*id/T, r1=ROWS*(id+1)/T; long passes=0;
  while(!stop){ for(int r=r0;r<r1;r++){ const int8_t *w=W+(size_t)r*N; int32x4_t s0=vdupq_n_s32(0),s1=s0,s2=s0,s3=s0;
      for(int c=0;c<N;c+=64){ s0=vdotq_s32(s0,vld1q_s8(w+c),vld1q_s8(X+c)); s1=vdotq_s32(s1,vld1q_s8(w+c+16),vld1q_s8(X+c+16));
        s2=vdotq_s32(s2,vld1q_s8(w+c+32),vld1q_s8(X+c+32)); s3=vdotq_s32(s3,vld1q_s8(w+c+48),vld1q_s8(X+c+48)); }
      Y[r]=vaddvq_s32(vaddq_s32(vaddq_s32(s0,s1),vaddq_s32(s2,s3))); } passes++; }
  gb[id]=passes*(double)(r1-r0)*N/1e9; return 0; }
int main(int c,char**v){ size_t mb=c>1?atoi(v[1]):512; N=c>2?atoi(v[2]):1024; T=c>3?atoi(v[3]):6; SECS=c>4?atof(v[4]):60;
  ROWS=(int)(mb*1024*1024/N); W=memalign(64,(size_t)ROWS*N); X=memalign(64,N); Y=malloc(ROWS*4);
  for(size_t i=0;i<(size_t)ROWS*N;i++) W[i]=(int8_t)(i*2654435761u>>24); for(int i=0;i<N;i++) X[i]=(int8_t)(i*7);
  pthread_t th[16]; double t0=now(); for(int i=0;i<T;i++) pthread_create(&th[i],0,work,(void*)(long)i);
  double last=t0; while(now()-t0<SECS){ struct timespec s={0,200000000}; nanosleep(&s,0);} stop=1;
  for(int i=0;i<T;i++) pthread_join(th[i],0); double t=now()-t0,g=0; for(int i=0;i<T;i++) g+=gb[i];
  printf("cpu_stream %zu MB n=%d T=%d: %.1f GB in %.1f s = %.1f GB/s\n",mb,N,T,g,t,g/t); (void)last; return 0; }
