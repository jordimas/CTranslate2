#include "cpu/kernels.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace ctranslate2::cpu;
#define API extern "C" __attribute__((visibility("default")))
API double bench(const float* x,float* y,int depth,int rows,int reps){
  auto t=std::chrono::steady_clock::now();
  for(int i=0;i<reps;i++) softmax<CpuIsa::NEON>(x,nullptr,y,rows,depth,false);
  return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
}
API void evaluate(const float* x,float* y,int n){ exp<CpuIsa::NEON>(x,y,n); }
API void accuracy(void (*a)(const float*,float*,int),void (*b)(const float*,float*,int)){
  constexpr int n=4096;
  float x[n],p[n],q[n]; std::mt19937 rng(42);
  for(int k=0;k<3;k++){
    unsigned m[2]={},changed=0,better=0,worse=0; double absmax[2]={};
    for(int j=0;j<1024;j++){
      for(int i=0;i<n;i++){
        double t=(j*n+i)/double(1024*n-1);
        if(k==0)x[i]=-87.3*t;
        if(k==1){uint32_t u=0x80000000u+rng()%0x42aea667u;std::memcpy(&x[i],&u,4);}
        if(k==2)x[i]=-87.3-32.7*t;
      }
      a(x,p,n); b(x,q,n);
      for(int i=0;i<n;i++){
        float r=::expf(x[i]); unsigned ref; std::memcpy(&ref,&r,4);
        unsigned d[2]; int h=0;
        for(float v:{p[i],q[i]}){unsigned u;std::memcpy(&u,&v,4);d[h]=u>ref?u-ref:ref-u;m[h]=std::max(m[h],d[h]);absmax[h]=std::max(absmax[h],std::abs(double(r)-v));h++;}
        changed+=p[i]!=q[i];better+=d[1]<d[0];worse+=d[1]>d[0];
      }
    }
    printf("set=%d maxULP=%u/%u maxAbs=%g/%g changed=%u better=%u worse=%u\n",k,m[0],m[1],absmax[0],absmax[1],changed,better,worse);
  }
}
