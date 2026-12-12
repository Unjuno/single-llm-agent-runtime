// Offline, deterministic FP32 forward. Shared prefix is read-only; private KV is ragged.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cblas.h>
using std::vector;
extern "C" {
typedef void (*gemm_fn)(const char*,const char*,const int*,const int*,const int*,const float*,const float*,const int*,const float*,const int*,const float*,float*,const int*);
struct Config { int d,f,L,H,K,D,P,V,capacity,B; };
struct Weights { const float *emb,*ratt,*qkv,*wo,*rffn,*gateup,*w2,*rf,*cls,*cs,*sn,*pk,*pv; };
}
static inline float dot(const float*a,const float*b,int n){float r=0;
#pragma omp simd reduction(+:r)
 for(int i=0;i<n;++i)r+=a[i]*b[i];return r;}
static void linear(const float*x,const float*w,float*y,int n,int in,int out,gemm_fn gemm){
 if(gemm){const char t='T',u='N';const float a=1,b=0;gemm(&t,&u,&out,&n,&in,&a,w,&in,x,&in,&b,y,&out);}
 else cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,out,in,1,x,in,w,in,0,y,out);
}
static void norm(const float*x,const float*w,float*y,int n,int d){for(int j=0;j<n;++j){auto a=x+j*d;auto b=y+j*d;float s=1/std::sqrt(dot(a,a,d)/d+1e-5f);for(int i=0;i<d;++i)b[i]=a[i]*s*w[i];}}
extern "C" int forward_frames(const Config*c,const Weights*w,gemm_fn gemm,int n,const int*ids,const int*slots,const int*pos,const int*outrows,int outputs,const float*head,int head_rows,float*kbuf,float*vbuf,float*logits){
 const int d=c->d,f=c->f,L=c->L,H=c->H,K=c->K,D=c->D,P=c->P,V=c->V,C=c->capacity,B=c->B,kd=K*D,qsz=d+2*kd;
 if(n<1||outputs<1||head_rows<1||head_rows>V)return 1;
 for(int i=0;i<n;++i)if(ids[i]<0||ids[i]>=V||slots[i]<0||slots[i]>=B||pos[i]<0||pos[i]>=C)return 2;
 for(int i=0;i<outputs;++i)if(outrows[i]<0||outrows[i]>=n)return 3;
 vector<float>x(n*d),z(n*d),qkv(n*qsz),y(n*d),u(n*2*f),g(n*f),scores(P+C),last(outputs*d),hn(outputs*d);
 for(int i=0;i<n;++i)std::memcpy(x.data()+i*d,w->emb+ids[i]*d,d*sizeof(float));
 for(int l=0;l<L;++l){
  norm(x.data(),w->ratt+l*d,z.data(),n,d);linear(z.data(),w->qkv+l*qsz*d,qkv.data(),n,d,qsz,gemm);
  for(int i=0;i<n;++i){float*a=qkv.data()+i*qsz;const float*cs=w->cs+(P+pos[i])*(D/2),*sn=w->sn+(P+pos[i])*(D/2);
   for(int h=0;h<H+K;++h)for(int j=0;j<D/2;++j){float r=a[h*D+2*j],s=a[h*D+2*j+1];a[h*D+2*j]=r*cs[j]-s*sn[j];a[h*D+2*j+1]=r*sn[j]+s*cs[j];}
   size_t off=((size_t(l)*B+slots[i])*C+pos[i])*kd;
   std::memcpy(kbuf+off,a+d,kd*sizeof(float));std::memcpy(vbuf+off,a+d+kd,kd*sizeof(float));
  }
  for(int i=0;i<n;++i){int S=pos[i]+1;size_t start=(size_t(l)*B+slots[i])*C*kd;float*o=y.data()+i*d;const float*q=qkv.data()+i*qsz;
   for(int h=0;h<H;++h){int kh=h/(H/K);const float*pk=w->pk+size_t(l)*P*kd+kh*D,*pv=w->pv+size_t(l)*P*kd+kh*D;const float*sk=kbuf+start+kh*D,*sv=vbuf+start+kh*D;const float*qq=q+h*D;float mx=-INFINITY;const float scale=1/std::sqrt(float(D));
    for(int j=0;j<P+S;++j){float v=dot(qq,j<P?pk+j*kd:sk+(j-P)*kd,D)*scale;scores[j]=v;mx=std::max(mx,v);}
    float total=0;for(int j=0;j<P+S;++j){scores[j]=std::exp(scores[j]-mx);total+=scores[j];}
    float*ohead=o+h*D;std::fill(ohead,ohead+D,0.f);for(int j=0;j<P+S;++j){const float*vv=j<P?pv+j*kd:sv+(j-P)*kd;float a=scores[j];for(int k=0;k<D;++k)ohead[k]+=a*vv[k];}for(int k=0;k<D;++k)ohead[k]/=total;
   }
  }
  linear(y.data(),w->wo+l*d*d,z.data(),n,d,d,gemm);for(size_t i=0;i<x.size();++i)x[i]+=z[i];
  norm(x.data(),w->rffn+l*d,z.data(),n,d);linear(z.data(),w->gateup+l*2*f*d,u.data(),n,d,2*f,gemm);
  for(int i=0;i<n;++i)for(int j=0;j<f;++j){float a=u[i*2*f+j];g[i*f+j]=(a/(1+std::exp(-a)))*u[i*2*f+f+j];}
  linear(g.data(),w->w2+l*d*f,z.data(),n,f,d,gemm);for(size_t i=0;i<x.size();++i)x[i]+=z[i];
 }
 for(int i=0;i<outputs;++i)std::memcpy(last.data()+i*d,x.data()+outrows[i]*d,d*sizeof(float));
 norm(last.data(),w->rf,hn.data(),outputs,d);linear(hn.data(),head,logits,outputs,d,head_rows,gemm);return 0;
}
