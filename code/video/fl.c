#include <math.h>
static void acc(const double*v,double rpm,double*a){const double R=.0335,A=.5*1.2*M_PI*R*R/.0577;double s=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])+1e-6,f=hypot(v[0],v[2])+1e-6,rim=fabs(rpm*2*M_PI*R/60),L=rim>.5?-(rpm>0?1:-1)/(2.1+s/rim):0,d=A*.53*s,l=A*L*s;a[0]=-d*v[0]-l*v[0]*v[1]/f;a[1]=-9.81-d*v[1]+l*f;a[2]=-d*v[2]-l*v[2]*v[1]/f;}
/* q: place 3, speed 3, spin/1000. Writes n+1 places; b: time, place 3, speed 3 of the first bounce (time<0: none). dir -1 runs it backwards */
void fly(const double*q,int n,double dt,int bounce,double*P,double*V,double*b){const double R=.0335;double p[3]={q[0],q[1],q[2]},v[3]={q[3],q[4],q[5]},rpm=q[6]*1000,a[3],m[3];b[0]=-1;for(int k=0;k<3;k++)P[k]=p[k];
 for(int i=0;i<n;i++){acc(v,rpm,a);for(int k=0;k<3;k++)m[k]=v[k]+a[k]*dt/2;acc(m,rpm,a);for(int k=0;k<3;k++){p[k]+=m[k]*dt;v[k]+=a[k]*dt;}
  if(p[1]<R&&v[1]*dt<0){if(b[0]<0){b[0]=(i+1)*fabs(dt);for(int k=0;k<3;k++){b[1+k]=p[k];b[4+k]=v[k];}}if(bounce){p[1]=R;double keep=.63+(rpm>0?rpm:0)*5e-5;if(keep>.86)keep=.86;v[0]*=keep;v[2]*=keep;v[1]*=-.76;rpm*=.6;}}
  for(int k=0;k<3;k++)P[3*(i+1)+k]=p[k];}
 for(int k=0;k<3;k++)V[k]=v[k];}
