import sys; sys.path.insert(0,'.'); from read import N,S,me,opp,speed; from arcs import link; import numpy as np, json
from scipy.optimize import least_squares
R=.0335; AIR=.5*1.2*np.pi*R*R/.0577; G=9.81
def acc(v,rpm):
    sp=np.linalg.norm(v)+1e-6; fl=np.hypot(v[0],v[2])+1e-6; rim=abs(rpm*2*np.pi*R/60); lift=-np.sign(rpm)/(2.1+sp/rim) if rim>.5 else 0; d=AIR*.53*sp; l=AIR*lift*sp; up=np.array([-v[0]*v[1]/fl,fl,-v[2]*v[1]/fl]); return np.array([0,-G,0])-d*v+l*up
def fly(p,v,rpm,T,bounce=True,dt=1/240):
    p=np.array(p,float); v=np.array(v,float); P=[p.copy()]; b=None; n=int(np.ceil(T/dt))
    for i in range(n):
        m=v+acc(v,rpm)*dt/2; a=acc(m,rpm); p=p+m*dt; v=v+a*dt
        if p[1]<R and v[1]<0 and bounce:
            p[1]=R; 
            if b is None: b=((i+1)*dt,p.copy(),v.copy())
            keep=min(.86,.63+max(0,rpm)*5e-5); v=np.array([v[0]*keep,-v[1]*.76,v[2]*keep]); rpm=rpm*.6
        P.append(p.copy())
    return np.array(P),v,b
def at(P,t,dt=1/240): x=np.clip(np.asarray(t)/dt,0,len(P)-1); i=np.minimum(x.astype(int),len(P)-2); f=(x-i)[:,None]; return P[i]*(1-f)+P[i+1]*f
TN=link(np.load('./ballN.npy')); TS=[p for p in link(np.load('./ballS.npy')) if np.median(p[:,3])>=13 and np.hypot(np.ptp(p[:,1]),np.ptp(p[:,2]))>45]
def ground_at(who,t): i=np.argmin(abs(who['T']-t)); w=slice(max(0,i-3),i+4); return np.median(who['g'][w],0)
def fit_free(tr,cam,t0,seed,near=None,sig=None,rpm=0.0):
    """a flight without a bounce, from the ball's places in the picture. Starts at t0"""
    T=tr[:,0]-t0; U=tr[:,1:3]
    def res(q):
        P,_,_=fly(q[:3],q[3:6],q[6]*1000,max(T.max(),.02)+.01,False); r=(cam.project(at(P,T))-U).ravel()/2.0; r=np.r_[r,(q[6]-rpm)/1.5]
        if near is not None: r=np.r_[r,(q[:3]-near)/sig]
        return r
    s=least_squares(res,seed,loss='soft_l1',f_scale=2,x_scale=[1,1,1,5,5,5,1]); return s.x,np.sqrt(np.mean(res(s.x)[:2*len(T)]**2))*2
if __name__=='__main__':
    np.set_printoptions(precision=1,suppress=True,linewidth=200)
    for h in [2.62,49.08,54.85,58.33,71.33,74.41,78.23,92.30,99.98,106.45,113.36,116.33,119.70,123.18,126.97]:
        g=ground_at(me,h); inn=[p for p in TN if p[-1,0]<h+.09 and p[-1,0]>h-.25 and len(p)>8]; out=[p for p in TN if p[0,0]>h-.06 and p[0,0]<h+.2 and p[-1,1]>p[0,1]]; print('hit %.2f he stands at %s'%(h,g), 'in',[len(p) for p in inn],'out',[len(p) for p in out], end=' ')
        if inn:
            p=inn[-1]; best=None
            for sx in (-2,0,2):
                t0=p[0,0]; q,e=fit_free(p,N,t0,np.r_[g[0]+sx*.5,.5,g[1]-5,sx,4,12,1],near=None,rpm=1.0)
                if best is None or e<best[1]: best=(q,e,t0)
            q,e,t0=best; P,v,_=fly(q[:3],q[3:6],q[6]*1000,h-t0,False); print('| in: rms %.1f px from'%e,q[:3],'v',q[3:6],'%.0f km/h'%(np.linalg.norm(q[3:6])*3.6),'at the hit',P[-1],end=' ')
        print()
        for p in TS:
            if h+.25<p[0,0]<h+2.3: print('      S %.2f-%.2f n%d x %.0f>%.0f y %.0f>%.0f>%.0f size %.0f'%(p[0,0],p[-1,0],len(p),p[0,1],p[-1,1],p[0,2],p[len(p)//2,2],p[-1,2],np.median(p[:,3])))
