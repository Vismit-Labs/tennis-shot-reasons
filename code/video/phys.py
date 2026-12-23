import ctypes, numpy as np
from scipy.optimize import least_squares
L=ctypes.CDLL('./fl.so'); D=ctypes.POINTER(ctypes.c_double); R=.0335; DT=1/240
def fly(q,T,bounce=True,back=False):
    n=max(1,int(np.ceil(T/DT))); q=np.asarray(q,float).copy(); P=np.empty((n+1)*3); V=np.empty(3); b=np.empty(7)
    L.fly(q.ctypes.data_as(D),n,ctypes.c_double(-DT if back else DT),int(bounce),P.ctypes.data_as(D),V.ctypes.data_as(D),b.ctypes.data_as(D)); return P.reshape(-1,3),V,(None if b[0]<0 else (b[0],b[1:4].copy(),b[4:7].copy()))
def at(P,t): x=np.clip(np.asarray(t)/DT,0,len(P)-1-1e-9); i=x.astype(int); f=(x-i)[:,None]; return P[i]*(1-f)+P[np.minimum(i+1,len(P)-1)]*f
def arc(tr,cam,seeds,rpm=1.0,px=2.0,maxn=80):
    """a flight without a bounce fitted to its places in the picture; its start is the first of them"""
    T=tr[:,0]-tr[0,0]; U=tr[:,1:3]; best=None
    def res(q): P,_,_=fly(q,T[-1]+.02,False); return np.r_[(cam.project(at(P,T))-U).ravel()/px,(q[6]-rpm)/1.5]
    for s in seeds:
        z=least_squares(res,s,loss='soft_l1',f_scale=2,x_scale=[1,1,1,5,5,5,1],max_nfev=maxn); e=np.sqrt(np.mean(res(z.x)[:-1]**2))*px
        if best is None or e<best[1]: best=(z.x,e)
    return best
