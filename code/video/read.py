import sys; sys.path.insert(0,'.'); from cam import *; import json, numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
OFF=208.065
def track(f, cam, dt):
    a=np.load(f); t=a[:,0].astype(float)+dt; xy=a[:,1:67].reshape(-1,33,2).astype(float); vis=a[:,67:100]; W=a[:,100:199].reshape(-1,33,3); T=np.arange(t[0],t[-1],1/30); keep=np.r_[True,np.diff(t)>1e-4]; t,xy,vis,W=t[keep],xy[keep],vis[keep],W[keep]
    I=lambda y: np.stack([np.interp(T,t,y[:,i]) for i in range(y.shape[1])],1); X=I(xy.reshape(len(t),-1)).reshape(-1,33,2); G=I(W.reshape(len(t),-1)).reshape(-1,33,3); V=I(vis)
    _o=np.sort(t); _j=np.clip(np.searchsorted(_o,T),1,len(_o)-1); gap=np.minimum(np.abs(T-_o[_j-1]),np.abs(T-_o[_j]))>.08
    foot=np.stack([cam.ground(X[:,i]) for i in (27,28,31,32,29,30)],1)  # ankles stand 9 cm up, but the lowest point tells where he stands
    low=np.argsort(-X[:,[31,32,29,30],1],1)[:,:2]; pts=np.stack([X[np.arange(len(T)),np.array([31,32,29,30])[low[:,k]]] for k in (0,1)],1).mean(1); g=cam.ground(pts)[:,[0,2]]
    hip=X[:,23:25].mean(1); sho=X[:,11:13].mean(1); size=np.linalg.norm(X[:,27:29].mean(1)-X[:,0],axis=1)
    return dict(T=T,X=X,V=V,W=G,g=median_filter(g,(9,1)),gap=gap,size=median_filter(size,31),hip=hip,sho=sho)
N=Cam(json.load(open('./camN.json')),(576,768)); S=Cam(json.load(open('./camS.json')),(480,424))
me=track('pose/me_207.npy',N,-OFF); opp=track('pose/opp_0.npy',S,0)
def speed(p,j):
    q=p['X'][:,j]-p['hip']; q=gaussian_filter1d(q,1,axis=0); return np.linalg.norm(np.gradient(q,1/30,axis=0),axis=1)/p['size']
if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True,linewidth=200)
    print('me', me['T'][0], me['T'][-1], 'missing %.0f%%'%(100*me['gap'].mean()), 'x', np.percentile(me['g'][:,0],[2,50,98]), 'z', np.percentile(me['g'][:,1],[2,50,98])); print('opp', 'missing %.0f%%'%(100*opp['gap'].mean()), 'x', np.percentile(opp['g'][:,0],[2,50,98]), 'z', np.percentile(opp['g'][:,1],[2,50,98]))
    on=np.load('./onsets.npy'); on=on[(on[:,0]>OFF)&(on[:,0]<OFF+134)]; vm=np.maximum(speed(me,15),speed(me,16)); vh=np.maximum(speed(opp,15),speed(opp,16))
    for t,l,q in on:
        s=t-OFF; f=lambda p,v: v[(p['T']>s-.17)&(p['T']<s+.1)&~p['gap']]; a,b=f(me,vm),f(opp,vh); pa=me['g'][np.argmin(abs(me['T']-s))]; pb=opp['g'][np.argmin(abs(opp['T']-s))]
        print('%6.2f loud %.3f | me %5.1f opp %5.1f | me at %5.1f %5.1f  opp %5.1f %5.1f'%(s,l,a.max() if len(a) else -1,b.max() if len(b) else -1,*pa,*pb))
