"""His own strokes from the long video: which swing is what, when he hits, and his joints in the court's directions."""
from whole import *; import json
F=[98.3,105.15,503.3,111.7,118.8,126.3,142.3,149.8,193.9,210.7,262.9,266.4,279.4,282.6,286.3,300.4,314.5,324.4,327.8,350.8,353.9,396.0,405.0,408.3,434.6,485.2,499.6,508.3,529.1,532.5,536.2,542.9,581.3,589.5,596.5,607.1,615.0,626.5,629.3,633.4,655.2,257.2,611.2]
B=[94.15,101.45,308.05,331.25,414.45,129.9,139.0,145.8,154.9,158.7,304.4,321.4,335.1,358.0,422.6,481.6,493.4,511.8,585.1,592.8,621.5,645.3]
FEED=[197.9,206.8,259.8,344.7,347.6,362.0,398.8,401.5,411.5,419.5,487.6,490.2,496.3,539.1,552.9,618.4,639.2,641.7]
WIDE=[115.05,474.2,317.8]   # forehands hit outside the picture
def near(t,win=.35):
    w=np.where(abs(me['T']-t)<win)[0]; s=np.where(me['gap'][w],0,vm[w]); return me['T'][w[np.argmax(s)]]
def hit(t):
    """the moment of the hit: the sound (less the way it has to travel), else just after the fastest arm"""
    p=near(t); d=on[:,0]-p; k=np.where((d>-.12)&(d<.2))[0]
    if len(k): i=k[np.argmin(abs(d[k]-.03))]; g=me['g'][np.argmin(abs(me['T']-p))]; return on[i,0]-np.hypot(g[0]-8.3,g[1]-2.66)/343, True
    return p+.0, False
from cam import rot
RT=rot(N.p[5:8])       # rows: right, down, ahead of the camera in the court's directions
def joints(t0,t1,dt=.01):
    T=np.arange(t0,t1+1e-6,dt); i=np.where((me['T']>t0-.2)&(me['T']<t1+.2))[0]; W=me['W'][i]@RT; W=W.reshape(len(i),-1); return np.stack([np.interp(T,me['T'][i],W[:,k]) for k in range(99)],1).reshape(-1,33,3), np.interp(T,me['T'][i],me['gap'][i].astype(float))
if __name__=='__main__':
    for n,L in (('F',F),('B',B),('feed',FEED)):
        H=[hit(t) for t in L]; print(n,len(L),'with sound',sum(h[1] for h in H),[round(h[0]-near(t),3) for h,t in zip(H,L)])
