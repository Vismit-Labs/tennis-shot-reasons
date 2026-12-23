import cv2, numpy as np, glob, sys
def cands(V, t0, t1, cut, bg, off, top):
    c=cv2.VideoCapture(V); c.set(cv2.CAP_PROP_POS_MSEC,max(0,t0-off-1)*1000); out=[]; prev=None; bgi=bg.astype(np.int16); hs=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV)
    while True:
        t=c.get(cv2.CAP_PROP_POS_MSEC)/1000+off; ok,im=c.read()
        if not ok or t>t1: break
        im=cut(im)
        if t<t0 or prev is None: prev=im; continue
        h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); d=np.abs(im.astype(np.int16)-bgi).max(2); e=np.abs(im.astype(np.int16)-prev.astype(np.int16)).max(2); prev=im
        m=((h[...,0]>=22)&(h[...,0]<=48)&(h[...,1]>70)&(h[...,2]>95)&(d>26)&(e>12)).astype(np.uint8); m[:top]=0
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,l,s,ce=cv2.connectedComponentsWithStats(m)
        for i in range(1,n):
            if 3<=s[i,4]<=260 and s[i,2]<46 and s[i,3]<46: out.append((t,ce[i][0],ce[i][1],s[i,4],s[i,2],s[i,3],float(h[...,1][l==i].mean()),float(d[l==i].mean())))
    return np.array(out)
if __name__=='__main__':
    mN=cv2.imread('m209.png'); mS=cv2.imread('med1.png')[:424]; V0='video/part_1.mp4'; V1=glob.glob('video/part_2.mp4')[0]
    a=cands(V0,0,134.5,lambda i:i,mN,-208.065,60); np.save('ballN.npy',a); b=cands(V1,0,134.2,lambda i:i[:424],mS,0,0); np.save('ballS.npy',b); print(a.shape,b.shape)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f,ax=plt.subplots(4,1,figsize=(26,15))
    for r,(t0,t1) in enumerate([(111,121),(120,130)]):
        for q,(z,H) in enumerate([(a,768),(b,424)]):
            k=(z[:,0]>t0)&(z[:,0]<t1); A=ax[r*2+q]; A.scatter(z[k,0],z[k,2],s=z[k,3]*1.2,c=z[k,1],cmap='turbo'); A.set_ylim(H,0); A.set_xlim(t0,t1); A.set_title(('his half' if q==0 else 'other half')+' height in picture over time, colour = across'); A.grid(alpha=.4); A.set_xticks(np.arange(t0,t1+.1,.5))
    plt.tight_layout(); plt.savefig('/tmp/ball.png',dpi=62)
