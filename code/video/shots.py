"""Every rally shot of the long video: the ball on its way to him, where he meets it, and the first moments of its way back."""
from mine import *; from phys import fly,at,arc; from scipy.optimize import least_squares
def split(p):
    k=int(np.argmax(p[:,2])); return [p[:k+1],p[k:]] if 3<k<len(p)-4 else [p]
def fits(p,sg):
    q,e=arc(p,N,[np.r_[x0,1.0,z0,v,1.0] for x0 in (-2,1) for z0 in (5,9,13) for v in ([-1,2,sg*14],[1,3,sg*9])],px=2.0,maxn=60); return q,e
def shot(t):
    h,snd=hit(t); g=me['g'][(abs(me['T']-h)<.12)&~me['gap']]; g=np.median(g,0) if len(g) else np.array([np.nan]*2); o=dict(t=float(h),sound=bool(snd),stand=g.tolist())
    inn=[p for p in TN if h-.6<p[-1,0]<h+.07 and p[0,0]<h-.12 and len(p)>5]; best=None
    for p in inn[-3:]:
        p=p[p[:,0]<h-.012]
        for a in split(p):
            if len(a)<5 or a[-1,0]<h-.45: continue
            q,e=fits(a,1); 
            if e>4 or q[5]<0: continue
            P,v,_=fly(q,h-a[0,0],False); c=P[-1]; d=np.hypot(c[0]-g[0],c[2]-g[1]) if np.isfinite(g[0]) else 0; _,_,b=fly(q,1.3,False,True)
            s=e+2*max(0,d-1.6)+(3 if c[1]<.05 or c[1]>3.2 else 0)-.12*len(a)
            if best is None or s<best[0]: best=(s,q,e,c,v,b,a)
    if best and best[0]<6:
        _,q,e,c,v,b,a=best; o.update(err=float(e),n=len(a),meet=c.tolist(),came=(np.linalg.norm(v)*3.6),drop=None if b is None else [float(a[0,0]-b[0]),*b[1].tolist()],vin=v.tolist())
    out=[p for p in TN if h-.03<p[0,0]<h+.25 and len(p)>3]
    if out: p=out[0]; o['away']=[p[0,0]-h,p[-1,0]-h,len(p),p[0,1],p[0,2],p[-1,1],p[-1,2]]
    return o
if __name__=='__main__':
    A=[]
    for k,L in (('F',F),('B',B),('W',WIDE)):
        for t in L: o=shot(t); o['kind']=k; A.append(o)
    A.sort(key=lambda o:o['t']); json.dump(A,open('shots.json','w')); ok=[o for o in A if 'meet' in o]; print(len(A),'shots, ball measured for',len(ok))
    for o in A: print(o['kind'],'%6.2f'%o['t'],'snd' if o['sound'] else '   ','stand %5.1f %5.1f'%tuple(o['stand']),('meets %5.2f %4.2f %5.2f | came %3.0f km/h err %.1f n%d'%(*o['meet'],o['came'],o['err'],o['n'])+(' bounce %.2f s before at %4.1f %4.1f'%(o['t']-o['drop'][0],o['drop'][1],o['drop'][3]) if o['drop'] else ' no bounce')) if 'meet' in o else '-', '| away %d dots'%o['away'][2] if 'away' in o else '')
