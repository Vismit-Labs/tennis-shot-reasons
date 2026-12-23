import numpy as np
def link(z, gate=42, fps=30.0):
    """smooth pieces of the ball's way through the picture"""
    F={}; 
    for r in z: F.setdefault(int(round(r[0]*fps)),[]).append(r)
    live,done=[],[]
    for f in range(min(F),max(F)+4):
        c=[r for r in F.get(f,[])]; used=set()
        live.sort(key=lambda k:-len(k['p']))
        for k in live:
            p=k['p']; g=f-k['f']; q=np.array([[r[1],r[2]] for r in p[-4:]]); fr=np.array(k['fr'][-4:],float)
            if len(p)>=3: A=np.polyfit(fr-f,q,1 if len(p)<4 else 1); pred=A[-1]
            elif len(p)==2: pred=q[-1]+(q[-1]-q[-2])/(fr[-1]-fr[-2])*g
            else: pred=q[-1]
            best=None
            for i,r in enumerate(c):
                if i in used: continue
                d=np.hypot(r[1]-pred[0],r[2]-pred[1])+abs(np.log((r[3]+4)/(p[-1][3]+4)))*4
                lim=gate*(1.5 if len(p)<3 else .75)*g
                if d<lim and (best is None or d<best[0]): best=(d,i)
            if best: used.add(best[1]); k['p'].append(c[best[1]]); k['f']=f; k['fr'].append(f)
        for i,r in enumerate(c):
            if i not in used and r[3]>=5: live.append(dict(p=[r],f=f,fr=[f]))
        done+= [k for k in live if f-k['f']>=3]; live=[k for k in live if f-k['f']<3]
    out=[]
    for k in done+live:
        p=np.array(k['p']); 
        if len(p)<4: continue
        span=np.hypot(np.ptp(p[:,1]),np.ptp(p[:,2])); v=span/((p[-1,0]-p[0,0])+.02)
        if span>38 and v>120 and np.median(p[:,3])>=6: out.append(p)
    return sorted(out,key=lambda p:p[0,0])
if __name__=='__main__':
    for n in ('N','S'):
        T=link(np.load(f'ball{n}.npy')); print(n,len(T)); 
        for p in T: print('  %6.2f-%6.2f n%2d x %3.0f>%3.0f y %3.0f>%3.0f>%3.0f size %3.0f'%(p[0,0],p[-1,0],len(p),p[0,1],p[-1,1],p[0,2],p[len(p)//2,2],p[-1,2],np.median(p[:,3])))
