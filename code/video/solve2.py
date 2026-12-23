"""Joint fit of every hit: the ball coming in (through its bounce), the hit, and the first moments of its way out."""
from pieces import *; import pickle; from phys import fly,at; from scipy.optimize import least_squares
P=pickle.load(open('pieces.pkl','rb')) if __name__!='__main__' else pieces()
A2=lambda p:(p[-1,1]-p[0,1])/(p[-1,0]-p[0,0]+1e-6)   # speed across the picture: + is toward the net
def stand(t): k=(abs(me['T']-t)<.12)&~me['gap']; return np.median(me['g'][k],0) if k.any() else np.array([np.nan,np.nan])
def pair(t0,feed=False,win=.38):
    outs=[p for p in P if abs(p[0,0]-t0-.03)<win and A2(p)>90 and len(p)>=3]; ins=[p for p in P if -win-.1<p[-1,0]-t0<win and p[0,0]<t0+.1 and A2(p)<-25 and len(p)>=4]; best=None
    for o in outs:
        for i in ins:
            gap=o[0,0]-i[-1,0]; 
            if not -.03<=gap<.24: continue
            n=min(4,len(i)); u=np.array([np.polyval(np.polyfit(i[-n:,0],i[-n:,k],1),o[0,0]-.01) for k in (1,2)]); d=np.hypot(*(u-o[0,1:3])); s=d+gap*160+abs((o[0,0]+i[-1,0])/2-t0)*60-min(len(i),14)*2-min(len(o),8)*3
            if best is None or s<best[0]: best=(s,i,o)
    if best: return best[1],best[2]
    if feed and outs: return None,min(outs,key=lambda o:abs(o[0,0]-t0-.03))
    if ins: return max(ins,key=lambda i:len(i)-30*abs(i[-1,0]-t0)),None
    return None,(min(outs,key=lambda o:abs(o[0,0]-t0-.03)) if outs else None)
def before(i):
    """the piece before the bounce that belongs to a piece after it"""
    c=[p for p in P if -.03<=i[0,0]-p[-1,0]<.14 and len(p)>=2 and p[-1,2]>p[0,2] and np.hypot(*(p[-1,1:3]-i[0,1:3]))<60 and p is not i]; return max(c,key=len) if c else None
def solve(t0,kind):
    i,o=pair(t0,kind=='feed'); g=stand(t0); R={'t0':t0,'kind':kind,'stand':g.tolist()}
    if kind=='feed': i=None
    if i is None and o is None: return R
    pre=before(i) if i is not None else None
    if i is not None and i[0,2]<i[-1,2] and i[0,2]<np.min(i[:,2])+4 and pre is None: pass
    def path_in(q,T): return fly(q,T,False)
    # ---- the way in, after the bounce
    qi=None
    if i is not None:
        a=i; T=a[:,0]-a[0,0]; w=np.sqrt(np.minimum(1,14/len(a))); 
        def ri(q): PP,_,_=fly(q,T[-1]+.02,False); return np.r_[((N.project(at(PP,T))-a[:,1:3])/2.2).ravel()*w,(q[6]-.7)/.9]
        best=None
        for x0 in (-2.5,0,2):
            for z0 in (4,7,10):
                for v in ([-.5,3,11],[.5,1,8]):
                    z=least_squares(ri,np.r_[x0,.6,z0,v,.7],loss='soft_l1',f_scale=2,x_scale=[1,1,1,4,4,4,1],max_nfev=50)
                    if best is None or z.cost<best.cost: best=z
        qi=best.x; e=np.sqrt(np.mean(ri(qi)[:-1]**2))*2.2/w; R.update(e_in=float(e),n_in=len(a),first=float(a[0,0]))
    # ---- the hit and the way out, together
    if o is not None:
        To=o[:,0]; h0=(o[0,0]+(i[-1,0] if i is not None else o[0,0]-.04))/2 if i is not None else o[0,0]-.02
        side={'F':1.25,'W':1.25,'feed':1.2,'B':-1.0}[kind]; guess=np.array([g[0]+side if np.isfinite(g[0]) else 1.0,.95,(g[1] if np.isfinite(g[1]) else 13)-.9])
        def both(y):
            h=y[0]; 
            if qi is not None: Pin,_,_=fly(y[8:15],max(h-i[0,0],.01),False); p0=at(Pin,[h-i[0,0]])[0]; r=[ri(y[8:15])]
            else: p0=y[8:11]; r=[(p0-guess)/[.35,.3,.4]]
            PP,_,_=fly(np.r_[p0,y[1:5]],max(To[-1]-h,.02)+.02,False); r+=[((N.project(at(PP,To-h))-o[:,1:3])/2.6).ravel()*np.sqrt(min(1,8/len(o)))]
            r+=[np.array([(y[4]-1.1)/.8,(np.linalg.norm(y[1:4])-19)/5.5,(h-h0)/.05,max(0,o[0,0]-.09-h)/.02,max(0,h-o[0,0])/.01,max(0,.16-p0[1])/.05,max(0,abs(p0[0]-(g[0] if np.isfinite(g[0]) else p0[0]))-2.3)/.3])]; return np.concatenate(r)
        best=None
        for vx in (-4,0,4):
            for vy in (3,6):
                y0=np.r_[h0,vx,vy,-18,1.1,(0,0,0),(qi if qi is not None else guess)]
                z=least_squares(both,y0,loss='soft_l1',f_scale=2,x_scale=np.r_[.05,4,4,4,1,1,1,1,np.r_[1,1,1,4,4,4,1] if qi is not None else [1,1,1]],max_nfev=80)
                if best is None or z.cost<best.cost: best=z
        y=best.x; h=y[0]; 
        if qi is not None: qi=y[8:15]; Pin,vi,_=fly(qi,max(h-i[0,0],.01),False); p0=Pin[-1]
        else: p0=y[8:11]
        PP,_,_=fly(np.r_[p0,y[1:5]],max(To[-1]-h,.02)+.02,False); eo=np.sqrt(np.mean((N.project(at(PP,To-h))-o[:,1:3])**2)); R.update(t=float(h),hit=p0.tolist(),out=y[1:5].tolist(),e_out=float(eo),n_out=len(o),last=float(o[-1,0]))
    else:
        h=i[-1,0]+.03; Pin,vi,_=fly(qi,h-i[0,0],False); R.update(t=float(h),hit=Pin[-1].tolist())
    if qi is not None:
        _,vi,_=fly(qi,max(R['t']-i[0,0],.01),False); _,_,b=fly(qi,1.4,False,True); R.update(q_in=qi.tolist(),v_in=vi.tolist(),came=float(np.linalg.norm(vi)*3.6),bounce=None if b is None else [float(i[0,0]-b[0]),*b[1].tolist()],pre=None if pre is None else [float(pre[0,0]),float(pre[-1,0]),len(pre)])
    return R
if __name__=='__main__':
    pickle.dump(P,open('pieces.pkl','wb')); S=[]
    for k,L in (('F',F),('B',B),('W',WIDE),('feed',FEED)): S+=[solve(t,k) for t in L]
    S.sort(key=lambda r:r.get('t',r['t0'])); json.dump(S,open('hits.json','w'))
    print(len(S),'strokes; in and out',sum('q_in' in r and 'out' in r for r in S),'only in',sum('q_in' in r and 'out' not in r for r in S),'only out',sum('q_in' not in r and 'out' in r for r in S))
    for r in S:
        if 't' not in r: print(r['kind'],r['t0'],'nothing'); continue
        s='%-4s %7.2f (%+.2f)'%(r['kind'],r['t'],r['t']-r['t0']); s+=' stand %4.1f %4.1f'%tuple(r['stand'])+' hit %5.2f %4.2f %5.2f'%tuple(r['hit'])
        if 'q_in' in r: s+=' | in %2.0f km/h e%.1f n%d'%(r['came'],r['e_in'],r['n_in'])+(' bounce -%.2f at %4.1f %4.1f'%(r['t']-r['bounce'][0],r['bounce'][1],r['bounce'][3]) if r['bounce'] else '')+(' pre%d'%r['pre'][2] if r['pre'] else '')
        if 'out' in r: v=np.array(r['out'][:3]); PP,_,b=fly(np.r_[r['hit'],r['out']],2.6); s+=' | out %3.0f km/h up %2.0f° dir %3.0f° e%.1f n%d'%(np.linalg.norm(v)*3.6,np.degrees(np.arcsin(v[1]/np.linalg.norm(v))),np.degrees(np.arctan2(v[0],-v[2])),r['e_out'],r['n_out'])+(' lands %.1f %.1f'%(b[1][0],b[1][2]) if b else '')
        print(s)
