"""How sure is each measured ball? The pictures are shaken by their own error and every flight is fitted again."""
import sys; sys.argv=['x']; from solve2 import *; import json
S=json.load(open('hits.json')); rng=np.random.default_rng(4); B=24; rows=[]
def one(r,shake,start=None):
    i,o=pair(r['t0'],r['kind']=='feed'); i=None if r['kind']=='feed' else i; g=np.array(r['stand']); 
    if i is None or o is None or 'out' not in r or 'q_in' not in r: return None
    ii,oo=i.copy(),o.copy(); si,so=max(r['e_in'],1.2),max(r['e_out'],1.2)
    if shake: ii[:,1:3]+=rng.normal(0,si,ii[:,1:3].shape); oo[:,1:3]+=rng.normal(0,so,oo[:,1:3].shape)
    T=ii[:,0]-ii[0,0]; w=np.sqrt(min(1,14/len(ii))); To=oo[:,0]; h0=(oo[0,0]+ii[-1,0])/2
    def ri(q): PP,_,_=fly(q,T[-1]+.02,False); return np.r_[((N.project(at(PP,T))-ii[:,1:3])/2.2).ravel()*w,(q[6]-.7)/.9]
    def both(y):
        h=y[0]; Pin,_,_=fly(y[8:15],max(h-ii[0,0],.01),False); p0=at(Pin,[h-ii[0,0]])[0]; PP,_,_=fly(np.r_[p0,y[1:5]],max(To[-1]-h,.02)+.02,False)
        return np.concatenate([ri(y[8:15]),((N.project(at(PP,To-h))-oo[:,1:3])/2.6).ravel()*np.sqrt(min(1,8/len(oo))),np.array([(y[4]-1.1)/.8,(np.linalg.norm(y[1:4])-19)/5.5,(h-h0)/.05,max(0,oo[0,0]-.09-h)/.02,max(0,h-oo[0,0])/.01,max(0,.16-p0[1])/.05,max(0,abs(p0[0]-(g[0] if np.isfinite(g[0]) else p0[0]))-2.3)/.3])])
    z=least_squares(both,start,loss='soft_l1',f_scale=2,x_scale=np.r_[.05,4,4,4,1,1,1,1,1,1,1,4,4,4,1],max_nfev=40); y=z.x; Pin,vi,_=fly(y[8:15],max(y[0]-ii[0,0],.01),False); p=Pin[-1]; v=y[1:4]; s=np.linalg.norm(v)
    return np.array([p[0],p[1],p[2],np.linalg.norm(vi)*3.6,s*3.6,np.degrees(np.arcsin(v[1]/s)),np.degrees(np.arctan2(v[0],-v[2]))]),y
for r in S:
    if 'out' not in r or 'q_in' not in r: continue
    y0=np.r_[r['t'],r['out'],0,0,0,r['q_in']]; a=one(r,False,y0)
    if a is None: continue
    V=np.array([one(r,True,a[1])[0] for _ in range(B)]); q=np.percentile(V,[16,84],axis=0); rows.append(dict(t=r['t'],kind=r['kind'],sd=((q[1]-q[0])/2).tolist(),n_in=r['n_in'],n_out=r['n_out'],e_in=r['e_in'],e_out=r['e_out']))
A=np.array([r['sd'] for r in rows]); names=['across m','height m','depth m','in km/h','out km/h','lift deg','direction deg']; print(len(rows),'strokes with the ball seen before and after'); [print('%-14s median %.3f  90th percentile %.3f'%(n,np.median(A[:,j]),np.percentile(A[:,j],90))) for j,n in enumerate(names)]
print('picture error px: in',np.median([r['e_in'] for r in rows]).round(2),'out',np.median([r['e_out'] for r in rows]).round(2)); json.dump(dict(names=names,rows=rows),open('film_error.json','w'))
