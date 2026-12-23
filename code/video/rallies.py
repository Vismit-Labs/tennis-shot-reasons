"""Puts whole rallies together: his hits and the incoming balls are measured; the other end follows from the flights that join them."""
from mine import *; from phys import fly,at; import json, pickle; from flights import TS; from read import S as CS, opp
OFFS=208.065; HITS=json.load(open('hits.json')); P=pickle.load(open('pieces.pkl','rb')); ONS=np.load('onsets.npy'); R=.0335
# loose sounds, softer than those kept so far
def soft():
    import wave; w=wave.open('a.wav'); fs=w.getframerate(); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768; x=x.reshape(-1,w.getnchannels()).mean(1)
    from scipy.signal import butter,sosfilt; y=sosfilt(butter(4,[900,6000],'bp',fs=fs,output='sos'),x); n=int(fs*.004); e=np.sqrt(np.convolve(y**2,np.ones(n)/n,'same'))[::n//2]; t=np.arange(len(e))*(n//2)/fs
    from scipy.ndimage import minimum_filter1d,median_filter; bg=median_filter(e,601); rise=np.r_[0,0,0,e[3:]/(np.maximum(e[:-3],bg[3:]*.6)+1e-5)]; k=np.where((rise>2.2)&(e>bg*2.6))[0]; out=[]
    for i in k:
        q=e[i:i+8].max()/(bg[i]+1e-6)
        if out and t[i]-out[-1][0]<.06: out[-1][1]=max(out[-1][1],q)
        else: out.append([t[i],q])
    return np.array(out)
SND=soft()
EYE=N.p[2:5]; SB,SG=1.069,.936      # see scale.py
def nearer(p): q=EYE+(np.array(p,float)-EYE)*SB; q[1]=max(q[1],R); return q
def onground(g): g=np.array(g,float); return EYE[[0,2]]+(g-EYE[[0,2]])*SG
def his(k):
    """hits put in order, with sensible places for those only partly seen"""
    r=HITS[k]; g=onground(r['stand']); kind=r['kind']; t=r.get('t',None)
    ok='hit' in r and -6<r['hit'][0]<6 and 6<r['hit'][2]<18.5 and .02<r['hit'][1]<2.6
    if kind=='feed':
        h,_=hit(r['t0']); o=[p for p in P if abs(p[0,0]-h-.03)<.2 and p[-1,1]>p[0,1]+20 and len(p)>=3]; o=min(o,key=lambda p:abs(p[0,0]-h-.03)) if o else None
        g=g if np.isfinite(g[0]) and g[1]<16 else np.array([.1,11.8]); return dict(kind=kind,t=float(h if o is None else min(h,o[0,0]-.012)),p=np.array([g[0]+1.0,1.0,g[1]-.55]),o=o,g=g,r=r,ok=True,inn=False)
    if t is None or not ok:
        h,_=hit(r['t0']); return dict(kind=kind,t=float(h),p=None,o=None,g=g,r=r,ok=False,inn=False)
    o=None
    if 'out' in r and r['e_out']<9: o=[p for p in P if abs(p[-1,0]-r['last'])<1e-6]; o=o[0] if o else None
    return dict(kind=kind,t=t,p=nearer(r['hit']),o=o,g=g,r=r,ok=True,inn='q_in' in r and r['e_in']<5)
def aim(p,T,rpm,q,seed,n=9):
    """the speed that takes a ball from p, over one bounce, to q in T seconds"""
    v=np.array(seed,float); 
    for _ in range(n):
        f=lambda v: (lambda z:(z[0][-1],z[2]))(fly(np.r_[p,v,rpm],T)); a,b=f(v); e=q-a
        if np.linalg.norm(e)<.004: break
        J=np.empty((3,3))
        for k in range(3): w=v.copy(); w[k]+=.15; J[:,k]=(f(w)[0]-a)/.15
        try: s=np.linalg.solve(J,e)
        except np.linalg.LinAlgError: return None
        v=v+np.clip(s,-4,4)
    a,b=f(v); return (v,b) if np.linalg.norm(q-a)<.03 and b is not None else None
def net_at(x): return .914+.156*min(1,abs(x)/6.4)
def clears(p,v,rpm):
    Q,_,_=fly(np.r_[p,v,rpm],1.6,True); k=np.argmin(abs(Q[:,2])); return Q[k,1]-net_at(Q[k,0]),Q[k]
def back(b_t,b_p,vp,rpm,e,T):
    """the way of the other player's ball before its bounce, backwards from it"""
    keep=min(.86,.63+max(0,rpm)*.05); v=np.array([vp[0]/keep,-vp[1]/e,vp[2]/keep]); Q,V,_=fly(np.r_[b_p,v,rpm],T,False,True); return Q,V,v
def incoming(h):
    r=h['r']; q=np.array(r['q_in']); b=r['bounce']; 
    if b is None: return None
    _,v,_=fly(q,max(r['first']-b[0],1e-3),False,True); pb=nearer(b[1:]); pb[1]=R; return b[0],pb,v*SB   # time, place and speed just after the bounce
def dots(o,p,v,rpm,t): Q,_,_=fly(np.r_[p,v,rpm],max(o[-1,0]-t,.02)+.02); return (N.project(at(Q,o[:,0]-t))-o[:,1:3])
def far(t0,t1):
    a,b=t0-OFFS,t1-OFFS; return [p for p in TS if p[0,0]>a-.02 and p[-1,0]<b+.05 and len(p)>=5] if a>0 and b<134.5 else []
KNOWN=np.array([37.8,53.3,56.5,70.0,73.0,76.4,112.1,114.8,118.1,121.4,125.3])+OFFS
def exchange(a,b):
    inc=incoming(b); best=None
    if inc is None: return None
    tb,pb,vb=inc; T1=b['t']-tb; TT=far(a['t']+.35,tb+.05)
    for e in (.76,):
        for rh in (.0,.5,1.0,1.6,2.3):
            Q,V,vm=back(tb,pb,vb,rh,e,1.9); n=len(Q)
            for th in np.arange(max(a['t']+.75,tb-1.6),tb-.3,.012):
                k=int(round((tb-th)*240)); 
                if k>=n: continue
                ph=Q[k]
                if not (-17<ph[2]<-6.5 and .12<ph[1]<2.5): continue
                c=((ph[2]+12.4)/1.5)**2+((ph[1]-.95)/.4)**2+((rh-.9)/.7)**2+(ph[0]/3.5)**2
                d=np.hypot(ph[0]-8.3,ph[2]-2.66)/343; s=SND[(abs(SND[:,0]-th-d)<.05)]; c+= -min(2.5,s[:,1].max()/3)+((s[np.argmax(s[:,1]),0]-th-d)/.025)**2 if len(s) else 2.
                kn=KNOWN[(KNOWN>a['t']+.5)&(KNOWN<b['t']-.5)]
                if len(kn): c+=min(30,((th-kn[0]+.02)/.07)**2)
                if c>18 or (best and c>best[0]+6): continue
                for ri in (.6,1.3,2.0):
                    T=th-a['t']; vz=(ph[2]-a['p'][2])/T*1.25; z=aim(a['p'],T,ri,ph,[ (ph[0]-a['p'][0])/T*1.2,4.5,vz])
                    if z is None: continue
                    v,bb=z; cl,_=clears(a['p'],v,ri); lx,lz=bb[1][0],bb[1][2]; f=c+((ri-1.3)/.6)**2+((np.linalg.norm(v)*3.6-76)/14)**2+(max(0,abs(lx)-4.3)/.35)**2+(max(0,-lz-12.0)/.4)**2+(max(0,lz+2.5)/.5)**2+(max(0,.08-cl)/.05)**2
                    if a['o'] is not None: u=dots(a['o'],a['p'],v,ri,a['t']); f+=min(40,np.sum(np.minimum((u/5.)**2,9))*min(1,8/len(u)))
                    for p in TT:
                        ts=p[:,0]+OFFS; m=ts<th; 
                        for mm,st in ((m,(a['p'],v,ri,a['t'])),(~m,None)):
                            if mm.sum()<4: continue
                            if st: W_,_,_=fly(np.r_[st[0],st[1],st[2]],max(ts[mm].max()-st[3],.02)+.02); X=at(W_,ts[mm]-st[3])
                            else: X=np.array([Q[min(n-1,max(0,int(round((tb-x)*240))))] for x in ts[mm]])
                            u=CS.project(X)-p[mm,1:3]; f+=np.sum(np.minimum((u/7.)**2,6))*min(1,6/mm.sum())*.8-3.0
                    if best is None or f<best[0]: best=(f,th,ph,v,ri,rh,bb,cl,len(s)>0,len(TT),(Q[max(0,k-1)]-Q[k])*240)
    if best is None: return None
    f,th,ph,v,ri,rh,bb,cl,snd,nt,vs=best; w=aim(ph,b['t']-th,rh,b['p'],vs); return dict(cost=float(f),th=float(th),ph=ph,v=v,ri=ri,land=bb,clear=cl,sound=snd,far=nt,vh=None if w is None else w[0],bh=None if w is None else w[1],rh=rh)
if __name__=='__main__':
    H=[his(k) for k in range(len(HITS))]; H.sort(key=lambda h:h['t']); G=[]
    for h in H:
        if G and h['kind']!='feed' and h['t']-G[-1][-1]['t']<5.0 and h['t']-G[-1][-1]['t']>1.6: G[-1].append(h)
        else: G.append([h])
    print(len(SND),'soft sounds',len(G),'rallies',[len(g) for g in G]); OUT=[]
    for g in G:
        row=[]
        for a,b in zip(g,g[1:]):
            x=exchange(a,b) if a['ok'] and b['ok'] and b['inn'] else None; row.append(x)
        OUT.append((g,row)); print(' | '.join('%s %.1f%s'%(h['kind'],h['t'],'' if h['ok'] else '?') for h in g))
        for (a,b),x in zip(zip(g,g[1:]),row):
            if x is None: print('      -'); continue
            print('      cost %5.1f the other player hits at %.2f%s from (%.1f %.2f %.1f) | his ball %.0f km/h spin %.1f over the net by %.2f lands %.1f %.1f | the other %s | far dots %d'%(x['cost'],x['th'],' (heard)' if x['sound'] else '',*x['ph'],np.linalg.norm(x['v'])*3.6,x['ri'],x['clear'],x['land'][1][0],x['land'][1][2],'-' if x['vh'] is None else '%.0f km/h lands %.1f %.1f'%(np.linalg.norm(x['vh'])*3.6,x['bh'][1][0],x['bh'][1][2]),x['far']))
    pickle.dump(OUT,open('rallies.pkl','wb'))
