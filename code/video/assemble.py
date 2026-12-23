"""Whole rallies from the video, ready for the replay. Everything in seconds and metres; x to his right, y up, z from the net to his side."""
from rallies import *; import rallies as rr
KEEP,EV=.585,.92; SHIFT=-.5   # how the ball leaves this ground, and how far the way back drifts sideways: from the clip that shows both ends
H=[his(k) for k in range(len(HITS))]; H.sort(key=lambda h:h['t']); sidef=lambda k:-1 if k=='B' else 1
def seg(p,q,T,rpm,seed=None,n=12):
    """from p straight to q in T seconds, no bounce"""
    v=np.array(seed if seed is not None else [(q[0]-p[0])/T,(q[1]-p[1])/T+4.9*T,(q[2]-p[2])/T*1.12],float); f=lambda v: fly(np.r_[p,v,rpm],T,False)[0][-1]
    n_=int(np.ceil(T*240)); g=lambda v: at(fly(np.r_[p,v,rpm],T+.01,False)[0],[T])[0]
    for _ in range(n):
        a=g(v); e=q-a
        if np.linalg.norm(e)<1e-3: break
        J=np.stack([(g(v+np.eye(3)[k]*.1)-a)/.1 for k in range(3)],1); v=v+np.linalg.solve(J,e)
    return v
def aim2(p,T,rpm,q,seed,n=14):
    g=lambda v:(lambda z:(at(z[0],[T])[0],z[2]))(fly(np.r_[p,v,rpm],T+.02)); v=np.array(seed,float)
    for _ in range(n):
        a,b=g(v); e=q-a
        if np.linalg.norm(e)<2e-3 and b: return v,b
        J=np.stack([(g(v+np.eye(3)[k]*.12)[0]-a)/.12 for k in range(3)],1)
        try: v=v+np.clip(np.linalg.solve(J,e),-3,3)
        except np.linalg.LinAlgError: return None
    a,b=g(v); return (v,b) if b and np.linalg.norm(q-a)<.03 else None
def place(h):
    """where he meets the ball; from the ball, else from where he stands"""
    if h['p'] is not None and h['ok'] and np.hypot(h['p'][0]-h['g'][0],h['p'][2]-h['g'][1])<2.9:
        p=h['p'].copy(); p[1]=np.clip(p[1],.12,2.5); return p,bool(h['inn'])
    g=h['g'] if np.isfinite(h['g'][0]) and abs(h['g'][0])<7 and 8<h['g'][1]<17.5 and h['kind']!='W' else np.array([2.2,12.9]); k=h['kind']; return np.array([g[0]+(1.0 if k!='B' else -.6),1.0,g[1]-.6]),False
def before_hit(b,prev,p1):
    """the other player's hit before his stroke b"""
    inc=incoming(b) if b['inn'] else None; lo=(prev['t']+.95) if prev else b['t']-2.35; best=None
    if inc is not None and .1<b['t']-inc[0]<1.6 and -7<inc[1][0]<7 and 1<inc[1][2]<15:
        tb,pb,vb=inc; kn=rr.KNOWN[(rr.KNOWN>lo-.3)&(rr.KNOWN<b['t']-.5)]
        for rh in (.3,1.0,1.7):
            v=np.array([vb[0]/KEEP,-vb[1]/EV,vb[2]/KEEP]); Q,_,_=fly(np.r_[pb,v,rh],2.2,False,True)
            for th in np.arange(lo,tb-.35,.01):
                q=Q[min(len(Q)-1,int(round((tb-th)*240)))]; 
                if not (-18<q[2]<-6): continue
                c=((q[2]+12.7)/1.1)**2+((q[1]-.9)/.45)**2+((rh-1)/.8)**2
                if len(kn): c+=((th-kn[0])/.03)**2
                s=SND[abs(SND[:,0]-th-.052)<.045]; c-=min(2.,s[:,1].max()/4) if len(s) else 0
                if prev is not None:
                    T=th-prev['t']; c+=((T-1.55)/.22)**2*.6
                if best is None or c<best[0]: best=(c,th,q,rh)
        if best:
            c,th,q,rh=best; ph=np.array([np.clip(.55*(q[0]+SHIFT)+.45*(-.3),-4.6,4.6),np.clip(q[1],.45,1.5),np.clip(q[2],-15.2,-10.6)]); return dict(t=float(th),p=ph,rpm=rh,tb=float(tb),pb=np.array([pb[0],R,pb[2]]),vb=vb,seen=True,cost=float(c))
    th=(prev['t']+b['t'])/2-.02 if prev else b['t']-1.75; s=SND[(abs(SND[:,0]-th-.05)<.3)]; 
    if len(s): th=float(s[np.argmax(s[:,1]-6*abs(s[:,0]-th-.05)),0]-.05)
    return dict(t=float(th),p=np.array([np.clip(-.3+.15*p1[0],-2,2),.95,-12.8]),rpm=1.0,seen=False,cost=9.)
def build():
    G=[]
    for h in H:
        h['at'],h['sure']=place(h)
        if G and h['kind']!='feed' and 1.8<h['t']-G[-1][-1]['t']<5.05: G[-1].append(h)
        else: G.append([h])
    out=[]
    for g in G:
        if len(g)==1 and (g[0]['kind']=='feed' or not g[0]['sure']): continue
        hits=[]; prev=None
        for h in g:
            if h['kind']!='feed':
                x=before_hit(h,prev,h['at']); T=h['t']-x['t']
                def over(p,v,r_): return clears(p,v,r_)[0]
                if x['seen']:
                    # the other player's ball has to pass the net on its way to the place where it was seen to bounce
                    for up_ in (0,.15,.3,.5,.7,.9):
                        for r_ in (x['rpm'],1.7,2.4):
                            q_=x['p']+[0,up_,0]; T1=x['tb']-x['t']; v1=seg(q_,x['pb'],T1,r_); fine=over(q_,v1,r_)>.04
                            if fine: break
                        if fine: break
                    if not fine:  # then the other player hit it later than thought, or from nearer
                        for dt_ in np.arange(.04,.5,.04):
                            for sg in (-1,1):
                                T1=x['tb']-x['t']+sg*dt_; v1=seg(x['p'],x['pb'],T1,x['rpm']); 
                                if T1>.45 and over(x['p'],v1,x['rpm'])>.04 and (prev is None or x['tb']-T1-prev['t']>.8): x['t']=x['tb']-T1; q_=x['p']; r_=x['rpm']; fine=True; break
                            if fine: break
                    x['p'],x['rpm']=q_,r_; T1=x['tb']-x['t']; v1=seg(x['p'],x['pb'],T1,r_); T2=h['t']-x['tb']; v2=seg(x['pb']+[0,1e-3,0],h['at'],T2,x['rpm']*.6,x['vb']); legs=[[x['p'],v1,x['rpm'],T1],[x['pb'],v2,x['rpm']*.6,T2]]
                    if not fine: print('   still in the net',h['t'])
                else:
                    best=None
                    for r_ in (.4,1.0,1.8):
                        for vy in (2.5,4,6,8):
                            z=aim2(x['p'],T,r_,h['at'],[(h['at'][0]-x['p'][0])/T*1.2,vy,(h['at'][2]-x['p'][2])/T*1.25])
                            if z is None: continue
                            c=max(0,.1-over(x['p'],z[0],r_))*20+max(0,2-z[1][1][2])*3+abs(r_-1)*.3
                            if best is None or c<best[0]: best=(c,z[0],r_)
                    if best is None or best[0]>1.5:  # a ball he took before it came down
                        for r_ in (.4,1.0):
                            v_=seg(x['p'],h['at'],T,r_); c=max(0,.1-over(x['p'],v_,r_))*20
                            if best is None or c<best[0]: best=(c,v_,r_)
                    legs=[[x['p'],best[1],best[2],T]]
                hits.append(dict(who='opp',t=x['t'],at=x['p'],legs=legs,seen=x['seen'],cost=x['cost']))
                if prev is not None: # his ball before that
                    a=hits[-2]; T=x['t']-prev['t']; best=None
                    for r_ in (.6,1.0,1.4,1.8,2.3):
                        for vy in (3,5,7):
                            z=aim2(a['at'],T,r_,x['p'],[(x['p'][0]-a['at'][0])/T*1.2,vy,(x['p'][2]-a['at'][2])/T*1.25])
                            if z is None: continue
                            v,b_=z; cl,_=clears(a['at'],v,r_); c=((r_-1.4)/.6)**2+(max(0,.1-cl)/.04)**2+(max(0,abs(b_[1][0])-4.3)/.3)**2+(max(0,-b_[1][2]-12)/.3)**2+(max(0,b_[1][2]+1.2)/.2)**2
                            if prev['o'] is not None: u=dots(prev['o'],a['at'],v,r_,prev['t']); c+=np.mean(np.minimum(np.hypot(*u.T)/6,6)**2)*.5
                            if best is None or c<best[0]: best=(c,v,r_,b_,cl)
                    if best and best[3][1][2]<-.9: a['legs']=[[a['at'],best[1],best[2],T]]; a['land']=best[3][1].tolist(); a['clear']=float(best[4]); a['fit']=float(best[0])
                    else: a['legs']=[[a['at'],seg(a['at'],x['p'],T,1.2),1.2,T]]; a['volleyed']=True
            hits.append(dict(who='me',kind=h['kind'],t=h['t'],at=h['at'],sure=h['sure'],stand=h['g'].tolist(),src=h)); prev=h
        a=hits[-1]; h=a['src']; best=None      # the last ball: from the first moments of its way, kept to what a rally ball can do
        if h['o'] is not None and h['sure'] and len(h['o'])>=3:
            for sp in range(58,104,5):
                for up in range(3,34,2):
                    for rp in (.9,1.6):
                        base=None
                        for di in np.arange(-24,25,3.):
                            v=np.array([np.sin(np.radians(di))*np.cos(np.radians(up)),np.sin(np.radians(up)),-np.cos(np.radians(di))*np.cos(np.radians(up))])*sp/3.6; u=dots(h['o'],a['at'],v,rp,h['t']); c=np.mean(np.minimum(np.hypot(*u.T)/5,8)**2)
                            if base is None or c<base[0]: base=(c,v)
                        c,v=base; cl,_=clears(a['at'],v,rp); _,_,bb=fly(np.r_[a['at'],v,rp],2.4); c+=((sp-78)/11)**2*.6+((rp-1.3)/.6)**2*.3
                        if bb is None: continue
                        c+=(max(0,.05-cl)/.12)**2+(max(0,-bb[1][2]-12.4)/1.2)**2+(max(0,abs(bb[1][0])-4.4)/.8)**2
                        if best is None or c<best[0]: best=(c,v,rp)
        a['seen_out']=bool(best and best[0]<6); a['fit']=float(best[0]) if best else None
        if best and fly(np.r_[a['at'],best[1],best[2]],2.4)[2][1][2]>-1: a['seen_out']=False
        if a['seen_out']: v,rp=best[1],best[2]
        else: rp=1.3; T=1.5; z=aim2(a['at'],T,rp,np.array([a['at'][0]*-.3,.9,-12.8]),[-a['at'][0]*.8,5,-20]); v=z[0] if z else np.array([0,5,-19.])
        a['legs']=[[a['at'],v,float(np.clip(rp,.3,2.6)),None]]; _,_,b_=fly(np.r_[a['at'],v,np.clip(rp,.3,2.6)],2.2); a['land']=None if b_ is None else b_[1].tolist(); a['clear']=float(clears(a['at'],v,np.clip(rp,.3,2.6))[0]); out.append(hits)
    return out
if __name__=='__main__':
    O=build(); n=sum(h['who']=='me' for g in O for h in g); print(len(O),'rallies',n,'of his shots;','ball measured',sum(h['who']=='me' and h['sure'] for g in O for h in g))
    for g in O:
        print('--- %.1f'%g[0]['t'],len([h for h in g if h['who']=='me']),'shots')
        for h in g:
            sp=np.linalg.norm(h['legs'][0][1])*3.6
            if h['who']=='me': print('   me  %-4s %.2f at %5.2f %4.2f %5.2f %s %3.0f km/h over net %.2f lands %s'%(h['kind'],h['t'],*h['at'],'  ' if h['sure'] else '~ ',sp,h.get('clear',9),None if h.get('land') is None else np.round([h['land'][0],h['land'][2]],1)), '' if h.get('fit') is None else 'fit %.1f'%h['fit'], 'volleyed' if h.get('volleyed') else '')
            else: print('   the other player      %.2f at %5.2f %4.2f %5.2f %s %3.0f km/h'%(h['t'],*h['at'],'  ' if h['seen'] else '~ ',sp),'cost %.1f'%h['cost'])
    pickle.dump(O,open('video.pkl','wb'))
