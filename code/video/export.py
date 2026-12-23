"""The rallies of the video as numbers for the replay: src/replay/film.json"""
import sys; sys.path.insert(0,'.'); from rallies import me as ME,onground; import pickle, json, numpy as np
def there(t):
    k=(abs(ME['T']-t)<.15)&~ME['gap']; g=onground(np.median(ME['g'][k],0)) if k.sum()>3 else None; return None if g is None or abs(g[0])>6 or not 7<g[1]<16.5 else [round(float(x),2) for x in g]
O=pickle.load(open('./video.pkl','rb')); r3=lambda a:[round(float(x),3) for x in a]; T=lambda p:[-p[0],p[1],-p[2]]; R=[]
for g in O:
    t0=g[0]['t']; H=[]
    for i,h in enumerate(g):
        me=h['who']=='me'; S=(lambda p:p) if me else T; legs=[r3(S(l[1]))+[round(float(l[2])*1000)]+([] if l[3] is None else [round(float(l[3]),4)]) for l in h['legs']]
        e={'k':{'F':'f','W':'f','B':'b','feed':'d'}[h['kind']] if me else 'o','t':round(float(h['t']-t0),3),'at':r3(S(h['at'])),'v':legs}
        if me:
            if not h['sure']: e['guess']=1
            if h['stand'] and np.isfinite(h['stand'][0]) and abs(h['stand'][0])<7: e['stand']=[round(float(x),2) for x in h['stand']]
            if i==len(g)-1: e['last']=1 if h.get('seen_out') else 2
        else:
            if not h['seen']: e['guess']=1
            w=there(h['t']+.12)
            if w: e['wait']=w      # where he is waiting while the other player hits
        H.append(e)
    R.append({'at':round(float(t0),1),'hits':H})
json.dump({'rallies':R},open('film.json','w'),separators=(',',':')); print(len(R),'rallies',sum(h['k']!='o' for r in R for h in r['hits']),'shots',len(open('film.json').read())//1024,'KB'); print(json.dumps(R[0])[:700])
