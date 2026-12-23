"""The test years, once: every model's score with an interval from resampled matches, and the paired gaps that the plan asks for."""
from common import *; import json, glob, os
ORDER = ['Shares', 'Table', 'Markov', 'NB', 'LR', 'KNN', 'Tree', 'RF', 'ET', 'HGB', 'XGB', 'LGB', 'CAT', 'EBM', 'MLP', 'GRU', 'TRF']
def main():
    te = pd.read_parquet(O + 'test.parquet', columns=['match', 'y', 'kind', 'dir1', 'k', 'who', 'opp', 'year']); y = te.y.values.astype(int) - 1; mt = te.match.values; out = {}; L = {}
    for n in ORDER:
        f = O + f'pred/{n}_test.npy'
        if not os.path.exists(f): continue
        p = np.load(f); ok = np.isfinite(p[:, 0]); info = json.load(open(O + f'pred/{n}.json')); q, yy = p[ok], y[ok]; l = logloss(yy, q); L[n] = (ok, l); h = q.argmax(1)
        m, lo, hi = boot(mt[ok], l); a, alo, ahi = boot(mt[ok], (h == yy).astype(float)); br = ((q - np.eye(3)[yy]) ** 2).sum(1)
        out[n] = dict(**info, n=int(ok.sum()), loss=m, lo=lo, hi=hi, acc=a, alo=alo, ahi=ahi, f1=macro_f1(yy, h, 3), brier=float(br.mean()), ece=float(ece(yy, q)))
    # an even mixture of the five best single models of the tuning year
    yv = pd.read_parquet(O + 'val.parquet', columns=['y']).y.values.astype(int) - 1; vl = {n: logloss(yv, np.load(O + f'pred/{n}_val.npy')).mean() for n in out if n != 'KNN'}; best = sorted(vl, key=vl.get)[:5]; p = np.mean([np.load(O + f'pred/{n}_test.npy') for n in best], 0); l = logloss(y, p); L['MIX'] = (np.ones(len(y), bool), l); m, lo, hi = boot(mt, l); h = p.argmax(1); a, alo, ahi = boot(mt, (h == y).astype(float))
    out['MIX'] = dict(name='Mean of the five best', note=', '.join(best), n=len(y), loss=m, lo=lo, hi=hi, acc=a, alo=alo, ahi=ahi, f1=macro_f1(y, h, 3), brier=float(((p - np.eye(3)[y]) ** 2).sum(1).mean()), ece=float(ece(y, p)), fit=0, run=0); np.save(O + 'pred/MIX_test.npy', p.astype(np.float32))
    top = min((n for n in vl), key=vl.get)
    for n in out:
        for ref in ('Table', 'LR', top):
            if n == ref: continue
            ok = L[n][0] & L[ref][0]; d = np.full(len(y), np.nan); a = np.full(len(y), np.nan); a[L[n][0]] = L[n][1]; b = np.full(len(y), np.nan); b[L[ref][0]] = L[ref][1]; out[n][f'vs_{ref}'] = boot(mt[ok], (a - b)[ok])
    json.dump(dict(models=out, best=top, tuning=vl), open(O + 'a1.json', 'w'), indent=1, default=float)
    print(f"{'':30} {'log loss':>9} {'95% interval':>17} {'accuracy':>8} {'F1':>6} {'Brier':>6} {'ECE':>6}   gap to the table")
    for n, r in out.items(): g = r.get('vs_Table', (0, 0, 0)); print(f"{r['name']:30} {r['loss']:9.4f} {r['lo']:8.4f}-{r['hi']:.4f} {r['acc'] * 100:7.1f}% {r['f1']:6.3f} {r['brier']:6.3f} {r['ece']:6.4f}   {g[0]:+.4f} ({g[1]:+.4f} to {g[2]:+.4f})  {r.get('note', '')}")
    print('best in the tuning year:', top)
if __name__ == '__main__': main()
