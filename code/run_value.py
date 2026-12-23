import sys, json, gc, time
from value import *
SIT = {(1, 1): 'Forehand from the forehand side', (1, 2): 'Forehand from the middle', (1, 3): 'Forehand from the backhand side', (2, 1): 'Backhand from the forehand side', (2, 2): 'Backhand from the middle', (2, 3): 'Backhand from the backhand side'}
def onehot3(a): return np.eye(3)[a]
def main():
    t = time.time(); D = data((2019, 2026)); print('baseline drives', len(D), 'matches', D.match.nunique(), flush=True); E, Q, fold = crossfit(D); np.savez_compressed(O + 'a3_fits.npz', E=E.astype(np.float32), Q=Q.astype(np.float32), fold=fold.astype(np.int8)); mt = D.match.values; y = D.y.values.astype(int) - 1; w = D.won.values.astype(float); out = dict(n=len(D), matches=int(D.match.nunique()))
    # does the value model know anything? how well it tells won from lost points, and whether its figures can be taken at their word
    from sklearn.metrics import roc_auc_score; q = Q[np.arange(len(D)), y]; out['auc'] = float(roc_auc_score(w, q)); b = pd.DataFrame(dict(q=q, w=w, b=pd.qcut(q, 20, labels=False, duplicates='drop'))).groupby('b')[['q', 'w']].mean(); out['calib'] = b.values.tolist(); out['ece'] = float((b.q - b.w).abs().mean())
    out['overlap'] = {str(c): float((E.min(1) < c).mean()) for c in (.02, .05, .1)}
    # policies. Every score is the share of points won by the hitter; the gap is against what was played
    best = Q.argmax(1); top2 = np.sort(Q, 1); act = onehot3(y); far = np.where(D.dir2.values == 1, 2, np.where(D.dir2.values == 3, 0, best)); cross = np.where(D.dir1.values == 1, 0, np.where(D.dir1.values == 3, 2, 1)); line = np.where(D.dir1.values == 1, 2, np.where(D.dir1.values == 3, 0, 1)); gainq = Q[np.arange(len(D)), best] - q
    pol = {'As played': None, 'Best direction of the value model': best, 'Best direction, only if it adds over 1 point in 100': np.where(gainq > .01, best, y), 'Best direction, only if it adds over 3 points in 100': np.where(gainq > .03, best, y), 'Most usual direction': E.argmax(1), 'Always the diagonal': cross, 'Always the other side of the opponent': far, 'Always the middle': np.ones(len(D), int), 'Always down the line': line}
    rows = []
    for n, a in pol.items():
        if a is None: s = w
        elif 'only if' in n: s = w + dr_if(D, E, Q, float(n.split('over ')[1].split()[0]) / 100)
        else: s = dr(D, E, Q, onehot3(a))
        v = boot(mt, s); g = boot(mt, s - w); rows.append(dict(name=n, value=v, gap=g, changed=float((a != y).mean()) if a is not None else 0.)); print(f'{n:52} {v[0] * 100:5.2f}%  gap {g[0] * 100:+.2f} ({g[1] * 100:+.2f} to {g[2] * 100:+.2f})  changes {rows[-1]["changed"] * 100:.0f}% of shots', flush=True)
    out['policies'] = rows
    # each direction in each situation
    S = {}
    for (kd, d1), nm in SIT.items():
        k = (D.kind.values == kd) & (D.dir1.values == d1); z = {}
        for a in range(3):
            s = dr(D[k], E[k], Q[k], onehot3(np.full(k.sum(), a))); z[str(a + 1)] = dict(value=boot(mt[k], s, B=1000), share=float((y[k] == a).mean()), raw=float(w[k][y[k] == a].mean()), error=float(np.isin(D.end.values[k][y[k] == a], (1, 2)).mean()), winner=float((D.end.values[k][y[k] == a] == 3).mean()))
        z['line_minus_diagonal'] = boot(mt[k], dr(D[k], E[k], Q[k], onehot3(line[k])) - dr(D[k], E[k], Q[k], onehot3(cross[k])), B=1000) if d1 != 2 else None; S[nm] = dict(n=int(k.sum()), **z); print(nm, int(k.sum()), {a: (round(z[a]['share'], 2), round(z[a]['value'][0] * 100, 1), round(z[a]['raw'] * 100, 1), round(z[a]['error'] * 100, 1), round(z[a]['winner'] * 100, 1)) for a in '123'}, 'line-diag', z['line_minus_diagonal'], flush=True)
    out['situations'] = S; out['secs'] = round(time.time() - t); json.dump(out, open(O + 'a3.json', 'w'), indent=1, default=float)
if __name__ == '__main__': main()
