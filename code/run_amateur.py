"""Study B: what the models of professional tennis expect off the amateur's 67 balls, what he did, what the coach that knows the flight of the ball advises, and how far the errors of the video reach into all of it."""
from amateur import *; from run_reasons import scale
USE = ['Table', 'Markov', 'LR', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF']
def draws(y, g, f, B=4000, seed=4):
    """whole rallies drawn again and again"""
    u, i = np.unique(g, return_inverse=True); r = np.random.default_rng(seed); v = []
    for _ in range(B): w = r.multinomial(len(u), np.full(len(u), 1 / len(u)))[i]; v.append(f(w))
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]
def main():
    D = pd.read_pickle(O + 'amateur.pkl'); scale(); tr = pd.read_parquet(O + 'decisions.parquet', columns=['who', 'opp', 'kind', 'dir1', 'y', 'won', 'match', 'point', 'year'], filters=[('year', '<=', 2021)]); P = Players(tr); del tr; PL = pd.read_csv(O + 'players.csv').set_index('id').name; idx = {n: int(PL.index[PL == n][0]) for n in ('Novak Djokovic', 'Roger Federer', 'Rafael Nadal')}
    known = ((D.y > 0) & (D.open != 2)).values      # for thirteen balls nobody saw which way they left: their direction was filled in and says nothing about him
    y = D.y.values[known].astype(int) - 1; g = D.rally.values[known]; own = np.bincount(y, minlength=3) / len(y); out = dict(balls=len(D), known=int(known.sum()), rallies=int(len(np.unique(g))), own=own.tolist(), own_range=[draws(y, g, lambda w, a=a: (w * (y == a)).sum() / max(1, w.sum())) for a in range(3)], coach=(np.bincount(D.coach, minlength=4)[1:] / len(D)).tolist(), models={})
    # his own shares, learned from his other rallies, as the yardstick
    lo = np.array([np.bincount(y[g != k], minlength=3) + 1. for k in g]); lo /= lo.sum(1, keepdims=True); l0 = logloss(y, lo); out['own_shares_loss'] = [float(l0.mean())] + draws(y, g, lambda w: (w * l0).sum() / max(1, w.sum())); out['guess_loss'] = float(np.log(3)); print('own shares', out['own_shares_loss'], 'plain guess', np.log(3).round(4))
    # what he did with the same stroke from the same side in his other rallies, for the models that can take it in as 'habits in this match'
    H = np.zeros((len(D), 3)); sit = D.kind.values * 10 + D.dir1.values
    for i in range(len(D)): o = known & (sit == sit[i]) & (D.rally.values != D.rally.values[i]); H[i] = np.bincount(D.y.values[o].astype(int) - 1, minlength=3)
    for n in USE:
        m = fitted(n); q = {}
        for who, i in {'average professional': None, **idx}.items():
            p = expects(m, D, P, i, left=(who == 'Rafael Nadal')); l = logloss(y, p[known]); d = l - l0; q[who] = dict(share=p.mean(0).tolist(), first=(np.bincount(p.argmax(1), minlength=3) / len(p)).tolist(), loss=[float(l.mean())] + draws(y, g, lambda w: (w * l).sum() / max(1, w.sum())), worse_than_own=[float(d.mean())] + draws(y, g, lambda w: (w * d).sum() / max(1, w.sum())), same_as_he=float((p[known].argmax(1) == y).mean()), same_as_coach=float((p.argmax(1) + 1 == D.coach.values).mean())); np.save(O + f'pred/amateur_{n}_{who.split()[-1]}.npy', p)
        if n not in ('Table', 'Markov'): p = expects(m, D, P, None, own=H); l = logloss(y, p[known]); d = l - l0; q['told his habits'] = dict(share=p.mean(0).tolist(), loss=[float(l.mean())] + draws(y, g, lambda w: (w * l).sum() / max(1, w.sum())), worse_than_own=[float(d.mean())] + draws(y, g, lambda w: (w * d).sum() / max(1, w.sum())), same_as_he=float((p[known].argmax(1) == y).mean()))
        out['models'][n] = dict(name=m.name, **q); a = q['average professional']; print(f"{m.name:28} expects {np.round(a['share'], 2)}  loss on him {a['loss'][0]:.3f}  against his own shares {a['worse_than_own'][0]:+.3f} ({a['worse_than_own'][1]:+.3f} to {a['worse_than_own'][2]:+.3f})  told his habits {q['told his habits']['loss'][0] if 'told his habits' in q else float('nan'):.3f}  Djokovic {np.round(q['Novak Djokovic']['share'], 2)} Federer {np.round(q['Roger Federer']['share'], 2)} Nadal {np.round(q['Rafael Nadal']['share'], 2)}", flush=True)
    # how far picture errors reach: every shot's direction shaken once more by its own error, and sorted into the three zones again
    E = json.load(open(O + 'film_error.json')); R = pd.read_json(O + 'film_rows.json'); sd = {}; t = np.array([q['t'] for q in E['rows']]); s = np.array([q['sd'] for q in E['rows']]); med = np.median(s, 0); mine = R[R['shot'].isin(D['shot'])].set_index('shot'); r = np.random.default_rng(9); reach = np.hypot(mine.land_x - mine.x, mine.land_z - mine.z).fillna(18).loc[D['shot'][known]].values; cross = mine.cross.loc[D['shot'][known]].values
    share = lambda c: [float((c < -EDGE).mean()), float((np.abs(c) <= EDGE).mean()), float((c > EDGE).mean())]; V = np.array([share(cross + r.standard_normal(len(cross)) * np.radians(med[6]) * reach) for _ in range(4000)]); out['shaken'] = dict(as_measured=share(cross), low=np.percentile(V, 2.5, 0).tolist(), mid=V.mean(0).tolist(), high=np.percentile(V, 97.5, 0).tolist(), sideways_m=float(np.median(np.radians(med[6]) * reach)), spread_m=float(np.std(cross)), edge_m=float(EDGE)); print('measured', np.round(share(cross), 2), 'shaken once more', np.round(V.mean(0), 2), 'sideways error', round(out['shaken']['sideways_m'], 2), 'm, spread of his shots', round(float(np.std(cross)), 2), 'm')
    json.dump(out, open(O + 'amateur.json', 'w'), indent=1, default=float)
if __name__ == '__main__': main()
