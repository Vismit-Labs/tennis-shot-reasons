"""A test with a known answer. Real situations, simulated players: their choice follows rules that we wrote, so what drives every shot is known.

Asked in two ways: by whole factors and column by column. Both ways get the same number of walks and draws of their own. What counts as right is the rule's own answer to the same question,
worked out with many more walks. A perfect copy of the rule, asked as briefly as the models, shows the best mark that anybody could get.
Beside that, a mark that needs no Shapley values: how much weight goes to factors that the rule never reads, and above all to who is playing."""
import os, sys, json, time, io, contextlib
import models as M; from models import *; from reasons import *
def z(v, a, b): return np.clip((v.astype(float) - a) / b, -3, 3)
def rules(D, who):
    n = len(D); u = np.zeros((n, 3)); d1, d2, d3, kd = D.dir1.values, D.dir2.values, D.dir3.values, D.kind.values; fh, bh, sl = np.isin(kd, (1, 3)), np.isin(kd, (2, 4)), np.isin(kd, (3, 4))
    if who == 'geometry':     # the ball and the open court, nothing else
        u[:, 0] += 1.1 * (d1 == 1) - .3 * (d1 == 3) + .5 * fh + .9 * (d2 == 3); u[:, 2] += 1.1 * (d1 == 3) - .3 * (d1 == 1) + .5 * bh + .9 * (d2 == 1); u[:, 1] += .5 * sl
    if who == 'body and score':   # tired or under pressure he plays safe; in form he attacks
        press = (D.bp_against.values == 1) | (D.op_pts.values >= 3) & (D.me_pts.values < 3); u[:, 0] += .6 * (d1 == 1) + .7 * z(D.last5.values, .5, .23); u[:, 2] += .6 * (d1 == 3); u[:, 1] += 1.2 * press + .8 * z(D.long5.values, 25, 10) + .4 * z(D.hits.values, 230, 170)
    if who == 'pattern':      # after two balls to one side he changes, the other way round with the backhand; and he goes on with what he has played today
        same = (d2 == d3) & (d2 != 2); s = np.where(fh, 1., -1.); u[:, 0] += 1.6 * same * (d2 == 3) * s + 1.6 * z(D.habit1.values, .33, .14); u[:, 2] += 1.6 * same * (d2 == 1) * s + .4 * (d1 == 3); u[:, 0] += .4 * (d1 == 1)
    u -= u.max(1, keepdims=True); e = np.exp(u); return e / e.sum(1, keepdims=True)
READS = {'geometry': ['Incoming side', 'Stroke used', 'Own last shot'], 'body and score': ['Incoming side', 'Score', 'Momentum', 'Physical load'], 'pattern': ['Own last shot', 'Earlier rally', 'Stroke used', 'Habits in this match', 'Incoming side']}
def run(who, names, n_train=200000, n_ask=600, P=32, P_true=400, P_true_cols=250):
    key = who.replace(' ', '_'); F = O + f'truth_{key}.json'; old = json.load(open(F)) if os.path.exists(F) else {}; old = old if old.get('walks') == 2 * P and old.get('shots') == n_ask and 'rule' in old else {}
    if old and all(n in old['models'] for n in names): return   # finished before; a run that was cut off goes on with the next model
    A, V, Te = (pd.read_parquet(O + f'{f}.parquet') for f in ('train', 'val', 'test')); A = sample_matches(A[A.k >= 5], n_train, seed=3).reset_index(drop=True); V = V[V.k >= 5].iloc[:60000].reset_index(drop=True); i = np.random.default_rng(5).permutation(np.flatnonzero(Te.k.values >= 5))[:60000]; Te = ready(Te, i).iloc[i].reset_index(drop=True); set_scale(A); r = np.random.default_rng(7); gc.collect()
    draw = lambda p: (r.random(len(p))[:, None] > p.cumsum(1)[:, :2]).sum(1); y, yv, yt = (draw(rules(D, who)) for D in (A, V, Te)); pt = rules(Te, who); X, B = Te.iloc[:n_ask], Te.iloc[20000:].reset_index(drop=True); target = pt[:n_ask].argmax(1); W = Te.iloc[:30000].reset_index(drop=True); wy = yt[:30000]; best = logloss(yt, pt).mean(); f = lambda D: rules(D, who); t = time.time()
    # the rule's own answer, twice: long (the yardstick) and as short as the models get it, with other draws (the best mark possible)
    tf = shapley(f, X, B, target, P=P_true, seed=101)[0]; tc = summed(shapley_columns(f, X, B, target, P=P_true_cols, seed=102)[0]); cf = shapley(f, X, B, target, P=P, seed=11)[0]; cc = summed(shapley_columns(f, X, B, target, P=P, seed=12)[0]); top = lambda a: np.abs(a).argmax(1); unread = [g for g in range(12) if GN[g] not in READS[who]]; off = lambda a: float(np.abs(a)[:, unread].sum() / np.abs(a).sum()); pl = lambda a: float(np.abs(a)[:, 11].sum() / np.abs(a).sum()); corr = lambda a, b: float(np.mean([np.corrcoef(p, q)[0, 1] for p, q in zip(a, b)]))
    def glob(g_, raw): b = logloss(wy, g_(W)); return [boot(W.match.values, logloss(wy, g_(shuffled(W, g, 40 + g, raw=raw))) - b, B=400) for g in range(12)]
    gf, gr = glob(f, False), glob(f, True); chance = lambda a: float(sum((top(a) == g).mean() ** 2 for g in range(12)))
    out = dict(who=who, groups=GN, reads=READS[who], shots=n_ask, walks=2 * P, oracle=float(best), same_answer_both_ways=float((top(tf) == top(tc)).mean()), rule=dict(factors=dict(first=float((top(cf) == top(tf)).mean()), corr=corr(cf, tf), unread=off(cf), by_chance=chance(tf)), columns=dict(first=float((top(cc) == top(tc)).mean()), corr=corr(cc, tc), unread=off(cc), by_chance=chance(tc)), rise=gf, raw=gr, local=np.abs(tf).mean(0).tolist(), local_columns=np.abs(tc).mean(0).tolist()), models={}); print(who, 'the rule itself', out['rule']['factors'], out['rule']['columns'], round(time.time() - t), 's', flush=True)
    out['models'].update(old.get('models', {}))
    for n in names:
        if n in out['models']: continue
        t = time.time(); m = getattr(M, n)()
        if n == 'RF': m.make = lambda D, y, V, yv: __import__('sklearn.ensemble', fromlist=['x']).RandomForestClassifier(100, min_samples_leaf=25, max_features=.3, max_samples=.5, n_jobs=2, random_state=0).fit(m.X(D), y)
        with contextlib.redirect_stdout(io.StringIO()): m.fit(A, y, V, yv)
        p = np.concatenate([m.proba(Te.iloc[i:i + 30000]) for i in range(0, len(Te), 30000)]); a = shapley(m.proba, X, B, target, P=P if n != 'RF' else 16, seed=21)[0]; q = dict(name=m.name, loss=float(logloss(yt, p).mean()), excess=float(logloss(yt, p).mean() - best), factors=dict(first=float((top(a) == top(tf)).mean()), corr=corr(a, tf), unread=off(a), players=pl(a)), rise=glob(m.proba, False), raw=glob(m.proba, True))
        if n not in ('GRU', 'TRF'): c = summed(shapley_columns(m.proba, X, B, target, P=P if n != 'RF' else 16, seed=22)[0]); q['columns'] = dict(first=float((top(c) == top(tc)).mean()), corr=corr(c, tc), unread=off(c), players=pl(c))
        q['secs'] = round(time.time() - t); out['models'][n] = q; cq = q.get('columns', {}); print(f"  {n:5} over the best {q['excess']:.4f}   factors: first {q['factors']['first']:.2f} unread {q['factors']['unread']:.3f} players {q['factors']['players']:.3f}   columns: first {cq.get('first', float('nan')):.2f} unread {cq.get('unread', float('nan')):.3f} players {cq.get('players', float('nan')):.3f}   who plays, columns shuffled {q['raw'][11][0]:.4f}, exchanged {q['rise'][11][0]:.4f}   {q['secs']} s", flush=True); json.dump(out, open(O + f'truth_{key}.json', 'w'), default=float); del m; gc.collect()
if __name__ == '__main__':
    import gc
    for w in READS: run(w, sys.argv[1:] or ['LR', 'NB', 'Tree', 'RF', 'LGB', 'XGB', 'CAT', 'MLP', 'EBM', 'GRU', 'TRF'])
