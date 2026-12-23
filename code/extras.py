"""Side checks. missing: errors whose direction nobody noted, and how far they could move the value of a direction. transfer: models of one tour on the other.
tune: a small random search around the settings of the two fastest strong models."""
import os, sys, json, gc, time
import models as M; from models import *
MEN, WOMEN = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out/', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out_w/'
SIT = {(1, 1): 'Forehand from the forehand side', (1, 2): 'Forehand from the middle', (1, 3): 'Forehand from the backhand side', (2, 1): 'Backhand from the forehand side', (2, 2): 'Backhand from the middle', (2, 3): 'Backhand from the backhand side'}
def missing():
    from features import KIND
    for o in (MEN, WOMEN):
        try: V = json.load(open(o + 'a3.json'))
        except FileNotFoundError: continue
        s = pd.read_parquet(o + 'shots.parquet'); p = pd.read_parquet(o + 'points.parquet', columns=['match_id']); mi = pd.read_parquet(o + 'match_index.parquet').set_index('match_id'); yr = p.match_id.map(mi.date).values // 10000; m = pd.read_parquet(o + 'matches.parquet').drop_duplicates('match_id', keep='last')
        ty = s.type.values.astype(int); kd = np.where(ty >= 0, KIND[ty], 0); pt, k, d, e = s.point.values, s.k.values, s.dir.values, s.end.values; prev = lambda x: np.r_[0, x[:-1]]; same = np.r_[False, pt[1:] == pt[:-1]]; use = same & (k >= 3) & np.isin(kd, (1, 2)) & (d == 0) & np.isin(e, (1, 2)) & (prev(d) > 0) & np.isin(prev(kd), (1, 2, 3, 4)) & (prev(s.approach.values) == 0) & (yr[pt] >= 2019) & (yr[pt] <= 2026)
        # the side of the incoming ball in the hitter's own frame needs his hand; without it we split by the stroke: a forehand from side 1 is a right-hander's forehand side
        D = pd.read_parquet(o + 'decisions.parquet', columns=['match', 'hitter', 'lefty']).drop_duplicates(['match', 'hitter']); u, codes = np.unique(p.match_id.values, return_inverse=True); order = pd.read_parquet(o + 'match_index.parquet').match_id.values; pos = pd.Series(np.arange(len(order)), index=order); left = pd.Series(D.lefty.values, index=pd.MultiIndex.from_arrays([D.match.values, D.hitter.values])); i = np.flatnonzero(use); mt = pos.loc[p.match_id.values[pt[i]]].values; lf = left.reindex(pd.MultiIndex.from_arrays([mt, s.hitter.values[i]])).fillna(0).values == 1; d1 = prev(d)[i]; d1 = np.where(lf & (d1 == 1), 3, np.where(lf & (d1 == 3), 1, d1)); out = {}
        for (a, b), n in SIT.items():
            q = V['situations'][n]; mis = int(((kd[i] == a) & (d1 == b)).sum()); cnt = [q['n'] * q[str(c)]['share'] for c in (1, 2, 3)]; val = [q[str(c)]['value'][0] for c in (1, 2, 3)]; low = [v * c / (c + mis) for v, c in zip(val, cnt)]; out[n] = dict(missing=mis, of=q['n'], value=val, if_all_there=low)
            if b != 2: line, diag = (2, 0) if b == 1 else (0, 2); out[n]['line_minus_diagonal'] = [val[line] - val[diag], low[line] - val[diag], val[line] - low[diag]]
        json.dump(out, open(o + 'a3_missing.json', 'w'), indent=1, default=float); print(o, {n: (v['missing'], v['of'], [round(100 * x, 1) for x in v.get('line_minus_diagonal', [])]) for n, v in out.items()})
def transfer():
    out = {}
    for a, b, n in ((MEN, WOMEN, 'men to women'), (WOMEN, MEN, 'women to men')):
        T = pd.read_parquet(b + 'test.parquet'); y = T.y.values.astype(int) - 1; mt = T.match.values; tr = pd.read_parquet(a + 'decisions.parquet', columns=['who', 'opp', 'kind', 'dir1', 'y', 'won', 'match', 'point', 'year'], filters=[('year', '<=', 2021)]); P = Players(tr); del tr; T['who'] = T.who.astype(int) + 20000; T['opp'] = T.opp.astype(int) + 20000; T = P.add(T, False); A = pd.read_parquet(a + 'train.parquet', columns=[f for f in FEATS if f not in CATS]); set_scale(A); del A; gc.collect(); out[n] = {}
        for m in ('Shares', 'Table', 'Markov', 'LR', 'LGB', 'CAT', 'MLP', 'GRU'):
            q = pickle.load(open(a + f'fit/{m}.pkl', 'rb')).proba(T); own = np.load(b + f'pred/{m}_test.npy'); l, l0 = logloss(y, q), logloss(y, own); out[n][m] = dict(loss=boot(mt, l), own=boot(mt, l0), gap=boot(mt, l - l0), acc=float((q.argmax(1) == y).mean()), own_acc=float((own.argmax(1) == y).mean())); print(n, m, round(l.mean(), 4), 'its own', round(l0.mean(), 4), flush=True); gc.collect()
    json.dump(out, open(MEN + 'transfer.json', 'w'), indent=1, default=float)
def tune(n=12):
    import io, contextlib; r = np.random.default_rng(17); A, V, T = (pd.read_parquet(O + f'{f}.parquet') for f in ('train', 'val', 'test')); y, yv, yt = (D.y.values.astype(np.int64) - 1 for D in (A, V, T)); set_scale(A); out = {}
    class L(LGB):
        def make(self, D, y, V, yv):
            import lightgbm as l; m = l.LGBMClassifier(n_estimators=1500, subsample_freq=1, n_jobs=2, random_state=0, verbose=-1, **self.kw); m.fit(self.X(D), y, eval_X=self.X(V), eval_y=yv, categorical_feature=[FEATS.index(f) for f in CATS], callbacks=[l.early_stopping(25, verbose=False)]); return m
    class N(MLP):
        def build(self): return MLPNet(len(FEATS) - len(CATS), self.w) if self.dr is None else self.dropped()
        def dropped(self):
            net = MLPNet(len(FEATS) - len(CATS), self.w)
            for m in net.modules():
                if isinstance(m, nn.Dropout): m.p = self.dr
            return net
    old = json.load(open(O + 'tune.json')) if os.path.exists(O + 'tune.json') else {}      # a search that was cut off goes on where it stopped
    pick = lambda **c: {k: v[int(r.integers(len(v)))] for k, v in c.items()}
    for nm in ('LGB', 'MLP'):
        best = None; seen = []
        for q in range(n):
            t = time.time()
            if nm == 'LGB': kw = pick(num_leaves=[15, 31, 63, 95, 127], learning_rate=[.03, .05, .08], min_child_samples=[50, 150, 400], colsample_bytree=[.4, .6, .8], subsample=[.6, .8, 1.], reg_lambda=[0., 5., 20.]); m = L(); m.kw = kw
            else: kw = pick(w=[96, 192, 320], dr=[.05, .15, .3], lr=[1e-3, 2e-3, 4e-3], batch=[512, 1024, 2048], epochs=[6, 8, 12]); m = N(); [setattr(m, k, v) for k, v in kw.items()]
            had = old.get(nm, {}).get('tried', [])
            if q < len(had) and had[q][1] == kw: seen.append((had[q][0], kw)); best = tuple(old[nm]['best']) if best is None or had[q][0] < best[0] else best; out[nm] = dict(old[nm], tried=seen); continue
            with contextlib.redirect_stdout(io.StringIO()): m.fit(A, y, V, yv)
            v = float(logloss(yv, m.proba(V)).mean()); seen.append((v, kw)); print(nm, q, round(v, 5), kw, round(time.time() - t), 's', flush=True)
            if best is None or v < best[0]: best = (v, kw, float(logloss(yt, m.proba(T)).mean()))
            del m; gc.collect(); out[nm] = dict(best=best, tried=seen, used=dict(tuning=float(logloss(yv, np.load(O + f'pred/{nm}_val.npy')).mean()), test=float(logloss(yt, np.load(O + f'pred/{nm}_test.npy')).mean()))); json.dump(out, open(O + 'tune.json', 'w'), indent=1, default=float)
        print(nm, 'best', best, 'used', out[nm]['used'], flush=True)
import pickle
if __name__ == '__main__': [globals()[f]() for f in sys.argv[1:]]
