"""Around the main table: more or fewer training shots, other draws of them, fewer factors, shorter memory, the stroke itself, and players nobody trained on."""
import sys, json, gc, time
import models as M; from models import *
def kept(k):
    """what an earlier, interrupted run of this step has already worked out"""
    try: return json.load(open(O + 'a1_more.json')).get(k, {}) if os.path.exists(O + f'done/{k}.part') else {}
    except FileNotFoundError: return {}
def save(k, v):
    if k in ('seeds', 'curve'): open(O + f'done/{k}.part', 'w').close()
    try: J = json.load(open(O + 'a1_more.json'))
    except FileNotFoundError: J = {}
    J[k] = v; json.dump(J, open(O + 'a1_more.json', 'w'), indent=1, default=float)
class LG2(LGB):
    """the same trees with a chosen set of features"""
    def __init__(self, feats, rounds=1200): self.fs = feats; self.r = rounds
    def X(self, D): return D[self.fs].values.astype(np.float32)
    def make(self, D, y, V, yv):
        import lightgbm as l
        K = len(np.unique(y)); m = l.LGBMClassifier(n_estimators=self.r, learning_rate=.05, num_leaves=47, min_child_samples=150, subsample=.8, subsample_freq=1, colsample_bytree=max(.6, min(1, 3 / len(self.fs))), reg_lambda=5, n_jobs=2, random_state=0, verbose=-1)
        m.fit(self.X(D), y, eval_X=self.X(V), eval_y=yv, categorical_feature=[self.fs.index(c) for c in CATS if c in self.fs], callbacks=[l.early_stopping(25, verbose=False)]); return m
def load3():
    A, V, T = pd.read_parquet(O + 'train.parquet'), pd.read_parquet(O + 'val.parquet'), pd.read_parquet(O + 'test.parquet'); return A, V, T.iloc[np.sort(np.random.default_rng(31).permutation(len(T))[:400000])].reset_index(drop=True)
Y = lambda D: D.y.values.astype(np.int64) - 1
def apart(Ds):
    """the players' and the match's shares, as distances from what an average player does with this stroke from this side, so that they say nothing about stroke and side themselves"""
    d = pd.read_parquet(O + 'decisions.parquet', columns=['kind', 'dir1', 'y', 'year'], filters=[('year', '<=', 2021)]); n = np.ones((10, 4, 3)); np.add.at(n, (d.kind.values, d.dir1.values, d.y.values - 1), 1); b = n / n.sum(2, keepdims=True); prior = np.array([.38, .30, .32]); out = []
    for D in Ds:
        D = D.copy(); q = b[D.kind.values, D.dir1.values]; m = D.habit_n.values[:, None]; e = (m * q + 4 * prior) / (m + 4)
        for i in range(3):
            for w in ('who', 'opp'): D[f'{w}{i + 1}'] = np.log(D[f'{w}{i + 1}'].values / q[:, i]).astype(np.float32)
            D[f'habit{i + 1}'] = np.log(D[f'habit{i + 1}'].values / e[:, i]).astype(np.float32)
        out.append(D)
    return out
def ablate():
    A, V, T = load3(); own = logloss(Y(T), LG2(FEATS).fit(A, Y(A), V, Y(V)).proba(T)).mean(); A, V, T = apart([A, V, T]); print('shares as they are', round(own, 5), flush=True); y, yv, yt = Y(A), Y(V), Y(T); mt = T.match.values; full = LG2(FEATS).fit(A, y, V, yv); base = logloss(yt, full.proba(T)); core = GROUPS['Incoming side'] + GROUPS['Stroke used']; c0 = logloss(yt, LG2(core).fit(A, y, V, yv).proba(T)); R = dict(as_they_are=float(own), full=boot(mt, base), core=boot(mt, c0), without={}, only={}); print('all', base.mean().round(5), 'ball side and stroke only', c0.mean().round(5), flush=True)
    for g, fs in GROUPS.items():
        l = logloss(yt, LG2([f for f in FEATS if f not in fs]).fit(A, y, V, yv).proba(T)); R['without'][g] = boot(mt, l - base)
        if g not in ('Incoming side', 'Stroke used'): a = logloss(yt, LG2(core + fs).fit(A, y, V, yv).proba(T)); R['only'][g] = boot(mt, c0 - a)
        print(f"{g:24} left out {R['without'][g][0]:+.5f} ({R['without'][g][1]:+.5f} to {R['without'][g][2]:+.5f})   added alone {R['only'].get(g, (0,))[0]:+.5f}", flush=True); save('ablation', R)
    H = {}
    rest = [f for f in FEATS if f not in ('kind1', 'depth1', 'app1', 'net1', 'kind2', 'dir2', 'own_app', 'kind3', 'dir3', 'kind4', 'dir4', 'dir1')]; add = [[], ['dir1', 'kind1', 'depth1', 'app1', 'net1'], ['kind2', 'dir2', 'own_app'], ['kind3', 'dir3'], ['kind4', 'dir4']]; fs = list(rest)
    for j, a in enumerate(add): fs = fs + a; l = logloss(yt, LG2(fs).fit(A, y, V, yv).proba(T)); H[str(j)] = boot(mt, l); print('memory of', j, 'shots', round(l.mean(), 5), flush=True); save('memory', H)
def curve():
    """does more data help? Early stopping looks at 60,000 shots of the tuning year, scores are taken on the same 400,000 test shots as in seeds(); the last point is the three trainings of seeds() and own()"""
    A, V, T = load3(); V = V.iloc[np.sort(np.random.default_rng(32).permutation(len(V))[:60000])].reset_index(drop=True); T = T.iloc[np.sort(np.random.default_rng(31).permutation(len(T))[:400000])].reset_index(drop=True); yv, yt = Y(V), Y(T); R = kept('curve')
    for n in (3000, 10000, 30000, 100000, 300000):
        R.setdefault(str(n), {})
        for turn in range(3 if n <= 30000 else 1):
            a = sample_matches(A, n, seed=50 + turn).reset_index(drop=True); y = Y(a); set_scale(a)
            for C in (Markov, LR, LGB, MLP, GRU):
                if len(R[str(n)].get(C.name, [])) > turn: continue
                m = C()
                if C in (MLP, GRU): m.epochs = int(np.clip(4e6 / len(a), 6, 60)); m.batch = 256 if len(a) < 50000 else 1024
                import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()): m.fit(a, y, V, yv)
                R[str(n)].setdefault(m.name, []).append(float(logloss(yt, m.proba(T)).mean())); print(n, turn, m.name, round(R[str(n)][m.name][-1], 5), time.strftime('%H:%M'), flush=True); save('curve', R)
    first, again = json.load(open(O + 'seeds_own.json')), json.load(open(O + 'a1_more.json'))['seeds']; R['600000'] = {C.name: [first[C.name]] + again[C.name][:2] for C in (Markov, LR, LGB, MLP, GRU)}; save('curve', R)
def seeds():
    """other matches drawn for training: how much do the scores move by chance?"""
    from prep import KIND; V, T = (pd.read_parquet(O + f'{f}.parquet') for f in ('val', 'test')); T = T.iloc[np.sort(np.random.default_rng(31).permutation(len(T))[:400000])].reset_index(drop=True); yv, yt = Y(V), Y(T); D = load(); tr = D[D.year <= 2021]; P = Players(tr); R = kept('seeds')
    s = pd.read_parquet(O + 'shots.parquet', columns=['point', 'k', 'type', 'dir']); ty = s.type.values.astype(int); kd = np.where(ty >= 0, KIND[ty], 0) * 4 + s.dir.values; kd[s.k.values == 1] = 36 + np.clip(s.dir.values[s.k.values == 1] - 3, 0, 3); key = s.point.values.astype(np.int64) * 200 + s.k.values; at = np.searchsorted(key, D.point.values.astype(np.int64) * 200 + D.k.values); del s; gc.collect()
    for sd in (1, 2):
        a = P.add(sample_matches(tr, 600000, seed=sd), True); r = at[a.index.values]; k = a.k.values; lefty = a.lefty.values == 1
        for j in range(1, SEQ + 1): ok = k - j >= 1; q = np.zeros(len(a), np.int16); q[ok] = kd[r[ok] - j]; d = q % 4; f = lefty & (q < 36); q = np.where(f & (d == 1), q + 2, np.where(f & (d == 3), q - 2, q)); a[f's{SEQ - j}'] = q.astype(np.int8)
        a = a.reset_index(drop=True); y = Y(a); set_scale(a)
        for C in (Table, Markov, LR, XGB, LGB, CAT, MLP, GRU):
            if len(R.get(C.name, [])) >= sd: continue
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()): m = C().fit(a, y, V, yv)
            R.setdefault(m.name, []).append(float(logloss(yt, m.proba(T)).mean()));
            if sd < 3 and C in (LR, LGB, CAT, MLP, GRU): import pickle; pickle.dump(dict(m=m, scale=dict(SCALE)), open(O + f'fit/{C.__name__}_s{sd}.pkl', 'wb'))
            print(sd, m.name, round(R[m.name][-1], 5), flush=True); save('seeds', R); del m; gc.collect()
def own():
    """the first training, scored on the same 400,000 test shots as the repeats in seeds()"""
    T = pd.read_parquet(O + 'test.parquet', columns=['y']); i = np.sort(np.random.default_rng(31).permutation(len(T))[:400000]); y = Y(T)[i]; A = json.load(open(O + 'a1.json'))['models']; R = {}
    for k in ('Table', 'Markov', 'LR', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU'): p = np.load(O + f'pred/{k}_test.npy')[i].astype(float); p /= p.sum(1, keepdims=True); R[A[k]['name']] = float(logloss(y, p).mean())
    json.dump(R, open(O + 'seeds_own.json', 'w'), indent=1); print(R)
def full():
    """all shots before 2022, three and a half times as many as the common sample: is the end of the road the amount of data?"""
    from prep import KIND; V, T = (pd.read_parquet(O + f'{f}.parquet') for f in ('val', 'test')); yv, yt = Y(V), Y(T); mt = T.match.values; own = list(dict.fromkeys(FEATS + ['match', 'point', 'who', 'opp', 'y', 'won', 'year', 'k', 'lefty'])); own = [c for c in own if c not in ('who1', 'who2', 'who3', 'opp1', 'opp2', 'opp3', 'who_str', 'opp_str')]; D = pd.read_parquet(O + 'decisions.parquet', columns=own, filters=[('year', '<=', 2021)]); D.index = np.flatnonzero(pd.read_parquet(O + 'decisions.parquet', columns=['year']).year.values <= 2021); s = pd.read_parquet(O + 'shots.parquet', columns=['point', 'k', 'type', 'dir']); al = pd.read_parquet(O + 'decisions.parquet', columns=['point', 'k', 'year']); al = al[al.year <= 2021]
    ty = s.type.values.astype(int); kd = (np.where(ty >= 0, KIND[ty], 0) * 4 + s.dir.values).astype(np.int8); f1 = s.k.values == 1; kd[f1] = 36 + np.clip(s.dir.values[f1] - 3, 0, 3); at = np.searchsorted(s.point.values.astype(np.int64) * 200 + s.k.values, al.point.values.astype(np.int64) * 200 + al.k.values); del s, al, ty, f1; gc.collect(); P = Players(D); a = P.add(D, True); del D; gc.collect(); k = a.k.values; lefty = a.lefty.values == 1
    for j in range(1, SEQ + 1): ok = k - j >= 1; q = np.zeros(len(a), np.int16); q[ok] = kd[at[ok] - j]; d = q % 4; f = lefty & (q < 36); q = np.where(f & (d == 1), q + 2, np.where(f & (d == 3), q - 2, q)); a[f's{SEQ - j}'] = q.astype(np.int8)
    a = a.reset_index(drop=True); y = Y(a); set_scale(a.sample(400000, random_state=0)); R = dict(shots=len(a)); print('shots to learn from', len(a), flush=True)
    for C in (LR, LGB, MLP, GRU):
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()): m = C().fit(a, y, V, yv)
        l = logloss(yt, m.proba(T)); b = logloss(yt, np.load(O + f'pred/{C.__name__}_test.npy')); R[C.__name__] = dict(name=m.name, loss=boot(mt, l), better=boot(mt, b - l)); print(m.name, round(l.mean(), 5), 'with the common sample', round(b.mean(), 5), flush=True); save('full', R); del m; gc.collect()
def stroke():
    """which stroke, before anything about it is known"""
    A, V, T = load3(); y, yv, yt = (D.kind.values.astype(np.int64) - 1 for D in (A, V, T)); mt = T.match.values; out = set(GROUPS['Stroke used'] + GROUPS['Habits in this match'] + ['who1', 'who2', 'who3', 'opp1', 'opp2', 'opp3']); fs = [f for f in FEATS if f not in out]; R = {}
    p0 = np.bincount(y, minlength=7) / len(y); R['Overall shares'] = boot(mt, logloss(yt, np.tile(p0, (len(yt), 1))))
    c = lambda D: D.dir1.values * 100 + D.kind1.values; u, i = np.unique(c(A), return_inverse=True); n = np.zeros((len(u), 7)); np.add.at(n, (i, y), 1); n = (n + 20 * p0) / (n.sum(1, keepdims=True) + 20); j = np.clip(np.searchsorted(u, c(T)), 0, len(u) - 1); pt = np.where((u[j] == c(T))[:, None], n[j], p0); R['Frequency table'] = boot(mt, logloss(yt, pt)); acc = {'Frequency table': float((pt.argmax(1) == yt).mean())}
    m = LG2(fs).fit(A, y, V, yv); p = m.proba(T); R['LightGBM'] = boot(mt, logloss(yt, p)); acc['LightGBM'] = float((p.argmax(1) == yt).mean()); print(R, acc, flush=True); save('stroke', dict(loss=R, acc=acc))
def strangers():
    te = pd.read_parquet(O + 'test.parquet', columns=['match', 'y', 'who', 'opp']); D = load(); seen = D[D.year <= 2021].groupby('who').match.nunique(); c = te.who.map(seen).fillna(0).values; y = Y(te); R = {}
    for nm, k in (('never seen', c == 0), ('1 to 5 matches', (c >= 1) & (c <= 5)), ('6 to 30', (c > 5) & (c <= 30)), ('over 30', c > 30)): R[nm] = dict(n=int(k.sum()), players=int(te.who[k].nunique()), **{n: boot(te.match.values[k], logloss(y[k], np.load(O + f'pred/{n}_test.npy')[k]), B=1000) for n in ('Table', 'LR', 'LGB', 'MLP', 'GRU')}); print(nm, R[nm]['n'], {n: round(R[nm][n][0], 4) for n in ('Table', 'LR', 'LGB', 'MLP', 'GRU')}, flush=True)
    save('strangers', R)
if __name__ == '__main__':
    for f in sys.argv[1:]: t = time.time(); print('==', f, flush=True); globals()[f](); print('  ', round(time.time() - t), 's', flush=True); gc.collect()
