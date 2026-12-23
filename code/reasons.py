"""Why does a model expect what it expects? The same question to every model, in the same twelve groups of features."""
import numpy as np, pandas as pd, pickle, json, time, sys
import models as M; from models import *
GN = list(GROUPS)
TOK = [f's{j}' for j in range(SEQ)]
TAB, HIST = {}, {}
def set_players(P):
    """the players' tables, so that a player can be put into another man's shot: what would *he* have played with this stroke from this side?"""
    n = 1 + int(max(P.tab['who'].index.max(), P.tab['opp'].index.max()) // 1000); base = np.full((10, 4, 3), 1 / 3.)
    for k in range(10):
        for d in range(4): base[k, d] = P.base[k * 10 + d]
    TAB.update(base=base, s=P.s)
    for w in ('who', 'opp'): t = np.zeros((n, 10, 4, 3)); i = P.tab[w].index.values; t[i // 1000, i % 1000 // 10, i % 10] = P.tab[w].values; TAB[w] = t
def set_history(D, rows):
    """what each hitter had played up to this shot in this match, for every stroke and side: rows are positions in D, D holds whole matches in order. Returns the number of the history for each of them"""
    key = D.match.values.astype(np.int64) * 4 + D.hitter.values; o = np.argsort(key, kind='stable'); u, st = np.unique(key[o], return_index=True); end = np.append(st[1:], len(o)); c = (D.kind.values.astype(int) * 4 + D.dir1.values) * 3 + D.y.values.astype(int) - 1; want = np.zeros(len(D), bool); want[rows] = True; new = np.zeros((len(rows), 40 * 3), np.int16); at = np.full(len(D), -1); at[rows] = np.arange(len(rows))
    for a, b in zip(st, end):
        i = o[a:b]; w = want[i]
        if not w.any(): continue
        E = np.zeros((len(i), 120), np.int16); E[np.arange(len(i)), c[i]] = 1; H = np.cumsum(E, 0) - E; new[at[i[w]]] = H[w]
    old = HIST.get('h'); HIST['h'] = new.reshape(-1, 40, 3) if old is None else np.concatenate([old, new.reshape(-1, 40, 3)]); return np.arange(len(rows)) + (0 if old is None else len(old))
SHARED = {'Players': ['who', 'opp', 'who_str', 'opp_str', 'lefty', 'samehand'], 'Habits in this match': ['hid']}
PRIOR = np.array([.38, .30, .32])
def mix(X, B, take, raw=False):
    """rows of X where take[:, g] is true for the factor, rows of B elsewhere. Some columns belong to two factors at once: a player's shares are given for the stroke and the side at hand.
    They are worked out again from the factors (raw=True: the columns are simply handed over, which also carries the other shot's stroke and side along).
    The raw sequence of the network models is put together from the same pieces"""
    out = {}
    for g, n in enumerate(GN):
        t = take[:, g]
        for f in (GROUPS[n] if raw else SHARED.get(n, GROUPS[n])): out[f] = np.where(t, X[f].values, B[f].values)
    if not raw:
        k, d = out['kind'].astype(int), out['dir1'].astype(int)
        for w in ('who', 'opp'):
            c = TAB[w][np.minimum(out[w], len(TAB[w]) - 1), k, d] * (out[w] < len(TAB[w]))[:, None]; p = (c + TAB['s'] * TAB['base'][k, d]) / (c.sum(1, keepdims=True) + TAB['s'])
            for i in range(3): out[f'{w}{i + 1}'] = p[:, i].astype(np.float32)
        h = HIST['h'][out['hid'], k * 4 + d]; m = h.sum(1)
        for i in range(3): out[f'habit{i + 1}'] = ((h[:, i] + 4 * PRIOR[i]) / (m + 4)).astype(np.float32)
        out['habit_n'] = np.minimum(m, 60).astype(np.float32)
    i = {n: g for g, n in enumerate(GN)}; tx, tb = X['s13'].values.astype(int), B['s13'].values.astype(int); kd = np.where(take[:, i['Incoming ball']], tx // 4, tb // 4); di = np.where(take[:, i['Incoming side']], tx % 4, tb % 4); out['s13'] = kd * 4 + di
    out['s12'] = np.where(take[:, i['Own last shot']], X['s12'].values, B['s12'].values); e = take[:, i['Earlier rally']]
    for j in range(12): out[f's{j}'] = np.where(e, X[f's{j}'].values, B[f's{j}'].values)
    return pd.DataFrame(out)
def shapley(proba, X, B, target, P=16, seed=0, chunk=60000):
    """Shapley values of the groups for the log odds of class `target`, by walking from a background shot to the shot itself in random orders and back"""
    r = np.random.default_rng(seed); n, G = len(X), len(GN); phi = np.zeros((n, G)); base = np.zeros(n); full = np.zeros(n); sq = np.zeros((n, G)); X = X.reset_index(drop=True)
    for q in range(P):
        o = np.argsort(r.random((n, G)), 1); b = r.integers(len(B), size=n)
        pair = np.zeros((n, G))
        for o_ in (o, o[:, ::-1]):
            pos = np.argsort(o_, 1); take = np.concatenate([pos < s for s in range(G + 1)]); D = mix(pd.concat([X] * (G + 1), ignore_index=True), pd.concat([B.iloc[b]] * (G + 1), ignore_index=True), take)
            p = np.concatenate([proba(D.iloc[i:i + chunk]) for i in range(0, len(D), chunk)]); t = np.tile(target, G + 1); v = np.clip(p[np.arange(len(p)), t], 1e-4, 1 - 1e-4); v = np.log(v / (1 - v)).reshape(G + 1, n)
            step = np.diff(v, axis=0).T; d = np.zeros((n, G)); np.put_along_axis(d, o_, step, 1); pair += d / 2; base += v[0]; full += v[-1]
        phi += pair; sq += pair ** 2      # a walk and its way back share the other shot: together they count once
    return phi / P, base / (2 * P), full / (2 * P), np.sqrt(np.maximum(sq / P - (phi / P) ** 2, 0) / (P - 1))
def shapley_columns(proba, X, B, target, P=16, seed=0, chunk=60000):
    """the usual way: Shapley values of the single columns, each taken from another shot on its own, with no regard to what belongs together. For models that read the table only"""
    r = np.random.default_rng(seed); n, G = len(X), len(FEATS); x, z = X[FEATS].values.astype(np.float64), B[FEATS].values.astype(np.float64); phi = np.zeros((n, G)); sq = np.zeros((n, G)); cat = [f in CATS for f in FEATS]
    def ask(M):
        D = pd.DataFrame({f: (M[:, j].astype(np.int64) if cat[j] else M[:, j].astype(np.float32)) for j, f in enumerate(FEATS)}); p = proba(D)[np.arange(len(M)), np.tile(target, len(M) // n)]; p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
    m = max(1, chunk // n)
    for q in range(P):
        o = np.argsort(r.random((n, G)), 1); b = z[r.integers(len(z), size=n)]; pair = np.zeros((n, G))
        for o_ in (o, o[:, ::-1]):
            pos = np.argsort(o_, 1); v = np.concatenate([ask(np.concatenate([np.where(pos < s, x, b) for s in range(a, min(a + m, G + 1))])) for a in range(0, G + 1, m)]).reshape(G + 1, n); d = np.zeros((n, G)); np.put_along_axis(d, o_, np.diff(v, axis=0).T, 1); pair += d / 2
        phi += pair; sq += pair ** 2
    return phi / P, np.sqrt(np.maximum(sq / P - (phi / P) ** 2, 0) / (P - 1))
FAC = np.array([GN.index(GOF[f]) for f in FEATS])
def summed(phi): return np.stack([phi[:, FAC == g].sum(1) for g in range(len(GN))], 1)
def shuffled(D, g, seed, raw=False, alike=False):
    """the factor handed round between shots of the same length of rally; alike=True: only between shots that also share the stroke and the incoming side (or the one of the two that is not being shuffled)"""
    r = np.random.default_rng(seed); k = np.minimum(D.k.values.astype(int), 12)
    if alike: k = k * 100 + (0 if GN[g] == 'Stroke used' else D.kind.values.astype(int) * 10) + (0 if GN[g] == 'Incoming side' else D.dir1.values.astype(int))
    o = np.lexsort((r.random(len(D)), k)); o2 = np.lexsort((r.random(len(D)), k)); src = np.empty(len(D), int); src[o] = o2; B = D.iloc[src].reset_index(drop=True); take = np.ones((len(D), len(GN)), bool); take[:, g] = False
    return mix(D.reset_index(drop=True), B, take, raw)
def ready(T, rows, years=2021):
    """the tables of the training years, and the histories of these rows of T; T gets a column that says where its history is"""
    d = pd.read_parquet(O + 'decisions.parquet', columns=['who', 'opp', 'kind', 'dir1', 'y', 'won', 'match', 'point', 'year'], filters=[('year', '<=', years)]); set_players(Players(d)); h = np.full(len(T), -1); h[rows] = set_history(T, rows); T['hid'] = h; return T
def fitted(n):
    q = pickle.load(open(O + f'fit/{n}.pkl', 'rb'))
    if isinstance(q, dict): SCALE.update(q['scale']); return q['m']
    return q
