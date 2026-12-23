import os, numpy as np, pandas as pd
O = os.environ.get('TENNIS_OUT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out/')      # the women's charts go through the same code into a folder of their own
GROUPS = {
 'Incoming side': ['dir1'],
 'Incoming ball': ['kind1', 'depth1', 'app1', 'net1'],
 'Stroke used': ['kind', 'fore'],
 'Own last shot': ['kind2', 'dir2', 'own_app'],
 'Earlier rally': ['kind3', 'dir3', 'kind4', 'dir4'],
 'Serve and rally length': ['k', 'server', 'second', 'serve_dir', 'ad'],
 'Score': ['me_pts', 'op_pts', 'games', 'sets', 'bp_for', 'bp_against', 'gp', 'tb'],
 'Momentum': ['last1', 'last5'],
 'Physical load': ['long1', 'long5', 'hits', 'ptno'],
 'Conditions': ['surface', 'slam', 'bestof', 'year'],
 'Habits in this match': ['habit1', 'habit2', 'habit3', 'habit_n'],
 'Players': ['who1', 'who2', 'who3', 'opp1', 'opp2', 'opp3', 'who_str', 'opp_str', 'lefty', 'samehand'],
}
FEATS = [f for g in GROUPS.values() for f in g]; GOF = {f: g for g, fs in GROUPS.items() for f in fs}
CATS = ['dir1', 'kind1', 'depth1', 'kind', 'kind2', 'dir2', 'kind3', 'dir3', 'kind4', 'dir4', 'serve_dir', 'surface']      # small sets of names, not amounts
CLASSES = ['forehand diagonal', 'middle', 'backhand diagonal']

def load(): return pd.read_parquet(O + 'decisions.parquet')

class Players:
    """each player's own shares of the three directions with the same stroke from the same side, and how many points he wins; from training matches only,
    and for a training shot without the match it comes from"""
    def __init__(self, tr, strength=60.):
        self.s = strength; k = lambda D, w: D[w].values.astype(np.int64) * 1000 + D.kind.values * 10 + D.dir1.values; self.k = k; Y = np.stack([(tr.y.values == c) for c in (1, 2, 3)], 1).astype(np.float64)
        sit = tr.kind.values * 10 + tr.dir1.values; self.base = np.full((100, 3), 1 / 3.)
        for u in np.unique(sit): self.base[u] = Y[sit == u].mean(0)
        self.tab = {}; self.mt = {}
        for w in ('who', 'opp'):
            key = k(tr, w); d = pd.DataFrame(Y, columns=list('abc')); d['key'] = key; d['match'] = tr.match.values; self.tab[w] = d.groupby('key')[list('abc')].sum(); self.mt[w] = d.groupby(['key', 'match'])[list('abc')].sum()
        q = tr.drop_duplicates('point')[['who', 'opp', 'won', 'match']]; a = pd.concat([q[['who', 'won', 'match']], q.assign(who=q.opp, won=1 - q.won)[['who', 'won', 'match']]]); self.w = a.groupby('who').won.agg(['sum', 'count']); self.wm = a.groupby(['who', 'match']).won.agg(['sum', 'count'])
    def add(self, D, own):
        """own: D is (part of) the training data"""
        D = D.copy(); sit = D.kind.values * 10 + D.dir1.values; b = self.base[sit]
        for w in ('who', 'opp'):
            key = self.k(D, w); t = self.tab[w].reindex(key).fillna(0).values
            if own: t = t - self.mt[w].reindex(pd.MultiIndex.from_arrays([key, D.match.values])).fillna(0).values
            p = (t + self.s * b) / (t.sum(1, keepdims=True) + self.s)
            for i in range(3): D[f'{w}{i + 1}'] = p[:, i].astype(np.float32)
            v = self.w.reindex(D[w].values).fillna(0).values
            if own: v = v - self.wm.reindex(pd.MultiIndex.from_arrays([D[w].values, D.match.values])).fillna(0).values
            D[f'{w}_str'] = ((v[:, 0] + 200 * .47) / (v[:, 1] + 200)).astype(np.float32)
        return D

def sample_matches(D, n, seed=0):
    """whole matches, drawn at random, until there are n shots"""
    c = D.groupby('match').size(); o = np.random.default_rng(seed).permutation(c.index.values); keep = o[:np.searchsorted(np.cumsum(c.loc[o].values), n) + 1]; return D[D.match.isin(keep)]

def logloss(y, P): return -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1))
def ece(y, P, bins=15):
    """expected calibration error over all classes"""
    e = 0
    for c in range(P.shape[1]):
        q = np.clip((P[:, c] * bins).astype(int), 0, bins - 1); n = np.bincount(q, minlength=bins); a = np.bincount(q, P[:, c], bins); b = np.bincount(q, (y == c), bins); e += np.abs(a - b).sum() / len(y)
    return e / P.shape[1]
def macro_f1(y, h, K):
    f = []
    for c in range(K): tp = ((h == c) & (y == c)).sum(); f.append(2 * tp / max(1, (h == c).sum() + (y == c).sum()))
    return float(np.mean(f))
def by_match(match, x):
    """sums and counts per match, so that whole matches can be drawn again and again"""
    u, i = np.unique(match, return_inverse=True); return np.bincount(i, x), np.bincount(i).astype(float)
def boot(match, x, B=2000, seed=1):
    s, n = by_match(match, x); r = np.random.default_rng(seed); w = r.multinomial(len(s), np.full(len(s), 1 / len(s)), B); v = (w @ s) / (w @ n); return float(x.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
