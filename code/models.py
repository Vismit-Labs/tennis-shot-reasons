"""The models of study A. Each has fit(train, y, val, yv) and proba(D). `D` are tables with the features of common.FEATS plus the raw shots."""
import numpy as np, pandas as pd, time, torch, torch.nn as nn
from common import *
torch.set_num_threads(2)

def onehot(D, cols=None):
    """for linear models: names become switches, amounts are scaled, and the pairs of names that make a situation get switches of their own"""
    from scipy.sparse import csr_matrix, hstack
    n = len(D); parts = []; r = np.arange(n)
    def sw(v, m): return csr_matrix((np.ones(n, np.float32), (r, v)), (n, m))
    for f in CATS: parts.append(sw(D[f].values.astype(int), 12))
    for a, b in (('kind', 'dir1'), ('kind', 'dir2'), ('dir1', 'dir2'), ('kind', 'kind1'), ('kind', 'kind2'), ('dir2', 'dir3'), ('kind', 'samehand'), ('kind', 'surface')): parts.append(sw(D[a].values.astype(int) * 12 + D[b].values.astype(int), 144))
    parts.append(sw(D.kind.values.astype(int) * 36 + D.dir1.values.astype(int) * 9 + np.clip(D.dir2.values.astype(int), 0, 3), 36 * 12))
    num = [f for f in FEATS if f not in CATS]; X = D[num].values.astype(np.float32); X = (np.clip(X, None, SCALE['hi']) - SCALE['mu']) / SCALE['sd']; X = np.nan_to_num(X); parts.append(csr_matrix(X))
    k = D.kind.values.astype(int)                                          # the player's own shares count differently for each stroke
    lg = np.log(D[['who1', 'who2', 'who3', 'habit1', 'habit2', 'habit3']].values.astype(np.float32)); parts.append(csr_matrix(lg)); return hstack(parts, format='csr')
SCALE = {}
def set_scale(D):
    num = [f for f in FEATS if f not in CATS]; X = D[num].values.astype(np.float32); hi = np.percentile(X, 99.5, axis=0); X = np.minimum(X, hi); SCALE.update(hi=hi, mu=X.mean(0), sd=X.std(0) + 1e-6)

class Shares:
    name = 'Overall shares'
    def fit(self, D, y, V, yv): self.p = np.bincount(y, minlength=3) / len(y); return self
    def proba(self, D): return np.tile(self.p, (len(D), 1))
class Table:
    name = 'Frequency table'; keys = [['kind', 'dir1']]
    def fit(self, D, y, V, yv, strength=20.):
        self.p0 = np.bincount(y, minlength=3) / len(y); self.t = []; prev = np.tile(self.p0, (len(D), 1)); self.s = strength
        for ks in self.keys:
            c = self.code(D, ks); u, i = np.unique(c, return_inverse=True); n = np.zeros((len(u), 3)); np.add.at(n, (i, y), 1); pri = np.zeros((len(u), 3)); pri[i] = prev; q = (n + strength * pri) / (n.sum(1, keepdims=True) + strength); self.t.append((ks, u, q)); prev = q[i]
        return self
    def code(self, D, ks): c = np.zeros(len(D), np.int64); [c := c * 12 + D[k].values.astype(np.int64) for k in ks]; return c
    def proba(self, D):
        p = np.tile(self.p0, (len(D), 1))
        for ks, u, q in self.t: c = self.code(D, ks); j = np.clip(np.searchsorted(u, c), 0, len(u) - 1); ok = u[j] == c; p[ok] = q[j[ok]]
        return p
class Markov(Table):
    name = 'Markov table, 4 shots back'; keys = [['kind', 'dir1'], ['kind', 'dir1', 'dir2'], ['kind', 'dir1', 'kind1', 'dir2'], ['kind', 'dir1', 'kind1', 'dir2', 'kind2', 'dir3'], ['kind', 'dir1', 'kind1', 'dir2', 'kind2', 'dir3', 'kind3', 'dir4']]
class Sk:
    def fit(self, D, y, V, yv): self.m = self.make(D, y, V, yv); return self
    def X(self, D): return D[FEATS].values.astype(np.float32)
    def proba(self, D): return np.concatenate([self.m.predict_proba(self.X(D.iloc[i:i + 200000])) for i in range(0, len(D), 200000)])
class NB(Sk):
    name = 'Naive Bayes'
    def make(self, D, y, V, yv):
        from sklearn.naive_bayes import CategoricalNB
        X = self.X(D); self.q = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, 11)[1:-1])) for j in range(X.shape[1])]; self.raw = X; return CategoricalNB(alpha=1, min_categories=12).fit(self.cut(X), y)
    def cut(self, X): return np.stack([np.clip(X[:, j], 0, 11).astype(int) if f in CATS else np.searchsorted(self.q[j], X[:, j]) for j, f in enumerate(FEATS)], 1)
    def proba(self, D): return self.m.predict_proba(self.cut(self.X(D)))
class LR(Sk):
    name = 'Logistic regression'; X = staticmethod(onehot)
    def make(self, D, y, V, yv):
        from sklearn.linear_model import LogisticRegression
        X, Xv, best = onehot(D), onehot(V), None
        for C in (0.003, 0.03):
            m = LogisticRegression(C=C, max_iter=250, tol=1e-3).fit(X, y); l = logloss(yv, m.predict_proba(Xv)).mean(); print('   C', C, round(l, 5), flush=True)
            if best is None or l < best[0]: best = (l, m, C)
        self.note = f'C {best[2]}'; return best[1]
class KNN(Sk):
    name = 'k nearest neighbours'
    def make(self, D, y, V, yv):
        i = np.random.default_rng(0).permutation(len(D))[:100000]; X = self.f(D.iloc[i]); self.T = torch.tensor(X); self.t2 = (self.T ** 2).sum(1); self.yt = torch.tensor(y[i]); best = None; W = V.iloc[:20000]; yw = yv[:20000]
        for k in (100, 200, 400): self.k = k; l = logloss(yw, self.proba(W)).mean(); print('   k', k, round(l, 5), flush=True); best = min(best or (9, 0), (l, k))
        self.k = best[1]; self.note = f'k {self.k}, 100,000 shots'; return self
    def f(self, D):
        """names as switches, weighted so that the ball and the stroke count most"""
        a = [np.eye(12, dtype=np.float32)[D[c].values.astype(int)] * w for c, w in (('kind', 2.), ('dir1', 2.), ('kind1', 1.), ('dir2', 1.2), ('kind2', .6), ('dir3', .6), ('surface', .3), ('serve_dir', .3))]; num = ['who1', 'who3', 'habit1', 'habit3', 'opp1', 'opp3', 'net1', 'app1', 'server', 'second', 'k', 'long5']
        j = [[f for f in FEATS if f not in CATS].index(n) for n in num]; Z = (np.minimum(D[num].values.astype(np.float32), SCALE['hi'][j]) - SCALE['mu'][j]) / SCALE['sd'][j]; return np.concatenate(a + [Z * np.array([1, 1, .7, .7, .4, .4, .5, .4, .4, .3, .4, .15], np.float32)], 1)
    def proba(self, D):
        out = []
        for i in range(0, len(D), 800):
            x = torch.tensor(self.f(D.iloc[i:i + 800])); d = self.t2[None] - 2 * x @ self.T.T; j = d.topk(self.k, 1, largest=False).indices; h = self.yt[j]; out.append(torch.stack([(h == c).sum(1) for c in range(3)], 1).float().add(1).div(self.k + 3).numpy())
        return np.concatenate(out)
class Tree(Sk):
    name = 'Decision tree'
    def make(self, D, y, V, yv):
        from sklearn.tree import DecisionTreeClassifier
        X, Xv, best = self.X(D), self.X(V), None
        for leaf in (200, 500, 1200): m = DecisionTreeClassifier(min_samples_leaf=leaf, random_state=0).fit(X, y); l = logloss(yv, m.predict_proba(Xv)).mean(); print('   leaf', leaf, round(l, 5), flush=True); best = min(best or (9, 0, 0), (l, leaf, m), key=lambda q: q[0])
        self.note = f'at least {best[1]} shots a leaf'; return best[2]
class RF(Sk):
    name = 'Random forest'
    def make(self, D, y, V, yv):
        from sklearn.ensemble import RandomForestClassifier
        self.note = '200 trees, at least 25 shots a leaf'; return RandomForestClassifier(200, min_samples_leaf=25, max_features=.3, max_samples=.5, n_jobs=2, random_state=0).fit(self.X(D), y)
class ET(Sk):
    name = 'Extremely randomised trees'
    def make(self, D, y, V, yv):
        from sklearn.ensemble import ExtraTreesClassifier
        self.note = '200 trees, at least 25 shots a leaf'; return ExtraTreesClassifier(200, min_samples_leaf=25, max_features=.5, n_jobs=2, random_state=0).fit(self.X(D), y)
class HGB(Sk):
    name = 'Histogram gradient boosting'
    def make(self, D, y, V, yv):
        from sklearn.ensemble import HistGradientBoostingClassifier as H
        m = H(learning_rate=.08, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5, categorical_features=[FEATS.index(c) for c in CATS], early_stopping=True, n_iter_no_change=15, random_state=0).fit(self.X(D), y, X_val=self.X(V), y_val=yv); self.note = f'{m.n_iter_} rounds'; return m
class XGB(Sk):
    name = 'XGBoost'
    def make(self, D, y, V, yv):
        import xgboost as x
        m = x.XGBClassifier(n_estimators=900, learning_rate=.06, max_depth=6, min_child_weight=60, subsample=.8, colsample_bytree=.6, reg_lambda=5, tree_method='hist', early_stopping_rounds=25, n_jobs=2, random_state=0, eval_metric='mlogloss'); m.fit(self.X(D), y, eval_set=[(self.X(V), yv)], verbose=False); self.note = f'{m.best_iteration + 1} rounds'; return m
class LGB(Sk):
    name = 'LightGBM'
    def make(self, D, y, V, yv):
        import lightgbm as l
        m = l.LGBMClassifier(n_estimators=1200, learning_rate=.05, num_leaves=47, min_child_samples=150, subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=5, n_jobs=2, random_state=0, verbose=-1); c = [FEATS.index(f) for f in CATS]
        m.fit(self.X(D), y, eval_set=[(self.X(V), yv)], categorical_feature=c, callbacks=[l.early_stopping(30, verbose=False)]); self.note = f'{m.best_iteration_} rounds'; return m
class CAT(Sk):
    name = 'CatBoost'
    def X(self, D): return pd.concat([D[CATS].astype(int), D[[f for f in FEATS if f not in CATS]].astype(np.float32)], axis=1)
    def make(self, D, y, V, yv):
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=1200, learning_rate=.08, depth=6, l2_leaf_reg=5, loss_function='MultiClass', cat_features=CATS, one_hot_max_size=12, early_stopping_rounds=30, thread_count=2, random_seed=0, verbose=0, allow_writing_files=False); m.fit(self.X(D), y, eval_set=(self.X(V), yv)); self.note = f'{m.tree_count_} rounds'; return m
class EBM(Sk):
    name = 'Explainable boosting machine'
    def make(self, D, y, V, yv):
        from interpret.glassbox import ExplainableBoostingClassifier as E
        self.note = '20 pairs, found by itself'; return E(interactions=20, outer_bags=2, max_bins=128, learning_rate=.03, max_rounds=1500, early_stopping_rounds=50, feature_types=['nominal' if f in CATS else 'continuous' for f in FEATS], n_jobs=2, random_state=0).fit(self.X(D), y)

# ---------------------------------------------------------------- neural networks
class Net:
    epochs, batch, lr = 8, 1024, 2e-3
    def cats(self, D): return torch.tensor(np.stack([D[c].values.astype(np.int64) for c in CATS], 1))
    def nums(self, D): num = [f for f in FEATS if f not in CATS]; return torch.tensor((np.minimum(D[num].values.astype(np.float32), SCALE['hi']) - SCALE['mu']) / SCALE['sd'])
    def data(self, D): return [self.cats(D), self.nums(D)]
    def fit(self, D, y, V, yv):
        torch.manual_seed(0); X, Xv, t = self.data(D), self.data(V), torch.tensor(y); self.net = self.build(); opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3); steps = self.epochs * (len(y) // self.batch + 1); sch = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps, pct_start=.15); best, keep = 9, None; loss = nn.CrossEntropyLoss()
        for e in range(self.epochs):
            self.net.train(); o = torch.randperm(len(y))
            for i in range(0, len(y), self.batch): b = o[i:i + self.batch]; opt.zero_grad(); l = loss(self.net(*[x[b] for x in X]), t[b]); l.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.); opt.step(); sch.step()
            v = logloss(yv, self.run(Xv)).mean(); print('   epoch', e + 1, round(v, 5), flush=True)
            if v < best: best, keep, self.ep = v, {k: q.clone() for k, q in self.net.state_dict().items()}, e + 1
        self.net.load_state_dict(keep); self.note = f'{sum(p.numel() for p in self.net.parameters()):,} weights, {self.ep} epochs'; return self
    def run(self, X):
        self.net.eval()
        with torch.no_grad(): return torch.cat([self.net(*[x[i:i + 8192] for x in X]).softmax(1) for i in range(0, len(X[0]), 8192)]).numpy()
    def proba(self, D): return np.concatenate([self.run(self.data(D.iloc[i:i + 200000])) for i in range(0, len(D), 200000)])
class MLPNet(nn.Module):
    def __init__(s, nn_, w=192): super().__init__(); s.e = nn.ModuleList(nn.Embedding(12, 6) for _ in CATS); s.f = nn.Sequential(nn.Linear(6 * len(CATS) + nn_, w), nn.GELU(), nn.LayerNorm(w), nn.Dropout(.15), nn.Linear(w, w), nn.GELU(), nn.LayerNorm(w), nn.Dropout(.15), nn.Linear(w, 3))
    def forward(s, c, n): return s.f(torch.cat([e(c[:, i]) for i, e in enumerate(s.e)] + [n], 1))
class MLP(Net):
    name = 'Multilayer perceptron'
    def build(self): return MLPNet(len(FEATS) - len(CATS))
SEQ = 14
def sequences(D, S):
    """the raw shots of the point before this one, newest last: kind*4+direction for each, 0 where there is none; S: all shots (kind, dir) with the row where each decision stands"""
    kd, at = S; r = at[D.index.values]; k = D.k.values; out = np.zeros((len(D), SEQ), np.int64)
    for j in range(1, SEQ + 1): ok = k - j >= 1; v = np.zeros(len(D), np.int64); v[ok] = kd[r[ok] - j]; out[:, SEQ - j] = v
    lefty = D.lefty.values == 1; d = out % 4; d2 = np.where(lefty[:, None] & (d == 1), 3, np.where(lefty[:, None] & (d == 3), 1, d)); return out - d + d2
class Seq(Net):
    batch, epochs = 1024, 6; raw = None
    # the sequence replaces what the tables hold about earlier shots; the rest stays
    LEFT = [c for c in CATS if c in ('kind', 'depth1', 'serve_dir', 'surface')]
    def cats(self, D): return torch.tensor(np.stack([D[c].values.astype(np.int64) for c in self.LEFT], 1))
    def data(self, D): return [torch.tensor(D[[f's{j}' for j in range(SEQ)]].values.astype(np.int64)), self.cats(D), self.nums(D)]
class GRUNet(nn.Module):
    def __init__(s, nn_, nc, w=96): super().__init__(); s.t = nn.Embedding(44, 24, padding_idx=0); s.g = nn.GRU(24, w, batch_first=True); s.e = nn.ModuleList(nn.Embedding(12, 6) for _ in range(nc)); s.f = nn.Sequential(nn.Linear(w + 6 * nc + nn_, 160), nn.GELU(), nn.LayerNorm(160), nn.Dropout(.15), nn.Linear(160, 96), nn.GELU(), nn.Linear(96, 3))
    def forward(s, q, c, n): _, h = s.g(s.t(q)); return s.f(torch.cat([h[0]] + [e(c[:, i]) for i, e in enumerate(s.e)] + [n], 1))
class GRU(Seq):
    name = 'Gated recurrent network'
    def build(self): return GRUNet(len(FEATS) - len(CATS), len(self.LEFT))
class TrNet(nn.Module):
    def __init__(s, nn_, nc, w=64): super().__init__(); s.t = nn.Embedding(44, w); s.p = nn.Parameter(torch.randn(SEQ, w) * .02); s.b = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 4, 128, .1, 'gelu', batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.e = nn.ModuleList(nn.Embedding(12, 6) for _ in range(nc)); s.f = nn.Sequential(nn.Linear(w + 6 * nc + nn_, 160), nn.GELU(), nn.LayerNorm(160), nn.Dropout(.15), nn.Linear(160, 96), nn.GELU(), nn.Linear(96, 3))
    def forward(s, q, c, n): x = s.b(s.t(q) + s.p, src_key_padding_mask=q == 0); return s.f(torch.cat([x[:, -1]] + [e(c[:, i]) for i, e in enumerate(s.e)] + [n], 1))
class TRF(Seq):
    name = 'Transformer'
    def build(self): return TrNet(len(FEATS) - len(CATS), len(self.LEFT))
ALL = [Shares, Table, Markov, NB, LR, KNN, Tree, RF, ET, HGB, XGB, LGB, CAT, EBM, MLP, GRU, TRF]
