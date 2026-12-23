"""Study A2 on real shots, for every model: twelve factors exchanged one at a time over many shots (global), and Shapley values for single shots (local). One model in memory at a time."""
import sys, os, json, gc, time
import models as M; from models import *; from reasons import *
NAMES = ['Table', 'Markov', 'NB', 'LR', 'KNN', 'Tree', 'RF', 'ET', 'HGB', 'XGB', 'LGB', 'CAT', 'EBM', 'MLP', 'GRU', 'TRF']
N_GLOB, N_ASK, WALKS = 60000, 2000, 32
def find(T, f):
    """rows of T for shots kept as match, point and number of the shot (-1 when the shot is no longer there)"""
    p = pd.read_parquet(O + 'points.parquet', columns=['match_id', 'Pt']); q = p.iloc[T.point.values]; at = pd.Series(np.arange(len(T)), index=pd.MultiIndex.from_arrays([q.match_id.values, q.Pt.astype(str).values, T.k.values.astype(int)])); g = pd.read_csv(O + f); return at.reindex(pd.MultiIndex.from_arrays([g.match_id.values, g.Pt.astype(str).values, g.k.values.astype(int)])).fillna(-1).astype(int).values
def shots():
    """the same shots for every model: W for the global question, X to be explained, B to draw other shots from"""
    T = pd.read_parquet(O + 'test.parquet'); r = np.random.default_rng(21); w = np.sort(r.permutation(len(T))[:N_GLOB]); L = np.flatnonzero(T.k.values >= 5); j = L[r.permutation(len(L))]; asked = find(T, 'gpt_shots.csv') if os.path.exists(O + 'gpt_shots.csv') else np.array([], int); had = asked[asked >= 0]; new = j[~np.isin(j, had)]; x = np.sort(np.concatenate([had, new[:N_ASK - len(had)]])); b = new[N_ASK:N_ASK + 40000]; T = ready(T, np.unique(np.concatenate([w, x, b])))
    tgt = np.load(O + 'pred/MIX_test.npy')[x].argmax(1); W, X, B = (T.iloc[i].reset_index(drop=True) for i in (w, x, b)); X['row'] = x; num = pd.Series(np.arange(len(asked)), index=asked); X['gpt'] = num[num.index >= 0].reindex(x).fillna(-1).astype(int).values; X.to_parquet(O + 'asked.parquet'); np.save(O + 'asked_target.npy', tgt); return W, X, B, tgt
def scale(): A = pd.read_parquet(O + 'train.parquet', columns=[f for f in FEATS if f not in CATS]); set_scale(A)
def get(n):
    """a fitted model; k nearest neighbours is quick to build again and was not kept"""
    if n != 'KNN' or os.path.exists(O + 'fit/KNN.pkl'): return fitted(n)
    A, V = pd.read_parquet(O + 'train.parquet'), pd.read_parquet(O + 'val.parquet'); m = M.KNN().fit(A, A.y.values.astype(np.int64) - 1, V, V.y.values.astype(np.int64) - 1); pickle.dump(m, open(O + 'fit/KNN.pkl', 'wb')); return m
def local(n, m, X, B, tgt, tag='', seed=5):
    few = n == 'KNN'; i = np.arange(400) if few else np.arange(len(X)); P = 8 if few else 16 if n in ('RF', 'ET') else WALKS
    phi, b0, f1, se = shapley(m.proba, X.iloc[i], B, tgt[i], P=P, seed=seed); np.savez_compressed(O + f'pred/{n}{tag}_shap.npz', phi=phi.astype(np.float32), se=se.astype(np.float32), p=m.proba(X.iloc[i]).astype(np.float32), base=b0.astype(np.float32), full=f1.astype(np.float32))
def main(names):
    scale(); W, X, B, tgt = shots(); y = W.y.values.astype(int) - 1
    for n in names:
        t = time.time(); m = get(n); refit = '_s' in n; few = n in ('RF', 'ET', 'KNN'); N = 12000 if n == 'KNN' else 30000 if few else N_GLOB; Wg = W.iloc[:N].reset_index(drop=True); yg = y[:N]; base = logloss(yg, m.proba(Wg)); mt = Wg.match.values
        def rise(times, **kw): return [boot(mt, np.mean([logloss(yg, m.proba(shuffled(Wg, g, 100 * s + g, **kw))) - base for s in range(times)], 0), B=1000) for g in range(len(GN))]
        q = dict(name=m.name, base=float(base.mean()), n=N, groups=GN, rise=rise(1 if few or refit else 2))
        if not refit and n != 'KNN': q.update(raw=rise(1, raw=True), alike=rise(1, alike=True))
        json.dump(q, open(O + f'pred/{n}_global.json', 'w'), default=float); local(n, m, X, B, tgt)
        print(f'{n:7} {time.time() - t:5.0f} s  ' + '  '.join(f'{g[:14]} {v[0]:.4f}' for g, v in sorted(zip(GN, q['rise']), key=lambda z: -z[1][0])[:6]), flush=True); del m; gc.collect()
def again(names):
    """the same fitted model asked a second time, with other orders and other background shots: how much of a disagreement is only chance in the asking"""
    scale(); W, X, B, tgt = shots()
    for n in names: m = get(n); local(n, m, X, B.sample(frac=1, random_state=3).reset_index(drop=True), tgt, '_again', seed=77); print(n, 'asked again', flush=True)
if __name__ == '__main__': again(sys.argv[2:]) if sys.argv[1:2] == ['again'] else main(sys.argv[1:] or NAMES)
