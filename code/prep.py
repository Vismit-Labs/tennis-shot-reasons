"""One training sample, the tuning year and the test years, with the players' shares and the raw sequences; saved once for all models."""
from common import *; from features import KIND; import time
if __name__ == '__main__':
    t = time.time(); D = load(); tr = D[D.year <= 2021]; P = Players(tr); a = P.add(sample_matches(tr, 600000), True); v = P.add(D[D.year == 2022], False); te = P.add(D[D.year >= 2023], False)
    s = pd.read_parquet(O + 'shots.parquet', columns=['point', 'k', 'type', 'dir']); ty = s.type.values.astype(int); kd = np.where(ty >= 0, KIND[ty], 0) * 4 + s.dir.values; kd[s.k.values == 1] = 36 + np.clip(s.dir.values[s.k.values == 1] - 3, 0, 3)   # serve: its own four signs
    key = s.point.values.astype(np.int64) * 200 + s.k.values; at = np.searchsorted(key, D.point.values.astype(np.int64) * 200 + D.k.values)
    SEQ = 14
    for X in (a, v, te):
        r = at[X.index.values]; k = X.k.values; lefty = X.lefty.values == 1
        for j in range(1, SEQ + 1):
            ok = k - j >= 1; q = np.zeros(len(X), np.int16); q[ok] = kd[r[ok] - j]; d = q % 4; rally = q < 36; f = lefty & rally; q = np.where(f & (d == 1), q + 2, np.where(f & (d == 3), q - 2, q)); X[f's{SEQ - j}'] = q.astype(np.int8)
    for n, X in (('train', a), ('val', v), ('test', te)): X.reset_index(drop=True).to_parquet(O + f'{n}.parquet'); print(n, len(X), X.match.nunique())
    print(round(time.time() - t), 's')
