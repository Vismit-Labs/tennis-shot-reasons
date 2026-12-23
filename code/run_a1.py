"""Fits every model on the same training shots and keeps its probabilities for the tuning year and the test years."""
import sys, json, time, pickle, os
import models as M; from models import *
A, V = pd.read_parquet(O + 'train.parquet'), pd.read_parquet(O + 'val.parquet'); y, yv = A.y.values.astype(np.int64) - 1, V.y.values.astype(np.int64) - 1; set_scale(A); os.makedirs(O + 'pred', exist_ok=True); os.makedirs(O + 'fit', exist_ok=True)
want = sys.argv[1:]; Te = None
for C in ALL:
    if want and C.__name__ not in want: continue
    t = time.time(); m = C(); print(C.name, flush=True); m.fit(A, y, V, yv); fit = time.time() - t; t = time.time(); pv = m.proba(V)
    if Te is None: Te = pd.read_parquet(O + 'test.parquet')
    if C is KNN: # half the machine's memory and an hour otherwise
        i = np.sort(np.random.default_rng(3).permutation(len(Te))[:200000]); pt = np.full((len(Te), 3), np.nan, np.float32); pt[i] = m.proba(Te.iloc[i])
    else: pt = m.proba(Te).astype(np.float32)
    run = time.time() - t; np.save(O + f'pred/{C.__name__}_val.npy', pv.astype(np.float32)); np.save(O + f'pred/{C.__name__}_test.npy', pt); json.dump(dict(name=C.name, fit=round(fit, 1), run=round(run, 1), note=getattr(m, 'note', '')), open(O + f'pred/{C.__name__}.json', 'w'))
    if C is not KNN:
        try: pickle.dump(m, open(O + f'fit/{C.__name__}.pkl', 'wb'))
        except Exception as e: print('   not kept:', type(e).__name__, str(e)[:80])
    print('   tuning year', round(logloss(yv, pv).mean(), 5), 'fit', round(fit), 's, predict', round(run), 's', getattr(m, 'note', ''), flush=True)
