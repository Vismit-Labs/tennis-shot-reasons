"""Study A4: how foreseeable each great player is, what his choice hangs on, and how his choice compares with the direction that wins most.
Five parts by match; a shot is always judged by a model that has not seen the match."""
import json, gc, time, sys
import lightgbm as lgb; import models as M; from models import *; from reasons import mix, shuffled, GN, set_players, set_history, HIST
import value as VA
PLN = pd.read_csv(O + 'players.csv').set_index('id').name
BIG = ['Novak Djokovic', 'Roger Federer', 'Rafael Nadal']
def top(D, k=60): c = D.groupby('who').match.nunique(); return c[c >= k].sort_values(ascending=False)
KEEP = ['match', 'point', 'who', 'opp', 'won', 'y', 'k', 'year', 'hitter', 'kind', 'dir1']
def part(k):
    """one of five parts by match: trained on the other four, asked about this one. In a process of its own, because the tables are large"""
    t = time.time(); own = {'who1', 'who2', 'who3', 'opp1', 'opp2', 'opp3', 'who_str', 'opp_str'}; D = pd.read_parquet(O + 'decisions.parquet', columns=list(dict.fromkeys(KEEP + [f for f in FEATS if f not in own])), filters=[('year', '>=', 1995)]).reset_index(drop=True); T = top(D); ids = T.index.values; u = np.unique(D.match.values); f = dict(zip(u, np.random.default_rng(0).integers(0, 5, len(u)))); fold = D.match.map(f).values
    P = Players(D.loc[fold != k, ['match', 'point', 'who', 'opp', 'won', 'y', 'kind', 'dir1']]); s = sample_matches(D.loc[fold != k, ['match', 'k']], 900000, seed=k).index; a = P.add(D.loc[s], True); ya = a.y.values.astype(int) - 1; Xa = a[FEATS].values.astype(np.float32); del a; te = np.flatnonzero((fold == k) & D.who.isin(ids).values); b = P.add(D.iloc[te], False); yb = b.y.values.astype(int) - 1; gc.collect()
    kw = dict(n_estimators=420, learning_rate=.05, num_leaves=47, min_child_samples=150, subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=5, n_jobs=2, random_state=k, verbose=-1); m = lgb.LGBMClassifier(**kw).fit(Xa, ya, categorical_feature=[FEATS.index(c) for c in CATS]); p = m.predict_proba(b[FEATS].values.astype(np.float32))
    # without anything about who plays: neither the hitter's own shares nor the opponent's, nor today's habits; same number of trees
    no = [x for x in FEATS if x not in GROUPS['Players'] + GROUPS['Habits in this match']]; m0 = lgb.LGBMClassifier(**kw).fit(Xa[:, [FEATS.index(x) for x in no]], ya, categorical_feature=[no.index(c) for c in CATS]); p0 = m0.predict_proba(b[no].values.astype(np.float32)); n = np.zeros((10, 4, 3)) + 1; np.add.at(n, (Xa[:, FEATS.index('kind')].astype(int), Xa[:, FEATS.index('dir1')].astype(int), ya), 1); tab = (n / n.sum(2, keepdims=True))[b.kind.values, b.dir1.values]; del Xa, m0; gc.collect()
    pd.DataFrame(dict(match=b.match.values, who=b.who.values, opp=b.opp.values, year=b.year.values, surface=b.surface.values, kind=b.kind.values, dir1=b.dir1.values, dir2=b.dir2.values, k=b.k.values, y=yb + 1, l=logloss(yb, p), l0=logloss(yb, p0), lt=logloss(yb, tab), hit=(p.argmax(1) == yb), p1=p[:, 0], p2=p[:, 1], p3=p[:, 2])).to_parquet(O + f'a4_part_{k}.parquet')
    want = [i for i in ids if PLN[i] in BIG + ['Carlos Alcaraz', 'Jannik Sinner', 'Andy Murray', 'Daniil Medvedev', 'Pete Sampras', 'Andre Agassi']]; g = pd.concat([x.sample(min(len(x), 6000), random_state=1) for _, x in b[b.who.isin(want)].groupby('who')]); del b; HIST.clear(); set_players(P); g = g.assign(hid=set_history(D, g.index.values)).reset_index(drop=True)
    for j in range(SEQ): g[f's{j}'] = 0
    y = g.y.values.astype(int) - 1; pr = lambda Z: m.predict_proba(Z[FEATS].values.astype(np.float32)); base = logloss(y, pr(g)); out = {}
    for q in range(len(GN)):
        r = logloss(y, pr(shuffled(g, q, q))) - base
        for i in np.unique(g.who): z = (g.who.values == i); out.setdefault(PLN[i], {})[GN[q]] = (float(r[z].sum()), int(z.sum()))
    json.dump(out, open(O + f'a4_part_{k}.json', 'w')); print('  part', k, len(yb), round(logloss(yb, p).mean(), 4), round(time.time() - t), 's', flush=True)
def choice():
    import subprocess
    for k in range(5):
        if not os.path.exists(O + f'a4_part_{k}.json'): subprocess.run([sys.executable, 'run_players.py', 'part', str(k)], check=True)
    R = pd.concat([pd.read_parquet(O + f'a4_part_{k}.parquet') for k in range(5)]); glob = {}; out = {}
    for k in range(5):
        for n, v in json.load(open(O + f'a4_part_{k}.json')).items(): [glob.setdefault(n, {}).setdefault(g, []).append(q) for g, q in v.items()]
    for i, x in R.groupby('who'):
        mt = x.match.values; out[PLN[i]] = dict(matches=int(x.match.nunique()), shots=len(x), loss=boot(mt, x.l.values, B=800), gain_table=boot(mt, (x['lt'] - x.l).values, B=800), gain_self=boot(mt, (x.l0 - x.l).values, B=800), acc=boot(mt, x.hit.values.astype(float), B=800), middle=float((x.y == 2).mean()), factors={g: float(sum(a for a, _ in v) / sum(n for _, n in v)) for g, v in glob.get(PLN[i], {}).items()})
    json.dump(out, open(O + 'a4.json', 'w'), indent=1, default=float); o = sorted(out.items(), key=lambda q: q[1]['loss'][0]); [print(f"{n:24} {v['matches']:4} matches  loss {v['loss'][0]:.4f}  right {v['acc'][0] * 100:.1f}%  over the table {v['gain_table'][0]:.4f}  from knowing who {v['gain_self'][0]:.4f}") for n, v in o]
def best():
    t = time.time(); D = load(); names = BIG + ['Carlos Alcaraz', 'Jannik Sinner', 'Andy Murray', 'Daniil Medvedev', 'Pete Sampras', 'Andre Agassi', 'Stan Wawrinka', 'David Ferrer', 'Juan Martin Del Potro']; ids = [i for i in PLN.index if PLN[i] in names]
    D = D[(D.year >= 1995) & (D.who.isin(ids) | D.opp.isin(ids)) & D.kind.isin([1, 2]) & (D.net1 == 0) & (D.app1 == 0) & D.kind1.isin([1, 2, 3, 4])].reset_index(drop=True); print(len(D), 'baseline drives', D.match.nunique(), 'matches', flush=True); E, Q, fold = VA.crossfit(D, rounds=300); np.savez_compressed(O + 'a4_fits.npz', E=E.astype(np.float32), Q=Q.astype(np.float32)); y = D.y.values.astype(int) - 1; w = D.won.values.astype(float); eye = np.eye(3); b = Q.argmax(1); g = Q.max(1) - Q[np.arange(len(D)), y]; s = VA.dr_if(D, E, Q, .01); out = {}
    for i in ids:
        z = D.who.values == i; mt = D.match.values[z]; q = dict(shots=int(z.sum()), matches=int(len(np.unique(mt))), won=float(w[z].mean()), gap=boot(mt, s[z], B=1000), agree=float((b[z] == y[z]).mean()), left=float(g[z].mean()), sit={})
        for kd in (1, 2):
            for d1 in (1, 2, 3): v = z & (D.kind.values == kd) & (D.dir1.values == d1); q['sit'][f'{kd}{d1}'] = dict(n=int(v.sum()), share=[float((y[v] == a).mean()) for a in range(3)], best=[float((b[v] == a).mean()) for a in range(3)], won=[float(w[v][y[v] == a].mean()) for a in range(3)])
        out[PLN[i]] = q; print(f"{PLN[i]:24} {q['matches']:4} matches {q['shots']:7} drives  won {q['won'] * 100:.1f}%  same direction as the value model {q['agree'] * 100:.0f}%  could gain {q['gap'][0] * 100:+.2f} ({q['gap'][1] * 100:+.2f} to {q['gap'][2] * 100:+.2f}) points in 100 shots", flush=True)
    json.dump(out, open(O + 'a4_value.json', 'w'), indent=1, default=float); print(round(time.time() - t), 's')
if __name__ == '__main__': part(int(sys.argv[2])) if sys.argv[1:2] == ['part'] else [globals()[f]() for f in (sys.argv[1:] or ['choice', 'best'])]
