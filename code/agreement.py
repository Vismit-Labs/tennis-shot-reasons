"""Do models that foresee the same thing give the same reason for it?

Two models are compared where they have the same first guess with nearly the same probability. All models were asked with the same random draws, so what differs between two answers comes from the models and not from the asking.
Three yardsticks stand beside the result: how often two models would name the same first factor by chance, how often the same kind of model does so after being trained again on other matches, and how large the error of a single answer is."""
import json, os, itertools
from common import *; from reasons import FAC, summed
GN = list(GROUPS); MAIN = ['LR', 'Tree', 'RF', 'ET', 'EBM', 'HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF']; TOP = ['HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF']; TREES = ['HGB', 'XGB', 'LGB', 'CAT']; NETS = ['MLP', 'GRU', 'TRF']
def get(n, cols=False):
    f = O + f"pred/{n}_{'cols' if cols else 'shap'}.npz"
    if not os.path.exists(f): return None
    z = np.load(f); return dict(phi=summed(z['phi']) if cols else z['phi'], raw=z['phi'], se=z['se'], p=z['p'])
def main():
    X = pd.read_parquet(O + 'asked.parquet'); tgt = np.load(O + 'asked_target.npy'); r = np.random.default_rng(2)
    def study(names, load, sub, top=lambda s: np.abs(s['phi']).argmax(1), K=12, B=1000):
        """names: models; load: how to get their answers; sub: which shots"""
        S = {n: load(n) for n in names}; S = {n: s for n, s in S.items() if s is not None and len(s['p']) == len(sub)}; t = tgt[sub]; i = np.arange(len(sub)); u, g = np.unique(X.match.values[sub], return_inverse=True); W = r.multinomial(len(u), np.full(len(u), 1 / len(u)), B)[:, g]; F = {n: top(s) for n, s in S.items()}; pt = {n: s['p'][i, t] for n, s in S.items()}; G1 = {n: s['p'].argmax(1) for n, s in S.items()}
        def pair(a, b, Fa=None, Fb=None): al = (G1[a] == G1[b]) & (np.abs(pt[a] - pt[b]) < .02); fa, fb = F[a] if Fa is None else Fa, F[b] if Fb is None else Fb; h = fa == fb; return dict(n=int(al.sum()), same=float(h[al].mean()), chance=float((np.bincount(fa[al], minlength=K) / al.sum()) @ (np.bincount(fb[al], minlength=K) / al.sum())), all=float(h.mean())), al, h
        P = {}; hits = {}
        for a, b in itertools.combinations(S, 2): P[f'{a}|{b}'], al, h = pair(a, b); hits[f'{a}|{b}'] = (al, h)
        def mean(keys, k='same'): return float(np.mean([P[q][k] for q in keys])) if keys else None
        def span(keys): v = [np.mean([(w * (hits[q][1] & hits[q][0])).sum() / max(1, (w * hits[q][0]).sum()) for q in keys]) for w in W]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        inside = lambda L: [q for q in P if all(m in L for m in q.split('|'))]; cross = [q for q in P if len(set(q.split('|')) & set(TREES)) == 1 and len(set(q.split('|')) & set(NETS)) == 1]; tp = inside(TOP); return dict(models=list(S), pairs=P, all=mean(list(P)), all_range=span(list(P)), lowest=min(v['same'] for v in P.values()), top=mean(tp), top_range=span(tp), top_models=[m for m in TOP if m in S], top_chance=mean(tp, 'chance'), trees=mean(inside(TREES)), nets=mean(inside(NETS)), trees_nets=mean(cross), first={n: (np.bincount(f, minlength=K) / len(f)).tolist() for n, f in F.items()}), S, F, G1, pt
    every = np.arange(len(X)); out = dict(shots=len(X)); A, S, F, G1, pt = study(MAIN, lambda n: get(n), every); out['factors'] = A
    # the same kind of model trained again on other matches, asked with the same draws
    def again_trained(load, sub, S, F, G1, pt, top):
        R = {}; t = tgt[sub]; i = np.arange(len(sub))
        for n in ('LR', 'LGB', 'CAT', 'MLP', 'GRU'):
            Q = [dict(F=F[n], G=G1[n], p=pt[n])] if n in S else []
            for q in (1, 2):
                s = load(f'{n}_s{q}')
                if s is not None and len(s['p']) == len(sub): Q.append(dict(F=top(s), G=s['p'].argmax(1), p=s['p'][i, t]))
            for a, b in itertools.combinations(range(len(Q)), 2): al = (Q[a]['G'] == Q[b]['G']) & (np.abs(Q[a]['p'] - Q[b]['p']) < .02); R[f'{n}|{a}{b}'] = dict(n=int(al.sum()), same=float((Q[a]['F'] == Q[b]['F'])[al].mean()), all=float((Q[a]['F'] == Q[b]['F']).mean()), gap=float(np.abs(Q[a]['p'] - Q[b]['p']).mean()))
        return R
    first = lambda s: np.abs(s['phi']).argmax(1); R = again_trained(lambda n: get(n), every, S, F, G1, pt, first); out['factors']['trained_again'] = R; top = [v['same'] for k, v in R.items() if k.split('|')[0] in TOP]; out['factors']['trained_again_mean'] = float(np.mean(top)) if top else None
    # how large is the error of one answer? the same fitted model asked twice with draws of its own; and what is left when both runs are put together
    T2 = {n: get(f'{n}_again') for n in TOP + ['LR']}; T2 = {n: s for n, s in T2.items() if s is not None and n in S}; tw = {n: float((first(s) == F[n]).mean()) for n, s in T2.items()}; both = {n: np.abs(S[n]['phi'] + T2[n]['phi']).argmax(1) for n in T2 if n in TOP}; bp = []
    for a, b in itertools.combinations(both, 2): al = (G1[a] == G1[b]) & (np.abs(pt[a] - pt[b]) < .02); bp.append(float((both[a] == both[b])[al].mean()))
    def clear(s): f = np.sort(np.abs(s['phi']), 1); o = np.argsort(-np.abs(s['phi']), 1); i = np.arange(len(o)); return (f[:, -1] - f[:, -2]) > 2 * np.hypot(s['se'][i, o[:, 0]], s['se'][i, o[:, 1]])
    C1 = {n: clear(s) for n, s in S.items()}; cl = []
    for a, b in itertools.combinations([n for n in TOP if n in S], 2): al = (G1[a] == G1[b]) & (np.abs(pt[a] - pt[b]) < .02); k = al & C1[a] & C1[b]; cl.append((float((F[a] == F[b])[k].mean()), float(k.sum() / al.sum())))
    out['factors'].update(asked_twice=tw, asked_twice_mean=float(np.mean([v for n, v in tw.items() if n in TOP])) if tw else None, two_runs_together=float(np.mean(bp)) if bp else None, clear=float(np.mean([c[0] for c in cl])), clear_share=float(np.mean([c[1] for c in cl])))
    use = [n for n in TOP if n in S]; K_ = np.stack([F[n] for n in use], 1); g = np.stack([G1[n] for n in use], 1); same = (g == g[:, :1]).all(1); k = np.array([len(set(f)) for f in K_]); out['factors']['distinct'] = (np.bincount(k[same], minlength=len(use) + 1) / same.sum()).tolist()
    # column by column, on every second shot
    f = [n for n in MAIN if os.path.exists(O + f'pred/{n}_cols.npz')]
    if f:
        at = np.load(O + f'pred/{f[0]}_cols.npz')['at']; one = lambda s: np.abs(s['raw']).argmax(1); C, SC, FC, GC, PC = study(MAIN, lambda n: get(n, True), at, top=one, K=len(FEATS)); M, _, FM, _, _ = study(MAIN, lambda n: get(n, True), at); half = lambda n: (lambda s: None if s is None else dict(phi=s['phi'][at], raw=s['raw'][at], se=s['se'][at], p=s['p'][at]))(get(n)); H, _, FH, _, _ = study([n for n in MAIN if n in SC], half, at)
        out['columns'] = dict(shots=len(at), columns=len(FEATS), single=C, summed=M, factors_same_models=H, summed_is_factor={n: float((FM[n] == FH[n]).mean()) for n in FM}, single_trained_again=again_trained(lambda n: get(n, True), at, SC, FC, GC, PC, one), asked_twice={n: float((one(s) == FC[n]).mean()) for n in SC if (s := get(f'{n}_again', True)) is not None}); q = [v['same'] for k, v in out['columns']['single_trained_again'].items() if k.split('|')[0] in TOP]; out['columns']['single_trained_again_mean'] = float(np.mean(q)) if q else None; top_ = np.argsort(-np.mean([C['first'][n] for n in C['first']], 0))[:6]; out['columns']['top_columns'] = {FEATS[j]: float(np.mean([C['first'][n][j] for n in C['first']])) for j in top_}
    json.dump(out, open(O + 'agreement.json', 'w'), indent=1, default=float); a = out['factors']; print('whole factors: seven best', round(a['top'], 3), a['top_range'], 'chance', round(a['top_chance'], 3), 'all', round(a['all'], 3), 'trees', a['trees'], 'nets', a['nets'], 'between', a['trees_nets']); print('  trained again', a['trained_again_mean'], 'asked twice', a['asked_twice_mean'], 'two runs together', a['two_runs_together'], 'clear', a['clear'], 'of', a['clear_share']); print('  first', {n: dict(zip([g[:8] for g in GN], np.round(v, 2))) for n, v in list(a['first'].items())[-2:]})
    if 'columns' in out: c = out['columns']; print('single columns: best', c['single']['top'], 'chance', c['single']['top_chance'], 'all', c['single']['all'], '; summed', c['summed']['top'], 'chance', c['summed']['top_chance'], '; whole factors, same models', c['factors_same_models']['top'], '; trained again', c['single_trained_again_mean'], 'twice', c['asked_twice']); print('  first columns', c['top_columns'], 'summed is the factor', np.mean(list(c['summed_is_factor'].values())), 'players first when summed', np.mean([v[11] for v in c['summed']['first'].values()]))
if __name__ == '__main__': main()
