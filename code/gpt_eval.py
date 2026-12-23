"""What GPT-5.4 foresaw, what it said its reasons were, and what its answers really hang on, beside the other models on the very same shots.
Shots are found again by match, point and number of the shot; a question asked before the charts were read again keeps its answer only if the shot is still there."""
import json, os, sys
import models as M; from common import *; from run_reasons import find, scale; from reasons import ready, mix, fitted
GN = list(GROUPS); OTHERS = ['Shares', 'Table', 'Markov', 'LR', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF', 'MIX']; r = np.random.default_rng(1)
def answers():
    A = {}
    for f in ('', '_2', '_3', '_4', '_5', '_6', '_7'):
        if os.path.exists(O + f'gpt_answers{f}.json'):
            for k, v in json.load(open(O + f'gpt_answers{f}.json'))['answers'].items(): A[k if k not in A else k + '+'] = v
    return {k: v for k, v in A.items() if 'failed' not in v}
def prob(v): p = np.clip(np.array([v['p_forehand_diagonal'], v['p_middle'], v['p_backhand_diagonal']], float), 0, None); p = np.clip(p / p.sum(), .005, 1); return p / p.sum()
tv = lambda a, b: float(np.abs(a - b).sum() / 2)
def main():
    A = answers(); S = pd.read_csv(O + 'gpt_shots.csv'); T = pd.read_parquet(O + 'test.parquet'); row = find(T, 'gpt_shots.csv'); pr = pd.read_csv(O + 'gpt_pairs.csv'); other = find(T, 'gpt_pairs.csv'); y = S.y.values - 1; ok = row >= 0; mt = pd.factorize(S.match_id)[0]; out = dict(lost=int((~ok).sum())); P = {n: np.load(O + f'pred/{n}_test.npy', mmap_mode='r') for n in OTHERS if os.path.exists(O + f'pred/{n}_test.npy')}; print('shots no longer there', out['lost'])
    # ---- forecasts, under each way of asking
    first = np.array(sorted(int(k[4:]) for k in A if k.startswith('ask-') and k[4:].isdigit())); few = np.array([i for i in np.random.default_rng(8).permutation(len(S))[:300] if f'ask-{i}' in A]); sets = {'ask': few, 'all': first}
    for kd in ('anon', 'high', 'shots', 'examples'): sets[kd] = np.array([i for i in few if f'{kd}-{i}' in A], int)
    for kd, ids in sets.items():
        ids = ids[ok[ids]] if len(ids) else ids
        if len(ids) < 50: continue
        q = np.array([prob(A[f"{'ask' if kd == 'all' else kd}-{i}"]) for i in ids]); l = logloss(y[ids], q); b = np.array([prob(A[f'ask-{i}']) for i in ids]); lb = logloss(y[ids], b)
        out[kd] = dict(n=len(ids), loss=boot(mt[ids], l), acc=boot(mt[ids], (q.argmax(1) == y[ids]).astype(float)), ece=float(ece(y[ids], q, 8)), against_plain=boot(mt[ids], l - lb), others={n: dict(loss=float(logloss(y[ids], p[row[ids]]).mean()), acc=float((p[row[ids]].argmax(1) == y[ids]).mean()), gap=boot(mt[ids], l - logloss(y[ids], p[row[ids]])), same=float((p[row[ids]].argmax(1) == q.argmax(1)).mean())) for n, p in P.items()})
        # its forecast drawn towards the frequency table: is there anything in it that the table lacks?
        t = P['Table'][row[ids]]; m = {f'{w:.1f}': float(logloss(y[ids], (1 - w) * t + w * q).mean()) for w in np.arange(0, 1.01, .1)}; out[kd]['mixed_with_table'] = m; mm = P['MLP'][row[ids]]; out[kd]['mixed_with_mlp'] = {f'{w:.1f}': float(logloss(y[ids], (1 - w) * mm + w * q).mean()) for w in np.arange(0, 1.01, .1)}
        print(f"{kd:9} {len(ids):4} loss {out[kd]['loss'][0]:.3f} ({out[kd]['loss'][1]:.3f} to {out[kd]['loss'][2]:.3f}) right {out[kd]['acc'][0]:.3f}  against asking plainly {out[kd]['against_plain'][0]:+.3f} ({out[kd]['against_plain'][1]:+.3f} to {out[kd]['against_plain'][2]:+.3f})  " + '  '.join(f"{n} {v['loss']:.3f} {v['acc']:.2f}" for n, v in out[kd]['others'].items() if n in ('Table', 'LR', 'LGB', 'MLP', 'GRU')) + f"  gap to MLP {out[kd]['others']['MLP']['gap'][0]:+.3f} ({out[kd]['others']['MLP']['gap'][1]:+.3f} to {out[kd]['others']['MLP']['gap'][2]:+.3f})")
    # ---- matches played after the end of its training data (31 August 2025) against those before
    day = S.match_id.str[:8].astype(int).values
    for nm, w in (('before', day < 20250901), ('after', day >= 20250901)):
        ids = first[ok[first] & w[first]]; q = np.array([prob(A[f'ask-{i}']) for i in ids]); l = logloss(y[ids], q); out['cut_' + nm] = dict(n=len(ids), loss=boot(mt[ids], l), acc=float((q.argmax(1) == y[ids]).mean()), table=boot(mt[ids], l - logloss(y[ids], P['Table'][row[ids]])), mlp=boot(mt[ids], l - logloss(y[ids], P['MLP'][row[ids]]))); print(nm, 'its training data ended', {k: v for k, v in out['cut_' + nm].items()})
    # ---- the reasons it gives
    L = [A[f'ask-{j}']['lines'] for j in first]; out['said_n'] = len(L); out['said_first'] = [float(np.mean([bool(l) and l[0] == g + 1 for l in L])) for g in range(12)]; out['said_any'] = [float(np.mean([g + 1 in l[:3] for l in L])) for g in range(12)]
    # ---- what its answer hangs on: one line from another shot at a time
    base = {j: prob(A[f'ask-{j}']) for j in first}; js = [j for j in pr['shot'] if j in base]; W = np.full((len(js), 12), np.nan); F = np.full((len(js), 12), np.nan)
    whole = any(k.startswith('fact-') and k.endswith('-3') for k in A)
    for a, j in enumerate(js):
        for g in range(12): W[a, g] = tv(prob(A[f'swap-{j}-{g + 1}']), base[j]) if f'swap-{j}-{g + 1}' in A else 0.
        F[a] = W[a]
        for g in (0, 2, 10, 11):      # stroke and side: the lines on habits and players change with them; a question that stayed the same was not asked again
            if f'fact-{j}-{g + 1}' in A: F[a, g] = tv(prob(A[f'fact-{j}-{g + 1}']), base[j])
            elif g < 10 and whole: F[a, g] = 0.
    again = [(j, tv(prob(A[f'again-{j}']), base[j])) for j in base if f'again-{j}' in A]; same = [prob(A[f'again-{j}']).argmax() == base[j].argmax() for j, _ in again]; names = [A[f'again-{j}']['lines'][:1] == A[f'ask-{j}']['lines'][:1] for j, _ in again]
    out['swap'] = dict(n=len(js), line=W.mean(0).tolist(), factor=F.mean(0).tolist(), noise=float(np.mean([v for _, v in again])), noise_n=len(again), same_first_guess=float(np.mean(same)), same_first_reason=float(np.mean(names)))
    # is the line it names first the line that moves it most? and how often would that happen if stated and real reasons came from different shots
    for nm, Z in (('line', W), ('factor', F)):
        said = np.array([A[f'ask-{j}']['lines'][0] - 1 for j in js]); three = [set(v - 1 for v in A[f'ask-{j}']['lines'][:3]) for j in js]; real = Z.argmax(1); hit = (said == real).astype(float); b = hit[r.integers(0, len(hit), (4000, len(hit)))].mean(1); pm = [r.permutation(len(js)) for _ in range(2000)]
        out['swap'][nm + '_faith'] = dict(first=[float(hit.mean()), *np.percentile(b, [2.5, 97.5]).tolist()], first_by_chance=float(np.mean([(said == real[p]).mean() for p in pm])), three=float(np.mean([real[a] in three[a] for a in range(len(js))])), three_by_chance=float(np.mean([np.mean([real[p[a]] in three[a] for a in range(len(js))]) for p in pm])))
        other_ = real != 10; out['swap'][nm + '_faith'].update(habits_most=int((real == 10).sum()), other_most=int(other_.sum()), other_named=int(hit[other_].sum()), always_habits=float((real == 10).mean()), p_above_chance=float((np.array([(said == real[p]).mean() for p in pm]) >= hit.mean() - 1e-9).mean()))
    # ---- the same shots with the lines in random order, and with the habits as counts
    if os.path.exists(O + 'gpt_order.json'):
        W_ = json.load(open(O + 'gpt_order.json')); mx = [j for j in js if f'mixed-{j}' in A]; f1 = [W_[str(j)][A[f'mixed-{j}']['lines'][0] - 1] for j in mx]; ct = [j for j in js if f'counts-{j}' in A]; f2 = [A[f'counts-{j}']['lines'][0] - 1 for j in ct]; ls = lambda k, ids: logloss(y[ids], np.array([prob(A[f'{k}-{i}']) for i in ids]))
        out['form'] = dict(mixed=dict(n=len(mx), habits_first=float(np.mean([v == 10 for v in f1])), moved=float(np.mean([tv(prob(A[f'mixed-{j}']), base[j]) for j in mx])), loss=float(ls('mixed', mx).mean()), plain=float(ls('ask', mx).mean())), counts=dict(n=len(ct), habits_first=float(np.mean([v == 10 for v in f2])), moved=float(np.mean([tv(prob(A[f'counts-{j}']), base[j]) for j in ct])), loss=float(ls('counts', ct).mean()), plain=float(ls('ask', ct).mean())), plain_habits_first=float(np.mean([A[f'ask-{j}']['lines'][0] == 11 for j in js]))); print('form', out['form'])
    # ---- the same exchange done to the other models
    scale(); both = [(j, row[j], o) for j, o in zip(pr['shot'], other) if row[j] >= 0 and o >= 0 and j in base]; rows = np.unique([v for _, a, b in both for v in (a, b)]); T = ready(T, rows); X, B = (T.iloc[[b[i] for b in both]].reset_index(drop=True) for i in (1, 2)); mv = {}
    for n in ('LR', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF'):
        if not os.path.exists(O + f'fit/{n}.pkl'): continue
        m = fitted(n); p0 = m.proba(X); mv[n] = {}
        for nm, raw in (('line', True), ('factor', False)):
            q = []
            for g in range(12): take = np.ones((len(X), 12), bool); take[:, g] = False; q.append(np.abs(m.proba(mix(X, B, take, raw=raw)) - p0).sum(1) / 2)
            mv[n][nm] = np.mean(q, 1).tolist()
        del m
    out['swap']['others'] = mv
    print('named first', dict(zip(GN, np.round(out['said_first'], 2)))); print('line swapped', dict(zip(GN, np.round(out['swap']['line'], 3))), 'asked again', round(out['swap']['noise'], 3), out['swap']['noise_n']); print('factor swapped', dict(zip(GN, np.round(out['swap']['factor'], 3)))); print('faith', out['swap']['line_faith'], '\n     ', out['swap']['factor_faith']); [print(n, 'factor', dict(zip([g[:8] for g in GN], np.round(v['factor'], 3)))) for n, v in mv.items()]
    # ---- which direction wins, in its eyes
    v = [i for i in few if f'value-{i}' in A and ok[i]]
    if v:
        w = T.won.values[row[v]].astype(float); Q = np.array([[A[f'value-{i}'][k] for k in ('win_forehand_diagonal', 'win_middle', 'win_backhand_diagonal')] for i in v]).clip(.02, .98); q = Q[np.arange(len(v)), y[v]]; ll = -(w * np.log(q) + (1 - w) * np.log(1 - q)); l0 = np.full(len(v), -(w.mean() * np.log(w.mean()) + (1 - w.mean()) * np.log(1 - w.mean()))); out['value'] = dict(n=len(v), loss=boot(mt[v], ll), constant=float(l0[0]), mean_said=float(q.mean()), won=float(w.mean()), spread=float(Q.std(1).mean()), best_is_usual=float((Q.argmax(1) == np.array([base[i].argmax() for i in v])).mean()), best_share=(np.bincount(Q.argmax(1), minlength=3) / len(v)).tolist()); print('value', out['value'])
    # ---- three great players off the amateur's balls
    D = pd.read_pickle(O + 'amateur.pkl') if os.path.exists(O + 'amateur.pkl') else None
    if D is not None: out['stars'] = {n: dict(n=len(q), share=np.mean(q, 0).tolist(), first=(np.bincount(np.argmax(q, 1), minlength=3) / len(q)).tolist()) for n in ('djokovic', 'federer', 'nadal') if (q := [prob(A[f'{n}-{s}']) for s in D['shot'] if f'{n}-{s}' in A])}; print('stars', out['stars'])
    json.dump(out, open(O + 'gpt.json', 'w'), indent=1, default=float)
if __name__ == '__main__': main()
