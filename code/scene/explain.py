"""Two single shots for the pictures: where every model expects the ball, and which factors speak for or against that direction. explain.py <row of asked.parquet> <filmed shot>"""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amateur import *; from run_reasons import *; from gpt_eval import answers
N = ['LR', 'Tree', 'RF', 'ET', 'EBM', 'HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF']; D_ = O + 'scene_'
def pro(i):
    X = pd.read_parquet(O + 'asked.parquet'); t = int(np.load(O + 'asked_target.npy')[i]); x = X.iloc[i]; PL = pd.read_csv(O + 'players.csv').set_index('id').name; a = answers()[f'ask-{int(x.gpt)}']; q = next(v for v in json.load(open(O + 'gpt_questions.json'))['questions'] if v['id'] == f'ask-{int(x.gpt)}')
    M = {n: (lambda z: dict(p=z['p'][i].tolist(), phi=z['phi'][i].tolist()))(np.load(O + f'pred/{n}_shap.npz')) for n in N}; g = np.array([a['p_forehand_diagonal'], a['p_middle'], a['p_backhand_diagonal']], float)
    json.dump(dict(row=int(i), target=t, played=int(x.y) - 1, models=M, gpt=dict(p=(g / g.sum()).tolist(), answer=a), text=q['text'], who=PL[x.who], opp=PL[x.opp], year=int(x.year), groups=GN), open(D_ + 'pro_why.json', 'w'), indent=1, default=float); print(q['text']); print(a, 'played', x.y)
def me(shot):
    scale(); W, X, B, tgt = shots(); tr = pd.read_parquet(O + 'decisions.parquet', columns=['who', 'opp', 'kind', 'dir1', 'y', 'won', 'match', 'point', 'year'], filters=[('year', '<=', 2021)]); P = Players(tr); del tr; D = pd.read_pickle(O + 'amateur.pkl'); d = D[D['shot'] == shot]; Q, n = spread(d, P, None); HIST['h'] = np.concatenate([HIST['h'], np.zeros((1,) + HIST['h'].shape[1:], HIST['h'].dtype)]); Q['who'] = Q['opp'] = 10 ** 7; Q['hid'] = len(HIST['h']) - 1; M = {}; m = {k: get(k) for k in N}
    p = {k: v.proba(Q).mean(0) for k, v in m.items()}; t = int(np.mean(list(p.values()), 0).argmax())
    for k, v in m.items(): phi = shapley(v.proba, Q, B, np.full(len(Q), t), P=16 if k in ('RF', 'ET') else 32, seed=5)[0].mean(0); M[k] = dict(p=p[k].tolist(), phi=phi.tolist()); print(k, np.round(p[k], 2), GN[int(np.abs(phi).argmax())], flush=True)
    a = json.load(open(O + 'gpt_answers.json'))['answers'][f'film-{shot}']; r = next(r for r in json.load(open(O + 'film_rows.json')) if r.get('shot') == shot); c = next(c for c in json.load(open(O + 'gpt_coach.json')) if c['kind'] == 'film' and c['shot'] == shot); S = json.load(open(O + 'coach_depth.json'))['sims']; same = float(np.mean([next(b for b in s['balls'] if b[0] == shot)[3] == r['best_aim'] for s in S]))
    json.dump(dict(shot=shot, target=t, played=int(d.y.iloc[0]) - 1, open=int(d.open.iloc[0]), models=M, gpt=dict(answer=a, flown=c), film=r, coach_same=same, groups=GN), open(D_ + 'me_why.json', 'w'), indent=1, default=float); print('played', d.y.iloc[0], 'coach', r['best_aim'], same, a)
if __name__ == '__main__': pro(int(sys.argv[1])); me(int(sys.argv[2]))
