"""A second round: does thinking longer help, does it lean on the players' names, and forty more shots with one line swapped at a time."""
import json, re
from make_gpt import *
if __name__ == '__main__':
    X, B = pick(); num = lambda L: '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(L)); ask = np.random.default_rng(8).permutation(len(X))[:N_ASK]; r = np.random.default_rng(9); Q = []
    def anon(L, row): L = list(L); L[11] = L[11].replace(PL[int(row.who)], 'a professional').replace(PL[int(row.opp)], 'another professional'); return L
    for i in ask: Q.append(dict(id=f'anon-{i}', kind='pro', text=num(anon(lines(X.iloc[i]), X.iloc[i]))))
    for i in ask[N_SWAP:2 * N_SWAP]:
        own, other = lines(X.iloc[i]), lines(B.iloc[int(r.integers(len(B)))])
        for g in range(12):
            if own[g] != other[g]: Q.append(dict(id=f'swap-{i}-{g + 1}', kind='pro', text=num(own[:g] + [other[g]] + own[g + 1:])))
    q1 = json.load(open(O + 'gpt_questions.json'))
    for q in q1['questions']:
        if q['id'].startswith('film-'): Q.append({**q, 'id': q['id'].replace('film-', 'filmagain-')})
    for i in ask: Q.append(dict(id=f'high-{i}', kind='pro', effort='high', text=num(lines(X.iloc[i]))))
    q1['questions'] = Q; json.dump(q1, open(O + '../gpt/gpt-questions-2.json', 'w')); print(len(Q)); print(Q[0]['text'].split('\n')[-1])
