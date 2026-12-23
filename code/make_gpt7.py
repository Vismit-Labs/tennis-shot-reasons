"""A last check on its reasons: does it name today's habits because they stand on line 11, or because that line gives three shares in the form of the answer? The same 80 shots with the lines in random order, and with the habits given as counts."""
from make_gpt import *; from run_reasons import find
if __name__ == '__main__':
    T = pd.read_parquet(O + 'test.parquet'); S = pd.read_csv(O + 'gpt_shots.csv'); pr = pd.read_csv(O + 'gpt_pairs.csv'); a = find(T, 'gpt_shots.csv')[pr['shot'].values]; num = lambda L: '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(L)); Q = []; order = {}; r = np.random.default_rng(77); q1 = json.load(open(O + 'gpt_questions.json'))
    for i, x in zip(pr['shot'].values, a):
        if x < 0: continue
        row = T.iloc[x]; L = lines(row); o = r.permutation(12); order[int(i)] = o.tolist(); Q.append(dict(id=f'mixed-{i}', kind='pro', text=num([L[j] for j in o])))
        n = row.habit_n; c = [int(round(row[f'habit{k}'] * (n + 4) - 4 * p)) for k, p in ((1, .38), (2, .30), (3, .32))] if n < 60 else None
        if n >= 1: L = list(L); L[10] = f'His habits today, with this stroke from this side: {c[0]} shots to the forehand diagonal, {c[1]} to the middle, {c[2]} to the backhand diagonal.' if c else f'His habits today, with this stroke from this side, in the last 60 shots: {round(60 * row.habit1)} to the forehand diagonal, {round(60 * row.habit2)} to the middle, {round(60 * row.habit3)} to the backhand diagonal.'
        Q.append(dict(id=f'counts-{i}', kind='pro', text=num(L)))
    json.dump(dict(heads=q1['heads'], schemas=q1['schemas'], questions=Q), open(O + '../gpt/gpt-questions-7.json', 'w')); json.dump(order, open(O + 'gpt_order.json', 'w')); print(len(Q)); print(Q[0]['text'][:700]); print(Q[1]['text'].split('\n')[10])
