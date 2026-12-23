"""The last round: the stroke and the side of the incoming ball exchanged as wholes, so that the lines on habits and players fit the new situation too."""
from make_gpt import *; from reasons import ready, mix, GN; from run_reasons import find
if __name__ == '__main__':
    T = pd.read_parquet(O + 'test.parquet'); S = pd.read_csv(O + 'gpt_shots.csv'); pr = pd.read_csv(O + 'gpt_pairs.csv'); a, b = find(T, 'gpt_shots.csv')[pr['shot'].values], find(T, 'gpt_pairs.csv'); ok = (a >= 0) & (b >= 0); T = ready(T, np.unique(np.concatenate([a[ok], b[ok]]))); num = lambda L: '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(L)); Q = []; q1 = json.load(open(O + 'gpt_questions.json'))
    for i, x, o in zip(pr['shot'].values[ok], a[ok], b[ok]):
        X, B = T.iloc[[x]].reset_index(drop=True), T.iloc[[o]].reset_index(drop=True); own = lines(X.iloc[0])
        for g in (0, 2):
            take = np.ones((1, len(GN)), bool); take[0, g] = False; M = mix(X, B, take); row = X.iloc[0].copy()
            for f in M.columns: row[f] = M[f].iloc[0]
            new = lines(row)
            if new != own: Q.append(dict(id=f'fact-{i}-{g + 1}', kind='pro', text=num(new)))
    json.dump(dict(heads=q1['heads'], schemas=q1['schemas'], questions=Q), open(O + '../gpt/gpt-questions-6.json', 'w')); print(len(Q), 'of', 2 * int(ok.sum()), 'changed'); print(num(own)); print('---'); print(Q[-1]['text'])
