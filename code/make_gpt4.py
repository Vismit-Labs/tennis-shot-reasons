"""A fourth round. (1) The habits and the players exchanged as wholes: the other man's shares are worked out again for this stroke from this side, so that the line fits the shot. (2) Every one of the 300 shots asked twice. (3) The same 300 with 24 worked examples from earlier years in front."""
from make_gpt import *; from reasons import ready, mix, GN
if __name__ == '__main__':
    T = pd.read_parquet(O + 'test.parquet'); X, B = pick(); key = lambda D: D.point.values.astype(np.int64) * 200 + D.k.values; pos = pd.Series(np.arange(len(T)), index=key(T)); xi, bi = pos.loc[key(X)].values, pos.loc[key(B)].values; assert (T.y.values[xi] == X.y.values).all()
    T = ready(T, np.unique(np.concatenate([xi, bi]))); X, B = T.iloc[xi].reset_index(drop=True), T.iloc[bi].reset_index(drop=True); del T; gc.collect(); num = lambda L: '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(L)); Q = []; q1 = json.load(open(O + 'gpt_questions.json')); heads, schemas = q1['heads'], q1['schemas']
    pairs = []; r = np.random.default_rng(8); ask = r.permutation(len(X))[:N_ASK]; pairs += [(i, int(r.integers(len(B)))) for i in ask[:N_SWAP]]; r = np.random.default_rng(9); pairs += [(i, int(r.integers(len(B)))) for i in ask[N_SWAP:2 * N_SWAP]]; pd.DataFrame(pairs, columns=['shot', 'other']).to_parquet(O + 'gpt_pairs.parquet')
    for i, b in pairs:
        own = lines(X.iloc[i])
        for g in (10, 11):
            take = np.ones((1, len(GN)), bool); take[0, g] = False; M = mix(X.iloc[[i]].reset_index(drop=True), B.iloc[[b]].reset_index(drop=True), take); row = X.iloc[i].copy()
            for f in M.columns: row[f] = M[f].iloc[0]
            new = lines(row); assert [a == c for a, c in zip(own, new)].count(False) <= 1 and new[:10] == own[:10], (own, new); Q.append(dict(id=f'fact-{i}-{g + 1}', kind='pro', text=num(new)))
    for i in ask[N_SWAP + N_AGAIN:]: Q.append(dict(id=f'again-{i}', kind='pro', text=num(lines(X.iloc[i]))))
    for i in ask[:N_SWAP]: Q.append(dict(id=f'again-{i}', kind='pro', text=num(lines(X.iloc[i]))))
    A = pd.read_parquet(O + 'train.parquet'); A = A[A.k >= 5].sample(24, random_state=12); say = {1: 'the corner diagonally opposite his forehand side', 2: 'the middle', 3: 'the corner diagonally opposite his backhand side'}
    heads['examples'] = heads['pro'] + '\n\nHere are 24 moments from earlier years, each with the direction that was played.\n\n' + '\n\n'.join(f'Example {n + 1}\n' + num(lines(a)) + f'\nHe sent it to {say[int(a.y)]}.' for n, (_, a) in enumerate(A.iterrows())); schemas['examples'] = schemas['pro']
    for i in ask: Q.append(dict(id=f'examples-{i}', kind='examples', text=num(lines(X.iloc[i]))))
    json.dump(dict(heads=heads, schemas=schemas, questions=Q), open(O + '../gpt/gpt-questions-4.json', 'w')); print(len(Q), 'questions', len(heads['examples']), 'letters of examples', A.y.value_counts().to_dict()); i, b = pairs[0]; print(lines(X.iloc[i])[10]); print(lines(B.iloc[b])[10]); print(Q[0]['text'].split('\n')[10]); print(lines(X.iloc[i])[11]); print(Q[1]['text'].split('\n')[11])
