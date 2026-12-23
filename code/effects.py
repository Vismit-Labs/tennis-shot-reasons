"""What the leading reasons say: how the forecast shifts when one factor is set to a value and everything else stays as it was, averaged over test shots. LightGBM and the GRU side by side."""
import json; from run_reasons import *
def main():
    scale(); T = pd.read_parquet(O + 'test.parquet'); r = np.random.default_rng(5); i = np.sort(r.permutation(np.flatnonzero((T.k.values >= 5) & np.isin(T.kind.values, (1, 2))))[:20000]); T = ready(T, i); X = T.iloc[i].reset_index(drop=True); del T; take = np.ones((len(X), 12), bool); out = {}
    def with_(**kw):
        Z = X.copy()
        for k, v in kw.items(): Z[k] = v
        if 'dir1' in kw: Z['s13'] = (Z.s13.values // 4) * 4 + kw['dir1']
        if 'dir2' in kw: Z['s12'] = (Z.s12.values // 4) * 4 + kw['dir2']
        if 'kind' in kw: Z['fore'] = int(kw['kind'] in (1, 3))
        return mix(Z, Z, take)
    S = {'Ball to his forehand side': dict(dir1=1), 'Ball to the middle': dict(dir1=2), 'Ball to his backhand side': dict(dir1=3), 'Forehand drive': dict(kind=1), 'Backhand drive': dict(kind=2), 'Own last shot to the forehand diagonal': dict(dir2=1), 'Own last shot to the middle': dict(dir2=2), 'Own last shot to the backhand diagonal': dict(dir2=3),
         'Break point against him': dict(bp_against=1, bp_for=0, me_pts=2, op_pts=3, server=1), 'Same score, no break point (40-30 up)': dict(bp_against=0, bp_for=0, me_pts=3, op_pts=2, server=1), 'Won the last five points': dict(last1=1., last5=1.), 'Lost the last five points': dict(last1=0., last5=0.), 'After five long rallies (60 shots)': dict(long1=12., long5=60.), 'After five short rallies (15 shots)': dict(long1=3., long5=15.), 'Late in a long match (300 shots hit)': dict(hits=300., ptno=230), 'Early in the match (30 shots hit)': dict(hits=30., ptno=20)}
    for n in ('LGB', 'GRU'):
        m = get(n); out[n] = {'as they were': m.proba(mix(X, X, take)).mean(0).tolist()}
        for k, v in S.items(): out[n][k] = m.proba(with_(**v)).mean(0).tolist()
        print(n); [print(f'  {k:42} ' + ' '.join(f'{100 * q:5.1f}' for q in v)) for k, v in out[n].items()]
    json.dump(out, open(O + 'effects.json', 'w'), indent=1, default=float)
if __name__ == '__main__': main()
