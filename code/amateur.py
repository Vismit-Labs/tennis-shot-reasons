"""Study B: the filmed rallies in the notation of the professional charts, and what each model expects off the same ball."""
import json, sys, itertools
import models as M; from models import *; from reasons import fitted, GN
EDGE = 8.23 * .2                     # the middle is the inner 40% of the singles court, as the charting guide says
code = lambda x: 0 if x is None or not np.isfinite(x) else (2 if abs(x) <= EDGE else (1 if x < 0 else 3))
def table():
    """one row per ball he answered; serve, score and conditions are left open and averaged over later"""
    R = pd.read_json(O + 'film_rows.json'); rows = []
    for _, r in R[R.best_aim.notna()].iterrows():
        g = R[(R.rally == r.rally)].sort_values('i').reset_index(drop=True); i = int(r.i); back = [g.iloc[i - j] if i - j >= 0 else None for j in range(1, 5)]
        kd = {'forehand': 1, 'backhand': 2}; q = dict(shot=int(r.shot), rally=int(r.rally), kind=kd[r.kind], fore=int(r.kind == 'forehand'), y=code(r.cross), k=i + 2, seen=bool(r.seen), open=int(r.open))
        for j, b in enumerate(back, 1): q[f'kind{j}'] = 0 if b is None else kd[b.kind]; q[f'dir{j}'] = 0 if b is None else code(b.cross)
        for f in ('x', 'y_', 'z', 'kmh', 'up', 'side', 'came', 'run', 'time', 'run_speed', 'hard', 'foe_x', 'best_aim', 'best_way', 'best_kmh', 'best_x', 'best_deep', 'best_in', 'best_win', 'played_in', 'played_win', 'gain', 'land_x', 'land_z', 'all'): q[f] = r['y'] if f == 'y_' else r[f]
        q['height'] = r['y']; q['coach'] = code(r.best_x * 11.885 / max(4, r.best_deep) if False else r.best_x); rows.append(q)
    D = pd.DataFrame(rows); D['dir1'] = D.dir1.replace(0, 2); return D
def spread(D, players, who=None, surface=0, year=2022, left=False):
    """every filmed ball under all the circumstances nobody wrote down (serve, side, score), each with its weight one over their number; `who`: a player's id, or None for the average"""
    out = []; grid = list(itertools.product((0, 1), (4, 5, 6), (0, 1))); k = D.k.values
    for sec, sd, ad in grid:
        Q = D.copy(); Q['server'] = k % 2; Q['second'] = sec; Q['serve_dir'] = sd; Q['ad'] = ad; Q['kind1'] = np.where(D.kind1 > 0, D.kind1, 1)     # the server hits shots 3, 5, 7 and so on
        for j in (2, 3, 4): Q[f'kind{j}'] = np.where(k - j == 1, 9, np.where(k - j < 1, 0, D[f'kind{j}'])); Q[f'dir{j}'] = np.where(k - j <= 1, 0, D[f'dir{j}'])      # the ball that opened the rally stands for the serve
        out.append(Q)
    Q = pd.concat(out, ignore_index=True)
    for c, v in dict(depth1=0, app1=0, net1=0, own_app=0, me_pts=1, op_pts=1, games=0, sets=0, bp_for=0, bp_against=0, gp=0, tb=0, last1=.5, last5=.5, long1=5, long5=25, hits=150, ptno=60, surface=surface, slam=0, bestof=3, year=year, habit_n=0, lefty=int(left), samehand=int(not left)).items(): Q[c] = v
    sit = Q.kind.values * 10 + Q.dir1.values; b = players.base[sit]
    for w in ('who', 'opp'):
        t = np.zeros((len(Q), 3))
        if w == 'who' and who is not None: t = players.tab['who'].reindex(int(who) * 1000 + sit).fillna(0).values
        p = (t + players.s * b) / (t.sum(1, keepdims=True) + players.s)
        for i in range(3): Q[f'{w}{i + 1}'] = p[:, i].astype(np.float32)
        v = players.w.reindex([int(who)]).fillna(0).values[0] if (w == 'who' and who is not None) else np.zeros(2); Q[f'{w}_str'] = np.float32((v[0] + 200 * .5) / (v[1] + 200))
    for i in range(3): Q[f'habit{i + 1}'] = np.float32([.38, .30, .32][i])
    # raw sequence for the networks: the feed takes the place of the ball before the first answer
    for j in range(1, SEQ + 1): Q[f's{SEQ - j}'] = 0 if j > 4 else np.where(Q[f'kind{j}'] == 9, 36 + Q['serve_dir'] - 3, np.where(Q[f'kind{j}'] > 0, Q[f'kind{j}'] * 4 + Q[f'dir{j}'], 0))
    return Q, len(grid)
def expects(m, D, players, who=None, own=None, **kw):
    """own: for every ball the counts of his own directions with this stroke from this side in his other rallies; they go in as what he has played today"""
    Q, n = spread(D, players, who, **kw)
    if own is not None:
        h = np.tile(own, (n, 1)); t = h.sum(1)
        for i, p in enumerate((.38, .30, .32)): Q[f'habit{i + 1}'] = ((h[:, i] + 4 * p) / (t + 4)).astype(np.float32)
        Q['habit_n'] = np.minimum(t, 60).astype(np.float32)
    return m.proba(Q).reshape(n, len(D), 3).mean(0)
if __name__ == '__main__':
    D = table(); D.to_pickle(O + 'amateur.pkl'); print(len(D), 'answered balls; direction known for', int((D.y > 0).sum())); print('he plays', D[D.y > 0].y.value_counts(normalize=True).round(2).to_dict(), 'the coach', D.coach.value_counts(normalize=True).round(2).to_dict()); print(pd.crosstab(D.dir1, D.y)); print(pd.crosstab(D.kind, D.y))
