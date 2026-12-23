"""From rows of shots to one table of decisions: every rally shot from the server's first groundstroke on, with what was known before it."""
import os, numpy as np, pandas as pd, time
O = os.environ.get('TENNIS_OUT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out/'); TYPES = 'fbrsvzopuylmhijktq'; T = {c: i for i, c in enumerate(TYPES)}
# what kind of shot: 0 none, 1 forehand drive, 2 backhand drive, 3 forehand slice, 4 backhand slice, 5 drop shot, 6 lob, 7 at the net, 8 other
KIND = np.zeros(20, np.int8); 
for c, v in dict(f=1, b=2, r=3, s=4, u=5, y=5, l=6, m=6, v=7, z=7, o=7, p=7, h=7, i=7, j=7, k=7, t=8, q=8).items(): KIND[T[c]] = v
KINDS = ['none', 'forehand drive', 'backhand drive', 'forehand slice', 'backhand slice', 'drop shot', 'lob', 'at the net', 'other']
FORE = np.zeros(20, np.int8)
for c in 'frulvohj': FORE[T[c]] = 1
PT = {'0': 0, '15': 1, '30': 2, '40': 3, 'AD': 4}

def build():
    t0 = time.time(); m = pd.read_parquet(O + 'matches.parquet').drop_duplicates('match_id', keep='last').set_index('match_id'); p = pd.read_parquet(O + 'points.parquet'); s = pd.read_parquet(O + 'shots.parquet')
    # ---- points
    mids = p.match_id.values; codes, uniq = pd.factorize(mids); M = m.loc[uniq]
    date = pd.to_numeric(M['Date'], errors='coerce').fillna(0).astype(int).values; year = date // 10000
    hand = np.stack([(M['Pl 1 hand'].fillna('R').str.upper().str[0] == 'L').values, (M['Pl 2 hand'].fillna('R').str.upper().str[0] == 'L').values], 1)
    name = np.stack([M['Player 1'].fillna('?').str.strip().values, M['Player 2'].fillna('?').str.strip().values], 1)
    h = pd.DataFrame(dict(name=name.ravel(), left=hand.ravel())).groupby('name').left.mean(); own = h.reindex(name.ravel()).values.reshape(name.shape); hand = np.where(own == .5, hand, own > .5)      # charters sometimes note the wrong hand: the one on most of his charts counts
    surf = M['Surface'].fillna('').str.lower(); surf = np.select([surf.str.contains('clay'), surf.str.contains('grass'), surf.str.contains('carpet')], [1, 2, 3], 0)
    tour = M['Tournament'].fillna(''); slam = tour.str.contains('Australian Open|Roland Garros|French Open|Wimbledon|US Open', regex=True).values & ~tour.str.contains('Q|CH|Challenger', regex=True).values
    pts = p['Pts'].str.split('-', expand=True); a, b = pts[0].map(PT), pts[1].map(PT)
    g1, g2 = pd.to_numeric(p['Gm1'], errors='coerce').fillna(0).values, pd.to_numeric(p['Gm2'], errors='coerce').fillna(0).values
    tb = (g1 == g2) & (g1 >= 6) & ((p['TbSet'].isin(['1', '1.0', 'True', 'TRUE'])).values | a.isna().values | b.isna().values)
    A = np.where(tb, pd.to_numeric(pts[0], errors='coerce'), a).astype(float); B = np.where(tb, pd.to_numeric(pts[1], errors='coerce'), b).astype(float); A, B = np.nan_to_num(A), np.nan_to_num(B)
    svr = pd.to_numeric(p['Svr'], errors='coerce').fillna(1).astype(int).values; win = pd.to_numeric(p['PtWinner'], errors='coerce').fillna(0).astype(int).values
    s1, s2 = pd.to_numeric(p['Set1'], errors='coerce').fillna(0).values, pd.to_numeric(p['Set2'], errors='coerce').fillna(0).values
    P = pd.DataFrame(dict(match=codes, svr=svr, win=win, sp=A, rp=B, tb=tb, g1=g1, g2=g2, s1=s1, s2=s2))
    P['bp'] = (~tb) & (((B == 3) & (A < 3)) | (B == 4)); P['gp'] = (~tb) & (((A == 3) & (B < 3)) | (A == 4)); P['ad'] = ((A + B) % 2).astype(int)
    P['no'] = P.groupby('match').cumcount()
    # how the last points went, seen from player 1
    w1 = (win == 1).astype(float); g = pd.Series(w1).groupby(codes)
    P['last1'] = g.shift(1).fillna(.5).values; P['last5'] = g.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean()).fillna(.5).values
    # how much both have hit so far
    n = s.groupby('point').size().reindex(range(len(p)), fill_value=0).values; gl = pd.Series(n.astype(float)).groupby(codes)
    P['long1'] = gl.shift(1).fillna(0).values; P['long5'] = gl.transform(lambda x: x.shift(1).rolling(5, min_periods=1).sum()).fillna(0).values; P['hitsofar'] = (gl.cumsum() - n).values / 2
    print('points ready', round(time.time() - t0), 's', len(P), 'matches', len(uniq))
    # ---- shots
    pt, k, h = s.point.values, s.k.values.astype(int), s.hitter.values.astype(int); ty = s.type.values.astype(int); kind = np.where(ty >= 0, KIND[ty], 0); fore = np.where(ty >= 0, FORE[ty], 0); d = s.dir.values.astype(int)
    mt = codes[pt]; lefty = hand[mt, h - 1]; other = hand[mt, 2 - h]
    def back(x, j, fill=0):   # the value j shots earlier in the same point
        y = np.full(len(x), fill, dtype=np.int16); ok = np.zeros(len(x), bool); ok[j:] = pt[j:] == pt[:-j]; y[ok] = x[np.flatnonzero(ok) - j]; return y
    flip = lambda x: np.where(lefty & (x == 1), 3, np.where(lefty & (x == 3), 1, x))   # every hitter is turned into a right-hander: 1 is always his own forehand side, and the diagonal from it
    serve_dir = np.where(k == 1, d, 0); first = np.maximum.accumulate(np.where(k == 1, np.arange(len(k)), 0)); sd = serve_dir[first]
    F = pd.DataFrame(dict(point=pt, match=mt, k=k, hitter=h, y=flip(d), kind=kind, fore=fore, end=s.end.values, won=s.won.values, second=s.second.values))
    for j in (1, 2, 3, 4): F[f'kind{j}'] = np.where(k - j == 1, 9, back(kind, j)).astype(np.int8); F[f'dir{j}'] = np.where(k - j == 1, 0, flip(back(d, j))).astype(np.int8)
    F['depth1'] = np.where(k == 3, back(s.depth.values, 1), 0).astype(np.int8); F['app1'] = back(s.approach.values, 1).astype(np.int8); F['net1'] = ((F.kind1 == 7) | (back(s['where'].values, 1) == 1)).astype(np.int8); F['own_app'] = back(s.approach.values, 2).astype(np.int8)
    F['serve_dir'] = sd.astype(np.int8); q = P.iloc[pt].reset_index(drop=True); F['ad'] = np.where(lefty, 1 - q.ad, q.ad).astype(np.int8)
    server = h == q.svr.values; F['server'] = server.astype(np.int8); F['samehand'] = (lefty == other).astype(np.int8); F['lefty'] = lefty.astype(np.int8)
    me1 = h == 1; F['me_pts'] = np.where(server, q.sp, q.rp).astype(np.int8); F['op_pts'] = np.where(server, q.rp, q.sp).astype(np.int8); F['games'] = np.where(me1, q.g1 - q.g2, q.g2 - q.g1).astype(np.int8); F['sets'] = np.where(me1, q.s1 - q.s2, q.s2 - q.s1).astype(np.int8)
    F['bp_for'] = (q.bp.values & ~server).astype(np.int8); F['bp_against'] = (q.bp.values & server).astype(np.int8); F['gp'] = q.gp.values.astype(np.int8); F['tb'] = q.tb.values.astype(np.int8)
    F['last1'] = np.where(me1, q.last1, 1 - q.last1).astype(np.float32); F['last5'] = np.where(me1, q.last5, 1 - q.last5).astype(np.float32)
    F['long1'] = q.long1.values.astype(np.float32); F['long5'] = q.long5.values.astype(np.float32); F['hits'] = q.hitsofar.values.astype(np.float32); F['ptno'] = q.no.values.astype(np.int16)
    F['surface'] = surf[mt].astype(np.int8); F['slam'] = slam[mt].astype(np.int8); F['year'] = year[mt].astype(np.int16); F['date'] = date[mt]; F['bestof'] = pd.to_numeric(M['Best of'], errors='coerce').fillna(3).values[mt].astype(np.int8)
    names, inv = np.unique(name, return_inverse=True); inv = inv.reshape(name.shape); F['who'] = inv[mt, h - 1].astype(np.int16); F['opp'] = inv[mt, 2 - h].astype(np.int16)
    # decisions: from the server's first groundstroke on, direction known, incoming ball known
    ok = (k >= 3) & (F.y > 0) & (F.dir1 > 0) & (F.kind > 0) & (F.kind < 8) & (F.kind1 > 0) & (F.year > 1990)
    D = F[ok].reset_index(drop=True)
    # what this player has done so far in this match with the same stroke from the same place
    key = (D.match.values.astype(np.int64) * 4 + D.hitter.values) * 100 + D.kind.values * 4 + D.dir1.values
    G = pd.DataFrame({'key': key, **{f'h{c}': (D.y == c).astype(np.float32) for c in (1, 2, 3)}}).groupby('key'); H = G.cumsum() - np.stack([(D.y == c) for c in (1, 2, 3)], 1)
    n = H.sum(axis=1); prior = np.array([.38, .30, .32]); 
    for i, c in enumerate((1, 2, 3)): D[f'habit{c}'] = ((H[f'h{c}'] + 4 * prior[i]) / (n + 4)).astype(np.float32)
    D['habit_n'] = np.minimum(n, 60).astype(np.float32)
    pd.Series(names).to_csv(O + 'players.csv', index_label='id', header=['name']); D.to_parquet(O + 'decisions.parquet'); pd.DataFrame(dict(match_id=uniq, date=date, p1=name[:, 0], p2=name[:, 1], surface=surf)).to_parquet(O + 'match_index.parquet')
    print('decisions', len(D), 'in', round(time.time() - t0), 's'); return D

if __name__ == '__main__':
    D = build(); print(D.y.value_counts(normalize=True).round(3).to_dict()); print('by kind', {KINDS[i]: int(n) for i, n in D.kind.value_counts().items()}); print(D.groupby('year').match.nunique().tail(14).to_dict()); print(pd.crosstab(D.dir1, D.y, normalize='index').round(3))
    print(D[D.kind == 1].pipe(lambda x: pd.crosstab(x.dir1, x.y, normalize='index').round(3))); print(D[D.kind == 2].pipe(lambda x: pd.crosstab(x.dir1, x.y, normalize='index').round(3)))
