"""Reads the men's files of the Match Charting Project and turns every point into rows of shots.

One row = one shot. `hitter` is 1 or 2 (Player 1 serves first in the match). Codes follow the project's own instructions; see README."""
import os, re, sys, time, glob, numpy as np, pandas as pd
DATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/data/mcp/'; TOUR = os.environ.get('TENNIS_TOUR', 'm'); O = os.environ.get('TENNIS_OUT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out/')
SERVE = re.compile(r'^c*([0456])(\+?)(.*)$')
SHOT = re.compile(r'([fbrsvzopuylmhijktq])([+\-=;^]*)([0-3]?)([+\-=;^]*)([7890]?)([nwdxe!]*)([@#*C]?)')
TYPES = 'fbrsvzopuylmhijktq'; T = {c: i for i, c in enumerate(TYPES)}

def load():
    m = pd.read_csv(DATA + 'charting-' + TOUR + '-matches.csv', encoding='latin-1', low_memory=False)
    p = pd.concat([pd.read_csv(f, encoding='latin-1', low_memory=False) for f in sorted(glob.glob(DATA + 'charting-' + TOUR + '-points-*.csv'))], ignore_index=True)
    return m, p

def same_match(p):
    """matches of the same two players whose points are the same, shot for shot: all but the first are left out"""
    q = p.assign(code=p['1st'].fillna('').astype(str) + '|' + p['2nd'].fillna('').astype(str)); g = q.groupby('match_id', sort=False).code.agg(list); who = {}; out = set()
    for i, c in g.items(): who.setdefault(tuple(sorted(i.split('-')[-2:])), []).append((i, c))
    for v in who.values():
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                n = min(len(v[a][1]), len(v[b][1])); same = np.mean([x == y for x, y in zip(v[a][1][:n], v[b][1][:n])]) if n > 20 else 0
                if same > .5 and abs(len(v[a][1]) - len(v[b][1])) < 10: out.add(v[b][0])
    return out
def shots_of(p):
    rows, bad = [], 0
    first, second = p['1st'].fillna('').astype(str).values, p['2nd'].fillna('').astype(str).values
    svr, won = p['Svr'].values, p['PtWinner'].values
    for i in range(len(p)):
        s2 = bool(second[i]); s = (second[i] if s2 else first[i]).replace(' ', '')
        m = SERVE.match(s)
        if not m: bad += 1; continue
        try: sv = int(svr[i]); w = int(won[i])
        except (ValueError, TypeError): bad += 1; continue
        d, sav, rest = m.groups(); hit = sv; k = 1
        end = 3 if rest[:1] == '*' else (2 if rest[:1] == '#' else (1 if rest[:1] in 'nwdxge!V' and rest[:1] else 0))   # ace, unreturned, fault
        rows.append((i, k, hit, -1, int(d), -1, 1 if sav else 0, 0, 0, end, w == hit, s2))
        if end: continue
        # some charters write the depth before the direction, the mark for an approach behind the depth, or the mark for a mishit before the direction
        rest = re.sub(r'([fbrsvzopuylmhijktq][+\-=;^]*)([789])([0-3])', r'\1\3\2', rest); rest = re.sub(r'([789])([+\-=;^]+)', r'\2\1', rest); rest = re.sub(r'!([0-3])', r'\1!', rest)
        pos = 0
        for q in SHOT.finditer(rest):
            if q.start() != pos: break
            pos = q.end(); c, a, dr, b, dep, err, fin = q.groups(); mod = a + b; k += 1; hit = 3 - hit
            out = 0 if not (err or fin) else (3 if fin == '*' else (2 if fin == '#' else (1 if (fin == '@' or err) else 4)))   # winner, forced error, unforced error, stopped
            rows.append((i, k, hit, T[c], int(dr) if dr else 0, int(dep) if dep else 0, 1 if '+' in mod else 0, 1 if '-' in mod else (2 if '=' in mod else 0), 1 if '^' in mod else 0, out, w == hit, s2))
            if out: break
    a = np.array(rows, dtype=np.int64)
    names = ['point', 'k', 'hitter', 'type', 'dir', 'depth', 'approach', 'where', 'stop', 'end', 'won', 'second']
    df = pd.DataFrame({n: a[:, j].astype(np.int32 if n == 'point' else np.int8) for j, n in enumerate(names)})
    return df, bad

if __name__ == '__main__':
    t = time.time(); m, p = load(); p = p[p.match_id.isin(set(m.match_id))]; n = len(p); p = p.drop_duplicates(['match_id', 'Pt']); twice = same_match(p); p = p[~p.match_id.isin(twice)].reset_index(drop=True); print('points in the file twice', n - len(p), 'one match under two names', sorted(twice))
    s, bad = shots_of(p); print('points', len(p), 'not readable', bad, 'shots', len(s), 'in', round(time.time() - t), 's')
    keep = ['match_id', 'Pt', 'Set1', 'Set2', 'Gm1', 'Gm2', 'Pts', 'Gm#', 'TbSet', 'Svr', 'PtWinner']; p[keep].astype(str).to_parquet(O + 'points.parquet'); s.to_parquet(O + 'shots.parquet'); m.to_parquet(O + 'matches.parquet')
    r = s[s.k > 1]; print('direction known', round((r.dir > 0).mean(), 3), 'type counts', {TYPES[i]: int(n) for i, n in r.type.value_counts().items()}); print('ends', r.end.value_counts().to_dict())
