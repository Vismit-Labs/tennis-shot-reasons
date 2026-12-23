"""All figures of the paper, drawn from the result files and nothing else."""
import sys, itertools
from figstyle import *
GN = ['Incoming side', 'Incoming ball', 'Stroke used', 'Own last shot', 'Earlier rally', 'Serve and rally length', 'Score', 'Momentum', 'Physical load', 'Conditions', 'Habits in this match', 'Players']
def cell(ax, M, rows, cols, fmt, vmax, cmap=SEQ, fs=6.2, xrot=40, vmin=0):
    """a table of tiles with a white gap between them and the number on each"""
    for i, j in itertools.product(range(len(rows)), range(len(cols))):
        v = M[i][j]
        if v is None or not np.isfinite(v): continue
        q = np.clip((v - vmin) / (vmax - vmin), 0, 1); ax.add_patch(mpl.patches.FancyBboxPatch((j - .47, i - .44), .94, .88, boxstyle='round,pad=0,rounding_size=.08', fc=cmap(q), ec='none')); ax.text(j, i, fmt(v), ha='center', va='center', fontsize=fs, color='white' if q > .52 else INK)
    ax.set_xlim(-.5, len(cols) - .5); ax.set_ylim(len(rows) - .5, -.5); ax.set_xticks(range(len(cols)), cols, rotation=xrot, ha='left' if xrot else 'center', rotation_mode='anchor'); ax.xaxis.tick_top(); ax.tick_params(axis='x', pad=2, colors=INK, labelsize=6.8); ax.set_yticks(range(len(rows)), rows); [s.set_visible(False) for s in ax.spines.values()]
def models():
    A, W = js('a1.json')['models'], js('a1.json', OUTW); W = W and W['models']; n = {k: v['n'] for k, v in A.items()}; o = [k for k in sorted(A, key=lambda k: -A[k]['loss']) if k != 'NB']; f, ax = plt.subplots(1, 2, figsize=(6.6, 3.25), gridspec_kw=dict(wspace=.07), sharey=True)
    for g, a in enumerate((A, W)):
        if not a: continue
        for i, k in enumerate(o):
            if k in a: dots(ax[g], i, (a[k]['loss'], a[k]['lo'], a[k]['hi']), HUE[FAMILY[k]]); ax[g].text(a[k]['hi'] + .003, i, f"{100 * a[k]['acc']:.1f}%", va='center', fontsize=6.6, color=SOFT)
        lo = min(v['loss'] for v in a.values()); ax[g].set_xlim(lo - .008, max(a[k]['loss'] for k in o if k in a) + .022); ax[g].set_title(('Men, ' if g == 0 else 'Women, ') + f"{a['Table']['n']:,} shots of 2023 to 2026"); ax[g].grid(axis='x'); ax[g].spines['left'].set_visible(False); ax[g].set_xlabel('log loss (lower is better)'); q = np.arange(np.ceil(lo * 50) / 50, max(a[k]['loss'] for k in o if k in a) + .004, .02); ax[g].set_xticks(q, [f'{v:.2f}' for v in q])
    ax[0].set_yticks(range(len(o)), [NAME[k] for k in o]); key(ax[1], [(t, c, False) for t, c in HUE.items()], loc='lower right', bbox_to_anchor=(1.0, .10), fontsize=6.8); return save(f, 'models')
def learning():
    C, M, S = (js('a1_more.json') or {}).get('curve'), (js('a1_more.json') or {}).get('memory'), (js('a1_more.json') or {}).get('strangers'); C = C if C and len(C.get('600000', {})) == 5 else None; f, ax = plt.subplots(1, 3 if C else 2, figsize=(6.8 if C else 5.4, 2.5), gridspec_kw=dict(width_ratios=[1.25, .8, 1.05] if C else [.8, 1.05], wspace=.38)); ax = list(ax) if C else [None] + list(ax); hue = {'Markov table, 4 shots back': FAINT, 'Logistic regression': AQUA, 'LightGBM': ORANGE, 'Multilayer perceptron': BLUE, 'Gated recurrent network': VIOLET}; short = {'Markov table, 4 shots back': 'Markov table', 'Logistic regression': 'Logistic regr.', 'LightGBM': 'LightGBM', 'Multilayer perceptron': 'MLP', 'Gated recurrent network': 'GRU'}
    if C:
        x = sorted(int(k) for k in C); ends = []
        for n, c in hue.items():
            v = [np.mean(C[str(k)][n]) for k in x if n in C[str(k)]]; ax[0].plot(x[:len(v)], v, color=c, marker='o', ms=3.4, mec='white', mew=.6); ends.append([v[-1], n, c])
            for k in x:
                if n in C[str(k)] and len(C[str(k)][n]) > 1: ax[0].plot([k, k], [min(C[str(k)][n]), max(C[str(k)][n])], color=c, lw=.9, alpha=.6)
        ends.sort(); at = [ends[0][0]]
        for e in ends[1:]: at.append(max(e[0], at[-1] + .0062))
        for y, (v, n, c) in zip(at, ends): ax[0].text(x[-1] * 1.25, y, short[n], fontsize=6.6, va='center', color=INK); ax[0].plot([x[-1] * 1.05, x[-1] * 1.2], [v, y], color=c, lw=.8)
        ax[0].set_xscale('log'); ax[0].set_xlim(2300, 3.6e6); ax[0].set_xticks([3000, 30000, 300000], ['3,000', '30,000', '300,000']); ax[0].minorticks_off()
        ax[0].set_title('a  More training shots'); ax[0].set_ylabel('log loss, test years'); ax[0].set_xlabel('shots to learn from'); ax[0].grid(axis='y')
    else: ax[1].set_ylabel('log loss, test years')
    L = 'bc' if C else 'ab'
    if M:
        v = [M[str(j)] for j in range(5)]
        for j, q in enumerate(v): ax[1].plot([j, j], q[1:], color=ORANGE, lw=1.3); ax[1].scatter([j], [q[0]], s=24, color=ORANGE, ec='white', lw=.7, zorder=4)
        ax[1].plot(range(5), [q[0] for q in v], color=ORANGE, lw=.9, alpha=.6); ax[1].set_xticks(range(5)); ax[1].set_xlim(-.4, 4.4)
    ax[1].set_title(L[0] + '  Longer memory'); ax[1].set_xlabel('earlier shots known'); ax[1].grid(axis='y')
    if S:
        rows = ['never seen', '1 to 5 matches', '6 to 30', 'over 30']; cs = {'Table': FAINT, 'LR': AQUA, 'LGB': ORANGE, 'GRU': VIOLET}
        for j, (n, c) in enumerate(cs.items()):
            for i, k in enumerate(rows): v = S[k][n]; ax[2].plot([i + (j - 1.5) * .15] * 2, v[1:], color=c, lw=1.3); ax[2].scatter([i + (j - 1.5) * .15], [v[0]], s=20, color=c, ec='white', lw=.6, zorder=4)
        ax[2].set_xticks(range(4), ['never', '1 to 5', '6 to 30', 'over 30']); key(ax[2], [(NAME[n] if n != 'LR' else 'Logistic regr.', c, False) for n, c in cs.items()], loc='upper right', fontsize=6, bbox_to_anchor=(1.06, .66), labelspacing=.25)
    ax[2].set_title(L[1] + '  Players it has not met'); ax[2].set_xlabel('matches in the training years'); ax[2].grid(axis='y'); return save(f, 'learning')
def glob(base=OUT, kind='rise'):
    G = {}
    for n in ('LR', 'NB', 'KNN', 'EBM', 'Tree', 'RF', 'ET', 'HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF'):
        g = js(f'pred/{n}_global.json', base)
        if g and kind in g: G[n] = np.array([v[0] for v in g[kind]])
    return G
def reasons():
    G, W = glob(), glob(OUTW); cols = [c for c in ('LR', 'KNN', 'EBM', 'Tree', 'RF', 'ET', 'HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF') if c in G]; m = np.mean([G[c] for c in cols], 0); o = np.argsort(-m); M = [[1000 * G[c][g] for c in cols] + ([1000 * np.mean([W[c][g] for c in W], 0)] if W else []) for g in o]; f, ax = plt.subplots(figsize=(6.6, 3.5)); cell(ax, M, [GN[g] for g in o], [NAME[c] for c in cols] + (['Women, mean'] if W else []), lambda v: f'{v:.0f}' if v >= 9.5 else f'{v:.1f}', 90)
    if W: ax.axvline(len(cols) - .5, color=INK, lw=.8)
    return save(f, 'reasons')
def columns():
    """the plain way of shuffling columns, the exchange of whole factors, and leaving the factor out and training again"""
    g = js('pred/LGB_global.json'); A = (js('a1_more.json') or {}).get('ablation'); f, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.12)); v, w = np.array([q[0] for q in g['rise']]), np.array([q[0] for q in g['raw']]); o = np.argsort(v)
    for i, k in enumerate(o): ax[0].plot([w[k], v[k]], [i, i], color='#c9c9c9', lw=1.6, zorder=1); ax[0].scatter([w[k]], [i], s=26, color='white', ec=ORANGE, lw=1.3, zorder=3); ax[0].scatter([v[k]], [i], s=28, color=BLUE, ec='white', lw=.7, zorder=4)
    ax[0].set_yticks(range(12), [GN[k] for k in o]); ax[0].grid(axis='x'); ax[0].spines['left'].set_visible(False); ax[0].set_xlabel('rise in log loss (LightGBM)'); ax[0].set_title('a  Asked of the trained model'); key(ax[0], [('whole factor exchanged', BLUE, False), ('columns permuted', ORANGE, True)], loc='lower right')
    if A and len(A['without']) == 12:
        x = np.array([A['without'][n][0] for n in GN]); L = np.array([A['without'][n][1:] for n in GN])
        for k in range(12): ax[1].plot(L[k], [list(o).index(k)] * 2, color=AQUA, lw=1.3); ax[1].scatter([x[k]], [list(o).index(k)], s=26, color=AQUA, ec='white', lw=.7, zorder=4)
        ax[1].set_yticks([]); ax[1].grid(axis='x'); ax[1].spines['left'].set_visible(False); ax[1].axvline(0, color='#bdbdbd', lw=.7); ax[1].set_xlabel('rise in log loss')
    ax[1].set_title('b  Left out, and trained again'); return save(f, 'columns')
def bars(ax, rows, y0=0, h=.64, chance=None):
    """rows: (label, value, colour); chance: a tick where chance alone would be"""
    for i, (n, v, c) in enumerate(rows):
        y = y0 + i
        if v is None: continue
        ax.barh(y, 100 * v, height=h, color=c); ax.text(100 * v + 1.5, y, f'{100 * v:.0f}%', va='center', fontsize=7.4); ax.text(2 if chance is None else 100 * chance + 2, y, n if chance is None or 100 * (v - chance) > 45 else n.replace('two kinds of model', 'two kinds').replace('one kind, trained again', 'one, again'), va='center', fontsize=7.2, color='white')
        if chance is not None: ax.plot([100 * chance] * 2, [y - h / 2, y + h / 2], color='white', lw=1.4, zorder=5)
def agree():
    J = js('agreement.json'); A, C = J['factors'], J.get('columns'); T = [n for n in ('LR', 'EBM', 'Tree', 'RF', 'ET', 'HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF') if n in A['models']]; M = np.full((len(T), len(T)), np.nan)
    for (i, a), (j, b) in itertools.combinations(enumerate(T), 2): v = A['pairs'].get(f'{a}|{b}') or A['pairs'].get(f'{b}|{a}'); M[j, i] = 100 * v['same']
    f, ax = plt.subplots(1, 2, figsize=(6.9, 3.35), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.3)); cell(ax[0], M[1:, :-1], [NAME[t] for t in T[1:]], [NAME[t] for t in T[:-1]], lambda v: f'{v:.0f}', 100, vmin=55, fs=6.8); ax[0].set_title('a  Same first factor, % of shots with the same forecast', pad=50); q = ax[1]
    q.text(0, -.72, 'Whole factors', fontsize=7.8, color=SOFT); bars(q, [('two kinds of model', A['top'], BLUE), ('one kind, trained again', A['trained_again_mean'], INK)], 0, chance=A['top_chance'])
    if C: q.text(0, 2.38, 'Single columns: same first column', fontsize=7.8, color=SOFT); bars(q, [('two kinds of model', C['single']['top'], ORANGE), ('one kind, trained again', C['single_trained_again_mean'], INK)], 3.1, chance=C['single']['top_chance']); q.text(0, 5.48, 'Columns added up within factors', fontsize=7.8, color=SOFT); bars(q, [('two kinds of model', C['summed']['top'], ORANGE)], 6.2, chance=C['summed']['top_chance'])
    q.set_ylim(6.9, -1.25); q.set_xlim(0, 112); q.set_yticks([]); q.set_xticks([]); [s.set_visible(False) for s in q.spines.values()]; q.set_title('b  Best models; white mark: chance', pad=50); return save(f, 'agreement')
def truth():
    W = [('geometry', 'Geometry'), ('body_and_score', 'Body and score'), ('pattern', 'Patterns and habits')]; D = [js(f'truth_{w}.json') for w, _ in W]; W = [w for w, d in zip(W, D) if d and 'rule' in d]; D = have = [d for d in D if d and 'rule' in d]; N = len(D); o = sorted([n for n in have[0]['models'] if n != 'NB'], key=lambda n: np.mean([d['models'][n]['factors']['first'] for d in have if n in d['models']])); f, ax = plt.subplots(2, N, figsize=(6.8 if N > 1 else 4.4, 4.7), sharey=True, squeeze=False, gridspec_kw=dict(wspace=.08, hspace=.5))
    for g, d in enumerate(D):
        if not d: continue
        R = d['rule']; ax[0, g].axvline(100 * R['factors']['first'], color=BLUE, lw=.9, ls=(0, (3, 2)), zorder=1); ax[0, g].axvline(100 * R['columns']['first'], color=ORANGE, lw=.9, ls=(0, (3, 2)), zorder=1)
        for i, n in enumerate(o):
            if n not in d['models']: continue
            q = d['models'][n]; c = q.get('columns')
            if c: ax[0, g].scatter([100 * c['first']], [i], s=26, color='white', ec=ORANGE, lw=1.2, zorder=3)
            ax[0, g].scatter([100 * q['factors']['first']], [i], s=26, color=BLUE, ec='white', lw=.7, zorder=4)
            ax[1, g].plot([1000 * q['raw'][11][0], 1000 * q['rise'][11][0]], [i, i], color='#d5d5d5', lw=1.5, zorder=1); ax[1, g].scatter([1000 * q['raw'][11][0]], [i], s=26, color='white', ec=ORANGE, lw=1.2, zorder=3); ax[1, g].scatter([1000 * q['rise'][11][0]], [i], s=26, color=BLUE, ec='white', lw=.7, zorder=4)
        ax[0, g].set_xlim(40, 102); ax[0, g].set_title('abc'[g] + '  ' + W[g][1]); ax[1, g].axvline(0, color='#9a9a9a', lw=.8)
        for k in (0, 1): ax[k, g].grid(axis='x'); ax[k, g].spines['left'].set_visible(False)
    ax[0, N // 2].set_xlabel('same first factor as the rule, % of shots'); ax[1, N // 2].set_xlabel('weight of "who is playing", thousandths of a nat (the rule ignores it)'); ax[0, 0].set_yticks(range(len(o)), [NAME[n] for n in o]); f.legend(handles=[mpl.lines.Line2D([], [], marker='o', ls='', ms=5, mfc=BLUE, mec=BLUE, label='whole factors'), mpl.lines.Line2D([], [], marker='o', ls='', ms=5, mfc='white', mec=ORANGE, label='columns'), mpl.lines.Line2D([], [], color=SOFT, lw=.9, ls=(0, (3, 2)), label='a perfect copy of the rule')], ncol=3, loc='upper center', bbox_to_anchor=(.5, .985)); return save(f, 'truth')
def value():
    A, W = js('a3.json'), js('a3.json', OUTW); S = A['situations']; f, axs = plt.subplots(2, 3, figsize=(6.8, 3.5), sharex=True, sharey=True, gridspec_kw=dict(wspace=.07, hspace=.42)); lo, hi = 1, 0
    for ax, (n, s) in zip(axs.ravel(), S.items()):
        for a in range(3):
            v = s[str(a + 1)]['value']; dots(ax, a - .13, [100 * q for q in v], BLUE, s=24); lo, hi = min(lo, v[1]), max(hi, v[2]); ax.scatter([100 * s[str(a + 1)]['raw']], [a - .13], marker='|', s=34, color=INK, lw=1, zorder=5)
            if W: w = W['situations'][n][str(a + 1)]['value']; dots(ax, a + .2, [100 * q for q in w], ORANGE, s=20, hollow=True); lo, hi = min(lo, w[1]), max(hi, w[2])
        ax.set_title(n, fontsize=7.6); ax.grid(axis='x'); ax.spines['left'].set_visible(False)
    for ax in axs[:, 0]: ax.set_yticks(range(3), ['forehand\ndiagonal', 'middle', 'backhand\ndiagonal']); ax.set_ylim(2.55, -.55)
    for ax in axs[1]: ax.set_xlabel('points won by the hitter, in 100')
    f.legend(handles=[mpl.lines.Line2D([], [], marker='o', ls='', ms=5, mfc=BLUE, mec=BLUE, label='men'), mpl.lines.Line2D([], [], marker='o', ls='', ms=5, mfc='white', mec=ORANGE, label='women'), mpl.lines.Line2D([], [], marker='|', ls='', ms=7, color=INK, label='men, plain share without the models')], ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.03), frameon=False); return save(f, 'value')
def players():
    A = js('a4.json'); B = [n for n in ('Novak Djokovic', 'Roger Federer', 'Rafael Nadal', 'Andy Murray', 'Carlos Alcaraz', 'Jannik Sinner', 'Daniil Medvedev', 'Pete Sampras', 'Andre Agassi') if n in A]; f, ax = plt.subplots(1, 2, figsize=(6.8, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=.55)); x = {n: v['loss'][0] for n, v in A.items()}; y = {n: 1000 * v['gain_self'][0] for n, v in A.items()}; ax[0].scatter([x[n] for n in A if n not in B], [y[n] for n in A if n not in B], s=16, color='#c4c4c4', ec='white', lw=.5)
    for n in B: v = A[n]; ax[0].scatter([x[n]], [y[n]], s=30, color=BLUE, ec='white', lw=.7, zorder=4)
    from matplotlib.transforms import offset_copy
    put = {'Carlos Alcaraz': (-4.5, 0, 'right'), 'Jannik Sinner': (1, -7, 'left'), 'Novak Djokovic': (3.5, 5, 'left'), 'Roger Federer': (-1, -7.5, 'right')}
    for n in B: dx, dy, ha = put.get(n, (4.5, 0, 'left')); ax[0].annotate(n.split()[-1], (x[n], y[n]), xytext=(dx, dy), textcoords='offset points', fontsize=6.8, va='center', ha=ha)
    ax[0].set_xlabel('log loss (left: easier to foresee)'); ax[0].set_ylabel('gain from knowing who plays, thousandths'); ax[0].grid(True); ax[0].set_title(f'a  {len(A)} players with 60 or more matches'); F = [n for n in B if A[n]['factors']]; m = np.mean([[A[n]['factors'][g] for g in GN] for n in F], 0); o = np.argsort(-m)[:9]; cell(ax[1], [[1000 * A[n]['factors'][GN[g]] for g in o] for n in F], F, [GN[g] for g in o], lambda v: f'{v:.0f}' if v >= 9.5 else f'{v:.1f}', 110, fs=6.2); ax[1].set_title('b  What the forecast of each rests on', pad=60); return save(f, 'players')
def gpt():
    G = js('gpt.json'); C = js('gpt_coach.json'); f, ax = plt.subplots(1, 3, figsize=(7.1, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15, .8], wspace=.78)); rows = [(k, n) for k, n in (('all', 'plain, 999 shots'), ('ask', 'plain question'), ('anon', 'without names'), ('high', 'high effort'), ('shots', 'base rates given'), ('examples', '24 examples given')) if k in G]; ref = G['ask']['others']
    for i, (k, n) in enumerate(rows): dots(ax[0], i, G[k]['loss'], MAGENTA)
    for n, c in (('Table', FAINT), ('LR', AQUA), ('LGB', ORANGE), ('MLP', BLUE)): i = len(rows) + ['Table', 'LR', 'LGB', 'MLP'].index(n); ax[0].scatter([ref[n]['loss']], [i], s=26, color=c, ec='white', lw=.7, zorder=4)
    ax[0].set_yticks(range(len(rows) + 4), [n for _, n in rows] + [NAME[n] for n in ('Table', 'LR', 'LGB', 'MLP')]); ax[0].invert_yaxis(); ax[0].axhline(len(rows) - .5, color='#bdbdbd', lw=.7); ax[0].grid(axis='x'); ax[0].spines['left'].set_visible(False); ax[0].set_xlabel('log loss, same shots'); ax[0].set_title('a  Forecasts of GPT-5.4')
    S = G['swap']; v = np.array(S['factor']); o = np.argsort(v); mo = np.mean([q['factor'] for q in S['others'].values()], 0)
    for i, g in enumerate(o): ax[1].plot([mo[g], v[g]], [i, i], color='#d5d5d5', lw=1.5, zorder=1); ax[1].scatter([mo[g]], [i], s=22, color=BLUE, ec='white', lw=.7, zorder=3); ax[1].scatter([v[g]], [i], s=26, color=MAGENTA, ec='white', lw=.7, zorder=4)
    ax[1].axvline(S['noise'], color=INK, lw=.8, ls=(0, (3, 2))); ax[1].text(S['noise'] + .003, -.72, 'asked twice', fontsize=6.3, color=SOFT, va='center'); ax[1].set_ylim(-1.1, 11.6); ax[1].set_yticks(range(12), [GN[g] for g in o]); ax[1].grid(axis='x'); ax[1].spines['left'].set_visible(False); ax[1].set_xlabel('how far the forecast moves'); ax[1].set_title('b  What its forecast rests on'); key(ax[1], [('GPT-5.4', MAGENTA, False), ('trained models', BLUE, False)], loc='upper center', bbox_to_anchor=(.42, -.17), ncol=2)
    if C:
        w = [('net', 'into\nthe net'), ('short', 'in,\nshort'), ('deep', 'in,\ndeep')]; kinds = [k for k in ('film', 'filmmid') if any(c['kind'] == k for c in C)]
        for j, k in enumerate(kinds):
            z = [c for c in C if c['kind'] == k]
            for i, (q, n) in enumerate(w): m = sum(c['where'] == q for c in z); ax[2].barh(i + (j - (len(kinds) - 1) / 2) * .36, 100 * m / len(z), height=.32, color=[MAGENTA, VIOLET][j]); ax[2].text(100 * m / len(z) + 2, i + (j - (len(kinds) - 1) / 2) * .36, str(m), fontsize=6.6, va='center')
        ax[2].set_yticks(range(len(w)), [n for _, n in w]); ax[2].invert_yaxis(); ax[2].set_xlim(0, 105); ax[2].set_xticks([]); [s.set_visible(False) for s in ax[2].spines.values()]; ax[2].set_title('c  Its shots, flown')
        if len(kinds) > 1: ax[2].legend(handles=[mpl.patches.Patch(color=MAGENTA, label='plain'), mpl.patches.Patch(color=VIOLET, label='told to check the flight')], loc='upper center', bbox_to_anchor=(.4, -.03), fontsize=6.6, handlelength=.8, handletextpad=.4)
    return save(f, 'gpt')
def court(ax):
    for a, b in (((-4.115, -11.885), (-4.115, 11.885)), ((4.115, -11.885), (4.115, 11.885)), ((-5.485, -11.885), (-5.485, 11.885)), ((5.485, -11.885), (5.485, 11.885)), ((-5.485, -11.885), (5.485, -11.885)), ((-5.485, 11.885), (5.485, 11.885)), ((-4.115, -6.4), (4.115, -6.4)), ((-4.115, 6.4), (4.115, 6.4)), ((0, -6.4), (0, 6.4))): ax.plot([a[0], b[0]], [a[1], b[1]], color='#c2c2c2', lw=.8, zorder=1)
    ax.plot([-6.4, 6.4], [0, 0], color=INK, lw=1.1, zorder=1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
def amateur():
    A = js('amateur.json'); R = pd.DataFrame(js('film_rows.json')); D = R[R.best_aim.notna()]; C = js('gpt_coach.json') or []; G = (js('gpt.json') or {}).get('stars', {}); f, ax = plt.subplots(1, 2, figsize=(6.8, 3.7), gridspec_kw=dict(width_ratios=[.62, 1], wspace=.5)); court(ax[0]); i = D[D.land_z.notna() & (D.land_z < 0) & (D.open != 2)]
    ax[0].scatter(D.x, D.z, s=11, color='#9a9a9a', ec='white', lw=.4, zorder=3); ax[0].scatter(i.land_x, i.land_z, s=17, color=ORANGE, ec='white', lw=.5, zorder=4); ax[0].scatter(D.best_x, -D.best_deep, s=17, color='white', ec=BLUE, lw=1.1, zorder=5); ax[0].set_xlim(-7, 7); ax[0].set_ylim(17.5, -13); key(ax[0], [('he meets the ball', '#9a9a9a', False), ('his shot lands', ORANGE, False), ('advised landing', BLUE, True)], loc='lower center', bbox_to_anchor=(.5, -.13), fontsize=6.4, ncol=1); ax[0].set_title('a  Sixty-seven balls')
    M = A['models']; use = ['LR', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF']; mean = lambda w: np.mean([M[n][w]['share'] for n in use if n in M], 0); aim = {'cross': None}; opt = lambda c, sh: 1 if c == 'middle' else 0; rows = [('He played', A['own']), ('Physics coach advises', A['coach'])]
    if C:
        k = D.set_index('shot').kind; q = np.zeros(3)
        for c in C:
            if c['kind'] != 'film': continue
            fh = k[c['shot']] == 'forehand'; q[1 if c['aim'] == 'middle' else (0 if (c['aim'] in ('cross', 'angle')) == fh else 2)] += 1
        rows.append(('GPT-5.4 advises', (q / q.sum()).tolist()))
    rows += [('Average professional', mean('average professional')), ('Djokovic', mean('Novak Djokovic')), ('Federer', mean('Roger Federer')), ('Nadal', mean('Rafael Nadal'))]
    for y, (n, v) in enumerate(rows):
        a = 0
        for j, (q, c) in enumerate(zip(v, (BLUE, '#c9c9c9', ORANGE))):
            ax[1].barh(y, 100 * q - .5, left=100 * a, height=.6, color=c); a += q
            if q > .07: ax[1].text(100 * (a - q / 2), y, f'{100 * q:.0f}', ha='center', va='center', fontsize=6.8, color='white' if j != 1 else INK)
    ax[1].set_yticks(range(len(rows)), [n for n, _ in rows]); ax[1].invert_yaxis(); ax[1].set_xticks([]); [s.set_visible(False) for s in ax[1].spines.values()]; ax[1].axhline(len(rows) - 4.5, color='#bdbdbd', lw=.7); ax[1].legend(handles=[mpl.patches.Patch(color=c, label=d) for c, d in zip((BLUE, '#c9c9c9', ORANGE), DIRS)], ncol=3, loc='lower center', bbox_to_anchor=(.42, -.14), handlelength=.9, handletextpad=.4, columnspacing=1.1, fontsize=6.8); ax[1].set_title('b  Where the ball goes, in % of the balls'); return save(f, 'amateur')
def coach():
    """how far do target and depth hang on what the coach takes for granted?"""
    C = js('coach_depth.json'); S = C['sims']; R = {r['shot']: r for r in js('film_rows.json') if r.get('best_aim')}; mid = np.array([np.mean([b[3] == 'middle' for b in s['balls']]) for s in S]); side = np.array([s['d']['aside'] for s in S]); deep = np.array([s['deep'] for s in S]); cost = np.array([s['d']['short'] for s in S]); his = np.mean([-r['land_z'] for r in R.values() if r.get('open') != 2 and r.get('land_z') is not None and r['land_z'] < 0]); f, ax = plt.subplots(1, 3, figsize=(6.9, 2.45), gridspec_kw=dict(wspace=.42))
    ax[0].scatter(side, 100 * mid, s=14, color=BLUE, ec='white', lw=.4); ax[0].set_xlabel('assumed scatter, degrees'); ax[0].set_ylabel('balls sent to the middle, %'); ax[0].grid(True); ax[0].set_title('a  Direction')
    ax[1].scatter(100 * cost, deep, s=14, color=BLUE, ec='white', lw=.4); ax[1].axhline(his, color=ORANGE, lw=1.4); ax[1].text(25.3, his - .3, 'his shots', fontsize=7, ha='right', va='top'); ax[1].set_xlabel('assumed cost of a short ball'); ax[1].set_ylabel('mean landing depth, m'); ax[1].grid(True); ax[1].set_title('b  Depth')
    for v, c, n, k, dy in ((C['ref'], BLUE, 'usual cost', 2, -2.6), (C['none'], AQUA, 'no cost', 4, 1.6)): ax[2].plot(C['depths'], [100 * q for q in v['by']], color=c, marker='o', ms=3.6, mec='white', mew=.6); ax[2].text(C['depths'][k] - .1, 100 * v['by'][k] + dy, n, fontsize=7, va='center', ha='center' if k == 2 else 'left', color=INK)
    ax[2].set_ylim(39, 57.5); ax[2].set_xlabel('depth aimed at, m past the net'); ax[2].set_ylabel('points won, in 100'); ax[2].grid(True); ax[2].set_title('c  Points by depth'); return save(f, 'coach')
if __name__ == '__main__':
    for n in sys.argv[1:] or ['models', 'learning', 'reasons', 'columns', 'agree', 'truth', 'value', 'players', 'gpt', 'amateur', 'coach']:
        try: globals()[n](); print(n, 'drawn')
        except Exception as e: print(n, 'not yet:', type(e).__name__, str(e)[:90])
        plt.close('all')
