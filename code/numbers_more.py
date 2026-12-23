"""The numbers of the later sections: forecasts in more detail, reasons, value, players, language model, amateur, coach."""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
GN = ['Incoming side', 'Incoming ball', 'Stroke used', 'Own last shot', 'Earlier rally', 'Serve and rally length', 'Score', 'Momentum', 'Physical load', 'Conditions', 'Habits in this match', 'Players']
OUT, OUTW, R0 = 'out/', 'out_w/', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; WORD = {0: 'never', 1: 'once', 2: 'twice', 3: 'three times'}
def main(put, js, f, N):
    big, pc, f3, sg, ci = f['big'], f['pc'], f['f3'], f['sg'], f['ci']; pt = lambda v, d=1: f'{100 * v:.{d}f}'; sci = lambda v, d=1, k=100: f'{sg(k * v[1], d)} to {sg(k * v[2], d)}'      # points in 100
    down = lambda v, d=1: (pt(-v[0], d), f'{pt(-v[2], d)} to {pt(-v[1], d)}')                    # "x fewer", as a positive number with its interval
    A, W, M, X = js('a1.json'), js('a1.json', OUTW), js('a1_more.json') or {}, js('facts.json')
    # ---- forecasts
    if A and W: a, w = A['models'], W['models']; k = [q for q in a if q in w and q != 'MIX']; put('rankTours', f3(spearmanr([a[q]['loss'] for q in k], [w[q]['loss'] for q in k]).statistic, 2)); put('floorLoss', f3(min(v['loss'] for v in a.values())))
    if X and 'late' in X: put('lateShare', pc(X['late']))
    put('mixMembers', 'GRU, MLP, transformer, LightGBM and CatBoost')
    own = js('seeds_own.json')
    if 'seeds' in M and own: full = {n: v[:2] + [own[n]] for n, v in M['seeds'].items() if n in own}; full = {n: v for n, v in full.items() if len(v) == 3} or full; put('seedSd', f3(np.sqrt(np.mean([np.var(v, ddof=1) for v in full.values()])), 4)); put('seedN', {2: 'two', 3: 'three'}[min(len(v) for v in full.values())])
    if 'strangers' in M:
        for k, n in (('never seen', 'Never'), ('over 30', 'Many')):
            for m, t in (('Table', 'Table'), ('GRU', 'Gru'), ('LR', 'Logit'), ('LGB', 'Lgb')): put(f'str{t}{n}', f3(M['strangers'][k][m][0]))
        put('strN', big(M['strangers']['never seen']['n'])); put('strPlayers', big(M['strangers']['never seen']['players']))
    if 'memory' in M: [put('mem' + n, f3(M['memory'][k][0])) for k, n in (('0', 'Zero'), ('1', 'One'), ('2', 'Two'), ('4', 'Four'))]
    if 'stroke' in M: put('strokeTable', pc(M['stroke']['acc']['Frequency table'], 1)); put('strokeLgb', pc(M['stroke']['acc']['LightGBM'], 1))
    done = len(M.get('curve', {}).get('600000', {})) == 5; put('curvePanelB', 'b' if done else 'a'); put('curvePanelC', 'c' if done else 'b')
    if done: put('curveDone', 'yes')
    if 'full' in M and 'GRU' in M['full']: F = M['full']; put('fullShots', big(F['shots'])); put('fullTimes', f"{F['shots'] / X['split']['train']['shots']:.1f}"); [put('full' + n, f3(F[k]['better'][0], 4)) for k, n in (('LR', 'Logit'), ('LGB', 'Lgb'), ('MLP', 'Mlp'), ('GRU', 'Gru'))]; put('fullBest', f3(min(F[k]['loss'][0] for k in ('LR', 'LGB', 'MLP', 'GRU')))); put('floorLoss', f3(min(min(F[k]['loss'][0] for k in ('LR', 'LGB', 'MLP', 'GRU')), min(v['loss'] for v in A['models'].values())), 4))
    T = js('transfer.json')
    if T: put('transMwLgb', f3(T['men to women']['LGB']['loss'][0], 4)); put('transWmLgb', f3(T['women to men']['LGB']['loss'][0], 4)); put('transMwGap', f3(T['men to women']['LGB']['gap'][0], 4)); put('transWmGap', f3(T['women to men']['LGB']['gap'][0], 4))
    U = js('tune.json')
    if U:
        for m, n in (('LGB', 'Lgb'), ('MLP', 'Mlp')):
            if m in U: put('tune' + n, f3(U[m]['used']['test'] - U[m]['best'][2], 4))
        if 'LGB' in U and 'MLP' in U: put('tuneNote', f"by {U['LGB']['used']['test'] - U['LGB']['best'][2]:.4f} and {U['MLP']['used']['test'] - U['MLP']['best'][2]:.4f} nats on the test years")
    old = json.load(open(R0 + 'out/a1_before_check.json')) if glob.glob(R0 + 'out/a1_before_check.json') else None
    if old: d = {k: abs(old['models'][k]['loss'] - A['models'][k]['loss']) for k in A['models'] if k in old['models'] and k not in ('NB', 'EBM')}; put('auditMove', f3(np.ceil(max(d.values()) * 1e4) / 1e4, 4)); nb = abs(old['models']['NB']['loss'] - A['models']['NB']['loss']); put('auditMoveBut', f', except for naive Bayes ({nb:.3f}) and explainable boosting (next item)')
    # ---- what the forecasts rest on
    use = ('LR', 'KNN', 'EBM', 'Tree', 'RF', 'ET', 'HGB', 'XGB', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF'); G = {n: js(f'pred/{n}_global.json') for n in use}; G = {n: g for n, g in G.items() if g}; V = {n: np.array([v[0] for v in g['rise']]) for n, g in G.items()}; Gw = {n: js(f'pred/{n}_global.json', OUTW) for n in G}; Vw = {n: np.array([v[0] for v in g['rise']]) for n, g in Gw.items() if g}; i = {n: q for q, n in enumerate(GN)}
    if 'LGB' in G:
        g = G['LGB']; raw, fac, al = ([v[0] for v in g[k]] for k in ('raw', 'rise', 'alike')); put('rawPlayers', f3(raw[11])); put('facPlayers', f3(fac[11])); put('rawSide', f3(raw[0], 4)); put('facSide', f3(fac[0])); put('facStroke', f3(fac[2])); put('facBall', f3(fac[1])); put('facOwn', f3(fac[3])); put('facHabits', f3(fac[10])); put('rawTimes', {5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}.get(int(round(raw[11] / fac[11])), str(int(round(raw[11] / fac[11]))))); put('restSum', f3(max(sum(fac[i[n]] for n in ('Score', 'Momentum', 'Physical load', 'Conditions')), 0), 3)); put('nGlob', big(g['n'])); put('alikePlayers', f3(al[11])); put('alikeRank', f3(spearmanr(al, fac).statistic, 2))
        put('reasonsRank', f3(np.mean([spearmanr(V[a], V[b]).statistic for a in V for b in V if a < b]), 2)); put('reasonsModels', str(len(V))); q = [g['raw'][11][0] / g['rise'][11][0] for k, g in G.items() if 'raw' in g and k != 'KNN']; w_ = {4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven', 12: 'twelve'}; put('rawRange', w_[int(round(min(q)))] + ' to ' + w_[int(round(max(q)))]); print('players: columns over exchange', {k: round(g['raw'][11][0] / g['rise'][11][0], 1) for k, g in G.items() if 'raw' in g})
        if Vw: put('reasonsRankW', f3(spearmanr(np.mean(list(V.values()), 0), np.mean(list(Vw.values()), 0)).statistic, 2)); put('reasonsModelsW', str(len(Vw)))
    if 'ablation' in M and len(M['ablation']['without']) == 12:
        B = M['ablation']['without']; [put('abl' + n, f3(B[k][0], 4)) for k, n in (('Incoming side', 'Side'), ('Incoming ball', 'Ball'), ('Stroke used', 'Stroke'), ('Own last shot', 'Own'), ('Habits in this match', 'Habits'), ('Players', 'Players'), ('Serve and rally length', 'Serve'))]; put('ablPlayersCi', ci(B['Players'], 4)); put('ablApart', f3(M['ablation']['full'][0] - M['ablation']['as_they_are'], 4)); put('ablRest', f3(sum(B[g][0] for g in ('Score', 'Momentum', 'Physical load', 'Conditions')), 4))
        if 'LGB' in G: put('ablRank', f3(spearmanr(V['LGB'], [B[n][0] for n in GN]).statistic, 2))
    # ---- agreement
    C = js('agreement.json')
    if C:
        put('nLocal', big(C['shots'])); s = C['factors']; put('agTop', pc(s['top'])); put('agTopCi', f"{pc(s['top_range'][0])} to {pc(s['top_range'][1])}"); put('agChance', pc(s['top_chance'])); put('agTrees', pc(s['trees'])); put('agNets', pc(s['nets'])); put('agTreesNets', pc(s['trees_nets'])); put('agAll', pc(s['all'])); put('agLow', pc(s['lowest'])); q = [v['n'] for k, v in s['pairs'].items() if all(m in s['top_models'] for m in k.split('|'))]; put('agPairLow', big(min(q))); put('agPairHigh', big(max(q)))
        for k, n in (('trained_again_mean', 'agAgain'), ('asked_twice_mean', 'agTwice'), ('two_runs_together', 'agBoth'), ('clear', 'agClear'), ('clear_share', 'agClearShare')):
            v = s.get(k)
            if v is not None: v = v if np.isscalar(v) else np.mean(list(v.values()) if isinstance(v, dict) else v); put(n, '99.99\\%' if n == 'agClear' and v > .9995 else pc(v, 1) if n == 'agClear' else pc(v))
        fi = np.array(list(s['first'].values())); put('sideFirst', f'{pc(fi[:, 0].min())} to {pc(fi[:, 0].max())}'); put('strokeFirst', f'{pc(fi[:, 2].min())} to {pc(fi[:, 2].max())}')
        c = C['columns']; put('nCols', str(c['columns'])); put('agCol', pc(c['single']['top'])); put('agColChance', pc(c['single']['top_chance'])); put('agSum', pc(c['summed']['top'])); put('agSumChance', pc(c['summed']['top_chance'])); put('agFacSame', pc(c['factors_same_models']['top'])); put('agColAll', pc(c['single']['all'])); put('sumPlayers', pc(np.mean([v[11] for v in c['summed']['first'].values()]))); put('facPlayersFirst', pc(np.mean([v[11] for v in c['factors_same_models']['first'].values()]))); put('sumRight', pc(np.mean(list(c['summed_is_factor'].values()))))
        if c.get('single_trained_again_mean'): put('agColAgain', pc(c['single_trained_again_mean']))
        if c.get('asked_twice'): put('agColTwice', pc(np.mean(list(c['asked_twice'].values()))))
    Cw = js('agreement.json', OUTW)
    if Cw and 'factors' in Cw: put('agTopW', pc(Cw['factors']['top'])); put('agChanceW', pc(Cw['factors']['top_chance'])); fi = np.array(list(Cw['factors']['first'].values())); put('sideFirstW', f'{pc(fi[:, 0].min())} to {pc(fi[:, 0].max())}'); put('strokeFirstW', f'{pc(fi[:, 2].min())} to {pc(fi[:, 2].max())}')
    # ---- known reasons
    K = {n: js(f'truth_{w}.json') for w, n in (('geometry', 'Geo'), ('body_and_score', 'Body'), ('pattern', 'Pat'))}; K = {n: d for n, d in K.items() if d and 'rule' in d}
    if K:
        put('tShots', str(next(iter(K.values()))['shots'])); keep = lambda d, c=False: [m for k, m in d['models'].items() if k != 'NB' and (not c or m.get('columns'))]
        for n, d in {**K, **({'All': None} if len(K) == 3 else {})}.items():
            D = list(K.values()) if d is None else [d]; put(f'tr{n}N', {4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven', 12: 'twelve'}.get(len(keep(D[0])), str(len(keep(D[0]))))); mf = [m for x in D for m in keep(x)]; mc = [m for x in D for m in keep(x, True)]
            for nm, v in (('Fac', [m['factors']['first'] for m in mf]), ('FacSame', [m['factors']['first'] for m in mc]), ('Col', [m['columns']['first'] for m in mc]), ('Unread', [m['factors']['unread'] for m in mf]), ('ColUnread', [m['columns']['unread'] for m in mc]), ('Pl', [m['factors']['players'] for m in mf]), ('ColPl', [m['columns']['players'] for m in mc])): put(f'tr{n}{nm}', pc(np.mean(v))); put(f'tr{n}{nm}Low', pc(min(v))); put(f'tr{n}{nm}High', pc(max(v)))
            put(f'tr{n}Copy', pc(np.mean([x['rule']['factors']['first'] for x in D]))); put(f'tr{n}ColCopy', pc(np.mean([x['rule']['columns']['first'] for x in D]))); put(f'tr{n}Chance', pc(np.mean([x['rule']['factors']['by_chance'] for x in D]))); put(f'tr{n}ColChance', pc(np.mean([x['rule']['columns']['by_chance'] for x in D])))
            put(f'tr{n}RawPl', f3(np.mean([m['raw'][11][0] for m in mf]), 3)); put(f'tr{n}RawPlHigh', f3(max(m['raw'][11][0] for m in mf), 3)); put(f'tr{n}RisePl', f3(np.mean([m['rise'][11][0] for m in mf]), 4)); put(f'tr{n}RisePlHigh', f3(max(m['rise'][11][0] for m in mf), 4)); put(f'tr{n}Excess', f3(max(m['excess'] for m in mf), 3))
            if all('NB' in x['models'] for x in D): put(f'tr{n}Bayes', pc(np.mean([x['models']['NB']['factors']['first'] for x in D])))
    # ---- value
    for p, b in (('v', OUT), ('wv', OUTW)):
        V3 = js('a3.json', b)
        if not V3: continue
        P = {q['name']: q for q in V3['policies']}; put(p + 'Drives', big(V3['n'])); put(p + 'DrivesM', big(V3['matches'])); put(p + 'Auc', f3(V3['auc'], 2)); S = V3['situations']; n1, n2, n3 = 'Forehand from the forehand side', 'Backhand from the backhand side', 'Forehand from the backhand side'
        for n, k in ((n1, 'Fh'), (n2, 'Bh')): v = S[n]['line_minus_diagonal']; put(p + k + 'Line', sg(100 * v[0])); put(p + k + 'LineCi', sci(v)); x, y = down(v); put(p + k + 'LineAbs', x); put(p + k + 'LineAbsCi', y.replace('-0.0', '0.0'))
        v = S[n3]['line_minus_diagonal']; put(p + 'RunLine', pt(v[0])); put(p + 'RunLineCi', f'{pt(v[1])} to {pt(v[2])}'); put(p + 'RunShare', pc(S[n3]['1']['share'])); mid = [max(s['1']['value'][0], s['3']['value'][0]) - s['2']['value'][0] for n, s in S.items() if s['n'] > 20000]; put(p + 'MidLow', pt(min(mid), 0)); put(p + 'MidHigh', pt(max(mid), 0)); put(p + 'CornerShare', pc((S[n1]['n'] + S[n2]['n']) / V3['n'])); put(p + 'Best', pt(P['Best direction of the value model']['gap'][0]))
        mm = js('a3_missing.json', b)
        if mm and p == 'v':
            for n, k in ((n1, 'Fh'), (n2, 'Bh'), (n3, 'Run')): v = mm[n]['line_minus_diagonal']; put('miss' + k + 'Low', sg(100 * v[1])); put('miss' + k + 'High', sg(100 * v[2]))
        Q = js('a3_rules.json', b)
        if Q:
            q = {r['name']: r for r in Q['rules']}; s1 = 'Only balls that went to a side: '; g = lambda k: q[k]['gap']
            put(p + 'Best', pt(g('Best of the three directions')[0])); put(p + 'MidGain', pt(g('Only balls that went to the middle: to the better side')[0])); v = g(s1 + 'to the better side'); put(p + 'Side', pt(v[0])); put(p + 'SideCi', f'{pt(v[1])} to {pt(v[2])}'); put(p + 'RuleDiag', sg(100 * g(s1 + 'always the diagonal')[0], 2)); put(p + 'RuleLine', sg(100 * g(s1 + 'always down the line')[0], 2)); put(p + 'RuleOther', sg(100 * g(s1 + 'to the other side than his last shot')[0], 2))
            if p == 'v': H = Q['hidden']; put('hidFh', f3(H[n1]['tipping'], 2)); put('hidBh', f3(H[n2]['tipping'], 2)); put('hidRun', f3(H[n3]['tipping'], 2)); t = [v['tipping_middle'] for v in H.values()]; put('hidMidLow', f3(min(t), 2)); put('hidMidHigh', f3(max(t), 2)); c = Q['check']; put('chTrue', pt(c['true'], 2)); put('chRight', pt(c['with_right_model'][0], 2)); put('chWrong', pt(c['with_wrong_outcome_model'][0], 2))
    D = js('a3_depth.json')
    if D:
        put('dN', big(D['n'])); put('dWithout', pt(D['without depth']['best'][0])); put('dWith', pt(D['with depth']['best'][0])); put('dMoved', pt(D['moved']['line_diag'][0])); v = D['with depth']['line_diag']; put('dLineWith', pt(v[0])); put('dLineWithCi', f'{pt(v[1])} to {pt(v[2])}'); put('dLineWithout', pt(D['without depth']['line_diag'][0])); q = D['by_depth']; put('dWonShort', pc(q['7']['won'])); put('dWonDeep', pc(q['9']['won'])); put('dMidShort', pc(q['7']['middle'])); put('dMidDeep', pc(q['9']['middle']))
        if 'odds' in D: put('dOddsMed', f3(D['odds']['median'], 2)); put('dOddsNinety', f3(D['odds']['p90'], 2))
    # ---- players
    P4 = js('a4.json')
    if P4:
        put('plN', str(len(P4))); o = sorted(P4.items(), key=lambda q: q[1]['loss'][0]); put('plEasy', o[0][0]); put('plEasyLoss', f3(o[0][1]['loss'][0])); put('plHard', o[-1][0]); put('plHardLoss', f3(o[-1][1]['loss'][0]))
        for n, k in (('Novak Djokovic', 'Djo'), ('Roger Federer', 'Fed'), ('Rafael Nadal', 'Nad'), ('Carlos Alcaraz', 'Alc'), ('Jannik Sinner', 'Sin')):
            if n in P4: v = P4[n]; put('pl' + k + 'Loss', f3(v['loss'][0])); put('pl' + k + 'Acc', pc(v['acc'][0])); put('pl' + k + 'Self', f3(v['gain_self'][0])); put('pl' + k + 'Matches', big(v['matches'])); put('pl' + k + 'Rank', str(1 + [q[0] for q in o].index(n)))
        put('plSelfMean', f3(np.mean([v['gain_self'][0] for v in P4.values()])))
    P5 = js('a4_value.json')
    if P5:
        g = [v['gap'][0] for v in P5.values()]; put('pvLow', pt(min(g))); put('pvHigh', pt(max(g))); put('pvN', str(len(P5)))
        for n, k in (('Novak Djokovic', 'Djo'), ('Roger Federer', 'Fed'), ('Rafael Nadal', 'Nad')):
            if n in P5: v = P5[n]; put('pv' + k, pt(v['gap'][0])); put('pv' + k + 'Ci', f"{pt(v['gap'][1])} to {pt(v['gap'][2])}"); put('pv' + k + 'Won', f3(100 * v['won'], 1))
    # ---- language model
    L = js('gpt.json')
    if L:
        a = L['all']; o = a['others']; put('gAll', big(a['n'])); put('gAllLoss', f3(a['loss'][0])); put('gAllCi', ci(a['loss'])); put('gAllAcc', pc(a['acc'][0])); put('gAllGap', sg(o['MLP']['gap'][0], 3)); put('gAllGapCi', ci(o['MLP']['gap'])); put('gAllTableGap', sg(o['Table']['gap'][0], 3)); put('gAllTableGapCi', sci(o['Table']['gap'], 3, 1)); put('gAsk', str(L['ask']['n'])); gaps = []
        for k, n in (('anon', 'Anon'), ('high', 'High'), ('shots', 'Rates'), ('examples', 'Examples')): v = L[k]['against_plain']; put('g' + n, f"{sg(v[0], 3)} ({sg(v[1], 3)} to {sg(v[2], 3)})"); gaps.append(L[k]['others']['MLP']['gap'][0])
        gaps.append(L['ask']['others']['MLP']['gap'][0]); put('gGapLow', f3(min(gaps))); put('gGapHigh', f3(max(gaps))); put('gSaidHabits', pc(L['said_first'][10])); s = L['swap']; put('gSwap', str(s['n'])); put('gNoise', f3(s['noise'])); q = s['factor_faith']; put('gFaithFac', pc(q['first'][0])); put('gFaithFacCi', f"{pc(q['first'][1])} to {pc(q['first'][2])}"); put('gFaithFacChance', pc(q['first_by_chance'])); put('gOther', str(q['other_most'])); put('gOtherNamedWord', WORD[q['other_named']])
        for k, n in (('cut_before', 'Before'), ('cut_after', 'After')): v = L[k]['mlp']; put('g' + n, sg(v[0], 3)); put('g' + n + 'Ci', ci(v)); put('g' + n + 'N', str(L[k]['n']))
        F = L['form']; put('gMixHabits', pc(F['mixed']['habits_first'])); put('gMixMoved', f3(F['mixed']['moved'])); put('gCountHabits', pc(F['counts']['habits_first'])); put('gPlainHabits', pc(F['plain_habits_first']))
        put('gQuestions', big(sum(len(json.load(open(p))['answers']) for p in glob.glob(R0 + 'out/gpt_answers*.json'))))
    C = js('gpt_coach.json')
    if C:
        k = lambda q: [c for c in C if c['kind'] == q]; n = lambda q, w: sum(c['where'] == w for c in k(q)); P = k('film'); mean = lambda z: f"{np.mean([c[z] for c in P if c.get(z) is not None]):.1f}"; put('gNetPlain', str(n('film', 'net'))); put('gNetAgain', str(n('filmagain', 'net'))); put('gNetNospin', str(sum(c['nospin'] == 'net' for c in P))); put('gNetCheck', str(n('filmmid', 'net'))); put('gAngle', mean('angle')); put('gClear', mean('clear')); put('gReach', mean('reach')); put('gSpeed', f"{np.mean([c['kmh'] for c in P]):.0f}"); put('gHighN', str(len(k('filmcheck')))); put('gHighLost', str(len(P) - len(k('filmcheck')))); put('gHighNet', str(n('filmcheck', 'net')))
        same = sum(c['aim'] == c['coach_aim'] for c in P); s1, s2 = pd.Series([c['aim'] for c in P]).value_counts(normalize=True), pd.Series([c['coach_aim'] for c in P]).value_counts(normalize=True); put('gSameAim', str(same)); put('gSameChance', f"{len(P) * sum(s1.get(a, 0) * s2.get(a, 0) for a in s2.index):.0f}"); put('gSaysMiddle', str(sum(c['aim'] == 'middle' for c in P)))
    # ---- the amateur, the film and the coach
    B = js('amateur.json')
    if B:
        put('fBalls', str(B['balls'])); put('fSeen', str(B['known'])); put('aMid', pc(B['own'][1])); L0 = [m['average professional']['loss'][0] for m in B['models'].values()]; put('aLow', f3(min(L0), 2)); put('aHigh', f3(max(L0), 2)); put('aGuess', f3(B['guess_loss'], 2)); put('aOwn', f3(B['own_shares_loss'][0], 2)); put('aOwnCi', ci(B['own_shares_loss'], 2)); put('aShaken', pc(B['shaken']['mid'][1])); L1 = [m['told his habits']['loss'][0] for m in B['models'].values() if 'told his habits' in m]; put('aToldLow', f3(min(L1), 2)); put('aToldHigh', f3(max(L1), 2)); c = B['coach']; put('cFh', pc(c[0])); put('cMid', pc(c[1])); put('cBh', pc(c[2]))
        six = ['LR', 'LGB', 'CAT', 'MLP', 'GRU', 'TRF']; put('aProMid', pc(np.mean([B['models'][n]['average professional']['share'][1] for n in six])))
    F = js('film_rows.json')
    if F: put('fHits', str(len(F))); put('fMine', str(sum(r['who'] == 'me' for r in F))); put('fRallies', str(len({r['rally'] for r in F}))); q = [abs(r['land_z']) for r in F if r.get('best_aim') and r.get('land_z') is not None and r['land_z'] < 0 and r.get('open') != 2]; put('cPlayed', f3(np.mean(q), 1)); put('cPlayedN', str(len(q)))
    E = js('film_error.json')
    if E: s = np.median([r['sd'] for r in E['rows']], 0); put('errHeight', f'{100 * s[1]:.0f}~cm'); put('errAcross', f'{100 * s[0]:.0f}~cm'); put('errDepth', f'{100 * s[2]:.0f}~cm'); put('errIn', f'{s[3]:.1f}~km/h'); put('errOut', f'{s[4]:.1f}~km/h'); put('errLift', f'{s[5]:.1f}\\textdegree'); put('errDir', f'{s[6]:.1f}\\textdegree'); put('errNin', f"{np.mean([r['n_in'] for r in E['rows']]):.0f}"); put('errNout', f"{np.mean([r['n_out'] for r in E['rows']]):.0f}"); put('errSide', f"{B['shaken']['sideways_m']:.1f}~m" if B else '1.3~m')
    K = js('coach_depth.json')
    if K:
        r = K['ref']; S = K['sims']; put('cSims', str(len(S))); put('cAim', f3(r['target'], 1)); put('cLand', f3(r['deep'], 1)); put('cNoneAim', f3(K['none']['target'], 1)); by = r['by']; best = int(np.argmax(by)); put('cBestDepth', f"{K['depths'][best]:.1f}"); near = [K['depths'][j] for j in range(len(by)) if by[best] - by[j] < .01]; put('cFlatFrom', f'{min(near):.1f}'); put('cFlatTo', f'{max(near):.1f}'); put('cTooDeep', pt(by[best] - by[-1], 0))
        deep = np.array([s['deep'] for s in S]); aims = pd.DataFrame([[b[3] for b in s['balls']] for s in S]); mid = (aims == 'middle').mean(1).values; put('cDeepLow', f3(np.percentile(deep, 2.5), 1)); put('cDeepHigh', f3(np.percentile(deep, 97.5), 1)); put('cDeeperShare', pc(np.mean(deep > np.mean(q)))); put('cDirHold', pc(np.median([aims[c].value_counts(normalize=True).iloc[0] for c in aims]))); put('cMidLow', pc(np.percentile(mid, 2.5))); put('cMidHigh', pc(np.percentile(mid, 97.5))); d = pd.DataFrame([s['d'] for s in S]); put('cScatter', f3(np.corrcoef(d.aside, mid)[0, 1], 2)); put('cShortDeep', f3(np.corrcoef(d.short, deep)[0, 1], 2)); lo, hi = d.short < d.short.quantile(1 / 3), d.short > d.short.quantile(2 / 3); put('cShortLow', f3(deep[lo].mean(), 1)); put('cShortHigh', f3(deep[hi].mean(), 1)); lo, hi = d.aside < d.aside.quantile(1 / 3), d.aside > d.aside.quantile(2 / 3); put('cAsideLow', pc(mid[lo].mean())); put('cAsideHigh', pc(mid[hi].mean()))
    for k, q in (('pro', 'ex'), ('me', 'exMe')):
        G = js(f'scene_{k}_why.json')
        if G: v = [m['p'][G['target']] for m in G['models'].values()]; put(q + 'Low', pc(min(v))); put(q + 'High', pc(max(v))); both = sum(set(np.argsort(-np.abs(m['phi']))[:2].tolist()) == {0, 2} for m in G['models'].values()); put(q + 'Both', {12: 'All'}.get(both, str(both))); side = sum(int(np.argmax(np.abs(m['phi']))) == 0 for m in G['models'].values()); put(q + 'Side', str(side)); print(k, 'both', both, 'side first', side)
        if G and k == 'pro': put('exGpt', pc(G['gpt']['p'][G['target']]))
        if G and k == 'me': put('exMeSame', f"{100 * G['coach_same']:.0f}")
    E = js('effects.json')
    if E: L, H = E['LGB'], E['GRU']; put('efSideF', pc(L['Ball to his forehand side'][0])); put('efSideB', pc(L['Ball to his backhand side'][0])); put('efOwnF', pc(L['Own last shot to the forehand diagonal'][0])); put('efOwnB', pc(L['Own last shot to the backhand diagonal'][0])); put('efGru', f"{100 * max(abs(a - b) for k in L for a, b in zip(L[k], H[k])):.0f}")
