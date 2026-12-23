"""Every number in the text of the paper comes from the result files through this script, as a LaTeX command. Nothing is typed by hand."""
import json, os, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; N = {}; WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
def js(p, b='out/'):
    try: return json.load(open(R + b + p))
    except FileNotFoundError: return None
def put(k, v): assert k.isalpha(), k; N[k] = str(v)
def big(v): return f'{int(round(v)):,}'.replace(',', '{,}')
def pc(v, d=0): return f'{100 * v:.{d}f}\\%'
def f3(v, d=3): return f'{v:.{d}f}'
def sg(v, d=1): return ('+' if v > 0 else '$-$' if v < 0 else '') + f'{abs(v):.{d}f}'
def ci(v, d=3, s=1): return f'{s * v[1]:.{d}f} to {s * v[2]:.{d}f}'
LET = dict(Shares='Shares', Table='Table', Markov='Markov', NB='Bayes', LR='Logit', KNN='Knn', Tree='Tree', RF='Forest', ET='Extra', HGB='Hist', XGB='Xgb', LGB='Lgb', CAT='Cat', EBM='Ebm', MLP='Mlp', GRU='Gru', TRF='Trf', MIX='Mix')
def main():
    for t, b in (('m', 'out/'), ('w', 'out_w/')):
        F = js('facts.json', b); A = js('a1.json', b)
        if F:
            put(t + 'Decisions', big(F['decisions'])); put(t + 'Matches', big(F['matches'])); put(t + 'PlayersN', big(F['players'])); put(t + 'YearA', F['years'][0]); put(t + 'YearB', F['years'][1]); [put(t + 'Share' + c, pc(v)) for c, v in zip('ABC', F['share'])]
            for k, n in (('earlier', 'Earlier'), ('tuning', 'Val'), ('test', 'Test'), ('train', 'Train')): put(t + n, big(F['split'][k]['shots'])); put(t + n + 'M', big(F['split'][k]['matches']))
            q = F['no_direction']; put(t + 'MissAll', pc(q['all'], 1)); put(t + 'MissIn', pc(q['in_play'], 1)); put(t + 'MissUnf', pc(q['unforced'], 1)); put(t + 'MissFor', pc(q['forced'], 1))
        if A:
            for k, v in A['models'].items():
                n = t + LET[k]; put(n + 'Loss', f3(v['loss'], 4)); put(n + 'Ci', ci((0, v['lo'], v['hi']), 4)); put(n + 'Acc', pc(v['acc'], 1)); put(n + 'Fone', f3(v['f1'])); put(n + 'Brier', f3(v['brier'])); put(n + 'Ece', f3(v['ece'], 4))
                if 'vs_Table' in v: put(n + 'OverTable', f3(-v['vs_Table'][0], 4)); put(n + 'OverTableCi', f"{-v['vs_Table'][2]:.4f} to {-v['vs_Table'][1]:.4f}")
                if 'vs_LR' in v: put(n + 'OverLogit', f3(-v['vs_LR'][0], 4)); put(n + 'OverLogitCi', f"{-v['vs_LR'][2]:.4f} to {-v['vs_LR'][1]:.4f}")
            top = sorted((v['loss'], k) for k, v in A['models'].items() if k != 'MIX')[:7]; put(t + 'TopSpread', f3(top[-1][0] - top[0][0], 4)); put(t + 'BestName', A['models'][top[0][1]]['name'].lower())
    import numbers_more; numbers_more.main(put, js, dict(big=big, pc=pc, f3=f3, sg=sg, ci=ci), N)
    open(R + 'paper/numbers.tex', 'w').write('% written by code/paper_numbers.py from the result files; do not edit\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in N.items())); print(len(N), 'numbers')
if __name__ == '__main__': main()
