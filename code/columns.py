"""The same thousand shots explained the usual way, column by column, for every model that reads the table: does the disagreement between models come from the models or from the question?"""
import sys; from run_reasons import *
USE = ['LR', 'Tree', 'XGB', 'LGB', 'CAT', 'HGB', 'MLP', 'RF', 'ET', 'EBM']
def main(names):
    scale(); W, X, B, tgt = shots(); i = np.arange(0, len(X), 2); X, tgt = X.iloc[i].reset_index(drop=True), tgt[i]
    for n in names:
        again = n.endswith('_again'); k = n.replace('_again', ''); t = time.time(); m = get(k); phi, se = shapley_columns(m.proba, X, B, tgt, P=16 if k in ('RF', 'ET') else 32, seed=77 if again else 5); np.savez_compressed(O + f'pred/{n}_cols.npz', phi=phi.astype(np.float32), se=se.astype(np.float32), p=m.proba(X).astype(np.float32), at=i); c = np.bincount(np.abs(phi).argmax(1), minlength=len(FEATS)); s = summed(phi); f = np.bincount(np.abs(s).argmax(1), minlength=12)
        print(f'{n:10} {time.time() - t:5.0f} s  first column: ' + ', '.join(f'{FEATS[j]} {c[j] / len(X):.2f}' for j in np.argsort(-c)[:5]) + '   summed: ' + ', '.join(f'{GN[j]} {f[j] / len(X):.2f}' for j in np.argsort(-f)[:4]), flush=True); del m; gc.collect()
if __name__ == '__main__': main(sys.argv[1:] or USE)
