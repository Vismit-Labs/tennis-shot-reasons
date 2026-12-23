"""One look for every figure: thin marks, one axis, words in ink and colour only on the marks. The first three colours of a checked palette stay apart for colour-blind readers too."""
import json, os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; OUT = R + 'out/'; OUTW = R + 'out_w/'; FIG = R + 'paper/fig/'
for f in ('Regular', 'Medium', 'SemiBold', 'Italic', 'Bold'):
    p = f'/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-{f}.ttf'      # TrueType, so that it can be embedded cleanly
    if os.path.exists(p): font_manager.fontManager.addfont(p)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'
INK, SOFT, FAINT, GRID, PALE = '#191919', '#666666', '#a8a8a8', '#e6e6e6', '#f3f3f3'
SEQ = mpl.colors.LinearSegmentedColormap.from_list('one hue', ['#ffffff', '#d6e7fb', '#8fbdf2', '#257de0', '#0d3f7a'])
mpl.rcParams.update({'font.family': 'Fira Sans' if any('Fira Sans' == f.name for f in font_manager.fontManager.ttflist) else 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.6, 'axes.titleweight': 'medium', 'axes.titlelocation': 'left', 'axes.titlepad': 7, 'axes.labelsize': 8, 'axes.labelcolor': SOFT, 'text.color': INK, 'axes.edgecolor': '#bdbdbd',
    'axes.linewidth': .6, 'xtick.color': SOFT, 'ytick.color': INK, 'xtick.labelsize': 7.6, 'ytick.labelsize': 7.8, 'xtick.major.size': 0, 'ytick.major.size': 0, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 7.6,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': .03, 'figure.dpi': 130, 'lines.linewidth': 1.5, 'lines.solid_capstyle': 'round'})
NAME = dict(Shares='Overall shares', Table='Frequency table', Markov='Markov table', NB='Naive Bayes', LR='Logistic regression', KNN='k nearest neighbours', Tree='Decision tree', RF='Random forest', ET='Extra trees', HGB='Histogram boosting', XGB='XGBoost', LGB='LightGBM', CAT='CatBoost', EBM='Explainable boosting', MLP='Perceptron (MLP)', GRU='Recurrent (GRU)', TRF='Transformer', MIX='Mean of the five best')
FAMILY = dict(Shares='tables and linear', Table='tables and linear', Markov='tables and linear', NB='tables and linear', LR='tables and linear', KNN='tables and linear', EBM='tables and linear', Tree='trees', RF='trees', ET='trees', HGB='trees', XGB='trees', LGB='trees', CAT='trees', MLP='networks', GRU='networks', TRF='networks', MIX='mixture')
HUE = {'tables and linear': AQUA, 'trees': ORANGE, 'networks': BLUE, 'mixture': INK}
DIRS = ['forehand diagonal', 'middle', 'backhand diagonal']
def js(p, base=OUT):
    try: return json.load(open(base + p))
    except FileNotFoundError: return None
def save(fig, name, show=False): fig.savefig(FIG + name + '.pdf'); fig.savefig(f'/tmp/fig_{name}.png', dpi=170); return fig
def dots(ax, y, v, c, s=22, lw=1.3, z=3, hollow=False):
    """a value with its interval: v = (value, low, high)"""
    ax.plot([v[1], v[2]], [y, y], color=c, lw=lw, zorder=z, solid_capstyle='butt'); ax.scatter([v[0]], [y], s=s, color='white' if hollow else c, edgecolor=c if hollow else 'white', linewidth=1.2 if hollow else .7, zorder=z + 1)
def key(ax, items, **kw): ax.legend(handles=[mpl.lines.Line2D([], [], marker='o', ls='', ms=5, mfc=c if not h else 'white', mec=c, label=n) for n, c, h in items], handletextpad=.2, columnspacing=1.2, **kw)
