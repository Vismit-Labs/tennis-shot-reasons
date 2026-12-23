"""The three classes of direction, for readers who do not play tennis."""
from figstyle import *; from figures import court
def draw():
    f, ax = plt.subplots(1, 2, figsize=(5.4, 3.2), gridspec_kw=dict(wspace=.05))
    for k, (x0, t) in enumerate(((3.0, 'a  From the forehand side'), (-3.0, 'b  From the backhand side'))):
        a = ax[k]; court(a); a.axvspan(-4.115 * .4, 4.115 * .4, ymin=.5, ymax=.955, color='#f0f0f0', zorder=0); a.scatter([x0], [-12.6], s=46, color=INK, zorder=6)
        for x1, c in ((-3.0, BLUE), (0, '#8a8a8a'), (3.0, ORANGE)): a.annotate('', (x1, 9.6), (x0, -12.0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.6, shrinkA=2, shrinkB=0, mutation_scale=9), zorder=5)
        a.text(-6.1, 10.2, 'forehand\ndiagonal', ha='right', va='center', fontsize=7.4, linespacing=1.05); a.text(0, 12.6, 'middle', ha='center', va='bottom', fontsize=7.4); a.text(6.1, 10.2, 'backhand\ndiagonal', ha='left', va='center', fontsize=7.4, linespacing=1.05); a.text(6.8, 0, 'net', fontsize=7, va='center', color=SOFT); a.text(x0, -13.7, 'hitter', ha='center', va='top', fontsize=7.4); a.set_xlim(-10.5, 10.5); a.set_ylim(-15.6, 14.6); a.set_title(t, loc='center')
    return save(f, 'court')
if __name__ == '__main__': draw()
