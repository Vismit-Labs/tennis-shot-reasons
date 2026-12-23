"""The two pictures of single shots: a still of the 3D scene, and on it where every model expects the ball; below, model by model, where and why. Vector drawing on top of a 3840 x 2160 picture."""
import os, json, numpy as np, io, sys
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, Color
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O, P = R + 'out/', R + 'paper/fig/'; mm = 72 / 25.4
for n in ('Regular', 'Medium', 'SemiBold'): pdfmetrics.registerFont(TTFont(n, f'/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-{n}.ttf'))
HUE = [HexColor('#6db3ff'), HexColor('#ffffff'), HexColor('#ffa04d')]; DEEP = [HexColor('#2a78d6'), HexColor('#8a8a8a'), HexColor('#eb6834')]; INK, SOFT, GPT = HexColor('#1a1a1a'), HexColor('#666666'), HexColor('#ff6fc0')
NAME = dict(LR='Logistic regression', EBM='Explainable boosting', Tree='Decision tree', RF='Random forest', ET='Extra trees', HGB='Histogram boosting', XGB='XGBoost', LGB='LightGBM', CAT='CatBoost', MLP='Perceptron (MLP)', GRU='Recurrent (GRU)', TRF='Transformer')
FAC = ['Incoming side', 'Incoming ball', 'Stroke used', 'Own last shot', 'Earlier rally', 'Serve and rally', 'Score', 'Momentum', 'Physical load', 'Conditions', 'Habits today', 'Players']; DIR = ['forehand diagonal', 'middle', 'backhand diagonal']; LAND = [(-4.0, -1.95), (-1.35, 1.35), (1.95, 4.0)]
def draw(kind):
    S = json.load(open(O + f'scene_{kind}.json')); G = json.load(open(O + f'scene_{kind}_why.json')); pv = np.array(S['pv']).reshape(4, 4).T; ball = np.array(S['ball']); T = G['target']; M = G['models']; W = 158 * mm; Hp = W * 9 / 16; cw, gap = 30 * mm, 2 * mm; ch = 32.0 * mm; H = Hp + 5.2 * mm + 4.6 * mm + 3 * ch + 2 * 1.2 * mm + 3.4 * mm; c = canvas.Canvas(P + f'shot_{kind}.pdf', pagesize=(W, H)); c.setTitle('Where and why, model by model')
    def px(p, x0, y0, w, h): q = pv @ np.append(p, 1.0); return x0 + (q[0] / q[3] * .5 + .5) * w, y0 + (q[1] / q[3] * .5 + .5) * h
    def arc(end, h=1.45, k=40): t = np.linspace(0, 1, k)[:, None]; e = np.array([end[0], 0.03, end[1]]); q = ball * (1 - t) + e * t; q[:, 1] = ball[1] * (1 - t[:, 0]) + .03 * t[:, 0] + 4 * h * t[:, 0] * (1 - t[:, 0]); return q
    def line(path, box, col, w, a=1.0, dash=None):
        c.saveState(); c.setStrokeColor(Color(col.red, col.green, col.blue, a)); c.setLineWidth(w); c.setLineCap(1); c.setLineJoin(1); c.setDash(*dash) if dash else None; p = c.beginPath(); [(p.moveTo if i == 0 else p.lineTo)(*px(q, *box)) for i, q in enumerate(path)]; c.drawPath(p); c.restoreState()
    def text(x, y, s, f='Regular', z=6.6, col=INK, a='l'): c.setFont(f, z); c.setFillColor(col); (c.drawString if a == 'l' else c.drawCentredString if a == 'c' else c.drawRightString)(x, y, s)
    def ring(p, box, col, r): x, y = px(np.array([p[0], .02, p[1]]), *box); c.saveState(); c.setStrokeColor(col); c.setLineWidth(1.1); c.ellipse(x - r, y - r * .45, x + r, y + r * .45, stroke=1, fill=0); c.restoreState()
    big = Image.open(O + f'scene_{kind}.jpg').convert('RGB'); sh_ = big.size[1]; v = np.clip(1 - np.arange(sh_) / (sh_ * .17), 0, 1)[:, None, None]; big = Image.fromarray((np.asarray(big) * (1 - .82 * v ** .8)).astype(np.uint8)); keep = io.BytesIO(); big.save(keep, 'JPEG', quality=90); keep.seek(0); y0 = H - 4.2 * mm - Hp; box = (0, y0, W, Hp); text(0, H - 2.9 * mm, 'a', 'SemiBold', 8.2); text(3.2 * mm, H - 2.9 * mm, 'Where: each line is one model, its width the probability' + (' (pink: GPT-5.4)' if kind == 'pro' else ''), 'SemiBold', 8.2); c.drawImage(ImageReader(keep), 0, y0, W, Hp)
    # (a) a fan of lines for every direction, one line for each model
    who = list(NAME); allp = [M[n]['p'] for n in who] + ([G['gpt']['p']] if kind == 'pro' else []); k = len(allp); mean = np.mean([M[n]['p'] for n in who], 0)
    for d in np.argsort(mean):
        for i, p in enumerate(allp): lo, hi = LAND[d]; x = lo + (hi - lo) * (i + .5) / k; line(arc((x, -9.2)), box, GPT if i == len(who) else HUE[d], .15 + 2.3 * p[d], .95 if i == len(who) else .72)
    if kind == 'me': line([np.array(q) for q in S['legs'] if G['film']['land_z'] - .02 <= q[2] <= ball[2] + .01], box, HexColor('#ffe14d'), 1.5, 1, (4, 2)); ring((G['film']['land_x'], G['film']['land_z']), box, HexColor('#ffe14d'), 4.2)
    for d in range(3):
        x, y = px(np.array([sum(LAND[d]) / 2, .02, -9.2]), *box); y += 4.9 * mm; s = f'{100 * mean[d]:.0f}%'; t = DIR[d] + (', played' if d == G['played'] else ''); w = max(pdfmetrics.stringWidth(t, 'Medium', 6.6), pdfmetrics.stringWidth(s, 'SemiBold', 12)) + 5; x += (-11, 0, 11)[d] * mm; c.saveState(); c.setFillColor(Color(0, 0, 0, .62)); c.setStrokeColor(HexColor('#ffe14d')); c.setLineWidth(1.1); c.roundRect(x - w / 2, y - 1.2 * mm, w, 8.3 * mm, 2.2, stroke=int(d == G['played']), fill=1); c.restoreState(); text(x, y + 2.7 * mm, s, 'SemiBold', 12, HUE[d], 'c'); text(x, y + .3 * mm, t, 'Medium', 6.6, HexColor('#ffffff'), 'c')
    # (b) one card for each model
    y = y0 - 5.6 * mm; text(0, y, 'b', 'SemiBold', 8.2); text(3.2 * mm, y, f'Why: the three factors that weigh most for (colour) or against (grey) the {DIR[T]}, in log odds', 'SemiBold', 8.2); y -= 1.6 * mm
    sw, sh = big.size; cut = (int(sw * .02), int(sh * .02), int(sw * .98), sh); small = big.crop(cut).resize((760, int(760 * (cut[3] - cut[1]) / (cut[2] - cut[0])))); a = np.asarray(small).astype(np.float32) * .72; b = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b, 'JPEG', quality=86); b.seek(0); tiny = ImageReader(b); ih = cw * small.size[1] / small.size[0]; top = max(abs(v) for n in who for v in M[n]['phi'])
    def card(j, title, p=None, path=None, col=None):
        x, yt = (j % 5) * (cw + gap), y - (j // 5) * (ch + 1.2 * mm); text(x, yt - 2.5 * mm, title, 'SemiBold', 6.9); yi = yt - 3.5 * mm - ih; c.drawImage(tiny, x, yi, cw, ih); f = cw / ((cut[2] - cut[0]) / sw); bx = (x - f * cut[0] / sw, yi - (f * sh / sw) * (1 - cut[3] / sh), f, f * sh / sw); c.saveState(); r = c.beginPath(); r.rect(x, yi, cw, ih); c.clipPath(r, stroke=0)
        if p is not None:
            for d in np.argsort(p): line(arc((sum(LAND[d]) / 2, -9.2)), bx, HUE[d], .25 + 4.2 * p[d] ** 1.3, .95)
            c.setFillColor(Color(0, 0, 0, .66)); c.rect(x, yi, cw, 3.3 * mm, stroke=0, fill=1)
            for d in range(3): text(x + cw * (.17, .5, .83)[d], yi + .85 * mm, f'{100 * p[d]:.0f}%', 'SemiBold', 6.9, HUE[d], 'c')
        if path is not None: line(path, bx, col, 1.6)
        c.restoreState(); return x, yi
    def why(x, yi, phi):
        o = np.argsort(-np.abs(phi))[:3]; z0, full = x + cw * .56, cw * .30
        for i, g in enumerate(o): yy = yi - (2.75 + 2.75 * i) * mm; text(x, yy, FAC[g], 'Regular', 6.1); v = phi[g] / top * full; c.setFillColor(DEEP[T] if v > 0 else HexColor('#b5b5b5')); c.rect(min(z0, z0 + v), yy - .25 * mm, abs(v), 1.9 * mm, stroke=0, fill=1); text(max(z0, z0 + v) + .7 * mm, yy, f'{phi[g]:+.1f}'.replace('-', '−'), 'Regular', 5.6, SOFT)
    def words(x, yy, ls, z=6.1, step=2.55): [text(x, yy - i * step * mm, l, 'Regular', z) for i, l in enumerate(ls)]
    def wrap(s, w, z): out, l = [], ''; [((out.append(l), l := q) if pdfmetrics.stringWidth((l + ' ' + q).strip(), 'Regular', z) > w else (l := (l + ' ' + q).strip(),)) for q in s.split()]; return out + [l]
    for j, n in enumerate(who): x, yi = card(j, NAME[n], M[n]['p']); why(x, yi, M[n]['phi'])
    if kind == 'pro': x, yi = card(12, 'GPT-5.4', G['gpt']['p']); [text(x, yi - (2.75 + 2.75 * i) * mm, f'names {i + 1}: ' + FAC[l - 1].lower(), 'Regular', 6.1) for i, l in enumerate(G['gpt']['answer']['lines'])]; x = 3 * (cw + gap); yt = y - 2 * (ch + 1.2 * mm); w = 2 * cw + gap; text(x, yt - 2.5 * mm, 'GPT-5.4 in its own words', 'SemiBold', 6.9); words(x, yt - 5.9 * mm, wrap('“' + G['gpt']['answer']['why'] + '”', w, 6.6), 6.6, 2.9)
    else:
        a, q = G['gpt']['answer'], G['film']; x, yi = card(12, 'Physics coach', None, arc((q['best_x'], -q['best_deep'])), HexColor('#7dffb0')); words(x, yi - 2.75 * mm, [f"cross-court, {q['best_deep']:.1f} m deep", f"{q['best_kmh']:.0f} km/h, {np.degrees(q['best_up']) if abs(q['best_up']) < 1.2 else q['best_up']:.0f}° up", f"same in {100 * G['coach_same']:.0f} of 100 sets"])
        v = a['speed_kmh'] / 3.6; u = np.radians(a['angle_deg']); end = np.array([q['best_x'], 0, -q['best_deep']]); f = (end - ball) * [1, 0, 1]; f /= np.linalg.norm(f); t = np.linspace(0, 1.2, 60); path = np.stack([ball[0] + f[0] * v * np.cos(u) * t, ball[1] + v * np.sin(u) * t - 6.8 * t * t, ball[2] + f[2] * v * np.cos(u) * t], 1); z = path[:, 2]; hit = (path[:, 1] < .95) & (z < .05); stop = int(np.argmax(hit)) if hit.any() else len(path); x, yi = card(13, 'GPT-5.4 as a coach', None, path[:stop + 1], GPT); words(x, yi - 2.75 * mm, ['cross-court, firm', f"{a['speed_kmh']} km/h, {a['angle_deg']}° up", 'lands in the net' if G['gpt']['flown']['where'] == 'net' else 'lands ' + G['gpt']['flown']['where']])
        x, yi = card(14, 'What he did', None, [np.array(p) for p in S['legs'] if q['land_z'] - .02 <= p[2] <= ball[2] + .01], HexColor('#ffe14d')); words(x, yi - 2.75 * mm, ['to the middle', f"{q['kmh']:.0f} km/h, {np.degrees(q['up']) if abs(q['up']) < 1.2 else q['up']:.0f}° up", f"lands {abs(q['land_z']):.1f} m past the net"])
    c.save(); print(kind, 'drawn', np.round(mean, 2), 'legs', len(S['legs'] or []))
if __name__ == '__main__': [draw(k) for k in (sys.argv[1:] or ['pro', 'me'])]
