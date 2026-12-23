// For the app: in how many of 100 versions of the coach the target of each filmed shot stays what the page advises, and between which depths four out of five versions aim.
import { readFileSync, writeFileSync } from 'node:fs';
import { advices } from '../../athelete_app/src/replay/verdict.js';
const S = JSON.parse(readFileSync(new URL('../out/coach_depth.json', import.meta.url))).sims, out = {}, q = (l, p) => l[Math.round((l.length - 1) * p)];
advices().forEach(({ n, a }, i) => { const B = S.map(s => s.balls[i]); if (B.some(b => b[0] !== n)) throw Error('order'); const d = B.map(b => b[2]).sort((x, y) => x - y); out[n] = [Math.round((100 * B.filter(b => b[3] === a.best.aim).length) / B.length), +q(d, .1).toFixed(1), +q(d, .9).toFixed(1)]; });
writeFileSync(new URL('../../athelete_app/src/replay/sure.json', import.meta.url), JSON.stringify(out) + '\n'); const v = Object.values(out).map(x => x[0]).sort((a, b) => a - b); console.log(v.length, 'balls; the target holds in', v[v.length >> 1], 'of 100 for the ball in the middle; lowest', v[0], 'highest', v.at(-1));
