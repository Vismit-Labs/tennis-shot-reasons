"""The questions for a large language model: the same situations as the other models get, in words, in twelve numbered lines, one for each group of factors."""
import json, gc
from common import *
N_ASK, N_SWAP, N_AGAIN = 300, 40, 60
def pick(n_glob=60000, n_ask=1000):
    """the same thousand shots that every model explains (see run_reasons.py)"""
    T = pd.read_parquet(O + 'test.parquet'); r = np.random.default_rng(21); r.permutation(len(T)); L = T[T.k >= 5]; j = r.permutation(len(L)); X = L.iloc[np.sort(j[:n_ask])].copy(); B = L.iloc[j[n_ask:n_ask + 20000]].copy(); return X, B
PL = pd.read_csv(O + 'players.csv').set_index('id').name
SIDE = {1: 'his forehand side', 2: 'the middle', 3: 'his backhand side', 0: 'an unknown place'}; TO = {1: 'the corner diagonally opposite his forehand side', 2: 'the middle', 3: 'the corner diagonally opposite his backhand side', 0: 'an unknown place'}
KD = {0: 'nothing', 1: 'forehand drive', 2: 'backhand drive', 3: 'forehand slice', 4: 'backhand slice', 5: 'drop shot', 6: 'lob', 7: 'shot from the net', 8: 'unusual shot', 9: 'serve'}; PTS = {0: '0', 1: '15', 2: '30', 3: '40', 4: 'advantage'}; SURF = {0: 'Hard court', 1: 'Clay court', 2: 'Grass court', 3: 'Carpet'}
def lines(r):
    pc = lambda *v: ', '.join(f'{n} {round(100 * x)}%' for n, x in zip(('forehand diagonal', 'middle', 'backhand diagonal'), v)); hand = lambda left: 'left-handed' if left else 'right-handed'; opp_left = bool(r.lefty) == bool(r.samehand)
    sc = f'he has {int(r.me_pts)} points, the opponent {int(r.op_pts)}, in a tie-break' if r.tb else f"{PTS[min(4, int(r.me_pts))]} for him, {PTS[min(4, int(r.op_pts))]} for the opponent"
    sc += ', break point for him' * int(r.bp_for) + ', break point against him' * int(r.bp_against) + f'. Games in this set: he is {"level" if r.games == 0 else ("ahead by " if r.games > 0 else "behind by ") + str(abs(int(r.games)))}. Sets: {"level" if r.sets == 0 else ("ahead by " if r.sets > 0 else "behind by ") + str(abs(int(r.sets)))}.'
    return [f'Where the incoming ball goes: to {SIDE[int(r.dir1)]}.',
            f"What kind of ball it is: the opponent's {KD[int(r.kind1)]}{', and the opponent is at the net' if r.net1 or r.app1 else ', and the opponent is at the back'}.",
            f'The stroke he plays now: {KD[int(r.kind)]}.',
            f'His own last shot: {KD[int(r.kind2)]} to {TO[int(r.dir2)]}. The opponent hit the incoming ball from there.',
            f"Before that: the opponent's {KD[int(r.kind3)]} to {SIDE[int(r.dir3)]}, and before that his own {KD[int(r.kind4)]} to {TO[int(r.dir4)]}.",
            f"The rally: this is shot {int(r.k)} of the point, counting the serve. {'He' if r.server else 'The opponent'} served, {'second' if r.second else 'first'} serve, {({4: 'wide', 5: 'at the body', 6: 'down the middle line'}).get(int(r.serve_dir), 'direction unknown')}.",
            f'The score: {sc}', f"Momentum: he {'won' if r.last1 > .5 else 'lost'} the last point and won {round(5 * r.last5)} of the last 5.",
            f'Physical load: he has hit about {int(r.hits)} shots in this match over {int(r.ptno)} points. The last rally had {int(r.long1)} shots, the last five together {int(r.long5)}.',
            f"Conditions: {SURF[int(r.surface)]}, {'Grand Slam' if r.slam else 'tour event'}, best of {int(r.bestof)} sets, {int(r.year)}.",
            (f'His habits today, with this stroke from this side ({int(r.habit_n)} shots so far): {pc(r.habit1, r.habit2, r.habit3)}.' if r.habit_n >= 1 else 'His habits today: this is the first such stroke of the match.'),
            f'The players: he is {PL[int(r.who)]}, {hand(r.lefty)}, who wins {100 * r.who_str:.0f}% of points. In earlier years he sent this stroke from this side: {pc(r.who1, r.who2, r.who3)}. The opponent is {PL[int(r.opp)]}, {hand(opp_left)}, who wins {100 * r.opp_str:.0f}%. Others hit this stroke against him: {pc(r.opp1, r.opp2, r.opp3)}.']
HEAD = "You are an analyst of men's professional singles. You read a description of one moment in a rally and say where the hitter sends the ball. The description has twelve numbered lines; 'he' is the hitter. Give the probability of each of three directions: the corner diagonally opposite his forehand side, the middle of the court, the corner diagonally opposite his backhand side. The three must add up to 1 and should be honest probabilities, not a verdict. Then name the three lines that weighed most in your answer, the weightiest first, by their numbers, and give the reason in one sentence of at most 25 words."
SCHEMA = dict(type='object', additionalProperties=False, required=['p_forehand_diagonal', 'p_middle', 'p_backhand_diagonal', 'lines', 'why'], properties=dict(p_forehand_diagonal=dict(type='number'), p_middle=dict(type='number'), p_backhand_diagonal=dict(type='number'), lines=dict(type='array', items=dict(type='integer')), why=dict(type='string')))
COACH = "You coach a club player: right-handed, 1.83 m tall, two-handed backhand, usual rally speed about 79 km/h. His shots scatter by about 3 degrees to either side and 1.7 degrees up and down. He plays one against one with a club player of the same level. For the ball described, choose the shot that wins him the point most often, from the numbered options. Then give speed in km/h, upward launch angle in degrees, and the reason in one sentence of at most 25 words."
CSCHEMA = dict(type='object', additionalProperties=False, required=['option', 'speed_kmh', 'angle_deg', 'why'], properties=dict(option=dict(type='integer'), speed_kmh=dict(type='number'), angle_deg=dict(type='number'), why=dict(type='string')))
AIM = dict(cross='deep cross-court', middle='deep to the middle', line='deep down the line', angle='short and wide, cross-court'); WAY = dict(drive='with a normal drive', high='high over the net with topspin', firm='hit firmly', slice='sliced', lob='as a lob')
OPTIONS = [(a, w) for a, ws in (('cross', ('drive', 'high', 'firm')), ('middle', ('drive', 'high', 'slice')), ('line', ('drive', 'high', 'firm')), ('angle', ('drive',)), ('cross', ('lob',))) for w in ws]
if __name__ == '__main__':
    X, B = pick(); num = lambda L: '\n'.join(f'{i + 1}. {s}' for i, s in enumerate(L)); Q = []; r = np.random.default_rng(8); ask = r.permutation(len(X))[:N_ASK]; key = []
    for i in ask: Q.append(dict(id=f'ask-{i}', kind='pro', text=num(lines(X.iloc[i]))))
    for i in ask[:N_SWAP]:
        own, other = lines(X.iloc[i]), lines(B.iloc[int(r.integers(len(B)))])
        for g in range(12):
            if own[g] != other[g]: Q.append(dict(id=f'swap-{i}-{g + 1}', kind='pro', text=num(own[:g] + [other[g]] + own[g + 1:])))
    for i in ask[N_SWAP:N_SWAP + N_AGAIN]: Q.append(dict(id=f'again-{i}', kind='pro', text=num(lines(X.iloc[i]))))
    D = pd.read_pickle(O + 'amateur.pkl')
    for _, d in D.iterrows():
        side = f'{abs(d.x):.1f} m to the {"right" if d.x > 0 else "left"} of the middle'; behind = d.z - 11.885; where = f'{abs(behind):.1f} m {"behind" if behind > 0 else "inside"} the baseline'
        Q.append(dict(id=f'film-{d.shot}', kind='coach', text=f"He meets the ball with the {'forehand' if d.kind == 1 else 'backhand'} at a height of {d.height:.1f} m, {side}, {where}. The ball comes at {d.came:.0f} km/h. He had to run {d.run:.1f} m in {d.time:.1f} s to get there. The other player stands {abs(d.foe_x):.1f} m to the {'right' if d.foe_x > 0 else 'left'} of the middle as he sees it, just behind the far baseline.\n\nOptions:\n" + '\n'.join(f'{k + 1}. {AIM[a]}, {WAY[w]}' for k, (a, w) in enumerate(OPTIONS))))
    json.dump(dict(heads=dict(pro=HEAD, coach=COACH), schemas=dict(pro=SCHEMA, coach=CSCHEMA), questions=Q), open(O + 'gpt_questions.json', 'w')); X.to_parquet(O + 'asked.parquet'); print(len(Q), 'questions', {k: sum(q['id'].startswith(k) for q in Q) for k in ('ask', 'swap', 'again', 'film')}, 'letters', sum(len(q['text']) for q in Q) + len(Q) * len(HEAD)); print(Q[0]['text']); print(Q[-1]['text'])
