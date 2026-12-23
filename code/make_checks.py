"""Write the small files that notebooks/08_check_it_yourself.ipynb reads.

Every file is a plain table with one row per shot, taken from the big result files in out/.
Usage: python3 code/make_checks.py"""
import json
import os

import numpy as np
import pandas as pd

from common import O
from features import KINDS
from gpt_eval import answers, prob, tv
from reasons import GN, mix, ready, shuffled
from run_reasons import N_GLOB, find, get, scale

FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/notebooks/check_data/'
DIRECTION = np.array(['not known', 'forehand side', 'middle', 'backhand side'])
PLAYERS = GN.index('Players')
MIDDLE_IN_METRES = 8.23 * 0.2      # the inner 40% of the singles court


def write(table, name):
    table.to_csv(FOLDER + name, index=False)
    print(f'{name:28s} {len(table):9,d} rows  {os.path.getsize(FOLDER + name) / 1e6:.2f} MB')


def shots():
    """All training shots and all test shots; the test shots with the best model's first guess."""
    players = pd.read_csv(O + 'players.csv').set_index('id').name
    for name, file in (('train', '1_training_shots.csv.gz'), ('test', '2_test_shots.csv.gz')):
        rows = pd.read_parquet(f'{O}{name}.parquet', columns=['who', 'kind', 'dir1', 'y'])
        table = pd.DataFrame({'hitter': players.reindex(rows.who).values,
                              'stroke': np.array(KINDS)[rows.kind],
                              'came_to': DIRECTION[rows.dir1],
                              'went_to': DIRECTION[rows.y]})
        if name == 'test':
            table['best_model_says'] = DIRECTION[1 + np.load(O + 'pred/GRU_test.npy').argmax(1)]
        write(table, file)


def who_is_playing():
    """How likely the model LightGBM thought the direction the ball really took, three times:
    with everything as it was, with the players' numbers shuffled, and with another real player (done twice)."""
    test = pd.read_parquet(O + 'test.parquet')
    chosen = np.sort(np.random.default_rng(21).permutation(len(test))[:N_GLOB])  # the same shots as in run_reasons.py
    test = ready(test, chosen)
    rows = test.iloc[chosen].reset_index(drop=True)
    truth = rows.y.values.astype(int) - 1
    scale()
    model = get('LGB')

    def chance_of_truth(table):
        return model.proba(table)[np.arange(len(table)), truth]

    write(pd.DataFrame({'as_it_was': chance_of_truth(rows),
                        'usual_way': chance_of_truth(shuffled(rows, PLAYERS, PLAYERS, raw=True)),
                        'fairer_way': chance_of_truth(shuffled(rows, PLAYERS, PLAYERS)),
                        'fairer_way_again': chance_of_truth(shuffled(rows, PLAYERS, 100 + PLAYERS))}).round(4), '3_who_is_playing.csv.gz')


def gpt():
    """What GPT-5.4 guessed, the reason it named first, what really moved its answer, and where its own shots would land."""
    said = answers()
    asked = pd.read_csv(O + 'gpt_shots.csv')
    test = pd.read_parquet(O + 'test.parquet')
    still_there = find(test, 'gpt_shots.csv') >= 0
    ids = [i for i in range(len(asked)) if still_there[i] and f'ask-{i}' in said]
    write(pd.DataFrame({'went_to': DIRECTION[asked.y.values[ids]],
                        'gpt_says': [DIRECTION[1 + prob(said[f'ask-{i}']).argmax()] for i in ids],
                        'first_reason': [GN[said[f'ask-{i}']['lines'][0] - 1] for i in ids]}), '4_gpt_guesses.csv')

    rows = []
    for i in pd.read_csv(O + 'gpt_pairs.csv')['shot']:
        if f'ask-{i}' not in said:
            continue
        before = prob(said[f'ask-{i}'])
        moved = np.zeros(12)
        for g in range(12):
            # stroke, side, habits and players are exchanged with everything that hangs on them ("fact"), the others as a line
            question = f'fact-{i}-{g + 1}' if f'fact-{i}-{g + 1}' in said else f'swap-{i}-{g + 1}'
            if g in (0, 2) and f'fact-{i}-{g + 1}' not in said:
                continue
            if question in said:
                moved[g] = tv(prob(said[question]), before)
        rows.append({'named_first': GN[said[f'ask-{i}']['lines'][0] - 1], 'moved_it_most': GN[moved.argmax()]})
    write(pd.DataFrame(rows), '4_gpt_reasons.csv')

    coach = pd.DataFrame(json.load(open(O + 'gpt_coach.json')))
    plain = coach[coach.kind == 'film'].set_index('shot')['where']
    careful = coach[coach.kind == 'filmmid'].set_index('shot')['where']
    write(pd.DataFrame({'ball': plain.index, 'asked_plainly': plain.values,
                        'told_to_work_out_the_flight': careful.reindex(plain.index).values}), '4_gpt_coach.csv')


def my_shots():
    """The author's own shots whose direction the film shows."""
    rows = pd.DataFrame(json.load(open(O + 'film_rows.json')))
    rows = rows[rows.best_aim.notna() & rows.land_z.notna() & (rows.land_z < 0) & (rows.open != 2)]
    write(pd.DataFrame({'stroke': rows.kind, 'metres_right_of_centre': rows.cross.round(2),
                        'speed_kmh': rows.kmh.round(1)}), '5_my_shots.csv')


if __name__ == '__main__':
    os.makedirs(FOLDER, exist_ok=True)
    shots()
    who_is_playing()
    gpt()
    my_shots()
