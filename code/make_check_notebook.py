"""Write and run notebooks/08_check_it_yourself.ipynb: the main numbers of the short paper, each in a few lines.

Run code/make_checks.py first. Usage: python3 code/make_check_notebook.py"""
import os

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
REPOSITORY = 'Vismit-Labs/tennis-shot-reasons'
COLAB = f'https://colab.research.google.com/github/{REPOSITORY}/blob/main/notebooks/08_check_it_yourself.ipynb'

CELLS = [
    ('text', f'''# Check it yourself

The main numbers of the paper *Cross-Court or Down the Line? Testing the Reasons Models Give for Tennis Shots*, each worked out in a few lines.

- [Open this page in Google Colab]({COLAB}), then run one box after the other with the play button at its left. Nothing has to be installed.
- The files are small tables with one row per shot. The professional shots come from the [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) by Jeff Sackmann and volunteers (CC BY-NC-SA 4.0).
- Under each check it says what the paper claims. If a number is different, the paper is wrong or the file is. Please tell us.'''),
    ('code', f'''import os
import numpy as np
import pandas as pd

here = 'check_data/'
online = 'https://raw.githubusercontent.com/{REPOSITORY}/main/notebooks/check_data/'
folder = here if os.path.exists(here) else online'''),

    ('text', '''## 1. How far does a simple table get?

First, look at the shots the models learned from. Each row is one shot: who hit it, the stroke, the side the ball came to, and the side it went to. The sides are named after a right-hander: his forehand side, the middle, his backhand side.'''),
    ('code', '''learn = pd.read_csv(folder + '1_training_shots.csv.gz')
print(len(learn), 'shots')
learn.head()'''),
    ('text', 'The table is one line. For each stroke and each side the ball comes to, it takes the direction that was played most often.'),
    ('code', '''table = learn.groupby(['stroke', 'came_to']).went_to.agg(lambda shots: shots.mode()[0])
table'''),
    ('text', 'Now the test: later shots that were not used for the table. How often is the table right? And how often is somebody right who always gives the most common answer?'),
    ('code', '''test = pd.read_csv(folder + '2_test_shots.csv.gz')
test = test.join(table.rename('table_says'), on=['stroke', 'came_to'])

always = learn.went_to.mode()[0]
print(len(test), 'shots')
print(f"always '{always}':  {(test.went_to == always).mean():.1%}")
print(f"the table:               {(test.went_to == test.table_says).mean():.1%}")'''),
    ('text', '**The paper says:** 600,016 shots to learn from, 1,130,329 shots for the test, 42.0% and 46.9%.'),

    ('text', '''## 2. How far does the best model get?

The best single model is a small neural network that reads the rally shot by shot (GRU). Training it takes a while, so the file holds its first guess for each test shot.'''),
    ('code', '''print(f"the best model: {(test.went_to == test.best_model_says).mean():.1%}")'''),
    ('text', '**The paper says:** 51.7%.'),

    ('text', '''## 3. Why the usual way gives "who is playing" too much weight

First with two made-up players, A and B, who **play exactly alike**: 60% of their forehands and 40% of their backhands go cross-court. The model knows these numbers. Because A and B are the same, it cannot matter who is playing. The weight of "who is playing" has to be zero.

A guess is scored with the *log loss*: a small number is good, and a confident wrong guess costs a lot.'''),
    ('code', '''random = np.random.default_rng(1)
n = 200_000
player = random.choice(['A', 'B'], n)
stroke = random.choice(['forehand', 'backhand'], n)
share = {('A', 'forehand'): 0.60, ('A', 'backhand'): 0.40,
         ('B', 'forehand'): 0.60, ('B', 'backhand'): 0.40}

number = np.array([share[p, s] for p, s in zip(player, stroke)])     # what the model knows about each shot
cross_court = random.random(n) < number                              # what then happens

def loss(guess):
    return -np.log(np.where(cross_court, guess, 1 - guess)).mean()

# the usual way: shuffle the numbers between the shots. A forehand can now carry a backhand number
usual = random.permutation(number)

# the fairer way: put another player into the shot and look up his number for the same stroke
another = random.choice(['A', 'B'], n)
fairer = np.array([share[p, s] for p, s in zip(another, stroke)])

print(f"weight of 'who is playing', usual way:  {loss(usual) - loss(number):.3f}")
print(f"weight of 'who is playing', fairer way: {loss(fairer) - loss(number):.3f}")'''),
    ('text', '''The usual way finds a weight where there is none. The fairer way finds zero.

Now a real model (LightGBM) on 60,000 real test shots. The file says how likely the model thought the direction the ball really took: with everything as it was, after the usual way, and after the fairer way (done twice).'''),
    ('code', '''p = pd.read_csv(folder + '3_who_is_playing.csv.gz')
log_loss = -np.log(p).mean()

usual = log_loss.usual_way - log_loss.as_it_was
fairer = (log_loss.fairer_way + log_loss.fairer_way_again) / 2 - log_loss.as_it_was
print(f"usual way:  {usual:.3f}")
print(f"fairer way: {fairer:.3f}")
print(f"the usual way makes it look {usual / fairer:.1f} times as important")'''),
    ('text', '**The paper says:** 0.083, 0.013 and 6.2 times for this model, and between five and eight times for the twelve models.'),

    ('text', '''### Do not trust the file? Train a model of your own

This box does the whole thing again with a new and much smaller model, from the shots above. The habits of each player (how often he goes to each side with this stroke from this side) come from the first half of the training shots. The model learns from the second half. It takes about half a minute.'''),
    ('code', '''from sklearn.ensemble import HistGradientBoostingClassifier

sides = ['backhand side', 'forehand side', 'middle']
first, second = learn[:len(learn) // 2], learn[len(learn) // 2:]

counts = first.groupby(['hitter', 'stroke', 'came_to']).went_to.value_counts().unstack(fill_value=0)[sides]
everybody = first.groupby(['stroke', 'came_to']).went_to.value_counts(normalize=True).unstack()[sides]

def habits(hitter, stroke, came_to):
    own = counts.reindex(pd.MultiIndex.from_arrays([hitter, stroke, came_to])).fillna(0).to_numpy()
    all_players = everybody.reindex(pd.MultiIndex.from_arrays([stroke, came_to])).to_numpy()
    return (own + 60 * all_players) / (own.sum(axis=1, keepdims=True) + 60)     # with few shots, lean on all players

strokes = sorted(learn.stroke.unique())

def what_the_model_sees(stroke, came_to, habit):
    return np.column_stack([stroke.map(strokes.index), came_to.map(sides.index), habit])

model = HistGradientBoostingClassifier(random_state=0)
model.fit(what_the_model_sees(second.stroke, second.came_to, habits(second.hitter, second.stroke, second.came_to)), second.went_to)
print('the model is trained')'''),
    ('text', 'Now both ways of asking, on 100,000 test shots.'),
    ('code', '''some = test.sample(100_000, random_state=1).reset_index(drop=True)
truth = some.went_to.map(list(model.classes_).index).to_numpy()

def score(habit):
    p = model.predict_proba(what_the_model_sees(some.stroke, some.came_to, habit))
    return -np.log(p[np.arange(len(some)), truth]).mean()

real = habits(some.hitter, some.stroke, some.came_to)

# the usual way: the habit numbers are shuffled between the shots
usual = score(random.permutation(real)) - score(real)

# the fairer way: another real player, with his habits for the same stroke from the same side
another = some.hitter.sample(frac=1, random_state=2).reset_index(drop=True)
fairer = score(habits(another, some.stroke, some.came_to)) - score(real)

print(f"usual way:  {usual:.3f}")
print(f"fairer way: {fairer:.3f}")
print(f"the usual way makes it look {usual / fairer:.0f} times as important")'''),
    ('text', '**What you should see:** the usual way gives "who is playing" many times the weight of the fairer way. The numbers are not the ones in the paper, because this small model knows only the stroke, the side and the habits.'),

    ('text', '''## 4. GPT-5.4

How often is it right, and what does it name as its first reason?'''),
    ('code', '''gpt = pd.read_csv(folder + '4_gpt_guesses.csv')
print(len(gpt), 'shots')
print(f"right: {(gpt.gpt_says == gpt.went_to).mean():.0%}")
gpt.first_reason.value_counts(normalize=True).map('{:.0%}'.format)'''),
    ('text', 'For 80 shots, one piece of information after the other was exchanged, to see what really moves its answer most. Is that the reason it had named first?'),
    ('code', '''reasons = pd.read_csv(folder + '4_gpt_reasons.csv')
same = reasons.named_first == reasons.moved_it_most
print(f"{same.sum()} of {len(reasons)} = {same.mean():.0%}")

# what chance alone would give: compare its reasons with what moved it at other shots
by_chance = [(reasons.named_first.values == random.permutation(reasons.moved_it_most.values)).mean() for _ in range(2000)]
print(f"by chance: {np.mean(by_chance):.0%}")'''),
    ('text', 'And as a coach: where would the shots land that it proposed for 67 filmed balls?'),
    ('code', '''coach = pd.read_csv(folder + '4_gpt_coach.csv')
print('into the net, asked plainly:              ', (coach.asked_plainly == 'net').sum(), 'of', len(coach))
print('into the net, told to work out the flight:', (coach.told_to_work_out_the_flight == 'net').sum(), 'of', len(coach))'''),
    ('text', '**The paper says:** 49% right; the habits of the day named first in 86%; the first reason is what moved it most in 38%, by chance 33%; 58 and 19 of 67 balls into the net.'),

    ('text', '''## 5. The film

The author's own shots whose direction the film shows. The first number says how far from the centre line the ball passes the far baseline, seen from his end: minus is to his left, plus to his right. He is right-handed, so a forehand cross-court goes to his left and a backhand cross-court to his right.'''),
    ('code', '''film = pd.read_csv(folder + '5_my_shots.csv')
film.head()'''),
    ('code', '''edge = 8.23 / 2 * 0.4          # half of the singles court is 4.115 m wide, and the middle is its inner 40%

def way(shot):
    if abs(shot.metres_right_of_centre) <= edge:
        return 'to the middle'
    goes_left = shot.metres_right_of_centre < 0
    return 'cross-court' if goes_left == (shot.stroke == 'forehand') else 'the other way'

film['way'] = film.apply(way, axis=1)
film.groupby('way').speed_kmh.agg(shots='count', typical_speed='median').round(0)'''),
    ('text', '**The paper says:** 38 to the middle, 9 cross-court, 4 the other way, with typical speeds of 78, 88 and 80 km/h.'),
]


def main():
    book = nbformat.v4.new_notebook()
    make = {'text': nbformat.v4.new_markdown_cell, 'code': nbformat.v4.new_code_cell}
    book.cells = [make[kind](text) for kind, text in CELLS]
    for number, cell in enumerate(book.cells):
        cell['id'] = f'cell-{number}'
    book.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                     'language_info': {'name': 'python'}}
    NotebookClient(book, timeout=300, kernel_name='python3', resources={'metadata': {'path': ROOT + 'notebooks'}}).execute()
    for cell in book.cells:
        cell.metadata.pop('execution', None)
    nbformat.write(book, ROOT + 'notebooks/08_check_it_yourself.ipynb')
    for cell in book.cells:
        if cell.cell_type == 'code':
            for output in cell.outputs:
                print(output.get('text') or output.get('data', {}).get('text/plain', ''))
                print('-' * 40)


if __name__ == '__main__':
    main()
