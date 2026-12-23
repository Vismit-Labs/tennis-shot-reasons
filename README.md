# Cross-Court or Down the Line? Testing the Reasons Models Give for Tennis Shots

What seventeen models, a language model and a physics coach say about tennis shot choice. This repository holds the code, the notebooks, the results and the full technical report with all settings, checks and further results: [paper/paper.pdf](paper/paper.pdf), 31 pages. A short paper about the main results is in preparation.

**The question.** A model says where the next tennis shot goes and why. Is the "why" right? Seventeen models forecast 1.8 million charted shots of professional men and women from 2023 to 2026. We test their reasons on samples of these shots and on simulated players whose reasons are known, and then turn to the filmed shots of one amateur.

**The answers, in short**

- The best single model names the right one of three directions for 51.7% of the men's shots. A frequency table by stroke and incoming side is right for 46.9%. Very different models end at nearly the same score.
- Some columns belong to two factors at once, such as a player's cross-court share with this stroke. Shuffling them makes "who is playing" look five to eight times as important, depending on the model, as exchanging the players does. Simulated players whose rules ignore who is playing get such weight too.
- Asked about whole factors, two of the best models with the same forecast name the same first factor for 90% of shots. Chance would give 35%.
- GPT-5.4 forecasts no better than the frequency table, and its stated reason says little about the single shot.
- Between the two sides of the court the direction changes little in who wins the point, except after running around the backhand.
- Models of professionals do not know one amateur, and a physics coach's advice to him depends on assumptions that have to be measured.

## What is where

| Folder | What it holds |
| --- | --- |
| `paper/` | The technical report: LaTeX source, figures, `paper.pdf`. Every number comes from `numbers.tex`, which is written from the result files |
| `notebooks/` | Seven notebooks with the numbers and figures of each part, already run, and [`08_check_it_yourself.ipynb`](notebooks/08_check_it_yourself.ipynb), which works out the main numbers in a few lines from the small files in `check_data/`. It [opens in Google Colab](https://colab.research.google.com/github/Vismit-Labs/tennis-shot-reasons/blob/main/notebooks/08_check_it_yourself.ipynb), nothing has to be installed |
| `code/` | Everything that was run, see below |
| `out/`, `out_w/` | Result files for men and women. Tables with single shots are left out; they are rebuilt from the charts |
| `gpt/` | The questions to GPT-5.4 and the script that asked them. The answers are in `out/gpt_answers*.json` |
| `PROTOCOL.md` | The plan, written before any model was fitted, and every later change |

## Run it again

Python 3.12 or newer with the packages in `code/requirements.txt`; Node 22 for the ball flight. Two processor cores and 8 GB of memory are enough. All of it takes about fifteen hours.

The scripts skip what is already there, and the published results are there. To compute them again, put them aside first and keep only what cannot be computed again: the answers of GPT-5.4, the errors of the film, and the scores from before the check of the code.

```bash
mv out out_published && mv out_w out_w_published && mkdir out out_w
cp out_published/gpt_* out_published/film_error.json out_published/a1_before_check.json out/
```

The coach uses the ball flight of the author's web app, which has to lie next to this folder:

```bash
git clone https://github.com/viditkbhatnagar/athelete_app ../athelete_app
(cd ../athelete_app && git checkout d3a8ec6 && npm install)
```

Then, from this folder:

```bash
bash code/get_data.sh                 # the charts, at the commit that was used
bash code/pipeline_1.sh               # charts -> tables -> scores of all models (men)
TENNIS_OUT=$PWD/out_w/ TENNIS_TOUR=w bash code/pipeline_1.sh      # the same for women
bash code/pipeline_2.sh               # reasons, value, players, known reasons, more training data
TENNIS_OUT=$PWD/out_w/ TENNIS_TOUR=w bash code/pipeline_2.sh
bash code/pipeline_3.sh               # side checks, single columns, the amateur and the coach
python3 code/figures.py && python3 code/build_paper.py && python3 code/make_notebooks.py
```

| Script | What it does |
| --- | --- |
| `parse_charts.py`, `features.py`, `prep.py` | read the notation, build one row per decision, split by year |
| `models.py`, `run_a1.py`, `eval_a1.py`, `run_more.py`, `extras.py` | the seventeen models, their scores, more or fewer shots, factors left out, other draws, one tour's models on the other, a search over settings |
| `reasons.py`, `run_reasons.py`, `columns.py`, `agreement.py`, `effects.py` | reasons by whole factors and by single columns, agreement with chance and retraining as yardsticks |
| `truth.py` | simulated players with known reasons |
| `value.py`, `run_value.py`, `run_rules.py`, `run_depth.py`, `run_players.py` | which direction wins, what rules would bring, hidden factors, great players |
| `make_gpt*.py`, `gpt_eval.py`, `gpt_coach.mjs` | GPT-5.4: questions, scores, stated and measured reasons, its shots flown |
| `amateur.py`, `run_amateur.py`, `film_export.mjs`, `coach_depth.mjs`, `sure.mjs` | the filmed balls, what models expect, the coach under many sets of assumptions |
| `scene/render.py`, `scene/explain.py`, `scene/draw.py` | the two pictures of single shots: a still of the 3D scene in 3840 x 2160, where and why for every model, and the drawing on top |
| `make_checks.py`, `make_check_notebook.py` | the small files and the notebook for checking the main numbers |
| `paper_numbers.py`, `numbers_more.py`, `paper_tables.py`, `figures.py`, `fig_court.py`, `build_paper.py` | numbers, tables, figures and the PDF |

The pictures in `scene/` also need the web app, running at `http://localhost:4173`.

## Data and licences

- **Code:** everything in `code/`, `gpt/ask-gpt.mjs` and the code in the notebooks is under the [MIT licence](LICENSE).
- **Data and results:** the charts are from [The Tennis Abstract Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) by Jeff Sackmann and volunteers, CC BY-NC-SA 4.0. Everything derived from them here is under the same licence, see [LICENSE-DATA.md](LICENSE-DATA.md).
- **Paper:** the MIT licence does not cover the text of the paper.
- **Film:** the videos are private because another person appears in them. The ball data taken from them carry no names and no places.
