# Analysis plan

Written on 23 December 2026, before any model was fitted. Changes after that are listed at the end.

## Question

When a tennis player meets a ball in a rally, which shot does he choose, can open-source models foresee it, do they give the same reasons, and which choice wins more points? What do such models say about one amateur?

## Data

- **A. Professionals.** Men's matches of the Match Charting Project (CC BY-NC-SA 4.0). A decision is every shot from the server's first groundstroke on (shot 3 of a point), when the direction of this shot and of the incoming one was charted.
- **B. One amateur on video.** 78 of his shots in 27 one-against-one rallies, rebuilt in three dimensions from one 11-minute phone video.
- **C. The same amateur's training sessions.** A further part on personal data. It is not reported in the paper, and its details are left out of this public copy.

## A1. Prediction

- Target: direction of the shot, three classes, in the hitter's own frame (left-handers are mirrored).
- Training matches up to 2021, tuning 2022, test 2023 to 2026. The test years are used once.
- Models: overall shares; a frequency table by stroke and incoming side; a backed-off Markov table; naive Bayes; logistic regression; k nearest neighbours; decision tree; random forest; extremely randomised trees; histogram gradient boosting; XGBoost; LightGBM; CatBoost; explainable boosting machine; multilayer perceptron; gated recurrent network; transformer.
- All tabular models get the same features and the same training shots.
- Primary measure: log loss. Also accuracy, macro F1, Brier score, expected calibration error.
- Uncertainty: 95% intervals from resampling whole matches. Differences between models are paired.
- Comparisons that decide: each model against the frequency table, and the best model against logistic regression.

## A2. Reasons

- Twelve groups of features, fixed now: incoming side; incoming ball; stroke used; own last shot; earlier rally; serve and rally length; score; momentum; physical load in the match; conditions; habits in this match; players.
- Global reasons: rise in log loss when a group is shuffled between shots of the test set.
- Local reasons: Shapley values of the twelve groups for single shots.
- Agreement between models: rank correlation of the groups, and how often two models that foresee the same direction with nearly the same probability name the same first reason.
- Check with a known answer: simulated players whose true reasons are set by us. Which models and which method give them back?

## A3. Which choice wins

- Point won or lost by the hitter, given the situation and the direction. Cross-fitted by match.
- Value of following the model's best direction instead of the played one: doubly robust estimate, resampling matches.
- How strong an unseen factor (the hitter's position, the speed of the ball) would have to be to undo the result.

## A4. Players

Djokovic, Federer, Nadal and other much-charted players: how foreseeable each is, what drives each one's choice, and how the played choice compares with the model's.

## B. The amateur's filmed shots

His rallies are written in the same notation. What each model expects from the average professional and from each of the three players off the same ball; how that compares with what he played and with a physics-based coach that knows speed, height and position. With 67 answered balls this is a case study, and it is reported as one.

## C. The amateur's training sessions

Not reported in the paper. Left out of this public copy, because the data are personal.

## Changes after the plan was written

Every one of these came after the first scores of study A1 had been seen, unless noted. With one exception (number 9), no model, setting or input was changed after its score on the test years was known. The plan was not registered, and the public repository was made when the study was finished, so its history does not show the order of plan and results.

1. k nearest neighbours: 100,000 training shots and 200,000 test shots (memory and time). Decided before its score was known.
2. Reasons: whole factors are exchanged instead of columns. A player's shares are given for one stroke from one side, so shuffling the column also shuffled stroke and side. The first, plain version is still computed and reported beside it.
3. The number of explained shots went from 1,000 to 2,000 and of walks from 32 to 64 a shot, to lower the noise. Only shots from the fifth of a rally on are explained (59% of the test shots).
4. A language model (GPT-5.4) was added as an eighteenth reader of the same shots. Its questions were written before the repairs of number 8.
5. The value of a choice is estimated on 2019 to 2026 (men and women).
6. The women's charts were added: forecasts, reasons, agreement and values were repeated with unchanged code and settings. Simulated players, great players, the language model and return depth were not.
7. The physics coach is asked again under many sets of its own assumptions.
8. A check of the code (23 December, by a second instance of the AI assistant that wrote it) led to these repairs, after which everything was computed again from the charts: three spellings of the notation that had cut rallies short (1% more decisions, most of them Nadal's in early 2014); points and matches that are in the files twice; one hand for each player; the score of policies that look at the played shot; learning curve with matches in random order; only possible situations for the amateur's balls; the standard error of Shapley values taken over pairs of walks.
9. Explainable boosting was first run without pairs of factors, to save time. After its score was known it was given 20 pairs of its own finding.
10. A critical reading of a draft (23 December, by a third instance of the same assistant) led to these changes: the test with simulated players was repeated with separate draws and equal numbers of walks for both ways of asking, because the first version favoured whole factors; the coach may choose its depth, because the first version only knew deep targets and so its advice to hit deeper was built in; thirteen shots of the amateur that leave the picture are no longer counted with a direction; bounds for hidden factors; whole factors exchanged for the language model too; training on all decisions before 2022; agreement by chance measured.
11. Part C is not reported in the paper.
