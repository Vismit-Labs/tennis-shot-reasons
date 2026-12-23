"""Study A3: does the direction of a shot change who wins the point, and how much would following the model's best direction bring?

Baseline drives only (forehand or backhand, nobody at the net). Everything is cross-fitted: a match is never judged by a model that has seen it."""
import numpy as np, pandas as pd, lightgbm as lgb, json, sys, time
from common import *
XF = [f for f in FEATS]
def data(years=(2017, 2026), extra=None):
    D = load(); D = D[(D.year >= years[0]) & (D.year <= years[1]) & D.kind.isin([1, 2]) & (D.net1 == 0) & (D.app1 == 0) & (D.kind1.isin([1, 2, 3, 4]))].reset_index(drop=True); return D
def crossfit(D, folds=4, feats=XF, seed=0, rounds=300, players=True):
    """for every shot: how likely each direction was, and how likely the hitter wins the point with each direction, from models that did not see the match"""
    u = np.unique(D.match.values); r = np.random.default_rng(seed); f = dict(zip(u, r.integers(0, folds, len(u)))); fold = D.match.map(f).values; n = len(D); E, Q = np.zeros((n, 3)), np.zeros((n, 3)); y = D.y.values.astype(int) - 1; w = D.won.values.astype(int); cat = [c for c in CATS if c in feats]
    for k in range(folds):
        a, b = fold != k, fold == k; tr = D[a]
        if players: P = Players(tr); Xa, Xb = P.add(tr, True), P.add(D[b], False)
        else: Xa, Xb = tr, D[b]
        kw = dict(n_estimators=rounds, learning_rate=.06, num_leaves=31, min_child_samples=300, subsample=.7, subsample_freq=1, colsample_bytree=.6, reg_lambda=10, n_jobs=2, verbose=-1, random_state=seed)
        e = lgb.LGBMClassifier(**kw).fit(Xa[feats], y[a], categorical_feature=cat); E[b] = e.predict_proba(Xb[feats])
        A = Xa[feats].copy(); A['act'] = y[a]; q = lgb.LGBMClassifier(**{**kw, 'colsample_bytree': .8}).fit(A, w[a], categorical_feature=cat + ['act'])
        for c in range(3): B = Xb[feats].copy(); B['act'] = c; Q[b, c] = q.predict_proba(B)[:, 1]
        print('  fold', k, a.sum(), b.sum(), flush=True)
    return E, Q, fold
def dr(D, E, Q, pi, clip=.02):
    """doubly robust score of a policy for every shot; its mean is the share of points won if the policy were followed for this one shot and everybody played on as usual"""
    y = D.y.values.astype(int) - 1; w = D.won.values.astype(float); e = np.clip(E, clip, None); i = np.arange(len(D)); return (pi * Q).sum(1) + pi[i, y] / e[i, y] * (w - Q[i, y])
def dr_if(D, E, Q, t, clip=.02):
    """gain over what was played if the best direction replaces the played one only where it adds more than t. Such a policy looks at the shot that was played, so the plain score above would not do:
    where the shot is kept, the gain is exactly nought"""
    y = D.y.values.astype(int) - 1; w = D.won.values.astype(float); i = np.arange(len(D)); b = Q.argmax(1); worse = Q[i, b][:, None] - Q > t; c = (E * worse).sum(1)      # c: how often a shot is replaced in this situation
    return worse[i, y] * (Q[i, b] - w) + (y == b) * c / np.clip(E[i, b], clip, None) * (w - Q[i, b])
def dr_map(D, E, Q, to, clip=.02):
    """gain over what was played of any rule that may look at the shot that was played: `to[i, a]` is the direction that the rule puts in the place of direction a in shot i"""
    n = len(D); i = np.arange(n); y = D.y.values.astype(int) - 1; w = D.won.values.astype(float); d = to[i, y]; s = (d != y) * (Q[i, d] - w)
    for b in range(3): c = (E * ((to == b) & (np.arange(3) != b))).sum(1); s = s + (y == b) * c / np.clip(E[:, b], clip, None) * (w - Q[:, b])
    return s
