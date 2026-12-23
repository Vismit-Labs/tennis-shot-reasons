"""Cameras from the white lines. World: x west, y up, z north, metres, from the middle of his court."""
import numpy as np, cv2
from scipy.optimize import least_squares
def ridge(g, line, half, x0, x1, step=4):  # points along a bright line near a first guess (two points)
    (ax, ay), (bx, by) = line; out = []
    for x in np.arange(max(x0, 1), min(x1, g.shape[1] - 2), step):
        y = ay + (by - ay) * (x - ax) / (bx - ax); lo, hi = int(y - half), int(y + half) + 1
        if lo < 2 or hi > g.shape[0] - 3: continue
        c = g[lo:hi, int(x) - 1:int(x) + 2].mean(1).astype(float); c = c - np.minimum(np.linspace(c[0], c[-1], len(c)), c.min() + 6); i = int(np.argmax(c))
        if c[i] < 5: continue
        w = c[max(0, i - 2):i + 3]; out.append((x, lo + max(0, i - 2) + (w * np.arange(len(w))).sum() / w.sum()))
    return np.array(out)
def rot(r): return cv2.Rodrigues(np.array(r, float))[0]
class Cam:
    def __init__(s, p, size): s.p = np.array(p, float); s.size = size  # f, k1, eye(3), rvec(3) (world -> camera: x right, y down, z ahead)
    def project(s, X):
        f, k, *r = s.p; X = np.atleast_2d(X); C = (X - np.array(r[:3])) @ rot(r[3:6]).T; z = np.maximum(C[:, 2], 1e-3); u, v = C[:, 0] / z, C[:, 1] / z; q = 1 + k * (u * u + v * v); return np.c_[s.size[0] / 2 + f * u * q, s.size[1] / 2 + f * v * q]
    def ray(s, uv):
        f, k, *r = s.p; uv = np.atleast_2d(uv); d = (uv - np.array(s.size) / 2) / f; e = d.copy()
        for _ in range(8): e = d / (1 + k * (e ** 2).sum(1, keepdims=True))
        D = np.c_[e, np.ones(len(e))] @ rot(r[3:6]); return np.array(r[:3]), D / np.linalg.norm(D, axis=1, keepdims=True)
    def ground(s, uv, y=0.0): o, d = s.ray(uv); t = (y - o[1]) / d[:, 1]; return o + d * t[:, None]
def look(eye, to):  # rotation vector of a camera at eye that looks at `to`
    z = np.array(to, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x); return cv2.Rodrigues(np.stack([x, y, z]))[0].ravel()
def fit(lines, size, p0, prior=None, extra=None, wide=(0.02,)):
    """lines: [(world a, world b, points in the picture)]"""
    def res(p):
        c = Cam(p, size); r = []
        for a, b, pts in lines:
            L = c.project(np.array(a) + (np.array(b) - np.array(a)) * np.linspace(0, 1, 60)[:, None]); d = pts[:, None] - L[None]; j = np.argmin((d ** 2).sum(2), 1); j0 = np.clip(j, 1, 58); t = L[j0 + 1] - L[j0 - 1]; t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; e = pts - L[j0]; r.append((e[:, 0] * t[:, 1] - e[:, 1] * t[:, 0]) * np.sqrt(80 / len(pts)))
        r.append([p[1] * 60]);
        if extra: r.append(extra(c))
        if prior is not None: r.append((np.array(p) - prior[0]) / prior[1])
        return np.concatenate([np.ravel(x) for x in r])
    s = least_squares(res, p0, x_scale=[100, .05, 1, .3, 1, .1, .1, .1], loss='soft_l1', f_scale=1.5, max_nfev=400); return Cam(s.x, size), res(s.x)
