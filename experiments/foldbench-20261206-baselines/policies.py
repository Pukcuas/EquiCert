"""Item selectors. Construction sees only the archived answers and old correctness."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Archive:
    bits: np.ndarray
    different: np.ndarray
    old_diff: np.ndarray
    old: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    groups: np.ndarray
    left: np.ndarray
    right: np.ndarray


def ordered(score, tie, allowed=None):
    ids = np.arange(len(score)) if allowed is None else np.flatnonzero(allowed)
    return ids[np.lexsort((tie[ids], -score[ids]))]


def irt_discrimination(bits):
    """Regularized MAP 2PL with logit a_j theta_m + b_j. Old responses only."""
    x = bits.astype(float)
    n, m = x.shape
    ability = (x.mean(0) - x.mean()) / max(x.mean(0).std(), 0.02)
    slope = np.ones(n)
    rate = (x.sum(1) + 0.5) / (m + 1)
    intercept = np.log(rate / (1 - rate))
    params = np.concatenate((ability, slope, intercept))
    center = np.concatenate((np.zeros(m), np.ones(n), np.zeros(n)))
    first = np.zeros_like(params)
    second = np.zeros_like(params)
    for step in range(1, 251):
        theta = params[:m]
        a = params[m:m+n]
        b = params[m+n:]
        eta = np.clip(a[:, None] * theta + b[:, None], -30, 30)
        error = 1 / (1 + np.exp(-eta)) - x
        gradient = np.concatenate((a @ error, error @ theta, error.sum(1))) + params - center
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient ** 2
        params -= 0.04 * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
    return params[m:m+n].copy()


def static_scores(arc, irt=True):
    agree = arc.groups[:, :, None] == arc.groups[:, None, :]
    mass = agree.mean(2)
    second = np.sqrt((arc.different * (mass[:, arc.left] + mass[:, arc.right])).mean(1))
    out = {
        'uniform': np.zeros(len(arc.bits)),
        'old_bits': np.count_nonzero(arc.old_diff, axis=1),
        'answers': arc.different.sum(1),
        'entropy': -np.log(mass).mean(1),
        'second_moment': second,
    }
    if irt:
        out['irt_disc'] = irt_discrimination(arc.bits)
    return out


def cluster_at_budget(bits, k, tie, rng):
    """Frequency-weighted k-means++ / Lloyd on old score rows, then one real medoid per cluster."""
    patterns, inverse, frequency = np.unique(bits, axis=0, return_inverse=True, return_counts=True)
    patterns = patterns.astype(float)
    inverse = inverse.ravel()
    n_unique = len(patterns)
    clusters = min(n_unique, k)
    if clusters == n_unique:
        assigned = np.arange(n_unique)
        centers = patterns
    else:
        initial = [int(rng.choice(n_unique, p=frequency/frequency.sum()))]
        nearest = np.full(n_unique, np.inf)
        for _ in range(1, clusters):
            dist = np.square(patterns - patterns[initial[-1]]).sum(1)
            nearest = np.minimum(nearest, dist)
            prob = nearest * frequency
            initial.append(int(rng.choice(n_unique, p=prob/prob.sum())))
        centers = patterns[initial].copy()
        last = None
        for _ in range(80):
            distances = (patterns ** 2).sum(1)[:, None] + (centers ** 2).sum(1) - 2 * patterns @ centers.T
            assigned = distances.argmin(1)
            if last is not None and np.array_equal(assigned, last):
                break
            last = assigned.copy()
            count = np.bincount(assigned, weights=frequency, minlength=clusters)
            total = np.zeros_like(centers)
            np.add.at(total, assigned, patterns * frequency[:, None])
            populated = count > 0
            centers[populated] = total[populated] / count[populated, None]
    membership = assigned[inverse]
    distance = np.square(bits - centers[membership]).sum(1)
    candidates = np.lexsort((tie, distance, membership))
    chosen = candidates[np.r_[True, np.diff(membership[candidates]) != 0]]
    mask = np.ones(len(bits), dtype=bool)
    mask[chosen] = False
    return np.r_[chosen, ordered(np.zeros(len(bits)), tie, mask)[:k-len(chosen)]]


class Review:
    """The action reveals a paid batch only. Every row is charged once."""
    def __init__(self, outcomes):
        self._outcomes = outcomes
        self.open = np.zeros(len(outcomes), bool)

    def query(self, indices):
        assert len(np.unique(indices)) == len(indices) and not self.open[indices].any()
        self.open[indices] = True
        return self._outcomes[indices].copy()


def adaptive(arc, reviewer, tie, method, batch_pct=5):
    low = arc.lo.sum(0).astype('i8')
    high = arc.hi.sum(0).astype('i8')
    projection = arc.old.sum(0).astype('i8')
    pending = arc.different.sum(0).astype('i8')
    full_width = (arc.hi - arc.lo).astype(float) / 1000
    up = (arc.old - arc.lo).astype(float) / 1000
    batch = (len(tie)*batch_pct + 99) // 100
    history = []
    while not reviewer.open.all():
        unresolved = (low <= 0) & (high > 0)
        if method == 'active_width':
            score = full_width @ unresolved.astype(float)
        else:
            deficit = np.maximum(-low/1000, 0)
            behind = np.maximum(-projection/1000, 0)
            weights = unresolved / ((1 + deficit) * (1 + behind / np.sqrt(1 + pending)) ** 2)
            score = (full_width if method == 'no_direction' else up) @ weights
        remaining = ordered(score, tie, ~reviewer.open)
        if method == 'no_feedback' or not unresolved.any():
            return np.asarray(history + remaining.tolist(), dtype=np.int32)
        selected = remaining[:batch]
        actual = reviewer.query(selected)
        low += (actual - arc.lo[selected]).sum(0)
        high -= (arc.hi[selected] - actual).sum(0)
        projection += (actual - arc.old[selected]).sum(0)
        pending -= arc.different[selected].sum(0)
        history.extend(selected.tolist())
    return np.array(history, dtype=np.int32)

