"""Budget-aware selectors. Only the Review object can reveal a new outcome."""
import numpy as np
from policies import ordered


def backwards(width, weight, keep, tie, scale):
    """Choose a fixed-size panel by repeatedly discarding its least costly row.

    Each omitted unit of uncertainty multiplies the attainable utility of its
    model pair by exp(-1/scale). Several discarded rows hurting the same pair
    therefore cost less than sacrificing the first row of another live pair.
    """
    d = width / scale
    cost = -np.expm1(-d)
    survive = np.ones(len(width), bool)
    value = weight.copy()
    for _ in range(len(width) - keep):
        loss = cost @ value
        pool = np.flatnonzero(survive)
        minimum = loss[pool].min()
        row = pool[loss[pool] <= minimum + 1e-14]
        cut = row[tie[row].argmax()]
        survive[cut] = False
        value *= 1 - cost[cut]
    return survive


def select(arc, review, tie, budget, policy, pct=5):
    n = len(tie)
    batch = (n*pct + 99)//100
    low = arc.lo.sum(0).astype('i8')
    high = arc.hi.sum(0).astype('i8')
    projection = arc.old.sum(0).astype(float) / 1000
    width = (arc.hi - arc.lo).astype(float) / 2000
    original_count = arc.different.sum(0)
    chance = np.zeros_like(projection)
    pending = original_count.copy()
    chosen = []
    while len(chosen) < budget:
        rows = np.flatnonzero(~review.open)
        unk = (low <= 0) & (high > 0)
        if not unk.any():
            order = rows[np.argsort(tie[rows])]
            return np.asarray(chosen + order[:budget-len(chosen)].tolist(), dtype=int)
        root = np.sqrt(1 + pending)
        forecast = projection.copy()
        if policy in ('extrapolate', 'focus_forecast', 'panel_forecast'):
            sampled = original_count - pending
            forecast += pending * chance / (12 + sampled)
        deficit = np.maximum(-low / 1000, 0)
        penalty = 1 + np.maximum(-forecast, 0)/root
        weight = unk / ((1 + deficit) * penalty**2)
        if policy in ('focus', 'focus_forecast', 'panel_forecast', 'panel'):
            weight = weight**2
        if policy == 'margin_only':
            weight = unk / (1 + deficit)
        available = width[rows][:, unk]
        weights = weight[unk]
        local_score = available @ weights
        left = budget-len(chosen)
        if policy in ('panel', 'panel_forecast'):
            # Restrict to pairs and rows with public uncertainty. A tiny
            # uncertainty width from a possible withdrawal remains in scope.
            scale = np.maximum(1.0, np.sqrt(1 + pending[unk])/2)
            panel = backwards(available, weights, left, tie[rows], scale)
            local = ordered(local_score, tie[rows], panel)
        else:
            local = ordered(local_score, tie[rows])
        selected = rows[local[:min(batch,left)]]
        observed = review.query(selected)
        delta = (observed - arc.old[selected]).sum(0) / 1000
        # Corrections from equal-output withdrawals have negligible margin
        # weight, and are already exactly counted in the projection.
        chance += ((observed - arc.old[selected]) * arc.different[selected]).sum(0)/1000
        low += (observed - arc.lo[selected]).sum(0)
        high -= (arc.hi[selected] - observed).sum(0)
        projection += delta
        pending -= arc.different[selected].sum(0)
        chosen.extend(selected.tolist())
    return np.asarray(chosen, dtype=int)


def sampled_second_moment(arc, rng):
    """PPS without replacement, with a fixed 5% uniform exploration mixture."""
    from policies import static_scores
    risk = static_scores(arc, irt=False)['second_moment']
    prob = np.full(len(risk), 1/len(risk))
    if risk.sum():
        prob = .95*risk/risk.sum() + .05*prob
    return np.argsort(rng.exponential(size=len(prob))/prob)
