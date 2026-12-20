"""Exhaust all anonymous one-bit encoders on three small finite alphabets.

No corpus input or external dependency. Python 3.9+.
Run with --check to validate onebit.csv without writing anything.
"""
import argparse
import csv
from fractions import Fraction
from io import StringIO
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

OUTPUT = Path(__file__).with_suffix(".csv")
CASES = ((3, 3), (4, 3), (5, 2))
PRIORS = (Fraction(1, 4), Fraction(1), Fraction(4), None)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def rising(x, k):
    return prod(x + i for i in range(k))


def partitions(n, q):
    """Restricted growth strings, canonicalized by the first use of each label."""
    return [
        s for s in product(range(q), repeat=n)
        if all(a <= 1 + max(s[:i], default=-1) for i, a in enumerate(s))
    ]


def probability(s, q, alpha):
    """Integrate the Dirichlet prior and sum all distinct label assignments."""
    groups = max(s) + 1
    assignments = prod(q - j for j in range(groups))
    if alpha is None:
        return Fraction(assignments, q ** len(s))
    moments = prod(rising(alpha, s.count(j)) for j in range(groups))
    return assignments * moments / rising(q * alpha, len(s))


def value(m, q, alpha):
    """Expected size of the equality set certified by one m-clique test."""
    hit = (Fraction(1, q ** (m - 1)) if alpha is None
           else q * rising(alpha, m) / rising(q * alpha, m))
    return comb(m, 2) * hit


def state_edges(states, edges):
    return [sum(1 << j for j, (a, b) in enumerate(edges) if s[a] == s[b])
            for s in states]


def guaranteed_edges(masks, width):
    """Every edge accepted in a codeword must occur in EVERY assigned state."""
    common = [(1 << width) - 1]
    for subset in range(1, 1 << len(masks)):
        first = subset & -subset
        common.append(common[subset ^ first] & masks[first.bit_length() - 1])
    common[0] = 0  # unused codeword
    return common


def witness_messages(masks, width):
    """Independent set-cover check of the minimum number of message values.

    One witness edge per nonempty output suffices. The no-equality state,
    if present, needs its own empty output.
    """
    for size in range(width + 1):
        for chosen in combinations(range(width), size):
            cover = sum(1 << j for j in chosen)
            if all(m == 0 or m & cover for m in masks):
                return size + int(0 in masks)
    raise AssertionError("no witness cover")


def subset_probabilities(probabilities):
    totals = [Fraction(0)]
    for p in probabilities:
        totals.extend([x + p for x in totals])
    return totals


def rows(n, q):
    states = partitions(n, q)
    edges = list(combinations(range(n), 2))
    masks = state_edges(states, edges)
    common = guaranteed_edges(masks, len(edges))
    scores = [bin(x).count("1") for x in common]
    all_states = len(scores) - 1
    # Fix the last state in message 1 to quotient out the 0/1 relabeling.
    encoders = range(1 << (len(states) - 1))
    both_useful = sum(bool(common[x] and common[all_states ^ x]) for x in encoders)
    require(not both_useful, "two useful codewords")
    messages = witness_messages(masks, len(edges))
    expected = comb(q + 1, 2) if n > q else comb(n, 2) + 1
    require(messages == expected, "tight lower bound on message count")
    # A fixed nonuniform edge weighting for the independent uniform check.
    weights = [j + 1 for j in range(len(edges))]
    weighted = [sum(w for j, w in enumerate(weights) if mask & (1 << j))
                for mask in common]
    for alpha in PRIORS:
        mass = subset_probabilities([probability(s, q, alpha) for s in states])
        require(mass[-1] == 1, "bad partition probability")
        best = Fraction(-1)
        opt_count = 0
        weighted_best = Fraction(-1)
        test_weighted = alpha is None and q >= 3
        for x in encoders:
            y = all_states ^ x
            score = mass[x] * scores[x] + mass[y] * scores[y]
            if score > best:
                best, opt_count = score, 1
            elif score == best:
                opt_count += 1
            if test_weighted:
                weighted_best = max(weighted_best,
                                    mass[x] * weighted[x] + mass[y] * weighted[y])
        clique = {m: value(m, q, alpha) for m in range(2, n + 1)}
        require(best == max(clique.values()), "one-clique formula")
        if test_weighted:
            require(weighted_best == Fraction(max(weights), q), "weighted pair rule")
        yield dict(n=n, q=q, states=len(states), encoders=len(encoders),
                   two_useful=both_useful, min_messages=messages,
                   min_bits=(messages - 1).bit_length(),
                   prior="iid_uniform" if alpha is None else "symmetric_dirichlet",
                   alpha="" if alpha is None else str(alpha),
                   pair=clique[2], whole=clique[n],
                   best_enum=best, best_clique=max(clique.values()),
                   best_m="|".join(str(m) for m, f in clique.items() if f == best),
                   optimal_encoders=opt_count,
                   weighted_enum=weighted_best if test_weighted else "",
                   weighted_bound=Fraction(max(weights), q) if test_weighted else "")


def finite_exchangeable_example():
    """Exchangeable full support does not imply a mixture of iid draws."""
    states = partitions(4, 2)
    masks = state_edges(states, list(combinations(range(4), 2)))
    common = guaranteed_edges(masks, 6)
    full = len(common) - 1
    # 90% balanced 2+2 partitions, 10% iid fair answers, all 8 states possible.
    probs = [Fraction(1, 80) + Fraction(3, 10) * (s.count(0) == 2) for s in states]
    mass = subset_probabilities(probs)
    require(mass[-1] == 1, "exchangeable example probabilities")
    best = max(mass[x] * bin(common[x]).count("1")
               + mass[full ^ x] * bin(common[full ^ x]).count("1")
               for x in range(len(common)))
    single = max(comb(m, 2) * sum(p for p, s in zip(probs, states)
                                  if len(set(s[:m])) == 1)
                 for m in range(2, 5))
    two_disjoint = 2 * sum(p for p, s in zip(probs, states)
                           if s[0] == s[1] and s[2] == s[3])
    require((best, single, two_disjoint) == (Fraction(13, 20), Fraction(7, 20),
                                              Fraction(13, 20)), "exchangeability example")


def render():
    finite_exchangeable_example()
    data = [row for n, q in CASES for row in rows(n, q)]
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return buffer.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare only, no writes")
    args = parser.parse_args()
    result = render()
    if args.check:
        require(OUTPUT.read_bytes() == result, "CSV disagrees with exact enumeration")
        print("Verified", OUTPUT, "byte for byte")
    else:
        OUTPUT.write_bytes(result)
        print("Wrote", OUTPUT)
    print("Uniform and Dirichlet checks:", len(CASES) * len(PRIORS))
    print("Unique encoders across cases:", sum(1 << (len(partitions(n, q)) - 1)
                                               for n, q in CASES))
    print("Finite exchangeable example: 13/20 versus 7/20")


if __name__ == "__main__":
    main()
