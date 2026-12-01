#!/usr/bin/env python3
"""Separate exact-arithmetic audit of the exponent and moment constants.

Does not import explore.py or use binomial absolute-deviation/maximizer formulas.
It enumerates weighted sign sums and checks every moment in the alternate proof.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb
from pathlib import Path
import json


def simplex_grid(n, denominator):
    for cuts in combinations(range(denominator+n-1), n-1):
        ends = (-1,) + cuts + (denominator+n-1,)
        yield tuple(Q(ends[i+1]-ends[i]-1, denominator) for i in range(n))


def main():
    num_weights = 0
    for n in range(1, 7):
        for a in simplex_grid(n, 6):
            assert sum(a) == 1 and min(a) >= 0
            xs = [sum(w*s for w, s in zip(a, signs))
                  for signs in product((-1, 1), repeat=n)]
            mean_abs = sum(abs(x) for x in xs)/len(xs)
            second = sum(x*x for x in xs)/len(xs)
            fourth = sum(x**4 for x in xs)/len(xs)
            v = sum(w*w for w in a)
            assert second == v
            assert fourth == 3*v*v-2*sum(w**4 for w in a)
            assert v >= Q(1, n)
            assert mean_abs**2*fourth >= v**3
            assert mean_abs**2 >= v/3
            # Half-interval discrepancy is half this absolute sign sum.
            assert (mean_abs/2)**2 >= Q(1, 12*n)
            num_weights += 1
        # Check the stronger equal-weight lower bound with the exact fourth moment.
        equal = [Q(sum(signs), n) for signs in product((-1, 1), repeat=n)]
        eabs = sum(abs(x) for x in equal)/len(equal)
        assert (eabs/2)**2 >= Q(1, 4*(3*n-2))

    ratio_checks = 0
    for n in range(2, 51):
        N = n+1
        # Deliberately compute unnormalized rational integer expressions.
        v = [2*Q(comb(n-1, m-1)*m**m*(N-m)**(N-m), N**N)
             for m in range(1, N)]
        for m in range(1, N-1):
            ratio = Q(m+1, m)**(m+1)*Q(N-m-1, N-m)**(N-m)
            assert v[m]/v[m-1] == ratio
            sign = (N-2*m-1 > 0)-(N-2*m-1 < 0)
            assert (ratio > 1)-(ratio < 1) == sign
            ratio_checks += 1

    report = {"all_checks_passed": True,
              "exact_weighted_sign_distributions": num_weights,
              "exact_adjacent_maximum_ratio_checks": ratio_checks,
              "method": "separate exact enumeration; no imports from explore.py",
              "limitation": "finite computational audit, not an independent human review"}
    out = Path(__file__).resolve().parent/"independent_checks.json"
    out.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
