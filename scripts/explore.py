#!/usr/bin/env python3
"""Independent finite checks for OP201; no simulated data or Monte Carlo.

Run: python3 explore.py
Writes checks.json and COMPUTATIONS.md. Requires numpy, scipy, and sympy.
Exact arithmetic, direct outcome enumeration, symbolic polynomials, and linear
programming exercise different parts of the argument. None replaces the proof.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, exp, lgamma, log, pi, sqrt
from pathlib import Path
import json
import sys

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import linprog, minimize_scalar
from scipy.stats import binom
import sympy as sp

ROOT = Path(__file__).resolve().parent


def mad(n, p):
    """Definition, by exact summation, NOT the collapsed formula."""
    return sum(F(comb(n, k)) * p**k * (1-p)**(n-k) * abs(F(k, n)-p)
               for k in range(n+1))


def collapsed(n, p):
    if p in (0, 1):
        return F(0)
    k = (n*p).numerator // (n*p).denominator
    return 2*comb(n-1, k)*p**(k+1)*(1-p)**(n-k)


def candidate(n, m):
    return 2*comb(n-1, m-1)*F(m, n+1)**m*F(n+1-m, n+1)**(n+1-m)


def constant(n):
    return candidate(n, (n+1)//2)


def weak_compositions(total, length):
    if length == 1:
        yield (total,)
    else:
        for x in range(total+1):
            for tail in weak_compositions(total-x, length-1):
                yield (x,) + tail


def weighted_mad(weights, p):
    n = len(weights)
    ans = F(0)
    for state in product((0, 1), repeat=n):
        count = sum(state)
        mass = sum(w*b for w, b in zip(weights, state))
        ans += p**count*(1-p)**(n-count)*abs(mass-p)
    return ans


def rectangle_mad(edges, vertices, p, q, r, target):
    """Enumerate vertex memberships in S,T: 00,10,01,11.

    The overlap r is needed because BOTH coordinates use the same vertex label.
    """
    cats = ((0, 0), (1, 0), (0, 1), (1, 1))
    probs = (1-p-q+r, p-r, q-r, r)
    assert min(probs) >= 0 and sum(probs) == 1
    ans = F(0)
    for state in product(range(4), repeat=vertices):
        prob = F(1)
        for c in state:
            prob *= probs[c]
        if not prob:
            continue
        mass = sum(w*cats[state[i]][0]*cats[state[j]][1] for i, j, w in edges)
        ans += prob*abs(mass-target)
    return ans


def run():
    report = {"arithmetic": "exact rational except explicitly labeled numerical checks"}
    report["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                          "scipy": scipy.__version__, "sympy": sp.__version__}
    report["coverage"] = {
        "exact_binomial": "n=1..30; p=j/37, k/n, and m/(n+1), including endpoints",
        "symbolic_derivatives": "every polynomial cell for n=1..8",
        "simplex": "all denominator-5 weight vectors, n=1..6; seven p values",
        "LP": "n=1..8; p=0.07, 1/3, 1/2, 0.81",
        "graphs": "all supports of size 1..3 on three vertices, positive denominator-4 weights",
        "rectangles": "loops and disjoint directed edges, n=1..3, six membership scenarios"}
    report["numerical_tolerances"] = {
        "global_maximum_absolute_error": 2e-12,
        "LP_absolute_error": 2e-8,
        "integral_difference_from_published_decimal": 1e-11,
        "asymptotic_scaled_difference_at_n_100000": 2e-6}

    count = 0
    for n in range(1, 31):
        ps = {F(j, 37) for j in range(38)} | {F(k, n) for k in range(n+1)}
        ps |= {F(m, n+1) for m in range(1, n+1)}
        for p in ps:
            assert mad(n, p) == collapsed(n, p), (n, p)
            assert mad(n, p) <= constant(n), (n, p)
            count += 1
        vals = [candidate(n, m) for m in range(1, n+1)]
        assert max(vals) == constant(n)
        assert [m for m in range(1, n+1) if vals[m-1] == max(vals)] == sorted(
            {(n+1)//2, (n+2)//2})
        # The elementary fourth-moment lower bound and variance upper bound.
        assert mad(n, F(1, 2))**2 >= F(1, 4*(3*n-2))
        assert constant(n)**2 <= F(1, 4*n)
    report["exact_binomial_parameter_checks"] = count

    # Derive each polynomial directly from the definition with fixed signs.
    # Compare its derivative to the factored derivative used in the proof.
    x = sp.symbols("p")
    symbolic = 0
    for n in range(1, 9):
        for k in range(n):
            poly = sum(sp.binomial(n, j)*x**j*(1-x)**(n-j) *
                       ((x-sp.Rational(j, n)) if j <= k else (sp.Rational(j, n)-x))
                       for j in range(n+1))
            expected = 2*comb(n-1, k)*x**k*(1-x)**(n-k-1)*(k+1-(n+1)*x)
            assert sp.expand(sp.diff(poly, x)-expected) == 0
            assert F(k, n) <= F(k+1, n+1) <= F(k+1, n)
            symbolic += 1
    report["symbolic_cell_derivatives"] = symbolic

    # Independent floating-point optimization of direct binomial PMF sums on
    # every cell, including endpoints. No collapsed identity in this objective.
    largest_error = 0.0
    for n in range(1, 41):
        ks = np.arange(n+1)
        def direct(p):
            return float(np.dot(binom.pmf(ks, n, p), np.abs(ks/n-p)))
        best = 0.0
        for k in range(n):
            z = minimize_scalar(lambda p: -direct(p), bounds=(k/n, (k+1)/n),
                                method="bounded", options={"xatol": 1e-13})
            best = max(best, -z.fun, direct(k/n), direct((k+1)/n))
        err = abs(best-float(constant(n)))
        largest_error = max(largest_error, err)
        assert err < 2e-12, (n, err)
    report["numerical_global_maximum_n_range"] = [1, 40]
    report["numerical_global_maximum_max_error"] = largest_error

    # Exhaust ALL rational simplex vectors of denominator 5 in dimensions 1..6.
    # Zeros explicitly cover graphs with fewer positive rows than the edge cap.
    count = 0
    ps = [F(0), F(1, 7), F(1, 3), F(1, 2), F(2, 3), F(6, 7), F(1)]
    for n in range(1, 7):
        for nums in weak_compositions(5, n):
            weights = tuple(F(v, 5) for v in nums)
            for p in ps:
                assert weighted_mad(weights, p) >= mad(n, p), (weights, p)
                count += 1
    report["exact_simplex_checks"] = count

    # LP over ALL real weights for selected p, with one absolute-deviation
    # epigraph variable per Bernoulli outcome. This tests the inequality direction.
    lp_count, lp_err = 0, 0.0
    for n in range(1, 9):
        states = np.array(list(product((0, 1), repeat=n)), dtype=float)
        num_states = len(states)
        eye = np.eye(num_states)
        for p in (0.07, 1/3, 0.5, 0.81):
            counts = states.sum(axis=1)
            probs = p**counts*(1-p)**(n-counts)
            a = np.vstack((np.hstack((states, -eye)), np.hstack((-states, -eye))))
            b = np.r_[np.full(num_states, p), np.full(num_states, -p)]
            z = linprog(np.r_[np.zeros(n), probs], A_ub=a, b_ub=b,
                        A_eq=np.array([np.r_[np.ones(n), np.zeros(num_states)]]),
                        b_eq=[1], bounds=[(0, None)]*(n+num_states), method="highs")
            assert z.success, z.message
            target = float(mad(n, F(str(p))))
            err = abs(z.fun-target)
            assert err < 2e-8, (n, p, z.fun, target)
            lp_err = max(lp_err, err)
            lp_count += 1
    report["continuous_weight_LPs"] = lp_count
    report["continuous_weight_LP_max_error"] = lp_err

    # Exhaust all <=3-edge supports on three vertices and all positive edge
    # weights of denominator 4. Check the claimed lower bound at p_star.
    graph_count = 0
    possible = list(product(range(3), repeat=2))
    for e in range(1, 4):
        pstar = F((e+1)//2, e+1)
        for support in combinations(possible, e):
            for nums in weak_compositions(4-e, e):
                weights = [F(v+1, 4) for v in nums]
                rows = [sum(w for (i, j), w in zip(support, weights) if i == v)
                        for v in range(3)]
                assert sum(rows) == 1
                assert sum(w > 0 for w in rows) <= e
                assert weighted_mad(rows, pstar) >= constant(e), (support, weights)
                graph_count += 1
    report["exact_weighted_graphs_checked"] = graph_count

    scenarios = [(F(0), F(1), F(0)), (F(1), F(1), F(1)),
                 (F(1, 2), F(1, 2), F(0)),
                 (F(1, 2), F(1, 2), F(1, 2)),
                 (F(2, 3), F(1, 2), F(1, 3)),
                 (F(3, 4), F(2, 3), F(1, 2))]
    rectangle_count = 0
    for n in range(1, 4):
        loops = [(i, i, F(1, n)) for i in range(n)]
        matching = [(2*i, 2*i+1, F(1, n)) for i in range(n)]
        for p, q, r in scenarios:
            assert rectangle_mad(loops, n, p, q, r, r) == mad(n, r)
            assert rectangle_mad(matching, 2*n, p, q, r, p*q) == mad(n, p*q)
            rectangle_count += 2
    report["exact_rectangle_outcome_checks"] = rectangle_count

    # Counterexamples to plausible strengthenings, each checked exactly.
    assert mad(2, F(1, 2)) == F(1, 4)
    assert constant(2) == mad(2, F(1, 3)) == F(8, 27) > F(1, 4)
    star = [(0, i+1, F(1, 4)) for i in range(4)]
    assert rectangle_mad(star, 5, F(1, 2), F(1), F(1, 2), F(1, 2)) == F(1, 2)
    # A randomly shifted two-point grid has dependent uniform labels. For every
    # midpoint offset on this rational grid its half-interval mass is exactly 1/2.
    for j in range(200):
        u = F(2*j+1, 400)
        v = (u+F(1, 2)) % 1
        assert F(int(u < F(1, 2))+int(v < F(1, 2)), 2) == F(1, 2)
    report["counterexamples"] = {
        "half_interval_need_not_maximize": {"n": 2, "half": "1/4", "maximum": "8/27"},
        "equal_edge_star_error_at_half": "1/2 for four edges (and analytically for every n)",
        "dependent_shifted_grid": "half-interval mass 1/2; not an iid-label graph"}

    # Check the arithmetic behind the cited 174 upper bound, independently.
    # Substitute t=exp(-u) to avoid the logarithmic endpoint singularity.
    integral, integral_err = quad(
        lambda u: sqrt(log(5*exp(1))+4*(log(2*exp(1))+u))*exp(-u), 0, np.inf)
    assert abs(integral-3.624000076562) < 1e-11
    assert 48*integral < 174
    report["prior_bound_integral"] = integral
    report["prior_bound_integral_error_estimate"] = integral_err
    report["prior_bound_48_times_integral"] = 48*integral

    # Large n: use log factorials; this is a numerical asymptotic check only.
    asymptotic = []
    for n in [10, 100, 1000, 10000, 100000]:
        m, N = (n+1)//2, n+1
        ell = N-m
        logc = (log(2)+lgamma(n)-lgamma(m)-lgamma(ell)
                +m*log(m/N)+ell*log(ell/N))
        scaled = sqrt(n)*exp(logc)
        asymptotic.append({"n": n, "sqrt_n_c_n": scaled})
    assert abs(asymptotic[-1]["sqrt_n_c_n"]-1/sqrt(2*pi)) < 2e-6
    report["asymptotic_checks"] = asymptotic
    report["asymptotic_limit"] = 1/sqrt(2*pi)

    rows = []
    for n in range(1, 13):
        m = (n+1)//2
        c = constant(n)
        rows.append({"n": n, "p_star": str(F(m, n+1)), "c_n_exact": str(c),
                     "c_n_decimal": float(c), "sqrt_n_c_n": sqrt(n)*float(c)})
    report["small_cases"] = rows
    report["all_checks_passed"] = True
    (ROOT/"checks.json").write_text(json.dumps(report, indent=2)+"\n")
    lines = ["# Computational audit", "", "Generated by `python3 explore.py`.", "",
             "All checks passed. Exact enumerations use rational arithmetic. Numerical",
             "optimizations and quadrature have the tolerances recorded in checks.json.", "",
             "| n | maximizing p (one choice) | exact c_n | decimal |",
             "|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['n']} | {row['p_star']} | {row['c_n_exact']} | {row['c_n_decimal']:.12f} |")
    lines += ["", f"Direct exact binomial checks: {report['exact_binomial_parameter_checks']}.",
              f"Symbolic polynomial derivative checks: {symbolic}.",
              f"Exact simplex/parameter checks: {report['exact_simplex_checks']}.",
              f"Continuous-weight linear programs: {lp_count}.",
              f"Exact weighted graphs checked: {graph_count}.",
              f"Exact rectangle distributions checked: {rectangle_count}.", "",
              "These checks support the analytic proofs; finite searches do not establish",
              "the all-n theorem or the global optimum over arbitrary graph sizes.", ""]
    (ROOT/"COMPUTATIONS.md").write_text("\n".join(lines))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
