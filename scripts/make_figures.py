#!/usr/bin/env python3
"""Generate the three vector PDF figures for:
A marginal obstruction to finite-edge approximation of grapheurs (Yitzchak Shmalo).
"""
from pathlib import Path
from fractions import Fraction as Q
from math import comb, sqrt, pi
import importlib.util
import json
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binom

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
sys.dont_write_bytecode = True

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'dejavusans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.5,
    'savefig.facecolor': 'white', 'path.simplify': False,
})
TEAL, ORANGE, BLUE, GRAY = '#007F78', '#BB5424', '#3759A2', '#65717B'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def exact_c(n):
    m, N = (n + 1) // 2, n + 1
    return 2 * comb(n - 1, m - 1) * Q(m, N) ** m * Q(N - m, N) ** (N - m)


def exact_f(n, p):
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) * abs(Q(k, n) - p)
               for k in range(n + 1))


def numerical_c(n):
    N, m = n + 1, (n + 1) // 2
    ell = N - m
    return 2 * m * ell / (N * (N - 1)) * np.exp(binom.logpmf(m, N, m / N))


def save(fig, name):
    fig.savefig(FIG / name, metadata={
        'Title': name.removesuffix('.pdf'),
        'Author': 'Yitzchak Shmalo',
        'Subject': 'A marginal obstruction to finite-edge approximation of grapheurs',
        'CreationDate': None, 'ModDate': None
    })
    plt.close(fig)


def main():
    author = json.loads((SCRIPTS / 'checks.json').read_text(encoding='utf-8'))
    referee = json.loads((SCRIPTS / 'audit_counts.json').read_text(encoding='utf-8'))
    assert author['all_checks_passed']
    ref = load_module('indep_mod', SCRIPTS / 'independent_audit.py')

    # Figure 1
    ns = np.unique(np.r_[np.arange(1, 129), np.geomspace(129, 100000, 160).round().astype(int)])
    vals = np.array([float(exact_c(int(n))) if n <= 128 else numerical_c(int(n)) for n in ns])
    for n in range(1, 129):
        assert abs(float(exact_c(n)) - numerical_c(n)) < 2e-13
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), layout='constrained')
    ax = axs[0]
    ax.loglog(ns, vals, color=TEAL, label=r'$a_n(\lambda^2)=a_n(\lambda_D)=c_n$')
    ax.loglog(ns, 1 / np.sqrt(2 * pi * ns), color=ORANGE, ls='--', label=r'$(2\pi n)^{-1/2}$')
    ax.fill_between(ns, 1 / (2 * np.sqrt(3 * ns - 2)), 1 / (2 * np.sqrt(ns)), color=GRAY, alpha=.13,
                    label='Proved finite bounds')
    ax.set(xlabel=r'Edge budget $n$', ylabel='Best approximation error', title='(a) Both fixed witnesses')
    ax.legend(frameon=False, loc='lower left', handlelength=1.6)
    ax = axs[1]
    ax.semilogx(ns, np.sqrt(ns) * vals, color=TEAL)
    ax.axhline(1 / sqrt(2 * pi), color=ORANGE, ls='--', label=r'$1/\sqrt{2\pi}=0.398942\ldots$')
    ax.set(xlabel=r'Edge budget $n$', ylabel=r'$\sqrt{n}\,c_n$',
           title='(b) Normalized exact error', ylim=(.393, .505))
    ax.legend(frameon=False, loc='upper right', handlelength=1.5)
    for ax in axs:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    save(fig, 'fig1_binomial_edge_error_scaling.pdf')

    # Figure 2
    ps = sorted({Q(j, 400) for j in range(401)} |
                {Q(k, n) for n in (2, 8, 32) for k in range(n + 1)} |
                {Q((n + 1) // 2, n + 1) for n in (2, 8, 32)} |
                {1 - Q((n + 1) // 2, n + 1) for n in (2, 8, 32)})
    xx = np.array([float(p) for p in ps])
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.6), layout='constrained')
    for n, color in zip((2, 8, 32), (BLUE, TEAL, ORANGE)):
        ff = [exact_f(n, p) for p in ps]
        axs[0].plot(xx, [float(v) for v in ff], color=color, label=fr'$n={n}$')
        pstar = Q((n + 1) // 2, n + 1)
        axs[0].plot([float(pstar)], [float(exact_c(n))], 'o', ms=3, color=color)
    axs[0].set(title='(a) Universal strip lower profiles', xlabel=r'Interval length $p$',
               ylabel=r'$f_n(p)=\mathbb{E}|\mathrm{Bin}(n,p)/n-p|$', ylim=(0, .51))
    axs[0].legend(frameon=False, loc='upper right')
    weights = [
        ('8 equal rows', (Q(1, 8),) * 8, TEAL, '-'),
        ('4 equal rows', (Q(1, 4),) * 4 + (Q(0),) * 4, BLUE, '--'),
        ('One heavy row', (Q(1, 2),) + (Q(1, 14),) * 7, ORANGE, '-.'),
        ('Outgoing star', (Q(1),) + (Q(0),) * 7, GRAY, ':')
    ]
    for label, ww, color, ls in weights:
        yy = [ref.w1_point(ref.scalar_law(ww, p), p) for p in ps]
        assert all(v >= exact_f(8, p) for p, v in zip(ps, yy))
        axs[1].plot(xx, [float(v) for v in yy], color=color, ls=ls, label=label)
    axs[1].axvline(4 / 9, color=TEAL, lw=.7, alpha=.5)
    axs[1].plot([4 / 9], [float(exact_c(8))], 'o', color=TEAL, ms=4)
    axs[1].set(title=r'(b) Arbitrary row weights, budget $n=8$', xlabel=r'Interval length $p$',
               ylabel=r'$\mathbb{E}|\sum_i r_i B_i-p|$', ylim=(0, .51))
    axs[1].legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.22),
                  ncol=2, fontsize=7.3, handlelength=1.8, columnspacing=1.)
    for ax in axs:
        ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1])
        ax.grid(axis='y', alpha=.18)
    save(fig, 'fig2_marginal_obstruction_profile.pdf')

    # Figure 3
    categories = [
        ('Binomial point tests', 'exact_binomial_parameter_checks', 'exact_binomial_evaluations_at_cell_points'),
        ('Polynomial cells', 'symbolic_cell_derivatives', 'exact_polynomial_cells'),
        ('Weight / parameter tests', 'exact_simplex_checks', 'exact_weight_parameter_checks'),
        ('Weighted graph cases', 'exact_weighted_graphs_checked', 'exact_weighted_graphs'),
        ('Rectangle laws', 'exact_rectangle_outcome_checks', 'exact_rectangle_distributions')
    ]
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 4.8), layout='constrained', gridspec_kw={'height_ratios': [1.35, 1]})
    ax = axs[0]
    positions = np.arange(len(categories))
    for offset, source, color, idx in ((-.18, author, TEAL, 1), (.18, referee, ORANGE, 2)):
        vv = [source[c[idx]] for c in categories]
        ax.barh(positions + offset, vv, height=.32, color=color,
                label='Primary suite' if idx == 1 else 'Independent suite')
        for y, v in zip(positions + offset, vv):
            ax.text(v * 1.09, y, f'{v:,}', va='center', fontsize=8)
    ax.set(xscale='log', xlim=(10, 24000), yticks=positions,
           yticklabels=[c[0] for c in categories], xlabel='Number of checks (log scale)',
           title='(a) Exact finite-arithmetic verification coverage')
    ax.invert_yaxis()
    ax.legend(frameon=False, loc='lower right')

    residuals = []
    for n in range(1, 41):
        ks = np.arange(n + 1)
        def direct(p):
            return float(np.dot(binom.pmf(ks, n, p), np.abs(ks / n - p)))
        best = 0.
        for k in range(n):
            opt = minimize_scalar(lambda p: -direct(p), bounds=(k / n, (k + 1) / n),
                                  method='bounded', options={'xatol': 1e-13})
            best = max(best, -opt.fun, direct(k / n), direct((k + 1) / n))
        err = abs(best - float(exact_c(n)))
        assert err < 2e-12
        residuals.append({'n': n, 'abs_residual': err})
    author_res = residuals.copy()
    lp_res = []
    for n in range(2, 10):
        pstar = Q((n + 1) // 2, n + 1)
        params = sorted({.13, .27, .5, .73, .87, float(pstar), 1 - float(pstar)})
        opt = ref.minimax_weights(n, params)
        err = abs(opt.fun - float(exact_c(n)))
        assert err < 1e-8
        lp_res.append({'n': n, 'abs_residual': err})
    ax = axs[1]
    for rows, color, marker, label in (
        (author_res, TEAL, 'o', 'Direct-PMF cellwise maximum'),
        (lp_res, ORANGE, 'x', 'Real-weight minimax LP')
    ):
        ax.scatter([r['n'] for r in rows], [r['abs_residual'] / 1e-16 for r in rows],
                   color=color, s=18, marker=marker, label=label, zorder=3)
    ax.set(xlabel=r'Finite edge budget $n$', ylabel=r'Absolute residual ($10^{-16}$)',
           title=r'(b) Numerical residuals relative to exact $c_n$',
           xlim=(0, 41), ylim=(-.13, 3.8))
    ax.legend(frameon=False, loc='upper right', fontsize=7.5)
    ax.grid(axis='y', alpha=.18)
    save(fig, 'fig3_verification_audit_summary.pdf')
    print('Saved 3 clean vector PDF figures into', FIG)


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        main()
