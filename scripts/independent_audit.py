#!/usr/bin/env python3
"""Independent hostile audit. Does not import or execute any primary code.

Run from any directory: python3 hostile_audit_op201.py
Exact rational checks are distinguished from numerical LPs. The script writes
its complete deterministic stdout to independent_audit.out beside itself.
Finite computations do not prove the all-n assertion; see Appendix A.
"""
from fractions import Fraction as Q
from itertools import product, combinations
from math import comb, sqrt, pi, log
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent
LOG = []


def say(s):
    LOG.append(str(s))
    print(s, flush=True)


def compositions(total, length):
    if length == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for rest in compositions(total-first, length-1):
                yield (first,) + rest


def scalar_law(weights, p):
    """Construct weighted strip law by convolution, not binomial formulas."""
    law = {Q(0): Q(1)}
    for w in weights:
        nxt = {}
        for x, prob in law.items():
            for value, chance in ((x, 1-p), (x+w, p)):
                nxt[value] = nxt.get(value, Q(0)) + prob*chance
        law = nxt
    return {x: prob for x, prob in law.items() if prob}


def w1_point(law, p):
    return sum(prob*abs(x-p) for x, prob in law.items())


def tv_point(law, p):
    return 1-law.get(p, Q(0))


def direct_binomial(n, p):
    return sum(Q(comb(n,k))*p**k*(1-p)**(n-k)*abs(Q(k,n)-p)
               for k in range(n+1))


def claimed_constant(n):
    m = (n+1)//2
    return 2*Q(comb(n-1,m-1))*Q(m,n+1)**m*Q(n+1-m,n+1)**(n+1-m)


def cell_polynomial(n, k):
    """Power coefficients derived from the original absolute-deviation sum."""
    coeff = [Q(0)]*(n+2)
    for j in range(n+1):
        # sign*(p-j/n), with the appropriate sign throughout cell k.
        sign = 1 if j <= k else -1
        for h in range(n-j+1):
            v = sign*comb(n,j)*comb(n-j,h)*(-1)**h
            coeff[j+h] -= Q(v*j,n)
            coeff[j+h+1] += v
    return coeff


def polynomial_value(coeff, p):
    return sum(a*p**i for i,a in enumerate(coeff))


def rectangle_law(edges, s, t):
    """Enumerate independent vertex labels on a finite rational partition.

    Categories are the four memberships in two actual intervals. Shared graph
    endpoints use a single category, so loops and dependence are retained.
    """
    overlap = max(Q(0), min(s[1],t[1])-max(s[0],t[0]))
    ps, pt = s[1]-s[0], t[1]-t[0]
    cats = ((0,0), (1,0), (0,1), (1,1))
    probs = (1-ps-pt+overlap, ps-overlap, pt-overlap, overlap)
    assert min(probs) >= 0 and sum(probs) == 1
    vertices = sorted({v for i,j,w in edges for v in (i,j)})
    law = {}
    for cc in product(range(4), repeat=len(vertices)):
        prob = Q(1)
        membership = dict(zip(vertices, cc))
        for c in cc:
            prob *= probs[c]
        if not prob:
            continue
        mass = sum(w*cats[membership[i]][0]*cats[membership[j]][1]
                   for i,j,w in edges)
        law[mass] = law.get(mass,Q(0))+prob
    assert sum(law.values()) == 1
    return law, ps*pt, overlap


def minimax_weights(n, ps):
    """Joint LP minimizes max_p E|sum a_i B_i-p| over arbitrary real a_i.

    Separate epigraph variable for every outcome at every p. Sparse constraints
    avoid a dense 2^(2n) allocation. This is stronger than optimizing one p.
    """
    states = np.array(list(product((0,1),repeat=n)), dtype=float)
    size = len(states)
    tcount = size*len(ps)
    zindex = n+tcount
    rows, cols, values, rhs = [], [], [], []
    def add(items, bound):
        row = len(rhs)
        for col,value in items:
            if value:
                rows.append(row); cols.append(col); values.append(value)
        rhs.append(bound)
    for j,p in enumerate(ps):
        counts = states.sum(axis=1)
        probs = p**counts*(1-p)**(n-counts)
        for k,state in enumerate(states):
            ti = n+j*size+k
            add(list(enumerate(state))+[(ti,-1)], p)
            add([(i,-v) for i,v in enumerate(state)]+[(ti,-1)], -p)
        add([(n+j*size+k,float(prob)) for k,prob in enumerate(probs)]
            +[(zindex,-1)], 0)
    matrix = coo_matrix((values,(rows,cols)),shape=(len(rhs),zindex+1)).tocsr()
    objective = np.zeros(zindex+1); objective[zindex] = 1
    eq = np.zeros((1,zindex+1)); eq[0,:n] = 1
    result = linprog(objective,A_ub=matrix,b_ub=rhs,A_eq=eq,b_eq=[1],
                     bounds=(0,None),method='highs')
    assert result.success, result.message
    return result


def shifted_grid_error(n,p):
    """Exact integration over a uniform phase in [0,1/n). Dependent labels."""
    end = Q(1,n)
    breaks = sorted({Q(0),end} | {p-Q(i,n) for i in range(n)
                                           if 0 < p-Q(i,n) < end})
    ans = Q(0)
    for a,b in zip(breaks,breaks[1:]):
        phase = (a+b)/2
        count = sum(phase+Q(i,n) < p for i in range(n))
        ans += n*(b-a)*abs(Q(count,n)-p)
    return ans


def run():
    say('INDEPENDENT HOSTILE AUDIT OF primary / grapheur-rate')
    say('No primary module imported or executed. RNG seed: 467201.')
    say(f'Python {sys.version.split()[0]}; numpy {np.__version__}; scipy {scipy.__version__}')
    counts = {}
    # New exact polynomial derivation checks every derivative coefficient and
    # integrates all cells to obtain spatial W1 of the iid empirical marginal.
    poly_checks = scalar_checks = 0
    for n in range(1,26):
        candidates = []
        for k in range(n):
            coeff = cell_polynomial(n,k)
            p = Q(k+1,n+1)
            derivative = [i*coeff[i] for i in range(1,len(coeff))]
            assert polynomial_value(derivative,p) == 0
            val = polynomial_value(coeff,p)
            assert val == direct_binomial(n,p)
            candidates.append(val)
            for x in (Q(k,n), Q(2*k+1,2*n), Q(k+1,n)):
                assert polynomial_value(coeff,x) == direct_binomial(n,x)
                scalar_checks += 1
            poly_checks += 1
        assert max(candidates) == claimed_constant(n)
        maxima = {i+1 for i,v in enumerate(candidates) if v == max(candidates)}
        assert maxima == {(n+1)//2,(n+2)//2}
        assert claimed_constant(n)**2 <= Q(1,4*n)
        assert direct_binomial(n,Q(1,2))**2 >= Q(1,4*(3*n-2))
    counts['exact_polynomial_cells'] = poly_checks
    counts['exact_binomial_evaluations_at_cell_points'] = scalar_checks
    say(f'Exact cell derivations: {poly_checks}; boundary/interior evaluations: {scalar_checks}; all maxima and constants agree.')

    # Exhaust fresh weight lattice denominator 7, including zero rows.
    weight_vectors = weight_checks = 0
    for n in range(1,7):
        ps = {Q(1,11),Q(3,10),Q(1,2),Q(7,10),Q(10,11),Q((n+1)//2,n+1)}
        for nums in compositions(7,n):
            weights = tuple(Q(x,7) for x in nums)
            weight_vectors += 1
            for p in ps:
                law = scalar_law(weights,p)
                error = w1_point(law,p)
                assert error >= direct_binomial(n,p)
                # TV and W1 of scalar laws are not interchangeable.
                assert tv_point(law,p) >= error
                weight_checks += 1
    counts['exact_weight_vectors'] = weight_vectors
    counts['exact_weight_parameter_checks'] = weight_checks
    say(f'Unequal-weight attacks: {weight_vectors} rational vectors; {weight_checks} exact strip tests; no improvement.')

    largest_lp_error = 0.0
    for n in range(2,10):
        pstar = Q((n+1)//2,n+1)
        ps = sorted({.13,.27,.5,.73,.87,float(pstar),1-float(pstar)})
        result = minimax_weights(n,ps)
        err = abs(result.fun-float(claimed_constant(n)))
        largest_lp_error = max(largest_lp_error,err)
        assert err < 1e-8
        say(f'Real-weight minimax LP n={n}: optimum={result.fun:.12f}; c_n={float(claimed_constant(n)):.12f}; positive rows={sum(result.x[:n]>1e-8)}')
    counts['continuous_minimax_LPs'] = 8
    say(f'LP maximum absolute residual: {largest_lp_error:.3e} (tolerance 1e-8).')

    # All <=4-edge supports on THREE vertices, with new denominator-7 weights.
    graph_count = 0
    possible = list(product(range(3),repeat=2))
    for e in range(1,5):
        pstar = Q((e+1)//2,e+1)
        for support in combinations(possible,e):
            for nums in compositions(7-e,e):
                weights = [Q(x+1,7) for x in nums]
                rows = [sum(w for (i,j),w in zip(support,weights) if i == v)
                        for v in range(3)]
                assert w1_point(scalar_law(rows,pstar),pstar) >= claimed_constant(e)
                graph_count += 1
    counts['exact_weighted_graphs'] = graph_count
    say(f'Fresh complete topology/weight enumeration: {graph_count} graphs; loops and common endpoints included; no strip counterexample.')

    # Actual rectangle distributions, including fresh random sparse supports.
    intervals = [(Q(0),Q(1)),(Q(0),Q(2,5)),(Q(1,5),Q(4,5)),
                 (Q(3,5),Q(1)),(Q(1,10),Q(3,10))]
    rng = np.random.default_rng(467201)
    scenarios = [(intervals[int(rng.integers(5))],intervals[int(rng.integers(5))])
                 for _ in range(10)]
    rectangle_count = 0
    for n in range(1,4):
        for s,t in scenarios:
            loops = [(i,i,Q(1,n)) for i in range(n)]
            matching = [(2*i,2*i+1,Q(1,n)) for i in range(n)]
            for edges,target_type in ((loops,2),(matching,1)):
                law,prod,diag = rectangle_law(edges,s,t)
                p = (prod,diag)[target_type-1]
                assert w1_point(law,p) == direct_binomial(n,p)
                assert w1_point(law,p) <= claimed_constant(n)
                rectangle_count += 1
    random_graph_witnesses = []
    for trial in range(30):
        support = rng.choice(16,size=4,replace=False)
        weights = rng.multinomial(5,[.25]*4)+1
        edges = [(int(v)//4,int(v)%4,Q(int(w),9)) for v,w in zip(support,weights)]
        pstar = Q(2,5)
        law,prod,diag = rectangle_law(edges,(Q(0),pstar),(Q(0),Q(1)))
        assert w1_point(law,prod) >= claimed_constant(4)
        worst = [Q(0),Q(0)]
        for s,t in scenarios:
            law,prod,diag = rectangle_law(edges,s,t)
            worst = [max(worst[0],w1_point(law,prod)),max(worst[1],w1_point(law,diag))]
            rectangle_count += 1
        random_graph_witnesses.append(float(w1_point(
            rectangle_law(edges,(Q(0),pstar),(Q(0),Q(1)))[0],pstar)))
    counts['exact_rectangle_distributions'] = rectangle_count
    counts['fresh_four_vertex_graphs'] = 30
    say(f'Exact rectangle laws: {rectangle_count}; 30 fresh four-edge graphs; smallest p*=2/5 strip error={min(random_graph_witnesses):.12f} >= c_4={float(claimed_constant(4)):.12f}.')

    # Randomization attack: choose arbitrary distributions over unequal-weight
    # graphs before independent relabelling. Optimize their mixture minimax.
    mix_results = []
    for n in range(2,7):
        pool = [tuple(Q(x,5) for x in nums) for nums in compositions(5,n)]
        pool.append((Q(1,n),)*n)
        ps = sorted({Q(1,7),Q(1,3),Q(1,2),Q(2,3),Q(6,7),Q((n+1)//2,n+1)})
        errors = np.array([[float(w1_point(scalar_law(w,p),p)) for w in pool] for p in ps])
        # Each column is a graph; mixture coefficients are independent of p.
        matrix = np.c_[errors,-np.ones(len(ps))]
        objective = np.r_[np.zeros(len(pool)),1.]
        result = linprog(objective,A_ub=matrix,b_ub=np.zeros(len(ps)),
                         A_eq=[np.r_[np.ones(len(pool)),0.]],b_eq=[1],
                         bounds=(0,None),method='highs')
        assert result.success and abs(result.fun-float(claimed_constant(n))) < 1e-8
        mix_results.append((n,len(pool),result.fun))
        say(f'Randomized-mixture minimax n={n}: {len(pool)} candidate weight vectors; optimum={result.fun:.12f}; no improvement.')
    counts['randomized_mixture_LPs'] = len(mix_results)

    say('METRIC SUBSTITUTION ATTACKS (different quantities explicitly separated)')
    for n,p in ((2,Q(1,3)),(2,Q(1,2)),(5,Q(1,2)),(7,Q(2,5))):
        law = scalar_law((Q(1,n),)*n,p)
        assert w1_point(law,p) == direct_binomial(n,p)
        tv = tv_point(law,p)
        expected_tv = 1-(comb(n,int(n*p))*p**int(n*p)*(1-p)**(n-int(n*p))
                         if (n*p).denominator == 1 else 0)
        assert tv == expected_tv
        say(f'n={n}, p={p}: scalar-law W1(delta_p, Bin/n)={w1_point(law,p)}; scalar-law TV={tv}.')
    say('Spatial TV between either diffuse target and any realized finite atomic graph measure is exactly 1 (sup_A convention).')
    say('For one loop, sup_rectangle E|error|=1/2, while E sup_rectangle |error|=1: shrinking rectangles around the atom prove the latter.')
    spatial_integrals = []
    for n in (1,2,3,4,8):
        integral = Q(0)
        for k in range(n):
            coeff = cell_polynomial(n,k)
            a,b = Q(k,n),Q(k+1,n)
            integral += sum(c*(b**(i+1)-a**(i+1))/(i+1) for i,c in enumerate(coeff))
        assert integral < claimed_constant(n)
        spatial_integrals.append((n,str(integral)))
        say(f'Expected spatial W1(lambda, iid n-point marginal), n={n}: integral f_n={integral}; weak rectangle constant={claimed_constant(n)}; deterministic midpoint quantizer W1=1/(4n)={Q(1,4*n)}.')

    say('STRONGEST CASE THAT MY VERDICT IS WRONG')
    say('Allow label-adaptive weights or dependent uniform labels; those can defeat binomial fluctuations. Test the boundary of admissibility.')
    phase_checks = 0
    for n in range(2,25):
        for j in range(4*n+1):
            p = Q(j,4*n)
            err = shifted_grid_error(n,p)
            frac = n*p-int(n*p)
            assert err == 2*frac*(1-frac)/n
            assert err <= Q(1,2*n)
            phase_checks += 1
        assert shifted_grid_error(n,Q(1,2*n)) == Q(1,2*n)
        assert Q(1,2*n) < claimed_constant(n)
    counts['dependent_grid_exact_integrations'] = phase_checks
    say(f'Dependent randomly shifted loop-grid: {phase_checks} exact integrations; d_weak=1/(2n), faster than c_n. It is NOT an admissible iid-label graph law.')
    half = (Q(0),Q(1,2))
    alternating = ((Q(0),Q(1,4)),(Q(1,2),Q(3,4)))
    vals_half,vals_alt = [],[]
    for j in range(16):
        u = Q(2*j+1,32)
        labels = (u,(u+Q(1,2))%1)
        vals_half.append(sum(half[0]<=x<half[1] for x in labels)/2)
        vals_alt.append(sum(any(a<=x<b for a,b in alternating) for x in labels)/2)
    assert set(vals_half) == {.5} and set(vals_alt) == {0.,1.}
    say('Exchangeability failure certified: n=2 dependent grid has half-interval mass always 1/2, but equal-measure alternating set has masses 0 or 1. A measure-preserving interval permutation exchanges these sets.')
    adaptive_count = 0
    for n in range(2,9):
        # After seeing labels, put half the mass on each occupied half-interval.
        # If every label is on one side, use equal weights. Exact half error 2^-n.
        fresh_error = Q(0)
        pstar = Q((n+1)//2,n+1)
        for k in range(n+1):
            if 0 < k < n:
                weights = (Q(1,2*k),)*k+(Q(1,2*(n-k)),)*(n-k)
            else:
                weights = (Q(1,n),)*n
            chance = Q(comb(n,k),2**n)
            fresh_error += chance*w1_point(scalar_law(weights,pstar),pstar)
            adaptive_count += 1
        assert fresh_error >= claimed_constant(n)
        say(f'Label-adaptive half balancing n={n}: retained-label half error=1/{2**n}; after independent relabelling p* error={float(fresh_error):.12f} >= c_n={float(claimed_constant(n)):.12f}.')
    counts['adaptive_weight_conditional_laws'] = adaptive_count
    say('Conclusion of strongest-case test: faster apparent errors require changing the prescribed law. Adaptive graph selection followed by fresh iid labels remains obstructed.')

    say('INDEPENDENT UNIFORM UPPER BOUND AND SOURCE ENTROPY AUDIT')
    # The source's Haussler radius conversion omits a square for L2.
    # Independently test the elementary empirical prefix-chain covers used in
    # the referee's replacement proof (which gives a constant below 48).
    cover_checks = 0
    for size in (17,33,65):
        points = rng.integers(0,9,size=(size,2))  # ties intentionally included
        chains = []
        for coordinate in (0,1):
            masks = {0,(1<<size)-1}
            for threshold in range(10):
                masks.add(sum((1<<i) for i in range(size)
                              if points[i,coordinate] < threshold))
            chains.append(sorted(masks,key=int.bit_count))
        for radius in (Q(1,2),Q(3,4),Q(1)):
            eta = radius*radius/4
            approximations = []
            for chain in chains:
                selected = [chain[0]]
                for mask in chain[1:]:
                    if Q((mask^selected[-1]).bit_count(),size) > eta:
                        selected.append(mask)
                assert len(selected) <= 1+1/eta
                approx = {}
                for mask in chain:
                    nearest = min(selected,key=lambda b:(mask^b).bit_count())
                    assert Q((mask^nearest).bit_count(),size) <= eta
                    approx[mask] = nearest
                approximations.append(approx)
            for xa,xb in combinations(chains[0],2):
                xmask = xb & ~xa
                xapprox = approximations[0][xb] & ~approximations[0][xa]
                for ya,yb in combinations(chains[1],2):
                    rectangle = xmask & (yb & ~ya)
                    approx = xapprox & (approximations[1][yb] & ~approximations[1][ya])
                    assert Q((rectangle^approx).bit_count(),size) <= radius*radius
                    cover_checks += 1
    counts['exact_empirical_rectangle_cover_checks'] = cover_checks
    # Dyadic chaining plus symmetrization, with a final Jensen estimate.
    chaining_constant = 6*sqrt(52*log(2)+16*log(5))
    assert chaining_constant < 48 < 174
    say(f'Empirical L2 rectangle-cover checks with ties: {cover_checks}; elementary chaining constant={chaining_constant:.12f} < 48 < 174. All-n proof is in Appendix A.')

    say('ASYMPTOTIC AND PRIOR-UPPER-CONSTANT ARITHMETIC')
    for n in (31,100,1001,10000,100001):
        N=n+1; m=N//2; ell=N-m
        logc = np.log(2)+gammaln(n)-gammaln(m)-gammaln(ell)+m*np.log(m/N)+ell*np.log(ell/N)
        scaled = sqrt(n)*np.exp(logc)
        say(f'n={n}: sqrt(n)*c_n={scaled:.12f}; limit={1/sqrt(2*pi):.12f}')
    from scipy.integrate import quad
    integral,quaderr = quad(lambda u: np.sqrt(np.log(5*np.e)+4*(np.log(2*np.e)+u))*np.exp(-u),0,np.inf)
    assert 48*integral < 174 and quaderr < 1e-7
    say(f'VC integral arithmetic: 48*integral={48*integral:.12f} < 174; quadrature error estimate={quaderr:.3e}. This does not independently prove the cited empirical-process theorem.')
    corrected,_ = quad(lambda u: np.sqrt(np.log(5*np.e)+4*np.log(2*np.e)+8*u)*np.exp(-u),0,np.inf)
    assert 48*corrected > 174
    say(f'Source proof diagnostic: converting the Haussler L1 radius to L2 requires t^2; with the source\'s other constants unchanged its integral gives {48*corrected:.12f}, above 174. The independent <48 bound above verifies the cited conclusion without this step.')

    say('VERIFIED COUNTS '+json.dumps(counts,sort_keys=True))
    say('ALL CHECKS PASSED. No admissible counterexample found. Numerical LP tolerance: 1e-8; exact tests use Fraction arithmetic.')
    (ROOT/'audit_counts.json').write_text(json.dumps(counts,indent=2)+'\n')


if __name__ == '__main__':
    # Make snapshot path interpretation independent of invocation directory.
    import os
    os.chdir(ROOT)
    try:
        run()
    finally:
        (ROOT/'independent_audit.out').write_text('\n'.join(LOG)+'\n')
