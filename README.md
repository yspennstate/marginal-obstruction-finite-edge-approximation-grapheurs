# A marginal obstruction to finite-edge approximation of grapheurs

Zenodo: [doi:10.5281/zenodo.24713192](https://doi.org/10.5281/zenodo.24713192) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

Levin and Chandrasekaran (`arXiv:2512.23149`) showed that every grapheur can be approximated by a finite weighted graph with at most $n$ nonzero edges at rate $O(n^{-1/2})$ in the random-quotient coupling metric, and asked whether the exponent $1/2$ is optimal.

This paper settles the optimal uniform rate as $R_n = \Theta(n^{-1/2})$:
1. **Marginal obstruction:** every random probability measure on $[0,1]^2$ with almost surely uniform first marginal $\lambda$ has $n$-edge error $a_n(\mathsf{M}) \ge c_n = \max_{p \in [0,1]} \mathbb{E}|\mathrm{Bin}(n,p)/n - p|$.
2. **Exact attainment and closed form:** $a_n(\lambda^2) = a_n(\lambda_D) = c_n = 2\binom{n-1}{m-1}(m/N)^m(\ell/N)^\ell \sim (2\pi n)^{-1/2}$ ($N=n+1, m=\lfloor N/2\rfloor, \ell=N-m$), with finite bounds $1/(2\sqrt{3n-2}) \le c_n \le 1/(2\sqrt{n})$.
3. **Self-contained chaining upper bound:** Appendix A proves $R_n < 48/\sqrt{n}$ directly via empirical prefix covers.

## Repository contents

- `main.tex`, [`main.pdf`](main.pdf) — manuscript source and compiled PDF.
- `figures/` — vector PDF figures (`fig1_binomial_edge_error_scaling.pdf`, `fig2_marginal_obstruction_profile.pdf`, `fig3_verification_audit_summary.pdf`).
- `scripts/` — exact-arithmetic verification scripts (`explore.py`, `audit_independent.py`, `independent_audit.py`), figure generator (`make_figures.py`), and saved execution outputs.
- `SHA256SUMS`, `LICENSE` — integrity hashes and licenses (CC BY 4.0 for text/figures; MIT for scripts).
