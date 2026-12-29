# Vector-valued modular forms (`voaclass.vvmf`)

The character vector of a VOA with modular datum (S, T) is a vector-valued modular function of weight 0:
`chi(-1/tau) = S chi(tau)`, `chi(tau + 1) = e^(-2 pi i c/24) T chi(tau)`. Two things are computed.

1. **Continuation.** A truncated character vector that contains every term with non-positive exponent
   `h_i - c/24 + n` is the beginning of at most one such function (two differ by a function bounded at the cusp).
   The continuation computes its further coefficients; a candidate must continue to non-negative integers.
2. **Spaces of forms.** All vector-valued modular forms of weight `w` for the same representation with prescribed
   exponents: a finite-dimensional space, returned as a basis of q-expansions with rational coefficients.

## Python interface

`voaclass.vvmf.api`

| Function | Purpose |
|---|---|
| `continue_candidate(cand, n_known=3, n_out=16, prec=640)` | the modular function that begins with the first `n_known` coefficients of every character; returns `series` (per simple object, in the convention `h mod 1`: a module with `h >= 1` has leading zeros), `integral`, `first_negative`, `max_frac` |
| `forms(atlas_id, c, weight, n_out=16, prec=640)` | the space of forms of weight `weight` with exponents `h_i - c/24`, `h_i` in `[0, 1)` |
| `reduced_rows(d)` | conjugate objects share a row: `(row_of, representatives)` |
| `forms_dimension_bound(atlas_id, c, d, h=None, free=None, N=16, prec=256)` | try to certify `dim <= d` for the weight-0 space with exponents `h_i - c/24` (default `h_i` = spin in `[0, 1)`); see "Certified upper bounds" |

`voaclass.vvmf.engine` is the general layer (any S given as rows of complex balls, any exponents, any row map):
`continue_tables(S, c, h, row_of, tables, ...)`, `solution_space(S, exps, row_of, weight=w, ...)`.

**The inverse of the minor (2026-12-25).** `kappa` needs a bound on `||M^-1||`, and `enclose` needs `M^-1` applied to a few vectors,
never the inverse itself. `certify.ApproxInverse` takes an approximate inverse `X` in double precision, proves
`||1 - X M|| <= q < 1/2` in double arithmetic with an a priori rounding bound, and gets `||M^-1|| <= ||X|| / (1 - q)`; a vector
`M^-1 b` is found by refinement and enclosed by `||X (b - M v)|| / (1 - q)` in ball arithmetic. This replaces the ball inverse, which was
cubic in high precision: 22 s became 3 s for a minor of 379 rows, with the same enclosures.

## Methods

The work is done by two C programs in `c-src/vvmf` (FLINT/Arb), run as subprocesses:

- `vvmf_hejhal` (default): Fourier projection on the horocycle `Im tau = 1/2`; a square, diagonally dominant
  system; working precision capped at 640 bits.
- `vvmf_solve` (`VVMF_METHOD=qr`): Householder least squares at sample points near `tau = i`; thousands of bits.

`VVMF_METHOD=np` selects `hejhal_np.py`, the horocycle method in double precision with LAPACK: a screen for
problems too large for Arb, never used for a statement of the paper. `continuation.py` is a pure-Python
ball-arithmetic implementation of the least-squares method (normal equations), the reference for the C code.

A result is accepted only when the computed coefficients are integers (continuation) or recognized rationals
(forms) to within the stated tolerance at the working precision.

## Certified upper bounds on the dimension (`voaclass.vvmf.certify`)

The dimension returned by `solution_space` is a numerical rank (eigenvalues of a Gram matrix below a spectral gap).
`certify.dimension_bound(S, exps, row_of, d, free=None, N=16, J=2N+8, y0=1/4, prec=256, weight=0)` proves `dim V <= d` in ball
arithmetic (python-flint) for the space `V` of forms of even weight `k = weight >= 0` with `F(-1/tau) = tau^k S F(tau)` and the
given exponents (all `> -1`), conjugate objects sharing a row (for `k = 0` the space of `solution_space`).  The method, with
`u_{r,m} = a_{r,m} e^(-pi (m + e_r))` the coefficients scaled to the horocycle `Im tau = 1/2`:

1. **A priori bound.**  `M0 = sup_x max_i |F_i(x + i y0)|` is finite; Fourier coefficients on that horocycle give
   `|a_{k,m}| <= e^(2 pi (m + e_k) y0) M0`, and `F(tau) = tau^-k S^-1 F(-1/tau)` with `Im(-1/tau)` in `[rho, 1/y0]`,
   `rho = y0/(1/4 + y0^2) > y0`, `|tau|^-k <= y0^-k`, gives `M0 <= B ||u_{<N}||_inf` with an explicit `B` (it needs
   `sigma sum_{m >= N} e^(-2 pi (m + e)(rho - y0)) < 1`, `sigma = y0^-k ||S^-1||_inf`).  In particular `u_{<N} = 0` forces
   `F = 0`.
2. **The equations with their errors.**  Hejhal's projection (as in `vvmf_hejhal`): for every component `i` and level `n < N`,
   the discrete Fourier transform over `J` points of the horocycle `Im tau = 1/2` of `F_i = s^k sum_k S^-1_{ik} F_k(s)`,
   `s = -1/tau` (`|s| <= 2`; the exact factors `s_j^k` enter `L`, the truncation error gets the factor `2^k`).  In
   the unknowns `u_{r,m}`, `m < N`, this is `L u = E` with `L` (`P N x R N`) computed in balls (the points `-1/t_j` are exact
   rationals) and `|E_{i,n}| <= eta_{i,n} M0`, `eta` = aliasing `sum_{l >= 1} e^(-pi (1 - 2 y0)(n + l J + e_i))` plus truncation
   `2^k sum_k |S^-1_{ik}| sum_{m >= N} e^(-2 pi (1 - y0)(m + e_k))`.
3. **The minor.**  `d` free positions `(row, level)` (given, or the last `d` pivots of a pivoted QR of the midpoint matrix) and
   `R N - d` rows (pivoted QR) give a square ball matrix `M`; its inverse is computed in ball arithmetic (`acb_mat.inv`, which
   fails when `M` is not certified invertible).  If `kappa = ||M^-1||_inf B max eta < 1`, an `F` in `V` whose free
   coefficients vanish has `||u|| <= kappa ||u||`, so `F = 0`: the free coefficients determine `F`, and `dim V <= d`.

The pivoting is a heuristic in double precision; only the ball computation is a proof.  The result records `certified`,
`kappa_log10`, `inv_norm`, `B`, `eta`, the free positions and the rows.  `certify.enclose(res, values)` encloses, given the
values of the free coefficients of an `F` in `V`, every coefficient `a_{r,m}` (`m < N`) in a ball (`u_keep = M^-1 (E_I -
L[I, free] u_free)`, `||E_I|| <= kappa max(||u_free||, ||c|| / (1 - kappa))`); `integer_in(ball, k)` and `excludes(ball, x)`
read the balls.  When the dimension is known to be `d` from elsewhere (a dimension formula: a lower bound), the free
coefficients are a bijection and the forms with unit free values are a basis.  A bound below the true dimension is never
certified (the minor is then singular up to the truncation error: `||M^-1||` is about `10^35` and `kappa > 1`).  Cost: about
1.5 s for `R N = 192` at 256 bits, 45 s for `R N = 672` (the inverse dominates).  Used for No. 359 (the polar spaces of four
data, `kappa <= 10^-22.4`; the stored coefficients of No. 359 through `q^15` with `N = 20`) and No. 163 (the plane of Step 13
and the certified residue test, weights 0 and 2; doc/exotic.md).

### The certified residue test (`voaclass.residue.certified`)

For a representation `rho_V (x) conj(rho_U)` of the commutant residue test (doc/verification.md, `residue`):
`equation_balls(rep, N, prec)` (the weight-2 forms of the dual representation: their number from the dimension formula, the
certified bound with that many free coefficients, the constant terms of the basis forms on the polar rows as balls, a
non-singular minor of full rank in ball arithmetic: `pivot_rows`, `free_polar`), `functions_certificate(rep, eqs, N, prec)`
(the weight-0 functions determined by their leading coefficients at `free_polar`), and `test(rep, eqs, kcert, rows, levels)`:
(B) exact, its integer points enumerated, a point discarded when a residue sum is a ball without 0 (a certified superset of
the solutions of (R) and (B)), and for each point left the enclosure of its continuation (excluded when a ball has no integer
or only negative ones, when a pivot polar row excludes the point, or when a reassembled row excludes the integer of the vector).
Nothing is rounded; a principal part that is not excluded is not proved to pass.  Used for No. 163 (Proposition ex163-cert (ii));
the residue family (candidates 199, 397, 402 and the vectors `B12-00200/3,0,1`, `B12-00200/0,1,0`, `B12-00200/1,1,0`, `B12-00282/0,1`) still uses the numerical test.

## Tests

`tests/test_vvmf.py`: the continuation from three coefficients reproduces fourteen stored coefficients of every
character of five candidates.

`tests/test_vvmf_certify.py`: for four candidates the certified bound equals the engine's numerical dimension (up to 5) and
the bound one below is not certified; the enclosures from the free coefficients contain the stored integers of every character;
the line of `j^(1/3)` (`B01-00000`), and `dim <= 0` never certified there for `N = 2, 4, 8, 16`; weight 4 (`E_4`, `dim <= 0`
not certified), weight 2 (`M_2 = 0`; `eta^4` with `S = -1`, exponent `1/6`, enclosed), weight 0 unchanged by the new argument;
slow: the 5 weight-2 forms of No. 163's residue test.
