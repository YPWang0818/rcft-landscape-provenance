# Affine vertex operator algebras (`voaclass.affine`)

Exact data of the simple affine vertex operator algebra `L_g(k)` of a simple Lie algebra `g` at positive integral
level `k`, with the invariant form normalized so that long roots have norm 2.

| Function | Returns |
|---|---|
| `root_data(series, n)` | simple roots, Cartan matrix, positive roots, `rho`, dual Coxeter number, dimension; `series` is `"A"`, `"B"`, `"C"`, `"D"` with rank `n`, or `"E6"`, `"E7"`, `"E8"`, `"F4"`, `"G2"` |
| `level_weights(rd, k)` | the integrable highest weights at level `k` (Dynkin labels) |
| `central_charge(rd, k)` | `k dim g / (k + h^vee)` |
| `conformal_weight(rd, dynkin, k)` | `(lambda, lambda + 2 rho) / (2 (k + h^vee))` |
| `weyl_dimension(rd, dynkin)` | dimension of the finite-dimensional module |
| `wzw_qseries(series, n, dynkin, k, n_terms)` | the integer coefficients `a_0..a_{n_terms}` of `chi_lambda = q^(h - c/24) sum a_n q^n` |

## Method

Kac-Peterson form of the Weyl-Kac character formula at `z = 0`:
`chi_lambda = N_lambda / (prod_{alpha > 0} (rho, alpha) eta^{dim g})` with
`N_lambda = sum_{gamma in Q^vee} prod_{alpha > 0} (lambda + rho + m gamma, alpha) q^{|lambda + rho + m gamma|^2 / 2m}`,
`m = k + h^vee`. The lattice points are enumerated exactly (Fincke-Pohst) and all arithmetic is rational, so the
coefficients are exact integers to any depth.

## Tests

`tests/test_affine.py`: the vacuum characters of `E7` and `G2` at level 1 equal those of the corresponding
candidates; `SU(2)_20` weights and characters.
