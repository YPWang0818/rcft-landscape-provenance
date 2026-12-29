# Verification of the exclusions

Of the 608 vectors that stage A leaves (`stage-a.md`), 22 are excluded: the 10 excluded candidates and the twelve vectors that
the tests of stage B exclude (`stage-b-viable.md`), named by key. No VOA has these characters on this modular datum. The code is
`voaclass.exclusions`; it uses no hypothesis.

```python
from voaclass import exclusions
exclusions.left(index)      # the current algebras left by stage A: [([(name, level)], rank of the centre)]
exclusions.verify(index)    # {"candidate", "argument", "excluded", "details", "seconds"}
```
```bash
python -m voaclass [index ...]          # the 22 exclusions, the second arguments, the four further vectors of `exclusions.SURVIVORS` and the controls
python -m voaclass --no-cross-checks    # without the second arguments
python -m voaclass --json FILE          # also write the details
```

**Every argument starts from `left`**, the list of current algebras that stage A leaves for the candidate, and refutes each of
them. No test of stage A is repeated.

| Argument | Candidates | What refutes an algebra | Code |
|---|---|---|---|
| lattice rank | 197 | rank `V_1` = `c`, so `V` is a lattice VOA (Dong-Mason 2004, Theorem 3), but the datum is not pointed | `lattice_rank` |
| branching | 201, 589 | the two lowest graded pieces of one module are not a sum of pieces of integrable modules | `branching_refutation` |
| global dimension | 503 | `det L = D^2(V) G^2 / D^2(C)` is not an integer (balls of radius below 1e-90) | `moments/dimension.py` |
| fourth moment | 399, 401-403 | one ideal has no admissible pair `Tr H_0^2`, `Tr H_0^4` | `moments/fourth.py`, `moments/certified.py` |
| residue | 167, 200, 222, 379, 406-409, 415, 460, 586, 587 | it contains an affine subalgebra `U` whose multiplicity spaces cannot exist | `residue/certified.py` |
| both | 372, 414 | fourth moments for some algebras, the residue test for the others | |

**The fourth moment is exact.** The spaces of forms of weights 2 and 4 are recognised as rational from a numerical computation,
and searched exactly. `moments.certified` proves that nothing is lost: with `vvmf.certify` it encloses the difference between a true
form and the recognised one with the same free coefficients; the traces are integers and the recognised values have a common
denominator `Delta`, so an error below `1 / Delta` forces equality. `margin(tab, k)` returns (error) x `Delta`; `verify` raises when
it is not below 1. It is below 0.05 on the three data concerned.

**The residue test in balls.** `equation_balls` (the residue equations), `functions_certificate` (the functions of weight 0) and `test`.
In `test` the equations are first solved for the unknowns with the widest ranges, so only the others are enumerated: for No. 367
with `A1,2 x B2,1` this leaves 288 points of a box of 1.3e11. No assumption is made on which `U`-modules occur (`free_integral=True`).

**Speed.** Seconds to a minute per candidate, except Nos. 367 and 402 (up to 120 components, several subalgebras: minutes).

**Second arguments and controls** (`python -m voaclass`): No. 220 and the vectors `B08-00290/0,1,2`, `B12-01183/1,1,0,1`, `B12-01183/2,0,0,1` are also excluded by enumerating embeddings into
holomorphic VOAs (`gluing`, below; it assumes that the datum determines the category), and so are two vectors that stage A drops. The
candidates 89, 310, 311, 312 must be reproduced, not excluded.

Tests: `tests/test_exclusions.py` (the slow ones run every candidate), `tests/test_end_to_end.py`. The numerical variants
`voaclass.moments.verify` and `voaclass.residue.verify`, described below, are earlier versions kept for the tests.

## `gluing24`: hosts of central charge 24 (the dropped vector `B10-00303/0,1,2`)

**Statement checked.** On the datum `B10-00303` at c = 48/17 the candidates differ in `dim V_1` and in the leading
coefficients `(a, b)` of the two characters of weight 2/17. The partner `P`, the extension of `L_so(16)(3)` by its
simple current `J` of weight 3 (central charge 360/17), realizes the reversed category, so a VOA `V` on the datum is
the commutant of `so(16)` at Dynkin index 3 in a holomorphic VOA `H` of central charge 24 that contains `J` at weight 3.
The triples `(dim V_1; a, b)` that occur are `(3; 0, 0)`, `(1; 1, 1)`, `(0; 0, 3)`, `(0; 3, 0)`. The vector `B10-00303/0,1,2`, which stage A
drops, has `(0; 1, 2)`: excluded. Candidates 310, 311, 312 have the three realized values (controls).

**Computed (exact integers and fractions).**
- which of Schellekens' 71 algebras admit `so(16)` of index 3: six;
- for `A15,1 D9,1` and `E8,2 B8,1`: the weight bound `L_0 >= h_lambda + (|mu|^2 - |lambda|^2)/2k` puts the weights
  `3 omega_7`, `3 omega_8` at grade at least 13/4 and 7/2, so `J` is absent;
- for the four hosts that are glue codes over `D8,1^3` (48 free fermions) and each of the 4 diagonal subalgebras (2
  labellings each): the numbers of affine highest-weight vectors of the relevant weights at grades 1, 2, 3;
- as a check of the counting, the full decomposition of `H_1`, `H_2`, `H_3` under `so(16)` for all sixteen subalgebras,
  whose dimensions add up to `dim H_n`.

**Quoted from the literature.** The gluing principle (with the hypothesis that the modular datum determines the
category); that `P` realizes the reversed category; Schellekens' list, its completeness and the uniqueness of `H` given
`H_1`; how `so(16)` embeds in a simple Lie algebra; the bound on the weights of an integrable module.

**Method and speed.** The characters of the fermionic hosts refined by the Cartan subalgebra factor over the 8
coordinates, so a weight multiplicity is an 8-fold convolution of short q-polynomials and no lattice vector is
enumerated; highest-weight vectors are counted by the affine Weyl alternating sum on a pruned window. `verify("B10-00303/0,1,2")`
takes about 1 s (the original computation took 15 minutes). Modules: `schellekens.py` (the list and the index check),
`fermions.py` (glue codes and refined characters), `so16.py` (weights, the bound, the counts). Tests:
`tests/test_gluing24.py` (16 tests, 2 s).


**The proof of the paper** (`evenspin.py`; Section 7 of the paper, independent of Schellekens' list and of the hypothesis on
the category). `fusion_check(atlas_id)`: the fusion rules, twists and dimensions of the data B08-00280, B10-00303 and
B12-00772 are those the lemma on the ribbon category needs. `dimension_exclusion("B10-00303/0,1,2")`: the product with
the extension of `D8,3` would extend to a holomorphic VOA of central charge 24 with `dim H_1` 488 or 616, and by Dong-Mason
no semisimple Lie algebra of these dimensions has `h_i / k_i = (dim - 24)/24` on every ideal.

## `moments`: the weight-one currents (the vectors `B09-00082/3,4`, `B09-00272/1`, `B12-00057/1,1,1`, `B12-00061/0,0,3`, `B12-00084/1`, `B12-00200/0,0,1`, `B12-01183/1,2,0,0`; candidates 196, 393, 395 and the vectors `B12-00200/3,0,0`, `B12-00200/4,0,0`; the vector `B12-00547/1,2,0`, candidates 489, 373)

**The two basic tests** (`current_algebras(index)` returns what they leave). Stage A runs the second-moment test with
its own exactly verified space of forms (`stage-a.md`, step 5) and does not run the branching test.
- *Second moment* (`second.py`). For `J` in a Cartan subalgebra of `V_1`, `Tr J_0^2 q^(L_0 - c/24) - (k/12) E_2 chi`
  is a vector-valued modular form of weight 2. With the space of such forms for the datum this is a linear feasibility
  problem with the bounds `0 <= T_{i,n} <= 24 (h_i + n) a_{i,n}`; for a coroot the traces are second moments of
  sl_2-weights and the value on `V_1` is `4 h^vee`. Output: the reductive Lie algebras with levels (dimension `n_1`,
  rank and Sugawara central charge at most `c`) that survive.
- *Branching* (`branching.py`). For a surviving algebra with `c' = c - c_Sugawara - rank(centre)`: `c' < 0` or
  `0 < c' < 1` outside the unitary discrete series excludes it; for `c' = 0` or in the series the characters must be
  non-negative integer combinations of the characters of the affine (times minimal-model) modules.

On the 32 candidates whose known theory is a single affine algebra the tests return that algebra and level as the only
survivor.

**The exclusions.**

| Candidates | Argument | What `verify` establishes |
|---|---|---|
| `B09-00082/3,4`, `B09-00272/1`, `B12-00057/1,1,1`, `B12-00061/0,0,3`, `B12-00084/1`, `B12-00200/0,0,1`, `B12-01183/1,2,0,0` | branching | the second-moment test leaves one algebra, and the branching test removes it: `G2,4` (201; `c' = 0`, a lowest space of dimension 3 is not a sum of dimensions of `g_2`-modules), `C3,1 + u(1)` (242; `c' = 2/5`), `C3,1 + u(1)^2` (363; `c' = 9/5`, the vacuum has 173 states at level 2 and needs 174), `A1,5^3 + u(1)` (364; `c' = 4/7`), `u(1)^4` (376; `c' = 6/25`), `A3,1 + u(1)^4` (405; `c' = 7/9`), `B5,1` (589; `c' = 71/30`, a row with an exact Farkas certificate). A value `c' < 1` outside the unitary series excludes at once |
| 196 | lattice rank | only `u(1)^7` survives; rank 7 = c, and the datum has objects of dimension > 1. Also reported: the branching test carried to order 18 excludes `u(1)^7` directly |
| 393, 395, `B12-00200/3,0,0`, `B12-00200/4,0,0` | fourth moment (`fourth.py`) | every surviving algebra fails one of: the central charge `c'`; the refined second moment (sl_2 moments with the unitarity bounds and the affine sl_2 branching); the fourth moment (`Tr J_0^4`, weight-4 forms). `details["algebras"]` lists which |
| `B12-00547/1,2,0` | tensor splitting (`splitting.py`) | only `A1,1 + A1,1` survives; the second-moment solution for one coroot is unique; the su(2)_1 branching has no `L(1)` in the vacuum, so `V = L_sl2(1) (x) C`; the characters of `C`, placed on the factor datum, leave no Lie algebra of dimension 3 |
| 489 | global dimension (`dimension.py`) | only `u(1)^2` survives; `det L = D^2(V) |G|^2 / D^2(W)` is not an integer for `W = L(6/7, 0)` or its extension and the possible `|G|` (certified balls, radius below 1e-92) |
| 373 | semion orbifold (`involutions.py`) | only `A4,1` survives; the centralizer of a root sl_2 in sl_5 has dimension 9; the fixed subalgebras of involutions of g_2 and so(8) have dimensions 6, 14 and 12, 13, 16, 21, 28. The structural argument is in the paper |

**Exact and numerical.** Exact: every linear-programming exclusion (a rational certificate, found in floating point
and then verified with fractions; `lp.py`), the sl_2 enumerations, the branching certificates, the fourth-moment search.
Certified balls: the global dimensions. Numerical with exact checks: the spaces of forms of weight 2 and 4 (rational
recognition; the forms that must be in the space, such as `E_4 chi` and Serre derivatives, are checked to be in it).

**Run time.** 2 to 8 s per candidate in a fresh process, of which about 3 s per weight is the space of forms at rank
12; all fifteen in one process take about 1 min. Tests: `tests/test_moments.py` (47 tests).


## `gluing`: hosts of central charge 8 and 16 (candidate 220 and the vectors `B08-00290/0,1,2`, `B12-01183/1,1,0,1`, `B12-01183/2,0,0,1`; the dropped vector `B12-00579/1,1,1`; control 89)

**Statement checked.** `W`, a simple-current extension of an affine VOA `A`, realizes the conjugate datum at
`8 - c` or `16 - c`. A VOA `V` on the datum is then `Com_H(A)` for an embedding of `A` into `H = V_E8`
(resp. `V_E8 (x) V_E8` or `V_D16+`) with `Com_H(Com_H(A)) = W`. No embedding has the candidate as its commutant.

**Steps of `verify`.**
1. `partner.py`: certifies the partner: central charge, and fusion rules and conformal weights equal to those of the
   conjugate datum (S of the extension in 256-bit balls, fusion integers isolated by the balls).
2. `e8.py`: lists the Cartan data of homomorphisms into e8 up to the Weyl group: tuples of images of the simple coroots
   in the E8 lattice with the right Gram matrix (C2), weights of e8 forming a representation (C3), each the neutral
   element of an sl_2-triple (C4, exact linear algebra; reproduces Dynkin's 69 characteristics). This is a superset of
   the embeddings. `so32.py`: all 32-dimensional orthogonal representations with the right indices, each with both
   half-spin cosets.
3. `series.py`, `branching.py`, `commutant.py`: the character of the host refined by the embedded Cartan subalgebra as
   a product of one-variable theta series (E8 = D8+, D16+; no enumeration of lattice vectors), multiplied by the
   affine Weyl-Kac denominator and read off at the integrable weights: the multiplicity series `B_lambda`, exact
   integers. Every Cartan datum passes `sum B_lambda chi_lambda = ch H` in the tests.
4. `analysis.py`: the double-commutant condition and the comparison with the candidate. `fixedpoint.py`: where a
   weight is fixed by the simple-current group, the weights of the lowest spaces under the weight-one Lie algebra of
   the commutant decide how the module splits.

| Candidate | Cartan data | Outcome | Time (original -> now) |
|---|---|---|---|
| 220 | 1 | double commutant larger than `W` | 4 s -> 0.1 s |
| `B08-00290/0,1,2` | 15 (11 in e8 + e8, 4 in so(32)) | 11 fail the double commutant, 4 have other characters | 330 s -> 1.1 s |
| `B12-00579/1,1,1` (dropped by stage A) | 7 | 6 fail; 1 passes but its fixed points split as 1+7, 3+7 (candidate 452), not 4+4, 5+5 | 402 s -> 1.3 s |
| `B12-01183/1,1,0,1`, `B12-01183/2,0,0,1` | 39 | 36 fail; 3 have `n_1` = 55, 28, 37 | 905 s -> 2 s |
| 89 (control) | 2 | all 7 characters reproduced on 16 coefficients | 0.1 s |

**A point to know.** For candidate 220 condition (C4) is essential: the vector with Dynkin labels `00200000` (norm 56)
passes (C1)-(C3) and its multiplicity series reproduce the candidate, but it is not the neutral element of an
sl_2-triple of e8.

**Quoted from the literature.** The gluing principle with its hypothesis; the holomorphic VOAs of central charge 8 and
16 (Dong-Mason); the Kac-Peterson S-matrix and the fixed-point resolution of simple-current extensions; Kostant's
description of the sl_2-triples with a given neutral element; orthogonal representations up to O(32) (Malcev).

Tests: `tests/test_gluing.py` (44 tests, 25 s).

## `residue`: the commutant residue test (candidates 199, 397, 402 and the vectors `B12-00200/3,0,1`, `B12-00200/0,1,0`, `B12-00200/1,1,0`, `B12-00282/0,1`)

**Statement checked.** For an affine subalgebra `U` generated by simple ideals of `V_1`, the characters of the
multiplicity spaces `X_(i,lambda)` form a vector-valued modular function for `rho_V (x) conj(rho_U)`, determined by its
principal part `p`. Conditions: (R) one linear equation on `p` per form of weight 2 of the dual representation; (B)
bounds from the characters of the candidate; (P) the continuation of `p` has non-negative integer coefficients and
reassembles into the candidate. The candidate is excluded when, for a subalgebra of every admissible current
algebra, no `p` satisfies all three.

**Inputs.** `cases.py` lists the admissible current algebras of each candidate (the output of the tests of `moments`)
and the subalgebras tested.

**Steps.** `blocks.py` (Kac-Peterson S and characters of `U`), `representation.py` (the tensor representation and the
dimension formula), `sectors.py` (splitting into invariant subspaces by the commutants of the two factors),
`spaces.py` and `solver.py` (the forms of (R) and the functions of weight 0, by the horocycle method; the C program
`c-src/residue/hejhal_real` for a real S, else `c-src/vvmf/vvmf_hejhal`), `principal.py` (the exact enumeration of `p`
and the comparison). The enumeration is also run with the components of integral weight as unknowns
(`excluded_integral_rows_free`), so the result does not depend on which `U`-modules occur.

| Candidate | `U` (components, forms) | Outcome | Time (original -> now) |
|---|---|---|---|
| 199 | A2,1 (27, 1); B2,1 (27, 3) | two `p` giving candidate 198; one `p`, negative | 48 s -> 0.9 s |
| 397, `B12-00200/3,0,1`, `B12-00200/0,1,0`, `B12-00200/1,1,0` | C3,1 (48, 3) | every `p` fails (P); one of the last two gives candidate 398 | 174 s -> 7.4 s (shared) |
| 402 | A1,1 x A1,1 (48, 4); A3,2 (120, 7); G2,2 (48, 4) | eleven `p`, all negative; none; none | did not finish -> 7.8 s |
| `B12-00282/0,1` | A3,1 (48, 4); B3,1 (36, 5) | no `p` | 45 s -> 2.0 s |

**Certified.** The exclusions and the classification use `certified.py` (`voaclass.vvmf.certify` in weights 2 and 0, ball
arithmetic, nothing rounded; doc/vvmf.md): `verify` for the exclusions, `principal_parts` for the classification. The numerical
solver described above (coefficients recognised as rationals, no rigorous error bound) is kept for the tests only.

Build: `make -C c-src/residue` (optional: without it the complex program is used and the family takes about three
times longer). Tests: `tests/test_residue.py` (36 tests, 28 s).
