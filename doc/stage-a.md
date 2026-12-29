# Stage A: from the Anyon Atlas to the candidate character vectors

Stage A produces the list of candidate character vectors that the paper starts from. Stage B (the rest of `voaclass`)
then identifies or excludes each candidate. Stage A is written as a sequence of steps; each step is reproducible from
the files of this repository, and each has tests (`tests/test_stage_a_atlas.py`, `tests/test_stage_a_pipeline.py`).

| Step | Module | Input -> output |
|---|---|---|
| 0. Input | `stage_a.atlas`, `stage_a.cyclotomic` | Atlas records of rank <= 12 -> 614 data with positive quantum dimensions, 542 in the window |
| 1. Fundamental matrix | `stage_a.xi`, `stage_a.spaces` | S, T, c -> exponents Lambda and the matrix chi; every character vector is `Xi P(a)` |
| 2. Box | `stage_a.select` | `Xi` -> proved bounds on the principal coordinates `a` |
| 3. Selection | `stage_a.select`, `stage_a.symmetry`, `stage_a.partners` | box -> the integer `a` with non-negative integral Virasoro multiplicities, one per orbit of the automorphisms, that glue with every partner |
| 4. MLDE check | `stage_a.mlde` | every selected vector -> agreement with its modular linear differential equation |
| 5. Exclusion tests | `stage_a.exclude`, `stage_a.weight2` | current algebra, Lagrangian algebra, second moment -> the candidates |

Steps 2 to 5 are driven by `stage_a.run`. The results are `data/stage_a/selection.json` (one record per datum: what was
decided and why), `data/stage_a/candidates.json` (the vectors that pass) and `data/stage_a/dropped.json` (the vectors
that the gluing test drops); see `doc/data.md`.

```bash
python -m voaclass.stage_a.atlas --check        # step 0: counts and the axioms of the 614 data (15 s)
python -m voaclass.stage_a.spaces --jobs 5      # step 1: data/stage_a/spaces.json (resumable; 16 min on 5 cores)
python -m voaclass.stage_a.run --jobs 5         # steps 2-5: selection.json and candidates.json (resumable; 5 min on 5 cores)
pytest tests/test_stage_a_atlas.py tests/test_stage_a_pipeline.py
```

| Result (rank 2..12, `1 < c <= 8`) | number |
|---|---|
| modular data | 542 |
| with an empty character space / with a non-empty one | 75 / 467 |
| with at least one admissible integer vector | 446 |
| admissible integer vectors (all arrangements) | 971 |
| orbits dropped by the gluing test | 38 |
| selected vectors (orbits) | 696 |
| excluded: current algebra / second moment / weight-one structure | 13 / 70 / 5 |
| consistent vectors | **608**, on 435 data (after stage B: the 596 candidates, numbered 1..596) |
| data without a candidate | 107 (96 without admissible vector, 11 with every selected vector excluded) |

Counted as arrangements (a vector together with its images under the automorphisms of the datum) the 696 selected
vectors are 929 tables: 663 consistent, 5, 13 and 248 excluded.

## Step 0: the input (`voaclass.stage_a.atlas`)

`data/atlas/` holds the bosonic records of rank 1 to 12 of the Anyon Atlas download (arXiv:2610.25439), copied byte
for byte by `scripts/extract_atlas.py` (gzip-compressed). `data/atlas/SOURCE.json` records the download (file name,
size, sha256, generation date) and the sha256 of every member; the test checks the files against it.

A record gives `S-hat = S / S_00` and the diagonal of `T` exactly, as integer combinations of roots of unity
`E(a/b) = exp(2 pi i a/b)`, the fusion rules, `c mod 8` and properties. `voaclass.stage_a.cyclotomic` reads these
numbers into `Q(zeta_N)` (polynomials modulo the cyclotomic polynomial `Phi_N`, with `N` the least common multiple of
the denominators), with exact arithmetic, complex conjugation `zeta -> zeta^-1`, and complex balls of any precision.

`atlas.check(d)` verifies, exactly in `Q(zeta_N)`:

- `S-hat` is symmetric, `S-hat_00 = 1`, `T_00 = 1`;
- `S-hat conj(S-hat) = D^2 I` with `D^2 = sum_i |S-hat_0i|^2` (so `S = S-hat / D` is unitary);
- `S-hat^2 = D^2 C` with `C` an involutive permutation fixing the vacuum (charge conjugation);
- the Verlinde formula with the Atlas fusion rules, in the form `S-hat_0m sum_k N_ij^k S-hat_km = S-hat_im S-hat_jm`;
- `(S-hat T)^3 = p+ S-hat^2` with the Gauss sum `p+ = sum_i S-hat_0i^2 theta_i`;
- the central charge: `p+^2 = D^2 exp(2 pi i c/4)` exactly, and `p+ exp(-2 pi i c/8)` (which is `+D` or `-D`) is
  positive (a ball), so `c mod 8` is the Atlas value.

`atlas.selection()` keeps the data whose quantum dimensions `d_i = S-hat_0i` are real (exactly) and positive (balls);
this agrees with the Atlas flag `positiveDimensions` on every record. The central charge attached to a datum is the
representative of `c mod 8` in `(0, 8]`.

| | number |
|---|---|
| bosonic records of rank <= 12 | 2795 |
| with positive quantum dimensions | 614 |
| rank 1 (`V_E8`) | 1 |
| rank >= 2 and `c < 1` / `c = 1` | 43 / 28 |
| rank >= 2 and `1 < c <= 8` (the window of the paper) | 542 |

Every one of the 614 satisfies all the axioms above (about 15 s). `data/modular_data_rank12.json` and
`data/modular_data.json` are reproduced from the records: the same data, ranks, central charges, spins, fusion rules
and dimensions (`tests/test_stage_a_atlas.py`).

```bash
python scripts/extract_atlas.py PATH/anyonatlas-full-exact-json.zip   # refresh data/atlas/ from a download
python -m voaclass.stage_a.atlas --check                              # counts and the axioms of the 614 data
```

## Step 1: the fundamental matrix (`voaclass.stage_a.xi`, `.spaces`)

**Reduced rows.** A module and its conjugate have the same character, so a character vector has one row per class
`{a, conj a}`: the vacuum, the self-conjugate objects, one object of each conjugate pair, in Atlas order (`xi.Reduced`;
conjugation is read off `S-hat^2 = D^2 C`). On these rows `SL(2, Z)` acts by the real matrix
`S'_jk = sum_{l in class k} S_{rep_j, l}` and `T' = diag exp(2 pi i Delta_j)`, `Delta_j = h_j - c/24`, where `h_j` is the
lowest conformal weight the row can have: the spin in `(0, 1)`, `1` for a non-vacuum object of spin 0, `0` for the vacuum.
`S'` is computed as balls (768 bits) from the exact `S-hat`.

**The fundamental matrix.** For exponents `Lambda = diag(Delta_j - s_j)`, `s_j >= 0` integers, that are *bijective*
(Bantay-Gannon), the weight-zero vector-valued modular functions for `(S', T')` with components in `q^Lambda_j C[[q]]`,
meromorphic at the cusp, form a free `C[J]`-module with basis the columns of

    Xi(tau) = q^Lambda (1 + chi q + sum_{n>=2} Xi[n] q^n),        Xi(-1/tau) = S' Xi(tau).

`Xi` is determined by `(Lambda, chi)` through the exact recursion

    (n + Lambda_i - Lambda_j) Xi[n]_ij = sum_{m<n} [ Xi[m] (f_{n-m} Lambda + g_{n-m} K) ]_ij,   K_ij = (1 + Lambda_i - Lambda_j) chi_ij,

with `f = (j - 984) Delta / E_10` and `g = Delta / E_10`; at a resonance `n + Lambda_i - Lambda_j = 0` (`n >= 2`) the
right-hand side must vanish and the entry is a free parameter that `S'` fixes.

**How `(Lambda, chi)` is found** (`xi.fundamental_matrix`):

1. The multiplicities `a_+-` of the eigenvalues `+-1` of `S'` and `b_k` of `exp(2 pi i k/3)` of `S' T'^-1`, from the traces
   of `S'`, `U = S' T'^-1` and `U^2` (balls; each multiplicity is the unique integer in its ball). A bijective `Lambda` has
   `Tr Lambda = -(a_-/2 + (b_1 + 2 b_2)/3)`.
2. Candidate exponents: `Lambda_j = Delta_j - ceil(Delta_j)` in `(-1, 0]` if that has the right trace; otherwise this
   choice lowered by one on as many rows as the trace requires (at most twice on a row), tried in the order of decreasing
   sum of the lowered `Delta_j`.
3. For a candidate, all columns of `Xi` at once from the linear equations `S' X(tau) = conj X(tau)` at points
   `tau = exp(i theta)`, `pi/3 < theta < pi/2`, in the unknown coefficients `Xi[n]`, `1 <= n <= 24` (least squares,
   768-bit balls). `chi = Xi[1]` and the resonant entries are read off as rationals.
4. The candidate is accepted when **both** hold:
   - `(Lambda, chi)` satisfy the Riemann-Hilbert equations *exactly*: with `B_2 = -(744 Lambda + K)/1728` and
     `B_3 = (K - 984 Lambda)/1728`: `B_2 (B_2 - 1/2) = 0`, `B_3 (B_3 - 1/3)(B_3 - 2/3) = 0`, `Tr B_2 = a_-/2`,
     `Tr B_3^2 = (b_1 + 4 b_2)/9`, and the recursion is consistent at every resonance;
   - the exact `Xi` (60 terms) satisfies `conj Xi = S' Xi` on the arc `pi/3 < theta < 2 pi/3` to the working precision
     (256-bit balls; the residual, relative to `|S' Xi|`, is stored; the tail of the series is not bounded).

   The second condition is needed: the first is invariant under conjugation by matrices commuting with `T'`, and the
   entries of `chi` with `1 + Lambda_i - Lambda_j = 0` do not enter it.

Result for the 542 data: 204 have the exponents in `(-1, 0]`, 338 need lowered rows (up to 16 candidates tried); 32
have resonant entries with `n >= 2`; the largest residual of the S relation is `5.0e-73`. For the weight-two
representation: 298 with lowered rows (up to 55 candidates tried), 2 with resonant entries, same bound on the residual.

**The character space** (`xi.CharacterSpace`). For `c < 24` every character vector is `Z = Xi P` with a constant vector
`P`: `P_j = 0` on the rows with `s_j >= 1`, `(Xi[n] P)_j = 0` for `1 <= n < s_j` (the row starts at `q^Delta_j`), and
the vacuum row starts with 1. The coordinates are the principal coefficients `a_t` = the leading coefficient of row `t`,
for the rows `t != 0` with `Delta_t <= 0`. Solving the linear conditions exactly gives `P = M a + p_0` together with
constraints `C a + c_0 = 0` (or an empty space). `rows(a, n)` returns the coefficients of `Z(a)`; all exact.

**The weight-two forms** (`stage_a.weight2`). The second-moment test needs the space `M_2` of holomorphic vector-valued
modular forms of weight two for `S'` with exponents `(h_j mod 1) - c/24`. Dividing by `eta^4` (weight two,
`eta^4(-1/tau) = -tau^2 eta^4(tau)`) turns such a form into a weight-zero function for `-S'` with exponents
`(h_j mod 1) - (c + 4)/24`; so `M_2 = { eta^4 Xi' P }` with `Xi'` the fundamental matrix of that representation and `P`
in the kernel of the same vanishing conditions. `Xi'` is found and verified exactly like `Xi`; `M_2` is then an exact
rational vector space. Check: `q d/dq` of a character vector lies in it.

`data/stage_a/spaces.json` stores, for each of the 542 data, `(Lambda, chi, resonant entries)` of both matrices. They are
proposals: `spaces.load` re-verifies the exponents, the trace, the Riemann-Hilbert equations (exactly) and the S relation
(30 terms) before any later step uses them.

## Step 2: the box (`voaclass.stage_a.select`)

The Virasoro multiplicities of `Z(a)` (`c > 1`: the row times `prod (1 - q^n)`, plus `q` in the vacuum row) are affine
functions of `a` with rational coefficients (`select.Affine`), and non-negative for the characters of a unitary VOA. For
each coordinate, the minimum and maximum of `a_t` over

    { a : m_{j,n}(a) >= 0 for every row j and level n <= 30,  C a + c_0 = 0 }

are bounded by linear programs. A floating-point solver proposes the dual solution; the bound that is used is the one
*proved* by a rational dual vector, verified exactly (`voaclass.moments.lp`). Every character vector therefore lies in
the box. A coordinate without a proved bound would stop the run; none occurs. Of the 467 non-empty spaces, 165 have no
coordinate (one vector), 18 have an empty polytope, and the largest box has 6561 points.

This is a simpler route to the box than semidefinite windows on the crossing equation: because `Z(a) = Xi P(a)` is
modular for every `a`, positivity of finitely many of its coefficients already bounds the coordinates.

## Step 3: selection, orbits and gluing

**Selection** (`select.select`). Every integer point of the box with `C a + c_0 = 0` whose multiplicities through level
30 are non-negative integers. The enumeration is exhaustive: a partial assignment is discarded only when interval
arithmetic over the box (exact integers) shows a negative multiplicity for every completion.

**Orbits** (`stage_a.symmetry`). An automorphism of the datum is a permutation of the simple objects fixing the vacuum
and preserving the spins and `S-hat` (exact comparison in `Q(zeta_N)`, found by backtracking). Two vectors related by an
automorphism are the characters of the same VOAs with the modules named differently, so one vector per orbit is kept
(the lexicographically smallest `a`), with the size of its orbit.

**Gluing** (`stage_a.partners`). If `W` is a VOA realising the complex conjugate datum at central charge `24 - c`, then
`V (x) W` extends to a holomorphic VOA of central charge 24, whose character is
`sum_a chi_a chi~_{pi(a)} = J + N`, `J = q^-1 + 196884 q + ...`, with `N` the dimension of the weight-one space of a
holomorphic VOA of central charge 24: one of the 30 values on Schellekens' list. The matching `pi` of simple objects
with modules of `W` is known up to an automorphism of the datum. A vector is dropped when, for a partner, no matching
gives `1 q^-1 + N + 196884 q + ...` with `N` on the list (levels 0 to 6 of the vector, exact integers).

The partners are an input, quoted and not rebuilt here (`data/stage_a/partners.json.gz`): for 304 of the 542 data it lists known VOAs, and tensor
products of up to three of them (none holomorphic, since a holomorphic factor adds no condition), that realise the
conjugate datum at `24 - c`: 1340 partners, each with the lowest weights and the first 10 coefficients of the characters
of its modules and the matching of its modules with the simple objects. The 38 dropped orbits are dropped by 33 distinct
partners, most of them products of affine VOAs at level 1 or 2 (`selection.json` names the partner and the constants `N`
found for each).

## Step 4: the modular differential equation (`voaclass.stage_a.mlde`)

The rows of a selected vector are recomputed by a route that does not use `Xi`. Rows with the same `h mod 1` are brought
to echelon form, which gives `n` components with distinct leading exponents `alpha_j`. With the Serre derivative
`D_(r) = q d/dq - (r/12) E_2` and `D^j = D_(2j-2) ... D_(0)`, the components satisfy

    f D^n chi - (D_(2l) f) D^{n-1} chi + sum_{k=2}^n g_k D^{n-k} chi = 0,       l = n(n-1)/2 - 6 sum_j alpha_j,

with `f` a modular form of weight `2l` (`f = 1` at the cusp) and `g_k` of weight `2l + 2k`, written in the monomials
`E_4^a E_6^b`. The first `K + 1` coefficients of each row give linear equations for the coefficients of `f` and `g_k`
(`K` on the ladder 1, 2, 3, 5, 8, 12, 18, 25; the first `K` with a unique solution is used). The power-series solutions
of that equation are then compared with `Z(a)` through level 30, exactly. A disagreement would be an error of `Xi` or
of the code, not a property of the vector: the run stops. Result: all 696 selected vectors are
verified (`K` between 1 and 12, up to 12 components, `l` up to 50); for a vector with equal rows the equation has fewer
components than rows, and a failure at a small `K` is then not conclusive and the next `K` is tried.

## Step 5: the exclusion tests (`voaclass.stage_a.exclude`, `.weightone`)

The tests use what every unitary, strongly rational VOA `V` on the datum satisfies
(stage A applies its tests to one current algebra, and the coset condition is the theorem of Friedan, Qiu and Shenker).  `V_1` is a reductive Lie algebra `g = (+) g_j (+) u(1)^r` with positive integer levels
`k_j` (Dong-Mason); a list of simple ideals with levels and the rank of the centre is a *current algebra*.  Its coset
Virasoro algebra is unitary with `c' = c - c_Sug - r`, so `c' = 0`, `c' >= 1` or `c' = 1 - 6/(m(m+1))`, `m >= 3`
(`weightone.unitary_virasoro`); and the vacuum module has at least `need2` states of weight two (`dim g + dim S^2 g` per
ideal, minus `dim L(2 theta)` at level 1, the cross terms, the centre and the Virasoro vector; `weightone.need2`).  Three
tests, in this order:

1. **Current algebra** (`exclude.current_algebra`, `weightone.current_algebras`): with `n_1 = dim V_1 > 0` and `n_2` the
   coefficient of `q^2` of the vacuum row, no current algebra of dimension `n_1` has a unitary coset central charge and
   `need2 <= n_2`.  Levels above 64 are dismissed together, by `c' < 0` or by the bound at weight two (both `c_Sug` and
   `need2` grow with the level); a tail that neither dismisses means no exclusion.
2. **Second moment** (`voaclass.moments.second` with the exact `M_2` of step 1).  For `J` in a Cartan subalgebra of `V_1`
   normalised to `k = 12`, `Tr J_0^2 q^{L_0 - c/24} - E_2 chi` is a form in `M_2`; with the bounds `0 <= Tr J_0^2 <= 24 (h + n)
   dim` this is a linear system, from which follow (each by an exact dual vector) the interval of the Killing form, level
   bounds and the sl_2 moment conditions per simple type.  The vector is excluded when `n_1 > 0` and no reductive algebra of
   dimension `n_1`, rank `<= c` and Sugawara central charge `<= c` is left.
3. **Weight-one structure** (`exclude.weight_one`, `weightone.passing`): the first two tests on ONE current algebra.  The
   current algebras built from the simple ideals (with levels) and the centre that the second moments allow, of dimension
   `n_1`, with a unitary coset central charge and `need2 <= n_2`; none: excluded.  For a consistent vector this list is
   stored as `left`: **the current algebras left by stage A**, from which the exclusions of stage B start (they do not
   repeat these tests).  When the second moments leave some ideal undecided (a level whose sl_2 test is undecided, or
   levels without a proved bound) the test says nothing.

Result: of the 696 selected vectors, 13 are excluded by the current-algebra test, 70 by the second moment and 5 by the
weight-one structure (the vectors `B09-00272/1`, `B12-00057/1,1,1`, `B12-00061/0,0,3`, `B12-00084/1`, `B12-00200/0,0,1`);
608 are consistent.  Each excluded vector carries its certificate in
`selection.json`.  The vectors that the gluing test of step 3 drops (38) are not candidates only under the premise of that
test (Hypothesis "gluing", the partners, Dong-Mason).

**Cross-checks** (earlier tests of stage A; recorded for every vector as `cross_checks` in
`selection.json`, never deciding): the cheap current-algebra tests below exclude exactly the same 13 vectors, the
Lagrangian test none.

- **Current algebra, cheap tests.**
   - `L_{-1}` is injective on a module of positive weight and on the vacuum above level 0, so the dimensions of a row do
     not decrease (from level 1 on in the vacuum row).
   - With `n_1 = dim V_1 > 0`: every reductive algebra of dimension `n_1` with Sugawara central charge `<= c`, at every
     level (levels 1 to 64, and one entry for all levels above), is tested: (i) `c' = c - c_Sug` must be 0, `>= 1`, or in
     the unitary series `1 - 6/(m(m+1))`; (ii) the vacuum row must dominate the vacuum character of the affine VOA times
     `prod (1 - q^n)^-r` times the Virasoro vacuum character of `c'`; (iii) the lowest space of every row must be a sum of
     top spaces of integrable modules that can sit at that weight. The vector is excluded when every algebra fails; an
     algebra in the open tail of levels that passes (ii) keeps the vector. On an open tail, test (i) excludes only when
     `c' < 0` already at the first level of the tail, or, for a single open factor with `c' < 1/2` on the whole tail, when
     no level gives `c' = 0`; test (ii) is then run with the universal vacuum module and without the Virasoro factor,
     which is valid for every level of the tail.
   - The decomposition of whole rows into characters of the affine VOA (the branching linear program) is **not** part
     of stage A. It is used in stage B (`voaclass.moments.branching`).
- **Lagrangian algebra** (`c = 8` only in this window). For a Lagrangian algebra `A = (+) n_a a` of the datum (the Atlas
   condensation data, validated exactly: `n_0 = 1`, spin 0 on the support, invariant under conjugation,
   `(sum n_a d_a)^2 = D^2`), `V` extends to a holomorphic VOA of central charge 8, so `sum_a n_a chi_a = j^{1/3}`.

## Certified enclosures (`voaclass.stage_a.certified`)

Steps 2, 3 and 5 again, without trusting the fundamental matrices: their transformation law under `S` is only checked
numerically in step 1. Here `Xi` and `Xi'` give *proposals* only, and every conclusion is
proved from the transformation law of the unknown character vector itself by the certified bounds of `voaclass.vvmf.certify`
([vvmf.md](vvmf.md), "Certified upper bounds").

**Weight 0.** `V_0` = the holomorphic functions on the reduced rows with `F(-1/tau) = S' F(tau)` and
`F_j = sum_m a_{j,m} q^(Delta_j + m)`; a character vector is in `V_0` with `a_{0,0} = 1`. The proposal is the space `Xi P`
without the normalisation of the vacuum (`homogeneous_space`): its dimension `k`, `k` free principal positions (the vacuum
first when it can be one) and the basis `G_t` with value 1 at `t` and 0 at the other free positions. `certify.dimension_bound`
(`N = 40`, 384 bits; `N = 44`, 448 bits as a fallback) proves that `F -> (a_{t,0})` over the free positions is injective on
`V_0`; `certify.enclose` then gives, for every `F` in `V_0` with free values `f`,
`|a_{j,n}(F) - sum_t f_t G_{t,j,n}| <= sum_t |f_t| eps_{t,j,n}` through level 32, with `eps` the distance of the proposal
from the enclosure (a wrong proposal only makes `eps` large). The principal coordinates are coefficients, so `f >= 0`, and
the Virasoro multiplicities are affine in the free coordinates up to an error affine in them.

- *Box.* Every `x >= 0` of the polytope satisfies `A0 x <= b + dA x` (`A0`: the exact rows of the proposal; `dA >= 0`: the
  errors). A rational dual `y >= 0` with `y^T A0 = -v`, found for the exact rows (`voaclass.moments.lp`), gives
  `v.x >= -y.b - delta(y) U` with `delta(y) = max_t (y^T dA)_t` and `U >= sum x`, which comes from the same argument for
  `v = -(1, ..., 1)` (`sum x <= y.b / (1 - delta)`). A dependent coordinate is bounded by its exact part (the LP) and its
  error on the box of the free ones. Where the vacuum is not free (the empty spaces), a Farkas vector of the vacuum
  condition with `y.b + delta U < 0` proves the polytope empty.
- *Selection.* Every integer point of the box of the free coordinates is rejected when a multiplicity, a dependent
  coordinate or the vacuum condition has no admissible integer within its error, and accepted when every centre is an
  admissible integer and every error is below 1/2: the coefficients through level 32 are then the integers of the
  proposal. Anything else would stop the run (none occurs).
- *Gluing and the cheap tests* use only these integers, as in steps 3 and 5.

**Weight 2.** The proposal is the exact basis of `weight2.space`; `certify.dimension_bound` in weight 2 (`N = 20`, 320
bits) proves `dim M_2 <= d` with `d` free cells (exact pivots of the proposal, low levels first), and the enclosures give
the error of the proposal at every cell. For a vector, the free values of `T - E_2 chi` are bounded by `|E_2 chi| + 24 (h + n) d`
at their cells, so the *slack* of cell `(r, n)` is `sum_t (that bound) eps_{t,r,n}`. `voaclass.moments.second` runs with it
(argument `slack`): every equation of the test holds up to the slack of its cell, every inequality is loosened by it, the
interval of `t_1` is widened, the `sl_2` test fixes `alpha` up to a proved error and rejects a level only when no second moment
fits an interval of `T^H` (or the equations cannot hold) for every assignment of the free cells. With `slack = None` the
code is the exact test of step 5, unchanged (`tests/test_stage_a_certified.py`).

**Result** (`data/stage_a/certified.json`; the run finished on 2026-12-25). For all
542 data the certified run agrees with `selection.json` in every respect: the same boxes, the same 971 admissible points on
446 data, the same 38 dropped and 696 selected orbits, the same verdicts (608 consistent; 13 current algebra, 70 second
moment, 5 weight-one structure; 4 of the 38 dropped vectors are consistent); 93 data have an empty space or polytope. Every weight-0
bound holds with `kappa <= 10^-55.6` and every weight-2 bound with `kappa <= 10^-26.5`; the largest error of a certified
coefficient (through level 32, at a selected point) is `2.53e-10` and the largest slack of the second-moment test is
`1.95e-10`. So the list of candidates, the 107 data without candidate and the 88 exclusions of stage A no longer rest on the
fundamental matrices: the paper states them without any numerical input. About 2 hours on 2 to 3 cores (the data with 12 rows take a minute or more each).

**Certificates.** `data/stage_a/certificates.json` holds, for each of the 88 excluded vectors and of the 34 dropped vectors that fail a test on `V_1`, the full certificate:
for the current-algebra test every reductive algebra with the test it fails (not truncated), for the second moment the
Farkas and dual vectors with the constraints they combine, the level bounds, the `sl_2` rejection of every simple type and
level, and the slack table they hold with.

**The gluing test** (`voaclass.stage_a.holomorphic24`, `data/stage_a/gluing.json`). The 38 vectors are dropped because the
glued constant `N` is not on Schellekens' list. A much weaker theorem suffices: by Dong-Mason (Theorem 3 and (1.1) of
*Holomorphic vertex operator algebras of small central charges*) the weight-one Lie algebra of a holomorphic VOA of central
charge 24 is 0, abelian of rank 24, or semisimple of rank at most 24 with `h_i / k_i = (dim - 24)/24` for every simple ideal;
with positive integer levels this allows, for each of the 11 glued values `N` (488, 528, 600, 616, 648, 672, 840, 872, 876,
936, 1000), no algebra at all, while every non-zero value of Schellekens' list has one (the control). The file lists, for
each dropped vector, the partner, every matching with integral weight sums and its glued coefficients, the values `N` and
the empty lists.

```bash
python -m voaclass.stage_a.certified --jobs 3     # data/stage_a/certified.json, certificates.json (cache logs/stage_a/)
python -m voaclass.stage_a.holomorphic24          # data/stage_a/gluing.json
```

## The candidate list of the paper

`data/candidates.json`, the list that stage B and the paper work on, is the list of stage A with the same numbers
(`tests/test_stage_a_pipeline.py` compares the two files number by number), including the five removed vectors. It carries
two annotations that stage A does not compute (`known_theory`, `nrw_label`; `data.md`).

**Numbering.** Stage A does not number its vectors.  The candidates are numbered after stage B (`stage-b-viable.md`):
`data/stage_a/numbers.json` gives, for every number 1..596, the datum and the orbit representative `a` of its vector in
`selection.json`, ordered by rank, Atlas identifier, `n_1` and then by the list of their characters (in the Atlas order of
the simple objects, compared lexicographically), the order of the papers.  A vector of stage A that has no number is one of
the twelve that the tests of stage B exclude, named by its key `<Atlas identifier>/<a>`; `run.py` checks that these are
exactly the vectors without a number.  The five vectors that the weight-one structure removes are listed
under `removed` in both candidate files with their keys (`data.removed()`).  Of the arrangements of a vector (its images
under the automorphisms of the datum) the one whose list of characters is lexicographically smallest is stored
(`run.canonical_arrangement`).

**The current algebras left by stage A.** Three candidates keep exactly one current algebra, which stage B removes by
a further argument: No. 196 (`u(1)^7`, Heisenberg positivity) and the vectors `B09-00082/3,4` (`G2,4`) and
`B12-01183/1,2,0,0` (`B5,1`), both by branching through grade one.

**Dropped vectors.** The 38 vectors that the gluing test drops are in `data/stage_a/dropped.json`, in the layout of
the candidates and without a number; `key` = `<Atlas identifier>/<a>` names one. The weight-one tests are applied to them
too (`test`, and `left` when none applies): 34 fail, and the other four, `voaclass.exclusions.SURVIVORS`, are excluded
without a partner of central charge 24: `B12-00519/1,1,0` and `B12-00583/2,2,0` by branching, `B12-00579/1,1,1` by the
residue test, `B10-00303/0,1,2` by `voaclass.gluing24.evenspin`. So the list of 608 vectors does not need the gluing
test, and the paper does not use it. Two of them are also excluded by
arguments of stage B that do not use the partner at central charge 24 (`verification.md`):

- `B10-00303/0,1,2` (`c = 48/17`, `n_1 = 0`): with the simple-current extension of `D8,3` at `360/17` the glued constant is
  `N = 488` or `616`, neither on Schellekens' list; `voaclass.gluing24` excludes it by the embeddings of `so(16)` at
  index 3 into the holomorphic VOAs of central charge 24;
- `B12-00579/1,1,1` (`c = 156/35`, `n_1 = 14`): with `F4,1 x [SU(3)_2 x (E6)_2]/Z_3` at `684/35`, `N = 528`; `voaclass.gluing`
  excludes it with a host of central charge 16.
