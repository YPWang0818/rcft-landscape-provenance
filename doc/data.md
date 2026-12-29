# Data files

## `data/atlas/`

The input of stage A (`doc/stage-a.md`): the bosonic records of rank 1 to 12 of the Anyon Atlas download, one file per
rank (`bosonic-rank-RR-exact.json.gz`, the member of the download byte for byte, gzip-compressed), and `SOURCE.json`
(the download's name, size, sha256 and generation date; for every member its size, sha256 and number of records). A
record gives `S-hat = S / S_00` and the diagonal of `T` exactly (integer combinations of `E(a/b) = exp(2 pi i a/b)`),
the fusion rules (`fusionRules.lifts[0].coefficients`, `[i, j, k, N_ij^k]` with `i <= j`), the central charge modulo 8
(`identifiers.centralCharge`) and the Atlas properties (`propertiesAndRealizations`, e.g. `positiveDimensions` and the
realizations it names). Read with `voaclass.stage_a.atlas` (`records(rank)`, `data()`, `selection()`).

## `data/stage_a/`

The intermediate and final results of stage A (`doc/stage-a.md`).

| File | Content |
|---|---|
| `spaces.json` | for each of the 542 data: `rows` (the Atlas indices of the reduced rows: vacuum, self-conjugate objects, one of each conjugate pair), `h` (the lowest weight each row can have), `Lambda`, `s`, `chi`, `resonant` (`[n, i, j, value]`) of the fundamental matrix, how the exponents were chosen (`rule`, `attempts`), the eigenvalue multiplicities, the outcome of the exact Riemann-Hilbert equations, `residual` of the S relation, the principal `coordinates` and the `constraints` `C a + c0 = 0`; under `weight2` the same for the representation that gives the weight-two forms. Fractions are strings. Written by `python -m voaclass.stage_a.spaces`; verified again whenever it is read (`spaces.load`). |
| `partners.json.gz` | **input**: for 304 of the data, the known VOAs (and products of up to three, none holomorphic) on the complex conjugate datum at central charge `24 - c`: `names` (the factors), `c`, `row_map[m]` (the simple object of the datum, Atlas index, matched with module `m`; in a product the module index of the first factor varies slowest), `h[m]`, `rows[m]` (10 coefficients of the character of module `m`). 1340 partners. |
| `selection.json` | `summary` (the counts of `doc/stage-a.md`) and one record per datum: `coordinates`, `box` (`[lo, hi]` per coordinate, or `"empty"`), `points` (admissible integer points), `automorphisms`, `partners`, `dropped` (orbits that fail the gluing test: `a`, `orbit`, `n1`, the partner, the constants `N` found, `h` and `characters`), `vectors` (the selected orbits: `a`, `orbit`, `n1`, `mlde` = the check of step 4, `verdict`; for an excluded one `test` (current algebra, second moment, weight-one structure), `reason`, `certificate`; for a consistent one `left` (n_1 > 0: its current algebras left by stage A); `h` and `characters` for a consistent or numbered one). |
| `candidates.json` | the output of stage A: the consistent vectors with their frozen numbers (`numbers.json`; the arrangement with the lexicographically smallest list is stored). Fields as in `data/candidates.json` below (`atlas_id`, `atlas_name`, `rank`, `c`, `n_1`, `h`, `conjugate`, `characters` with 16 coefficients, `arrangements`), plus `coordinates`, `a` and, for `n_1 > 0`, `left`: the current algebras left by stage A (strings such as `"A1,8 + u(1)^1"`). `removed`: the five vectors that the weight-one structure excludes (named by `key`), with the test. The twelve consistent vectors that the tests of stage B exclude have `"index": null` and a `key`. |
| `numbers.json` | the numbers: one entry per number 1..596 with `atlas_id`, `a` (the orbit representative in `selection.json`) and `a_stored` (the coordinates of the stored arrangement). |
| `dropped.json` | the 38 vectors that the gluing test drops (they are not candidates): fields as in `candidates.json` without `index`, and `key` (`<Atlas identifier>/<a>`, the name `voaclass.data.candidate` accepts), `partner` (the first partner the vector does not glue with) `N` (the constant terms of the glued series), `test` (the weight-one test it fails, or null) and `left` (the current algebras left, when no test applies: four vectors, `voaclass.exclusions.SURVIVORS`). Two of them are excluded independently by `voaclass.gluing` and `voaclass.gluing24` (`verification.md`). |
| `certified.json` | stage A from certified enclosures (`voaclass.stage_a.certified`, `doc/stage-a.md`, "Certified enclosures"): `summary` and one record per datum: `weight0` (the certified bound on the space of weight-0 functions: `dim_bound`, the `free` principal positions, `N`, `J`, `y0`, `prec`, `kappa_log10`, `inv_norm`, `B`, `eta`), `box`, `points`, `rejected`, `automorphisms`, `vectors` (`a`, `orbit`, `n1`, `verdict`, `max_slack` of the second-moment test; `test`, `reason` for an excluded one), `dropped` (as in `selection.json`), `weight2` (the certified bound on the weight-two space, where the second-moment test runs), `max_error_rows` (the largest error of a certified coefficient through level 32), `comparison` (agreement with `selection.json`: `box`, `points`, `vectors`, `dropped`, `all`). |
| `certificates.json` | the proofs behind the 83 vectors stage A excludes: for each `atlas_id`, `a`, `test` and `certificate` — current algebra: every reductive algebra of dimension `n_1` with the test it fails (not truncated); second moment: the record of `exclude.second_moment` plus `proofs` (Farkas and dual vectors with the constraints they combine, as `[row, level, 'lo' or 'hi', value]`; level bounds; the `sl2` rejection of every simple type and level) and `slack` (the error table they hold with). |
| `gluing.json` | the certificate of the gluing test (`voaclass.stage_a.holomorphic24`): for each of the 38 dropped vectors `key`, `a`, `partner`, `partner_c`, `matchings` (every matching with integral weight sums, its glued coefficients from `q^-1` on and its `N`), `N` and `algebras` (for each `N`, the semisimple Lie algebras allowed by Dong-Mason's condition: all empty); `controls` (every value of Schellekens' list has an algebra). |

Names in `partners.json.gz`: `Xn,k` is the affine VOA of type `X_n` at level `k`; `.../<w>` its extension by the simple
current of weight `w`; `[A x B]/Z_n` a simple-current extension of a product; `Ex(...)` a conformal extension of the product
named; `Com_E8(...)` a commutant in `V_E8`; `M(p,q)` a Virasoro minimal model; `U1(n)` a rank-one lattice VOA.

## `data/candidates.json`

The 596 candidates: the consistent vectors of stage A (`data/stage_a/candidates.json`, `stage-a.md`) without the twelve that
the tests of stage B exclude (`stage-b-viable.md`), numbered 1..596 as in the paper, with two annotations (`known_theory`,
`nrw_label`). Top-level keys: `description`, `conventions`, `n_candidates`, `candidates`, `removed`. `removed` holds the 17
vectors without a number in the same layout, each with its `key` (`<Atlas identifier>/<a>`) and `removed` (the reason): the
twelve of stage B and five that stage A excludes by the weight-one structure (`voaclass.data.removed()`; `data.candidate(key)`
returns one).
One candidate:

| Field | Meaning |
|---|---|
| `index` | the number of the candidate (1..596; `data/stage_a/numbers.json`), as in Appendix A of the paper: by rank, Atlas identifier, `n_1`, then the list of characters |
| `atlas_id`, `atlas_name` | the modular datum in the Anyon Atlas and the realization the Atlas names (LaTeX, may be null) |
| `rank` | number of simple modules |
| `c` | central charge, a fraction as a string, `1 < c <= 8` |
| `n_1` | dimension of the weight-one space of the vacuum module |
| `h` | lowest conformal weight of each module (fractions as strings); `h[0] = 0` |
| `conjugate` | `conjugate[i]` is the index of the conjugate module |
| `characters` | `characters[i][n]` = coefficient of `q^(h[i] - c/24 + n)`, `n = 0..15`: the dimension of the subspace of weight `h[i] + n` |
| `arrangements` | number of distinct assignments of these characters to the simple objects, all related by automorphisms of the datum; one is stored |
| `known_theory` | a standard VOA with these characters, when the search identified one (else null) |
| `nrw_label` | cross-reference only: the label of the datum in arXiv:2308.09670 (null when it is not among its records) |

The modules are in the order of the simple objects of the Atlas record. Candidates are ordered by rank, Atlas
identifier, `n_1`.

## `data/modular_data.json`

The 542 modular data of rank 2..12 with positive quantum dimensions whose central charge in `(0, 8]` satisfies
`1 < c <= 8`. One datum:

| Field | Meaning |
|---|---|
| `atlas_id` | Anyon Atlas identifier |
| `rank`, `c` | rank and the central charge attached to the datum |
| `spins` | `h_i mod 1`, so `T = diag exp(2 pi i h_i)` |
| `fusion` | sparse fusion rules `[i, j, k, N_ij^k]` for `i <= j` (symmetric in `i, j`; omitted coefficients are zero) |
| `dimensions` | quantum dimensions as decimals, for orientation only |

S is not stored. It follows from the fusion rules and the spins:
the quantum dimensions are the Perron-Frobenius eigenvector of the fusion matrices and
`S_ab = D^-1 sum_c N_{a* b}^c theta_c d_c / (theta_a theta_b)`, `theta_a = exp(2 pi i h_a)`, `D = sqrt(sum d_a^2)`.

## `data/modular_data_rank12.json`

(Reproduced exactly from `data/atlas/` by `voaclass.stage_a.atlas`; `tests/test_stage_a_atlas.py`.)

The complete list of modular data of rank `<= 12` with positive quantum dimensions: the 614 data of Section 2 of the paper.
Provenance: the exact export of the Anyon Atlas (arXiv:2610.25439), bosonic records of rank 1..12, restricted to the records
with positive quantum dimensions (the category of modules of a unitary VOA has positive dimensions); spins from the diagonal
`T`, fusion rules as given (one lift per record), the central charge reduced to `(0, 8]`. Of the 614, 542 have rank `2..12`
and `1 < c <= 8` (`in_paper`; they agree with `data/modular_data.json` in rank, `c`, spins and fusion rules, checked by
`tests/test_data_rank12.py`); the other 72 are the datum of rank 1 (`B01-00000`, `c = 8`) and 71 data with `c <= 1` (43 with
`c < 1`, 28 with `c = 1`). Fields as in `data/modular_data.json`, plus `in_paper` and `global_dimension_squared` (the Atlas
expression for `D^2`, for orientation). Top-level `counts`.

Loader: `data.all_data_rank12()`, `data.datum_rank12(atlas_id)`, and `data.global_dimension_hits(target, prec)`: every datum
whose `D^2 = sum d_i^2` (quantum dimensions as proved balls, `quantum_dimensions`) overlaps a target ball. Use it for every
lookup "the unitary data of rank `<= 12` with this global dimension"; `all_data()` sees only the 542 of the paper.

## `data/exclusions.json`

The 10 excluded candidates and the twelve vectors that the tests of stage B exclude: `excluded` maps a candidate number, or
the key of a vector, to the label of the section of the paper with the argument that excludes it: `sec:branching`
(weight-one structure, Heisenberg positivity, branching through grade 1), `sec:residue`, `sec:fourth`, `sec:globaldim`.
The paper gives one argument per candidate. The appendix table of the paper marks the excluded candidates with a dagger.

## `data/classifications.json`

Exported from the working study (its classification records; no identifiers of that repository). One entry per identified
standard candidate (574): `status` (`classified` or `identified`), `n_voas` (number of isomorphism classes, or null),
`method` (the group of the argument used in the paper: T current-algebra theorems, L lattices, G gluing principle, R reduction
to a classified candidate, O orbifold methods, S explicit structure computations) and `other_methods` (further independent
arguments). Classified entries also carry `hypotheses` (the hypotheses the argument uses, in the notation of Table 9.1 of
the paper: `commutant` the hypothesis of Section 4,
`mtc` that of Section 9; a reduction inherits those of its target), `pending`
(true: the construction of the identification is not yet computed, mark P of Appendix B, so the classification shows at
most one VOA; false for all since 2026-12-07), `existence_hypotheses` (only Nos. 364, 550: the hypotheses that the existence of
the second VOA rests on, `commutant`; `hypotheses` is then that of the count "at most two", so the uniqueness count of the paper
is the number of classified entries with empty `hypotheses`) and, for reductions, `reduces_to` (the target candidate). Top-level keys: `description`, `method_groups`,
`hypotheses`, `pending`, `n_candidates`, `classifications`. The arguments themselves are not yet ported; they are described
in Section 9 of the paper.

## `data/partners.json`

The gluing partners of the candidates of method group G with hosts of central charge 8 and 16 (89 entries; exported once
from the classification records of the working study, no identifiers of that repository), read by
`voaclass.classify.gluing` ([classification.md](classification.md)).  Top-level keys: `description`, `fields`, `partners`.
Each entry: `index` (candidate), `host` (8: `V_E8`; 16: `V_E8+E8` and `V_D16+`; the table can hold hosts of central
charge 24 with fields of their own), `blocks` (the affine factors of the partner `W`, `"X_n,k"`), `generators` (the current
group of `W`: one integrable weight per block, Dynkin labels), `argument` (`gluing` or `alternative`), `uniqueness` (why a
matching Cartan datum is one conjugacy class of embeddings), and optionally `classes` (a datum of a shape of Minchenko's
Table 9: `reason`, the `classes` with the weight-one Lie algebra of each commutant and `excluded` for those the conformal
test removes, and a `caveat` for what is taken from the records without computation).

## `data/identifications.json`

For all 574 identified candidates of the standard kind: a vertex operator algebra with the characters of the
candidate, as a specification. Top-level keys: `description`, `conventions`, `n_identifications`, `pending`,
`identifications`. One entry:

| Field | Meaning |
|---|---|
| `index` | the candidate number |
| `kind` | the type of construction (see [identifications.md](identifications.md)) |
| `description` | a short name of the vertex operator algebra, when one was recorded |
| `spec` | the specification `{"kind": ..., ...}` that `voaclass.identify.build` turns into exact characters |
| `verified_on_export` | the specification reproduced the candidate's characters when the file was written |
| `alternatives` | further specifications recorded for the same candidate (99 candidates), each checked on export; isomorphism with the main one is not stated |
| `realizations` | only for the two candidates classified with two vertex operator algebras (364, 550): one item per isomorphism class, `{"description", "weight_one", "spec"}`; the first item has the `spec` of the entry; `weight_one` is the weight-one Lie algebra with the levels of its simple ideals (`"A1,1 + A1,7 + A1,8"`, `u(1)^d` for a centre), computed from the construction by `voaclass.identify.verify_two` |

A commutant specification (kinds `e8_commutant`, `e16_commutant`) may carry `"within": [{"copy": c, "simple_roots":
[[8 root coordinates], ...], "rep": {"e": [...], "f": [...]}}]` (`rep` optional). It does not change the characters
(they depend only on the Cartan datum); it fixes the subalgebra itself where the Cartan datum does not, for the
computation of the weight-one algebra (`voaclass.commutants.weight_one`): the projection of the subalgebra to copy
`c` of `E8` lies in the regular subalgebra with these simple roots, and with `rep` the roots form a chain
beta_1..beta_(n-1) of a regular `sl_n` and the subalgebra is the image of the representation on `C^n` given by the
`n x n` integer matrices of the simple root vectors `e_i`, `f_i` (in the order of the factors and their simple roots).
Used by both realizations of No. 364 (the two classes of `sl3` of index 6 in `e8` with W(E8)-conjugate Cartan data)
and by No. 570 (copy 1: the `sl3` of index 3 as the image of `3 + 3 + 3` in a regular `A8`, centralizer `D4,1`).

`pending` lists identified candidates whose construction is not yet given as a specification; it is empty since
2026-12-07 (the last six, Nos. 6, 33, 35, 39, 93, 374, now have specifications). The 12 exotic candidates and the 22 excluded ones have no entry.

## `data/classify/structure/<n>.json`

The shipped records of group S of the classification (`voaclass.classify.structure`, [classification.md](classification.md)),
one per candidate argument: 78 (also used by 375, 376, 549), 135, 328, 578.  Common fields: `index`,
`argument`, `description` (the setting, the bases and variables the strings refer to).  Rationals are strings.

| File | Fields |
|---|---|
| `135.json` | `labels_index_15` (weighted Dynkin diagram, E7 Bourbaki order), `c_b`, `neutral_states`, `groebner` (reduced lex basis in `t0..t4`), `solutions` (`b`, `rational`, `kernel`, `spectrum`) |
| `578.json` | `frame` (four pairs of simple roots of orthogonal `A2` in E8, Bourbaki order), `expected`: Groebner bases and solution counts per gauge of stages 1 and 2, the solutions `b`, `a` |
| `328.json` | `spectrum_b` (of the partner's Virasoro vector on `sp6`), `expected`: direction norms, Groebner bases and counts per gauge, the `b` solutions, `e` and its spectrum |
| `78.json` | `diagonal_factor`, `types`, `groebner_CCC`, `vacuum_C`, the generated dimensions |

`searches.json`: the results of the searches for Nos. 198, 368, 369 (`voaclass.classify.searches`), one entry per search: the number of
classes and of distributions (`list`: table, unknowns, distributions, not empty), the normalization and the solution.

Polynomials are lists of terms `[variable indices with multiplicity, "p/q"]`.

## Loader: `voaclass.data`

| Function | Returns |
|---|---|
| `candidates()`, `candidate(n)` | all candidates / the candidate with number `n` |
| `datum(atlas_id)`, `all_data()` | one modular datum / all of them |
| `fusion_tensor(d)` | `N[i][j][k]` as nested lists |
| `conjugation(d)` | the permutation `i -> i*` (from `N_{i j}^0`) |
| `quantum_dimensions(d, prec)` | balls containing the Perron-Frobenius vector: Newton iteration, then one Krawczyk step that proves the box contains exactly one solution |
| `modular_S(d, prec)` | S as rows of complex balls, from the balancing equation |

`tests/test_data.py` checks `S^2 = C`, symmetry of S and `(S T)^3 = S^2` on sample data, and that the weights and
the conjugation of every candidate agree with its datum.
