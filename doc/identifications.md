# Identifications (`voaclass.identify`)

An identification exhibits a vertex operator algebra whose simple modules have exactly the characters of a candidate.
`data/identifications.json` gives the construction as a specification; the code turns it into exact characters and
compares.

```python
from voaclass import identify
identify.build(spec, n)       # [(h, [a_0, ..., a_{n-1}]), ...] for every simple module
identify.verify(index, n=16)  # {"candidate", "kind", "identified", "coefficients", "modules", "depends_on", "datum",
                              #  "conditional_on", "seconds"}
identify.conditions(index)    # the hypotheses that the identification uses
identify.datum_argument(index)   # "exact", "category of U, exact", "commutant, exact", "dual pair, exact",
                                 #   "mirror extension, exact", "gluing, exact" or "Atlas": why the algebra lies on the candidate's datum
identify.inner_conditions(spec)  # for U // G (G inner): conditions (i)-(iv) of thm:innerorb, computed or where argued; None if one fails
identify.inner_parent(index)     # for U // G (G inner): the conditions, U, its datum computed and matched with the record
                                 #   ("bijection": U's modules -> simple objects), the candidate of U
identify.commutant_parent(index) # for Com_H(A), H a holomorphic lattice VOA (or a product with one): (D), rationality, the
                                 #   reversed datum of the double commutant W computed and matched ("bijection")
identify.special_parent(index)   # Nos. 376, 549, 454 (Lemma dualpairs), 410 (mirror extension), 601 (gluing): the datum of
                                 #   the paper's construction computed and matched, with the conditions
identify.levels_argument(index)  # why equality on 16 coefficients is equality of functions
```

End to end: `python -m voaclass --identifications` builds all 574 specifications, compares each with its candidate on
16 coefficients and prints a summary by kind and by hypothesis (about 40 s on one core).  With candidate numbers it runs
only those.

## What an identification establishes

| `datum_argument` | Candidates | Why the algebra has the candidate's datum | Hypotheses |
|---|---|---|---|
| exact | 413 | products of known blocks and their simple-current extensions, without fixed points or with one fixed point of a group of order 2: the matrix `S` is computed in balls, its Verlinde coefficients are isolated integers, and the datum is matched (`voaclass.standard.modular`) | none |
| category of U, exact | 15 | an orbifold `V = U // G` by inner automorphisms has the braided category of `U` (`thm:innerorb`(b)), once the conditions of the theorem hold (`inner_conditions`, below); `U` is a simple-current extension covered by the row above, its datum is computed and matched with the candidate's record by fusion rules and twists only (`modular.on_record`; the characters of `V` and `U` differ); the modules of `V` are labelled through this bijection and `M -> N(M)`, not by `unique_by_twists`; then the graded dimensions single out the candidate as for "Atlas". Nos. 78, 147, 160, 197, 198, 268, 310, 368, 372, 374, 375 (`A1,1` times No. 78), 400, 501, 517, 585, with `U` = Nos. 77, 146, 162, 200, 200, 267, 312, 370, 371, 371, 371, 396, 490, 502, 573 | none |
| commutant, exact | 45 | a commutant `V = Com_H(A)` in a holomorphic lattice VOA: with condition (D) (`commutants.analyse`: (N1)-(N3) on every multiplicity space, so `Com_H(V) = W`) and `V` strongly rational, `Rep(V)` is `Rep(W)` with the braiding reversed (`prop:commutantmodules`(b)); `W = Ex_G(A)` is covered by the first row, its datum is computed, reversed (twists conjugated, fusion rules kept: `modular.reversed_datum`) and matched with the record (`identify.commutant_parent`). Nos. 248 (`A1,1` times No. 39) and 600 (No. 75's construction times `G2,1`) as products (`modular.deligne`; a factor `ref` contributes the record of its candidate when that candidate's datum argument is exact) | none; 10 "commutant" (Nos. 89, 133, 159, 250, 327, 332, 491, 550, 551, 582) |
| dual pair, exact | 3 | Nos. 376, 549 (in the VOA `X` of No. 78) and 468 (in `X = Ex(E7,1 x A1,5)`): `Rep(C) = Rep(A)^rev x Rep(X)` (`lem:dualpairs`(a)); the reversed datum of `A` (`A1,1`, `G2,1`, `Ex(A1,8)`) times the datum of `X` (through `U = G2,3`, `inner_parent(78)`; resp. `modular.datum`) is matched with the record (`identify.special_parent`) | none |
| mirror extension, exact | 1 | No. 398: `Rep(V') = Rep(G2,5)` (`sec:mirror`), the datum of `G2,5` computed and matched with `B12-00200` | "commutant" |
| gluing, exact | 1 | No. 584: the category of the glued algebra is the product of the two centralizers (`(I4)(a)`); their fusion rules (Verlinde) and twists, `standard.gluing.glued_datum`, matched with `B12-01261` | none |
| Atlas | 96 | rank, central charge and twists single out one record of the Atlas; then the graded dimensions known for the algebra single out the candidate among the vectors on that record | completeness of the Atlas; No. 570 also "commutant" |

The hypothesis "commutant" (`identify.COMMUTANT`: 89, 133, 159, 253, 330, 335, 410, 505, 564, 565, 584, 599) is that the
commutant in question is C_2-cofinite; the paper's section on the hypotheses gives the statement.  It is independent of the
datum argument: of the twelve, eleven need no Atlas (the ten commutants of "commutant, exact" and No. 398), No. 570 keeps it.

**Theorems of the paper that replaced hypotheses** (2026-12-25).

- *Inner orbifolds* (Section 4, `thm:innerorb`): for a finite group `G` of inner automorphisms with a multiplicative choice
  of sectors, all of integral twist, `U // G` is a VOA on the datum of `U`, with the listed modules. The
  code checks type 0, that `g^n = 1` on every module, a one-dimensional vacuum space, and the characters. For the Klein
  four-group the anomaly is detected on the three cyclic subgroups, for the `S_3` of No. 374 on its Sylow subgroups.
  Where the datum of `U` is computed exactly (15 candidates, `datum_argument` "category of U, exact"), the identification
  uses no hypothesis. Nos. 217 and 336 keep *atlas*: the fixed orbits of their `U` are outside the
  exact computation of the datum (`modular.datum` covers at most one fixed orbit, of a group of order 2, as for the `U`
  of Nos. 160, 310 and 487): No. 218 (`U` of No. 217) has a fixed orbit of a group of order 3, No. 335 (`U` of No. 336)
  two fixed orbits.

  *Where the conditions of `thm:innerorb` are checked.* The label "category of U, exact" is given only when
  `identify.inner_conditions` passes (`inner_parent` returns `None` otherwise, and the candidate falls back to "Atlas");
  the label is about the datum, the characters are `verify`'s. What `inner_conditions` computes and what it leaves to the
  paper (its result says so per condition):

  | group | (i) sectors form the group | (ii) type 0 | (iii) anomaly on cyclic subgroups | (iv) unitarity |
  |---|---|---|---|---|
  | cyclic (78, 147, 197, 198, 268, 372, 394, 503, 571; 375 through No. 78) | computed in the paper's form: `U` has a state of charge `-n K` and weight `n^2 K / 2` (`inner.refined_modules`), so `Delta(nx)U = U`; also `g^n = 1` on every `U`-module (`inner.sectors`) | computed: `n K / 2` integral (`inner.sectors`) | empty | computed: the blocks are affine or minimal models, `x` in the affine blocks (the paper's criterion) |
  | Klein four-group (160, 313, 373, 501) | computed: the datum of `U` (`modular.datum`) has the vacuum as its only invertible object, so Lemma `lem:sectors` applies | computed: the rotation by pi has type 0 and order 2 (`inner.sectors`, `inner.klein_fixed`: levels on `S` sum to a multiple of 8, `SO(3)` acts); the other two involutions are conjugate (paper) | paper (Kunneth) | paper (lemma on `U^K`) |
  | `S_3` (380) | computed: the `G2` blocks of `g` have one invertible object (Lemma `lem:sectors` there), `G` acts trivially on the other blocks and `U` is a product; the sign-character sectors there are the paper's choice | computed: orders 3 and 2 and type 0 of `g`, `w` (`inner.sectors`) | paper (Sylow subgroups) | paper (`prop:unit380`) |

  `tests/test_identify.py` checks the single invertible object of the four Klein `U`, refuses a Klein group on
  `Ex(A1,8) x A1,1` (a second invertible object; its characters are still built) and a cyclic `g` not of type 0, refuses
  every change of one fusion coefficient of the computed datum of `U` (Nos. 78, 160) with the twists kept, and refuses
  every other record of the same rank for the `U` of Nos. 160 and 487 (fixed points) at the comparison of twists and
  fusion rules.
- *No. 549* (Section 9, `prop:g2`): the commutant of `G2,1` in the VOA of No. 78; `tests/test_identify.py` checks that each
  character of No. 78 decomposes in exactly one way into characters of `G2,1` and No. 549.
- *Commutants, dual pairs, the mirror extension and the gluing of No. 584*: the datum is computed from the
  category that the paper's proposition or lemma gives for the construction, so these 50 identifications use no Atlas.

  | route | the category | computed by `identify` | argued in the paper |
  |---|---|---|---|
  | commutant, exact (45) | `Rep(W)` reversed (`prop:commutantmodules`(b)) | (D) by `commutants.analyse` (raises `Inconsistent` unless (N1)-(N3) hold for every label); `W` in `modular.datum` (no fixed points, or one fixed orbit of a group of order 2); the reversed datum on the record; the central charge `c(H) - c(W)` | strong rationality: Theorems `thm:centralizer`, `thm:cosetchain` (the conformal subalgebra is checked by `commutants.generators`, `tests/test_identification_proofs.py`) or Hypothesis commutant |
  | dual pair, exact (376, 549) | `Rep(A)^rev x Rep(X)`, `X` the VOA of No. 78 with `Rep(X) = Rep(G2,3)` | `inner_parent(78)` (the conditions of `thm:innerorb`, `U`'s datum); no simple `A`-module but `A` of integral weight (so `A = Com(C, X)`); every simple `A`-module has a non-zero multiplicity space in `X` (`orbifolds.commutant.commutant_modules`) | `C` strongly rational: (I6)(e) for `A1,1`, `prop:g2` for `G2,1`; `A` unitary |
  | dual pair, exact (468) | `Rep(Ex(A1,8))^rev x Rep(X)` | the A1,8-modules of integral weight are `L(0)`, `L(8)`, and `L(8)`, `L(2)` occur in `X` (`orbifolds.direct.commutant_468`, "occurs_in_H"); both data by `modular.datum` | the other modules of `Ex(A1,8)` by closure under fusion (McRae); `C` strongly rational (`prop:468`) |
  | mirror extension, exact (410) | `Rep(G2,5)` | the datum of `G2,5` on `B12-00200`, `c(V') = c(G2,5)` | the chain of `sec:mirror`, with Hypothesis commutant |
  | gluing, exact (584) | the product of the two centralizers ((I4)(a)) | `standard.gluing.glued_datum`: centralizers closed under fusion, the product on the record for every gluing with the candidate's characters | the braid-reversed equivalence of the Ising parts ((I4)(b)) |

  Not covered, so they keep *atlas*: Nos. 261 and 570 (their `W` has fixed points outside `modular.datum`: a fixed orbit
  in a group of order 4, resp. two fixed orbits with stabilisers of order 3 in a group of order 6); the four extensions with a commutant factor (504, 511, 513, 520: the
  first route with a commutant as a block is not in the paper); No. 584's recorded coset (its strong rationality is not
  established; the gluing gives the datum). `standard.gluing.glued_datum` places the other gluings (33, 254, 259, 305, 562)
  on their records as well; the identifications use it for No. 584 only.
  `tests/test_identify.py` refuses: the datum of `W` not reversed, every other record of the rank (Nos. 35, 89, 108, 167),
  (D) failing, rationality not established, a fusion coefficient of `W` changed; the dual-pair products without the
  reversal, No. 376's datum on No. 549's record, `G2,4` on `B12-00200`, a subalgebra with a module of integral weight
  (A1,4 for No. 376), No. 454 without `L(8)` in `X`; No. 584's product on the conjugate record of No. 578.
- *No. 310*: the second vector on its datum, `B10-00303/0,1,2`, is excluded (Section 7, `prop:b10`; `voaclass.gluing24.evenspin`).

**Unitarity of all modules** is proved in the paper (Section 4, "Unitarity"): lattice orbifolds and No. 237 by Lam, Dong-Lin and Gui, Nos.
492 and 493 by a dual pair in a lattice VOA of rank 7, No. 374 in Section 9. The matrix `S` on a fixed point (Nos. 259, 578) is computed there too.

`verify` compares the multisets of (lowest weight, n coefficients). Equality on these coefficients gives equality of
the character vectors when both are vector-valued modular functions for the same representation (Lemma 2.1 of the
paper: the principal part determines the function).

## Several constructions for one candidate

`data/identifications.json` gives one specification per candidate (`spec`) and, for 99 candidates, further
specifications recorded for the same candidate (`alternatives`, 330 in all): other routes to a vertex operator algebra
with the same characters, for instance a simple-current extension that is also a commutant in `V_E8`. Each was checked
against the candidate when the file was written. Whether an alternative gives an algebra isomorphic to the main one is
a question of classification and is not recorded here. `identify.verify(index, alternatives=True)` builds them too;
`python -m voaclass --identifications` reports how many are reproduced. At present 194 are reproduced by this package,
132 need building blocks that are not implemented (mostly steps of the kind `coset`, and the kinds `e8_cyclic` and
`explicit_datum`), and 4 (two each for candidates 145 and 290) do not build as specified.

## Candidates with two vertex operator algebras (364, 550)

The classification (paper, Section "The two candidates with two VOAs") finds exactly two vertex operator algebras on
each of these candidates. Both are recorded in the entry as `realizations` (format in [data.md](data.md)); the first is
the `spec` of the entry. `identify.verify_two(index)` builds each realization, compares it with the candidate on 16
coefficients, computes its weight-one Lie algebra from the construction (`voaclass.commutants.weight_one`, below),
checks its dimension against the coefficient of q in the vacuum character, and checks that the weight-one algebras
differ; the levels of the simple ideals are invariants of the algebra (paper, Lemma "levels"), so the realizations are
pairwise non-isomorphic. Result (about 0.5 s for 369, 2 s for 564; `tests/test_two_voas.py`):

| No. | realization | V_1 |
|---|---|---|
| 364 | `Com` in `V_E8 (x) V_E8` of `A1,1 x A5,1 x A2,7` (extended by `(1, w5, 7 w1)`), the `sl3` of index 6 in the regular `A5 + A2` of the second `e8` | `A1,1` |
| 364 | the same, the `sl3` of index 6 by its adjoint representation in the regular `A7` of the second `e8` | `A1,16` |
| 550 | `Com` in `V_E8 (x) V_E8` of `G2,3 x G2,1`, `G2,3` diagonal with indices 2 and 1 | `A1,1 + A1,7 + A1,8` |
| 550 | `Com` in `V_D16+` of `G2,3 x G2,1` acting on `C^32 = 7 x C^3 + 7 + C^4` | `A1,1 + A1,1 + A1,14` |

The two realizations of 369 have W(E8)-conjugate Cartan data, hence the same characters; they are told apart by the
subalgebra itself, which the entry `within` of the specification fixes. What is computed is existence: two explicit
subalgebras whose commutants have the characters of the candidate and non-isomorphic weight-one algebras. That
there are no others (the enumeration of embeddings, under Hypothesis 9.1) is argued in the paper and not computed here.

## Kinds

| Kind | Sub-package | Candidates | Construction | Status |
|---|---|---|---|---|
| `catalogue` | `standard` | 260 | tensor product of named standard algebras | done: 260 identified |
| `sce` | `standard` | 194 | simple-current extension of a product of blocks | done: 194 identified |
| `explicit` | `standard` | 12 | extension of a product given by its list of modules (gluing) | done: 12 identified |
| `vl_plus`, `lattice_orbifold`, `lattice_s3`, `e8_s3` | `lattices` | 19, 10, 3, 3 | orbifolds of lattice vertex operator algebras | done: 35 identified |
| `e8_commutant`, `e16_commutant`, `d16_commutant`, `ambient_commutant`, `coset` | `commutants` | 14, 17, 1, 1, 13 | commutants of affine subalgebras in holomorphic lattice vertex operator algebras | done: 46 identified |
| `inner_orbifold`, `so3_orbifold`, `s3_orbifold`, `fixed_point_subalgebra`, `orbifold_commutant`, `mirror_extension`, `u1_coset_extension`, `sl3_parafermion_extension` | `orbifolds` | 11, 4, 1, 2, 2, 2, 1, 1 | orbifolds by inner automorphisms and special extensions | done: 24 identified |
| `product` | (`identify`) | 3 | tensor product of specifications | done |
| `ref` | (`identify`) | inside other specifications | the algebra identified with another candidate; its characters are read from the data file | done |

A section per sub-package is added when it is completed.

## `standard`: products, simple-current extensions, explicit gluings (466 candidates)

**Blocks** (`blocks.py`): affine algebras `"A1,3"`, `"G2,2"`; Virasoro minimal models `"M(5,4)"`; lattice algebras
`"U1(2N)"` for the lattice sqrt(2N) Z and `"Lattice[[..]]"`; parafermion algebras `"PFk"`; the two three-state Potts
algebras `"Potts3"`, `"TriPotts3"`. Their modules, weights, characters and simple currents are known in closed form;
characters are exact lattice sums.

**`sce`**: `{"blocks": [key, ...], "generators": [[J_1, ..., J_r], ...]}`. The simple-current extension of the product
of the blocks by the group generated by the listed simple currents, one label per block. Computed
(`extension.py`): the group, that all its elements have integral weight, the orbits of trivial monodromy, the
stabilisers, the characters as sums over orbits. An orbit with stabiliser of order s gives s modules with the same
character; they are not constructed individually. Quoted: existence and uniqueness of the extension (Dong-Li-Mason;
Carnahan), strong rationality and the modules (Yamauchi; Huang-Kirillov-Lepowsky).

**`catalogue`**: `{"models": [name, ...]}`. A tensor product of named algebras; each of the 65 names that occur is
translated into blocks and generators (`catalogue.py` holds the table) and built by the same code.

**`explicit`**: `{"blocks": [...], "modules": [...], "gluing": {...}}`. An extension given module by module: each
module is a list of terms `[[label per block], multiplicity]`. A block may be a nested specification; for a
`ref` block the label is the position of the module in `data/candidates.json`. The characters are evaluated from the
module list. The field `gluing` records the equivalence along which two factors are glued (kernels, the map between
subcategories and what was checked about it); for the Ising and
Fibonacci gluings (33, 257, 262, 308, 576, 601) `voaclass.standard.gluing.verify(n)` recomputes everything from the matrices `rho(S)` of the
two factors: closure, twists, the splitting of the centraliser, and the characters; `gluing.glued_datum(n)` also matches the
product of the two centralisers (the category of the glued algebra, (I4)(a)) with the record by fusion rules and twists (used for
No. 584: `identify.datum_argument` "gluing, exact"). For 134 and 595 the equivalence is a theorem of the paper. `explicit.check(spec)` tests that the module list is consistent and
recognises when it is a simple-current extension (the five specifications with a `ref` block).

**Not established**: the modular datum of the constructed algebra (only weights and characters are compared, as
multisets), which module is which simple object when characters coincide, and uniqueness.

Tests: `tests/test_standard.py` (about 560 tests, 2 s).

## `lattices`: orbifolds of lattice vertex operator algebras (35 candidates, under 1 s in total)

| Kind | Specification | Construction | Quoted |
|---|---|---|---|
| `vl_plus` | `{"gram": G}` | `V_L^+`, the fixed points of the lift of -1 on the lattice algebra of the even lattice with Gram matrix `G` | the list of its modules (Abe-Dong), rationality (Abe; Dong-Jiang-Lin) |
| `lattice_orbifold` | Gram matrix, an isometry `g0` as an integer matrix on coordinate columns, an inner twist `beta` in the lattice basis as `"p/q"` strings | the fixed points of `g = exp(2 pi i beta(0)) g0^` | existence and rationality of cyclic orbifolds (Miyamoto; Carnahan-Miyamoto), the modules (Dong-Ren-Xu; Dong-Li-Mason) |
| `lattice_s3` | Gram matrix, two isometries, optional `beta_tau`, `beta_sigma` | the fixed points of a group S_3 of lifted isometries | Carnahan-Miyamoto; Dong-Ren-Xu |
| `e8_s3` | `{"sigma": class of order 3, "tau": class of order 2}` | the fixed points in `V_E8` of an S_3 of inner automorphisms | Carnahan-Miyamoto; Dong-Ren-Xu; Dong-Ng-Ren |

**Method.** Characters are built from theta series of lattice cosets. No lattice vector is enumerated one by one in
large rank: the lattice is split into orthogonal sublattices of finite index and the coset theta series of the pieces
(rank at most 3, summed over a box) are convolved (`theta.py`); signed and root-of-unity-weighted sums are theta
series of congruence sublattices.

**Computed and inferred.**
- `vl_plus`: all characters of the quoted module list are computed from `L*/L`, its 2-torsion and coset theta series.
- `lattice_orbifold`, `lattice_s3`: the untwisted sectors are computed. Twisted modules are not constructed: their
  number per theta class and the multiplicity of the ground states are inferred from the S-transform of the untwisted
  traces together with an equal-quantum-dimension argument. Checked: the multiplicity is an integer, the module count,
  and three identities (the isometry -1 gives `V_L^+`; the identity gives a sublattice algebra; exchanging the two
**Candidates 6, 33, 93** (computed 2026-12-07). 6: `E6,1 x TriPotts3` extended by the Z_3 current
`(omega_1, (0, 1))` of weight `2/3 + 4/3` (kind `sce`; `TriPotts3 = L(6/7, 0) + L(6/7, 5)`, its current `(0, 1)` one half
of the fixed point `L(6/7, 4/3)`), three modules. 33: `F4,1 x M(6,5)` glued along the Fibonacci subcategories
`{0, 26}` and `{(1,1), (3,1)}` (`3/5 + 7/5 = 2`; kind `explicit`, gluing record with `C_rank` 2, which suffices), the five
modules `1 x (1,s) + 26 x (3,s)`. 93: `A2,5 x A2,1` extended by the current `((5,0), (1,0))` of weight `5/3 + 1/3`
(kind `sce`; no fixed points), seven modules.

  summands of `A1 + A1` gives sl_2 at level 2 times the Ising model).
- `lattices.choices.momenta(spec)`: every distribution of the twisted modules over the momentum classes is tried against the 542 data; only
  392, 494, 495, 496 have more than one multiset of weights (three each), and only the candidate's is on a datum.
- `lattices.choices.lift_relations(spec)`: the lifts of sigma and tau generate S_3 (phases on a basis of the lattice).
- `e8_s3`: the existence of the subgroup S_3 with the given classes is not computed; `e8.principal_s3_classes` confirms
  three of the pairs of classes from the principal SO(3) of `A2`, `A4`, `E6`.
- The +/- labels of eigenspaces depend on the choice of lift; only the multiset of characters is meaningful. No
  S-matrix or fusion rules are computed.

**Cross-checks in the tests.** `V_{A2}^+` is sl_2 at level 4; `V_{E8}^+ = V_{D8}`; the classes (3B, 2B) give
`V^+_{E6+A2}` and (3A, 2B) give so(9) at level 2. Tests: `tests/test_lattices.py` (66 tests, 2 s).

## `orbifolds`: inner orbifolds and special extensions (24 candidates, 4 s in total)

| Kind | Construction | Quoted, not computed |
|---|---|---|
| `inner_orbifold` | the orbifold of a simple-current extension `U` of affine algebras by `g = exp(2 pi i h_0)`: the sum over `j` of the `g`-invariant parts of the twisted sectors `Delta(j h) U` (Li) | existence of the cyclic orbifold (Carnahan-Miyamoto; Miyamoto); the type-0 condition (van Ekeren-Moeller-Scheithauer); that it has the module category of `U` (argued: `g` is inner) |
| `so3_orbifold` | the orbifold by the Klein four-group of rotations by pi about three orthogonal axes, acting on `sl_2` factors; characters `(3 N_2 - chi)/2` from the toral `Z_2` orbifold | that the anomaly-free orbifold has the module category of `U` (an assumption); D_3 and A_4 give the same characters and are not implemented |
| `fixed_point_subalgebra` | the fixed points of an involution (inner on an affine factor, the lift of -1 on a rank-one lattice) of a simple-current extension | Carnahan-Miyamoto; Dong-Ng-Ren; which twisted lattice module goes with which orbit is not determined, only the count is checked |
| `orbifold_commutant` | the commutant of an affine subalgebra in an inner orbifold, by the Weyl-Kac denominator | the dual pair and rationality (argued) |
| `mirror_extension` | `C = Com(sub, big)`, extended along a conformal extension of `sub`, glued with it | the mirror extension theorem (Xu; Dong-Jiao-Xu; Lin); the conformal embedding is solved from characters and checked to 30 terms |
| `u1_coset_extension` | a `Z_m` extension of the Heisenberg coset of `C3,3` | the skew Howe duality argument; rationality of the coset (Creutzig-Kanade-Linshaw-Ridout with Carnahan-Miyamoto) |
| `sl3_parafermion_extension` | the `Z_7` extension of the `sl_3` parafermion algebra at level 7 | rationality of parafermion algebras (Dong-Ren; Arakawa-Lam-Yamada) |

**Method.** Characters of affine modules refined by an element of the Cartan subalgebra (`refined.py`): the Weyl-Kac
numerator over the denominator, specialised along an integer linear form after dividing by the Weyl denominator of
the roots the form kills, computed as one power-series division in FLINT.

**Specification conventions.** `"h": {block: [s, n]}` means `(h, alpha_j) = s_j / n` for the simple roots in Bourbaki
order, long roots of norm 2 (for G2, `alpha_1` is short). `"coroots"` of a subalgebra are linear forms on the Dynkin
labels of the base and may be rational. The inner orbifold needs `g^n = 1` on every module of `U`, not only type 0;
otherwise some sector is empty and the code raises (example: rotation by pi on `A1,8` itself, which is fine on its
extension by `L(8)`).

**Direct constructions** (`direct.py`). The paper describes Nos. 237 and 454 by other constructions than the data file:
`direct.permutation()` computes `(G2,1 x G2,1)^{S_2}` and `direct.commutant_468()` the commutant of the diagonal `A1,8` in
`Ex(E7,1 x A1,5)`; both give the characters of the candidate (454: 14 coefficients).

**Inferred.** For `so3_orbifold`, the copies over a fixed point: their common character is the average when
`h - c/24 > 0`, and an order-3 argument at exponent 0 (candidate 310). All 24 identifications are recorded as argued.

**Candidate 374** (`s3_orbifold`, 0.1 s). `U = A1,1 x G2,3`, `g = exp(2 pi i x_3(0))` with `(x_3, alpha_1) = 1/3`,
`(x_3, alpha_2) = 0` on G2 (the element of candidate 78, centralizer `sl3`), and `w = (-1) x n_0` with `n_0` the involution
of G2 lifting -1 of the Weyl group, conjugate to `exp(2 pi i x_2(0))`, `(x_2, alpha_2) = 1/2` on G2 and `(x_2, alpha) = 1`
on A1 (the centre of SU(2), trivial on `A1,1`, -1 on `L(1)`). Both cyclic subgroups have type 0 (`kappa = 2` for each;
G2,3 alone with `x_2` is not of type 0, which is why the A1 component is needed). The orbifold contains
`A1,1 x U~^sigma` with `U~ = G2,3 // <g>` (candidate 78, `U~_1 = so(8)`) and `sigma` the involution of `U~` induced by `w`;
`U~^sigma = G2,3^{S_3} + G2,3(g)^{<g>}` has character `1 + 13 q + 84 q^2 + ...`, so `sigma` is the outer involution of
`so(8)` with fixed algebra `so(3) + so(5)` (the only involution of `so(8)` with a 13-dimensional fixed algebra). The
twelve modules agree with the candidate; `n_1 = 24 = 3 + 13 + 8`.

Tests: `tests/test_orbifolds.py` (79 tests, 8 s).

## `commutants`: commutants in holomorphic lattice vertex operator algebras (46 candidates, 6 s in one process)
| `s3_orbifold` | the orbifold by `S_3 = <g, w>`, `g` inner of order 3 and `w` an involution inverting it, on G2 blocks (the lift of -1 of the Weyl group of G2); characters `chi(N_2) + (chi(N_3) - chi)/2` from the two cyclic orbifolds, the count of the commuting pairs of S_3 | that the anomaly-free orbifold has the module category of `U` (the inner orbifold hypothesis for S_3) |

**Construction.** `V = Com_H(A)` for an affine subalgebra `A` of a holomorphic lattice vertex operator algebra `H`
(`V_E8`, `V_E8 (x) V_E8`, `V_D16+`, a Niemeier lattice). The subalgebra is given by its Cartan datum, the images of the
simple coroots in the lattice. For `coset` and `ambient_commutant` the datum is assembled from a chain of steps,
each an explicit classical subalgebra given by a coroot matrix (`steps.py`; 29 distinct steps). All kinds use one
engine, built on `voaclass.gluing`: the character of `H` refined by the Cartan subalgebra, the multiplicity series
`B_lambda`, the double-commutant conditions at a depth covering every label, the modules one per orbit of trivial
monodromy.

**Quoted, not computed.**
- that `V` is strongly rational: for 36 candidates this is proved from a conformal subalgebra. `commutants.generators.check(n)` verifies the
  record of `data/commutants/generators.json` (Chevalley generators in the Frenkel-Kac Lie algebra, commuting subalgebras or a coset chain
  with words, central charges), and `generators.characters(n)` that the coroots of the record give the candidate's characters.
  For the other 11 it is the commutant hypothesis;
- granted that, the modules of `V` are the `B_lambda` per orbit (Creutzig-Kanade-McRae; Lin; Moeller-Rayhaun);
- over a fixed point (candidates 89, 159, 261, 290, 313, 327, 491, 570, 283, 286, 35) the copies are given the character
  `B_lambda / s`: by the uniqueness lemma when every fixed point has `h - c/24 > 0`, and otherwise (286, 289, 35) because
  charge conjugation exchanges the copies;
- that the Cartan datum is that of a subalgebra: for `e8_commutant` and `e16_commutant` this is proved by
  `commutants.embedding.subalgebra_exists(spec)`, copy by copy of e8: Chevalley generators e_i, f_i in the joint
  eigenspaces of the coroots with [e_j, f_i] = delta_ij h_i, found one simple root at a time by exact rational linear
  algebra in the lattice construction of e8 (these relations imply the Serre relations in a finite-dimensional Lie
  algebra), for 45 of the 48 copies; the other three (candidates 364, 570: sl3 of index 3 or 6) are W(E8)-conjugate to
  explicit subalgebras (`embedding.EXPLICIT`: sl3 -> so(8) by the adjoint representation, so(4) + so(3) in so(8)).
  All 31 pass (`tests/test_embedding.py`, 5 s). For `d16_commutant`, `coset` and `ambient_commutant` the subalgebra is
  explicit.

**Weight-one algebra** (`commutants.weight_one.weight_one(spec)`, hosts `V_E8`, `V_E8 (x) V_E8`, `V_D16+`). The
weight-one space of `V = Com_H(A)` is the centralizer of the embedded semisimple `g` in `H_1` (`a_(0) v = [a, v]`, and
`a_(1) v = (a, v)` vanishes on the centralizer since `g = [g, g]`), and a simple ideal of it has level = its Dynkin
index in `H_1`. Computed in exact rational arithmetic, separately in each simple factor of `H_1` (e8 per copy in the
lattice construction; so(32) as 32 x 32 matrices preserving a split form, its root vectors and their brackets read off
the matrix commutators): Chevalley generators of the projection of `g` (the search of `embedding`, generic in the
host; or, for `within` with `rep`, the image of an explicit representation in a regular `sl_n`, checked against the
Cartan datum), the centralizer as the kernel of `ad e_i`, `ad f_i` on the zero-weight space of the coroots, its centre,
and the simple ideals of its derived algebra (flint rational matrices): the eigenspaces of `T = K^-1 B` (Killing form of
the derived algebra, `B` the form of the host with roots of norm 2; `T = k / (2 h^vee)` on an ideal of level `k`); in
each, the ideals that are simple over Q, generated by the kernels of the irreducible factors of the characteristic
polynomial of `ad x` for a generic `x` and checked to add up to the eigenspace; such an ideal is `d` Galois-conjugate
simple ideals over C of one type (`d = 2` for so(4) in so(32), which splits only over a quadratic field); type and `d`
from dimension and rank, and from the dimension of the centroid where these allow two answers (D4 or two G2). B_n and
C_n (n >= 3) are not told apart (`NotImplementedError`). As a control the function was run on the other commutant
identifications: where it finishes within 40 s (about half of them; the others have weight-one algebras of dimension up to 52 with
large rational coefficients, or B_n / C_n factors) it agrees with the recorded weight-one algebras and with the
dimension read off the vacuum character; four of them are tests.
For candidate 364 (second copy) the generic search finds no generators for the `sl3` of index 6 in `A7`, and the
representation is given; the `sl3` in `A5 + A2` is found by the search restricted to that regular subalgebra.
A copy of e8 in which the trivial representation does not occur under the projection of `g` (multiplicity from the
248 weights under the coroots by Weyl's character formula, `weight_one.trivial_multiplicity`, exact) contributes 0
without a search: the centralizer is the trivial isotypic component, 0 for every subalgebra with this Cartan datum.
Candidate 570: the first copy (`A1 + A1 + A2`) has no trivial summand; in the second the generic search finds no
generators for the `sl3` of index 3, and `within` gives it as the image of `3 + 3 + 3` in a regular `A8` (`rep`): its
centralizer has dimension 28 (= the trivial multiplicity) and is `D4` of level 1, so `V_1 = D4,1`
(`tests/test_two_voas.py`). No. 551's description was corrected to the computed `A1,1 + A1,7`.

**Extras.** For the Niemeier case (candidate 250) all ten modules are built and agree with the candidate.
`commutants.certify(index)` proves that the partner `W` has the conjugate modular datum for all 46 (Nos. 225, 227, 261,
325 have a non-cyclic group of currents on one set of blocks, extended one cyclic step at a time by
`voaclass.gluing.partner`); `python -m voaclass.commutants --certify`. Four certificates are slow tests (`pytest -m slow`).

Tests: `tests/test_commutants.py` (148 tests, 30 s; 4 more marked slow).
