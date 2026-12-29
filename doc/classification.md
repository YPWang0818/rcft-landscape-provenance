# Classification (`voaclass.classify`)

The paper's Section "Classification" (`sec:classification`) determines, for each of the 574 identified standard
candidates, the set of isomorphism classes of vertex operator algebras (unitary, strongly rational, of CFT type) whose
modules have exactly the characters of the candidate on its modular datum. `data/classifications.json` records the
result per candidate (format in [data.md](data.md)): status, number of VOAs, method group, hypotheses, mark P.
The package recomputes it, group by group.

```python
from voaclass import classify
classify.classify(index)          # {"candidate", "status", "method", "n_voas", "hypotheses", "pending", "details", "seconds"}
classify.compare(result)          # the fields among method, n_voas, hypotheses, pending, reduces_to that differ ([] = agree)
classify.candidates("T")          # the candidates recorded under a method group (None: all 574)
classify.hypotheses(index, "T")   # the hypotheses of a classification by a group
classify.pending(index)           # mark P: the construction of the identification is not computed
```
```bash
python -m voaclass.classify T --jobs 3          # the 387 candidates of the current-algebra theorems; exit status 0 = all agree
python -m voaclass.classify L                   # the 33 of group L (about 30 s)
python -m voaclass.classify 25 61 141           # single candidates
python -m voaclass.classify G                   # the 102 of group G
python -m voaclass.classify R                   # the 33 of group R (about 2 min cold)
python -m voaclass.classify O                   # the 3 of group O (about 3 min: the certified forms of Nos. 197, 394, 488)
python -m voaclass.classify S                   # the 14 of group S (about 45 s)
python -m voaclass.classify all --jobs 3        # all 574: 572 agree as classified, 410 and 501 open (about 3 min on
                                                #   3 cores with cold caches; 2026-12-07)
```

## Method groups and the hook for the other groups

The group recorded for the candidate in `data/classifications.json` (the argument of the paper) is tried first, then
the others in the order `T, L, G, R, O, S` (`ORDER`); the first that classifies is the method of the candidate.  Some
candidates are classified by more than one argument: No. 278 also by L, No. 235 also by T (its algebra list, cut by the
deeper branching test, leaves only A1,1 + A1,5 + B3,1), Nos. 142, 143, 164 also by L given a seed lattice; the paper
lists each under its recorded method, and `classify(index, groups="T")` (any string of groups) runs the others.

| Group | Arguments | Module | Candidates |
|---|---|---|---|
| T | current-algebra theorems A, A', B, B' | `voaclass.classify.current` | 387 |
| L | lattice genus, orbifolds of lattice VOAs | `voaclass.classify.lattice` | 29 |
| G | gluing principle, hosts of central charge 8, 16 | `voaclass.classify.gluing` | 89 |
| G | gluing principle, hosts of central charge 24 | `voaclass.classify.host24` | 14 |
| R | reduction to a classified candidate | `voaclass.classify.reduction` | 35 |
| O | orbifold methods | `voaclass.classify.orbifold` | 6 |
| S | explicit structure computations | `voaclass.classify.structure` | 14 |

A port of another group adds a module with `classify(index, identified=True) -> {"status": "classified" | "open",
"n_voas", "why", ...}` to `FAMILIES[group]` in `voaclass/classify/__init__.py` (several modules may serve one group, for
instance the gluing with hosts of central charge 8/16 and the one with hosts of central charge 24 under G).

Hypotheses (as in the data): `BASE` per group (G: mtc; the others: none), replaced by the candidate's own list
in `SPECIFIC`; `mtc` is dropped when `voaclass.gluing.category` certifies that the datum determines its category (all data used but `B09-00143`, No. 217), and a reduction (`TARGET`,
candidate -> the candidate it reduces to) adds the hypotheses of its target. The admissible current algebras are not a
hypothesis: they are the list `left` of stage A cut down by exact or certified tests (below).
`pending` is derived from `data/identifications.json` (its list "pending", and products that refer to such a candidate).

## Group T: the current-algebra theorems (`voaclass.classify.current`)

**The admissible current algebras** (`voaclass.classify.inputs`).  They start from `left`, the certified output of stage A.
The exact branching test on 16, then on 24 levels (certified coefficients), the fourth moments, and for Nos. 93 and 563
the certified commutant residue test (`inputs.RESIDUE`: `A2,1 + A2,1`, resp. `A1,1 + A1,1`, admit no principal part)
remove the others.  No step rests on numerics without an error bound.

For each admissible current algebra `g + u(1)^r` of the candidate (`inputs.admissible_algebras`: the algebras that the
second-moment test, the exact branching test, the lattice-rank argument and the fourth-moment test of
`voaclass.moments.remaining_algebras` leave; an algebra on which the branching test gives no verdict on the 16 stored
levels is tested again on 18, then 24 levels of the continued rows -- this removes `A1,1 + A1,1 + C3,1` (c' = 8/7) from
No. 566) with `c' = c - c_Sugawara`, the theorem that fits is applied:

| | `r` | `c'` | product decomposed | enumerated | classes |
|---|---|---|---|---|---|
| A | 0 | 0 | `L_g(k)` | supports `D` (simple currents, a group) | `Out(g)`-orbits whose extension `Ex_D(L_g(k))` reproduces the candidate |
| B | 0 | `c_m` | `L_g(k) x L(c_m, 0)` | supports with `U'` = {lambda : (lambda, 0)} a group of simple currents, `C` = {rho : (0, rho)} of type A or D | `Out(g)`-orbits (upper bound; not built) |
| A' | 1 | 0 | `L_g(k) x U1(2N)`, `N = 2 .. N_max` | supports that are groups, no `(0, a != 0)` | orbits under `Out(g) x (a -> -a)` whose extension reproduces the candidate |
| B' | 1 | `c_m` | `L_g(k) x L(c_m, 0) x U1(2N)`, `N = 2 .. N_max` | as B on the charge-0 part, charges a group, no `(0, 0, a != 0)` | orbits under `Out(g) x (a -> -a)` (upper bound) |

What is computed, per algebra:

- **The decompositions.** Every non-negative integer solution of `chi_0 = sum m_x ch_x` with the vacuum once, `x` running
  over the modules of the product of integral lowest weight (`vacuum_classes`: modules with equal characters are one
  column; `decompositions`: an exhaustive depth-first search over the columns ordered by their lowest level, exact
  integers). Then every choice of the modules within a column (`label_choices`, each module at most once). The search is
  stopped after 400 solutions or 5000 choices; the theorem is then not applied (never reached for the 387).
- **Levels.** The vacuum row is decomposed on `n = max(16, floor(h_top) + 2)` levels, `h_top` the largest lowest weight
  of a module of the product (for A', B' at `N = N_max`: the U1 part adds `N_max / 4`), so that every module that can
  occur is seen and every true decomposition is among the solutions. Beyond the 16 stored coefficients the rows are the
  continuation of the candidate (`inputs.rows`: `voaclass.vvmf.api.continue_candidate`, ball arithmetic, accepted when
  integral to 10^-3 and equal to the stored coefficients; 14 candidates need it: 18 to 37 levels, 66 for No. 134).
- **Simple currents** of the blocks: the images of the vacuum under the automorphisms of the extended Dynkin diagram
  (affine; E8 at level 2 is refused), `(p'-1, 1)` for `M(p, p')`, every module of `U1(2N)`. A decomposition that needs a
  module which is not a simple current where the theorem requires one leaves the algebra open.
- **Outer automorphisms** (`diagram_symmetries`): every permutation of the simple roots preserving the Gram matrix, found
  by backtracking (exact), composed with permutations of equal factors; inner automorphisms fix every module.
- **The bound on N** (A', B'): `s_V` = the invertible objects of the datum (exact, from the fusion rules: `sum_c N_{a a*}^c
  = 1`), `R` = the largest number of simple modules of `Ex_D(L_g(k))` over every subgroup `D` of the simple currents with
  integral weights (`subgroups`, `voaclass.standard.extension`), `R_C` = the modules of `L(c_m, 0)`;
  `N_max = s_V R / 2` (A') or `s_V R_U R_C / 2` (B'). Required in A' (condition (i) of Theorem `thm:clA1`): no
  non-simple-current module of `L_g(k)` of integral weight >= 2 (so `W = Com_V(V_L)` is a simple-current extension).
- **Condition (1) of B'** (Theorem `thm:clB1`, `condition_B1`), tested as stated: `L_g(k)` has no module of positive
  integral weight (so `U = L_g(k)`, the group `U'` of a decomposition must be trivial, and `R_U` is the number of modules
  of `L_g(k)`); and the hypotheses of Lemma `lem:countW`, which gives the bound `R_U R_C` on the simple currents of `W`:
  `m` in 3..6, `g` in {0, `A1,1`, `F4,1`, `G2,1`} for `m = 3, 4` and `g = F4,1` for `m = 5`, and the category of
  `L_g(k)` trivial, pointed with at most 4 objects, Ising or Fibonacci (`category_kind`: the simple currents by
  `is_current`; the one non-invertible module, when there is one, by the integer `(d^2 - 1)/d = 1` (Fibonacci, rank 2) or
  `(d^2 - 2)/d = 0` (Ising, rank 3) for its quantum dimension `d`, a ball from the q-Weyl formula,
  `quantum_dimension`).  A refusal leaves the algebra open.  The 18 B' candidates: categories trivial (63, 180, 486,
  585), pointed (419, 421, 480, 481, 485, 574), Ising (223, 224, 228, 233, 236), Fibonacci (319, 540, 560); recorded per
  algebra as `category_of_U`.
- **Matching** (A, A'): the simple modules of the extension (orbits of trivial monodromy, copies over fixed points) and
  their characters are built by `voaclass.standard.extension` and compared with the candidate as multisets of (lowest
  weight, 16 coefficients), as `voaclass.identify.verify` does.

In B, a decomposition whose `L_g(k)`-labels are all simple currents but do not form a group is discarded (the labels
glued to `C` span a fusion subcategory, so simple currents among them form a group).

Split modules (B and B', `split_labels`, `split_condition`): from the support of each decomposition, the `U`-labels fixed
by fusion with a non-trivial element of `U'` and, when `C` is of type D, the `M`-labels fixed by `J` (in B' in every
summand, charged or not).  Each is one split pair; at most one pair on each side is required (otherwise the algebra is
left open), so the object assignments of the gluing are at most 2 x 2 and are permuted transitively by the automorphisms
of `U'` and `C` that are -1 on their simple current.  Recorded per orbit as `split`.  Pairs occur in 26 of the 103
candidates: on the side of `C` only in 24, of `U` only in No. 259, on both sides only in No. 134; the kinds of the glued
categories (Lemma `lem:rigid`) are not computed.

Two more checks of B' (condition (3) of Theorem `thm:clB1`), on every decomposition: `split_location` -- a split
`C`-label occurs inside `W` (charge 0) only if `L` is the only coset; `determining_summands` -- every module
`W_phi(gamma)` has a summand `L(lambda) x M(mu)` with `lambda` the vacuum, or such that every glued `U`-label of `W`
other than the vacuum is a simple current that moves `lambda`.  Then the induced module of that summand is simple, so
`W_phi(gamma)` is fixed by its decomposition up to the split pair of `C`.  All 18 B' candidates pass (the check is
non-trivial only for No. 319, where a Fibonacci object is glued inside `W`).

Combination (`current.classify`): every admissible algebra must be decided; the counts are added. The counts of B and B'
are upper bounds (nothing is built); since the candidate is identified, a total of 1 is exact. A total of 0 would
contradict the identification and is reported open.

## Status

All 387 candidates recorded under T are reproduced: method T, one VOA, no hypothesis; 237 by
Theorem A, 85 by B, 47 by A', 18 by B' (the counts of the paper). Every one has exactly one admissible algebra and
exactly one decomposition orbit; the largest bounds are `N_max = 24` (A') and `N_max = 120` (B', Nos. 419, 480, 485,
574). `python -m voaclass.classify T` takes about 22 minutes on one core with a cold cache (the algebra lists, 1-12 s
per candidate; the continuations add about 2 minutes), and 2 s with the cache warm: the theorems themselves take
milliseconds to a second per candidate.

The cache: `logs/classify/algebras/<n>.json` (the algebra list) and `logs/classify/rows/<n>.json` (continued rows), each
stamped with the candidate data it was computed from; `VOACLASS_NO_CACHE=1` bypasses it.

Tests: `tests/test_classify.py` (method tables against the data for all 572 classified candidates, the kernels, one sample
per theorem; `-m slow`: the continued candidates 134 and 419, and the full T sweep).

## Group G: the gluing principle with hosts of central charge 8 and 16 (`voaclass.classify.gluing`)

The paper's subsections "The gluing principle", "Alternative current algebras" and "The two candidates with two VOAs".
89 of the 103 candidates of group G (the 14 with hosts of central charge 24 -- Nos. 38, 160, 161, 217, 246, 249, 250, 288,
292, 306, 309, 310, 311, 365 -- are another family).

**The partner table** `data/partners.json` (format in [data.md](data.md)): per candidate a VOA `W = Ex_G(L_g1(k1) x ... x
L_gm(km))` on the complex conjugate of its datum (blocks and generators of the current group), the host's central charge
(8: `V_E8`; 16: `V_E8+E8`, `V_D16+`), the argument (`gluing`, or `alternative` for the ten candidates of the paragraph
"Alternative current algebras"), and why a matching Cartan datum is one conjugacy class (`uniqueness`; `classes` for the
data of a shape of Minchenko's Table 9).  Exported once from the records of the working study; the uniqueness texts were
matched with the shapes of the Cartan data that the code finds.

**What is computed** (`classify(index)`):

- **Certification of W** (`voaclass.gluing.partner.certify`): `c_W = c(H) - c` and a bijection of the modules of `W` with
  the simple objects of the datum with `h_W + h` integral and equal fusion rules (exact integers from 256-bit balls).  Two
  extensions were added for this port: a current group that is not cyclic on one set of blocks (`Z_2 x Z_2` acting on a
  `D_n` or `A3` block: the partners of 19 candidates) is extended one cyclic step at a time, and an order-two current
  with two fixed labels (No. 336, `B3,1 x B2,3`) gets its fixed-point matrix `S^J` from a search over `zeta / sqrt 2 [[1, s], [s, -s^2]]` (the candidates
  passing `(S^J T^J)^3 = (S^J)^2` and every modular test of the extension; all survivors must give one fusion tensor).
  `B_n` at level one uses the Ising `S` matrix instead of the Kac-Peterson sum over its Weyl group (No. 500: `B7,1`).
- **The embeddings** as Cartan data (`voaclass.gluing.e8_embeddings`, `e16_embeddings`, the orthogonal representations of
  dimension 32 with both spinor cosets), filtered by two exact necessary conditions before any multiplicity space is
  computed: the adjoint representation of `e8` restricted along the datum must be a character of the embedded algebra in
  each copy (`is_representation`: the joint test of a copy whose Weyl group has at most 50000 elements, else factor by
  factor; `e8.joint_cartan_data` tests only Weyl groups up to 1152 elements, so for instance `C5` at index 1 gets 95 false
  data, all removed here), and for `V_D16+` the dimension of the centralizer of the representation in `so(32)` must be
  `n_1` of the candidate (`centralizer_dim`: `so(m)`, `gl(m)`, `sp(m/2)` for real, complex, quaternionic irreducibles of
  multiplicity `m`).
- **The analysis** of each embedding (`voaclass.gluing.analyse_embedding`) at the depths 1, 2, ..., N (N from
  `voaclass.gluing.depths`): almost every refusal appears at depth 1.  For an identified candidate the analysis stops when
  at most one class can be left (matches plus embeddings not analysed): the identified VOA is the commutant of one of them.
  The multiplicity spaces are kept for the last partner, so candidates sharing a partner share them.  In `V_D16+` a factor
  `D_n` (n >= 5) at level one acting by its vector representation is split off (`commutant._d16_split`: the four classes
  of the other coordinates, each paired with one level-one module of `D_n`) instead of being divided by its Weyl-Kac
  denominator; it agrees with the general route and is 100 to 1000 times faster.
- **Counting.**  One class per matching Cartan datum (Dynkin-Malcev for `sl2`, regular subalgebras, Minchenko's Theorem 7;
  Malcev in `so(32)`), except for the shapes of Minchenko's Table 9 (`table9`, recognized conservatively from the types of
  the factors in one copy): they need the entry `classes`.  For `sl3` of index 6 (two classes with centralizers `sl2` of
  index 1 and 16, Minchenko's Table 14) the entry gives the weight-one algebra of the commutant of each class; a class is
  excluded by the conformal test (`decomposes`: `c = c_Sugawara(V_1)` and some row of the candidate is not a non-negative
  integral combination of `L(V_1)` characters, exhaustive on the 16 stored coefficients), and its dimension must equal
  `n_1` of the match.  When more than one class is left the fixed points are tested (`voaclass.gluing.fixedpoint.decide`).
  Several classes are as many VOAs when `voaclass.identify.verify_two` builds as many realizations with pairwise different
  weight-one Lie algebras (levels included); the weight-one algebras known here (a resolved Table 9 datum, and
  `so32_weight_one` for `V_D16+`) must be among theirs.
- **Alternative current algebras** (`argument: alternative`): the admissible algebras that `voaclass.classify.current`
  decides give the count (Theorem A: one VOA); each other one is excluded when no joint Cartan datum of it and `W_1`
  restricts to a Cartan datum of `W` that reproduces the candidate (a joint datum in `so(32)` would count as possible).

**Status.**  All 88 candidates reproduce `data/classifications.json` (method G, `n_voas`; hypothesis `commutant` for the second VOA of Nos. 364 and 550, no other): 86 with one VOA, Nos. 364 and 550 with two.  Per candidate:

- Table 9, `sl3` of index 6: Nos. 40, 446, 568, 572 (one class excluded by the conformal test: `V_1` with `A1,16` would make
  the candidate a conformal extension of `L(sl2, 16) x ...`, and a row does not decompose), No. 364 (both classes give a VOA
  on the candidate: `V_1 = A1,1`, resp. `A1,16`).
- No. 265: its matching datum has the shape `so5 + sl4` of Table 9 (indices (1, 1) in one copy); the entry records one
  class, as the records do (`caveat` in the result): the number of classes of this linear equivalence class is not
  computed.
- No. 550: one match in `V_E8+E8` and one in `V_D16+` (`V_1 = A1,1 + A1,1 + A1,14`, computed from the representation);
  `verify_two` builds both realizations (`A1,1 + A1,7 + A1,8` and `A1,1 + A1,1 + A1,14`).  For No. 364 it builds the two
  of the Table 9 datum (`A1,1`, `A1,16`).
- No. 452: the records list two embeddings, conjugate by the outer automorphism of the centralizer `(G2 x G2).2` of the
  class `2A2`; here they are one Cartan datum.
- `other_methods` (No. 226 and 336: R) is not recomputed: the reductions (group R) are not ported.

Time: 214 s for the 89 on one core (the slowest: No. 226, three embeddings of `C5,1` in `so(32)`, 28 s; No. 185, 20 s);
most candidates take under a second.  On the tensor product of the blocks a current acts block by block (no Verlinde sum
over the product), which brings the certificate of No. 364 (`A1,1 x A5,1 x A2,7`, 432 labels) from 272 s to 0.4 s.  `classify(index)` is also reached through
`voaclass.classify.classify` (FAMILIES["G"]).

**Outer symmetries** (`outer_symmetries`, `exceptional(index)`; paper, Lemma `lem:diagonal`): for a matching embedding in `e8 + e8`, the
automorphisms of the embedded algebra (permutations of isomorphic factors with diagram automorphisms) that preserve the Cartan datum of
one copy up to `W(E8)`, kept when not inner on a factor common to both copies.  Exactly Nos. 47, 96, 108, 184, 185, 225, 227, 229, 261,
268, 364, 456, 528, 539, 550, 570 have one; the lemma shows that the embedding is still one class.

Tests: `tests/test_classify_gluing.py` (the partner table, the kernels: so(32) centralizers, Table 9 shapes, the character
test, iterated extensions, the `B_n` closed form, the conformal test; a sample of six candidates and the hook; No. 364, Step 3:
`generator_constant_terms(369)`, of the ten Cartan data `b_J` (`J = (1, w5, 7 w1)`, weight 3) has no constant term for nine and the
constant term 1 for the tenth, the match; `-m slow`: Nos. 364 and 550, and the sweep of all 89).

## Group L: lattices and their Z_2 orbifolds (`voaclass.classify.lattice`)

The paper's subsection "Lattices" (`sec:cllattice`); no hypothesis.  Candidates of integral central charge `c`:

- **Pointed data** (all simple objects invertible; No. 406, the only one of the 56 candidates on pointed data not in group T): every VOA is `V_K`, `K` of rank `c` in the genus of the quadratic
  form of the datum; the VOAs are the classes `K` whose modules reproduce the candidate.
- **Z_2 orbifolds** (the other 32, Nos. 142, 143, 164 and 278 included): the datum has a simple current `J` of order 2 with
  `h_J` integral whose condensation is pointed; every VOA is `V_K^g`, `K` in the genus of the condensation, `g` an involution.

| step | function | what |
|---|---|---|
| datum | `analyse_datum` | the currents `J`; the local objects of each, `n` = orbits + 2 fixed points, pointed iff `D^2/4 < n + 1` (balls); the values `h mod 1`. Any `J` gives an upper bound: the first whose genus can be enumerated is used |
| genus, rank <= 4 | `genus.reduced_lattices` | every reduced even Gram matrix of determinant `n` with these discriminant values |
| genus, rank 6, 7 | `autgroup.complements_in_e8` | the form is unique for its order and values (`forms_with_values`); complements of all primitive sublattices of `E8` isometric to a lattice of rank 2 or 1 with the opposite form (first vector dominant, second vector arbitrary) |
| the same, No. 346 | `_index_two` | an isotropic element of order 2: sublattices of index 2 of `E7` |
| genus, rank 8 | `genus.genus_classes`, `autgroup.genus_is_complete` | 2-neighbours of one lattice (from the identification, or of index 3 in `E8` for determinant 9); the mass (Conway-Sloane, balls) minus the sum of `1/|O(K)|` is below 1 / (Minkowski's bound 1393459200), so no class is missing |
| isometries | `autgroup` | `O(K) = W x| Gamma`, `Gamma` the stabilizer of a chamber = the isometries fixing the Weyl vector, listed by a complete search |
| involutions | `LatticeData.involutions` | `gamma` in `Gamma`, `gamma^2 = 1`, one per conjugacy class (Steinberg: an automorphism of finite order stabilizes a Borel subalgebra and a Cartan subalgebra in it) |
| shifts | `twists`, `shift_orbits` | the `beta` with `g^2 = 1`; two with equal pairings with `K^gamma` are conjugate; orbits under `W^gamma` and the centralizer of `gamma` in `Gamma` |
| filters | | `s` stable cosets with `N_P = n/2 + 7s/2`; the untwisted weights mod 1; `n_1` (`n1_of`) |
| modules | `_compare` | once per orbit: the modules of `V_K^g`, lowest weights, then all characters on 16 levels |

**Status.**  All 33 candidates recorded under L have exactly one orbit that reproduces them (about 1 minute on one core).  Genera
with more than one class: determinant 9 for Nos. 127, 128, 142 (2), determinant 13 (2), determinant 17 (3).  Nos. 142, 143, 164 have the
independent argument of `voaclass.classify.orbifold.twisted_double`, No. 278 that of the gluing principle, Nos. 127 and 319 (group T) also
follow here.

Tests: `tests/test_classify_lattice.py`: among others the orders of isometry groups, the mass of the genera of `E8`, `A6`, `A8`, and as a
control of the lemma on involutions Cartan's list of symmetric pairs for `sl2`, `sl3`, `so8` up to triality and `e8`.

## Group G: hosts of central charge 24 (`voaclass.classify.host24`)

The paper's paragraphs "Hosts of central charge 24" and "No. 217" (subsection "The gluing principle"): the 14 candidates
Nos. 38, 160, 161, 217, 246, 249, 250, 288, 292, 306, 309, 310, 311, 365.  `FAMILIES["G"]` lists this module before
`voaclass.classify.gluing`; for any other candidate `classify` returns "open" at once.  Every step is exact; each argument
returns its intermediate results in `steps` and the statements it quotes in `quoted`.

**Kernels.**

- `representations(subs, dim, kind)`: every representation of a semisimple algebra (products of irreducibles from
  `voaclass.gluing.so32.irreps`, up to dimension 56) on the defining space of `sl`, `so` or `sp` (real / quaternionic /
  complex-pair rules), with the Dynkin index of each simple factor (index of the restriction over that of the defining
  representation) and the dimension of the centralizer (`gl(m)`, `so(m)`, `sp(m)` per isotypic part).
- `level_filter(subs)`: the algebras of Schellekens' list (`voaclass.gluing24.schellekens`) containing commuting simple
  subalgebras with the levels as Dynkin indices, the classical factors by `representations`, the exceptional ones by the
  quoted table `EXCEPTIONAL`; with the centralizer dimension of each distribution.
- Glue codes: `d6_code` (D24, D12^2, D6^4 over the sectors O, V, S, C of `D6,1^4`; checked: 16 words, a group, integral
  weights, `dim H_1` = 1128, 552, 264), `a6_code` (A6^4 over `Z_7^4`, 49 words, weights 0, 2, 3), the D8^3 codes of
  `voaclass.gluing24.fermions`; `code_automorphisms` (block permutations with outer automorphisms preserving the code).
- `partner_check`: the partner's modules (`voaclass.standard.extension`) against the conjugate datum (count, twists) and
  `c_W + c = 24`.

**The arguments** (`ARGUMENTS`):

| Candidates | Argument | What is computed |
|---|---|---|
| 38 | `e8` | partner `E8,3` (5 modules, twists conjugate; the datum is the only one of the Atlas with its rank, `c` and twists); `e8` of index 3: only `E8,1^3` |
| 246, 306, 309 | `factor` | the datum is No. 38's times that of `f = A1,1, F4,1, G2,1`; `f` is the only admissible algebra; `dim V_2 = dim L_f(1)_2 + dim U'_2 + d_tau m` leaves `dim U'_2 = 3` (F4, G2) or 3, 1 (A1); for A1 `griess_3c`: `<e12, e13> = 1/256`, `omega = 32/33 (e12 + e13 + e23)`, `e12 e13 = (e12 + e13 - e23)/32`, the 8 solutions of `xx = 2x` (sympy), exactly 3 of central charge 1/2, so an involution fixes 3 or 2 dimensions |
| 160, 161 | `so12` | partner `Ex(D6,3 x D6,1)`; hosts D24, D12^2, D6^4 with centralizers 3, 1, 0 (n_1 selects); 64 embeddings per host, those with both currents (the code has `(V,V,V,V)` and the twisted all-spinor word; bound `L_0 >= |nu|^2/2`) are one orbit of the code automorphisms (8 of 64 in D6^4, 16 in D12^2) |
| 310, 311 | `so16` | the table of `voaclass.gluing24.embedding_table` (hosts D24, D16E8, D8^3, E8^3); per matching host one orbit of subalgebras with the current; No. 310 matches D8^3 `(0, 3)` and E8^3 `(3, 0)`, merged by the autoequivalence exchanging the two modules of weight 2/17 |
| 365 | `su7` | partner `Ex_Z7(A6,3 x A6,1)`; host A6^4 only; 4 of the 16 subalgebras have the current, one orbit of the 24 code automorphisms |
| 249, 250 | `sp6` | partner `Ex(C3,3 x E7,1)`; hosts with an ideal `E7,1`: A17E7, D10E7^2; `sp6` of index 3: `6 x C^3` in `sl18` (centralizer 8); index in `e7` from the 56 (index 1 or 3); `so20`: `6+6` (index 1), `14 + 6` (index 2, centralizer 15); splits (1, 2) and (3, 0) (centralizer >= 190); n_1 = 8 and 29 = 15 + 14 select |
| 288, 292 | `fib` | partner `G2,1 / F4,1 x Ex(A3,3 x D7,1)`; 295: places of `f4` (15 factors), `so14` of level 1, centralizer bound; `su4` of index 3 in `sl12` (centralizers 4, 5, 8) or `6` in `so6` + index 2 in `e7` (quoted 8 or 4): only 3 + 0 + 8 = 11; 291: `V_1 = A2,1 + C3,1`, only 21 + 0 + 8 = 29 |
| 217 | `no217` | residue test with `A2,1` (`voaclass.residue`: (p, p') = (0,3), (1,2), (2,1), (3,0), all reproduce the candidate, C vacuum 1, 0, 9, 22, ...; N); partner `Ex_Z3(A8,3)`: 27 modules, below weight 1: (0, 1), (3/4, 80), (5/6, 84) twice; `parafermion_check`: the nine `K^(0,gamma)` through weight 3 (lowest weights 0, 2 x6, 3 x2; universal affine `sl3` below grade 10), only the full group reproduces the C vacuum; `dim H_1 = 240 + 168 t`; with `sl9` of index 3 and centralizer 0 only `A8,1^3` (t = 0) and `E8,1^3` (t = 3); the classes of `Q/9Q` of integral weight are `3Q/9Q` |

**Quoted** (not computed): the gluing principle, the determination of the category (`voaclass.gluing.category`; Hypothesis "mtc" for No. 217); Schellekens' list, its completeness, Dong-Mason for
rank 24; the embeddings in the exceptional algebras (`EXCEPTIONAL`, `F4_CENTRALIZER`, `E7_SU4_INDEX2_CENTRALIZERS`: Dynkin,
Minchenko), the uniqueness of the class of `sp6` in `e7` with centralizer `g2`; that an embedding is a choice of blocks and
outer automorphisms and that code automorphisms lift to `Aut(V_N)`; for No. 310 that the automorphism of `A1,32^D` that is
-1 on `L(32)` exchanges the two modules of weight 2/17; that the VOA of No. 38 is generated by its weight-two space (proved in the paper); the
semion reduction; for No. 217 the steps the paper takes from the literature (strong rationality of the commutant,
level-rank duality, the simple currents of `K(sl3, 9)`).

**The partners** (`partner_check`, `certified_partner`): number of modules, twists, central charge, and the fusion rules under a bijection that
negates the twists: `gluing.partner.certify` (249, 250, 288, 292), for No. 365 on the root-lattice part of `A6,3` (`_ReducedA`, determinant formula),
for No. 38 `e8_level3_fusion` (affine reflection rule, integers); for 160, 161, 310, 311 the category follows from the dual pair (quoted).

**Hypotheses.**  `mtc` for No. 217, `commutant` for Nos. 306 and 309; none for the others.  Nos. 217, 246, 288, 306, 309 use the admissible current algebras of
`voaclass.classify.inputs`; the principal parts of No. 217 come from the certified residue test.

**Status.**  All 14 reproduce `data/classifications.json` (method G, one VOA, hypotheses).  Time: 2 s for the 14 with the
algebra cache warm (`logs/classify/algebras/`), about 25 s cold (the admissible algebras of Nos. 217, 246, 288, 306, 309:
4-5 s each).  Tests: `tests/test_classify_host24.py` (the kernels, the codes and orbits, the Griess algebra, the
parafermion characters, the 14 candidates through `voaclass.classify.classify`; about 3 s).

## Group R: reduction to a classified candidate (`voaclass.classify.reduction`)

The paper's subsection "Reduction to a classified candidate" (`sec:clreduction`): 33 candidates.  `REDUCTIONS` gives the
argument of each, `voaclass.classify.TARGET` its target.  `classify(index)` returns `{"status", "n_voas",
"argument", "reduces_to", "hypotheses", "target", "checks", "why", "seconds"}`; it is "classified" when the argument holds
and the target is classified (`target_classification`: `voaclass.classify.classify(target)`, once per process; No. 518 is
itself a ladder, No. 302 a boson condensation).  `hypotheses` = the target's; `voaclass.classify` passes them and `reduces_to` through, and `compare` checks
`reduces_to` too.  The descents and the semion reductions (c) also use the completeness of the list of candidates.

The character tools (exact integers throughout): `Cat` (objects with lowest weights, 16 coefficients, simple currents as
permutations), `candidate_cat(n)`, `fermion_cat(n)` (`F_n` = so(n) at level 1 from free fermions: vacuum and vector the even
and odd parts of `prod (1 + q^(m-1/2))^n`, spinors `2^(floor(n/2) - [n even]) q^(n/16) prod (1 + q^m)^n`; checked against the
blocks `U1(4)`, `A1,2`, `B2,1`), `product`, `condense(cat, currents)` (local objects, orbits, orbit sums aligned by their
integral weight differences, `|Stab|` copies of a fixed point), `ascent(cat, psi, n)`, and `commutant_vacuum(cat, chi, n)`:
the vacuum character of the commutant of `n` of the free fermions in the weight-1/2 space `P` (`p = dim P`) of the simple
current `chi` of weight 1/2, the even part of `NS_{p-n} (chi_0 + chi_chi) / NS_p` in powers of `q^(1/2)`.

| Argument | Candidates | What is computed |
|---|---|---|
| `ladder` (fermion ladder, ascent) | 233, 496 -> 433; 236, 498 -> 594; 266, 329 -> 342; 274, 283, 323, 343 -> 268; 513, 515, 529, 532 -> 519; 524 -> 518; 556 -> 557 | `W = V (x) F_n + V_psi (x) F_n^v` (`n = 2 (c_target - c)`): its rows equal the target's (all rows, 16 coefficients). The way back: `F_n` is fixed up to `Aut(W)` by the simple current `chi` of `W` (order 2, weight 1/2) carrying its fermions (`W + W_chi = F(P) (x) X`, `O(P)` transitive); every such `chi` of the target with `dim P >= n` is tried with `commutant_vacuum`: one gives the vacuum row of `V`, three for the target 594, permuted by the automorphisms of its VOA (`symmetry`: the permutations of equal blocks of `Ex(A1,1^3 x A1,5)` that preserve the group of currents act transitively on its three modules of weight 1/2). |
| `descent` (fermion ladder, converse) | 232, 235 -> 577; 509 -> 518 | `V` has a current of weight 1/2 with `p >= n` fermions, so `V = U (x) F_n + U_psi' (x) F_n^v`; the datum of `U` (condensation of `Rep V (x) Rep(F_n)^rev`: rank and twists) is the target's; of the candidates on it at `c - n/2` only the target ascends to the rows of `V` (completeness); `symmetry` for 594. |
| `boson` (boson condensation) | 240 -> 25; 260 -> 51; 261 -> 50; 305 -> 16; 506 -> 303; 507 -> 302; 508 -> 306; 509, 510 -> 305 | `U = sum_{J in B} V_J` (B = the invertible objects of integral weight): rows equal the target's. `automorphism_classes(U_1, |B|)` with fixed dimension `n_1(V)`: inner classes by Kac coordinates (sum `a_i s_i = d`, gcd 1, orbits under the extended-diagram automorphisms, for order 3 also under inversion by alcove reduction; fixed dimension counted on the roots), outer ones from Cartan's list, `u(1)^k`: `-1` on subspaces; combined with `KERNEL[target]` (automorphisms of `U` trivial on `U_1`, quoted) to elements of order `|B|`; an inner element is excluded when `rank V != |B|^2 rank U`. One class remains: 240 (rotation by pi) x sigma; 260 so(3) x so(4); 261 so(3) x (sp6 + sl2); 305 the g2 triality; 506 gl3 x (-1); 507 rotation x (-1); 508 so(3); 509 so(4) x tau; 510 tau. `U_1` = `TARGET_ALGEBRA`, checked against the target's Theorem-A/A' algebra. No N. |
| `semion_a` | 462 -> 40 | `W = V (x) A1,1 + V_J (x) L(1)`: rows equal the target's; `dim W_1 = 3`, so the A1,1 is `W_1`. |
| `semion_c` | 285 -> 34; 372 -> 77; 374 -> 78; 459 -> 76 | datum `= D' x Sem` with `D'` the target's datum (`voaclass.moments.splitting.semion_factor`, `find_datum`); for every admissible `V_1` a level-one sl2 that is not an ideal (`level_one_sl2`: long-root sl2 of a level-one factor other than A1; centralizer `dim V_1 - 4 h^vee + 5`, rank `rank V_1 - 1`); for every candidate on `D'` at `c - 1` that is not excluded (completeness) and each of its admissible algebras the automorphisms of order <= 2 with that fixed dimension and rank: exactly one pair, the target with one class (378: G2,3 with fixed so(4); 380: so(3) + so(5) in the so(8) of No. 78). The lift to `U` is quoted (`KERNEL`). |

What is quoted, not computed: the uniqueness of simple-current extensions and of the lifts of automorphisms that fix the
extending currents; the fermion splitting `W + W_chi = F(P) (x) X` (elementary: the free-fermion modes have, among modules
with locally nilpotent positive modes, only the Fock module); Cartan's list of outer automorphisms; the automorphism groups
in `KERNEL` (for the non-affine targets 25, 302, 303, 305 and the semion targets 34, 76, 78).  

**The datum of the target** (`voaclass.classify.condensed.check(index)`, entry `datum` of the checks; no use of the completeness of the
Atlas): `fusion` (16 candidates: the matrix of the condensation in balls, one fixed point resolved with `y = t^-3`, Verlinde numbers, a bijection
to the target's datum preserving fusion rules, twists and, for the ascents, the rows); `fermion` (233, 234, 236, 237, 266: the centralizer of the
fermion agrees and determines a category, whose minimal modular extensions are separated by `c mod 8`); `split` (260, 261, 506, 507: Fibonacci times
a factor whose condensation is pointed of order 3 or 5); `lattice` (305, 508-510: the objects of twist 1 condense to the datum of `D4,1`);
`factor` (the semion reductions (c)).  Unitarity of the extensions: the paper's Lemma `lem:extunitary`.

**Status.**  `python -m voaclass.classify R` reproduces the data (method R, one VOA, hypotheses, `reduces_to`), about 3 min
on one core with cold caches (T, L, G are tried first), 20 s warm.  No. 235 can also be classified by Theorem A, since the
branching test on 24 levels leaves it the single admissible algebra `A1,1 + A1,5 + B3,1`.  Nos. 93 and 563 were in this
group until 2026-12-25; the certified residue test now leaves each a single current algebra, and Theorem A applies.

Consistency: the ladder relations compose (No. 231 + F_1 is No. 577, No. 501 + F_4 is No. 518, No. 420 + F_1 is No. 232), and
the other candidates on a target's datum at the same central charge are not reached (tests).

Tests: `tests/test_classify_reduction.py` (fermion characters against the blocks, condensation with a fixed point, the
commutant of fermions, the symmetry of No. 577, automorphism classes of g2, f4, sp6, sl3, so8 (orders 2 and 3), Kac
inversion, level-one sl2, every argument, negative controls, a sample against the data; `-m slow`: all 35).

## Group O: orbifold methods (`voaclass.classify.orbifold`)

The paper's subsection "Orbifold methods" (`sec:clorbifold`): Nos. 142, 143, 164 (twisted doubles at `c = 8`) and Nos. 197,
394, 488 (inverse orbifolds).  `classify(index)` returns `{"status", "n_voas", "argument", "why", ...}`; the hypotheses come
from `SPECIFIC` (none for 198, 400 and 502).

**Twisted doubles** (`twisted_double`).  Rank 8, global dimension 36 (Krawczyk balls), `c = 8` (a second argument, which assumes that the datum determines the category; the lattice argument does not): every
VOA is `V_E8^G`, `G = S_3` in `E_8(C)`, determined up to isomorphism by the conjugacy class of `G`.  The classes of pairs
`(sigma, tau)` (order 3, involution inverting `sigma`) follow from Cartan's classification, encoded in `S3_CENTRALIZERS`: for
each class `3X` the centralizer `c(sigma)` and the fixed-point subalgebras of the involutions of `c(sigma)` that an inverting
`tau` can induce (outer on `sl9`, on `e6` and `sl3`, on `so14`; any on `e7`; `-1` on a `u(1)`).  `s3_pairs` computes the trace
`2 dim c(sigma)^tau - dim c(sigma)` of `tau` on `e8` for each type and keeps those with the trace of `2A` (24) or `2B` (-8):
seven pairs, `(3A, 2B)`, `(3B, 2A/2B)`, `(3C, 2A/2B)`, `(3D, 2A/2B)`, each realized by one type, hence one class of subgroups
(the four other types have traces 132, 4, 64, 0).  For every realized pair the eight characters of `V_E8^{S_3}`
(`voaclass.lattices.e8`, exact theta series) are compared with the candidate as a multiset of (lowest weight, 16
coefficients): exactly one pair matches each candidate, `(3C, 2A)` for 142, `(3D, 2A)` for 143, `(3B, 2A)` for 164.  Quoted:
the extension to `V_E8` (Kirillov-Ostrik, Huang-Kirillov-Lepowsky, Dong-Mason), the Galois correspondence (Dong-Ren-Xu,
Dong-Ng-Ren), Cartan's classification and the conjugacy of the involutions of one type under `C(sigma)`.  Under 1 s for the
three.  (Group L would also classify them from a seed lattice, an index-3 sublattice of `E8`; see the L section.)

**Inverse orbifolds** (`inverse_orbifold`).  For each admissible current algebra (`inputs.admissible_algebras`, N) an
automorphism `sigma = exp(2 pi i h(0))` of prime order `n` (`ORDER`: 3, 3, 2), `h` in a Cartan subalgebra of `V_1`, with
its type `w = n^2 (h, h)/2 mod n` (`sigma_cases`).  The datum has no invertible object but the vacuum
(`inputs.simple_current_count`), so `Rep V^sigma = B (x) Z(Vec_{Z_n}^w)`, and the characters of `V^sigma` are a vector-valued
modular function for `rho_V (x) rho_{D^w(Z_n)}`.

| Candidate | admissible `V_1` | `sigma` (cases) | outcome |
|---|---|---|---|
| 197 | `A2,4` | centre of `SU(3)`: `(h, h) = 8/3`, type 0, fixes `V_1` | only No. 200 admits a principal part (one); `dim V^sigma_1 = 8`; `g` = Kac coordinates (0, 1, 0) of `G2` |
| 394 | `A2,5` | centre of `SU(3)` (type 0) | only No. 396 passes; `g` as for 197 |
| | `A1,1 + u(1)^5`, `2 A1,1 + u(1)^2`, `A1,1 + A1,8 + u(1)^2` | `mu/3` with `q(mu) = 0` (fixes `V_1`), or `(alpha + mu)/3` with `q(mu) = 2` (type `1 + 2 = 0`, fixes all but 2 currents) | the first lands on No. 396, whose `g` fixes a rank-2 algebra, not the rank of `V_1`; the second only on No. 402, excluded: no VOA |
| 488 | `u(1)` | the involution of the torus, type 0 or 1 | type 1: no principal part; type 0: No. 487 gives `dim V^sigma_1 = 0` (not 1), No. 490 one; `g` = (rotation by pi, +) of `SO(3) x Z_2` |

The case analysis for the `u(1)` algebras of No. 394: `mu` runs over the dual of the lattice of charges of the `u(1)^r` part;
`Delta(mu) V` is invertible, so it is `V` and `q(mu) = (mu, mu)/2` is an integral quadratic form on `F_3^r`, which for
`r >= 2` cannot be 1 on every non-zero vector; so one of the two elements exists for every such `V`.

What is computed:

- **The representation** (`DoubleBlock`, `OrbifoldRep`): `D^w(Z_n)` as a block of `voaclass.residue.representation`
  (labels `(a, b)`, `h = ab/n + w a^2/n^2`, `S = e(-(ab' + a'b)/n - 2w aa'/n^2)/n`, conjugated so that the product is
  `rho_V (x) rho_D`); `S^2 = C`, `(ST)^3 = S^2` checked in balls for both factors.  81, 108, 48 components (45, 60, 48 rows).
- **Certified forms and functions** (`equations`, `certificates`): `voaclass.residue.certified` at 256 bits, weight 2 with
  `N = 10` (3, 2, 3 forms, the number from the dimension formula), weight 0 with `N = 12`; `kappa <= 10^-15.7`.  Nothing is
  recognized or rounded, so no higher precision is needed.
- **Principal parts** (`principal_parts`, `integer_points`): (U), (Z), (O) exact; (R) as exact rational inequalities from
  the balls (midpoint +- radius, real and imaginary parts, `ball_inequalities`); all integer points by interval propagation
  over the rationals (branch on the smallest range).  No bound from the candidate is needed: the constraints confine every
  unknown (without (O) they do not for No. 394, which is why the targets are used).  Every candidate on the datum is a
  target, under every relabelling by an automorphism of the datum (`principal.automorphisms`).
- **Continuations** (`judge`): `certify.enclose` gives balls for every coefficient through `q^10` (radius at most 0.13);
  (P) integral and non-negative, (T) the untwisted sums contain the candidate's rows and the `b = 0` sums the target's,
  (F) the `q^1` ball of `X_(0; 0, 0)` contains `dim V^sigma_1` (`fixed_dimension_is`).
- **The dual automorphism** (`dual_classes`): for `L_{G2}(k)` the classes of order 3 of `G2` by Kac coordinates
  (`inner_classes`: (0, 1, 0) with fixed dimension 8, (1, 0, 1) with 4); for `A1,40^D` the involutions `(rotation by pi, +-)`,
  `(1, -)` of `SO(3) x Z_2` and their fixed-point vacuum characters through `q^10` (`a1_d_involutions`: the universal affine
  `sl2` below grade 41 and the top of `L(40)`; `1, 1, 5, 10, ..., 733, 1349` for `(rot, +)`, 1348 at `q^10` for `(rot, -)`, 3
  currents for `(1, -)`).  The target is classified through `voaclass.classify` (Nos. 200, 396, 490: Theorem A).

**Status.**  All three reproduce `data/classifications.json` (method O, one VOA, no hypothesis).  Time: 198 about 35 s, 502 about 65 s (two types), 400 about 70 s, almost all in the two certificates.  The port added the case
analysis for the three `u(1)` algebras of No. 394 (the paper used only `V_1 = A2,5`).  Tests: `tests/test_classify_orbifold.py` (the pairs
of the twisted doubles and the three candidates, the double blocks, the enumeration, the classes of `G2` and the involutions
of `A1,40^D`; `-m slow`: the three inverse orbifolds).

## Group S: structure computations (`voaclass.classify.structure`)

The paper's subsection "Structure computations" (`sec:clexplicit`).  Fourteen candidates, each with one template: an
ambient VOA that contains every VOA on the candidate (or a commutant of it), a finite set of choices enumerated exactly,
the count, the hypotheses.  The known VOA is always among the solutions (positive control).

**The engine** (`voaclass.classify.weight2`): lattice vertex (super)algebras `V_L` on the C kernel of
`voaclass.exotic.lvoa` with exact rational coefficients (`Lattice(G, lmax)`: keys of any weight, `op` / `op_matrix` the
matrix of `x_(m)` on a set of keys, `prod`, `sugawara`); for an odd lattice the kernel's cocycle is a super cocycle when no
two odd basis vectors occur (checked).  Weight one: `sl2_triple` (Jacobson-Morozov from a weighted Dynkin diagram),
`chevalley` / `diagonal_chevalley` (Chevalley generators from coroots, or the diagonal of commuting regular subalgebras
given by their simple roots), `generated`, `centralizer`.  Weight two: `neutral_commutant` (the states of weight two with
`x_(0) v = 0` for a Cartan element `x` and `y_(m) v = 0`, `m = 0, 1, 2`, for given currents: a kernel solved on rows
independent modulo a prime, then checked on every row), `Space` (coordinates, products `u_i_(1) u_j`, form `u_i_(3) u_j`),
`Basis`, `kernel`, `span_coords`.  Everything is exact; ranks modulo a prime are used only for lower bounds (No. 78).

**The shipped records** `data/classify/structure/<n>.json` (format in [data.md](data.md)): for the recomputed arguments
the expected outcome -- reduced Groebner bases (as sympy strings in the variables named in the record), solution sets in
closed form, solution counts per gauge, the seeds of the constructions (the weighted Dynkin diagram of the sl2 of index 15
in `e7`, the four orthogonal `A2` frames of the sl3 of index 4 in `e8`, the spectrum of the partner's Virasoro vector for
No. 328); the code recomputes and compares, and checks that every shipped solution satisfies the recomputed equations.
For Nos. 198, 368, 369 the records of the case analyses (below).

| No. | argument | recomputed | time |
|---|---|---|---|
| 135 | `e7_twin` | `V_E7`: the sl2 of index 15 from `0000200`, its centralizer (index 24, Sugawara `c = 36/13`), the x-neutral part of `U_2`, `U = Com_{E7,1}(A1,24)` (367 neutral states, dimension 5); the quasi-primary Virasoro vectors of `c = 350/221` with `b_(1) x = 0`: reduced lex Groebner basis over Q, two rational solutions, kernels 3 (`b = omega_U - omega_A1,15`, checked: No. 136) and 1 (eigenvalue 14/17: No. 135); the partner `W = Com_{V_E8}(P)` from exactly known algebras (`commutant_partner(133, 136, 135)`: the double commutant of No. 133's specification is `P = Ex(A1,1 x A1,15)`, the VOA of No. 136, condition (D) and its certificate hold, and the datum of `P` is computed exactly and is `B08-00138`, the candidate's) | 6 s |
| 578 | `a24_frame` | `V_E8`: sl3 of index 4 as the diagonal of four orthogonal `A2` (shipped frame), its centralizer `t2`, `Com(sl3)_2` x-neutral (18); stage 1 (`b`, `c = 25/26`, five gauges over `Q(sqrt -3)`: one solution, none `t2`-invariant), stage 2 (`a`, `c = 7/10`, three gauges: one solution); `c(a + b) = 108/65`, `c(omega - a - b) = 804/455`; the order-3 torus element permuting the three lines of `t2`; the non-zero weights of `t2` on `U_2` have exactly three different kernels, the lines `l0/l1 = 1, w, w^2` (`t2_kernel_lines`, exact over `Q(sqrt -3)`), `x = y1 - y0` spanning the first; the partner, the gluing of `M(5,4)` and `M(13,12)_E6`, has the datum `B12-01261` (`glued_601_datum`: the product of the centralizers of the Ising parts, fusion rules by `standard.gluing.factor`, matched by fusion rules and twists; its conjugate is `B12-01214`) | 12 s |
| 328 | `sp6_pair` | the weight-two algebra of `C3,1` in `V_A5` (`sp6` = folded `sl6`, 21; `L(1,0)_2`: 126, quasi-primary 105, Sugawara `c = 21/5`); six direction classes, the cubic (root 36/35), the principal direction (`(x, x) = 70`); `b` (`c = 252/185`, four gauges: two solutions, kernels 3 and 1), then `e` in `Com(b)_2` (5) with `c = 35/19`, its spectrum on `sp6`, `dim Com(e)_2 = 2`, `a = omega - e - b` of `c = 700/703`; the partner `W = Com_{V_E8}(Ex(A1,36))` (`commutant_partner(330, 332, 331)`: double commutant the VOA of No. 329, its datum computed exactly: `B11-00042`) | 7 s |
| 78 | `d4_commutant` | residue test with `D4,1` (one principal part, `char C = 1, 0, 3, 4, 10, 16, ...`); the three fermion sectors `V_{M_a}` (odd lattice, embeddings of `W = V_{sqrt2 A2}` checked as homomorphisms), the minors of `(u_b(1) G_a, G_a)`, the 27 types (only AAA, CCC), the CCC Groebner basis (two solutions over `Q(i, sqrt 7)`), three `c = 7/10` vectors with `t_1 + t_2 + t_3 = (21/20) omega`, exchange by `-1` (exact), generated dimensions `1, 0, 3, 4, 10, 16` (rank mod `10^9 + 9`) and 12 > 10 for AAA | 12 s |
| 375, 376, 549 | `d4_commutant` | No. 78, and: 31 + 50 = 81 currents and the characters of No. 375 = No. 78 x `A1,1`; the semion reduction (382) and the Fibonacci gluing with `G2,1` (563) give the characters of No. 78 (exact, 16 levels) | + 0.1 s |
| 305 | `d5_frame` | residue test with `D5,1` (two forms, one principal part, `char C = 1, 0, 2, 2, 5, 7, ...`); the unitary pairs with sum 91/55; `N = 1` unitarity; the weights of `L(21/22, 0)`; of the three candidate structures only `T(0) [M(0) + M(8)] + T(3/2) [M(7/2) + M(45/2)]` has the character of `C` through `q^9` | 4 s |
| 221 | `e8_level_rank` | `V_E8 = sum L_A4,2(mu) x PF5` (exact through `q^7`), the vacuum row = the five simple currents, the self-dual solutions of the weight-two count (both contain the 50-dimensional tops) | 0.1 s |
| 579 | `subcategory_gluing` | the invertible objects of the datum (only the unit); the fusion subcategories of `A1,3` and `B2,1` and the invertible objects centralizing each; residue tests with all modules of `A1,3` (five principal parts, the survivor has `dim C_1 = 4 != 9`) and of `B2,1` (none); the datum of `C`, exactly (`commutant_datum_596`: `Q` = the centralizer of the Fibonacci object of twist 2/5 of `B12-01214`, `Q x S^rev` matched with `B12-00631` by fusion rules and twists, `Q` without invertible objects but the unit); among the candidates on `B12-00631` with `c = 59/13`, `n_1 = 9` only No. 459 admits `A2,1 + u(1)`; No. 459 has one VOA and two invertible objects | 9 s |
| 454 | `mirror_gluing` | residue test with `F4,1` (one principal part, reproducing the candidate); `c(A1,8) + c(C') = 138/35`; the spins of the datum of No. 45 are those of `Fib(2/5) x PSU(2)_5`; the datum of `E_ij` exactly (`glued_datum_468`: `R x Fib(2/5)`, `R` the centralizer of the two Fibonacci objects of `B12-00583`, matched with `B06-00016`, the datum of No. 45); No. 45 is the only candidate there at this central charge, with one VOA | 1 s |

**Nos. 198, 368, 369: the searches.**  Every VOA on these candidates is `Com_U(e)` in `U = E6,1 x G2,1`, resp. `G2,1 x A4,1`, and `e` is
unique up to automorphisms of `U`.  Nothing is taken from a record of an earlier computation:

| module | what it computes |
|---|---|
| `spectra.py` | the forced spectra of `e`, `a`, `b` on `U_1` and `U_2`, by affine branching from the known VOAs Nos. 200 and 370 |
| `tori.py` | the classes of possible stabilizing tori (flats of the weights of `U_2` up to the Weyl group: 1115 for `G2 + A4`), the lattice condition, the bound from spectral flow |
| `cutspace.py` | for a class, the space of possible vectors in a lattice VOA and its polynomial system |
| `assignments.py` | the distributions of the spectrum over the charge blocks; the normalizations of a torus |
| `ideals.py` | exact decision of a system: linear propagation, Macaulay matrices of degree 3 and 4, Groebner bases |
| `searches.py` | the five searches below; `python -m voaclass.classify.searches [name ...] [--jobs N]` recomputes them and compares with `data/classify/structure/searches.json` (`--ship` writes it) |

| search | result | time |
|---|---|---|
| `u1cubed` (No. 198, `A2,1 + u(1)^3`) | 19 classes, no consistent distribution | 40 s |
| `a112` (No. 198, `A2,1 + A1,12`) | two distributions; one empty, one with exactly 12 solutions, permuted freely by a group `S3 x Z2` of order 12 | 20 s |
| `b373` | 41 classes, 1769 distributions, one not empty; one orbit (an `SL2` and a torus normalize it to one rational point) | 2 min |
| `a373` | 43 unknowns, 528 normalizations, all empty but one; there two solutions `t^2 = 1/2000`, exchanged by a torus element of order two | 7 min |
| `e374` | 41 classes, 88112 distributions, one not empty; a torus normalizes it to one rational point | 65 min (3 processes) |

Two facts corrected an earlier version: the lattice condition leaves 19 classes of No. 198, not 18, and the products `x_(1) y` and
`y_(1) x` of two quasi-primary vectors of weight two differ by a derivative, so both orders enter the equations.  The searches find
the known VOAs, which is the control.

The facts of the arguments listed in `QUOTED` (the gluing principle and the reductions to `Com_U(e)`, Dynkin's and
Minchenko's classes, Dong-Lin, Creutzig-Kanade-McRae, the semion and Fibonacci reductions, the classification of the
targets Nos. 45 and 459 read from `data/classifications.json`).

**Status.**  All 14 reproduce `data/classifications.json` (method S, one VOA, hypotheses): `python -m voaclass.classify S`
about 100 s (T, L, G, O are tried first), the structure computations alone about 45 s on one core.  The port found two
statements of the paper to correct (now corrected): No. 579's datum has no non-trivial invertible object (the paper said
exactly one), and No. 78's Groebner computation leaves the type AAA as well, excluded by the dimension count at weight 4.
Tests: `tests/test_classify_structure.py` (the engine on `A1`, `A2 + A2`, `A2`; the odd-lattice cocycle and the sector
embeddings; each of the 14; `-m slow`: the sweep through `voaclass.classify`).

