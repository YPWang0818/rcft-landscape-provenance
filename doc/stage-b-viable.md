# Stage B (viable): the companion paper's candidates and viable candidates at 1 < c <= 8

`voaclass.viable` reimplements, independently, the pipeline of the companion paper (*The Landscape of Rational Conformal Field
Theories I: Bootstrapping Characters*, Wang, Huang and Lee) that turns admissible character vectors into **candidates** and **viable candidates**, and applies it to every
admissible vector that stage A finds at `1 < c <= 8` (`doc/stage-a.md`). The paper uses it to make the list of 596 candidates from
the 608 vectors of stage A (Section 5, "The tests of the companion paper"); its results do not depend on it, since the
arguments of Section 6 also exclude the twelve vectors it removes. (In the rest of the documentation "stage B" also names the identifications and
exclusions that follow stage A; this page is only about the viable pipeline.)

The definitions, as the companion paper states them:

- a **candidate** is an admissible character vector that passes the *tests from the currents* (below);
- a **viable candidate** is a candidate that glues with every known partner (a VOA on the complex conjugate datum at
  central charge `24 - c`), and with itself for a self-conjugate datum at `c = 12` (never in this window), and passes the
  *commutant test* (in the companion paper only at `8 < c < 16`; here at every `c <= 8`).

```bash
python -m voaclass.viable --jobs 3                    # all stages -> data/viable/{currents,gluing,commutant,summary}.json
python -m voaclass.viable --stage currents|gluing|commutant|summary --jobs 3
python -m voaclass.viable --check --jobs 3            # re-verify every record
pytest tests/test_viable.py
```

Per-datum results are cached in `logs/viable/` (resumable; `--fresh` ignores the cache).

## Result

| | number |
|---|---|
| admissible vectors of stage A (orbits / arrangements) | 734 / 971 |
| candidates (pass the tests from the currents; orbits / arrangements) | 597 / 633 |
| candidates among the 608 vectors of stage A | 596: all but the twelve vectors listed under `removed` in `data/candidates.json` ("stage B: the tests from the currents") |
| other candidates | 1: `B10-00303/0,1,2` (dropped by stage A's gluing test) |
| excluded by gluing (stage A's partners) | 1: `B10-00303/0,1,2` (partner `Ex(D8,3)`) |
| excluded by the commutant test (stage A's partners, hosts of central charge 24) | 0 |
| **viable** | **596** = the 608 minus the 12 above |

So the 22 vectors that the paper excludes split exactly as follows: the 12 above fail the tests from the currents, and **the other
ten (Nos. 196, 199, 220, 367, 373, 393, 395, 397, 402, 489) are viable**: they are excluded only by the arguments of the paper.
No identified candidate is excluded by any test of this stage. These numbers agree with the companion paper's own lists at
`c <= 8` (597 candidates, 596 viable).

The data of the ten have no partner in stage A's list (B09-00082, B09-00150, B12-00071, B12-00101, B12-00200, B12-00282,
B12-00772), so the commutant test cannot reach them with hosts of central charge 24. Of the 596, 336 are tested by
at least one eligible partner (772 of stage A's 1340 partner records are eligible: affine VOAs or extensions of them without
new currents; 234 data have one).

### Beyond the definition: hosts of central charge 8 and 16

Stage A's partner list has no holomorphic factor (an `E8,1` factor adds nothing to the gluing constant `N`). For the
commutant test a partner `W' (x) E8,1` at `24 - c` amounts to `W'` at `16 - c` in a holomorphic host of central charge 16
(`V_E8^2` or `V_D16+`), and `W' (x) E8,1^2` to `W'` at `8 - c` in `V_E8`. `voaclass.viable.smallhosts` runs the same test with
these hosts and two sources of partners from this repository (`partners(atlas_id)`):

- (a) the identified candidates on the conjugate datum (whose window representative is at `8 - c`), host `V_E8` (or
  central charge 16 when `c = 8`); the matching with the objects of the datum is computed exactly in `Q(zeta_N)`;
- (b) the partners of the classification with hosts of central charge 8 and 16 (`data/partners.json`), a soundness control.

**This is not part of the companion paper's definition** and does not change the count of viable candidates; it is recorded
separately (`beyond_definition` in `commutant.json` and `summary.json`). Result: of the 596 viable candidates 172 are tested this way and one is excluded, **No. 220**, by the
identified candidate No. 219 (an extension of `A1,28` at `c = 14/5`, no hypothesis) in `V_E8`: `n_1 = 10` and
`m = {1/15: 18, 1/5: 105, 2/5: 49, 2/3: 63}` are not attainable by an `sl_2` of index 28 in `e8`; the premise (the datum
determines its category) is proved for its datum by `voaclass.gluing.category`. So 595 would remain with these hosts. Of the 89 partners of
`data/partners.json`, 33 are read (the others have a fixed point below weight one or a label layout the reader does not
handle) and 32 are tested: none excludes its candidate, as it must not. The identified partners of (a): 160 tests, one
exclusion (No. 220). The exclusion of No. 220 agrees
with the repository's own exclusion of No. 220 by the gluing principle with a host of central charge 8 (`voaclass.gluing`).

## The tests from the currents (`voaclass.viable.currents`, `.index`, `.lie`)

`V` is a unitary, strongly rational VOA on the datum, `d = n_1 = dim V_1`, `V_1 = (+)_j g_j (+) u(1)^A` reductive with positive
integer levels (Dong-Mason). The test asks for ONE algebra of dimension `d` (every simple type, every level <= 60 one by one,
higher levels as one class with a Sugawara central charge in `[c(61), min(dim, c)]`) that passes all of the following (rows on
the grid of stage A; lowest level `n0` of a row = its first non-zero coefficient; cells `n <= 8`):

| Condition | Statement | Why it holds |
|---|---|---|
| room (2.77) | `a_{r,n0+1} >= a_{r,n0} max(0, d - a_{r,n0}^2 + 1)` | the simple ideals acting faithfully on the lowest space have total dimension `<= a^2 - 1`; the other currents give independent states `J_{-1} w` (positive Gram matrix) |
| (1) coset | `c' = c - c_g - A` is `0`, `1 - 6/(m(m+1))` or `>= 1` | Friedan-Qiu-Shenker |
| (2) vacuum | `a_{0,n} >= [q^n] ch L_g(k) / phi^A ch L(c',0)` | the three commuting simple VOAs generate their tensor product |
| (3) lowest states | the lowest space is a sum of products of integrable `L(lambda_j)` with `sum h(lambda_j) <= h` and an allowed leftover (`0` if `c' = A = 0`, a Kac weight if `c'` is minimal and `A = 0`) | unitarity, `L_0 = L_0^g + L_0^{u(1)} + L_0'` |
| (4) first descendants | for the ideals acting trivially on a lowest space (dimension `D`): `a_{r,n0+1} >= a_{r,n0} (D + 1)` | `J_{-1} w` and `L_{-1} w` are independent |
| (5) weight two | for every sum `s` of ideals: `T^s - (c_s/24) E_2 chi` lies in `M_2`, `0 <= T^s <= (h + n) a - c_s sum sigma_1(m) a_{n-m}`, `T_{0,0} = 0`, `T_{0,1} = dim s - c_s`, and on a trivially acted lowest space `T = 0`, next level `T >= a (dim s - c_s)` | `T^s` is the trace of the zero-mode part of the Sugawara `L_0^s`. Zhu's recursion with `J[-1]J = J_{-1}J - (k/12) 1` shows that `tr (L_0^s - c_s/24)` and `tr (zero-mode part) - (c_s/24) E_2 chi` are the same weight-two form, so the oscillator part is exactly `c_s sum sigma_1(m) a_{n-m}` |
| (6) integer index | for every simple ideal with `k <= 60`: `I = tr H_0^2 / 2` (`H` a long coroot) is a non-negative integer in `(k/12) E_2 chi + M_2`, `I_{0,1} = 2 h^vee`, bounded as in (5); on the lowest level a sum of indices of allowed integrable modules, elsewhere an `sl_2` multiplet sum `sum m(m^2-1)/6` | the multiplets of the `sl_2` of a long root |

`M_2` is stage A's exact space of weight-two forms (`voaclass.stage_a.weight2`), not the companion paper's description of it.
Every linear program of (5) is solved once per `(dim s, trivially acted rows)` as the interval of the charge `c_s` it allows;
its ends are proved by rational dual vectors (an empty system by a Farkas vector), verified exactly
(`voaclass.moments.lp`); a bound that cannot be made exact is not used (counted as `lp_unproved`). (6) is an exhaustive integer
search (interval propagation and bisection, deterministic); no search reached its limit.

**Certificate** of an excluded vector (`currents.json`): the ideals rejected alone with their condition, the number of
algebras rejected per condition, the integer searches, and the charge intervals with their dual or Farkas vectors. The check
(`currents.check`) verifies every interval exactly, then repeats the enumeration and the integer searches without any linear
program; the vector must be excluded again.

## Gluing (`voaclass.viable.run.run_gluing`)

Stage A's gluing test (`voaclass.stage_a.partners.glue`) with every partner of `data/stage_a/partners.json.gz`. Each vector
records every partner, its status (`proved`, or `hypothesis commutant` when a factor is a commutant), and the premise of the
gluing principle for the datum: proved when `voaclass.gluing.category` shows that the datum determines its category, else
Hypothesis `mtc`.

## The commutant test (`voaclass.viable.commutant`, `.embeddings`, `.nilpotent`, `.partners`)

If the partner `W` is a conformal extension of `L_g~(k)` with `W_1 = g~` semisimple (`partners.algebra`: the factor names
read as affine algebras, `dim g~ = n_1(W)` from W's character and `c_Sug(g~) = c(W)`), then in the holomorphic VOA
`U = (+) V_a (x) W_pi(a)` of central charge 24, `g~` sits in `U_1` with the levels as Dynkin indices, and
`U_1 = V_1 (+) g~ (+) (+)_a (V_a)_{1-x} (x) (W_pi(a))_x`. The states of `W` below weight one lie in `L(lambda)` of Sugawara
weight exactly their weight, so under `g~`: `n_1(V)` singlets, one adjoint of each factor from `g~` itself, and in Sugawara
weight `x` the dimension `m(x) = sum a b` over the matched pairs with weights `1 - x` and `x`. The vector is excluded by `W` when
for no matching `pi` that glues, no host and no homomorphism `g~ -> U_1` gives these numbers.

Homomorphisms into a host `U_1 = (+)_b G_b` (`embeddings`): a factor `g_a` acts on `G_b` with index `j_{a,b}`,
`sum_b j_{a,b} K_b = k_a`. Into a classical `G_b` a homomorphism is a representation on the defining space of the right
type (Malcev): every one is listed and the adjoint decomposed (`V (x) V* - 1`, `Lambda^2 V`, `S^2 V`; Racah-Speiser, exact).
Into an exceptional `G_b` the images of the simple coroots are enumerated in the coroot lattice with the Gram matrix of the
index, up to the Weyl group (dominant first vector, then dominant for the stabilizer); kept when the projected roots form a
module containing every adjoint and when the image of every root `sl_2` and of the principal `sl_2` of each factor is the
characteristic of an `sl_2` of `G_b` (E6, E7, E8: exactly, `nilpotent.characteristics`: exact witnesses `[e, f] = h` in the
Lie algebra built from the root lattice, all 20, 44, 69 orbits found; F4, G2: labels in `{0, 1, 2}`). This list is complete;
an option that is neither classical, regular, nor a single `sl_2` in E6-E8 may be spurious (`kind = "lattice"`), which can
only weaken the test. A survivor that passes only through such options is flagged `lattice_only`: 180 of the 336 tested
viable candidates. For them the test is possibly weaker than the companion paper's (which lists the embeddings themselves);
at `8 < c < 16` this never cost an exclusion (below).

**Validation against the companion paper's results at `8 < c < 16`** (the companion paper's database, used for validation only, not shipped):
all 845 candidates (957 rows, 92 partners) that the companion paper excludes by the commutant test are excluded here too; for 80 randomly
chosen affine-conformal partners of its list, the 1099 (candidate, partner) pairs with its non-excluded candidates of the
right rank and central charge give: 615 without a matching (not the conjugate datum), 89 with a partner that has new
currents (not eligible), 1 not computed (a space without coordinates, a limitation of the validation script), and **394
pairs (372 candidates, 70 partners) that pass, none excluded**. Both runs were repeated with the final code. Its worked example (`c = 10`, `n_1 = 56`, partner `Ex(C3,2 x D7,1)`:
19, 20, 25, 27, 35, 39, 43, 55 or 81 currents in the 69 hosts) is reproduced exactly (`tests/test_viable.py`).

## Resources

Measured with `/usr/bin/time -v` on a shared 6-core host (15 GB RAM), CPU = user + system seconds of all processes, peak RSS =
the largest single process.

| Run | Processes | CPU | Wall | Peak RSS |
|---|---|---|---|---|
| `python -m voaclass.viable --stage currents --jobs 3` | 3 | 2011 s (0.56 h) | 11 min 25 s | 302 MB |
| `python -m voaclass.viable --stage gluing --jobs 3` | 3 | 558 s (0.16 h) | 3 min 10 s | 282 MB |
| `python -m voaclass.viable --stage commutant --jobs 3` | 3 | 4661 s (1.29 h) | 26 min 13 s | 332 MB |
| `python -m voaclass.viable --stage summary` | 1 | 1 s (0.00 h) | 0 min 0 s | 118 MB |
| `python -m voaclass.viable --check --jobs 3` | 3 | 7250 s (2.01 h) | 42 min 6 s | 334 MB |
| `pytest tests/test_viable.py` | 1 | 66 s (0.02 h) | 1 min 49 s | 330 MB |
| `validation at 8 < c < 16: the companion paper's 845 'no commutant' exclusions (not shipped)` | 3 | 346 s (0.10 h) | 2 min 50 s | 174 MB |
| `validation at 8 < c < 16: 1099 (candidate, partner) pairs of the companion paper's survivors (not shipped)` | 3 | 405 s (0.11 h) | 3 min 9 s | 131 MB |

The numbers are also in `data/viable/resources.json` (and in `summary.json`); every vector of `currents.json` and
`commutant.json` carries its own `seconds` and `cpu_seconds`, every datum its `peak_rss_mb`. Not measured: the prototype
runs made while the code was written (superseded by the runs above).

## Files

| File | Content |
|---|---|
| `data/viable/currents.json` | every orbit: verdict, a passing algebra or the certificate |
| `data/viable/gluing.json` | every candidate: every partner, its status, the glued constants, the premise |
| `data/viable/commutant.json` | every candidate: every partner with host 24 (eligible or why not), matchings, `n_1`, `m(x)`, the hosts that give them; `beyond_definition`: the same with hosts 8 and 16 |
| `data/viable/summary.json` | the counts above, the fate of the 12, the 10 and `B10-00303/0,1,2` |
