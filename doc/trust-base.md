# What a reader must trust

The paper proves its results from the hypotheses, the cited theorems and the computations listed here. This page lists
everything that is taken on trust: the software, the published theorems, the preprints, the hypotheses and the data. Everything
else is checked by the code of this repository (see `INDEX.md` and `doc/certificates.md`) or proved in the paper.

## 1. Software

The computations run on the following software. None of it is formally verified; its results are trusted.

| Software | Version used | Role |
|---|---|---|
| C compiler (gcc) | 13.3 | the C programs in `c-src/` (arithmetic modulo primes, lattice vertex algebras, rank and closure certificates, the solvers of vector-valued modular forms) |
| FLINT (with Arb) | 3.0 | exact integer and rational linear algebra, arithmetic modulo primes, ball arithmetic |
| python-flint | 0.9 | the Python interface to FLINT (exact matrices, `arb`/`acb` balls) |
| Python | 3.12 | drivers, checks and the reference implementations |
| numpy, scipy, sympy, mpmath | see `requirements.txt` | auxiliary linear algebra and exact symbolic steps |
| Singular | 4.3.2 | Gröbner bases and elimination for No. 298 |

Two kinds of trust deserve mention.

- **Floating point.** Floating-point arithmetic is used only to find vectors, which are then verified exactly, and in the
  evaluation of a priori bounds, where every quantity is a sum of non-negative terms with a proved rounding factor, or an
  upper end of a ball.
- **Singular.** The elimination polynomials of No. 298 are computed by Gröbner bases modulo primes in Singular, without
  independent ideal-membership certificates. The paper says so where they are used.

The code is tested (comparisons between the C programs and the Python reference implementations, tamper tests of every
record check, smoke runs compared with the shipped records), not formally verified.

## 2. Published theorems

The paper uses published results on vertex operator algebras and tensor categories, cited where they are used; the full
list is the bibliography of the paper. The ones that carry the most weight in Part III are:

- Zhu's modular invariance, and its extensions to twisted and intertwining operators (Krauel–Miyamoto);
- Huang's braided tensor categories for C2-cofinite rational vertex operator algebras, his Verlinde formula and rigidity;
- Miyamoto's C2-cofiniteness of orbifolds and commutants (2015); McRae's rationality criteria (2021, 2022);
- Creutzig–Kanade–McRae on gluing, Huang–Kirillov–Lepowsky on extensions;
- the unitarity results of Dong–Lin, Gui (Q-systems), Carpi–Gaudio–Giorgetti–Hillier, Abe–Dong and Lam;
- the theory of condensable algebras (Davydov–Müger–Nikshych–Ostrik, Böckenhauer–Evans–Kawahigashi);
- Frenkel–Zhu bimodules, Kac–Wang (Neveu–Schwarz sectors), Adamović (N = 1 minimal models);
- Dong–Mason and Friedan–Qiu–Shenker (the weight-one tests of Stage A);
- representation theory of algebraic groups in positive characteristic (Jantzen), for No. 298.

## 3. Preprints

These results are cited without a refereed publication.

| Preprint | Used for |
|---|---|
| Dong–Jiao–Xu, Theorem 3.1 and Proposition 3.4 | rationality of the algebras of Nos. 163, 269, 297, 333, 399, 400, 401 |
| McRae, rigidity (arXiv:2611.17732) | No. 298; the main proof of that preprint is stated by its author to be AI-generated |
| Huang; Riesen; Dong–Jiao–Xu; Arhancet; Jiao | No. 366, which is cited, not proved here |

Further preprints used in Parts I and II are named in the theorems that use them.

## 4. Hypotheses

Each hypothesis is assumed, not proved, and every result names the ones it uses.

| Name | Statement | Used for |
|---|---|---|
| atlas | the Anyon Atlas lists the modular data of all modular tensor categories of rank at most 12 with positive quantum dimensions | identifications whose datum is read from the Atlas |
| ex-unitary | a simple, strongly rational, unitary VOA with the characters of an exotic candidate has only unitary simple modules | the conformal subalgebras of Nos. 163, 269, 297, 298, 333, 399, 400, 401, and the algebras of No. 366; for Nos. 341, 359 and 360 it is proved by a dual pair |
| ex359 | modulo the prime ideal `p` above 2097097 only: on (1) the blocks of `V_{Gamma_P}` with more than 2000 states (weights 4 and 5) and (2) the sector spaces with more than 3000 states, including the 21 sector levels of weight 7, the kernels found by the randomised method are the true kernels, and the vectors found span them, in the form in which the later computations use them (after the rewriting in the monomial basis of `V_{Gamma_P}`).  Not part of it: the second prime 2097031 (its computations are checks only), the Ising vector (proved exactly), comparisons with random test vectors, kernels on `H_n` | Nos. 359 and 360 (a rerun does not remove it: the method stays randomised; deterministic certificates of part of these kernels exist and are being reviewed) |
| commutant | the commutants in question are C2-cofinite | No. 360 and the commutants of Part II |
| mtc | one modular datum determines its modular category | one standard identification |

## 5. Data

- **The Anyon Atlas** (its list of modular data of rank at most 12) enters through Hypothesis `atlas`.
- **The classification of modular data** used in Stage A is checked by the code (the axioms of modular data in ball
  arithmetic); its completeness is the hypothesis above.

## 6. What the repository does not claim

- The written arguments of the paper, among them our extension of a theorem of McRae (No. 298), the transfer from
  characteristic `p` to characteristic 0, and the proofs for No. 341, have been checked by repeated independent readings,
  but not by a refereed publication.
- The exotic candidates are identified, not classified.
