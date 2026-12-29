# What is certified

<!-- written by scripts/make_index.py; do not edit by hand -->

The result: a vertex operator algebra (unitary, strongly rational, all modules unitary) with central charge `1 < c <= 8` whose modular
data are among those of rank at most 12 in the Anyon Atlas has the characters of one of **596 candidates**; 10 of them do not occur, the
other 586 do. This page says, for every candidate, what is proved,
how it is checked and what it assumes. The files behind it are listed in [doc/certificates.md](doc/certificates.md), the argument in
the paper (`paper/`), what it takes on trust in [doc/trust-base.md](doc/trust-base.md).

| Part | Candidates | Result | How it is certified | Command |
|---|---|---|---|---|
| Candidate list | 596 | no other character vector is possible | exact and ball arithmetic; certificates for the vectors ruled out | `python -m voaclass.stage_a.certified --jobs 3` (about 2 h) |
| Exclusions | 10 | no such algebra exists | recomputed on demand, exact or ball arithmetic; no hypothesis | `python -m voaclass` |
| Classified | 572 | the number of algebras, up to isomorphism, is the one stated | construction and uniqueness recomputed on demand | `python -m voaclass --identifications`, `python -m voaclass.classify all` |
| Identified | 2 | an algebra exists; the list may be incomplete | construction recomputed on demand | `python -m voaclass --identifications` |
| Exotic | 12 | an algebra exists; the list may be incomplete | light steps recomputed; long ones read from shipped records and checked for consistency, recomputed with `--mode full` where the program is included | `python -m voaclass.exotic <n>` |

Two checks on the categories of the exotic candidates (Section "The ambient lattice") run with them, computed in every mode: the
ambient lattices of Nos. 163 and 399 are alone in their genus (stage `genus`: one class, `|O(Lambda)|` = 5806080 and 645120, mass
of the genus = `1/|O(Lambda)|`), and the data of Nos. 341, 359 and 360 are completely anisotropic (stage `anisotropy`,
`voaclass/exotic/condensable.py`: every candidate condensable algebra is refuted by a negative entry of `S b_A`, with the controls
`B10-00224` and `B12-00281`).  The long computations behind the exotic candidates are listed with their records in
[doc/certificates.md](doc/certificates.md), among them No. 359, stage `blocks` (every block of
`V_(Gamma_P)` of weight `<= 5`, 4701 blocks: the images of the sector bases are killed by `T`, independent and as many as the
table says, 16, 89, 640, 3549, 17342; dense nullity on the 4331 blocks of at most 3000 states).

## What is not certified

- **Not a formal proof.** The arguments of the text and the theorems quoted from the literature are not checked by a computer.
- **A record is weaker than a certificate.** The default check of an exotic candidate does not repeat its long computations.
- **Hypotheses.** They are assumed, and each candidate names those it uses:

| Name | Statement | Candidates |
|---|---|---|
| atlas | the Anyon Atlas lists the data of all modular categories of rank at most 12 with positive quantum dimensions | 107 candidates |
| commutant | certain commutants are `C_2`-cofinite | 89, 133, 135, 159, 198, 250, 306, 309, 327, 328, 332, 360, 364, 368, 369, 398, 454, 491, 550, 551, 570, 579, 582 |
| mtc | the datum `B09-00143` determines its modular category | 217 |
| ex-unitary | an algebra with the characters of the candidate has only unitary simple modules | 163, 269, 297, 298, 333, 366, 399, 400, 401 |
| ex359 | modulo the prime ideal above 2097097 only: the kernels found by a randomised method on the blocks of `V_(Gamma_P)` with more than 2000 states (weights 4, 5) and on the sector spaces with more than 3000 states (with the 21 of weight 7) are the true kernels, and the vectors found span them | 359, 360 |

- **Preprints.** Part III uses preprints, one of them (No. 298) with an AI-generated proof; the text marks where.

## Candidate by candidate

*Algebras*: the number up to isomorphism; "at least" where the list is not proved complete. *Existence*, *uniqueness*: the hypotheses
used by each half ("-": none).

| No. | Datum | c | dim V_1 | Result | Algebras | By | Existence | Uniqueness |
|---|---|---|---|---|---|---|---|---|
| 1 | `B02-00000` | 26/5 | 52 | classified | 1 | (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 2 | `B02-00003` | 14/5 | 14 | classified | 1 | (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 3 | `B02-00006` | 7 | 133 | classified | 1 | (E7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 4 | `B03-00000` | 2 | 8 | classified | 1 | SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 5 | `B03-00001` | 6 | 78 | classified | 1 | (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 6 | `B03-00002` | 48/7 | 78 | classified | 1 | Ex(E6,1 L6/7); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 7 | `B03-00009` | 5/2 | 10 | classified | 1 | SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 8 | `B03-00010` | 3/2 | 3 | classified | 1 | SU(2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 9 | `B03-00013` | 13/2 | 78 | classified | 1 | SO(13)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 10 | `B03-00014` | 11/2 | 55 | classified | 1 | SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 11 | `B03-00016` | 7/2 | 21 | classified | 1 | SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 12 | `B03-00020` | 15/2 | 105 | classified | 1 | SO(15)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 13 | `B03-00023` | 9/2 | 36 | classified | 1 | SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 14 | `B04-00002` | 10/3 | 6 | classified | 1 | [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 15 | `B04-00003` | 14/3 | 14 | classified | 1 | (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 16 | `B04-00007` | 4 | 28 | classified | 1 | SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 17 | `B04-00010` | 8 | 120 | classified | 1 | SO(16)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 18 | `B04-00019` | 19/5 | 17 | classified | 1 | SU(2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 19 | `B04-00022` | 31/5 | 55 | classified | 1 | SU(2)_1 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 20 | `B04-00023` | 9/5 | 3 | classified | 1 | SU(2)_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 21 | `B04-00026` | 21/5 | 21 | classified | 1 | Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 22 | `B04-00031` | 6 | 66 | classified | 1 | SO(12)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 23 | `B04-00032` | 2 | 6 | classified | 1 | SU(2)_1 x SU(2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 24 | `B04-00036` | 8 | 136 | classified | 1 | SU(2)_1 x (E7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 25 | `B04-00038` | 12/5 | 3 | classified | 1 | SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 26 | `B04-00039` | 28/5 | 28 | classified | 1 | (G2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 27 | `B04-00042` | 8 | 66 | classified | 1 | (G2)_1 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 28 | `B04-00047` | 5 | 45 | classified | 1 | SO(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 29 | `B04-00048` | 7 | 91 | classified | 1 | SO(14)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 30 | `B04-00050` | 3 | 15 | classified | 1 | SU(4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 31 | `B05-00001` | 6 | 36 | classified | 1 | Sp(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 32 | `B05-00002` | 2 | 3 | classified | 1 | SU(2)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 33 | `B05-00007` | 6 | 52 | classified | 1 | Ex(F4,1 L4/5); current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 34 | `B05-00010` | 18/7 | 3 | classified | 1 | SU(2)_12 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 35 | `B05-00011` | 38/7 | 28 | classified | 1 | Com_{V_E8}(Ex(A1,12)), sl2 of characteristic 00000020; gluing principle with a partner on the conjugate datum | - | - |
| 36 | `B05-00014` | 8 | 134 | classified | 1 | V_L, L = E7 + sqrt(10) Z glued by (56, 1/2); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 37 | `B05-00015` | 4 | 24 | classified | 1 | SU(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 38 | `B05-00018` | 16/11 | 0 | classified | 1 | Ex(K(sl2,9)) = E8,1^3/(E8)_3; gluing principle with a partner on the conjugate datum | - | - |
| 39 | `B05-00023` | 72/11 | 28 | classified | 1 | Com_{V_E8 x V_E8}(F4,2), diagonal f4; gluing principle with a partner on the conjugate datum | - | - |
| 40 | `B06-00001` | 8/3 | 3 | classified | 1 | simple-current extension of `A1,1` x `PF16`; gluing principle with a partner on the conjugate datum | atlas | - |
| 41 | `B06-00001` | 8/3 | 3 | classified | 1 | SU(2)_16 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 42 | `B06-00004` | 16/3 | 8 | classified | 1 | SU(3)_6/Z_3; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 43 | `B06-00007` | 4 | 10 | classified | 1 | `B2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 44 | `B06-00008` | 8 | 79 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 45 | `B06-00016` | 138/35 | 6 | classified | 1 | [SU(2)_3 x SU(2)_5]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 46 | `B06-00020` | 222/35 | 24 | classified | 1 | [SU(2)_5 x Sp(6)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 47 | `B06-00023` | 58/35 | 0 | classified | 1 | simple-current extension of `PF3` x `TriPotts3`; gluing principle with a partner on the conjugate datum | - | - |
| 48 | `B06-00027` | 142/35 | 8 | classified | 1 | simple-current extension of `TriPotts3` x `A2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 49 | `B06-00034` | 16/5 | 8 | classified | 1 | SU(3)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 50 | `B06-00039` | 36/5 | 60 | classified | 1 | SU(3)_1 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 51 | `B06-00041` | 24/5 | 22 | classified | 1 | SU(3)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 52 | `B06-00054` | 55/7 | 55 | classified | 1 | Sp(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 53 | `B06-00054` | 55/7 | 81 | classified | 1 | simple-current extension of `TriPotts3` x `A1,1` x `E6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 54 | `B06-00059` | 15/7 | 3 | classified | 1 | SU(2)_5; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 55 | `B06-00060` | 41/7 | 35 | classified | 1 | simple-current extension of `TriPotts3` x `A5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 56 | `B06-00068` | 8 | 63 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 57 | `B06-00074` | 63/10 | 35 | classified | 1 | SO(7)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 58 | `B06-00077` | 47/10 | 28 | classified | 1 | calE_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 59 | `B06-00078` | 73/10 | 50 | classified | 1 | SO(9)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 60 | `B06-00081` | 57/10 | 45 | classified | 1 | calE_5; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 61 | `B06-00081` | 57/10 | 52 | classified | 1 | M(4,3) x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 62 | `B06-00094` | 33/10 | 14 | classified | 1 | M(4,3) x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 63 | `B06-00097` | 17/10 | 1 | classified | 1 | calE_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 64 | `B06-00102` | 53/10 | 24 | classified | 1 | SO(5)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 65 | `B06-00105` | 37/10 | 15 | classified | 1 | calE_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 66 | `B06-00117` | 67/10 | 55 | classified | 1 | SU(2)_2 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 67 | `B06-00117` | 67/10 | 66 | classified | 1 | calE_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 68 | `B06-00121` | 77/10 | 62 | classified | 1 | SO(5)_1 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 69 | `B06-00121` | 77/10 | 91 | classified | 1 | calE_7; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 70 | `B06-00130` | 43/10 | 17 | classified | 1 | SU(2)_2 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 71 | `B06-00133` | 27/10 | 6 | classified | 1 | calE_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 72 | `B06-00138` | 5 | 35 | classified | 1 | SU(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 73 | `B06-00140` | 7 | 81 | classified | 1 | SU(2)_1 x (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 74 | `B06-00141` | 3 | 11 | classified | 1 | SU(2)_1 x SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 75 | `B06-00148` | 58/13 | 21 | classified | 1 | commutant in the `E_8` lattice algebra; gluing principle with a partner on the conjugate datum | - | - |
| 76 | `B06-00151` | 46/13 | 6 | classified | 1 | [SU(2)_1 x SU(2)_11]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 77 | `B06-00157` | 6 | 14 | classified | 1 | `G2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 78 | `B06-00157` | 6 | 28 | classified | 1 | G2,3 / Z3 (inner, centralizer A2); explicit structure computations | - | - |
| 79 | `B06-00161` | 13/2 | 58 | classified | 1 | SU(2)_1 x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 80 | `B06-00162` | 11/2 | 39 | classified | 1 | SU(2)_1 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 81 | `B06-00165` | 5/2 | 6 | classified | 1 | SU(2)_1 x SU(2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 82 | `B06-00166` | 3/2 | 3 | classified | 1 | M(4,3) x SU(2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 83 | `B06-00184` | 7/2 | 13 | classified | 1 | SU(2)_1 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 84 | `B06-00188` | 15/2 | 81 | classified | 1 | SU(2)_1 x SO(13)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 85 | `B06-00188` | 15/2 | 133 | classified | 1 | M(4,3) x (E7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 86 | `B06-00191` | 9/2 | 24 | classified | 1 | SU(2)_1 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 87 | `B07-00000` | 6 | 48 | classified | 1 | SU(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 88 | `B07-00001` | 2 | 4 | classified | 1 | Lattice[[2,1],[1,4]]; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 89 | `B07-00006` | 58/11 | 24 | classified | 1 | Com_{V_E8}(A1,20), the principal sl2 of a regular A4 (V_1 = A4,1); gluing principle with a partner on the conjugate datum | commutant | - |
| 90 | `B07-00007` | 30/11 | 3 | classified | 1 | SU(2)_20 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 91 | `B07-00016` | 6 | 21 | classified | 1 | `B3,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 92 | `B07-00017` | 2 | 1 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 93 | `B07-00023` | 7 | 16 | classified | 1 | Ex(A2,5 A2,1); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 94 | `B07-00026` | 19/4 | 13 | classified | 1 | [SU(2)_6 x SO(5)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 95 | `B07-00029` | 29/4 | 48 | classified | 1 | [SU(2)_6 x SO(10)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 96 | `B07-00029` | 29/4 | 78 | classified | 1 | simple-current extension of `PF6` x `E6,1`; gluing principle with a partner on the conjugate datum | - | - |
| 97 | `B07-00037` | 13/4 | 4 | classified | 1 | [SU(2)_6 x SO(2)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 98 | `B07-00041` | 21/4 | 18 | classified | 1 | [SU(2)_6 x SU(4)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 99 | `B07-00046` | 27/4 | 39 | classified | 1 | [SU(2)_6 x SO(9)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 100 | `B07-00054` | 11/4 | 3 | classified | 1 | simple-current extension of `M(4,3)` x `A1,6`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 101 | `B07-00059` | 25/4 | 31 | classified | 1 | [SU(2)_6 x SO(8)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 102 | `B07-00060` | 23/4 | 24 | classified | 1 | [SU(2)_6 x SO(7)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 103 | `B07-00067` | 9/4 | 3 | classified | 1 | SU(2)_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 104 | `B07-00072` | 15/4 | 6 | classified | 1 | [SU(2)_6 x SO(3)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 105 | `B07-00080` | 31/4 | 58 | classified | 1 | [SU(2)_6 x SO(11)_1]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 106 | `B07-00080` | 31/4 | 78 | classified | 1 | simple-current extension of `M(4,3)` x `PF6` x `E6,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 107 | `B07-00087` | 17/4 | 9 | classified | 1 | [SU(2)_6 x SO(4)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 108 | `B07-00092` | 32/5 | 28 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 109 | `B08-00016` | 24/5 | 20 | classified | 1 | SU(2)_1 x SU(2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 110 | `B08-00019` | 36/5 | 58 | classified | 1 | SU(2)_1 x SU(2)_1 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 111 | `B08-00019` | 36/5 | 78 | classified | 1 | simple-current extension of `M(5,4)` x `B6,1`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 112 | `B08-00023` | 16/5 | 10 | classified | 1 | simple-current extension of `M(5,4)` x `B2,1`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 113 | `B08-00036` | 14/5 | 6 | classified | 1 | SU(2)_1 x SU(2)_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 114 | `B08-00039` | 26/5 | 24 | classified | 1 | SU(2)_1 x Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 115 | `B08-00048` | 26/5 | 36 | classified | 1 | simple-current extension of `M(5,4)` x `B4,1`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 116 | `B08-00056` | 6/5 | 0 | classified | 1 | simple-current extension of `M(4,3)` x `M(5,4)`; gluing principle with a partner on the conjugate datum | atlas | - |
| 117 | `B08-00059` | 34/5 | 42 | classified | 1 | SO(8)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 118 | `B08-00079` | 21/5 | 21 | classified | 1 | simple-current extension of `M(5,4)` x `B3,1`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 119 | `B08-00080` | 39/5 | 59 | classified | 1 | SO(10)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 120 | `B08-00083` | 11/5 | 3 | classified | 1 | simple-current extension of `M(5,4)` x `A1,2`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 121 | `B08-00084` | 29/5 | 29 | classified | 1 | SU(4)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 122 | `B08-00088` | 19/5 | 15 | classified | 1 | (G2)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 123 | `B08-00091` | 31/5 | 53 | classified | 1 | (F4)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 124 | `B08-00091` | 31/5 | 55 | classified | 1 | simple-current extension of `M(5,4)` x `B5,1`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 125 | `B08-00096` | 7 | 63 | classified | 1 | SU(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 126 | `B08-00098` | 7 | 79 | classified | 1 | simple-current extension of `U1(24)` x `E6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 127 | `B08-00102` | 8 | 36 | classified | 1 | `B4,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 128 | `B08-00102` | 8 | 63 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 129 | `B08-00103` | 8 | 42 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 130 | `B08-00114` | 5 | 31 | classified | 1 | SU(2)_1 x SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 131 | `B08-00115` | 3 | 9 | classified | 1 | SU(2)_1 x SU(2)_1 x SU(2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 132 | `B08-00126` | 7 | 69 | classified | 1 | SU(2)_1 x SO(12)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 133 | `B08-00133` | 74/17 | 3 | classified | 1 | commutant in the `E_8` lattice algebra; gluing principle with a partner on the conjugate datum | commutant | - |
| 134 | `B08-00138` | 62/17 | 3 | classified | 1 | explicit construction; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 135 | `B08-00138` | 62/17 | 4 | classified | 1 | simple-current extension of `A1,1` x `U1(30)` x `PF15`; explicit structure computations | - | commutant |
| 136 | `B08-00138` | 62/17 | 6 | classified | 1 | simple-current extension of `A1,1` x `A1,15`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 137 | `B08-00166` | 4 | 18 | classified | 1 | SU(2)_1 x SU(4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 138 | `B08-00167` | 8 | 94 | classified | 1 | SU(2)_1 x SO(14)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 139 | `B08-00167` | 8 | 134 | classified | 1 | (E7)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 140 | `B08-00174` | 6 | 48 | classified | 1 | SU(2)_1 x SO(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 141 | `B08-00175` | 2 | 4 | classified | 1 | SU(2)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 142 | `B08-00178` | 8 | 79 | classified | 1 | `S_3` orbifold in the `E_8` lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 143 | `B08-00179` | 8 | 58 | classified | 1 | `S_3` orbifold in the `E_8` lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 144 | `B08-00181` | 92/15 | 20 | classified | 1 | (G2)_1 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 145 | `B08-00181` | 92/15 | 52 | classified | 1 | commutant (coset); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 146 | `B08-00183` | 112/15 | 28 | classified | 1 | (G2)_1 x (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 147 | `B08-00183` | 112/15 | 52 | classified | 1 | (G2,1 x G2,2) / Z3 (inner, (h, alpha_j) = (1/3, 0) on both: centralizer A2 x A2); gluing principle with a partner on the conjugate datum | - | - |
| 148 | `B08-00183` | 112/15 | 78 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 149 | `B08-00217` | 13/3 | 9 | classified | 1 | SU(2)_1 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 150 | `B08-00220` | 17/3 | 17 | classified | 1 | SU(2)_1 x (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 151 | `B08-00223` | 7/3 | 3 | classified | 1 | SU(2)_7; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 152 | `B08-00231` | 4 | 6 | classified | 1 | simple-current extension of `A1,4` x `A1,4`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 153 | `B08-00233` | 8 | 39 | classified | 1 | simple-current extension of `A1,4` x `C4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 154 | `B08-00244` | 23/5 | 17 | classified | 1 | SU(2)_3 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 155 | `B08-00247` | 17/5 | 6 | classified | 1 | SU(2)_1 x SU(2)_8 D; gluing principle with a partner on the conjugate datum | - | - |
| 156 | `B08-00248` | 33/5 | 31 | classified | 1 | SU(2)_1 x (G2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 157 | `B08-00265` | 7 | 35 | classified | 1 | Sp(6)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 158 | `B08-00265` | 7 | 55 | classified | 1 | SU(2)_3 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 159 | `B08-00271` | 68/13 | 6 | classified | 1 | Com_E8(A1,k^D); gluing principle with a partner on the conjugate datum | commutant | - |
| 160 | `B08-00280` | 36/13 | 0 | classified | 1 | A1,24^D // (Z2 x Z2) (non-toral Klein four-group in SO(3)); gluing principle with a partner on the conjugate datum | - | - |
| 161 | `B08-00280` | 36/13 | 1 | classified | 1 | simple-current extension of `U1(12)` x `PF24`; gluing principle with a partner on the conjugate datum | atlas | - |
| 162 | `B08-00280` | 36/13 | 3 | classified | 1 | simple-current extension of `A1,24`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 163 | `B08-00283` | 8 | 29 | exotic | at least 1 | in the lattice algebra of a glued lattice of rank 8; records partly from the original computation | atlas, ex-unitary | open |
| 164 | `B08-00285` | 8 | 55 | classified | 1 | `S_3` orbifold in the `E_8` lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 165 | `B08-00286` | 26/5 | 17 | classified | 1 | (G2)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 166 | `B08-00290` | 38/5 | 55 | classified | 1 | (F4)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 167 | `B08-00290` | 38/5 | 55 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 168 | `B09-00001` | 7/2 | 11 | classified | 1 | simple-current extension of `U1(12)` x `B2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 169 | `B09-00004` | 7/2 | 11 | classified | 1 | SU(2)_2 x SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 170 | `B09-00009` | 15/2 | 79 | classified | 1 | simple-current extension of `U1(12)` x `B6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 171 | `B09-00009` | 15/2 | 81 | classified | 1 | SU(2)_2 x (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 172 | `B09-00011` | 9/2 | 22 | classified | 1 | simple-current extension of `U1(12)` x `B3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 173 | `B09-00012` | 15/2 | 63 | classified | 1 | SU(3)_1 x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 174 | `B09-00014` | 9/2 | 18 | classified | 1 | SU(3)_1 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 175 | `B09-00018` | 13/2 | 44 | classified | 1 | SU(3)_1 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 176 | `B09-00021` | 11/2 | 37 | classified | 1 | simple-current extension of `U1(12)` x `B4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 177 | `B09-00023` | 5/2 | 4 | classified | 1 | simple-current extension of `U1(12)` x `A1,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 178 | `B09-00024` | 11/2 | 29 | classified | 1 | SU(3)_1 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 179 | `B09-00026` | 5/2 | 8 | classified | 1 | M(4,3) x SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 180 | `B09-00029` | 3/2 | 1 | classified | 1 | simple-current extension of `M(4,3)` x `U1(12)`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 181 | `B09-00031` | 13/2 | 56 | classified | 1 | simple-current extension of `U1(12)` x `B5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 182 | `B09-00031` | 13/2 | 78 | classified | 1 | M(4,3) x (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 183 | `B09-00034` | 40/7 | 10 | classified | 1 | simple-current extension of `B2,4`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 184 | `B09-00034` | 40/7 | 16 | classified | 1 | simple-current extension of `TriPotts3` x `TriPotts3` x `A2,1` x `A2,1`; gluing principle with a partner on the conjugate datum | - | - |
| 185 | `B09-00035` | 16/7 | 0 | classified | 1 | simple-current extension of `PF5` x `PF5`; gluing principle with a partner on the conjugate datum | - | - |
| 186 | `B09-00045` | 2 | 1 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 187 | `B09-00047` | 6 | 20 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 188 | `B09-00050` | 6 | 36 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 189 | `B09-00052` | 34/7 | 16 | classified | 1 | simple-current extension of `TriPotts3` x `A2,1` x `A2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 190 | `B09-00059` | 50/7 | 38 | classified | 1 | simple-current extension of `A1,5` x `A5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 191 | `B09-00063` | 22/7 | 4 | classified | 1 | simple-current extension of `U1(6)` x `A1,5`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 192 | `B09-00069` | 7 | 46 | classified | 1 | SO(5)_1 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 193 | `B09-00069` | 7 | 78 | classified | 1 | M(4,3) x SO(13)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 194 | `B09-00076` | 5 | 24 | classified | 1 | SU(2)_2 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 195 | `B09-00079` | 3 | 10 | classified | 1 | M(4,3) x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 196 | `B09-00082` | 7 | 7 | excluded | 0 | lattice rank or branching | - | - |
| 197 | `B09-00082` | 7 | 8 | classified | 1 | G2,4 / Z3 (inner, centralizer the long-root A2: V_1 = A2,4); orbifold methods | - | - |
| 198 | `B09-00082` | 7 | 11 | classified | 1 | G2,4 / Z2 (inner, (h, alpha_j) = (0, 1/2): centralizer A1 x A1); explicit structure computations | - | commutant |
| 199 | `B09-00082` | 7 | 11 | excluded | 0 | commutant residue test | - | - |
| 200 | `B09-00082` | 7 | 14 | classified | 1 | `G2,4`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 201 | `B09-00089` | 2 | 3 | classified | 1 | M(4,3) x SU(2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 202 | `B09-00090` | 6 | 31 | classified | 1 | SO(5)_1 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 203 | `B09-00100` | 6 | 39 | classified | 1 | SU(2)_2 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 204 | `B09-00100` | 6 | 55 | classified | 1 | M(4,3) x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 205 | `B09-00119` | 120/19 | 8 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 206 | `B09-00123` | 4 | 13 | classified | 1 | SU(2)_2 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 207 | `B09-00128` | 4 | 21 | classified | 1 | M(4,3) x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 208 | `B09-00131` | 8 | 65 | classified | 1 | SO(5)_1 x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 209 | `B09-00131` | 8 | 81 | classified | 1 | SU(2)_2 x SO(13)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 210 | `B09-00136` | 8 | 57 | classified | 1 | SO(7)_1 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 211 | `B09-00136` | 8 | 105 | classified | 1 | M(4,3) x SO(15)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 212 | `B09-00138` | 8 | 80 | classified | 1 | `A8,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 213 | `B09-00138` | 8 | 134 | classified | 1 | simple-current extension of `U1(18)` x `E7,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 214 | `B09-00139` | 8 | 92 | classified | 1 | simple-current extension of `U1(36)` x `D7,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 215 | `B09-00140` | 4 | 16 | classified | 1 | SU(3)_1 x SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 216 | `B09-00141` | 8 | 86 | classified | 1 | SU(3)_1 x (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 217 | `B09-00143` | 6 | 8 | classified | 1 | (A2,9 / Z3 extension) / Z3 (inner, (h, alpha_j) = (1/3, 1/3)); gluing principle with a partner on the conjugate datum | atlas | mtc |
| 218 | `B09-00143` | 6 | 8 | classified | 1 | simple-current extension of `A2,9`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 219 | `B09-00149` | 14/5 | 3 | classified | 1 | simple-current extension of `A1,28`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 220 | `B09-00150` | 26/5 | 10 | excluded | 0 | commutant residue test | - | - |
| 221 | `B09-00161` | 8 | 24 | classified | 1 | simple-current extension of `PF5` x `A4,2`; explicit structure computations | - | - |
| 222 | `B09-00161` | 8 | 38 | classified | 1 | simple-current extension of `TriPotts3` x `A1,5` x `A5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 223 | `B09-00165` | 47/14 | 4 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `A1,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 224 | `B09-00171` | 89/14 | 37 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `B4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 225 | `B09-00171` | 89/14 | 52 | classified | 1 | Com_E8+E8(Ex(A1,1 x A1,2 x A1,5 x D5,1)), V_1 = 0 (+) F4,1; gluing principle with a partner on the conjugate datum | - | - |
| 226 | `B09-00178` | 79/14 | 16 | classified | 1 | simple-current extension of `A1,1` x `A1,5` x `B2,1`; gluing principle with a partner on the conjugate datum | - | - |
| 227 | `B09-00189` | 103/14 | 53 | classified | 1 | Com_E8+E8(Ex(A1,1 x A1,2 x A1,5 x D4,1)), V_1 = u(1)^1 (+) F4,1; gluing principle with a partner on the conjugate datum | - | - |
| 228 | `B09-00189` | 103/14 | 56 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `B5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 229 | `B09-00189` | 103/14 | 78 | classified | 1 | simple-current extension of `M(4,3)` x `TriPotts3` x `E6,1`; gluing principle with a partner on the conjugate datum | - | - |
| 230 | `B09-00195` | 33/14 | 1 | classified | 1 | simple-current extension of `M(4,3)` x `TriPotts3` x `U1(12)`; gluing principle with a partner on the conjugate datum | - | - |
| 231 | `B09-00208` | 65/14 | 9 | classified | 1 | simple-current extension of `A1,1` x `A1,2` x `A1,5`; reduction to a classified candidate | - | - |
| 232 | `B09-00214` | 107/14 | 42 | classified | 1 | simple-current extension of `A1,1` x `A1,5` x `B4,1`; reduction to a classified candidate | - | - |
| 233 | `B09-00231` | 61/14 | 11 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `B2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 234 | `B09-00238` | 51/14 | 6 | classified | 1 | simple-current extension of `M(4,3)` x `A1,1` x `A1,5`; reduction to a classified candidate | - | - |
| 235 | `B09-00244` | 93/14 | 27 | classified | 1 | simple-current extension of `A1,1` x `A1,5` x `B3,1`; reduction to a classified candidate | - | - |
| 236 | `B09-00249` | 75/14 | 22 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `B3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 237 | `B09-00260` | 28/5 | 14 | classified | 1 | explicit construction; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 238 | `B09-00265` | 12/5 | 1 | classified | 1 | simple-current extension of `U1(16)` x `PF8`; reduction to a classified candidate | - | - |
| 239 | `B09-00269` | 12/5 | 3 | classified | 1 | `A1,8`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 240 | `B09-00280` | 7 | 58 | classified | 1 | SU(2)_2 x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 241 | `B09-00283` | 5 | 36 | classified | 1 | M(4,3) x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 242 | `B09-00288` | 3 | 6 | classified | 1 | SU(2)_2 x SU(2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 243 | `B09-00289` | 5 | 20 | classified | 1 | SO(5)_1 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 244 | `B09-00298` | 7 | 42 | classified | 1 | SO(7)_1 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 245 | `B10-00028` | 61/11 | 17 | classified | 1 | commutant in the `E_8` lattice algebra; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 246 | `B10-00031` | 27/11 | 3 | classified | 1 | simple-current extension of `A1,1` x `PF9`; gluing principle with a partner on the conjugate datum | - | - |
| 247 | `B10-00031` | 27/11 | 3 | classified | 1 | `A1,9`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 248 | `B10-00038` | 83/11 | 31 | classified | 1 | tensor product; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 249 | `B10-00041` | 8 | 8 | classified | 1 | Com_{A17,1}(C3,3) = Z3 extension of C3,3 / U(1) (V_1 = A2,6); gluing principle with a partner on the conjugate datum | atlas | - |
| 250 | `B10-00041` | 8 | 29 | classified | 1 | Com_{V(D10 E7)+}(C3,3) (V_1 = A3,1 + G2,1; contains G2,1 x A3,1 x the coset C3,1 x C3,2 / C3,3 of c = 11/5); gluing principle with a partner on the conjugate datum | commutant | - |
| 251 | `B10-00044` | 4 | 6 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 252 | `B10-00045` | 8 | 53 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 253 | `B10-00045` | 8 | 79 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 254 | `B10-00050` | 36/5 | 39 | classified | 1 | explicit construction; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 255 | `B10-00050` | 36/5 | 55 | classified | 1 | SU(2)_4 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 256 | `B10-00056` | 24/5 | 17 | classified | 1 | SU(2)_4 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 257 | `B10-00064` | 24/5 | 9 | classified | 1 | simple-current extension of `A1,1` x `A1,3` x `A1,4`; reduction to a classified candidate | - | - |
| 258 | `B10-00074` | 36/5 | 27 | classified | 1 | simple-current extension of `A1,1` x `A1,4` x `C3,1`; reduction to a classified candidate | - | - |
| 259 | `B10-00077` | 16/5 | 3 | classified | 1 | explicit construction; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 260 | `B10-00091` | 7 | 16 | classified | 1 | simple-current extension of `A1,1` x `A1,1` x `B2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 261 | `B10-00091` | 7 | 28 | classified | 1 | Com_E8+E8(Ex(A1,2 x A1,10 x D5,1)), V_1 = 0 (+) G2,1 + G2,1; gluing principle with a partner on the conjugate datum | atlas | - |
| 262 | `B10-00094` | 5 | 13 | classified | 1 | simple-current extension of `B2,1` x `A1,10`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 263 | `B10-00096` | 4 | 6 | classified | 1 | simple-current extension of `A1,2` x `A1,10`; reduction to a classified candidate | - | - |
| 264 | `B10-00104` | 8 | 22 | classified | 1 | simple-current extension of `U1(4)` x `C3,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 265 | `B10-00104` | 8 | 34 | classified | 1 | simple-current extension of `PF10` x `B2,1` x `A4,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 266 | `B10-00104` | 8 | 58 | classified | 1 | simple-current extension of `A1,10` x `B5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 267 | `B10-00105` | 8 | 25 | classified | 1 | simple-current extension of `A3,1` x `B2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 268 | `B10-00105` | 8 | 29 | classified | 1 | Ex(A3,1 x B2,3) / Z2 (inner, h on both factors); gluing principle with a partner on the conjugate datum | - | - |
| 269 | `B10-00112` | 8 | 10 | exotic | at least 1 | in `V_(E7+A1)`; records partly from the original computation | atlas, ex-unitary | open |
| 270 | `B10-00121` | 7 | 21 | classified | 1 | `C3,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 271 | `B10-00121` | 7 | 27 | classified | 1 | simple-current extension of `A1,2` x `PF10` x `A4,1`; reduction to a classified candidate | atlas | - |
| 272 | `B10-00121` | 7 | 39 | classified | 1 | simple-current extension of `A1,10` x `B4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 273 | `B10-00124` | 5 | 10 | classified | 1 | `B2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 274 | `B10-00125` | 3 | 3 | classified | 1 | simple-current extension of `M(4,3)` x `A1,10`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 275 | `B10-00133` | 6 | 11 | classified | 1 | simple-current extension of `U1(4)` x `B2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 276 | `B10-00138` | 7 | 39 | classified | 1 | SU(2)_1 x Sp(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 277 | `B10-00138` | 7 | 55 | classified | 1 | commutant (coset); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 278 | `B10-00149` | 3 | 6 | classified | 1 | SU(2)_1 x SU(2)_4; lattice genus and orbifolds of lattice vertex operator algebras | - | - |
| 279 | `B10-00152` | 5 | 21 | classified | 1 | commutant in the `E_8` lattice algebra; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 280 | `B10-00160` | 6 | 24 | classified | 1 | simple-current extension of `M(4,3)` x `PF10` x `A4,1`; reduction to a classified candidate | atlas | - |
| 281 | `B10-00160` | 6 | 24 | classified | 1 | simple-current extension of `A1,10` x `B3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 282 | `B10-00164` | 34/5 | 38 | classified | 1 | SU(5)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 283 | `B10-00169` | 31/7 | 9 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 284 | `B10-00172` | 25/7 | 6 | classified | 1 | SU(2)_1 x SU(2)_12 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 285 | `B10-00172` | 25/7 | 8 | classified | 1 | simple-current extension of `PF12` x `A2,1`; reduction to a classified candidate | atlas | - |
| 286 | `B10-00175` | 45/7 | 31 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 287 | `B10-00191` | 272/35 | 16 | classified | 1 | simple-current extension of `A2,2` x `A2,4`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 288 | `B10-00191` | 272/35 | 29 | classified | 1 | simple-current extension of `PF12` x `A2,1` x `C3,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 289 | `B10-00191` | 272/35 | 55 | classified | 1 | (F4)_1 x SU(2)_12 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 290 | `B10-00195` | 92/35 | 0 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 291 | `B10-00210` | 188/35 | 8 | classified | 1 | simple-current extension of `PF3` x `A2,4`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 292 | `B10-00210` | 188/35 | 11 | classified | 1 | simple-current extension of `PF12` x `A1,3` x `A2,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 293 | `B10-00210` | 188/35 | 17 | classified | 1 | (G2)_1 x SU(2)_12 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 294 | `B10-00220` | 7 | 67 | classified | 1 | simple-current extension of `U1(10)` x `D6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 295 | `B10-00221` | 5 | 27 | classified | 1 | SU(2)_1 x SU(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 296 | `B10-00223` | 3 | 9 | classified | 1 | simple-current extension of `U1(30)` x `A2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 297 | `B10-00224` | 6 | 3 | exotic | at least 1 | in `V_A6`; records computed here | atlas, ex-unitary | open |
| 298 | `B10-00224` | 6 | 14 | exotic | at least 1 | in `V_A6`; records partly from the original computation | atlas, ex-unitary; a preprint with an AI-generated proof | open |
| 299 | `B10-00229` | 14/5 | 4 | classified | 1 | simple-current extension of `U1(10)` x `A1,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 300 | `B10-00230` | 26/5 | 22 | classified | 1 | simple-current extension of `U1(10)` x `C3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 301 | `B10-00243` | 26/7 | 6 | classified | 1 | simple-current extension of `A1,1` x `A1,19`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 302 | `B10-00254` | 4 | 14 | classified | 1 | commutant in the `E_8` lattice algebra; reduction to a classified candidate | - | - |
| 303 | `B10-00255` | 4 | 8 | classified | 1 | `A2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 304 | `B10-00266` | 366/55 | 24 | classified | 1 | simple-current extension of `A1,9` x `C3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 305 | `B10-00266` | 366/55 | 45 | classified | 1 | explicit construction; explicit structure computations | atlas | - |
| 306 | `B10-00266` | 366/55 | 52 | classified | 1 | simple-current extension of `PF9` x `F4,1`; gluing principle with a partner on the conjugate datum | - | commutant |
| 307 | `B10-00270` | 206/55 | 14 | classified | 1 | commutant (coset); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 308 | `B10-00281` | 234/55 | 6 | classified | 1 | simple-current extension of `A1,3` x `A1,9`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 309 | `B10-00281` | 234/55 | 14 | classified | 1 | simple-current extension of `PF9` x `G2,1`; gluing principle with a partner on the conjugate datum | - | commutant |
| 310 | `B10-00303` | 48/17 | 0 | classified | 1 | A1,32^D // (Z2 x Z2) (non-toral Klein four-group in SO(3)); gluing principle with a partner on the conjugate datum | - | - |
| 311 | `B10-00303` | 48/17 | 1 | classified | 1 | simple-current extension of `U1(36)` x `PF32`; gluing principle with a partner on the conjugate datum | atlas | - |
| 312 | `B10-00303` | 48/17 | 3 | classified | 1 | simple-current extension of `A1,32`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 313 | `B10-00304` | 88/17 | 8 | classified | 1 | Com_E8(A1,k^D); gluing principle with a partner on the conjugate datum | - | - |
| 314 | `B10-00314` | 8 | 37 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 315 | `B10-00314` | 8 | 63 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 316 | `B10-00318` | 3 | 4 | classified | 1 | simple-current extension of `U1(8)` x `A1,4`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 317 | `B10-00321` | 5 | 15 | classified | 1 | `A3,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 318 | `B10-00327` | 7 | 37 | classified | 1 | simple-current extension of `U1(8)` x `C4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 319 | `B10-00331` | 7 | 53 | classified | 1 | orbifold of a lattice algebra; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 320 | `B11-00003` | 13/2 | 25 | classified | 1 | simple-current extension of `U1(4)` x `PF10` x `A4,1`; reduction to a classified candidate | - | - |
| 321 | `B11-00003` | 13/2 | 31 | classified | 1 | simple-current extension of `A1,10` x `D4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 322 | `B11-00004` | 11/2 | 10 | classified | 1 | simple-current extension of `M(4,3)` x `B2,3`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 323 | `B11-00011` | 5/2 | 3 | classified | 1 | `A1,10`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 324 | `B11-00024` | 15/2 | 20 | classified | 1 | simple-current extension of `B2,1` x `B2,3`; gluing principle with a partner on the conjugate datum | atlas | - |
| 325 | `B11-00024` | 15/2 | 28 | classified | 1 | Com_E8+E8(Ex(A1,1 x A1,1 x A1,10 x D4,1)), V_1 = 0 (+) G2,1 + G2,1; gluing principle with a partner on the conjugate datum | - | - |
| 326 | `B11-00031` | 9/2 | 9 | classified | 1 | simple-current extension of `A1,1` x `A1,1` x `A1,10`; reduction to a classified candidate | - | - |
| 327 | `B11-00039` | 98/19 | 14 | classified | 1 | Com_E8(A1,k^D); gluing principle with a partner on the conjugate datum | commutant | - |
| 328 | `B11-00042` | 54/19 | 3 | classified | 1 | simple-current extension of `A1,1` x `PF36`; explicit structure computations | atlas | commutant |
| 329 | `B11-00042` | 54/19 | 3 | classified | 1 | simple-current extension of `A1,36`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 330 | `B11-00050` | 2 | 4 | classified | 1 | simple-current extension of `A1,1` x `U1(22)`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 331 | `B11-00051` | 6 | 46 | classified | 1 | simple-current extension of `U1(44)` x `D5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 332 | `B11-00066` | 144/23 | 24 | classified | 1 | Com_(E8+E8)(Ex(A1,21 x E7,1)), V_1 = 0 (+) A4,1; gluing principle with a partner on the conjugate datum | commutant | - |
| 333 | `B11-00075` | 5 | 0 | exotic | at least 1 | in `V_A5`; records computed here | atlas, ex-unitary | open |
| 334 | `B11-00085` | 7/2 | 4 | classified | 1 | simple-current extension of `U1(4)` x `A1,10`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 335 | `B11-00093` | 15/2 | 21 | classified | 1 | simple-current extension of `M(4,3)` x `C3,2`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 336 | `B11-00093` | 15/2 | 30 | classified | 1 | Ex(Ising x C3,2) / Z2 (inner, (h, alpha_j) = (0, 1/2, 0) on C3); gluing principle with a partner on the conjugate datum | atlas | - |
| 337 | `B11-00093` | 15/2 | 48 | classified | 1 | simple-current extension of `A1,10` x `D5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 338 | `B11-00106` | 13/2 | 13 | classified | 1 | simple-current extension of `A1,2` x `B2,3`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 339 | `B11-00113` | 11/2 | 18 | classified | 1 | simple-current extension of `A1,10` x `A3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 340 | `B11-00113` | 11/2 | 24 | classified | 1 | simple-current extension of `PF10` x `A4,1`; reduction to a classified candidate | - | - |
| 341 | `B11-00120` | 32/5 | 28 | exotic | at least 1 | in `V_E8 x V_E8`; records partly from the original computation | atlas | open |
| 342 | `B11-00130` | 6 | 15 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 343 | `B11-00131` | 2 | 1 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 344 | `B11-00132` | 2 | 0 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 345 | `B11-00134` | 6 | 13 | classified | 1 | simple-current extension of `A1,4` x `B2,2`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 346 | `B11-00143` | 7 | 52 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 347 | `B11-00145` | 7 | 28 | classified | 1 | `D4,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 348 | `B11-00157` | 7 | 36 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 349 | `B12-00045` | 9/5 | 3 | classified | 1 | SU(2)_1 x Potts(W3); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 350 | `B12-00047` | 19/5 | 11 | classified | 1 | SU(2)_3 x SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 351 | `B12-00047` | 19/5 | 15 | classified | 1 | (G2)_1 x U(1)_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 352 | `B12-00048` | 21/5 | 11 | classified | 1 | SU(2)_1 x SU(3)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 353 | `B12-00050` | 31/5 | 29 | classified | 1 | SU(3)_1 x Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 354 | `B12-00050` | 31/5 | 53 | classified | 1 | (F4)_1 x U(1)_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 355 | `B12-00053` | 39/5 | 49 | classified | 1 | SU(6)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 356 | `B12-00053` | 39/5 | 81 | classified | 1 | SU(2)_3 x (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 357 | `B12-00053` | 39/5 | 133 | classified | 1 | (E7)_1 x Potts(W3); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 358 | `B12-00055` | 29/5 | 25 | classified | 1 | SU(2)_1 x SU(3)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 359 | `B12-00057` | 8 | 16 | exotic | at least 1 | in `V_E8 x V_E8`; records partly from the original computation | atlas, ex359 | open |
| 360 | `B12-00061` | 8 | 37 | exotic | at least 1 | in `V_E8 x V_E8`, partner of No. 359; records partly from the original computation | atlas, commutant, ex359 | open |
| 361 | `B12-00063` | 8 | 58 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 362 | `B12-00063` | 8 | 79 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 363 | `B12-00064` | 4 | 4 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 364 | `B12-00066` | 22/5 | 3 | classified | 2 | Com_E8+E8(Ex(A1,1 x A5,1 x A2,7)), V_1 = A1,1; gluing principle with a partner on the conjugate datum | commutant | - |
| 365 | `B12-00069` | 18/5 | 0 | classified | 1 | Ex_{Z_7}(K(sl3, 7)), the Z_7 extension of the sl3 parafermion algebra at level 7; gluing principle with a partner on the conjugate datum | atlas | - |
| 366 | `B12-00071` | 8 | 6 | exotic | at least 2 | algebras of the literature (at least two); cited | ex-unitary | open |
| 367 | `B12-00071` | 8 | 19 | excluded | 0 | fourth moment | - | - |
| 368 | `B12-00079` | 94/25 | 0 | classified | 1 | Ex(A1,1 x A1,23) // (Z2 x Z2) (non-toral Klein four-group in the diagonal SO(3)); explicit structure computations | - | commutant |
| 369 | `B12-00079` | 94/25 | 2 | classified | 1 | Ex(K(sl2,23) x V_{sqrt 6 Z} x V_{sqrt 138 Z}), group Z138; explicit structure computations | - | commutant |
| 370 | `B12-00079` | 94/25 | 6 | classified | 1 | simple-current extension of `A1,1` x `A1,23`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 371 | `B12-00101` | 7 | 17 | classified | 1 | `A1,1` x `G2,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 372 | `B12-00101` | 7 | 17 | classified | 1 | (A1,1 x G2,3) / Z2 (inner; h = the A1 fundamental coweight plus (h, alpha_j) = (0, 1/2) on G2: trivial on the A1 vacuum module, but the shift pairs the G2 twisted sector with the A1 spinor); reduction to a classified candidate | - | - |
| 373 | `B12-00101` | 7 | 24 | excluded | 0 | commutant residue test | - | - |
| 374 | `B12-00101` | 7 | 24 | classified | 1 | (A1,1 x G2,3) // S3 = Ex(A1,1 x (G2,3 // Z3)^sigma); reduction to a classified candidate | - | - |
| 375 | `B12-00101` | 7 | 31 | classified | 1 | A1,1 x (G2,3 / Z3 inner); explicit structure computations | - | - |
| 376 | `B12-00107` | 5 | 9 | classified | 1 | Com_W(A1,1), W = G2,3 / Z3 (V_1 = D4,1), the VOA of No. 78 on the datum B06-00157; explicit structure computations | - | - |
| 377 | `B12-00117` | 20/3 | 22 | classified | 1 | SU(3)_1 x (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 378 | `B12-00117` | 20/3 | 52 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 379 | `B12-00128` | 2 | 4 | classified | 1 | SU(2)_1 x U(1)_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 380 | `B12-00129` | 6 | 38 | classified | 1 | SU(2)_1 x SU(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 381 | `B12-00138` | 4 | 14 | classified | 1 | SU(2)_1 x SU(2)_1 x SU(3)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 382 | `B12-00139` | 8 | 84 | classified | 1 | SU(2)_1 x SU(2)_1 x (E6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 383 | `B12-00139` | 8 | 92 | classified | 1 | simple-current extension of `U1(12)` x `D7,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 384 | `B12-00140` | 8 | 74 | classified | 1 | SU(3)_1 x SO(12)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 385 | `B12-00140` | 8 | 134 | classified | 1 | (E7)_1 x U(1)_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 386 | `B12-00141` | 4 | 16 | classified | 1 | simple-current extension of `U1(12)` x `A3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 387 | `B12-00147` | 13/2 | 38 | classified | 1 | SO(5)_1 x SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 388 | `B12-00148` | 11/2 | 31 | classified | 1 | SU(2)_2 x SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 389 | `B12-00170` | 15/2 | 49 | classified | 1 | SO(7)_1 x SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 390 | `B12-00173` | 9/2 | 28 | classified | 1 | M(4,3) x SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 391 | `B12-00183` | 5 | 13 | classified | 1 | `A1,1` x `B2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 392 | `B12-00186` | 7 | 36 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 393 | `B12-00200` | 70/9 | 7 | excluded | 0 | fourth moment | - | - |
| 394 | `B12-00200` | 70/9 | 8 | classified | 1 | G2,5 / Z3 (inner, centralizer the long-root A2: V_1 = A2,5); orbifold methods | - | - |
| 395 | `B12-00200` | 70/9 | 9 | excluded | 0 | fourth moment | - | - |
| 396 | `B12-00200` | 70/9 | 14 | classified | 1 | `G2,5`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 397 | `B12-00200` | 70/9 | 21 | excluded | 0 | commutant residue test | - | - |
| 398 | `B12-00200` | 70/9 | 35 | identified | at least 1 | Ex_Z6(A5,1 x C^e), C^e = C_(0,0) + C_(2,2) the mirror extension of C = Com_{G2,5}(A2,5) along the conformal embedding A2,5 in A5,1 (V_1 = A5,1) | commutant | open |
| 399 | `B12-00281` | 8 | 9 | exotic | at least 1 | in the lattice algebra of a glued lattice of rank 8; records partly from the original computation | atlas, ex-unitary | open |
| 400 | `B12-00281` | 8 | 22 | exotic | at least 1 | `Z_2` orbifold of No. 399; records partly from the original computation | atlas, ex-unitary | open |
| 401 | `B12-00282` | 8 | 3 | exotic | at least 1 | in `V_A8`; records partly from the original computation | atlas, ex-unitary | open |
| 402 | `B12-00282` | 8 | 16 | excluded | 0 | fourth moment | - | - |
| 403 | `B12-00284` | 16/3 | 14 | classified | 1 | SU(3)_1 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 404 | `B12-00299` | 6 | 46 | classified | 1 | simple-current extension of `U1(12)` x `D5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 405 | `B12-00302` | 6 | 36 | classified | 1 | SU(3)_1 x SO(8)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 406 | `B12-00303` | 2 | 2 | classified | 1 | simple-current extension of `U1(4)` x `U1(12)`; lattice genus and orbifolds of lattice vertex operator algebras | - | - |
| 407 | `B12-00308` | 34/5 | 24 | classified | 1 | `G2,1` x `B2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 408 | `B12-00329` | 11/2 | 25 | classified | 1 | SU(4)_1 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 409 | `B12-00330` | 13/2 | 48 | classified | 1 | SU(2)_2 x SO(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 410 | `B12-00330` | 13/2 | 56 | classified | 1 | SO(11)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 411 | `B12-00334` | 5/2 | 4 | classified | 1 | SU(2)_2 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 412 | `B12-00336` | 9/2 | 22 | classified | 1 | SO(7)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 413 | `B12-00339` | 15/2 | 51 | classified | 1 | SU(4)_1 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 414 | `B12-00339` | 15/2 | 91 | classified | 1 | M(4,3) x SO(14)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 415 | `B12-00343` | 7/2 | 15 | classified | 1 | M(4,3) x SU(4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 416 | `B12-00362` | 48/7 | 36 | classified | 1 | Com_(E8+E8)(Ex(A1,5 x E7,1)), V_1 = 0 (+) C4,1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 417 | `B12-00362` | 48/7 | 38 | classified | 1 | simple-current extension of `TriPotts3` x `A1,1` x `A5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 418 | `B12-00397` | 22/7 | 6 | classified | 1 | SU(2)_1 x SU(2)_5; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 419 | `B12-00398` | 34/7 | 16 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `A3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 420 | `B12-00403` | 50/7 | 34 | classified | 1 | simple-current extension of `A1,1` x `A1,5` x `D4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 421 | `B12-00440` | 27/10 | 4 | classified | 1 | SU(2)_1 x calE_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 422 | `B12-00443` | 43/10 | 13 | classified | 1 | SU(2)_3 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 423 | `B12-00443` | 43/10 | 17 | classified | 1 | M(4,3) x SU(2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 424 | `B12-00444` | 77/10 | 42 | classified | 1 | SO(7)_1 x Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 425 | `B12-00444` | 77/10 | 58 | classified | 1 | SU(2)_1 x SU(2)_2 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 426 | `B12-00444` | 77/10 | 69 | classified | 1 | SU(2)_1 x calE_6; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 427 | `B12-00444` | 77/10 | 133 | classified | 1 | M(5,4) x (E7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 428 | `B12-00456` | 67/10 | 31 | classified | 1 | SO(5)_1 x Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 429 | `B12-00456` | 67/10 | 48 | classified | 1 | SU(2)_1 x calE_5; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 430 | `B12-00456` | 67/10 | 55 | classified | 1 | M(4,3) x SU(2)_1 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 431 | `B12-00460` | 37/10 | 9 | classified | 1 | SU(2)_1 x calE_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 432 | `B12-00463` | 53/10 | 20 | classified | 1 | SU(2)_1 x SU(2)_2 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 433 | `B12-00463` | 53/10 | 24 | classified | 1 | SU(2)_3 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 434 | `B12-00500` | 17/10 | 3 | classified | 1 | M(5,4) x SU(2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 435 | `B12-00503` | 33/10 | 6 | classified | 1 | SU(2)_2 x SU(2)_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 436 | `B12-00515` | 23/10 | 3 | classified | 1 | M(4,3) x SU(2)_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 437 | `B12-00516` | 57/10 | 24 | classified | 1 | SU(2)_2 x Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 438 | `B12-00516` | 57/10 | 31 | classified | 1 | SU(2)_1 x calE_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 439 | `B12-00519` | 73/10 | 38 | classified | 1 | SU(2)_1 x SO(7)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 440 | `B12-00519` | 73/10 | 58 | classified | 1 | SU(2)_3 x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 441 | `B12-00528` | 47/10 | 18 | classified | 1 | SU(2)_1 x calE_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 442 | `B12-00528` | 47/10 | 21 | classified | 1 | M(4,3) x Sp(6)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 443 | `B12-00531` | 63/10 | 27 | classified | 1 | SU(2)_1 x SO(5)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 444 | `B12-00531` | 63/10 | 39 | classified | 1 | SU(2)_3 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 445 | `B12-00546` | 19/3 | 11 | classified | 1 | simple-current extension of `A1,1` x `A2,6`; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 446 | `B12-00547` | 11/3 | 6 | classified | 1 | simple-current extension of `A1,1` x `A1,1` x `PF16`; gluing principle with a partner on the conjugate datum | atlas | - |
| 447 | `B12-00547` | 11/3 | 6 | classified | 1 | simple-current extension of `A1,1` x `A1,16`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 448 | `B12-00553` | 5/3 | 0 | classified | 1 | simple-current extension of `PF16`; reduction to a classified candidate | atlas | - |
| 449 | `B12-00558` | 8 | 28 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 450 | `B12-00558` | 8 | 42 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 451 | `B12-00558` | 8 | 63 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 452 | `B12-00579` | 156/35 | 14 | classified | 1 | simple-current extension of `PF3` x `TriPotts3` x `G2,1`; gluing principle with a partner on the conjugate datum | - | - |
| 453 | `B12-00583` | 236/35 | 20 | classified | 1 | simple-current extension of `A1,3` x `A1,5` x `G2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 454 | `B12-00583` | 236/35 | 52 | classified | 1 | Ex(F4,1 x C^e), the mirror extension of G2,1 x Ex(A1,3 x A1,5) along the conformal embedding G2,1 x A1,8 in F4,1 (V_1 = F4,1); explicit structure computations | - | commutant |
| 455 | `B12-00584` | 48/7 | 22 | classified | 1 | simple-current extension of `TriPotts3` x `G2,1` x `A2,2`; gluing principle with a partner on the conjugate datum | - | - |
| 456 | `B12-00584` | 48/7 | 45 | classified | 1 | Com_(E8+E8)(Ex(A1,3 x A1,5 x F4,1)), V_1 = 0 (+) D5,1; gluing principle with a partner on the conjugate datum | - | - |
| 457 | `B12-00584` | 48/7 | 52 | classified | 1 | simple-current extension of `PF3` x `TriPotts3` x `F4,1`; gluing principle with a partner on the conjugate datum | - | - |
| 458 | `B12-00620` | 71/13 | 24 | classified | 1 | commutant in the `E_8` lattice algebra; gluing principle with a partner on the conjugate datum | - | - |
| 459 | `B12-00631` | 59/13 | 9 | classified | 1 | simple-current extension of `U1(66)` x `PF11` x `A2,1`; reduction to a classified candidate | - | - |
| 460 | `B12-00631` | 59/13 | 9 | classified | 1 | SU(2)_1 x [SU(2)_1 x SU(2)_11]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 461 | `B12-00632` | 45/13 | 6 | classified | 1 | commutant in the `E_8` lattice algebra; gluing principle with a partner on the conjugate datum | - | - |
| 462 | `B12-00643` | 33/13 | 3 | classified | 1 | `A1,11`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 463 | `B12-00646` | 7/2 | 9 | classified | 1 | SU(2)_1 x SU(2)_1 x SU(2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 464 | `B12-00649` | 9/2 | 16 | classified | 1 | SU(2)_1 x SU(2)_1 x SO(5)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 465 | `B12-00650` | 15/2 | 61 | classified | 1 | SU(2)_1 x SU(2)_1 x SO(11)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 466 | `B12-00650` | 15/2 | 69 | classified | 1 | SU(2)_2 x SO(12)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 467 | `B12-00684` | 11/2 | 27 | classified | 1 | SU(2)_1 x SU(2)_1 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 468 | `B12-00687` | 13/2 | 42 | classified | 1 | SU(2)_1 x SU(2)_1 x SO(9)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 469 | `B12-00687` | 13/2 | 66 | classified | 1 | M(4,3) x SO(12)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 470 | `B12-00691` | 5/2 | 6 | classified | 1 | M(4,3) x SU(2)_1 x SU(2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 471 | `B12-00700` | 7 | 53 | classified | 1 | SU(3)_1 x SO(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 472 | `B12-00701` | 7 | 67 | classified | 1 | simple-current extension of `U1(12)` x `D6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 473 | `B12-00701` | 7 | 79 | classified | 1 | (E6)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 474 | `B12-00702` | 5 | 23 | classified | 1 | SU(3)_1 x SU(4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 475 | `B12-00703` | 5 | 29 | classified | 1 | simple-current extension of `U1(12)` x `D4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 476 | `B12-00704` | 3 | 9 | classified | 1 | SU(3)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 477 | `B12-00705` | 3 | 7 | classified | 1 | simple-current extension of `A1,1` x `A1,1` x `U1(12)`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 478 | `B12-00715` | 34/5 | 16 | classified | 1 | simple-current extension of `A1,1` x `A1,3` x `B2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 479 | `B12-00748` | 55/7 | 55 | classified | 1 | Com_E8+E8(Ex(A1,1 x A1,5 x D5,1)), V_1 = A1,2 (+) F4,1; gluing principle with a partner on the conjugate datum | - | - |
| 480 | `B12-00748` | 55/7 | 67 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `D6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 481 | `B12-00748` | 55/7 | 79 | classified | 1 | simple-current extension of `TriPotts3` x `U1(16)` x `E6,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 482 | `B12-00753` | 43/7 | 21 | classified | 1 | simple-current extension of `A1,1` x `A1,5` x `A3,1`; reduction to a classified candidate | - | - |
| 483 | `B12-00754` | 41/7 | 29 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `D4,1`; gluing principle with a partner on the conjugate datum | - | - |
| 484 | `B12-00759` | 29/7 | 7 | classified | 1 | simple-current extension of `A1,1` x `U1(4)` x `A1,5`; reduction to a classified candidate | - | - |
| 485 | `B12-00760` | 27/7 | 7 | classified | 1 | simple-current extension of `TriPotts3` x `A1,1` x `A1,1` x `U1(12)`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 486 | `B12-00766` | 13/7 | 1 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 487 | `B12-00772` | 20/7 | 0 | identified | at least 1 | A1,40^D // (Z2 x Z2) (non-toral Klein four-group in SO(3)) | - | open |
| 488 | `B12-00772` | 20/7 | 1 | classified | 1 | simple-current extension of `U1(20)` x `PF40`; orbifold methods | atlas | - |
| 489 | `B12-00772` | 20/7 | 2 | excluded | 0 | global dimension | - | - |
| 490 | `B12-00772` | 20/7 | 3 | classified | 1 | simple-current extension of `A1,40`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 491 | `B12-00783` | 36/7 | 0 | classified | 1 | Com_E8(A1,k^D); gluing principle with a partner on the conjugate datum | commutant | - |
| 492 | `B12-00797` | 26/5 | 9 | classified | 1 | Ex(U1(10) x C3,1)^(w x theta); reduction to a classified candidate | atlas | - |
| 493 | `B12-00798` | 14/5 | 1 | classified | 1 | Ex(U1(10) x A1,3)^(w x theta) (charge conjugation of U(2)); reduction to a classified candidate | atlas | - |
| 494 | `B12-00801` | 4 | 3 | classified | 1 | `S_3` orbifold of a lattice algebra; reduction to a classified candidate | atlas | - |
| 495 | `B12-00802` | 4 | 6 | classified | 1 | `S_3` orbifold of a lattice algebra; reduction to a classified candidate | atlas | - |
| 496 | `B12-00804` | 4 | 14 | classified | 1 | `S_3` orbifold of a lattice algebra; reduction to a classified candidate | atlas | - |
| 497 | `B12-00824` | 122/21 | 36 | classified | 1 | Com_D16+(Ex(A1,7 x C5,1)), V_1 = dim 36; gluing principle with a partner on the conjugate datum | - | - |
| 498 | `B12-00832` | 94/21 | 6 | classified | 1 | simple-current extension of `A1,5` x `A1,7`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 499 | `B12-00845` | 23/6 | 4 | classified | 1 | simple-current extension of `U1(28)` x `PF7` x `A1,2`; reduction to a classified candidate | - | - |
| 500 | `B12-00845` | 23/6 | 6 | classified | 1 | M(4,3) x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 501 | `B12-00863` | 17/6 | 1 | classified | 1 | simple-current extension of `M(4,3)` x `U1(28)` x `PF7`; reduction to a classified candidate | - | - |
| 502 | `B12-00869` | 47/6 | 42 | classified | 1 | SO(9)_1 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 503 | `B12-00869` | 47/6 | 46 | classified | 1 | (B4,1 x [A1,7 x A1,1]/Z2) / Z2 (inner, h on all three factors); gluing principle with a partner on the conjugate datum | - | - |
| 504 | `B12-00869` | 47/6 | 53 | classified | 1 | explicit construction; gluing principle with a partner on the conjugate datum | atlas | - |
| 505 | `B12-00869` | 47/6 | 56 | classified | 1 | simple-current extension of `U1(28)` x `PF7` x `B5,1`; gluing principle with a partner on the conjugate datum | - | - |
| 506 | `B12-00872` | 31/6 | 9 | classified | 1 | Com_(E8+E8)(Ex(A1,2 x A1,7 x E7,1)), V_1 = 0 (+) A1,6 + A1,1 + A1,1; gluing principle with a partner on the conjugate datum | - | - |
| 507 | `B12-00872` | 31/6 | 14 | classified | 1 | M(4,3) x (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 508 | `B12-00887` | 41/6 | 27 | classified | 1 | SO(7)_1 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 509 | `B12-00887` | 41/6 | 37 | classified | 1 | simple-current extension of `U1(28)` x `PF7` x `B4,1`; reduction to a classified candidate | - | - |
| 510 | `B12-00887` | 41/6 | 52 | classified | 1 | commutant (coset); reduction to a classified candidate | - | - |
| 511 | `B12-00890` | 25/6 | 4 | classified | 1 | explicit construction; gluing principle with a partner on the conjugate datum | atlas | - |
| 512 | `B12-00902` | 37/6 | 17 | classified | 1 | SU(2)_2 x (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 513 | `B12-00902` | 37/6 | 18 | classified | 1 | explicit construction; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 514 | `B12-00905` | 35/6 | 16 | classified | 1 | SO(5)_1 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 515 | `B12-00905` | 35/6 | 22 | classified | 1 | simple-current extension of `U1(28)` x `PF7` x `B3,1`; reduction to a classified candidate | - | - |
| 516 | `B12-00908` | 19/6 | 3 | classified | 1 | commutant in the `E_8` lattice algebra; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 517 | `B12-00923` | 29/6 | 9 | classified | 1 | SU(2)_2 x [SU(2)_7 x SU(2)_1]/Z_2; gluing principle with a partner on the conjugate datum | - | - |
| 518 | `B12-00923` | 29/6 | 11 | classified | 1 | simple-current extension of `U1(28)` x `PF7` x `B2,1`; reduction to a classified candidate | - | - |
| 519 | `B12-00932` | 43/6 | 24 | classified | 1 | SO(5)_1 x (G2)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 520 | `B12-00932` | 43/6 | 31 | classified | 1 | explicit construction; gluing principle with a partner on the conjugate datum | atlas | - |
| 521 | `B12-00951` | 39/10 | 6 | classified | 1 | SU(2)_2 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 522 | `B12-00951` | 39/10 | 10 | classified | 1 | simple-current extension of `PF8` x `B2,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 523 | `B12-00960` | 41/10 | 6 | classified | 1 | simple-current extension of `M(4,3)` x `A1,3` x `A1,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 524 | `B12-00963` | 49/10 | 13 | classified | 1 | SO(5)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 525 | `B12-00963` | 49/10 | 21 | classified | 1 | simple-current extension of `PF8` x `B3,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 526 | `B12-00964` | 71/10 | 27 | classified | 1 | simple-current extension of `A1,3` x `A1,3` x `B3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 527 | `B12-00964` | 71/10 | 31 | classified | 1 | SU(2)_2 x (G2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 528 | `B12-00967` | 79/10 | 48 | classified | 1 | simple-current extension of `PF8` x `A1,2` x `D5,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 529 | `B12-00967` | 79/10 | 58 | classified | 1 | SO(11)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 530 | `B12-00967` | 79/10 | 58 | classified | 1 | (F4)_1 x calE_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 531 | `B12-00967` | 79/10 | 78 | classified | 1 | simple-current extension of `PF8` x `B6,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 532 | `B12-00972` | 51/10 | 9 | classified | 1 | simple-current extension of `A1,2` x `A1,3` x `A1,3`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 533 | `B12-00975` | 59/10 | 24 | classified | 1 | SO(7)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 534 | `B12-00975` | 59/10 | 36 | classified | 1 | simple-current extension of `PF8` x `B4,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 535 | `B12-00975` | 59/10 | 52 | classified | 1 | M(5,4) x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 536 | `B12-00984` | 61/10 | 16 | classified | 1 | simple-current extension of `A1,3` x `A1,3` x `B2,1`; gluing principle with a partner on the conjugate datum | - | - |
| 537 | `B12-00984` | 61/10 | 28 | classified | 1 | M(4,3) x (G2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 538 | `B12-00987` | 69/10 | 39 | classified | 1 | SO(9)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 539 | `B12-00987` | 69/10 | 45 | classified | 1 | simple-current extension of `M(4,3)` x `PF8` x `D5,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 540 | `B12-00987` | 69/10 | 53 | classified | 1 | (F4)_1 x calE_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 541 | `B12-00987` | 69/10 | 55 | classified | 1 | simple-current extension of `PF8` x `B5,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 542 | `B12-00991` | 19/10 | 0 | classified | 1 | simple-current extension of `M(4,3)` x `PF8`; reduction to a classified candidate | atlas | - |
| 543 | `B12-01003` | 29/10 | 3 | classified | 1 | simple-current extension of `PF8` x `A1,2`; gluing principle with a partner on the conjugate datum | atlas | - |
| 544 | `B12-01003` | 29/10 | 3 | classified | 1 | M(4,3) x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 545 | `B12-01005` | 18/5 | 14 | classified | 1 | (G2)_1 x Potts(W3); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 546 | `B12-01007` | 38/5 | 36 | classified | 1 | SU(3)_1 x (G2)_1 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 547 | `B12-01007` | 38/5 | 78 | classified | 1 | simple-current extension of `PF3` x `PF3` x `E6,1`; gluing principle with a partner on the conjugate datum | - | - |
| 548 | `B12-01010` | 22/5 | 11 | classified | 1 | SU(3)_1 x SU(2)_8 D; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 549 | `B12-01018` | 16/5 | 0 | classified | 1 | Com_W(G2,1), W = G2,3 / Z3 (V_1 = D4,1), the VOA of No. 78 on the datum B06-00157; explicit structure computations | - | - |
| 550 | `B12-01020` | 36/5 | 9 | classified | 2 | Com_E8+E8(G2,3 x G2,1), V_1 = A1,1 + A1,7 + A1,8; gluing principle with a partner on the conjugate datum | commutant | - |
| 551 | `B12-01025` | 24/5 | 6 | classified | 1 | Com_E8+E8(Ex(G2,3 x F4,1)), V_1 = A1,1 + A1,7; gluing principle with a partner on the conjugate datum | commutant | - |
| 552 | `B12-01029` | 6 | 22 | classified | 1 | (G2)_1 x SU(3)_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 553 | `B12-01029` | 6 | 52 | classified | 1 | (F4)_1 x Potts(W3); current-algebra theorems (Theorems A, A', B, B') | - | - |
| 554 | `B12-01039` | 13/2 | 24 | classified | 1 | simple-current extension of `M(4,3)` x `A1,3` x `C3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 555 | `B12-01039` | 13/2 | 29 | classified | 1 | (G2)_1 x calE_3; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 556 | `B12-01040` | 11/2 | 20 | classified | 1 | (G2)_1 x calE_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 557 | `B12-01048` | 15/2 | 27 | classified | 1 | simple-current extension of `A1,2` x `A1,3` x `C3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 558 | `B12-01048` | 15/2 | 42 | classified | 1 | (G2)_1 x calE_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 559 | `B12-01051` | 7/2 | 14 | classified | 1 | M(5,4) x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 560 | `B12-01061` | 9/2 | 15 | classified | 1 | (G2)_1 x calE_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 561 | `B12-01068` | 177/35 | 11 | classified | 1 | simple-current extension of `TriPotts3` x `A1,1` x `A2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 562 | `B12-01079` | 187/35 | 13 | classified | 1 | explicit construction; current-algebra theorems (Theorems A, A', B, B') | atlas | - |
| 563 | `B12-01083` | 173/35 | 9 | classified | 1 | SU(2)_1 x [SU(2)_3 x SU(2)_5]/Z_2; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 564 | `B12-01083` | 173/35 | 17 | classified | 1 | SU(2)_5 x (G2)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 565 | `B12-01096` | 93/35 | 3 | classified | 1 | simple-current extension of `PF3` x `TriPotts3` x `A1,1`; gluing principle with a partner on the conjugate datum | - | - |
| 566 | `B12-01103` | 257/35 | 27 | classified | 1 | simple-current extension of `A1,1` x `A1,5` x `C3,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 567 | `B12-01103` | 257/35 | 55 | classified | 1 | SU(2)_5 x (F4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 568 | `B12-01173` | 82/15 | 17 | classified | 1 | simple-current extension of `A1,1` x `PF16` x `G2,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 569 | `B12-01173` | 82/15 | 17 | classified | 1 | simple-current extension of `A1,16` x `G2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 570 | `B12-01183` | 118/15 | 28 | classified | 1 | Com_E8+E8(Ex(A1,1 x A1,3 x A2,6)), V_1 = D4,1; gluing principle with a partner on the conjugate datum | commutant, atlas | - |
| 571 | `B12-01183` | 118/15 | 37 | classified | 1 | Ex(A1,16 x F4,1) / Z3 (inner, (h, alpha) = 1/3 on A1 and (1/3, 0, 0, 1/3) on F4); gluing principle with a partner on the conjugate datum | - | - |
| 572 | `B12-01183` | 118/15 | 55 | classified | 1 | simple-current extension of `A1,1` x `PF16` x `F4,1`; gluing principle with a partner on the conjugate datum | atlas | - |
| 573 | `B12-01183` | 118/15 | 55 | classified | 1 | simple-current extension of `A1,16` x `F4,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 574 | `B12-01196` | 48/7 | 46 | classified | 1 | simple-current extension of `TriPotts3` x `U1(12)` x `D5,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 575 | `B12-01196` | 48/7 | 52 | classified | 1 | Com_E8+E8(Ex(A1,1 x A1,5 x D6,1)), V_1 = 0 (+) F4,1; gluing principle with a partner on the conjugate datum | - | - |
| 576 | `B12-01208` | 20/7 | 2 | classified | 1 | simple-current extension of `TriPotts3` x `U1(4)` x `U1(12)`; gluing principle with a partner on the conjugate datum | - | - |
| 577 | `B12-01213` | 36/7 | 12 | classified | 1 | simple-current extension of `A1,1` x `A1,1` x `A1,1` x `A1,5`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 578 | `B12-01214` | 412/65 | 8 | classified | 1 | explicit construction; explicit structure computations | atlas | - |
| 579 | `B12-01214` | 412/65 | 12 | classified | 1 | Ex(A1,3 x V_{sqrt 66 Z} x K(sl2,11) x A2,1), group Z66; explicit structure computations | - | commutant |
| 580 | `B12-01214` | 412/65 | 20 | classified | 1 | simple-current extension of `A1,1` x `A1,11` x `G2,1`; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 581 | `B12-01251` | 472/65 | 14 | classified | 1 | Com_(E8+E8)(Ex(A1,1 x A1,11 x F4,1)), V_1 = 0 (+) G2,2; gluing principle with a partner on the conjugate datum | - | - |
| 582 | `B12-01251` | 472/65 | 28 | classified | 1 | Com_(E8+E8)(Ex(A1,1 x A1,11 x F4,1)), V_1 = 0 (+) G2,1 + G2,1; gluing principle with a partner on the conjugate datum | commutant | - |
| 583 | `B12-01251` | 472/65 | 35 | classified | 1 | tensor product; gluing principle with a partner on the conjugate datum | - | - |
| 584 | `B12-01261` | 108/65 | 0 | classified | 1 | commutant (coset); gluing principle with a partner on the conjugate datum | - | - |
| 585 | `B12-01272` | 3/2 | 1 | classified | 1 | M(4,3) x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 586 | `B12-01275` | 13/2 | 36 | classified | 1 | SU(4)_1 x SO(7)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 587 | `B12-01276` | 11/2 | 37 | classified | 1 | SO(9)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 588 | `B12-01276` | 11/2 | 45 | classified | 1 | M(4,3) x SO(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 589 | `B12-01286` | 7/2 | 11 | classified | 1 | SO(5)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 590 | `B12-01290` | 15/2 | 55 | classified | 1 | SO(5)_1 x SO(10)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 591 | `B12-01290` | 15/2 | 79 | classified | 1 | SO(13)_1 x U(1)_4; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 592 | `B12-01293` | 9/2 | 18 | classified | 1 | SU(2)_2 x SU(4)_1; current-algebra theorems (Theorems A, A', B, B') | - | - |
| 593 | `B12-01295` | 7 | 46 | classified | 1 | orbifold of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 594 | `B12-01296` | 7 | 30 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 595 | `B12-01305` | 3 | 3 | classified | 1 | fixed points `V_L^+` of a lattice algebra; lattice genus and orbifolds of lattice vertex operator algebras | atlas | - |
| 596 | `B12-01308` | 5 | 11 | classified | 1 | simple-current extension of `U1(8)` x `B2,2`; current-algebra theorems (Theorems A, A', B, B') | - | - |
