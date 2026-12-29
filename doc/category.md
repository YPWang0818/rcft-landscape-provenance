# Data that determine their category (`voaclass.gluing.category`)

`certificate(atlas_id)` returns the prime factors of a datum with the type of each, and `ok` when every factor has one. The
proof is Section 7 of the paper (Theorem "Data that determine their category"); the code checks its conditions.

- Fusion rules, spins, centralizers and the splitting into factors are exact. Dimensions, Frobenius-Schur indicators, braiding
  eigenvalues and the Gauss sum are balls (192 bits).
- The central charge of a factor comes from its Gauss sum (`gauss_c`), which agrees with the recorded `c` for all 435 data.

| Type | Meaning | Source |
|---|---|---|
| `pointed`, `ising` | quadratic form; twist of `sigma` | Drinfeld-Gelaki-Nikshych-Ostrik |
| `odd`, `D` | `SO(3)_k`, `k` odd; the extension of `A_{1,k}`, `4 | k` | trivalent categories (Morrison-Peters-Snyder), Nikshych on braidings |
| `even` | a subcategory `SO(3)_k`, `k = 2 mod 4`, with centralizer `{1, fermion}` | the same, and the 16 minimal modular extensions (Lan-Kong-Wen) |
| `G2, k` | fusion rules of `G_{2,3}`, `G_{2,4}` | Martirosyan-Wenzl (preprint; their parameter is `3k`) |
| `PSU(3)_7` | root-lattice part of `A_{2,7}` | Kazhdan-Wenzl, Feng-Ming-Rowell |
| `C(3, 3)ad` | root-lattice part of `C_{3,3}` | Tuba-Wenzl |

**Status.** 361 of the 435 data of the candidates are certified. The gluing group and the structure
computations that use the category need 94 data (113 candidates); the only one without a certificate is `B09-00143` (No. 217), which keeps Hypothesis `mtc`. `voaclass.classify.hypotheses` drops `mtc` when the
certificate holds. Tests: `tests/test_category.py`.
