"""Stage A: from the modular data of the Anyon Atlas to the candidate character vectors.

The pipeline (doc/stage-a.md):

    atlas        the input: the bosonic records of rank <= 12 of the Atlas download (data/atlas/), exact cyclotomic S-hat and T;
                 the modular-data axioms checked exactly; the 614 data with positive quantum dimensions, the central charge
                 in (0, 8], and the 542 with rank >= 2 and 1 < c <= 8
    cyclotomic   exact arithmetic in Q(zeta_N) for the entries of S-hat and T
    xi           step 1: reduced rows, the fundamental matrix Xi of a datum at its central charge (exponents Lambda and chi
                 from S, verified by the exact Riemann-Hilbert equations and the S relation), the exact recursion, the
                 character space Z = Xi P(a)
    spaces       step 1 for the 542 data -> data/stage_a/spaces.json; load() verifies a stored record before use
    weight2      the exact space of weight-two forms of a datum (through eta^4 and a second fundamental matrix)
    select       steps 2 and 3: the box of the principal coordinates proved by exact linear programming, and every integer
                 point with non-negative integral Virasoro multiplicities
    symmetry     automorphisms of a datum and the orbits of the vectors
    partners     step 3: the gluing test with known partners at c + c~ = 24 (data/stage_a/partners.json.gz)
    mlde         step 4: a vector against its modular linear differential equation, exactly
    exclude      step 5: cheap current-algebra tests, Lagrangian algebras, the second-moment test
    run          steps 2 to 5 for the 542 data -> data/stage_a/selection.json, data/stage_a/candidates.json

Stage B (the rest of voaclass) starts from the candidates that stage A produces.
"""
