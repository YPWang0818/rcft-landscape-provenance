"""The characteristics of the sl_2 subalgebras of E6, E7, E8, computed (used by voaclass.viable.embeddings).

The Lie algebra is built from its root lattice (Frenkel-Kac; Kac, Infinite-dimensional Lie algebras, Sec. 7.8): basis
h_i, e_alpha, with [e_a, e_b] = eps(a, b) e_{a+b} when a + b is a root, [e_a, e_{-a}] = eps(a, -a) a (in h), and eps the
bimultiplicative sign with eps(a_i, a_j) = -1 for i < j joined, and for i = j.  For a dominant h (labels <alpha_i, h> in
{0, 1, 2}), grade g = (+) g_j by ad h.  h is the characteristic of an sl_2 triple (h, e, f) iff some e in g_2 has h in
[e, g_{-2}]: for random integer e we solve [e, f] = h exactly over Q; a solution is an exact witness (e, f, h is then an
sl_2 triple: [h, e] = 2e, [h, f] = -2f by the grading).  Distinct nilpotent orbits have distinct characteristics
(Kostant), so when the number of witnessed characteristics equals the number of non-zero nilpotent orbits (quoted:
Collingwood-McGovern, Nilpotent orbits in semisimple Lie algebras, Sec. 8.4: 20 for E6, 44 for E7, 69 for E8) the list is
complete and every other dominant h is not a characteristic.

    characteristics(name) -> frozenset of label tuples (the zero orbit excluded)
"""
import itertools
import random
from functools import lru_cache

import flint

from . import embeddings as E
from . import lie

ORBITS = {"E6": 20, "E7": 44, "E8": 69}          # non-zero nilpotent orbits (quoted)


def _structure(name):
    A = E._cartan(name)
    r = len(A)
    rd = lie.root(name)
    pos = [tuple(int(c) for c in b) for b in rd.pos_roots]
    roots = pos + [tuple(-c for c in b) for b in pos]
    index = {b: i for i, b in enumerate(roots)}

    def eps(a, b):
        s = 0
        for i in range(r):
            for j in range(r):
                if a[i] and b[j] and (i == j or (i < j and A[i][j] == -1)):
                    s += a[i] * b[j]
        return -1 if s % 2 else 1
    return A, r, roots, index, eps


@lru_cache(maxsize=None)
def characteristics(name, seed=1, tries=4):
    A, r, roots, index, eps = _structure(name)
    rng = random.Random(seed)
    At = flint.fmpq_mat(r, r, [A[k][i] for i in range(r) for k in range(r)])
    found = set()
    for p in itertools.product(range(3), repeat=r):
        if not any(p):
            continue
        val = {b: sum(b[k] * p[k] for k in range(r)) for b in roots}
        # h in coroot (= root) coordinates: A^T n = p
        n = At.solve(flint.fmpq_mat(r, 1, list(p)))
        hvec = [n[i, 0] for i in range(r)]
        g2 = [b for b in roots if val[b] == 2]
        gm2 = [b for b in roots if val[b] == -2]
        g0 = [b for b in roots if val[b] == 0]
        if not g2:
            continue
        ok = False
        for _ in range(tries):
            c = {b: rng.randint(-50, 50) or 1 for b in g2}
            # [e, e_{-b}] for b in g2... columns: f = sum y_g e_g over g in gm2; [e, f] lies in g_0 = h + span(g0)
            rows = list(range(r)) + [("r", b) for b in g0]
            pos_of = {x: i for i, x in enumerate(rows)}
            M = [[0] * len(gm2) for _ in rows]
            for col, g in enumerate(gm2):
                for a, ca in c.items():
                    s = tuple(x + y for x, y in zip(a, g))
                    if not any(s):
                        coef = ca * eps(a, g)
                        for i in range(r):
                            M[i][col] += coef * a[i]
                    elif s in index:
                        M[pos_of[("r", s)]][col] += ca * eps(a, g)
            rhs = hvec + [0] * len(g0)
            Mm = flint.fmpq_mat(len(rows), len(gm2), [x for row in M for x in row])
            aug = flint.fmpq_mat(len(rows), len(gm2) + 1, [x for i, row in enumerate(M) for x in row + [rhs[i]]])
            if Mm.rank() == aug.rank():
                ok = True
                break
        if ok:
            found.add(tuple(p))
    if name in ORBITS and len(found) != ORBITS[name]:
        raise ArithmeticError(f"{name}: {len(found)} characteristics witnessed, {ORBITS[name]} orbits")
    return frozenset(found)
