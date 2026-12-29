"""Automorphisms of a modular datum, and their action on the character vectors.

An automorphism of a datum is a permutation sigma of its simple objects with sigma(0) = 0 that preserves the spins and S-hat:
h_sigma(a) = h_a and S-hat_{sigma(a) sigma(b)} = S-hat_ab (hence the fusion rules and charge conjugation).  If a VOA realises a
character vector Z through an identification of its modules with the simple objects, it realises sigma Z,
(sigma Z)_{sigma(a)} = Z_a, through that identification followed by sigma: the two vectors describe the same VOA.  A candidate
is therefore an orbit of the automorphism group on the admissible vectors.

    automorphisms(datum)           -> the group, as permutations of the Atlas indices (sigma[a] = image of a), identity first
    row_permutations(R, auts)      -> the induced permutations of the reduced rows of xi.Reduced
    coordinate_permutations(space, auts) -> the induced permutations of the coordinates a of xi.CharacterSpace (distinct ones)
    orbit(a, perms), representative(a, perms), orbit_size(a, perms)
        (g a)_{g(t)} = a_t; the representative of an orbit is its lexicographically smallest vector
"""


def automorphisms(datum):
    """Every permutation of the simple objects fixing the vacuum and preserving the spins and S-hat (exact comparison in
    Q(zeta_N)); backtracking over the objects in order, an image must have the same spin and quantum dimension."""
    S, h, r = datum.S, datum.spins, datum.rank
    cand = [[b for b in range(r) if h[b] == h[a] and S[0][b] == S[0][a] and S[b][b] == S[a][a]] for a in range(r)]
    cand[0] = [0]
    out, sigma, used = [], [None] * r, [False] * r

    def rec(a):
        if a == r:
            out.append(list(sigma))
            return
        for b in cand[a]:
            if used[b]:
                continue
            if all(S[b][sigma[x]] == S[a][x] for x in range(a)):
                sigma[a], used[b] = b, True
                rec(a + 1)
                used[b] = False
        sigma[a] = None
    rec(0)
    out.sort(key=lambda s: (s != list(range(r)), s))
    return out


def row_permutations(R, auts):
    """For each automorphism the permutation g of the reduced rows: g[j] = the row of sigma(rep_j) (the row of a primary is
    that of its class {a, conj a})."""
    row_of = {}
    for j, a in enumerate(R.reps):
        row_of[a] = j
        row_of[R.conj[a]] = j
    return [[row_of[s[a]] for a in R.reps] for s in auts]


def coordinate_permutations(space, auts):
    """The distinct permutations of the coordinates of a character space induced by the automorphisms:
    g[t] = index of the coordinate of the row g(row of coordinate t).  (An automorphism preserves h, so it maps rows with
    Delta <= 0 to such rows.)"""
    pos = {row: t for t, row in enumerate(space.coords)}
    perms = []
    for g in row_permutations(space.R, auts):
        p = tuple(pos[g[row]] for row in space.coords)
        if p not in perms:
            perms.append(p)
    return perms


def act(a, perm):
    """(g a)_{g(t)} = a_t."""
    out = [None] * len(a)
    for t, x in enumerate(a):
        out[perm[t]] = x
    return tuple(out)


def orbit(a, perms):
    return sorted({act(a, p) for p in perms})


def representative(a, perms):
    return min(act(a, p) for p in perms)


def orbit_size(a, perms):
    return len({act(a, p) for p in perms})
