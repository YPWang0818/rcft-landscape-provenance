"""Invariant subspaces of a representation of SL(2, Z) given by (S, exponents), from its commutant.

The vector-valued modular forms of a direct sum are the direct sums of the forms of the summands, and the cost of the
numerical solver grows with the cube of the dimension.  The representation rho_V (x) conj(rho_U) of the residue test is a
tensor product, so every pair (invariant subspace of rho_V, invariant subspace of rho_U) gives an invariant subspace; the
factors have dimension <= 12, and their decomposition is cheap.

`invariant_subspaces(S, exps, conj)` finds the real symmetric matrices that commute with S and with T = diag exp(2 pi i
exps) (they are block diagonal for the eigenspaces of T and solve the linear equations M S = S M; the commutant of such a
representation is spanned by real symmetric matrices, because S is symmetric with conj(S) = S^-1 = S C and C = S^2 lies in
the image of the group), takes a generic one, H, and returns its eigenspaces.  Each is invariant under S and T, lies in
one eigenspace of C (parity +1 or -1) when it is irreducible, and has an orthonormal real basis of vectors that lie in
one eigenspace of T each.

The computation is numerical (mpmath at `prec` bits) and its result is verified: the returned bases are orthonormal, S maps
each subspace to itself (the off-diagonal blocks of B^T S B vanish) and C acts on it as the stated sign, all to the
tolerance 2^(-prec/2); a failure raises ArithmeticError.  A wrong decomposition can therefore not go unnoticed, and a
correct one gives the same spaces of forms as the undivided representation.
"""
from fractions import Fraction


class Subspace:
    """vectors: [{index: mpf}] orthonormal;  exps: the exponent of each vector;  parity: +1 or -1 (eigenvalue of C);
    S: the matrix of rho(S) on the subspace in this basis (mpmath matrix, complex)."""

    def __init__(self, vectors, exps, parity, S):
        self.vectors, self.exps, self.parity, self.S = vectors, exps, parity, S
        self.dim = len(vectors)


def _to_mp(S, prec):
    import mpmath as mp
    n = len(S)
    digits = int(prec * 0.30103) + 10
    M = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            z = S[i][j]
            M[i, j] = mp.mpc(mp.mpf(z.real.mid().str(digits, radius=False)), mp.mpf(z.imag.mid().str(digits, radius=False)))
    return M


def invariant_subspaces(S, exps, conj, prec=384, split=True):
    """The eigenspaces of a generic real symmetric matrix commuting with S (rows of acb) and T = diag exp(2 pi i exps):
    a list of Subspace whose direct sum is the whole space (see the module docstring).  conj: the permutation with
    S^2 = its matrix.  With split=False only the eigenspaces of C are separated (bases (e_i +- e_i*) / sqrt 2)."""
    import mpmath as mp
    n = len(exps)
    exps = [Fraction(e) for e in exps]
    old = mp.mp.prec
    mp.mp.prec = prec
    try:
        tol = mp.mpf(2) ** (-prec // 2)
        Sm = _to_mp(S, prec)
        classes = {}
        for i, e in enumerate(exps):
            classes.setdefault(e % 1, []).append(i)
        # unknowns: the entries (i <= j) of a symmetric matrix that is block diagonal for the eigenspaces of T
        unk = [(idx[a], idx[b]) for idx in classes.values() for a in range(len(idx)) for b in range(a, len(idx))]
        if split:
            cols = []
            for (i, j) in unk:                               # D = M S - S M for M = E_ij + E_ji (E_ii when i = j)
                D = {}
                for (p, q) in ({(i, j), (j, i)}):
                    for b in range(n):
                        D[(p, b)] = D.get((p, b), 0) + Sm[q, b]
                        D[(b, q)] = D.get((b, q), 0) - Sm[b, p]
                cols.append(D)
            u = len(unk)
            Gm = mp.matrix(u, u)
            for a in range(u):
                for b in range(a, u):
                    small, large = (cols[a], cols[b]) if len(cols[a]) <= len(cols[b]) else (cols[b], cols[a])
                    v = mp.fsum((mp.conj(x) * large[k]).real for k, x in small.items() if k in large)
                    Gm[a, b] = Gm[b, a] = v
            ev, evec = mp.eigsy(Gm)
            top = max(abs(x) for x in ev)
            null = [k for k in range(u) if abs(ev[k]) < tol * top]
            if any(tol * top <= abs(ev[k]) < mp.sqrt(tol) * top for k in range(u)):
                raise ArithmeticError("the commutant is not separated from the rest of the spectrum")
        else:
            null = []
        gen = [mp.sqrt(p) - int(mp.sqrt(p)) for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)]
        for attempt in range(4):
            H = mp.matrix(n, n)
            for t, k in enumerate(null):
                g = gen[(t + 5 * attempt) % len(gen)] + (t + attempt) // len(gen)
                for a, (i, j) in enumerate(unk):
                    H[i, j] += g * evec[a, k]
                    if i != j:
                        H[j, i] += g * evec[a, k]
            for i in range(n):                               # + C: separates the parities when the commutant does not
                H[i, conj[i]] += mp.mpf(7) / 3
            found = []                                       # (eigenvalue, exponent, vector)
            for e, idx in classes.items():
                m = len(idx)
                if m == 1:
                    found.append((H[idx[0], idx[0]], e, {idx[0]: mp.mpf(1)}))
                    continue
                sub = mp.matrix(m, m)
                for a in range(m):
                    for b in range(m):
                        sub[a, b] = (H[idx[a], idx[b]] + H[idx[b], idx[a]]) / 2
                w, v = mp.eigsy(sub)
                for q in range(m):
                    found.append((w[q], e, {idx[a]: v[a, q] for a in range(m) if abs(v[a, q]) > tol}))
            found.sort(key=lambda t: t[0])
            groups = [[found[0]]]
            for item in found[1:]:
                gap = item[0] - groups[-1][-1][0]
                if gap < tol:
                    groups[-1].append(item)
                elif gap < mp.mpf(10) ** (-6):
                    groups = None                            # two eigenvalues too close to tell: another generic H
                    break
                else:
                    groups.append([item])
            if groups is not None:
                break
        else:
            raise ArithmeticError("no generic element of the commutant found")
        out = []
        for g in groups:
            vectors = [vec for (_, _, vec) in sorted(g, key=lambda t: (t[1], min(t[2])))]
            vexps = [exps[min(vec)] for vec in vectors]
            # checks: orthonormal, parity
            par = None
            for a, x in enumerate(vectors):
                for b, y in enumerate(vectors):
                    dot = mp.fsum(x[i] * y[i] for i in x if i in y)
                    if abs(dot - (1 if a == b else 0)) > tol:
                        raise ArithmeticError("the basis of an invariant subspace is not orthonormal")
                    cdot = mp.fsum(x[i] * y[conj[i]] for i in x if conj[i] in y)
                    if a == b:
                        sign = int(mp.nint(cdot))
                        if abs(cdot - sign) > tol or sign not in (1, -1) or (par is not None and par != sign):
                            raise ArithmeticError("C is not a sign on an invariant subspace")
                        par = sign
                    elif abs(cdot) > tol:
                        raise ArithmeticError("C is not a sign on an invariant subspace")
            out.append((vectors, vexps, par))
        # checks: S preserves every subspace
        Sx = []                                              # S x for every basis vector, as full vectors
        for vectors, _, _ in out:
            Sx.append([[mp.fsum(Sm[a, i] * x[i] for i in x) for a in range(n)] for x in vectors])
        result = []
        for s, (vectors, vexps, par) in enumerate(out):
            for s2, (vectors2, _, _) in enumerate(out):
                if s2 == s:
                    continue
                for y in vectors2:
                    for col in Sx[s]:
                        if abs(mp.fsum(y[a] * col[a] for a in y)) > tol:
                            raise ArithmeticError("S does not preserve the subspaces found")
            d = len(vectors)
            Ssub = mp.matrix(d, d)
            for a, y in enumerate(vectors):
                for b in range(d):
                    Ssub[a, b] = mp.fsum(y[i] * Sx[s][b][i] for i in y)
            result.append(Subspace(vectors, vexps, par, Ssub))
        if sum(r.dim for r in result) != n:
            raise ArithmeticError("the subspaces do not add up to the whole space")
        return result
    finally:
        mp.mp.prec = old
