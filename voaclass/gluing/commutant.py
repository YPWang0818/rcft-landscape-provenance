"""Multiplicity spaces of the holomorphic lattice vertex operator algebras V_E8, V_{E8+E8}, V_{D16+} under an affine
subalgebra given by its Cartan datum.

An embedding of g^ = g_1^(k_1) x ... x g_m^(k_m) in the weight-one Lie algebra of the host H (e8, e8 + e8, so(32))
enters only through the images of the simple coroots in the Cartan subalgebra of H (vectors of the lattice of H).
As a g^-module H = sum_lambda L(lambda) (x) B_lambda, and B_lambda[n] is the coefficient of q^n x^lambda in

    theta_H(q, x) / phi(q)^rank(H) * prod_f D_{g_f}(q, x_f)

(`branching`); theta_H is a sum of products of one-variable series (`series`).  In E8 + E8 a factor may have a piece
in each copy (a diagonal subalgebra, indices adding up to the level): each copy is first multiplied by the
denominators of the factors that lie entirely in it and restricted to their integrable weights, which keeps the
series of a copy small; the product of the two copies is then multiplied by the denominators of the diagonal factors.

A simply-laced factor X at level 1 of large rank (E6, E7, D_n, A_n with n >= 4) is not divided out by its
denominator.  Its simple coroots are roots x_1..x_r of E8 spanning a root lattice X; with P = X^perp in E8,

    V_E8 = sum over the cosets c of E8 / (X + P) of  L_X(l_c) (x) V_{P + mu_c}

(Frenkel-Kac: the module V_{X + lambda} of V_X = L_X at level 1 is the level-one module whose highest weight l is in
the class lambda), so the multiplicity space of the X-label l is the sum of the lattice modules V_{P + mu_c} with
l_c = l, whose refined theta series is computed by enumerating the vectors of the small lattice P.

Results are dictionaries {row: [B[0], ..., B[N]]}, row = the Dynkin labels of all factors concatenated, followed by
the charges under optional "flavour" vectors (elements of the Cartan subalgebra of H commuting with the embedded
algebra: then every B_lambda is graded by their charges).  B[n] counts states of L_0 = n in H.
"""
from fractions import Fraction as F
from math import lcm

import numpy as np

from .. import affine
from . import branching as br
from . import e8
from . import series as sr

BIG_WEYL = 1152            # factors with a larger Weyl group are treated by the coset decomposition (level 1 only)


def ranks(targets):
    """The ranks of the simple Lie algebras targets = [(series, n, level)]."""
    return [affine.root_data(s, n).rank for s, n, _ in targets]


def _columns(targets):
    out, o = [], 0
    for r in ranks(targets):
        out.append(list(range(o, o + r)))
        o += r
    return out, o


def uses_coset_decomposition(series, n, level):
    """Is the factor treated by the coset decomposition of the module docstring (simply laced, level 1, Weyl group
    of more than BIG_WEYL elements) instead of its Weyl-Kac denominator?"""
    rd = affine.root_data(series, n)
    simply_laced = all(rd.gram[i][i] == 2 for i in range(rd.rank))
    return level == 1 and simply_laced and e8.weyl_group_order(series, n) > BIG_WEYL


def _integer_kernel(M):
    """A basis (rows) of the lattice {c in Z^m : c M = 0} for an integer m x r matrix M (Hermite normal form of
    [M | 1]: the rows whose M-part vanishes; the transformation is unimodular, so the lattice is saturated)."""
    from flint import fmpz_mat
    m, r = M.shape
    aug = fmpz_mat(m, r + m, [int(M[i, j]) if j < r else int(j - r == i) for i in range(m) for j in range(r + m)])
    Hn = aug.hnf()
    rows = []
    for i in range(m):
        if all(int(Hn[i, j]) == 0 for j in range(r)):
            rows.append([int(Hn[i, r + j]) for j in range(m)])
    return np.array(rows, dtype=np.int64).reshape(len(rows), m)


def regular_sectors(xroots2, series, n, forms2, xcols, N):
    """The series sum_l [X-label l in the columns xcols] q^{h_X(l)} sum_{c: l_c = l} theta_{P + mu_c}(q, x) of the
    coset decomposition in the module docstring: xroots2 = the simple roots of X (doubled coordinates, r x 8),
    forms2 = the R x 8 matrix of the other fugacity vectors (rows xcols are ignored; all others must be orthogonal
    to X).  Grades through N; the grade unit is chosen so that the conformal weights of X are representable."""
    rd = affine.root_data(series, n)
    r = rd.rank
    X = np.asarray(xroots2, dtype=np.int64)
    C = (X @ X.T) // 4
    assert C.tolist() == [[int(2 * rd.gram[i][j] / rd.gram[j][j]) for j in range(r)] for i in range(r)]
    forms2 = np.array(forms2, dtype=np.int64)
    forms2[xcols] = 0
    if np.any(forms2 @ X.T):
        raise ArithmeticError("a fugacity vector is not orthogonal to the level-one factor")
    M = (e8.SIMPLE2 @ X.T) // 4                                   # (alpha_i, x_j)
    K = _integer_kernel(M)                                         # P in root coordinates
    Pb = K @ e8.SIMPLE2                                            # doubled coordinates
    k = len(Pb)
    GP = [[F(int(Pb[a] @ Pb[b]), 4) for b in range(k)] for a in range(k)]
    import sympy
    Ci = sympy.Matrix(r, r, lambda i, j: int(C[i, j])).inv()
    GPi = sympy.Matrix(k, k, lambda a, b: sympy.Rational(GP[a][b].numerator, GP[a][b].denominator)).inv() if k else None
    lab1 = [tuple(l) for l in affine.level_weights(rd, 1)]

    def cls(m):
        return tuple(sum(F(int(Ci[i, j].p), int(Ci[i, j].q)) * int(m[j]) for j in range(r)) % 1 for i in range(r))
    label_of = {cls(l): l for l in lab1}
    assert len(label_of) == len(lab1)
    # the index of X + P in E8 is sqrt(det X det P)
    detX = int(sympy.Matrix(r, r, lambda i, j: int(C[i, j])).det())
    detP = sympy.Matrix(k, k, lambda a, b: sympy.Rational(GP[a][b].numerator, GP[a][b].denominator)).det() if k else 1
    index2 = detX * detP
    index = int(sympy.sqrt(index2))
    assert index * index == index2
    reps, norm = {}, 0
    while len(reps) < index:
        vs = [np.zeros(8, dtype=np.int64)] if norm == 0 else list(e8.vectors_of_norm(norm))
        for v in vs:
            mx = (X @ v) // 4
            sh = tuple(sum(F(int(GPi[a, b].p), int(GPi[a, b].q)) * F(int(Pb[b] @ v), 4) for b in range(k)) % 1
                       for a in range(k))
            reps.setdefault((cls(mx), sh), None)
        norm += 2
        if norm > 8:
            raise ArithmeticError("coset representatives of E8 / (X + P) not found")
    hX = {l: affine.conformal_weight(rd, l, 1) for l in lab1}
    unit = 8
    for hv in hX.values():
        unit = lcm(unit, hv.denominator)
    fo = [[F(int(forms2[j] @ Pb[a]), 4) for a in range(k)] for j in range(len(forms2))]
    parts = []
    for (cx, sh) in reps:
        l = label_of[cx]
        if hX[l] > N:
            continue
        th = sr.box_theta(GP, list(sh), fo, 2 * (N - hX[l]), unit)
        th = th.shifted(int(hX[l] * unit))
        w = th.w.copy()
        w[:, xcols] = np.array(l, dtype=np.int64) * th.wscale
        parts.append(sr.Sparse(th.g, w, th.c, unit, th.wscale))
    return sr.add(*parts), unit


def copy_series(targets, pieces, flavour, N, own):
    """One copy of E8: the refined series of V_E8 / (Heisenberg and level-one parts divided out later), reduced by
    the denominators of the factors in `own`.

    targets: all factors [(series, n, level)]; pieces: {factor number: (index, coroots2 (rank x 8))} for the factors
    with a piece in this copy; flavour: (n_f x 8) doubled coordinates of the flavour vectors in this copy;
    own: the factor numbers that lie entirely in this copy.  Returns (Sparse, power of 1/phi still to be applied)."""
    cols, R = _columns(targets)
    nf = len(flavour)
    H2 = np.zeros((R + nf, 8), dtype=np.int64)
    for f, (_, cr) in pieces.items():
        H2[cols[f]] = cr
    if nf:
        H2[R:] = flavour
    trick = [f for f in pieces if f in own and uses_coset_decomposition(targets[f][0], targets[f][1], pieces[f][0])]
    if len(trick) > 1:
        raise NotImplementedError("two large level-one factors in one copy of E8")
    power = 8
    if trick:
        f = trick[0]
        theta, _ = regular_sectors(pieces[f][1], targets[f][0], targets[f][1], H2, cols[f], N)
        power -= len(cols[f])
    else:
        theta = sr.theta_Dplus(H2, N)
    for f in sorted(own):
        if f in pieces and f not in trick:
            theta = br.divide(theta, cols[f], targets[f][0], targets[f][1], targets[f][2], N)
    return theta, power


def _split_rows(B, R):
    """{labels: {charges: series}} from {row: series}."""
    out = {}
    for row, ser in B.items():
        out.setdefault(row[:R], {})[row[R:]] = ser
    return out


def e8_modules(targets, coroots, N, flavour=None):
    """The multiplicity spaces of V_E8 under the affine algebra with Cartan datum `coroots` (one (rank x 8) array of
    doubled coordinates per target): {labels: [B[0..N]]}, or {labels: {charges: [...]}} with flavour vectors."""
    fl = np.zeros((0, 8), dtype=np.int64) if flavour is None else np.asarray(flavour, dtype=np.int64)
    pieces = {f: (targets[f][2], np.asarray(coroots[f], dtype=np.int64)) for f in range(len(targets))}
    theta, power = copy_series(targets, pieces, fl, N, set(range(len(targets))))
    B = br.read(theta, N, power)
    _, R = _columns(targets)
    return _split_rows(B, R) if flavour is not None else B


class TwoCopies:
    """V_{E8+E8} under affine algebras whose factors have pieces in one or both copies; the reduced series of a
    copy is cached, since the same copy datum occurs in many pairs."""

    def __init__(self, targets, N):
        self.targets = list(targets)
        self.N = N
        self.cols, self.R = _columns(self.targets)
        self._cache = {}

    def _copy(self, pieces, own, flavour):
        key = (tuple(sorted((f, i, cr.tobytes()) for f, (i, cr) in pieces.items())), tuple(sorted(own)),
               flavour.tobytes())
        if key not in self._cache:
            self._cache[key] = copy_series(self.targets, pieces, flavour, self.N, own)
        return self._cache[key]

    def modules(self, pieces_a, pieces_b, flavour=None):
        """pieces_a, pieces_b: {factor number: (index, coroots2)} of the two copies; flavour: None or an
        (n_f x 16) array (the first 8 columns in copy a).  Returns the dictionary of the module docstring."""
        nf = 0 if flavour is None else len(flavour)
        fl = np.zeros((0, 16), dtype=np.int64) if flavour is None else np.asarray(flavour, dtype=np.int64)
        both = set(pieces_a) & set(pieces_b)
        ta, pa = self._copy(pieces_a, set(pieces_a) - both, fl[:, :8])
        tb, pb = self._copy(pieces_b, set(pieces_b) - both, fl[:, 8:])
        unit = lcm(ta.unit, tb.unit)
        theta = sr.product(ta.with_unit(unit), tb.with_unit(unit), self.N * unit)
        for f in sorted(both):
            s, n, k = self.targets[f]
            theta = br.divide(theta, self.cols[f], s, n, k, self.N)
        B = br.read(theta, self.N, pa + pb)
        return _split_rows(B, self.R) if flavour is not None else B


def _vector_block(targets, cols, H2):
    """(factor number, its coordinates) of a factor D_n (n >= 5) at level one acting on V_{D16+} by its vector
    representation on n of the 16 coordinates, on which no other factor acts; or None."""
    for f, (s, n, k) in enumerate(targets):
        if s != "D" or k != 1 or not uses_coset_decomposition(s, n, k):
            continue
        S = sorted({int(i) for j in cols[f] for i in np.flatnonzero(H2[j])})
        others = [j for g in range(len(targets)) if g != f for j in cols[g]]
        if len(S) == n and not (others and np.any(H2[np.ix_(others, S)])):
            return f, S
    return None


def _d16_split(targets, cols, H2, chirality, N, f, S):
    """The multiplicity spaces of V_{D16+} for a factor D_n (number f, coordinates S) at level one acting by its vector
    representation.  The vectors of D16+ are x = (x_S, x_rest), both integral with an even sum of coordinates, or both
    half-integral with the sign of `series.theta_Dplus` equal to the chirality; so V_{D16+} = sum_P L_{D_n}(l_P) (x) V_P
    over the four classes P of x_rest (integral or half-integral, sign +-1), l_P the level-one label of the class of the
    x_S that complete it (computed from one representative: its Dynkin labels modulo the root lattice).  Hence
    B_(l_P, lambda)[g] is the multiplicity of lambda in theta_P / phi^(16 - n) at L_0 = g - h(l_P), and the Weyl group of
    D_n (of order 2^(n-1) n!) is never summed over."""
    import sympy
    s, n, _ = targets[f]
    rd = affine.root_data(s, n)
    A = br.cartan_matrix(rd)
    Ai = sympy.Matrix(A).inv()
    lab1 = [tuple(int(x) for x in l) for l in affine.level_weights(rd, 1)]
    rest = [i for i in range(16) if i not in S]
    Hr = H2[:, rest]
    Hs = H2[cols[f]][:, S]

    def label(xS):
        lab = [sum(F(int(Hs[j, i]), 2) * xS[i] for i in range(n)) for j in range(n)]
        hits = [l for l in lab1
                if all(x.q == 1 for x in Ai * sympy.Matrix([sympy.Rational(a - b) for a, b in zip(lab, l)]))]
        if len(hits) != 1:
            raise ArithmeticError("the class of a vector of the D_n block is not a level-one label")
        return hits[0]
    parts = []
    for half in (False, True):
        A0 = sr.coordinate_chain(sr.Sparse.one(len(H2)), Hr, 8 * N, half, False)
        A1 = sr.coordinate_chain(sr.Sparse.one(len(H2)), Hr, 8 * N, half, True)
        for eps in (+1, -1):                                       # the sign of x_rest
            want = eps if not half else eps * chirality              # the sign the part x_S must carry
            if not half:
                xS = [F(0)] * n if want == 1 else [F(1)] + [F(0)] * (n - 1)
            else:
                xS = [F(1, 2)] * n if want == 1 else [F(-1, 2)] + [F(1, 2)] * (n - 1)
            lab = label(xS)
            h = affine.conformal_weight(rd, lab, 1)
            if h > N:
                continue
            th = sr.add(A0, A1.scaled(eps)).halved().shifted(int(h * 8))
            w = th.w.copy()
            w[:, cols[f]] = np.array(lab, dtype=np.int64) * th.wscale
            parts.append(sr.Sparse(th.g, w, th.c, th.unit, th.wscale))
    theta = sr.add(*parts)
    for g, (s2, n2, k2) in enumerate(targets):
        if g != f:
            theta = br.divide(theta, cols[g], s2, n2, k2, N)
    return br.read(theta, N, 16 - n)


def d16_modules(targets, H2, chirality, N, flavour=None):
    """The multiplicity spaces of V_{D16+} (the spinor coset chosen by chirality = +-1) under the affine algebra
    whose simple coroots have the doubled orthonormal coordinates H2 (R x 16).  A factor D_n (n >= 5) at level one
    acting by its vector representation is split off (`_d16_split`) instead of being divided by its denominator."""
    cols, R = _columns(targets)
    H2 = np.asarray(H2, dtype=np.int64)
    if flavour is None:
        vb = _vector_block(targets, cols, H2)
        if vb is not None:
            return _d16_split(targets, cols, H2, chirality, N, *vb)
    if flavour is not None:
        H2 = np.concatenate([H2, np.asarray(flavour, dtype=np.int64)])
    theta = sr.theta_Dplus(H2, N, chirality=chirality)
    for f, (s, n, k) in enumerate(targets):
        theta = br.divide(theta, cols[f], s, n, k, N)
    B = br.read(theta, N, 16)
    return _split_rows(B, R) if flavour is not None else B


def host_character(host, N):
    """The coefficients of q^0..q^N of the character of the host ("E8", "E8+E8" or "D16+") times q^(c/24):
    theta / phi^rank."""
    n = 8 if host == "E8" else 16
    th = sr.theta_Dplus(np.zeros((0, 8 if host != "D16+" else 16), dtype=np.int64), N)
    T = [0] * (N + 1)
    for g, c in zip(th.g.tolist(), th.c.tolist()):
        T[g // 8] += c
    if host == "E8+E8":
        T = [sum(T[i] * T[k - i] for i in range(k + 1)) for k in range(N + 1)]
    P = sr.inverse_phi_power(n, N)
    return [sum(T[i] * P[k - i] for i in range(k + 1)) for k in range(N + 1)]


def reconstruction(targets, B, N):
    """sum_lambda B_lambda(q) ch L(lambda)(q) through q^N for B = {flat labels: [B[0..N]]}: it must be the character
    of the host (the self-test of a branching; the affine characters are those of `voaclass.affine`)."""
    cols, _ = _columns(targets)
    out = [0] * (N + 1)
    for row, ser in B.items():
        ch = [1] + [0] * N
        for f, (s, n, k) in enumerate(targets):
            a = affine.wzw_qseries(s, n, tuple(row[c] for c in cols[f]), k, N)
            ch = [sum(ch[i] * a[j - i] for i in range(j + 1)) for j in range(N + 1)]
        for g, m in enumerate(ser):
            if m:
                for j in range(N + 1 - g):
                    out[g + j] += m * ch[j]
    return out
