"""
No. 298: the algebra U = <g2, omega', Y> inside V_{A6} (data/exotic/298/construction.json), and its exact light computations.

    G = G2A6()                       the setting: V_{A6} over F = Q(sqrt -11), the 14 currents, omega, omega_{g2}, omega', p1, p2,
                                     the seed y = (a/b) p1 + p2 and its g2-orbit Y (seven vectors)
    construction(G)                  g2 closed under the bracket, Dynkin index 2 (omega_{g2} with k = 2: every current primary of
                                     weight one, c = 14/3), omega' a Virasoro vector of c = 4/3 commuting with g2, the seed a
                                     g2-highest-weight vector of type 7, affine primary, quasi-primary, omega'-primary of weight
                                     8/3; Y seven-dimensional; the closure u_(3) u' in L(G_{2,2})_2 + C omega', u_(4) u' in g2,
                                     u_(5) u' in C 1 for u, u' in Y; the invariant pairing on Y non-degenerate -- all exact over F
    forced(G)                        Proposition "forced" (1)-(2): the highest-weight vectors of type 7 in weight three that are
                                     primary for the affine algebra and for omega' form the span of p1, p2 (an exact kernel over Q
                                     in the block of weight 3 and torus weight (1,0)); for Y(a, b) = g2-module of a p1 + b p2 the
                                     residuals of u_(3) u' modulo L(G_{2,2})_2 + C omega' are proportional to the quadric
                                     a^2 - 885/2174 ab + 1863/17392 b^2 (exact over Q); the dimension of Z_3 modulo a prime
    unitarity(G)                     J = Theta o conj: J(g2) = g2, J(omega') = omega', J(Y) = Y; Theta(Y) is the seven-plet of the
                                     other root
    recoupling()                     the G2-recoupling operator Psi_rc on 7 (x) 14: eigenvalues 0, -2/3, 1/2 on 7, 27, 64 (exact)
    ward(c, h, N)                    the vacuum-module component of phi_(2h-1-N) phi for a Virasoro primary phi (Ward identities):
                                     at c = 4/3, h = 8/3: 4 omega' (N = 2), 2 Upsilon (N = 4), 55/87 L_{-2}^3 1 (N = 6), exact
"""
import functools
import itertools
import json
import os
from fractions import Fraction as F

from . import exact, modp, stage
from .exact import KVec
from .field import Field
from .principal import KSpan, kconj

CONSTRUCTION = os.path.join(stage.ROOT, "data", "exotic", "298", "construction.json")
SIMPLE = ((2, -1), (-3, 2))          # the simple roots of g2 in Dynkin labels (short, long)


def _vec(K, d, b=None):
    """{key string: rational} (and optionally the sqrt(-11) parts) -> KVec."""
    out = {}
    for k, v in d.items():
        out[exact.parse_key(k)] = (F(v), F(0))
    if b:
        for k, v in b.items():
            key = exact.parse_key(k)
            a0 = out.get(key, (F(0), F(0)))[0]
            out[key] = (a0, F(v))
    return KVec.from_fractions(K, out)


class G2A6:
    def __init__(self, construction=CONSTRUCTION, lmax=6):
        self.con = construction if isinstance(construction, dict) else json.load(open(construction))
        self.K = Field(int(self.con["field"]["D"]))
        self.G = self.con["gram"]
        self.r = len(self.G)
        self.A = exact.Algebra(self.G, self.K, lmax=lmax)
        self.forms = self.con["forms"]
        self.level, self.hvee = 2, 4

    # ------------------------------------------------------------------ vectors
    def torus(self, key):
        beta = key[0]
        return tuple(sum(f * b for f, b in zip(fm, beta)) for fm in self.forms)

    def vtorus(self, v):
        ws = {self.torus(k) for k in v.co}
        if len(ws) != 1:
            raise ValueError("not homogeneous for the torus")
        return ws.pop()

    def prod(self, x, m, y):
        return self.A.prod(x, m, y)

    @functools.cached_property
    def vacuum(self):
        return KVec.from_fractions(self.K, {((0,) * self.r, ()): (F(1), F(0))})

    @functools.cached_property
    def currents(self):
        return [_vec(self.K, d) for d in self.con["currents"]]

    @functools.cached_property
    def omega(self):
        return self.A.conformal()

    @functools.cached_property
    def p(self):
        return _vec(self.K, self.con["p1"]), _vec(self.K, self.con["p2"])

    @functools.cached_property
    def ab(self):
        return tuple(F(x) for x in self.con["line"]["a_over_b"])

    def seed_of(self, a, b=(F(1), F(0))):
        """a p1 + b p2 for a, b in F (pairs of rationals)."""
        p1, p2 = self.p
        return p1.scale(tuple(a)) + p2.scale(tuple(b))

    @functools.cached_property
    def seed(self):
        return self.seed_of(self.ab)

    def root_currents(self):
        """{torus weight: current} for the twelve root vectors."""
        out = {}
        for x in self.currents:
            w = self.vtorus(x)
            if w != (0, 0):
                out[w] = x
        return out

    def orbit(self, v):
        """The g2-module generated by v under the zero modes of the currents: a list of vectors homogeneous for the torus."""
        vecs = [v]
        span = KSpan([v], self.K)
        frontier = [v]
        while frontier:
            new = []
            for u in frontier:
                for x in self.currents:
                    w = self.prod(x, 0, u)
                    if w.iszero() or span.contains([w]):
                        continue
                    vecs.append(w)
                    span = KSpan(vecs, self.K)
                    new.append(w)
            frontier = new
        return vecs

    @functools.cached_property
    def Y(self):
        return self.orbit(self.seed)

    @functools.cached_property
    def gram_g2(self):
        """(x_a, x_b): the vacuum coefficient of x_a(1) x_b (rational)."""
        return [[self.A.vacuum(self.prod(a, 1, b))[0] for b in self.currents] for a in self.currents]

    @functools.cached_property
    def omega_g2(self):
        """The Sugawara vector k / (2 (k + h^vee)) sum (B^-1)_ab x_a(-1) x_b, k = 2, h^vee = 4."""
        import flint
        n = len(self.currents)
        B = flint.fmpq_mat(n, n, [flint.fmpq(x.numerator, x.denominator) for row in self.gram_g2 for x in row])
        Bi = B.inv()
        k, hv = self.level, self.hvee
        out = None
        for a in range(n):
            for b in range(n):
                c = Bi[a, b]
                if c != 0:
                    t = self.prod(self.currents[a], -1, self.currents[b]).scale(F(int(c.p), int(c.q)) * F(k, 2 * (k + hv)))
                    out = t if out is None else out + t
        return out

    @functools.cached_property
    def omega_prime(self):
        return self.omega - self.omega_g2

    @functools.cached_property
    def L2_affine(self):
        """A basis of L(G_{2,2})_2: x_a(-1) x_b (a <= b) and x_a(-2) 1 (119 vectors)."""
        X = self.currents
        out = [self.prod(X[a], -1, X[b]) for a in range(len(X)) for b in range(a, len(X))]
        out += [self.prod(x, -2, self.vacuum) for x in X]
        return out

    @functools.cached_property
    def U2(self):
        return KSpan(self.L2_affine + [self.omega_prime], self.K)

    @functools.cached_property
    def g2span(self):
        return KSpan(self.currents, self.K)

    # ------------------------------------------------------------------ Theta and J
    def theta(self, v):
        lam = self.con["theta"]["lambda"]
        out = {}
        for (beta, osc), co in v.co.items():
            s = (-1) ** len(osc)
            num, den = 1, 1
            for b_, l_ in zip(beta, lam):
                if b_ > 0:
                    num *= l_ ** b_
                elif b_ < 0:
                    den *= l_ ** (-b_)
            out[(tuple(-x for x in beta), osc)] = tuple(F(s * x * num, den * v.den) for x in co)
        return KVec.from_fractions(self.K, out)

    def J(self, v):
        return self.theta(kconj(v))


def _is_multiple(v, w, K):
    """v = c w for some c in K (w != 0)? returns c or None."""
    if w.iszero():
        return None
    k0 = next(iter(w.co))
    wc = w.coeff(k0)
    vc = v.coeff(k0)
    # c = vc / wc in K = Q(sqrt D): (a + b s)/(c + d s) = (a + b s)(c - d s)/(c^2 - D d^2)
    D = K.D[0]
    nrm = wc[0] ** 2 - D * wc[1] ** 2
    c = ((vc[0] * wc[0] - D * vc[1] * wc[1]) / nrm, (vc[1] * wc[0] - vc[0] * wc[1]) / nrm)
    return c if (v - w.scale(c)).iszero() else None


# ------------------------------------------------------------------------------------------------ the light exact stages
def construction(G):
    """The construction, exactly over F."""
    P, X, K = G.prod, G.currents, G.K
    rec = {}
    # g2: closed under the bracket; Cartan and roots; the root system of G2 in Dynkin labels
    wts = [G.vtorus(x) for x in X]
    roots = sorted(w for w in wts if w != (0, 0))
    g2_roots = sorted({(2, -1), (-3, 2), (-1, 1), (1, 0), (3, -1), (0, 1)} | {(-a, -b) for a, b in
                      [(2, -1), (-3, 2), (-1, 1), (1, 0), (3, -1), (0, 1)]})
    rec["roots_are_G2"] = roots == g2_roots and wts.count((0, 0)) == 2
    rec["bracket_closed"] = all(G.g2span.contains([P(a, 0, b)]) for a, b in itertools.combinations(X, 2))
    # Chevalley normalisation (Lemma ex298-g2modp): [[J_a, J_-a], J_a] = -2 J_a for the two simple roots a, so that
    # e = J_a, f = -J_-a, h = [e, f] are Chevalley generators with integral coordinates in the currents
    R0 = G.root_currents()
    rec["chevalley_simple"] = all(P(P(R0[a], 0, R0[(-a[0], -a[1])]), 0, R0[a]) == R0[a].scale(F(-2)) for a in SIMPLE)
    # the Sugawara vector at level 2: Virasoro of c = 14/3, every current primary of weight one
    wg = G.omega_g2
    c_g2 = 2 * G.A.vacuum(P(wg, 3, wg))[0]
    rec["omega_g2_virasoro"] = P(wg, 1, wg) == wg.scale(2) and P(wg, 2, wg).iszero()
    rec["c_g2"] = str(c_g2)
    rec["currents_primary_weight_one"] = all(P(wg, 1, x) == x and P(wg, 2, x).iszero() for x in X)
    rec["level_is_2"] = c_g2 == F(2 * 14, 2 + 4) and rec["currents_primary_weight_one"]
    # omega' = omega - omega_g2: Virasoro of c = 4/3, commuting with g2
    wp = G.omega_prime
    rec["c_prime"] = str(2 * G.A.vacuum(P(wp, 3, wp))[0])
    rec["omega_prime_virasoro"] = P(wp, 1, wp) == wp.scale(2) and P(wp, 2, wp).iszero()
    rec["omega_prime_commutes"] = all(P(x, m, wp).iszero() for x in X for m in (0, 1, 2))
    rec["omega_prime_not_affine"] = not KSpan(G.L2_affine, K).contains([wp])
    # the seed
    y = G.seed
    w = G.omega
    rec["seed_torus_weight"] = list(G.vtorus(y))
    R = G.root_currents()
    rec["seed_highest_weight"] = all(P(R[s], 0, y).iszero() for s in SIMPLE)
    rec["seed_affine_primary"] = all(P(x, m, y).iszero() for x in X for m in (1, 2))
    rec["seed_quasi_primary_weight_3"] = P(w, 1, y) == y.scale(3) and P(w, 2, y).iszero() and P(w, 3, y).iszero()
    rec["seed_omega_prime_primary"] = P(wp, 1, y) == y.scale(F(8, 3)) and P(wp, 2, y).iszero() and P(wp, 3, y).iszero()
    Y = G.Y
    rec["dim_Y"] = len(Y)
    rec["Y_torus_weights"] = sorted(list(G.vtorus(u)) for u in Y)
    # closure in weights 2, 1, 0
    one = KSpan([G.vacuum], K)
    rec["closure_3"] = all(G.U2.contains([P(u, 3, v)]) for u in Y for v in Y)
    rec["closure_4"] = all(G.g2span.contains([P(u, 4, v)]) for u in Y for v in Y)
    rec["closure_5"] = all(one.contains([P(u, 5, v)]) if not P(u, 5, v).iszero() else True for u in Y for v in Y)
    # the invariant pairing on Y: (u, v) = vacuum coefficient of u_(5) v; its determinant over F
    import sympy
    s = sympy.sqrt(-11)
    M = sympy.Matrix(7, 7, lambda i, j: sum(sympy.Rational(c.numerator, c.denominator) * t for c, t in
                                            zip(G.A.vacuum(P(Y[i], 5, Y[j])), (1, s))))
    det = sympy.simplify(M.det())
    rec["pairing_det"] = str(det)
    rec["pairing_nondegenerate"] = det != 0
    rec["ok"] = all(rec[k] for k in ("roots_are_G2", "bracket_closed", "chevalley_simple", "omega_g2_virasoro", "level_is_2", "omega_prime_virasoro",
                                      "omega_prime_commutes", "omega_prime_not_affine", "seed_highest_weight",
                                      "seed_affine_primary", "seed_quasi_primary_weight_3", "seed_omega_prime_primary",
                                      "closure_3", "closure_4", "closure_5", "pairing_nondegenerate")) \
        and rec["dim_Y"] == 7 and rec["seed_torus_weight"] == [1, 0] and rec["c_prime"] == "4/3" and rec["c_g2"] == "14/3"
    return rec


def _rational_rows(vectors, keys):
    """Rational matrix (rows = vectors) of rational KVecs in the basis `keys`."""
    import flint
    idx = {k: i for i, k in enumerate(keys)}
    M = flint.fmpq_mat(len(vectors), len(keys))
    for r, v in enumerate(vectors):
        for k, co in v.co.items():
            if co[1]:
                raise ValueError("not a rational vector")
            M[r, idx[k]] = flint.fmpq(co[0], v.den)
    return M


def forced(G, p=2097143):
    """Proposition "forced" (1)-(2), exactly over Q (the span of p1, p2) and modulo a prime ideal (dim Z_3)."""
    import flint
    P, X, K = G.prod, G.currents, G.K
    rec = {}
    # (1) the kernel of the conditions in the block (3; (1,0)) of V_{A6}: the root raising zero modes, x_(1), x_(2) for every
    # current, and the positive modes L'_1, L'_2 of omega' (L'_n v = omega'_(n+1) v)
    keys = [k for k in G.A.keys(3) if G.torus(k) == (1, 0)]
    basis = [KVec(K, {k: (1, 0)}) for k in keys]
    R = G.root_currents()
    ops = [(R[s], 0) for s in SIMPLE] + [(x, m) for x in X for m in (1, 2)] + [(G.omega_prime, 2), (G.omega_prime, 3)]
    rows = []
    for x, m in ops:
        imgs = [P(x, m, b) for b in basis]
        tk = sorted({k for v in imgs for k in v.co})
        if not tk:
            continue
        A = _rational_rows(imgs, tk).transpose()          # conditions x columns
        rows.append(A)
    big = rows[0]
    for A in rows[1:]:
        big = flint.fmpq_mat(big.nrows() + A.nrows(), big.ncols(), [big[i, j] for i in range(big.nrows()) for j in range(big.ncols())] +
                             [A[i, j] for i in range(A.nrows()) for j in range(A.ncols())])
    rk = big.rank()
    rec["block_3_10_size"] = len(keys)
    rec["kernel_dim"] = len(keys) - rk
    p1, p2 = G.p
    pm = _rational_rows([p1, p2], keys)
    rec["p_in_kernel"] = all(x == 0 for x in (big * pm.transpose()).entries())
    rec["p_independent"] = pm.rank() == 2
    # (2) the quadric: Y(a, b) = orbit(a p1 + b p2); u_(3) u' = a^2 T11 + ab (T12 + T21) + b^2 T22 with T_ij from the orbits of p_i
    o1, o2 = G.orbit(p1), G.orbit(p2)
    rec["orbit_dims"] = [len(o1), len(o2)]
    # the orbits are matched by applying the same lowering words: recompute them along one fixed path
    path = _orbit_path(G, p1)
    Y1, Y2 = _along(G, p1, path), _along(G, p2, path)
    U2 = G.U2
    quad = []                                        # residual vectors (a^2, ab, b^2) for all pairs
    for i in range(7):
        for j in range(7):
            t11, t22 = P(Y1[i], 3, Y1[j]), P(Y2[i], 3, Y2[j])
            t12 = P(Y1[i], 3, Y2[j]) + P(Y2[i], 3, Y1[j])
            quad.append((t11, t12, t22))
    # residuals modulo U2: solve on pivot columns, check exactly; here only the ratios matter: the coefficients of the quadric
    coeffs = _quadric(U2, quad, K)
    rec["quadric"] = [str(c) for c in coeffs] if coeffs else None
    rec["quadric_expected"] = ["1", "-885/2174", "1863/17392"]
    rec["quadric_ok"] = coeffs is not None and [str(c) for c in coeffs] == rec["quadric_expected"]
    # the root: a/b = (885 + 336 sqrt(-11))/4348 is a root of the quadric
    a = G.ab
    Kf = G.K
    a2 = Kf.mul(a, a)
    val = Kf.add(Kf.add(a2, Kf.scale(a, F(-885, 2174))), (F(1863, 17392), F(0)))
    rec["line_is_root"] = all(x == 0 for x in val)
    # dim Z_3 modulo one prime ideal (a lower bound; the paper's 512 = 519 - 7)
    rec["Z3_rank_mod_p"] = _z3_rank(G, p)
    rec["ok"] = rec["kernel_dim"] == 2 and rec["p_in_kernel"] and rec["p_independent"] and rec["quadric_ok"] and rec["line_is_root"] \
        and rec["orbit_dims"] == [7, 7] and rec["Z3_rank_mod_p"] == 512
    return rec


def _orbit_path(G, v):
    """A list of (parent index, current index) generating the orbit of v (the first vector of each new direction)."""
    vecs, path = [v], [None]
    span = KSpan([v], G.K)
    i = 0
    while i < len(vecs):
        for j, x in enumerate(G.currents):
            w = G.prod(x, 0, vecs[i])
            if w.iszero() or span.contains([w]):
                continue
            vecs.append(w)
            path.append((i, j))
            span = KSpan(vecs, G.K)
        i += 1
    return path


def _along(G, v, path):
    out = [v]
    for step in path[1:]:
        i, j = step
        out.append(G.prod(G.currents[j], 0, out[i]))
    return out


def _quadric(U2, quad, K):
    """The common ratio (1 : beta : gamma) of the residuals of a^2 T11 + ab T12 + b^2 T22 modulo U2 over all pairs: the residual of a
    vector t is t - (its projection on U2 along the non-pivot coordinates); returns (1, beta, gamma) or None."""
    res = []
    for t11, t12, t22 in quad:
        r = [_residual(U2, t) for t in (t11, t12, t22)]
        res.append(r)
    # every non-zero coordinate of (r11, r12, r22) must be proportional to (1, beta, gamma)
    ratio = None
    for r11, r12, r22 in res:
        keys = set(r11) | set(r12) | set(r22)
        for k in keys:
            c = (r11.get(k, F(0)), r12.get(k, F(0)), r22.get(k, F(0)))
            if c == (0, 0, 0):
                continue
            if c[0] == 0:
                return None
            cand = (F(1), c[1] / c[0], c[2] / c[0])
            if ratio is None:
                ratio = cand
            elif ratio != cand:
                return None
    return ratio


def _residual(span, t):
    """t minus its projection on the span along the non-pivot coordinates (a linear map, zero exactly on the span), for rational
    t: {key: rational}."""
    import flint
    if t.iszero():
        return {}
    m, D = span.m, span.D
    P1, P2 = span._mats([t], span.piv)
    rhs = flint.fmpq_mat(1, 2 * m, [P1[0, j] for j in range(m)] + [P2[0, j] for j in range(m)])
    X = rhs * span.big_inv
    proj = None
    for i, b in enumerate(span.vectors):
        xi = (F(int(X[0, i].p), int(X[0, i].q)), F(int(X[0, m + i].p), int(X[0, m + i].q)))
        if any(xi):
            term = b.scale(xi)
            proj = term if proj is None else proj + term
    r = t if proj is None else t - proj
    out = {}
    for k, co in r.co.items():
        if co[1]:
            raise ValueError("irrational residual")
        out[k] = F(co[0], r.den)
    return out


def _z3_rank(G, p):
    """The rank modulo one prime ideal of the weight-three vectors generated by g2 and omega' (raising words on the vacuum)."""
    P, X = G.prod, G.currents
    wp = G.omega_prime
    W1 = list(X)
    W2 = [P(x, -1, y) for x in X for y in W1] + [P(x, -2, G.vacuum) for x in X] + [wp]
    W3 = [P(x, -1, v) for x in X for v in W2] + [P(x, -2, y) for x in X for y in W1] + [P(x, -3, G.vacuum) for x in X]
    W3 += [P(wp, 0, wp)] + [P(wp, -1, y) for y in W1] + [P(wp, 0, y) for y in W1]
    keys = sorted({k for v in W3 for k in v.co})
    idx = {k: i for i, k in enumerate(keys)}
    import numpy as np
    M = np.zeros((len(W3), len(keys)), dtype=np.uint64)
    for r, v in enumerate(W3):
        inv = pow(v.den, -1, p)
        for k, co in v.co.items():
            M[r, idx[k]] = (co[0] % p) * inv % p
    return modp.rank(M, p)


def unitarity(G):
    """J = Theta o conj preserves g2, omega', Y; Theta maps Y to the seven-plet of the other root (exactly over F)."""
    K = G.K
    rec = {}
    rec["J_g2"] = all(G.g2span.contains([G.J(x)]) for x in G.currents)
    rec["theta_cartan_minus_one"] = all(G.theta(x) == x.scale(-1) for x in G.currents[:2])
    rec["J_omega_prime"] = G.J(G.omega_prime) == G.omega_prime
    Ysp = KSpan(G.Y, K)
    rec["J_Y"] = all(Ysp.contains([G.J(u)]) for u in G.Y)
    other = KSpan(G.orbit(G.seed_of((G.ab[0], -G.ab[1]))), K)
    rec["theta_exchanges_lines"] = all(other.contains([G.theta(u)]) for u in G.Y) and not Ysp.contains([G.theta(G.seed)])
    rec["ok"] = all(rec.values())
    return rec


def _nullspace(M):
    """(an integral matrix whose first `nullity` columns span the right kernel of the rational matrix M, nullity)."""
    N, _ = M.numer_denom()
    return N.nullspace()


def recoupling():
    """Psi_rc on 7 (x) k, k = the 14-isotypic part of Lambda^2 7, for g2 in its 7-dimensional representation (the derivations of the
    octonions: the stabilizer in so7 of the associative 3-form), exactly over Q: its scalars on the components 7, 27, 64 of
    7 (x) k = 7 (x) 14, Psi_rc(y (x) kappa) = sum_ab kappa_ab e_b (x) pi(e_a (x) y), pi the projection of 7 (x) 7 onto k."""
    import flint
    n = 7
    trip = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]
    phi = {}
    for (a, b, c) in trip:
        a, b, c = a - 1, b - 1, c - 1
        for (x, y, z), s in [((a, b, c), 1), ((b, c, a), 1), ((c, a, b), 1), ((b, a, c), -1), ((a, c, b), -1), ((c, b, a), -1)]:
            phi[(x, y, z)] = s
    so = []
    for i in range(n):
        for j in range(i + 1, n):
            M = [[0] * n for _ in range(n)]
            M[i][j], M[j][i] = 1, -1
            so.append(M)
    trips = list(itertools.combinations(range(n), 3))

    def act(Xm):
        out = []
        for (p_, q, r) in trips:
            v = 0
            for s in range(n):
                v += Xm[s][p_] * phi.get((s, q, r), 0) + Xm[s][q] * phi.get((p_, s, r), 0) + Xm[s][r] * phi.get((p_, q, s), 0)
            out.append(v)
        return out
    acts = [act(Xm) for Xm in so]
    A = flint.fmpq_mat(len(trips), len(so), [acts[k][t] for t in range(len(trips)) for k in range(len(so))])
    Nsp, nul = _nullspace(A)
    g2 = []
    for c in range(nul):
        M = flint.fmpq_mat(n, n)
        for k in range(len(so)):
            co = Nsp[k, c]
            if co != 0:
                for i in range(n):
                    for j in range(n):
                        if so[k][i][j]:
                            M[i, j] += co * so[k][i][j]
        g2.append(M)
    if len(g2) != 14:
        raise ArithmeticError("the stabilizer of the 3-form is not 14-dimensional")

    def eye(d):
        return flint.fmpq_mat(d, d, [int(i == j) for i in range(d) for j in range(d)])

    def tr(Mm):
        return sum((Mm[i, i] for i in range(Mm.nrows())), flint.fmpq(0))

    def kron(Am, Bm):
        ra, ca, rb, cb = Am.nrows(), Am.ncols(), Bm.nrows(), Bm.ncols()
        Mo = flint.fmpq_mat(ra * rb, ca * cb)
        for i in range(ra):
            for j in range(ca):
                if Am[i, j] != 0:
                    for k in range(rb):
                        for l_ in range(cb):
                            if Bm[k, l_] != 0:
                                Mo[i * rb + k, j * cb + l_] = Am[i, j] * Bm[k, l_]
        return Mo
    Bi = flint.fmpq_mat(14, 14, [tr(g2[a] * g2[b]) for a in range(14) for b in range(14)]).inv()
    dual = [sum((g2[b] * Bi[a, b] for b in range(14) if Bi[a, b] != 0), flint.fmpq_mat(n, n)) for a in range(14)]
    I7, I49 = eye(n), eye(n * n)
    rho2 = [kron(X, I7) + kron(I7, X) for X in g2]
    rho2d = [kron(X, I7) + kron(I7, X) for X in dual]
    C2 = sum((rho2[a] * rho2d[a] for a in range(14)), flint.fmpq_mat(49, 49))
    c7 = sum((g2[a] * dual[a] for a in range(14)), flint.fmpq_mat(n, n))[0, 0]
    cadj = 2 * c7
    P14 = I49
    for e in (flint.fmpq(0), c7, c7 * flint.fmpq(7, 3)):          # the other eigenvalues of C2 on 7 x 7 = 1 + 7 + 14 + 27
        P14 = P14 * (C2 - I49 * e) * (1 / (cadj - e))
    if not (P14 * P14 == P14 and P14.rank() == 14):
        raise ArithmeticError("the 14-isotypic projection")
    # a basis of k (columns of Kmat, 49 x 14) and a left inverse
    R_, rk = P14.transpose().rref()
    Kmat = flint.fmpq_mat(49, 14, [R_[j, i] for i in range(49) for j in range(14)])
    Linv = (Kmat.transpose() * Kmat).inv() * Kmat.transpose()
    rhok = [Linv * r * Kmat for r in rho2]
    rhokd = [Linv * r * Kmat for r in rho2d]
    I14 = eye(14)
    Ck = sum((rhok[a] * rhokd[a] for a in range(14)), flint.fmpq_mat(14, 14))
    C7 = sum((g2[a] * dual[a] for a in range(14)), flint.fmpq_mat(n, n))
    C = kron(C7, I14) + kron(I7, Ck) + sum((kron(g2[a], rhokd[a]) for a in range(14)), flint.fmpq_mat(98, 98)) * 2
    # Psi on 7 (x) k, basis y (x) Kmat[:, j], index y * 14 + j
    LP = Linv * P14                                  # 14 x 49: the k-coordinates of pi(e_a (x) e_y)
    Psi = flint.fmpq_mat(98, 98)
    for y in range(n):
        for j in range(14):
            for a in range(n):
                for b in range(n):
                    kab = Kmat[a * 7 + b, j]
                    if kab == 0:
                        continue
                    for i in range(14):
                        v = LP[i, a * 7 + y]
                        if v != 0:
                            Psi[b * 14 + i, y * 14 + j] += kab * v
    res, mult = {}, {}
    I98 = eye(98)
    for name, lam in (("7", c7), ("27", c7 * flint.fmpq(7, 3)), ("64", c7 * flint.fmpq(7, 2))):
        Nl, nn = _nullspace(C - I98 * lam)
        mult[name] = int(nn)
        vals = set()
        for c in range(nn):
            v = flint.fmpq_mat(98, 1, [Nl[i, c] for i in range(98)])
            w = Psi * v
            i0 = next(i for i in range(98) if v[i, 0] != 0)
            psi = w[i0, 0] / v[i0, 0]
            vals.add(str(psi) if w == v * psi else "not an eigenvector")
        res[name] = vals.pop() if len(vals) == 1 else sorted(vals)
    return {"psi": res, "dims": mult, "ok": res == {"7": "0", "27": "-2/3", "64": "1/2"} and mult == {"7": 7, "27": 27, "64": 64}}


# ------------------------------------------------------------------------------------------------ the Virasoro vacuum module
def _partitions(N, minpart=2):
    out = []

    def rec(rem, mx, acc):
        if rem == 0:
            out.append(tuple(acc))
            return
        for k in range(min(rem, mx), minpart - 1, -1):
            rec(rem - k, k, acc + [k])
    rec(N, N, [])
    return out


class VirVacuum:
    """The vacuum Verma module of the Virasoro algebra modulo L_{-1} 1, exactly: states L_{-n_1} ... L_{-n_r} 1 (n_1 >= ... >= n_r
    >= 2) as dicts {partition: Fraction}; apply(n, state) = L_n state."""

    def __init__(self, c):
        self.c = F(c)

    def apply(self, n, state):
        out = {}
        for part, co in state.items():
            for k, v in self._apply_mono(n, part).items():
                out[k] = out.get(k, F(0)) + co * v
        return {k: v for k, v in out.items() if v}

    @functools.lru_cache(maxsize=None)
    def _apply_mono(self, n, part):
        """L_n L_{-part[0]} L_{-part[1]} ... 1, normal ordered."""
        if not part:
            return {} if n >= -1 else {(-n,): F(1)}
        m = part[0]
        rest = part[1:]
        if n <= -m:                                   # already ordered: L_n L_{-m} ... with -n >= m
            return {(-n,) + part: F(1)}
        out = {}
        # L_n L_{-m} R = L_{-m} L_n R + [L_n, L_{-m}] R
        inner = self._apply_mono(n, rest)
        for k, v in inner.items():
            for k2, v2 in self._apply_mono(-m, k).items():
                out[k2] = out.get(k2, F(0)) + v * v2
        comm = (n + m) * 1                            # [L_n, L_{-m}] = (n + m) L_{n-m} + c/12 (n^3 - n) delta_{n,m}
        if n - m != 0:
            for k, v in self._apply_mono(n - m, rest).items():
                out[k] = out.get(k, F(0)) + comm * v
        else:
            # L_0 R = (weight of R) R
            wt = sum(rest)
            out[rest] = out.get(rest, F(0)) + comm * wt
        if n == m:
            out[rest] = out.get(rest, F(0)) + self.c / 12 * (n ** 3 - n)
        return {k: v for k, v in out.items() if v}

    def gram(self, N):
        parts = _partitions(N)
        G = []
        for a in parts:
            row = []
            for b in parts:
                st = {b: F(1)}
                for k in a:                         # <L_{-a} 1, L_{-b} 1> = <1, L_{a_r} ... L_{a_1} L_{-b} 1>
                    st = self.apply(k, st)
                row.append(st.get((), F(0)))
            G.append(row)
        return parts, G


def ward(c, h, N):
    """The component in level N of the vacuum module of phi_(2h-1-N) phi, for a Virasoro primary phi of weight h, in units of
    (phi, phi) (the vacuum coefficient of phi_(2h-1) phi): {partition: coefficient}."""
    import flint
    c, h = F(c), F(h)
    V = VirVacuum(c)
    parts, Gm = V.gram(N)
    m0 = 2 * h - 1 - N
    gamma = []
    for a in parts:
        # <L_{-a} 1, phi_(m0) phi> = <1, L_{a_r} ... L_{a_1} phi_(m0) phi>; L_j phi_(m) phi = ((j + 1) h - (m + j + 1)) phi_(m+j) phi
        coef, m = F(1), m0
        for j in a:
            coef *= (j + 1) * h - (m + j + 1)
            m += j
        gamma.append(coef if m == 2 * h - 1 else F(0))
    n = len(parts)
    Gq = flint.fmpq_mat(n, n, [flint.fmpq(x.numerator, x.denominator) for row in Gm for x in row])
    gq = flint.fmpq_mat(n, 1, [flint.fmpq(x.numerator, x.denominator) for x in gamma])
    x = Gq.solve(gq)
    return {parts[i]: F(int(x[i, 0].p), int(x[i, 0].q)) for i in range(n)}


def ward_record():
    c, h = F(4, 3), F(8, 3)
    w2, w4, w6 = ward(c, h, 2), ward(c, h, 4), ward(c, h, 6)
    # level 4: the quasi-primary Upsilon = L_{-2}^2 1 - 3/5 L_{-4} 1 has coefficient w4[(2,2)]; the L_{-4} part is L_{-1}^2 of omega'
    return {"c": "4/3", "h": "8/3", "level2_omega": str(w2[(2,)]), "level4_L2L2": str(w4[(2, 2)]), "level6_L2L2L2": str(w6[(2, 2, 2)]),
            "level6": {"-".join(map(str, k)): str(v) for k, v in w6.items()},
            "ok": w2[(2,)] == F(4) and w4[(2, 2)] == F(2) and w6[(2, 2, 2)] == F(55, 87)}
