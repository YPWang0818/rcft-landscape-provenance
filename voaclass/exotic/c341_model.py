"""
No. 341: the free-field model of the vertex superalgebra B' = <omega_B, G'> (c = 17/10), exactly over Q (the Python engine; the C
engines of c-src/ffva are checked against it, tests/test_exotic_341.py).

One boson J~ with [a~_m, a~_n] = KAPPA m delta_{m+n}, KAPPA = -1/15 (the boson J = sqrt(-15) J~ of the paper rescaled so that every
structure constant is rational), and one Neveu-Schwarz fermion psi; T = (1/(2 KAPPA)) :J~J~: - 1/2 dJ~ + 1/2 :dpsi psi:, c = 17/10.
G' is the primary of weight 5/2 (normalized: coefficient 1 on psi_{-5/2}|0>), W = G'_(0)G' + a d^2T + b :TT: (primary of weight 4),
Q = y_1 + alpha d^2 y_3 + gamma d^4 y_5 (y_m = W_(m)W; quasi-primary of weight 6).

Vectors are dicts {state: scalar}; a state is (bos, fer): bos a non-increasing tuple of positive integers n (a~_{-n}), fer an
increasing tuple of positive odd integers 2r (psi_{-r}), the state a~_{-n1} ... psi_{-r1} psi_{-r2} ... |0> with r1 < r2 < ...
A field is an object with .h2 (doubled weight), .odd and .mode(n, v) (the mode v_(n), z^{-n-1}).

    M = Model(Ring(None))                       exact over Q (Ring(p): modulo p)
    invariants(M)                               I_1, ..., I_5 of Lemma ex341-B0 and the universal coefficients of its proof
    top_eigenvalues(M)                          o(T), o(W), o(Q) on the top of the Fock module of weight x: polynomials in x
"""
from fractions import Fraction
from math import comb, factorial

import flint

KAPPA = Fraction(-1, 15)


class Ring:
    def __init__(self, p=None):
        self.p = p
        if p is None:
            self.c = lambda q: flint.fmpq(Fraction(q).numerator, Fraction(q).denominator)
        else:
            self.c = lambda q: flint.nmod(Fraction(q).numerator, p) / flint.nmod(Fraction(q).denominator, p)
        self.zero = self.c(0)
        self.one = self.c(1)


def wt2(state):
    bos, fer = state
    return 2 * sum(bos) + sum(fer)


def add_into(out, v, s):
    """out += s * v."""
    for k, x in v.items():
        y = out.get(k)
        y = x * s if y is None else y + x * s
        if y == 0:
            out.pop(k, None)
        else:
            out[k] = y


def lincomb(terms):
    out = {}
    for s, v in terms:
        add_into(out, v, s)
    return out


class Engine:
    def __init__(self, ring):
        self.R = ring
        self.kappa = ring.c(KAPPA)

    # ---- free modes on vectors
    def a(self, m, v):
        """a~_m on v."""
        out = {}
        if m == 0:
            return out
        if m < 0:
            for (bos, fer), x in v.items():
                nb = tuple(sorted(bos + (-m,), reverse=True))
                y = out.get((nb, fer))
                out[(nb, fer)] = x if y is None else y + x
            return {k: x for k, x in out.items() if x != 0}
        km = self.kappa * self.R.c(m)
        for (bos, fer), x in v.items():
            c = bos.count(m)
            if c:
                lst = list(bos)
                lst.remove(m)
                key = (tuple(lst), fer)
                y = x * km * self.R.c(c)
                z = out.get(key)
                out[key] = y if z is None else z + y
        return {k: x for k, x in out.items() if x != 0}

    def psi(self, r2, v):
        """psi_{r} on v, r = r2 / 2 (r2 odd)."""
        out = {}
        if r2 < 0:
            s = -r2
            for (bos, fer), x in v.items():
                if s in fer:
                    continue
                i = sum(1 for t in fer if t < s)
                nf = fer[:i] + (s,) + fer[i:]
                y = -x if i % 2 else x
                z = out.get((bos, nf))
                out[(bos, nf)] = y if z is None else z + y
        else:
            for (bos, fer), x in v.items():
                if r2 not in fer:
                    continue
                i = fer.index(r2)
                nf = fer[:i] + fer[i + 1:]
                y = -x if i % 2 else x
                z = out.get((bos, nf))
                out[(bos, nf)] = y if z is None else z + y
        return {k: x for k, x in out.items() if x != 0}


class Field:
    def __init__(self, h2, odd, fn):
        self.h2, self.odd, self.fn = h2, odd, fn

    def mode(self, n, v):
        if not v:
            return {}
        return self.fn(n, v)


def vweight2(v):
    """the doubled weight of a homogeneous vector (None for the empty vector)."""
    for k in v:
        return wt2(k)
    return None


class Model:
    def __init__(self, ring, verbose=False):
        self.R = R = ring
        self.E = E = Engine(ring)
        self.J = Field(2, False, lambda n, v: E.a(n, v))
        self.Ps = Field(1, True, lambda n, v: E.psi(2 * n + 1, v))        # psi_(n) = psi_{n + 1/2}
        h = R.c(Fraction(1, 2))
        self.T = self.lin([(R.c(1 / (2 * KAPPA)), self.nop(self.J, self.J)), (R.c(Fraction(-1, 2)), self.deriv(self.J)),
                           (h, self.nop(self.deriv(self.Ps), self.Ps))])
        self.vac = {((), ()): R.one}
        self.verbose = verbose
        self._structure()

    # ---- field constructions
    def deriv(self, A, k=1):
        """(d^k A)_(n) = (-1)^k n (n-1) ... (n-k+1) A_(n-k)."""
        R = self.R

        def fn(n, v):
            c = 1
            for i in range(k):
                c *= -(n - i)
            if c == 0:
                return {}
            out = A.mode(n - k, v)
            return {kk: x * R.c(c) for kk, x in out.items()}
        return Field(A.h2 + 2 * k, A.odd, fn)

    def lin(self, terms):
        R = self

        def fn(n, v):
            return lincomb([(s, A.mode(n, v)) for s, A in terms])
        return Field(terms[0][1].h2, terms[0][1].odd, fn)

    def nop(self, A, B):
        """:AB:_(n) = sum_{j <= -1} A_(j) B_(n-j-1) + (-1)^{|A||B|} sum_{j >= 0} B_(n-j-1) A_(j), truncated by weights."""
        sign = -1 if (A.odd and B.odd) else 1
        R = self.R

        def fn(n, v):
            w2 = vweight2(v)
            out = {}
            # B_(k) on v: weight w2 + B.h2 - 2(k+1) >= 0  ->  k <= (w2 + B.h2) / 2 - 1
            kmax = (w2 + B.h2) // 2 - 1
            jmin = n - kmax - 1
            for j in range(jmin, 0):
                x = B.mode(n - j - 1, v)
                if x:
                    add_into(out, A.mode(j, x), R.one)
            jmax = (w2 + A.h2) // 2 - 1
            for j in range(0, jmax + 1):
                x = A.mode(j, v)
                if x:
                    add_into(out, B.mode(n - j - 1, x), R.c(sign))
            return out
        return Field(A.h2 + B.h2, A.odd != B.odd, fn)

    def iterate(self, A, m, B):
        """(A_(m)B)_(n) for m >= 0: sum_j (-1)^j C(m,j) [A_(m-j) B_(n+j) - (-1)^{m + |A||B|} B_(m+n-j) A_(j)]."""
        R = self.R
        s2 = (-1) ** m * (-1 if (A.odd and B.odd) else 1)

        def fn(n, v):
            out = {}
            for j in range(m + 1):
                cf = (-1) ** j * comb(m, j)
                add_into(out, A.mode(m - j, B.mode(n + j, v)), R.c(cf))
                add_into(out, B.mode(m + n - j, A.mode(j, v)), R.c(-cf * s2))
            return out
        return Field(A.h2 + B.h2 - 2 * (m + 1), A.odd != B.odd, fn)

    def state(self, A):
        """A_(-1)|0>."""
        return A.mode(-1, self.vac)

    def field_of_state(self, st):
        """the vertex operator of a basis state (normal-ordered product of derivatives of J~ and psi)."""
        bos, fer = st
        fields = [self.scaled(self.deriv(self.J, n - 1), Fraction(1, factorial(n - 1))) for n in bos]
        fields += [self.scaled(self.deriv(self.Ps, (r2 - 1) // 2), Fraction(1, factorial((r2 - 1) // 2))) for r2 in fer]
        if not fields:
            return None
        F = fields[-1]
        for X in reversed(fields[:-1]):
            F = self.nop(X, F)
        return F

    def scaled(self, A, q):
        R = self.R
        c = R.c(q)
        return Field(A.h2, A.odd, lambda n, v: {k: x * c for k, x in A.mode(n, v).items()})

    def field_of_vector(self, vec):
        terms = []
        for st, x in vec.items():
            terms.append((x, self.field_of_state(st)))
        return self.lin(terms)

    # ---- basis of a Fock weight space
    @staticmethod
    def states(w2):
        out = []

        def parts(n, mx):
            if n == 0:
                yield ()
                return
            for k in range(min(n, mx), 0, -1):
                for rest in parts(n - k, k):
                    yield (k,) + rest

        def strict_odd(n2, mn):
            if n2 == 0:
                yield ()
                return
            for r in range(mn, n2 + 1, 2):
                for rest in strict_odd(n2 - r, r + 2):
                    yield (r,) + rest
        for f2 in range(0, w2 + 1):
            if (w2 - f2) % 2:
                continue
            for fer in strict_odd(f2, 1):
                for bos in parts((w2 - f2) // 2, (w2 - f2) // 2):
                    out.append((bos, fer))
        return out

    def solve_null(self, rows_fn, w2):
        """the vectors v of the Fock space of doubled weight w2 with rows_fn(v) = 0 (a list of output vectors): exact nullspace."""
        basis = self.states(w2)
        cols = [rows_fn({b: self.R.one}) for b in basis]
        keys = sorted({k for c in cols for out in c for k in out}, key=str)
        idx = {}
        rows = []
        for ci, c in enumerate(cols):
            pass
        nrow = 0
        for c in cols:
            for i, out in enumerate(c):
                for k in out:
                    if (i, k) not in idx:
                        idx[(i, k)] = len(idx)
        M = self._mat(len(idx), len(basis))
        for j, c in enumerate(cols):
            for i, out in enumerate(c):
                for k, x in out.items():
                    M[idx[(i, k)], j] = x
        ns = self._nullspace(M, len(basis))
        return [{basis[j]: v[j] for j in range(len(basis)) if v[j] != 0} for v in ns]

    def _mat(self, r, c):
        if self.R.p is None:
            return flint.fmpq_mat(max(r, 1), c)
        return flint.nmod_mat(max(r, 1), c, self.R.p)

    def _nullspace(self, M, ncols):
        """rows spanning {x : M x = 0} (columns of M = unknowns)."""
        R, rank = M.rref()
        piv, r = [], 0
        for i in range(R.nrows()):
            for j in range(ncols):
                if R[i, j] != 0:
                    piv.append(j)
                    break
        free = [j for j in range(ncols) if j not in piv]
        out = []
        for f in free:
            x = [self.R.zero] * ncols
            x[f] = self.R.one
            for i, pj in enumerate(piv):
                x[pj] = -R[i, f]
            out.append(x)
        return out

    def solve_lin(self, cols, rhs):
        """the coefficients c with sum c_i cols[i] = rhs (vectors), exact; raises if inconsistent."""
        keys = sorted({k for v in cols + [rhs] for k in v}, key=str)
        ix = {k: i for i, k in enumerate(keys)}
        M = self._mat(len(keys), len(cols) + 1)
        for j, v in enumerate(cols):
            for k, x in v.items():
                M[ix[k], j] = x
        for k, x in rhs.items():
            M[ix[k], len(cols)] = x
        Rm, rank = M.rref()
        sol = [self.R.zero] * len(cols)
        for i in range(Rm.nrows()):
            piv = next((j for j in range(len(cols) + 1) if Rm[i, j] != 0), None)
            if piv is None:
                continue
            if piv == len(cols):
                raise ArithmeticError("inconsistent system")
            sol[piv] = Rm[i, len(cols)]
        return sol

    def _structure(self):
        R, T = self.R, self.T
        # G': weight 5/2, killed by T_(2) = L_1 and T_(3) = L_2
        ns = self.solve_null(lambda v: [T.mode(2, v), T.mode(3, v)], 5)
        assert len(ns) == 1, len(ns)
        g = ns[0]
        # normalise: the coefficient of psi_{-5/2} |0> is 1
        k0 = ((), (5,))
        s = g[k0]
        self.g = {k: x / s for k, x in g.items()}
        self.Gp = self.field_of_vector(self.g)
        Gp = self.Gp
        v = Gp.mode(0, self.g)                              # G'_(0) G'
        d2T = {k: x * R.c(2) for k, x in T.mode(-3, self.vac).items()}       # d^2 T = 2 T_(-3)|0>
        TT = self.nop(T, T)
        tt = TT.mode(-1, self.vac)
        L = lambda u: [T.mode(2, u), T.mode(3, u)]          # noqa: E731
        Av, Ad, At = L(v), L(d2T), L(tt)
        cols = [lincomb([(R.one, Ad[0])]) , lincomb([(R.one, At[0])])]
        # solve a Ad + b At = -Av for both rows
        stack = lambda vs, tag: {(tag, k): x for k, x in vs.items()}       # noqa: E731
        c1 = lincomb([(R.one, stack(Ad[0], 1)), (R.one, stack(Ad[1], 2))])
        c2 = lincomb([(R.one, stack(At[0], 1)), (R.one, stack(At[1], 2))])
        rhs = lincomb([(-R.one, stack(Av[0], 1)), (-R.one, stack(Av[1], 2))])
        self.a_, self.b_ = self.solve_lin([c1, c2], rhs)
        self.W = self.lin([(R.one, self.iterate(Gp, 0, Gp)), (self.a_ * R.c(1), self.deriv(T, 2)), (self.b_, TT)])
        self.w = self.state(self.W)
        assert not T.mode(2, self.w) and not T.mode(3, self.w), "W is not primary"
        W = self.W
        y = {m: self.iterate(W, m, W) for m in (1, 3, 5)}
        yv = {m: W.mode(m, self.w) for m in (1, 3, 5, 7)}
        self.NW = yv[7].get(((), ()), R.zero)
        d2y3 = T.mode(0, T.mode(0, yv[3]))                  # L_{-1}^2 y_3
        d4y5 = yv[5]
        for _ in range(4):
            d4y5 = T.mode(0, d4y5)
        # Q quasi-primary (L_1 Q = 0; it is not primary)
        self.al, self.ga = self.solve_lin([T.mode(2, d2y3), T.mode(2, d4y5)], lincomb([(-R.one, T.mode(2, yv[1]))]))
        self.Q = self.lin([(R.one, y[1]), (self.al, self.deriv(y[3], 2)), (self.ga, self.deriv(y[5], 4))])
        self.qv = self.state(self.Q)
        assert not T.mode(2, self.qv), "Q is not quasi-primary"
        self.c = T.mode(3, self.state(T)).get(((), ()), R.zero) * R.c(2)
        self.gens = [(self.T, 2), (self.W, 4), (self.Q, 6)]


# ------------------------------------------------------------------------------------------------ the invariants of Lemma ex341-B0
VAC = ((), ())


def invariants(M=None):
    """The invariants of the model, exactly over Q, and the universal coefficients of the module identities (the proof of
    Lemma ex341-B0, lattice side):

        I_1 = (W, W_(3)W)^2 / (W,W)^3,  I_2 = (Q_p,Q_p) / (W,W)^2,  I_3 = (Q_p, W_(3)Q_p)(W, W_(3)W) / ((W,W)^2 (Q_p,Q_p)),
        I_4 = (W_(3)Q_p, W_(3)Q_p) / ((W,W)(Q_p,Q_p)),  I_5 = (Q_p, Q_p(5) Q_p) / ((W,W)(Q_p,Q_p)),

    Q_p the Virasoro-primary part of W_(1)W (W_(1)W plus a combination of L_{-6}1, L_{-4}L_{-2}1, L_{-3}^2 1, L_{-2}^3 1, L_{-2}W,
    L_{-1}^2 W killed by L_1, L_2).  The form: (A, x) = the vacuum coefficient of A_(2h-1) x (A quasi-primary of weight h).
    Universal coefficients: the expansions of W_(3)Q_p (weight 6) and Q_p(j) Q_p (j = 5..8, weights 6..3) in the Virasoro words on
    1, W and Q_p, normalized by the invariants (ahat: Q_p = W_(1)W + sum ahat_k (N or C/N) word_k; beta: W_(3)Q_p; vhat, what: the
    vacuum and W parts of Q_p(j) Q_p)."""
    M = M or Model(Ring(None))
    R, T, W = M.R, M.T, M.W

    def pair(A, h, x):
        return A.mode(2 * h - 1, x).get(VAC, R.zero)
    w = M.w
    NW = pair(W, 4, w)
    cWWW = pair(W, 4, W.mode(3, w))
    L = lambda n, v: T.mode(n + 1, v)                       # noqa: E731   L_n = T_(n+1)
    one = M.vac
    desc = [L(-6, one), L(-4, L(-2, one)), L(-3, L(-3, one)), L(-2, L(-2, L(-2, one))), L(-2, w), L(-1, L(-1, w))]
    y1 = W.mode(1, w)
    stack = lambda vs, tag: {(tag, k): x for k, x in vs.items()}   # noqa: E731
    cols = [lincomb([(R.one, stack(L(1, d), 1)), (R.one, stack(L(2, d), 2))]) for d in desc]
    rhs = lincomb([(-R.one, stack(L(1, y1), 1)), (-R.one, stack(L(2, y1), 2))])
    c = M.solve_lin(cols, rhs)
    qp = lincomb([(R.one, y1)] + list(zip(c, desc)))
    assert not L(1, qp) and not L(2, qp), "Q_p is not primary"
    dT, d2T = M.deriv(T), M.deriv(T, 2)
    fields = [M.scaled(M.deriv(T, 4), Fraction(1, 24)), M.nop(M.scaled(d2T, Fraction(1, 2)), T), M.nop(dT, dT),
              M.nop(T, M.nop(T, T)), M.nop(T, W), M.deriv(W, 2)]
    Qp = M.lin([(R.one, M.iterate(W, 1, W))] + list(zip(c, fields)))
    assert Qp.mode(-1, one) == qp, "the field of Q_p does not reproduce its state"
    NQ = pair(Qp, 6, qp)
    cQWQ = pair(Qp, 6, W.mode(3, qp))
    n33 = pair(Qp, 6, W.mode(3, W.mode(3, qp)))
    cQQQ = pair(Qp, 6, Qp.mode(5, qp))
    Fr = lambda x: Fraction(str(x))                         # noqa: E731
    out = {"c": Fr(M.c), "a": Fr(M.a_), "b": Fr(M.b_), "alpha": Fr(M.al), "gamma": Fr(M.ga), "W_W_unnormalized": Fr(M.NW),
           "I1": Fr(cWWW ** 2 / NW ** 3), "I2": Fr(NQ / NW ** 2), "I3": Fr(cQWQ * cWWW / (NW ** 2 * NQ)), "I4": Fr(n33 / (NW * NQ)),
           "I5": Fr(cQQQ / (NW * NQ))}
    words = {2: {"L2": L(-2, one)}, 3: {"L3": L(-3, one)}, 4: {"L4": L(-4, one), "L2L2": L(-2, L(-2, one)), "W": w},
             5: {"L5": L(-5, one), "L3L2": L(-3, L(-2, one)), "L1W": L(-1, w)},
             6: {"L6": desc[0], "L4L2": desc[1], "L3L3": desc[2], "L2L2L2": desc[3], "L2W": desc[4], "L1L1W": desc[5], "Qp": qp}}

    def expand(x, wt):
        ks = list(words[wt])
        co = M.solve_lin([words[wt][k] for k in ks], x)
        chk = lincomb(list(zip(co, [words[wt][k] for k in ks])))
        assert {k: v for k, v in chk.items() if v != 0} == {k: v for k, v in x.items() if v != 0}, "expansion does not reproduce"
        return dict(zip(ks, co))
    EW = expand(W.mode(3, qp), 6)
    EQ = {j: expand(Qp.mode(j, qp), 11 - j) for j in (5, 6, 7, 8)}
    k6 = ["L6", "L4L2", "L3L3", "L2L2L2", "L2W", "L1L1W"]
    kappa = NQ / NW
    xi = EW["Qp"]
    uni = {"ahat": {k: Fr(cf / NW if k not in ("L2W", "L1L1W") else cf * NW / cWWW) for k, cf in zip(k6, c)},
           "beta": {k: Fr(EW[k] / kappa) for k in ("L2W", "L1L1W")},
           "vhat": {str(j): {k: Fr(v / NQ) for k, v in EQ[j].items() if k.startswith("L") and "W" not in k} for j in EQ},
           "what": {str(j): {k: Fr(v * NW / (xi * NQ)) for k, v in EQ[j].items() if "W" in k} for j in EQ}}
    out["W3Qp_no_vacuum_words"] = all(EW[k] == 0 for k in ("L6", "L4L2", "L3L3", "L2L2L2"))
    out["universal"] = uni
    out["I_from_expansions"] = {"I2": Fr(kappa / NW), "I3": Fr(xi * cWWW / NW ** 2), "I5": Fr(EQ[5]["Qp"] / NW)}
    return out


def uni_lines(uni):
    """The universal coefficients as the lines "name value" of DATA_DIR/uni.txt (the input of c-src/ffva/l1inv_q)."""
    lines = [f"ahat_{k} {v}" for k, v in uni["ahat"].items()] + [f"beta_{k} {v}" for k, v in uni["beta"].items()]
    for j, d in uni["vhat"].items():
        lines += [f"vhat_{j}_{k} {v}" for k, v in d.items()]
    for j, d in uni["what"].items():
        lines += [f"what_{j}_{k} {v}" for k, v in d.items()]
    return lines


def top_eigenvalues(M=None, xs=None):
    """o(T), o(W), o(Q) on the top |lambda> of the Fock module F_lambda (a~_0 = lambda): the zero mode of a state acts on the top by
    chi_lambda(a~_{-n1} ... a~_{-nk} |0>) = prod (-1)^(n_i - 1) lambda (bosonic monomials; 0 on states with fermions).  With the top
    weight x = -15 lambda^2 / 2 + lambda / 2 (15 lambda^2 = lambda - 2x) the values are polynomials in x (the lambda-part must vanish):
    returned as coefficient lists (constant term first), exactly over Q.  These give the even curve of the Zhu variety."""
    import flint
    M = M or Model(Ring(None))
    # polynomials in lambda over Q[x], reduced modulo 15 lambda^2 - lambda + 2x: represent a + b lambda with a, b in Q[x]
    X = flint.fmpq_poly([0, 1])

    def red_power(k):
        a, b = flint.fmpq_poly([1]), flint.fmpq_poly([0])           # lambda^0
        for _ in range(k):
            # (a + b lam) lam = a lam + b lam^2 = a lam + b (lam - 2x)/15
            a, b = b * (-2 * X) / 15, a + b / 15
        return a, b
    out = {}
    for name, vec in (("T", M.state(M.T)), ("W", M.w), ("Q", M.qv)):
        A, B = flint.fmpq_poly([0]), flint.fmpq_poly([0])
        for (bos, fer), x in vec.items():
            if fer:
                continue
            k = len(bos)
            sign = (-1) ** sum(n - 1 for n in bos)
            a, b = red_power(k)
            q = flint.fmpq(Fraction(str(x)).numerator, Fraction(str(x)).denominator) * sign
            A, B = A + a * q, B + b * q
        if B != 0:
            raise ArithmeticError(f"o({name}) on the top is not a polynomial in x")
        out[name] = [Fraction(int(A[i].p), int(A[i].q)) for i in range(A.degree() + 1)]
    return out


def w_nilpotent_relation(kmax=4, M=None):
    """The smallest k <= kmax with W^k = W_(-1)^(k-1) W in the ideal of R(B_0') generated by omega and Q plus C_2: the span, in the Fock
    space of weight 4k, of C_2(B_0') = {s_(-j) u : s in {T, W, Q}, j >= 2, u in B_0'} and of T_(-1) u, Q_(-1) u (u in B_0'); exact over
    Q.  B_0' is built from the words g_(h-1-m) u (strong generation by T, W, Q).  Returns {k: in the span (bool), ...}."""
    import flint
    M = M or Model(Ring(None))
    gens = [(M.T, 2), (M.W, 4), (M.Q, 6)]
    nmax = 4 * kmax
    basis = {0: [M.vac]}

    def frac(x):
        return Fraction(str(x))

    def rank_of(vecs):
        keys = sorted({k for v in vecs for k in v}, key=str)
        if not keys or not vecs:
            return 0, [], keys
        A = flint.fmpq_mat(len(vecs), len(keys), [flint.fmpq(frac(v.get(k, 0)).numerator, frac(v.get(k, 0)).denominator)
                                                  for v in vecs for k in keys])
        R, rk = A.rref()
        return rk, [{keys[j]: R[i, j] for j in range(len(keys)) if R[i, j] != 0} for i in range(rk)], keys
    for n in range(1, nmax + 1):
        vecs = [g.mode(h - 1 - m, u) for g, h in gens for m in range(h, n + 1) for u in basis.get(n - m, [])]
        vecs = [v for v in vecs if v]
        basis[n] = rank_of(vecs)[1]
    out = {}
    w = M.w
    Wk = w
    for k in range(2, kmax + 1):
        Wk = M.W.mode(-1, Wk)
        n = 4 * k
        span = []
        for g, h in gens:
            for m in range(h + 1, n + 1):                          # s_(h-1-m) with h-1-m <= -2
                span += [g.mode(h - 1 - m, u) for u in basis.get(n - m, [])]
        span += [M.T.mode(-1, u) for u in basis.get(n - 2, [])] + [M.Q.mode(-1, u) for u in basis.get(n - 6, [])]
        span = [v for v in span if v]
        r0 = rank_of(span)[0]
        r1 = rank_of(span + [Wk])[0]
        out[k] = r1 == r0
        if out[k]:
            break
    return out
