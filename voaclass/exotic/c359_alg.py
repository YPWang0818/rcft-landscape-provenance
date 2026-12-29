"""
No. 359 (Part III, Section "No. 359"): the ambient algebra H = V_{E8} (x) V_{E8} = V_{E8 + E8}, the algebra
W = <so(9), J_1, 9 (x) e^{+-beta/2}, Psi_+, Psi_-> over K = Q(sqrt2, sqrt7, sqrt-3), exactly, and the lattices of the commutant
P = Com(W, H).  Data: data/exotic/359/construction.json (the lattice basis, beta, beta_2, Psi_+-, omega_W, the bases of Gamma_P,
Gamma_7, Gamma_4, the base vectors of P of weight 2) and data/exotic/359/tops3.json.gz (the 38 of weight 3).

The lattice has rank 16: the sectors of voaclass.exotic.sector enumerate every lattice vector up to a norm, which is far too many
here (about 8 million of norm 8).  MSpace computes products a_(m) b with a target that holds exactly the states with the momenta
beta_a + beta_b that occur (every oscillator monomial of the right level): nothing else is ever enumerated.

    con = load()                             the construction data (cached)
    M = MSpace(G, modulus=0)                 M.prod(x, m, y) exactly (KVec), M.table(a_keys, m, b_keys) -> target keys + triples
    gens = generators(con)                   the 41 generators of W as KVecs of V_{E8+E8}: a basis of so(9) (24 long, 8 short root
                                             vectors, 4 Cartan), J_1 = beta(-1)1, the highest-weight vectors e^{e_1 +- (e_6 + alpha)}
                                             of 9 (x) e^{+-beta/2}, Psi_+, Psi_-
    st_lattice, st_construction              the light stages of the lattice facts and of the exact construction
"""
import functools
import gzip
import itertools
import json
import math
import os
from fractions import Fraction as F

import numpy as np

from . import lvoa, stage
from .exact import KVec, format_key, parse_key
from .field import Field
from .sector import lattice_vectors, oscillator_monomials

DATA = os.path.join(stage.ROOT, "data", "exotic", "359")
FIELD = Field(2, 7, -3)


@functools.lru_cache(maxsize=1)
def load():
    return json.load(open(os.path.join(DATA, "construction.json")))


@functools.lru_cache(maxsize=1)
def load_tops3():
    with gzip.open(os.path.join(DATA, "tops3.json.gz"), "rt") as f:
        return json.load(f)


def kvec(d, pad=0):
    """A KVec from {key string: [8 fraction strings]}; pad: zeros appended to beta (D4 + E8 -> E8 + E8)."""
    out = {}
    for k, v in d.items():
        b, o = parse_key(k)
        out[(tuple(b) + (0,) * pad, o)] = v
    return KVec.from_fractions(FIELD, out)


def one():
    return (1,) + (0,) * (FIELD.n - 1)


def rat_vec(d):
    """A KVec with rational coefficients from {key: Fraction}."""
    return KVec.from_fractions(FIELD, {k: (F(v),) + (F(0),) * (FIELD.n - 1) for k, v in d.items() if v})


# ------------------------------------------------------------------------------------------------ products with restricted targets
class MSpace:
    def __init__(self, G, maxosc=12, modulus=0):
        self.G = [[int(x) for x in row] for row in G]
        self.r = len(self.G)
        self.Gn = np.array(self.G, dtype=np.int64)
        self.K = lvoa.Kernel(self.G, maxosc=maxosc, modulus=modulus)
        self._mono = {}

    def norm(self, beta):
        b = np.array(beta, dtype=np.int64)
        return int(b @ self.Gn @ b)

    def weight(self, key):
        return F(self.norm(key[0]), 2) + sum(m for m, _ in key[1])

    def monomials(self, level):
        if level not in self._mono:
            self._mono[level] = oscillator_monomials(level, self.r) if level > 0 else [()]
        return self._mono[level]

    def keys(self, momenta, n):
        """Every state of weight n whose momentum is in `momenta`."""
        out = []
        for mu in sorted(set(momenta)):
            lev = F(n) - F(self.norm(mu), 2)
            if lev < 0 or lev.denominator != 1:
                continue
            out.extend((tuple(mu), o) for o in self.monomials(int(lev)))
        return out

    def table(self, a_keys, m, b_keys):
        """a_(m) b for every pair of basis states: (target keys, rows, cols, a_index, num, den)."""
        if not a_keys or not b_keys:
            return [], None
        wa = {self.weight(k) for k in a_keys}
        wb = {self.weight(k) for k in b_keys}
        if len(wa) != 1 or len(wb) != 1:
            raise ValueError("the states of a table must have one weight")
        n = wa.pop() + wb.pop() - m - 1
        if n < 0:
            return [], None
        mom = {tuple(int(x) + int(y) for x, y in zip(a, b)) for a in set(k[0] for k in a_keys) for b in set(k[0] for k in b_keys)}
        tkeys = self.keys(mom, int(n))
        if not tkeys:
            return [], None
        tg = self.K.target(tkeys)
        enc = self.K.encode(b_keys)
        R, C, A, NU, DE = [], [], [], [], []
        for ai, a in enumerate(a_keys):
            rows, cols, num, den = tg.block(a, m, enc)
            if len(rows):
                R.append(rows.astype(np.int64))
                C.append(cols.astype(np.int64))
                A.append(np.full(len(rows), ai, dtype=np.int64))
                NU.append(num)
                DE.append(den)
        if not R:
            return tkeys, None
        return tkeys, (np.concatenate(R), np.concatenate(C), np.concatenate(A), np.concatenate(NU), np.concatenate(DE))

    def prod(self, x, m, y):
        """x_(m) y exactly (KVecs over FIELD)."""
        Kf = x.K
        if x.iszero() or y.iszero():
            return KVec(Kf, {})
        ak, bk = list(x.co), list(y.co)
        tkeys, T = self.table(ak, m, bk)
        if T is None:
            return KVec(Kf, {})
        rows, cols, aidx, num, den = T
        D = int(np.lcm.reduce(den.astype(np.int64)))
        w = num.astype(object) * (D // den.astype(object))
        X = np.array([x.co[k] for k in ak], dtype=object)
        Y = np.array([y.co[k] for k in bk], dtype=object)
        nk = Kf.n
        acc = [np.zeros(len(tkeys), dtype=object) for _ in range(nk)]
        xa, yb = X[aidx], Y[cols]
        for S_ in range(nk):
            if not any(xa[:, S_]):
                continue
            for T_ in range(nk):
                contrib = w * xa[:, S_] * yb[:, T_] * Kf._c[S_][T_]
                np.add.at(acc[S_ ^ T_], rows, contrib)
        nz = np.nonzero(np.any(np.array([a != 0 for a in acc]), axis=0))[0]
        co = {tkeys[i]: tuple(int(acc[s][i]) for s in range(nk)) for i in nz}
        return KVec(Kf, co, D * x.den * y.den)

    def vacuum(self, x):
        k0 = ((0,) * self.r, ())
        if x.iszero():
            return FIELD.zero()
        if set(x.co) != {k0}:
            raise ValueError("not a multiple of the vacuum")
        return x.coeff(k0)


# ------------------------------------------------------------------------------------------------ lattices
def gram16(con=None):
    return (con or load())["gram_E8E8"]


def gram12(con=None):
    return [row[:12] for row in gram16(con)[:12]]


def basis16(con=None):
    return [[F(x) for x in row] for row in (con or load())["E8E8_basis_orthonormal"]]


def to_lattice(o, con=None):
    """Orthonormal coordinates (16 rationals) -> coordinates in the lattice basis (rationals)."""
    import flint
    B = basis16(con)
    Bm = flint.fmpq_mat(16, 16, [flint.fmpq(x.numerator, x.denominator) for row in B for x in row])
    v = flint.fmpq_mat(1, 16, [flint.fmpq(F(x).numerator, F(x).denominator) for x in o]) * Bm.inv()
    return [F(int(v[0, j].p), int(v[0, j].q)) for j in range(16)]


def orth(*pairs):
    """sum s e_i in the orthonormal coordinates (e_1..e_8 the first E8 = D8+, e_9..e_16 the second)."""
    v = [F(0)] * 16
    for i, s in pairs:
        v[i - 1] += F(s)
    return v


def alpha_orth():
    return [F(0)] * 8 + [F(1, 2), F(-1, 2), F(-1, 2), F(-1, 2), F(-1, 2), F(-1, 2), F(-1, 2), F(1, 2)]


def exp_key(o, con=None):
    lat = to_lattice(o, con)
    if any(x.denominator != 1 for x in lat):
        raise ValueError("not a lattice vector")
    return (tuple(int(x) for x in lat), ())


def cartan(o, con=None):
    """o(-1) 1 as {key: Fraction} for a vector o in orthonormal coordinates."""
    z = (0,) * 16
    return {(z, ((1, i),)): c for i, c in enumerate(to_lattice(o, con)) if c}


def pad16(v):
    return [int(x) for x in v] + [0] * (16 - len(v))


# ------------------------------------------------------------------------------------------------ the generators of W
@functools.lru_cache(maxsize=1)
def generators():
    """[(label, weight, KVec)] of the 41 generators of W in V_{E8 + E8}, and the so(7) used to fix the short root vectors."""
    con = load()
    M = MSpace(gram16(con))
    so7 = []
    for a in (6, 7, 8):
        for s in (1, -1):
            so7.append(rat_vec({exp_key(orth((a, s), (5, 1))): 1, exp_key(orth((a, s), (5, -1))): 1}))
    for i_, a in enumerate((6, 7, 8)):
        for b in (6, 7, 8)[i_ + 1:]:
            for s in (1, -1):
                for t in (1, -1):
                    so7.append(rat_vec({exp_key(orth((a, s), (b, t))): 1}))
    out = []
    for i in range(1, 5):
        for j in range(i + 1, 5):
            for s in (1, -1):
                for t in (1, -1):
                    out.append((f"so9_long_{i}{j}_{s}{t}", 1, rat_vec({exp_key(orth((i, s), (j, t))): 1})))
    signs = {}
    for i in range(1, 5):
        for s in (1, -1):
            k1, k2 = exp_key(orth((i, s), (5, 1))), exp_key(orth((i, s), (5, -1)))
            good = []
            for c in (1, -1):
                v = rat_vec({k1: 1, k2: c})
                if all(M.prod(x, 0, v).iszero() for x in so7):
                    good.append(c)
            if len(good) != 1:
                raise ArithmeticError("the so(7)-invariant short root vector is not unique")
            signs[(i, s)] = good[0]
            out.append((f"so9_short_{i}_{s}", 1, rat_vec({k1: 1, k2: good[0]})))
    for i in range(1, 5):
        out.append((f"so9_cartan_{i}", 1, rat_vec(cartan(orth((i, 1)), con))))
    z = (0,) * 16
    out.append(("J", 1, rat_vec({(z, ((1, i),)): b for i, b in enumerate(pad16(con["beta"])) if b})))
    al = alpha_orth()
    for s in (1, -1):
        o = [x + s * y for x, y in zip(orth((1, 1), (6, s)), al)]
        out.append((f"e_beta_half_{s}", 2, rat_vec({exp_key(o, con): 1})))
    out.append(("Psi_plus", 2, kvec(con["Psi_plus"], pad=4)))
    out.append(("Psi_minus", 2, kvec(con["Psi_minus"], pad=4)))
    return out, so7, signs


def vec_state(beta16, osc=()):
    return rat_vec({(tuple(int(x) for x in beta16), tuple(osc)): 1})


def base_currents(con=None):
    """The 16 currents of P: the root vectors and Cartan elements of the sl_4 on the simple roots of the second E8 in the rows
    8, 9, 10, and beta_2(-1) 1 ([(label, KVec)] in V_{E8 + E8})."""
    con = con or load()
    out = []
    a3 = con["A3_rows"]
    z = (0,) * 16
    for coefs in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 1, 1)):
        for sgn in (1, -1):
            beta = [0] * 16
            for i, c in zip(a3, coefs):
                beta[i] = sgn * c
            out.append((f"root_{coefs}_{sgn}", vec_state(beta)))
    for i in a3:
        out.append((f"cartan_{i}", rat_vec({(z, ((1, i),)): 1})))
    out.append(("beta2", rat_vec({(z, ((1, i),)): b for i, b in enumerate(pad16(con["beta2"])) if b})))
    return out


def base_vectors():
    """The exact base vectors of P of weights 1, 2, 3: [(label, weight, KVec)] (16 + 8 + 38)."""
    con = load()
    out = [(lab, 1, v) for lab, v in base_currents(con)]
    out += [(f"w2_{lab}", 2, kvec(v)) for lab, v in con["tops2"].items()]
    out += [(f"w3_{lab}", 3, kvec(v)) for lab, v in load_tops3()["vectors"].items()]
    return out


# ------------------------------------------------------------------------------------------------ the lattices of P
def _zkernel(rows):
    import flint
    n = len(rows[0])
    N = flint.fmpz_mat(n, len(rows) + n, [int(rows[j][i]) if j < len(rows) else int(i == j - len(rows))
                                          for i in range(n) for j in range(len(rows) + n)])
    H = N.hnf()
    return [[int(H[i, len(rows) + j]) for j in range(n)] for i in range(n) if all(int(H[i, j]) == 0 for j in range(len(rows)))]


def _det(G):
    import flint
    return int(flint.fmpz_mat(G).det())


def _gram(B, G):
    Bn, Gn = np.array(B, dtype=object), np.array(G, dtype=object)
    return [[int(x) for x in row] for row in (Bn @ Gn @ Bn.T)]


def _same_lattice(A, B):
    """Do the rows of A and of B span the same Z-module?"""
    import flint
    ha = flint.fmpz_mat(A).hnf()
    hb = flint.fmpz_mat(B).hnf()
    return ha == hb


def lattice_data(con=None):
    """Gamma_P, Gamma_U, Gamma_4, Gamma_7 and the glue: everything as integer data (coordinates in the basis of D4 + E8)."""
    con = con or load()
    G12 = gram12(con)
    Gv = lambda v: [sum(G12[i][j] * v[j] for j in range(12)) for i in range(12)]          # noqa: E731
    beta, beta2 = con["beta"], con["beta2"]
    Bas, Kb, L4 = con["Lambda_P_basis"], con["Lambda_7_basis"], con["Lambda_4_basis"]
    a3 = [[int(j == i) for j in range(12)] for i in con["A3_rows"]]
    LP = _zkernel([Gv(beta)])
    L7 = _zkernel([Gv(beta), Gv(beta2)] + [Gv(x) for x in a3])
    L4c = _zkernel([Gv(beta)] + [Gv(k) for k in Kb])
    return {"G12": G12, "Bas": Bas, "Kb": Kb, "L4": L4, "LP_hnf": LP, "L7_hnf": L7, "L4_hnf": L4c, "beta": beta, "beta2": beta2,
            "a3": a3}


def glue_classes(con=None):
    """The classes of Gamma_P / (Gamma_4 + Gamma_7): (a in Gamma_4^*/Gamma_4, mu in Gamma_7^*/Gamma_7, nu_a = the minimal
    norm of Gamma_4 + a), from the projections of the basis of Gamma_P."""
    import flint
    con = con or load()
    G12 = gram12(con)
    ip = lambda x, y: sum(F(x[i]) * G12[i][j] * F(y[j]) for i in range(12) for j in range(12))   # noqa: E731
    L4, Kb, Bas = con["Lambda_4_basis"], con["Lambda_7_basis"], con["Lambda_P_basis"]
    G4 = [[int(ip(x, y)) for y in L4] for x in L4]
    GK = [[int(ip(x, y)) for y in Kb] for x in Kb]
    G4i = flint.fmpq_mat(G4).inv()
    GKi = flint.fmpq_mat(GK).inv()

    def solve(Gi, rhs):
        v = Gi * flint.fmpq_mat(len(rhs), 1, [flint.fmpq(r.numerator, r.denominator) for r in rhs])
        return [F(int(v[i, 0].p), int(v[i, 0].q)) for i in range(len(rhs))]

    def split(x):
        return solve(G4i, [ip(x, y) for y in L4]), solve(GKi, [ip(x, y) for y in Kb])
    red = lambda v: tuple(c - (c.numerator // c.denominator) for c in v)                       # noqa: E731
    gens = [split(x) for x in Bas]
    start = (tuple([F(0)] * 4), tuple([F(0)] * 7))
    classes = {start[1]: start[0]}
    todo = [start]
    while todo:
        a, mu = todo.pop()
        for ga, gm in gens:
            a2, m2 = red([x + y for x, y in zip(a, ga)]), red([x + y for x, y in zip(mu, gm)])
            if m2 not in classes:
                classes[m2] = a2
                todo.append((a2, m2))
    out = []
    for mu, a in classes.items():
        best = None
        b = F(0)
        while best is None:
            b += 2
            vs = lattice_vectors(G4, list(a), b)
            if vs:
                best = min(q for _, q in vs)
        out.append({"a": [str(x) for x in a], "mu": [str(x) for x in mu], "nu": str(best)})
    out.sort(key=lambda c: (F(c["nu"]), c["a"]))
    return {"G4": G4, "GK": GK, "classes": out}


# ------------------------------------------------------------------------------------------------ the light stage: lattices
def st_lattice(params=None):
    import flint
    con = load()
    d = lattice_data(con)
    G12 = d["G12"]
    G16 = gram16(con)
    B = basis16(con)
    unimod = abs(_det(G16)) == 1 and all(G16[i][i] % 2 == 0 for i in range(16))
    gram_ok = all(sum(a * b for a, b in zip(B[i], B[j])) == G16[i][j] for i in range(16) for j in range(16))
    ip = lambda x, y: sum(int(x[i]) * G12[i][j] * int(y[j]) for i in range(12) for j in range(12))   # noqa: E731
    beta, beta2 = d["beta"], d["beta2"]
    # beta = 2 e_6 + 2 alpha, beta_2 = 4 (e_2 + e_3) + v ... in orthonormal coordinates
    beta_o = [sum(F(beta[i]) * B[i][t] for i in range(12)) for t in range(16)]
    al = alpha_orth()
    beta_is = beta_o == [2 * x for x in orth((6, 1))[:8]] + [2 * x for x in al[8:]]
    beta2_o = [sum(F(beta2[i]) * B[i][t] for i in range(12)) for t in range(16)]
    v_part = [F(0)] * 8 + beta2_o[8:]
    e23 = beta2_o[:8] == [F(0)] * 6 + [F(4), F(4)]          # e_7, e_8: the Cartan subalgebra of so(5)
    v_norm = sum(x * x for x in v_part)
    a3o = [B[i] for i in con["A3_rows"]]
    v_orth = sum(x * y for x, y in zip(v_part, al)) == 0 and all(sum(x * y for x, y in zip(v_part, r)) == 0 for r in a3o)
    Bas, Kb, L4 = d["Bas"], d["Kb"], d["L4"]
    GP, GK, G4 = _gram(Bas, G12), _gram(Kb, G12), _gram(L4, G12)
    detP, detK, det4 = _det(GP), _det(GK), _det(G4)
    # Gamma_U = Gamma_P-perp in E8 + E8 (rank 5): kernel in the 16 coordinates
    Gv16 = lambda v: [sum(G16[i][j] * v[j] for j in range(len(v))) for i in range(16)]           # noqa: E731
    LU = _zkernel([Gv16(pad16(v)) for v in Bas])
    detU = _det(_gram(LU, G16))
    glue = glue_classes(con)
    nus = sorted({c["nu"] for c in glue["classes"] if any(F(x) for x in c["a"])}, key=F)
    # Gamma_4: the A_3 roots and beta_2 lie in it; beta_2 + glue; its Gram matrix contains A_3
    a3 = d["a3"]
    def in_span(rows, v):
        """Is v an integral combination of the rows?"""
        M = flint.fmpz_mat([list(r) for r in rows])
        A = flint.fmpz_mat([list(r) for r in rows] + [list(v)])
        return M.hnf().tolist()[:len(rows)] == [r for r in A.hnf().tolist() if any(r)][:len(rows)] and A.rank() == M.rank()
    rec = {
        "E8E8_unimodular_even": unimod and gram_ok,
        "beta_is_2e6_plus_2alpha": beta_is, "beta_norm": ip(beta, beta),
        "beta2_norm": ip(beta2, beta2), "beta2_e_part_is_4(e7+e8)": e23, "beta2_v_norm": str(v_norm), "v_orthogonal_alpha_sl4": v_orth,
        "beta2_orthogonal_beta": ip(beta, beta2) == 0,
        "Lambda_P": {"rank": len(Bas), "det": detP, "basis_spans_beta_perp": _same_lattice(Bas, d["LP_hnf"])},
        "Lambda_U": {"rank": len(LU), "det": detU},
        "Lambda_7": {"rank": len(Kb), "det": detK, "basis_spans": _same_lattice(Kb, d["L7_hnf"]), "Bas_starts_with_it": Bas[:7] == Kb},
        "Lambda_4": {"rank": len(L4), "det": det4, "basis_spans": _same_lattice(L4, d["L4_hnf"]),
                     "contains_A3_and_beta2": all(in_span(L4, v) for v in a3 + [beta2])},
        "glue_order": len(glue["classes"]), "glue_squared": str(F(detK * det4, detP)),
        "charged_minimal_norms": nus,
        "classes": glue["classes"],
    }
    return rec


# ------------------------------------------------------------------------------------------------ the light stage: construction
def _currents_vec(vec12):
    z = (0,) * 16
    return rat_vec({(z, ((1, i),)): b for i, b in enumerate(pad16(vec12)) if b})


def _sq(M, v, m=-1):
    """v_(m) v."""
    return M.prod(v, m, v)


def omega_X():
    """omega_X = (15/16) (Psi_-(1) Psi_+ - (1/2)(gamma(-1)^2 - gamma(-2)) 1) + (1/24) beta(-1)^2 1, gamma = beta/3 (V_{E8+E8})."""
    con = load()
    M = MSpace(gram16(con))
    gens, _, _ = generators()
    g = {lab: v for lab, _, v in gens}
    J = g["J"]
    vac = rat_vec({((0,) * 16, ()): 1})
    JJ = M.prod(J, -1, J)                                   # beta(-1)^2 1
    J2 = M.prod(J, -2, vac)                                 # beta(-2) 1
    pm = M.prod(g["Psi_minus"], 1, g["Psi_plus"])
    gam = (JJ.scale(F(1, 9)) - J2.scale(F(1, 3))).scale(F(1, 2))
    return (pm - gam).scale(F(15, 16)) + JJ.scale(F(1, 24))


def sugawara_so9():
    """omega_B4 = 1/(2(k + h^v)) sum_ab (B^-1)_ab x_a(-1) x_b, k = 1, h^v = 7, B the Gram matrix x_a(1) x_b of the basis of so(9)."""
    import flint
    con = load()
    M = MSpace(gram16(con))
    gens, _, _ = generators()
    X = [v for lab, _, v in gens if lab.startswith("so9")]
    n = len(X)
    Bm = [[M.vacuum(M.prod(X[a], 1, X[b])) for b in range(n)] for a in range(n)]
    if any(any(x[1:]) for row in Bm for x in row):
        raise ArithmeticError("the form on so(9) is not rational")
    Bq = flint.fmpq_mat(n, n, [flint.fmpq(r[0].numerator, r[0].denominator) for row in Bm for r in row])
    Bi = Bq.inv()
    out = None
    for a in range(n):
        for b in range(n):
            c = F(int(Bi[a, b].p), int(Bi[a, b].q))
            if c:
                t = M.prod(X[a], -1, X[b]).scale(c / 16)
                out = t if out is None else out + t
    return out, n


def st_construction(params=None):
    """The exact checks of the construction (Section "The construction" of No. 360, used by No. 359)."""
    con = load()
    M = MSpace(gram16(con))
    gens, so7, signs = generators()
    g = {lab: v for lab, _, v in gens}
    Pp, Pm, J = g["Psi_plus"], g["Psi_minus"], g["J"]
    vac = rat_vec({((0,) * 16, ()): 1})
    rec = {"generators": len(gens), "so9": sum(1 for lab in g if lab.startswith("so9")), "short_root_signs": {f"{i}{s}": c for (i, s), c
                                                                                                         in signs.items()}}
    rec["Psi_terms"] = [len(Pp), len(Pm)]
    # charge, J-primary
    rec["J0_Psi"] = [(M.prod(J, 0, Pp) - Pp.scale(4)).iszero(), (M.prod(J, 0, Pm) + Pm.scale(4)).iszero()]
    rec["J_primary"] = all(M.prod(J, n, x).iszero() for n in (1, 2) for x in (Pp, Pm))
    # so(9)-invariance and primarity
    so9 = [v for lab, v in g.items() if lab.startswith("so9")]
    rec["so9_invariant"] = all(M.prod(x, n, y).iszero() for x in so9 for y in (Pp, Pm) for n in (0, 1))
    # the commutant data of the search: the sl_4 and beta_2
    cur = [v for lab, v in base_currents(con)]
    rec["sl4_beta2_invariant"] = all(M.prod(x, n, y).iszero() for x in cur for y in (Pp, Pm) for n in (0, 1))
    # the equations
    n0 = M.vacuum(M.prod(Pm, 3, Pp))
    rec["norm"] = [str(x) for x in n0]
    rec["moment_map"] = (M.prod(Pm, 2, Pp) + J.scale(F(1, 3))).iszero()
    rec["Psi_plus_0_Psi_plus"] = M.prod(Pp, 0, Pp).iszero()
    rec["Psi_minus_0_Psi_minus"] = M.prod(Pm, 0, Pm).iszero()
    oX = omega_X()
    rec["omega_X_terms"] = len(oX)
    rec["omega_X_on_Psi"] = all((M.prod(oX, 1, y) - y.scale(2)).iszero() and M.prod(oX, 2, y).iszero() for y in (Pp, Pm))
    vir = {"(1)": (M.prod(oX, 1, oX) - oX.scale(2)).iszero(), "(2)": M.prod(oX, 2, oX).iszero(),
           "(3)": [str(x) for x in M.vacuum(M.prod(oX, 3, oX))]}
    rec["omega_X_virasoro"] = vir
    # omega_W = omega_B4 + omega_X, and its action on the generators
    oB, nso9 = sugawara_so9()
    oW = kvec(con["omega_W"])
    rec["omega_W_terms"] = len(oW)
    rec["omega_W_is_B4_plus_X"] = (oB + oX - oW).iszero()
    rec["omega_W_virasoro"] = {"(1)": (M.prod(oW, 1, oW) - oW.scale(2)).iszero(), "(2)": M.prod(oW, 2, oW).iszero(),
                               "(3)": [str(x) for x in M.vacuum(M.prod(oW, 3, oW))]}
    act = {}
    for lab, wt, v in gens:
        act[lab] = (M.prod(oW, 1, v) - v.scale(wt)).iszero() and M.prod(oW, 2, v).iszero() and (
            wt != 2 or M.prod(oW, 3, v).iszero())
    rec["omega_W_weight_on_generators"] = all(act.values())
    rec["omega_W_L_minus_1"] = all((M.prod(oW, 0, v) - M.prod(v, -2, vac)).iszero() for lab, wt, v in gens)
    # L_1 omega_W = 0, with L_1 = (omega_H)_(2), omega_H = (1/2) sum_ij (G^-1)_ij alpha_i(-1) alpha_j(-1) 1 the conformal vector of H
    import flint
    Gi = flint.fmpq_mat(gram16(con)).inv()
    dH = {}
    for i in range(16):
        for j in range(16):
            c = F(int(Gi[i, j].p), int(Gi[i, j].q)) / 2
            if c:
                key = ((0,) * 16, tuple(sorted(((1, i), (1, j)), reverse=True)))
                dH[key] = dH.get(key, F(0)) + c
    oH = rat_vec(dH)
    rec["omega_H_virasoro"] = {"(1)": (M.prod(oH, 1, oH) - oH.scale(2)).iszero(), "(3)": [str(x) for x in M.vacuum(M.prod(oH, 3, oH))]}
    rec["omega_W_quasi_primary"] = M.prod(oH, 2, oW).iszero()          # L_1 omega_W = 0
    return rec
