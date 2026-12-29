"""
No. 341 (Part III, Section "No. 341"): the conformal vector T of central charge 12/5 in V_{D4' + D4''} over K = Q(sqrt5, i),
exactly, and the light statements about it.

The lattice: D4' (rows 0-3 of the Gram matrix; the D4' of D4 + D4' in the first V_{E8} of H = V_{E8} (x) V_{E8}) and D4'' (rows
4-7; the second V_{D4}, in which L_{G2}(1) is realized through the triality-fixed g2 of the second so(8)).  T and omega_A are given
by their coordinates on the xi-neutral states of weight 2 (data/exotic/341/construction.json; 132 and 34 non-zero coordinates);
the 14 currents of g2 by integral coordinates.  Field coordinates in the order of Field(5, -1): a + b sqrt5 + c i + d i sqrt5.

    con = load();  A = algebra()                        the exact products of V_{D4'+D4''} through weight 3 (exact.Algebra)
    T, omA, omK, xi = vectors()                         KVecs; omega_K = omega_{D4''} - omega_{G2} (Sugawara, level 1)
    op_block(x, m, S, lev, w)                           the matrix of x_(m) on a block of a sector (entries in K, Fractions)
    st_construction, st_spectra, st_unitarity           the light stages (exact)
"""
import functools
import itertools
import json
import math
import os
from fractions import Fraction as F

from . import stage
from .exact import Algebra, KVec, parse_key
from .field import Field
from .sector import Sector

DATA = os.path.join(stage.ROOT, "data", "exotic", "341")
FIELD = Field(5, -1)
ZERO = (F(0),) * 4


@functools.lru_cache(maxsize=1)
def load():
    return json.load(open(os.path.join(DATA, "construction.json")))


def gram():
    return [list(r) for r in load()["gram"]]


def kvec(d):
    return KVec.from_fractions(FIELD, {parse_key(k): tuple(F(x) for x in v) for k, v in d.items()})


def rat_vec(d):
    return KVec.from_fractions(FIELD, {k: (F(v), F(0), F(0), F(0)) for k, v in d.items() if v})


@functools.lru_cache(maxsize=1)
def algebra():
    return Algebra(gram(), FIELD, lmax=3)


def _g2():
    return [rat_vec({parse_key(k): v for k, v in g.items()}) for g in load()["g2"]]


def kmul(x, y):
    return FIELD.mul(x, y)


def kinv_rational(x):
    if any(x[1:]):
        raise ArithmeticError("not rational")
    return F(1) / x[0]


@functools.lru_cache(maxsize=1)
def vectors():
    """T, omega_A, omega_K, xi (= sum xi_i alpha_i(-1) 1) as KVecs."""
    con = load()
    A = algebra()
    T, omA = kvec(con["T"]), kvec(con["omega_A"])
    g2 = _g2()
    n = len(g2)
    # the Gram matrix of the currents (x_(1) y = (x, y) 1), the Sugawara vector of L_G2(1): (1 / (2 (k + h))) sum g^ij x_i(-1) x_j, k + h = 5
    import flint
    Gm = [[A.vacuum(A.prod(g2[i], 1, g2[j]))[0] for j in range(n)] for i in range(n)]
    Gi = flint.fmpq_mat(n, n, [flint.fmpq(x.numerator, x.denominator) for r in Gm for x in r]).inv()
    omG = None
    for i in range(n):
        for j in range(n):
            gij = F(int(Gi[i, j].p), int(Gi[i, j].q))
            if gij:
                t = A.prod(g2[i], -1, g2[j]).scale(gij / 10)
                omG = t if omG is None else omG + t
    # omega_{D4''}: the conformal vector of the second D4 (rows 4-7)
    G = gram()
    Gi8 = flint.fmpq_mat(4, 4, [flint.fmpq(G[4 + i][4 + j]) for i in range(4) for j in range(4)]).inv()
    z = (0,) * 8
    d = {}
    for i in range(4):
        for j in range(4):
            g = F(int(Gi8[i, j].p), int(Gi8[i, j].q)) / 2
            if g:
                key = (z, tuple(sorted(((1, 4 + i), (1, 4 + j)), reverse=True)))
                d[key] = d.get(key, F(0)) + g
    omD = rat_vec(d)
    omK = omD - omG
    xi = rat_vec({(z, ((1, i),)): con["xi"][i] for i in range(8) if con["xi"][i]})
    return T, omA, omK, xi, omG, g2, Gm


def _is_multiple(x, y, c):
    """x == c y (c in K or rational)."""
    return (x - y.scale(c)).iszero()


def st_construction(params=None):
    """T_(1)T = 2T, (T, T) = 6/5 (T_(3)T = (c/2) 1), T in Com(H_xi) and in ker omega_K(1) (so(8)_1 (x) G2,1); g2 closed with the
    Gram matrix of level 1; omega_G2 Virasoro of c = 14/5, omega_K of c = 6/5; omega_A: (omega_A)_(1) omega_A = 2 omega_A,
    T_(1) omega_A = 2 omega_A, (omega_A, omega_A) = 7/20, omega_A in the same commutant; omega_B = T - omega_A commutes with omega_A
    (omega_A_(m) omega_B = 0, m = 0..3) and is Virasoro of c = 17/10.  All exact over K."""
    import time
    t0 = time.time()
    A = algebra()
    T, omA, omK, xi, omG, g2, Gm = vectors()
    out = {"source": "computed", "T_terms": len(T), "omega_A_terms": len(omA)}
    half = lambda c: (F(c) / 2, F(0), F(0), F(0))                                    # noqa: E731
    out["T(1)T=2T"] = _is_multiple(A.prod(T, 1, T), T, 2)
    out["(T,T)=6/5"] = A.vacuum(A.prod(T, 3, T)) == half(F(12, 5))
    out["T(2)T=0"] = A.prod(T, 2, T).iszero()
    # omega = the conformal vector of V_{D4'+D4''}; on L_{D4'}(1) (x) L_G2(1) it acts as omega_{D4'} + omega_G2 (omega_K(m)T = 0 below),
    # i.e. as omega_H - omega_{D4}: so these give L_1 omega_U = 0 and T' = omega_H - omega_U Virasoro, commuting with omega_U
    om = A.conformal()
    out["omega(1)T=2T"] = _is_multiple(A.prod(om, 1, T), T, 2)
    out["omega(2)T=0"] = A.prod(om, 2, T).iszero()
    out["omega(3)T=6/5"] = A.vacuum(A.prod(om, 3, T)) == half(F(12, 5))
    out["omega(0)T=T(0)T"] = (A.prod(om, 0, T) - A.prod(T, 0, T)).iszero()
    out["xi(m)T=0"] = all(A.prod(xi, m, T).iszero() for m in range(0, 3))
    out["omK(1)T=0"] = A.prod(omK, 1, T).iszero()
    out["omK(m)T=0"] = all(A.prod(omK, m, T).iszero() for m in range(0, 4))
    # g2: closed under (0)-products, Gram matrix: long roots of norm 2 (level 1)
    span_ok = True
    import flint
    basis_keys = sorted({k for g in g2 for k in g.co})
    M = flint.fmpq_mat(len(g2), len(basis_keys), [flint.fmpq(int(g.co.get(k, (0,))[0]), g.den) for g in g2 for k in basis_keys])
    rk = M.rank()
    for a, b in itertools.combinations(g2, 2):
        c = A.prod(a, 0, b)
        if c.iszero():
            continue
        if any(k not in basis_keys for k in c.co) or any(any(v[1:]) for v in c.co.values()):
            span_ok = False
            continue
        row = flint.fmpq_mat(1, len(basis_keys), [flint.fmpq(int(c.co.get(k, (0, 0, 0, 0))[0]), c.den) for k in basis_keys])
        Mx = flint.fmpq_mat(len(g2) + 1, len(basis_keys), [M[i, j] for i in range(len(g2)) for j in range(len(basis_keys))]
                            + [row[0, j] for j in range(len(basis_keys))])
        span_ok &= Mx.rank() == rk
    out["g2_closed"] = bool(span_ok and rk == 14)
    out["omG(1)omG=2omG"] = _is_multiple(A.prod(omG, 1, omG), omG, 2)
    out["c_G2"] = str(2 * A.vacuum(A.prod(omG, 3, omG))[0])
    out["c_K"] = str(2 * A.vacuum(A.prod(omK, 3, omK))[0])
    out["omK(1)omK=2omK"] = _is_multiple(A.prod(omK, 1, omK), omK, 2)
    out["currents primary of weight 1 for omG"] = all((A.prod(omG, 1, g) - g).iszero() and A.prod(omG, 2, g).iszero() for g in g2)
    # omega_A and omega_B
    oB = T - omA
    out["omA(1)omA=2omA"] = _is_multiple(A.prod(omA, 1, omA), omA, 2)
    out["(omA,omA)=7/20"] = A.vacuum(A.prod(omA, 3, omA)) == half(F(7, 10))
    out["T(1)omA=2omA"] = _is_multiple(A.prod(T, 1, omA), omA, 2)
    out["omA in the commutant"] = all(A.prod(xi, m, omA).iszero() for m in range(3)) and all(A.prod(omK, m, omA).iszero() for m in range(4))
    out["omA(m)omB=0"] = all(A.prod(omA, m, oB).iszero() for m in range(4))
    out["omB(1)omB=2omB"] = _is_multiple(A.prod(oB, 1, oB), oB, 2)
    out["c_B"] = str(2 * A.vacuum(A.prod(oB, 3, oB))[0])
    out["seconds"] = round(time.time() - t0, 1)
    return out


def check_construction(r):
    for k, v in r.items():
        if isinstance(v, bool):
            assert v, f"construction: {k} fails"
    assert r["c_G2"] == "14/5" and r["c_K"] == "6/5" and r["c_B"] == "17/10" and r["T_terms"] == 132
    return True


# ------------------------------------------------------------------------------------------------ the spectra (exact)
def op_block(x, m, S, lev, w=(), g=2):
    """The matrix of x_(m) from the block (lev, w) of the sector S to (lev + g - m - 1, w): {(row, col): K element (Fractions)}."""
    akeys = list(x.co)
    rows, cols, aidx, num, den = S.modes(akeys, m, g, (0,) * len(w), lev, w)
    out = {}
    for r_, c_, a_, nu, de in zip(rows, cols, aidx, num, den):
        coef = F(int(nu), int(de) * x.den)
        xa = x.co[akeys[int(a_)]]
        key = (int(r_), int(c_))
        cur = out.get(key, ZERO)
        out[key] = tuple(cur[i] + coef * xa[i] for i in range(4))
    return {k: v for k, v in out.items() if any(v)}


def _dense(ent, n):
    M = [[ZERO] * n for _ in range(n)]
    for (i, j), v in ent.items():
        M[i][j] = v
    return M


def _mm(A, B):
    n = len(A)
    out = [[ZERO] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            a = A[i][k]
            if not any(a):
                continue
            for j in range(n):
                b = B[k][j]
                if any(b):
                    p = FIELD.mul(a, b)
                    out[i][j] = tuple(out[i][j][t] + p[t] for t in range(4))
    return out


def charpoly(M):
    """The characteristic polynomial of a square matrix over K (Faddeev-LeVerrier), coefficients from x^n down: K elements."""
    n = len(M)
    I = [[(F(int(i == j)), F(0), F(0), F(0)) for j in range(n)] for i in range(n)]
    c = [(F(1), F(0), F(0), F(0))]
    Mk = [row[:] for row in I]
    ck = c[0]
    AM = None
    for k in range(1, n + 1):
        AM = _mm(M, Mk) if k > 1 else [row[:] for row in M]
        tr = ZERO
        for i in range(n):
            tr = tuple(tr[t] + AM[i][i][t] for t in range(4))
        ck = tuple(-tr[t] / k for t in range(4))
        c.append(ck)
        Mk = [[tuple(AM[i][j][t] + (ck[t] if i == j else 0) for t in range(4)) for j in range(n)] for i in range(n)]
    return c


def rational_spectrum(M):
    """Eigenvalues with multiplicities of a matrix over K whose characteristic polynomial is rational and splits over Q, and whether
    it is semisimple (the product of (M - lambda) over the distinct eigenvalues vanishes).  Raises otherwise."""
    import flint
    c = charpoly(M)
    if any(any(x[1:]) for x in c):
        raise ArithmeticError("the characteristic polynomial is not rational")
    n = len(M)
    P = flint.fmpq_poly([flint.fmpq(c[n - i][0].numerator, c[n - i][0].denominator) for i in range(n + 1)])
    _, fac = P.factor()
    ev = {}
    for f, e in fac:
        if f.degree() != 1:
            raise ArithmeticError("the characteristic polynomial does not split over Q")
        root = -f[0] / f[1]
        ev[F(int(root.p), int(root.q))] = e
    prod = [[(F(int(i == j)), F(0), F(0), F(0)) for j in range(n)] for i in range(n)]
    for lam in ev:
        prod = _mm(prod, [[tuple(M[i][j][t] - (lam if (i == j and t == 0) else 0) for t in range(4)) for j in range(n)] for i in range(n)])
    semisimple = all(not any(x) for row in prod for x in row)
    return ev, semisimple


def _fmt(ev):
    return {str(k): v for k, v in sorted(ev.items())}


def st_spectra(params=None):
    """The spectra of T_(1), exactly: on the weight-one space of V_{D4'+D4''} (56 currents) by xi-charge, split into
    so(8)' + g2 (= ker omega_K(1), 42) and the 14 others; on the 8 states of weight 1/2 of each sector L_{D4'}(lambda_a) (a = v, s,
    c) by charge.  Every block semisimple with rational eigenvalues (characteristic polynomial over K, factored over Q)."""
    import time
    t0 = time.time()
    con = load()
    T, omA, omK, xi, *_ = vectors()
    G = gram()
    xi_ = [F(x) for x in con["xi"]]
    S = Sector(G, forms=[xi_], lmax=1)
    out = {"source": "computed", "currents": {}, "currents_42": {}, "currents_14": {}, "tops": {}}
    for w in S.weights(1):
        n = S.size(1, w)
        Mt = _dense(op_block(T, 1, S, 1, w), n)
        ev, ss = rational_spectrum(Mt)
        # omega_K(1) on the block: the 42 = its kernel; T commutes with it, so the blocks of T on ker / complement
        Mk = _dense(op_block(omK, 1, S, 1, w), n)
        evk, ssk = rational_spectrum(Mk)
        comm = _mm(Mt, Mk) == _mm(Mk, Mt)
        # spectrum of T on ker omega_K(1): T restricted, computed as the spectrum of T + 10 * omega_K(1) shifted
        # (omega_K(1) has eigenvalues 0 and 2/5 there; T and omega_K(1) commute and are semisimple: simultaneous diagonalization)
        Ms = [[tuple(Mt[i][j][t] + 10 * Mk[i][j][t] for t in range(4)) for j in range(n)] for i in range(n)]
        evs, sss = rational_spectrum(Ms)
        q = str(w[0])
        out["currents"][q] = {"spectrum": _fmt(ev), "semisimple": ss}
        out["currents"][q]["omega_K"] = _fmt(evk)
        out["currents"][q]["commute"] = comm and ssk and sss
        kvals = sorted(evk)
        # an eigenvalue e of T + 10 omega_K(1) with omega_K-eigenvalue 0 is e (< 1 here), with 2/5 it is e - 4: split by size
        out["currents_42"][q] = _fmt({e: m for e, m in evs.items() if e < 2})
        out["currents_14"][q] = _fmt({e - 10 * kvals[-1]: m for e, m in evs.items() if e >= 2}) if len(kvals) > 1 else {}
    for a, sh in con["shifts"].items():
        shift = [F(x) for x in sh] + [F(0)] * 4
        Sa = Sector(G, forms=[xi_], shift=shift, lmax=0)
        out["tops"][a] = {}
        for w in Sa.weights(0):
            n = Sa.size(0, w)
            Mt = _dense(op_block(T, 1, Sa, 0, w), n)
            ev, ss = rational_spectrum(Mt)
            out["tops"][a][str(w[0])] = {"spectrum": _fmt(ev), "semisimple": ss, "states": n}
        out["tops"][a]["top_weight"] = str(Sa.top)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _multiset(lst):
    d = {}
    for x in lst:
        d[str(F(x))] = d.get(str(F(x)), 0) + 1
    return dict(sorted(d.items()))


def check_spectra(r):
    pred = load()["predicted_spectra"]
    for q, lst in pred["currents"].items():
        want = _multiset(lst + (["0"] if q == "0" else []))
        assert dict(sorted(r["currents_42"][q].items())) == want, f"currents of charge {q}"
        assert r["currents"][q]["semisimple"] and r["currents"][q]["commute"]
    for q, lst in pred["tops_v"].items():
        assert r["tops"]["v"][q]["spectrum"] == _multiset(lst) and r["tops"]["v"][q]["semisimple"], f"tops of charge {q}"
    tot14 = {}
    for q, d in r["currents_14"].items():
        for e, m in d.items():
            tot14[e] = tot14.get(e, 0) + m
    assert tot14 == {"1/5": 10, "2/35": 4}, tot14
    return True


# ------------------------------------------------------------------------------------------------ unitarity (exact)
def st_unitarity(params=None):
    """c(-gamma, osc) = (-1)^#osc conj(c(gamma, osc)) r(gamma) on every term of T (exactly in K), r(gamma) in Q(sqrt5) totally
    positive, r(0-momentum terms) = 1, r(gamma) r(-gamma) = 1, and r multiplicative on the support: for a basis of the rational
    relations among the support vectors (scaled to integers) the products of the r(gamma)^n are 1 (then also for every integral
    relation, since the r are positive).  So r(gamma) = t^(-2 gamma) for a positive torus element t (phi' = Ad(t) theta Ad(t)^-1)."""
    import time
    import flint
    t0 = time.time()
    T = vectors()[0]
    co = {k: T.coeff(k) for k in T.co}
    conj = lambda x: (x[0], x[1], -x[2], -x[3])                                      # noqa: E731   complex conjugation (i -> -i)
    r, fail, terms = {}, 0, 0
    for (g, osc), c in co.items():
        terms += 1
        mg = tuple(-x for x in g)
        c2 = co.get((mg, osc))
        if c2 is None:
            fail += 1
            continue
        cc = conj(c)
        # q = c2 / conj(c) (-1)^#osc, in K: q * cc = c2 (-1)^#osc; solve with the inverse of cc (cc times its conjugates)
        q = _kdiv(c2, cc)
        if len(osc) % 2:
            q = tuple(-x for x in q)
        if q[2] or q[3]:
            fail += 1
            continue
        if any(g):
            if g in r and r[g] != q:
                fail += 1
            r[g] = q
        elif q != (F(1), F(0), F(0), F(0)):
            fail += 1
    s5 = math.sqrt(5)
    pos = all(q[0] + q[1] * s5 > 0 and q[0] - q[1] * s5 > 0 for q in r.values())
    # exact positivity in both real embeddings: a + b sqrt5 > 0 and a - b sqrt5 > 0  <=>  a > 0 and a^2 > 5 b^2
    pos_exact = all(q[0] > 0 and q[0] ** 2 > 5 * q[1] ** 2 for q in r.values())
    inv_ok = all(FIELD.mul(r[g], r[tuple(-x for x in g)]) == (F(1), F(0), F(0), F(0)) for g in r)
    Gs = sorted(r)
    M = flint.fmpz_mat(len(Gs), 8, [int(x) for g in Gs for x in g])
    rank = M.rank()
    # left kernel: relations sum n_i gamma_i = 0 (nullspace of M^T, integral vectors)
    N, nul = M.transpose().nullspace()
    rels, bad = 0, 0
    for j in range(nul):
        v = [F(int(N[i, j])) for i in range(len(Gs))]
        den = 1
        for x in v:
            den = math.lcm(den, x.denominator)
        n = [int(x * den) for x in v]
        num, dnm = (F(1), F(0), F(0), F(0)), (F(1), F(0), F(0), F(0))
        for ni, g in zip(n, Gs):
            for _ in range(abs(ni)):
                if ni > 0:
                    num = FIELD.mul(num, r[g])
                else:
                    dnm = FIELD.mul(dnm, r[g])
        rels += 1
        bad += num != dnm
    return {"source": "computed", "terms": terms, "failures": fail, "support_with_momentum": len(r), "rank": rank,
            "relations": rels, "violated": bad, "totally_positive": bool(pos and pos_exact), "r_gamma_r_minus_gamma": inv_ok,
            "r": {",".join(map(str, g)): [str(q[0]), str(q[1])] for g, q in sorted(r.items())}, "seconds": round(time.time() - t0, 1)}


def _kdiv(a, b):
    """a / b in K = Q(sqrt5, i) (b != 0): multiply by the three conjugates of b."""
    bs = [b, FIELD.conj(b, (1, -1)), FIELD.conj(b, (-1, 1)), FIELD.conj(b, (-1, -1))]
    nb = FIELD.mul(FIELD.mul(bs[1], bs[2]), bs[3])
    norm = FIELD.mul(b, nb)
    if any(norm[1:]):
        raise ArithmeticError("norm not rational")
    num = FIELD.mul(a, nb)
    return tuple(x / norm[0] for x in num)


def check_unitarity(r):
    assert r["failures"] == 0 and r["violated"] == 0 and r["totally_positive"] and r["r_gamma_r_minus_gamma"]
    assert r["terms"] == 132 and r["support_with_momentum"] == 88 and r["rank"] == 7 and r["relations"] == 81
    return True
