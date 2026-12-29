"""
The modular datum and the lowest weights from Cartan quotients of Zhu's algebra modulo one prime ideal (Part III: Proposition
ex-zhu "lowest weights from a Zhu quotient modulo a prime", Corollary ex-slots "the datum from the slots").  Generic part, used
by the route in U (zhu_cartan.ZhuCartan.quotients_modp) and by the coset route (zhu_coset.CosetQuotient):

    TopRule(A, tops, n_centre)      the weights a lowest space with highest weight nu can have: the semisimple part of U_1 with
                                    the (simply-laced) Cartan matrix A of its coroots, the highest weights `tops` (dominant) of the
                                    tops of its integrable modules at the given level, and n_centre central coordinates (the
                                    charges z); weights are compared with the charges first, then the Dynkin labels
                                    lexicographically.  rule.highest(label, z), rule.out(label, lam, sign): nu + sign lam is not a
                                    weight of a lowest space with highest weight (label; any z) -- the set Omega(nu)
    quotient(J, weights, top, omega_rows, one, p)
                                    from a span J of relations (coordinates in a basis of E with the given weights): d = dim E / J,
                                    the complement (greedy, lowest weight first), whether 1 lies in J (information only), the
                                    conditions (b)
                                    m <= TOP - 2 and (c) 2m <= TOP, and the eigenvalues modulo p of the matrix of [c] -> [omega * c]
                                    on the complement (roots of its characteristic polynomial with multiplicities; irreducible
                                    factors of higher degree are reported, never dropped)
    slots(results, top) / check_quotients(...)
    match(datum, slots, c, p)       Corollary ex-slots for one modular datum: an injective assignment of its simple objects to the
                                    slots (nu, l) with h = s_i + k_i in [0, H] (> 0 off the vacuum) and h mod p an eigenvalue at nu
    lookup(slots, c, p, data)       the matching over a list of modular data (the 614 of rank <= 12 of the Anyon Atlas)
    lowest_weights(datum, slots, c, p)   per simple object the values s_i + k in (0, H] whose residue is an eigenvalue

Everything modulo p is used only in the valid direction: a quotient computed modulo p from p-integral relations is a quotient of
the reduction of the quotient over K (its dimension an upper bound), and its eigenvalues contain the residues of the lowest
weights (Proposition ex-zhu (b)).  The lowest weights are never recognized from their residues: the exact spins of the modular
data are reduced modulo p and tested against the residues.
"""
from fractions import Fraction as F

import numpy as np

from . import modp


# ------------------------------------------------------------------------------------------------ weights of a lowest space
class TopRule:
    def __init__(self, A, tops, n_centre=1):
        self.A = [[int(x) for x in row] for row in A]
        self.rank = len(self.A)
        self.nc = int(n_centre)
        self._orb = {}
        self.tops = {lab: self.omax(tuple(int(x) for x in t)) for lab, t in tops.items()}
        self.allowed = set().union(*[self.orbit(t) for t in self.tops.values()])

    def orbit(self, a):
        """The Weyl orbit of a weight in Dynkin labels (simple reflections s_i: a_j -> a_j - a_i A_ij)."""
        a = tuple(int(x) for x in a)
        if a in self._orb:
            return self._orb[a]
        seen, front = {a}, [a]
        while front:
            nxt = []
            for b in front:
                for i in range(self.rank):
                    c = tuple(b[j] - b[i] * self.A[i][j] for j in range(self.rank))
                    if c not in seen:
                        seen.add(c)
                        nxt.append(c)
            front = nxt
        fs = frozenset(seen)
        for b in seen:
            self._orb[b] = fs
        return fs

    def omax(self, a):
        return max(self.orbit(a))

    def highest(self, label, z):
        """The highest weight (Dynkin labels, then the charges) of a lowest space of type `label` with charges z."""
        z = (z,) if isinstance(z, int) else tuple(z)
        return list(self.tops[label]) + [int(x) for x in z]

    def out(self, label, lam, sign=1):
        """nu + sign lam is not a weight of a lowest space with highest weight nu = (top of `label`; z), for every z: its
        semisimple part is in no allowed orbit, or its charges exceed those of nu, or they agree and the maximum of its orbit
        exceeds the top."""
        t = tuple(int(self.tops[label][g] + sign * lam[g]) for g in range(self.rank))
        lz = tuple(sign * int(x) for x in lam[self.rank:self.rank + self.nc])
        if t not in self.allowed or lz > (0,) * self.nc:
            return True
        return lz == (0,) * self.nc and self.omax(t) > self.tops[label]

    def summary(self):
        return {"cartan_matrix": self.A, "tops": {k: list(v) for k, v in self.tops.items()}, "allowed_weights": len(self.allowed),
                "centre": self.nc}


def d4_rule(C):
    """The rule for h = D4 + C alpha (No. 163): coroots = the first four forms, the charge z = the fifth; level 1, tops 1, 8_v,
    8_s, 8_c (the fundamental weights of the outer nodes, named v, s, c in the order of the nodes)."""
    G = C.G
    fr = C.forms

    def ip(a, b):
        return sum(F(a[i]) * G[i][j] * F(b[j]) for i in range(len(G)) for j in range(len(G)))
    A = [[int(ip(fr[g], fr[h])) for h in range(4)] for g in range(4)]
    outer = [g for g in range(4) if sum(1 for h in range(4) if h != g and A[g][h]) == 1]
    tops = {"0": (0, 0, 0, 0)}
    for lab, g in zip("vsc", outer):
        tops[lab] = tuple(int(i == g) for i in range(4))
    return TopRule(A, tops, 1), {"centre_norm": int(ip(fr[4], fr[4])), "centre_pairings": [int(ip(fr[4], fr[g])) for g in range(4)]}


# ------------------------------------------------------------------------------------------------ one quotient
def residue(x, p):
    x = F(x)
    return x.numerator % p * pow(x.denominator % p, -1, p) % p


def ratrec(x, p, bound=3000):
    """A rational a/b with |a|, b <= bound congruent to x (for display only: never used as a conclusion)."""
    x %= p
    for b in range(1, bound + 1):
        a = (x * b) % p
        if a > p // 2:
            a -= p
        if abs(a) <= bound:
            return F(a, b)
    return None


class Classes:
    """E / J for a span J of coordinate rows (n columns): the complement chosen greedily from the lowest coordinate (the pivots
    of the echelon form of J with the columns reversed are the highest possible), and the class of a vector in it."""

    def __init__(self, J, n, p):
        self.p, self.n = p, n
        B = J.basis if J.rank() else np.zeros((0, n), dtype=np.uint64)
        if B.shape[0]:
            self.R, pr = modp.rref(np.ascontiguousarray(B[:, ::-1]), p)
        else:
            self.R, pr = np.zeros((0, n), dtype=np.uint64), np.zeros(0, np.int64)
        self.pr = pr
        piv = set(int(n - 1 - c) for c in pr)
        self.comp = [c for c in range(n) if c not in piv]

    def of(self, V):
        """The classes of the rows of V (coordinates) in the basis of the complement."""
        V = np.atleast_2d(np.asarray(V, dtype=np.uint64))
        Vr = np.ascontiguousarray(V[:, ::-1])
        if self.R.shape[0]:
            Vr = modp.reduce(Vr, self.R, self.pr, self.p)
        W = Vr[:, ::-1]
        return np.ascontiguousarray(W[:, self.comp])


def spectrum(A, p):
    """The factorization of the characteristic polynomial of A modulo p: [{"root", "multiplicity"} | {"irreducible_factor_degree",
    "multiplicity"}]."""
    import flint
    d = A.shape[0]
    cp = flint.nmod_mat(d, d, [int(x) for x in (A % np.uint64(p)).ravel()], p).charpoly()
    out = []
    for f, e in flint.nmod_poly([int(c) for c in cp.coeffs()], p).factor()[1]:
        if f.degree() == 1:
            c0, c1 = [int(c) for c in f.coeffs()]
            out.append({"root": int((-c0 * pow(c1, -1, p)) % p), "multiplicity": int(e)})
        else:
            out.append({"irreducible_factor_degree": int(f.degree()), "multiplicity": int(e)})
    return sorted(out, key=lambda s: (s.get("root", -1), s.get("irreducible_factor_degree", 0)))


def quotient(J, weights, top, omega_rows, one, p):
    """Proposition ex-zhu at one highest weight.  J: modp.Span of the relations (coordinates); weights[i]: the weight of the i-th
    basis vector of E; omega_rows(idx) -> the coordinate rows of omega * c_i (Phi_nu(omega * c_i) in the coset) for the basis
    vectors idx (called only when their weights are <= TOP - 2); one: the coordinates of the vacuum."""
    n = len(weights)
    Q = Classes(J, n, p)
    d = len(Q.comp)
    out = {"rank_relations": int(n - d), "dim": int(d)}
    if d == 0:
        out.update({"one_in_ideal": True, "complement_weights": []})
        return out
    cw = [int(weights[c]) for c in Q.comp]
    out["complement_weights"] = cw
    out["one_in_ideal"] = not bool(np.any(Q.of(one)))          # information only: (a) needs d = 0 (1 in J modulo p is not 1 in J)
    m = max(cw)
    out["condition_b"] = m <= top - 2
    out["condition_c"] = 2 * m <= top
    if out["condition_b"]:
        A = Q.of(omega_rows(Q.comp))                                     # row i: the class of omega * c_i
        out["spectrum"] = spectrum(A, p)
        out["eigenvalues_display"] = [str(ratrec(s["root"], p)) for s in out["spectrum"] if "root" in s]
    return out


# ------------------------------------------------------------------------------------------------ the slots and the datum
def slots(results):
    """[(nu, d, R)] from the results of the quotients {key: result}: the non-empty ones, R the set of eigenvalues modulo p."""
    out = []
    for k, r in sorted(results.items()):
        if r["dim"] == 0:
            continue
        out.append((k, int(r["dim"]), sorted({s["root"] for s in r.get("spectrum") or [] if "root" in s})))
    return out


def check_quotients(results, highest, top_of):
    """The hypotheses of Corollary ex-slots at every highest weight: present, and either (a) (d = 0) or (b) and (c) with a complete
    spectrum (only linear factors, multiplicities adding up to d).  top_of(key) -> TOP used.  (A quotient with d > 0 whose
    relations contain 1 modulo p is not empty: 1 in the span modulo p does not give 1 in the span over K; its d slots count.)"""
    missing = [k for k in highest if k not in results]
    bad = []
    for k in highest:
        r = results.get(k)
        if r is None or r["dim"] == 0:
            continue
        sp = r.get("spectrum")
        top = top_of(k)
        cw = r["complement_weights"]
        ok = (max(cw) <= top - 2 and 2 * max(cw) <= top and sp is not None and all("root" in s for s in sp)
              and sum(s["multiplicity"] for s in sp) == r["dim"])
        if not ok:
            bad.append(k)
    return missing, bad


def _bipartite(adj, nright):
    """Maximum matching of the left vertices (adj[i]: their right neighbours); returns the assignment or None if not perfect."""
    match_r = [-1] * nright

    def aug(i, seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if match_r[j] < 0 or aug(match_r[j], seen):
                match_r[j] = i
                return True
        return False
    for i in range(len(adj)):
        if not aug(i, set()):
            return None
    return {match_r[j]: j for j in range(nright) if match_r[j] >= 0}


def bound_H(r, c):
    """H = r (r - 1) / 12 + r c / 24: every lowest weight is <= H (Corollary ex-slots)."""
    return F(r * (r - 1), 12) + F(r) * F(c) / 24


def candidates_h(s, H, vacuum):
    """The values s + k in [0, H] (> 0 unless vacuum) with k an integer."""
    s = F(s) % 1
    out = []
    h = s
    while h <= H:
        if h > 0 or (vacuum and h == 0):
            out.append(h)
        h += 1
    return out


def match(datum, sl, c, p):
    """Corollary ex-slots for one datum ({"rank", "spins", ...}; object 0 the vacuum): an assignment {object: slot index} or None.
    The slot list: [(key, d, R)] expanded into d slots each."""
    r = sum(d for _, d, _ in sl)
    if datum["rank"] > r:
        return None
    H = bound_H(r, c)
    flat = [(k, set(R)) for k, d, R in sl for _ in range(d)]
    adj = []
    for i, s in enumerate(datum["spins"]):
        res = {residue(h, p) for h in candidates_h(s, H, i == 0)}
        adj.append([j for j, (_, R) in enumerate(flat) if res & R])
    a = _bipartite(adj, len(flat))
    return None if a is None else {i: flat[j][0] for i, j in a.items()}


def lookup(sl, c, p, data):
    """Every datum of `data` that admits an assignment: [{"atlas_id", "rank", "c", "c_matches_mod_8", "assignment"}]."""
    out = []
    for d in data:
        a = match(d, sl, c, p)
        if a is not None:
            out.append({"atlas_id": d["atlas_id"], "rank": d["rank"], "c": d["c"],
                        "c_matches_mod_8": (F(d["c"]) - F(c)) % 8 == 0, "assignment": {str(i): k for i, k in sorted(a.items())}})
    return out


def lowest_weights(datum, sl, c, p):
    """For each simple object other than the vacuum (whose module is U, of lowest weight 0) the values s_i + k in (0, H] whose residue
    is an eigenvalue at some slot."""
    r = sum(d for _, d, _ in sl)
    H = bound_H(r, c)
    allR = set().union(*[set(R) for _, _, R in sl]) if sl else set()
    return [["0"] if i == 0 else [str(h) for h in candidates_h(s, H, False) if residue(h, p) in allR]
            for i, s in enumerate(datum["spins"])]
