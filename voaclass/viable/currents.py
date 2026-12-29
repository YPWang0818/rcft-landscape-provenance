"""The tests from the currents (stage B; doc/stage-b-viable.md): is there ONE reductive Lie algebra for V_1 that passes them all?

V is a unitary, strongly rational VOA on the datum, chi its character vector, d = n_1 = dim V_1.  V_1 = (+)_j g_j (+) u(1)^A
with g_j simple of positive integer level k_j (Dong-Mason), c_g = sum k_j dim g_j / (k_j + h_j).  An *ideal* below is a
simple ideal with its level (levels > LEVEL_MAX form one class "open" whose Sugawara central charge is only known to lie in
[c(LEVEL_MAX + 1), min(dim, c)]) or the centre u(1)^A (charge A, never acting trivially).  A *sum* is a sub-multiset of the
ideals of an algebra.  Rows are on the grid of stage A: row r is q^{h_r - c/24} sum_n a_{r,n} q^n, h_r in [0, 1); the lowest
level n0 of a row r != 0 is its first non-zero coefficient.  Conditions (cells n <= LEVELS):

  room    (2.77) a_{r,n0+1} >= a_{r,n0} max(0, d - a_{r,n0}^2 + 1) for r != 0 (the simple factors acting faithfully on the
          lowest space have total dimension <= a^2 - 1; the other currents J give independent states J_{-1} w).
  (1) coset   c' = c - c_g - A is 0, 1 - 6/(m(m+1)) (m >= 3) or >= 1 (Friedan-Qiu-Shenker).
  (2) vacuum  a_{0,n} >= [q^n] ch L_g(k) / phi^A * ch L(c', 0)  (the three commuting simple VOAs generate their tensor
          product); an open class contributes its universal vacuum module and removes the Virasoro factor.
  (3) lowest states  the lowest space of every row is a g-module: a sum of products of integrable L(lambda_j) at level k_j
          with sum h(lambda_j) <= h_r + n0 and leftover x = h_r + n0 - sum h(lambda_j) allowed: x = 0 if c' = A = 0, x in
          the Kac table of M(m) if c' is minimal and A = 0, else x >= 0; the dimensions add up to a_{r,n0}.  An ideal acts
          *trivially* on a row when no non-trivial integrable module of dimension <= a_{r,n0} and weight <= h_r + n0 exists.
  (4) first descendants  for the ideals acting trivially on a row, of total dimension D: a_{r,n0+1} >= a_{r,n0} (D + 1).
  (5) weight two  for every sum s (charge c_s, dimension D, rows T on which it acts trivially): T^s = the trace of the
          zero-mode part sum_a J^a_0 J^a_0 / 2(k + h) of its Sugawara L_0 (J^a_0^2 / 2 for the centre) satisfies
              T^s - (c_s/24) E_2 chi in M_2                (Zhu's recursion, J[-1]J = J_{-1}J - (k/12) 1)
              0 <= T^s_{r,n} <= (h_r + n) a_{r,n} - c_s sum_{m>=1} sigma_1(m) a_{r,n-m}
              T^s_{0,0} = 0,  T^s_{0,1} = D - c_s,  and for r in T:  T^s_{r,n0} = 0,  T^s_{r,n0+1} >= a_{r,n0} (D - c_s).
          A linear program in the coordinates of M_2 (and c_s for an open class); an infeasible one is proved by an exact
          rational Farkas vector (voaclass.moments.lp).  An unproved infeasibility counts as feasible.
  (6) integer index for every simple ideal with k <= 60 (voaclass.viable.index).

The vector is excluded when no algebra of dimension d passes (d = 0: only the Virasoro vacuum bound, c' = c).  The record of
an exclusion lists every ideal with the condition it fails on its own, and every algebra built from the others with the
condition it fails; `check` re-derives the verdict and verifies every Farkas vector in exact arithmetic.
"""
import itertools
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache

from ..moments.lp import exact_lp, verify_farkas
from ..moments.series import inv_phi_power, minimal_characters, minimal_series_index, minimal_weight, mul, partitions
from ..stage_a.weightone import unitary_virasoro
from . import index as idx
from . import lie

LEVELS = 8
LEVEL_MAX = 60
DIM_MAX = 3000
TOP_COMBOS = 10 ** 5
MAX_ALGEBRAS = 200000


# ---------------------------------------------------------------------------------------------------------------------
# the vector
# ---------------------------------------------------------------------------------------------------------------------

class Vector:
    """c, h (grid), rows (grid, ints, >= LEVELS + 2 coefficients), basis of M_2 (grid, >= LEVELS + 1 coefficients)."""

    def __init__(self, c, h, rows, basis):
        self.c = F(c)
        self.h = [F(x) for x in h]
        self.rows = [[int(x) for x in r] for r in rows]
        self.basis = [[[F(x) for x in row] for row in B] for B in basis]
        self.d = self.rows[0][1]
        self.N = LEVELS
        self.e = idx.e2chi(self.rows, LEVELS)
        self.s = idx.sigma_sums(self.rows, LEVELS)
        self.low = []                                   # (row, n0, a, next) for r != 0
        for r in range(1, len(self.rows)):
            n0 = next((n for n in range(LEVELS + 1) if self.rows[r][n]), None)
            if n0 is not None:
                self.low.append((r, n0, self.rows[r][n0], self.rows[r][n0 + 1]))
        self._lp = {}
        self.solve_lp = True

    def ranges(self):
        """The proved charge ranges of every system solved, for the record (JSON)."""
        out = []
        for (D, T), r in sorted(self._lp.items(), key=lambda t: (t[0][0], sorted(t[0][1]))):
            e = {"D": D, "trivial": sorted(T)}
            if "empty" in r:
                e["empty"] = r["empty"]
            else:
                e.update({"lo": str(r["lo"]), "hi": str(r["hi"]), "cert_lo": r["cert_lo"], "cert_hi": r["cert_hi"]})
            out.append(e)
        return out

    def preload(self, entries):
        """Use stored ranges (each verified exactly first; a failure raises) and solve no linear program."""
        for e in entries:
            if not verify_range(self, e):
                raise ArithmeticError(f"a stored certificate of condition (5) does not verify: D = {e['D']}")
            key = (e["D"], frozenset(e["trivial"]))
            if "empty" in e:
                self._lp[key] = {"empty": e["empty"]}
            else:
                self._lp[key] = {"lo": F(e["lo"]) if e["cert_lo"] else F(0), "hi": F(e["hi"]) if e["cert_hi"] else self.c,
                                 "cert_lo": e["cert_lo"], "cert_hi": e["cert_hi"]}
        self.solve_lp = False

    def as_dict(self):
        return {"rows": self.rows, "h": self.h, "basis": self.basis}

    # ---- the linear program of condition (5) --------------------------------------------------------------------------
    def lp_system(self, D, T):
        """(A, b, Aeq, beq, tags, etags) in the unknowns (alpha_1..alpha_m, c_s), with 0 <= c_s <= c."""
        m = len(self.basis)
        A, b, Aeq, beq, tags, etags = [], [], [], [], [], []
        lowmap = {r: (n0, a) for r, n0, a, _ in self.low}
        for r, row in enumerate(self.rows):
            for n in range(LEVELS + 1):
                Bc = [B[r][n] for B in self.basis]
                ec = F(self.e[r][n], 24)
                a = row[n]
                # T^s_{r,n} = ec c_s + Bc . alpha
                if r == 0 and n in (0, 1):
                    Aeq.append(Bc + [ec + (1 if n == 1 else 0)])
                    beq.append(F(0) if n == 0 else F(D))
                    etags.append(("vac", r, n))
                    continue
                if r in T and n == lowmap[r][0]:
                    Aeq.append(Bc + [ec])
                    beq.append(F(0))
                    etags.append(("trivial", r, n))
                    continue
                A.append([-x for x in Bc] + [-ec]); b.append(F(0)); tags.append(("lo", r, n))
                A.append(Bc + [ec + self.s[r][n]]); b.append((self.h[r] + n) * a); tags.append(("up", r, n))
                if r in T and n == lowmap[r][0] + 1:
                    a0 = lowmap[r][1]
                    A.append([-x for x in Bc] + [-ec - a0]); b.append(F(-a0 * D)); tags.append(("next", r, n))
        A.append([F(0)] * m + [F(1)]); b.append(self.c); tags.append(("charge", "hi"))
        A.append([F(0)] * m + [F(-1)]); b.append(F(0)); tags.append(("charge", "lo"))
        return A, b, Aeq, beq, tags, etags

    def charge_range(self, D, T):
        """The charges c_s for which the system of (5) for a sum of dimension D acting trivially on the rows T is not proved
        infeasible: {"empty": cert} or {"lo": L, "hi": U, "cert_lo", "cert_hi"} (L, U proved; 0, c when unproved)."""
        key = (D, frozenset(T))
        if key in self._lp:
            return self._lp[key]
        if not self.solve_lp:                           # checking: an unknown system constrains nothing
            return {"lo": F(0), "hi": self.c, "cert_lo": None, "cert_hi": None}
        A, b, Aeq, beq, tags, etags = self.lp_system(D, T)
        m = len(self.basis)
        tag = lambda y, z: {"y": [[list(tags[i]), str(v)] for i, v in sorted(y.items())],
                            "z": [[list(etags[e]), str(v)] for e, v in sorted(z.items())]}
        out = {"lo": F(0), "hi": self.c, "cert_lo": None, "cert_hi": None}
        for side, cost in (("lo", [F(0)] * m + [F(1)]), ("hi", [F(0)] * m + [F(-1)])):
            r = exact_lp(cost, A, b, Aeq, beq)
            if r["status"] == "infeasible":
                out = {"empty": tag(*r["certificate"]) if r["certificate"] else {"equations": "inconsistent"}}
                break
            if r["status"] == "bounded" and r["lower"] is not None:
                bound = r["lower"] if side == "lo" else -r["lower"]
                out[side] = bound
                out["cert_" + side] = tag(*r["certificate"])
            else:
                self.unproved = getattr(self, "unproved", 0) + 1
        self._lp[key] = out
        return out

    def weight_two(self, clo, chi, D, T):
        """None (not proved infeasible), or the certificate that no charge in [clo, chi] is possible:
        {"D", "trivial", "kind": "empty" | "lo" | "hi", "bound", "y", "z"}."""
        r = self.charge_range(D, T)
        base = {"D": D, "trivial": sorted(T)}
        if "empty" in r:
            return {**base, "kind": "empty", **r["empty"]}
        if chi < r["lo"] and r["cert_lo"] is not None:
            return {**base, "kind": "lo", "bound": str(r["lo"]), **r["cert_lo"]}
        if clo > r["hi"] and r["cert_hi"] is not None:
            return {**base, "kind": "hi", "bound": str(r["hi"]), **r["cert_hi"]}
        return None


def verify_weight_two(vec, clo, chi, cert):
    """Exact check of a stored certificate of condition (5) against the charges [clo, chi]."""
    from ..moments.lp import solve_affine, verify_dual
    D, T = cert["D"], frozenset(cert["trivial"])
    A, b, Aeq, beq, tags, etags = vec.lp_system(D, T)
    m = len(vec.basis)
    if cert.get("equations") == "inconsistent":
        return solve_affine(list(zip(Aeq, beq)), m + 1) is None
    ti = {tuple(t): i for i, t in enumerate(tags)}
    te = {tuple(t): i for i, t in enumerate(etags)}
    try:
        y = {ti[tuple(t)]: F(v) for t, v in cert["y"]}
        z = {te[tuple(t)]: F(v) for t, v in cert["z"]}
    except KeyError:
        return False
    if cert["kind"] == "empty":
        return verify_farkas(A, b, y, Aeq, beq, z)
    sign = 1 if cert["kind"] == "lo" else -1
    if not verify_dual(A, Aeq, y, z, [F(0)] * m + [F(-sign)]):
        return False
    val = -(sum(v * b[i] for i, v in y.items()) + sum(v * beq[e] for e, v in z.items()))
    bound = val if sign == 1 else -val
    if bound != F(cert["bound"]):
        return False
    return F(chi) < bound if sign == 1 else F(clo) > bound


def verify_range(vec, e):
    """Exact check of a stored range entry: the Farkas vector of an empty system, or the dual vectors of the bounds."""
    from ..moments.lp import solve_affine, verify_dual
    D, T = e["D"], frozenset(e["trivial"])
    A, b, Aeq, beq, tags, etags = vec.lp_system(D, T)
    m = len(vec.basis)
    ti = {tuple(t): i for i, t in enumerate(tags)}
    te = {tuple(t): i for i, t in enumerate(etags)}

    def parse(cert):
        return ({ti[tuple(t)]: F(v) for t, v in cert["y"]}, {te[tuple(t)]: F(v) for t, v in cert["z"]})
    try:
        if "empty" in e:
            if e["empty"].get("equations") == "inconsistent":
                return solve_affine(list(zip(Aeq, beq)), m + 1) is None
            y, z = parse(e["empty"])
            return verify_farkas(A, b, y, Aeq, beq, z)
        for side, sign in (("lo", 1), ("hi", -1)):
            cert = e["cert_" + side]
            if cert is None:
                continue
            y, z = parse(cert)
            if not verify_dual(A, Aeq, y, z, [F(0)] * m + [F(-sign)]):
                return False
            val = -(sum(v * b[i] for i, v in y.items()) + sum(v * beq[q] for q, v in z.items()))
            if (val if sign == 1 else -val) != F(e[side]):
                return False
        return True
    except KeyError:
        return False


# ---------------------------------------------------------------------------------------------------------------------
# ideals
# ---------------------------------------------------------------------------------------------------------------------

class Ideal:
    """A simple ideal (name, level k; k None = the open class) or the centre (name "u1", k = A)."""

    def __init__(self, vec, name, k):
        self.name, self.k = name, k
        if name == "u1":
            self.dim, self.h = k, 0
            self.clo = self.chi = F(k)
            self.trivial = frozenset()
            self.null = 0
            return
        self.dim, self.h = lie.info(name)
        if k is None:
            self.clo = lie.c_sug(self.dim, self.h, LEVEL_MAX + 1)
            self.chi = min(F(self.dim), vec.c)
        else:
            self.clo = self.chi = lie.c_sug(self.dim, self.h, k)
        self.null = lie.null_dim(name) if k == 1 else 0
        triv = []
        for r, n0, a, _ in vec.low:
            w = vec.h[r] + n0
            if not any(self.fits(p, w) for p in lie.irreps(name, min(a, DIM_MAX))) and a <= DIM_MAX:
                triv.append(r)
            elif a > DIM_MAX and not lie.irreps(name, 1):
                triv.append(r)
        self.trivial = frozenset(triv)

    def fits(self, p, w):
        """Can L(lambda) be integrable at this level with conformal weight <= w?"""
        if self.k is None:
            return True
        return p.level <= self.k and lie.weight(p, self.h, self.k) <= w

    @property
    def label(self):
        if self.name == "u1":
            return f"u(1)^{self.k}"
        return f"{self.name},{self.k if self.k is not None else f'>{LEVEL_MAX}'}"


def unitary_interval(lo, hi):
    """Does [lo, hi] contain 0, a minimal-model central charge or a value >= 1?"""
    if hi < 0:
        return False
    if hi >= 1 or lo <= 0 <= hi:
        return True
    lo = max(lo, F(0))
    m = 3
    while True:
        v = 1 - F(6, m * (m + 1))
        if v > hi:
            return False
        if v >= lo:
            return True
        m += 1


def virasoro_vacuum(cp, N):
    """The vacuum character of L(c', 0) through q^N (c' unitary)."""
    if cp == 0:
        return [1] + [0] * N
    m = minimal_series_index(cp)
    if m is not None:
        return list(dict(minimal_characters(m, N))[F(0)])
    p = partitions(N)
    return [p[n] - (p[n - 1] if n >= 1 else 0) for n in range(N + 1)]


def _representable(t, coins):
    coins = sorted(set(c for c in coins if c > 0))
    if 1 in coins or t == 0:
        return True
    ok = bytearray(t + 1)
    ok[0] = 1
    for c in coins:
        for v in range(c, t + 1):
            if ok[v - c]:
                ok[v] = 1
    return bool(ok[t])


# ---------------------------------------------------------------------------------------------------------------------
# the test
# ---------------------------------------------------------------------------------------------------------------------

def room(vec):
    """(2.77): None or the failing row."""
    for r, n0, a, nxt in vec.low:
        if nxt < a * max(0, vec.d - a * a + 1):
            return {"row": r, "level": n0, "a": a, "next": nxt, "d": vec.d}
    return None


def single(vec, I):
    """The conditions on one ideal alone: None or (condition, data)."""
    for r, n0, a, nxt in vec.low:
        if r in I.trivial and nxt < a * (I.dim + 1):
            return ("first descendants", {"row": r, "a": a, "next": nxt, "dim": I.dim})
    cert = vec.weight_two(I.clo, I.chi, I.dim, I.trivial)
    if cert is not None:
        return ("weight two", {"sum": [I.label], "charge": [str(I.clo), str(I.chi)], "D": I.dim,
                               "trivial": sorted(I.trivial), "certificate": cert})
    return None


def accept(vec, ideals, index_cache):
    """None if the algebra passes (1)-(6), else (condition, data)."""
    c = vec.c
    clo = sum(I.clo for I in ideals)
    chi = sum(I.chi for I in ideals)
    A = sum(I.k for I in ideals if I.name == "u1")
    simple = [I for I in ideals if I.name != "u1"]
    open_ = any(I.k is None for I in simple)
    # (1)
    if open_:
        if not unitary_interval(c - chi, c - clo):
            return ("coset", {"interval": [str(c - chi), str(c - clo)]})
        cp = None
    else:
        cp = c - clo
        if not unitary_virasoro(cp):
            return ("coset", {"c'": str(cp)})
    # (2)
    N = LEVELS
    ser = [1] + [0] * N
    for I in simple:
        ser = mul(ser, list(lie.vacuum(I.name, I.k, N)), N)
    if A:
        ser = mul(ser, inv_phi_power(A, N), N)
    if cp is not None:
        ser = mul(ser, virasoro_vacuum(cp, N), N)
    for n in range(N + 1):
        if vec.rows[0][n] < ser[n]:
            return ("vacuum", {"level": n, "a": vec.rows[0][n], "bound": int(ser[n])})
    # (4)
    for r, n0, a, nxt in vec.low:
        D = sum(I.dim for I in simple if r in I.trivial)
        if D and nxt < a * (D + 1):
            return ("first descendants", {"row": r, "a": a, "next": nxt, "D": D})
    # (3)
    if not open_ and A == 0 and cp < 1:
        m = minimal_series_index(cp) if cp > 0 else None
        if m is not None:
            kac = {minimal_weight(m, rr, ss) for rr in range(1, m) for ss in range(1, m + 1)}
        for r, n0, a, _ in vec.low:
            if a > DIM_MAX:
                continue
            w = vec.h[r] + n0
            allowed = (lambda x: x == 0) if cp == 0 else (lambda x: x in kac)
            per = [[(1, F(0))] + [(p.dim, lie.weight(p, I.h, I.k)) for p in lie.irreps(I.name, a) if I.fits(p, w)]
                   for I in simple]
            dims = set()
            count = 0
            too_many = False
            for combo in itertools.product(*per):
                count += 1
                if count > TOP_COMBOS:
                    too_many = True
                    break
                dd, hh = 1, F(0)
                for x, y in combo:
                    dd *= x
                    hh += y
                if dd <= a and hh <= w and allowed(w - hh):
                    dims.add(dd)
            if too_many:
                continue
            if not _representable(a, dims):
                return ("lowest states", {"row": r, "a": a, "weight": str(w), "dims": sorted(dims)})
    # (5): every sum
    groups = Counter(ideals)
    keys = list(groups)
    for mult in itertools.product(*(range(groups[k] + 1) for k in keys)):
        if not any(mult):
            continue
        sel = [k for k, x in zip(keys, mult) for _ in range(x)]
        slo = sum(I.clo for I in sel)
        shi = min(sum(I.chi for I in sel), c)
        D = sum(I.dim for I in sel)
        T = frozenset.intersection(*[I.trivial for I in sel])
        cert = vec.weight_two(slo, shi, D, T)
        if cert is not None:
            return ("weight two", {"sum": [I.label for I in sel], "charge": [str(slo), str(shi)], "D": D,
                                   "trivial": sorted(T), "certificate": cert})
    # (6)
    for I in simple:
        if I.k is None:
            continue
        key = (I.name, I.k)
        if key not in index_cache:
            index_cache[key] = idx.search(vec.as_dict(), I.name, I.k, LEVELS)
        status, nodes = index_cache[key]
        if status == "impossible":
            return ("integer index", {"ideal": I.label, "boxes": nodes})
    return None


def test(vec, record=True):
    """{"verdict": "candidate" | "excluded", "algebra" (a passing one), "reason", "certificate"}."""
    d, c = vec.d, vec.c
    rm = room(vec)
    if rm is not None:
        return {"verdict": "excluded", "reason": "room for the currents (2.77)", "certificate": {"room": rm}}
    if d == 0:
        ser = virasoro_vacuum(c, LEVELS) if unitary_virasoro(c) else None
        if ser is None:
            return {"verdict": "excluded", "reason": "coset", "certificate": {"c'": str(c)}}
        for n in range(LEVELS + 1):
            if vec.rows[0][n] < ser[n]:
                return {"verdict": "excluded", "reason": "vacuum", "certificate": {"level": n}}
        return {"verdict": "candidate", "algebra": "0"}
    # the ideals that pass alone
    pairs, rejected = [], []
    for name, dim, h in lie.TYPES(d):
        if lie.c_sug(dim, h, 1) > c:
            continue
        levels = [k for k in range(1, LEVEL_MAX + 1) if lie.c_sug(dim, h, k) <= c]
        if lie.c_sug(dim, h, LEVEL_MAX + 1) <= c:
            levels.append(None)
        for k in levels:
            I = Ideal(vec, name, k)
            why = single(vec, I)
            if why is None:
                pairs.append(I)
            else:
                rejected.append({"ideal": I.label, "condition": why[0], **why[1]})
    amax = 0
    for x in range(1, min(d, int(c)) + 1):
        I = Ideal(vec, "u1", x)
        if single(vec, I) is not None:
            rejected.append({"ideal": I.label, "condition": "weight two", **single(vec, I)[1]})
            break
        amax = x
    # all algebras of dimension d built from them
    pairs.sort(key=lambda I: (-I.dim, I.name, I.k if I.k is not None else 10 ** 6))
    index_cache, failed, found = {}, Counter(), []
    count = [0]

    def rec(j, chosen, left, charge):
        if found and not record:
            return
        if charge > c:
            return
        if left <= amax and charge + left <= c:
            alg = chosen + ([Ideal(vec, "u1", left)] if left else [])
            if alg:
                count[0] += 1
                why = accept(vec, alg, index_cache)
                if why is None:
                    found.append(alg)
                else:
                    failed[why[0]] += 1
        for i in range(j, len(pairs)):
            I = pairs[i]
            if I.dim > left:
                continue
            if chosen:
                sel = chosen + [I]
                T = frozenset.intersection(*[x.trivial for x in sel])
                cert = vec.weight_two(sum(x.clo for x in sel), min(sum(x.chi for x in sel), c), sum(x.dim for x in sel), T)
                if cert is not None:
                    failed["weight two (partial sum)"] += 1
                    continue
            rec(i, chosen + [I], left - I.dim, charge + I.clo)
    rec(0, [], d, F(0))
    out = {"ideals_passing": [I.label for I in pairs], "algebras_tested": count[0],
           "lp_unproved": getattr(vec, "unproved", 0)}
    if found:
        out.update({"verdict": "candidate", "algebra": " + ".join(I.label for I in found[0]),
                    "passing": [" + ".join(I.label for I in a) for a in found]})
        cuts = [k for k, v in index_cache.items() if v[0] == "cut"]
        if cuts:
            out["index_cut"] = [f"{n},{k}" for n, k in cuts]
        return out
    out.update({"verdict": "excluded", "reason": "no algebra passes the tests from the currents",
                "certificate": {"ideals_rejected": [{k: v for k, v in x.items() if k != "certificate"} for x in rejected],
                                "rejections": dict(sorted(failed.items())),
                                "index": {f"{n},{k}": list(v) for (n, k), v in sorted(index_cache.items())},
                                "lp": vec.ranges()}})
    return out


def check(vec, result):
    """Re-derive the verdict of `result` (a record of `test`) from its certificate: the stored ranges are verified exactly,
    no linear program is solved, the enumeration and the integer searches are run again.  True when the verdict agrees."""
    if result["verdict"] != "excluded":
        return test(vec, record=False)["verdict"] == "candidate"
    cert = result["certificate"]
    if "room" in cert:
        return room(vec) == cert["room"]
    vec.preload(cert.get("lp", []))
    return test(vec, record=True)["verdict"] == "excluded"
