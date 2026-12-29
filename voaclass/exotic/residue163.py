"""
Proposition ex163-cert: the commutant residue test for No. 163 with U = D4,1 (x) V_{sqrt12 Z} and the simple current
J = (8_v; 6) of weight two in V, on the seven vectors X_0 + m X_1 (0 <= m <= 6) of Step 6.

J lies in V with the vacuum of the commutant C, so V contains the simple-current extension U^e = U + U.J and decomposes under
U^e (x) C: V = sum_b L^e(b) (x) C_b over the U^e-modules, i.e. the U-modules local to J, identified along the J-orbits (J acts
without fixed points: k -> k + 6 on Z_12).  S(U^e)_{ab} = 2 S(U)_{ab} on orbit representatives; the character of L^e(b) is
ch L(b) + ch L(J b).  With this U^e the test is that of voaclass.residue (spaces.Equations, spaces.Functions, principal.admissible,
principal.judge), whose generic code takes U as an object with labels, h, c, conj, vacuum, S(prec) and series(a, n):

  (R) the residue equations from the weight-2 forms of the dual representation (their number certified by the dimension
      formula, coefficients recognized as rationals, duality with the weight-0 functions checked);
  (B) the bounds of the first three levels of the vector;  (P), (T) the continuation of each principal part, integral and
      non-negative, and its reassembled rows compared with the vector.

    run(levels=10) -> {"n_forms", "by_m": {m: {"solutions", "survivors"}}, "principal_parts": [...]}
"""
import functools
from fractions import Fraction

from .. import data
from ..residue import blocks, principal, representation, spaces

ATLAS = "B08-00283"


class LatticeBlock:
    """V_{sqrt(M) Z} (M even): modules k in Z_M with lowest weight k^2 / 2M (|k| <= M/2), S_kk' = e(-k k'/M)/sqrt(M)."""

    def __init__(self, M):
        self.M = M
        self.labels = [(k,) for k in range(M)]
        self.rep = [k if k <= M // 2 else k - M for k in range(M)]
        self.h = [Fraction(r * r, 2 * M) for r in self.rep]
        self.c = Fraction(1)
        self.conj = [(-k) % M for k in range(M)]
        self.vacuum = 0

    def S(self, prec):
        from flint import acb, arb, fmpq
        with blocks.working_precision(prec + 32):
            rt = arb(self.M).sqrt()
            return [[acb.exp_pi_i(acb(fmpq((-2 * a * b) % (2 * self.M), self.M))) / rt for b in range(self.M)]
                    for a in range(self.M)]

    def series(self, a, n):
        """theta_{k + M Z}(q) / eta: coefficients of q^(h_k - 1/24 + m), m < n."""
        r = self.rep[a]
        th = [0] * n
        t = 0
        while True:
            hit = False
            for x in {r + self.M * t, r - self.M * t}:
                e = Fraction(x * x, 2 * self.M) - self.h[a]
                if e.denominator != 1:
                    raise ArithmeticError("theta exponents")
                if e < n:
                    th[int(e)] += 1
                    hit = True
            if not hit and t > 0:
                break
            t += 1
        p = [1] + [0] * (n - 1)
        for k in range(1, n):
            for m in range(k, n):
                p[m] += p[m - k]
        return [sum(th[i] * p[m - i] for i in range(m + 1)) for m in range(n)]


class Extension:
    """The simple-current extension of the product of two blocks by J = (label j1 of the first, label j2 of the second)."""

    def __init__(self, B1, B2, j1, j2):
        import itertools
        self.B1, self.B2 = B1, B2
        pairs = list(itertools.product(range(len(B1.labels)), range(len(B2.labels))))
        self.pairs = pairs
        N1 = _fusion_by_current(B1, j1)
        hp = {(x, k): B1.h[x] + B2.h[k] for x, k in pairs}
        J = lambda xk: (N1[xk[0]], (xk[1] + j2) % len(B2.labels))       # noqa: E731
        hJ = hp[(j1, 0)] - B2.h[0] + B2.h[j2]
        self.J = J
        local = [xk for xk in pairs if (hJ + hp[xk] - hp[J(xk)]).denominator == 1]
        reps, seen = [], set()
        for xk in local:
            if xk in seen:
                continue
            o = J(xk)
            if o == xk:
                raise NotImplementedError("a fixed point of the current")
            seen |= {xk, o}
            reps.append(xk if hp[xk] <= hp[o] else o)
        self.reps = reps
        self.labels = [(B1.labels[x], B2.labels[k]) for x, k in reps]
        self.h = [min(hp[xk], hp[J(xk)]) for xk in reps]
        self.c = B1.c + B2.c
        pos = {}
        for a, xk in enumerate(reps):
            pos[xk] = pos[J(xk)] = a
        self.conj = [pos[(B1.conj[x], B2.conj[k])] for x, k in reps]
        self.vacuum = pos[(B1.vacuum, B2.vacuum)]
        self.local_count, self.hJ = len(local), hJ

    def S(self, prec):
        S1, S2 = self.B1.S(prec), self.B2.S(prec)
        with blocks.working_precision(prec + 32):
            return [[2 * S1[x][y] * S2[k][l] for (y, l) in self.reps] for (x, k) in self.reps]

    def series(self, a, n):
        out = [0] * n
        x, k = self.reps[a]
        for (y, l) in ((x, k), self.J((x, k))):
            shift = self.B1.h[y] + self.B2.h[l] - self.h[a]
            if shift.denominator != 1:
                raise ArithmeticError("the orbit is not of one weight modulo 1")
            s1, s2 = self.B1.series(y, n), self.B2.series(l, n)
            prod = [sum(s1[u] * s2[v - u] for u in range(v + 1)) for v in range(n)]
            for m in range(n - int(shift)):
                out[m + int(shift)] += prod[m]
        return out


def _fusion_by_current(B, j):
    """The action of the simple current j of D4,1 on its labels (the Z2 x Z2 fusion: the vector exchanges 0 <-> v and s <-> c)."""
    labs = B.labels
    out = []
    for lab in labs:
        if lab == labs[B.vacuum]:
            out.append(j)
        elif labs.index(lab) == j:
            out.append(B.vacuum)
        else:
            others = [i for i in range(len(labs)) if i not in (B.vacuum, j, labs.index(lab))]
            out.append(others[0])
    return out


class Rep(representation.CommutantRep):
    """rho_V (x) conj(rho_{U^e}) (the constructor of CommutantRep, with U^e in place of a product of affine blocks)."""

    def __init__(self, U, c=8):
        self.atlas_id, self.c = ATLAS, Fraction(c)
        self.datum = data.datum(ATLAS)
        self.U = U
        self.cp = self.c - U.c
        self.hV = [Fraction(x) for x in self.datum["spins"]]
        self.conjV = data.conjugation(self.datum)
        P, nU = self.datum["rank"], len(U.labels)
        self.comps = [(i, a) for i in range(P) for a in range(nU)]
        self.index = {ca: k for k, ca in enumerate(self.comps)}
        self.conj = [self.index[(self.conjV[i], U.conj[a])] for (i, a) in self.comps]
        cls, self.row_of = {}, []
        for k in range(len(self.comps)):
            self.row_of.append(cls.setdefault(min(k, self.conj[k]), len(cls)))
        self.R = len(cls)
        self.rep = [self.row_of.index(r) for r in range(self.R)]
        self.size = [self.row_of.count(r) for r in range(self.R)]
        self.w = [(self.hV[i] - U.h[a]) % 1 for (i, a) in self.comps]
        self.exps = [x - self.cp / 24 for x in self.w]
        self.polar = [r for r in range(self.R) if self.exps[self.rep[r]] <= 0]
        self.vac = self.row_of[self.index[(0, U.vacuum)]]
        self.integral = [r for r in self.polar if r != self.vac and self.w[self.rep[r]] == 0]
        self._S = {}


@functools.lru_cache(maxsize=None)
def extended_u():
    D4 = blocks.block("D4,1")
    L12 = LatticeBlock(12)
    jv = next(i for i, lab in enumerate(D4.labels) if D4.h[i] == Fraction(1, 2) and lab[0] == 1)   # 8_v: Dynkin label (1,0,0,0)
    return Extension(D4, L12, jv, 6)


def run(rows_by_m, levels=10):
    """rows_by_m: {m: rows of X_0 + m X_1 (per object of the datum, coefficients from the lower bounds of Step 6), at least
    `levels` each}; lower bounds h of Step 6 in `h`.  Returns the record of the test."""
    U = extended_u()
    rep = Rep(U)
    eqs = spaces.Equations(rep)
    fun = spaces.Functions(rep, eqs, levels)
    out = {"U_e": {"modules": len(U.labels), "local_U_modules": U.local_count, "h_J": str(U.hJ), "c_prime": str(rep.cp),
                   "relations_defect": rep.check_relations(128)},
           "n_forms": eqs.n_forms, "dimension_formula": eqs.dim_formula, "rank_equations": eqs.rank,
           "max_denominator": eqs.max_denominator, "recognition_deviation": eqs.deviation, "dim_functions": fun.dim,
           "duality_defect": fun.duality_defect, "polar_rows": len(rep.polar), "by_m": {}, "principal_parts": []}
    parts = []
    for m, (h, rows) in sorted(rows_by_m.items()):
        cand = {"atlas_id": ATLAS, "c": "8", "rank": len(rows), "h": [str(x) for x in h], "characters": rows, "index": None}
        adm = principal.admissible(rep, eqs, cand)
        sols = adm["solutions"]
        out["by_m"][str(m)] = {"solutions": [{str(r): v for r, v in s.items()} for s in sols],
                               "upper_bounds": {str(r): v for r, v in adm["upper_bounds"].items()}}
        for s in sols:
            if s not in parts:
                parts.append(s)
    for s in parts:
        res = {"principal_part": {str(r): v for r, v in s.items()}, "reproduces": {}}
        for m, (h, rows) in sorted(rows_by_m.items()):
            cand = {"atlas_id": ATLAS, "c": "8", "rank": len(rows), "h": [str(x) for x in h], "characters": rows, "index": None}
            j = principal.judge(rep, fun, cand, s)
            res.update({"integral": j.get("integral"), "non_negative": j.get("non_negative"), "exists": j.get("exists", True),
                        "vacuum": j.get("vacuum")})
            res["reproduces"][str(m)] = bool(j.get("rows_reproduced"))
        out["principal_parts"].append(res)
    for m in out["by_m"]:
        sols = [s for s in parts if {str(r): v for r, v in s.items()} in out["by_m"][m]["solutions"]]
        out["by_m"][m]["surviving"] = sum(1 for s, pp in zip(parts, out["principal_parts"])
                                          if s in sols and pp["integral"] and pp["non_negative"] and pp["reproduces"][m])
    return out


def plane_certificate(levels=10, N=20, prec=256):
    """The plane of Step 6 in ball arithmetic: the weight-0 functions for the datum at c = 8 with the lower bounds of Step 6
    (exponents h_i - 1/3) have dimension <= 2, with the free coefficients the constant terms of the rows of the vacuum and of
    j1 (voaclass.vvmf.certify).  Returns (record, rows_by_m): for 0 <= m <= 6 the F with free values 1 and m is enclosed, and
    its rows (through `levels`, convention of principal.candidate_rows) are the unique integers in the balls (radius < 1/2):
    the coefficients of a character vector are integers, so if X_0 + m X_1 is one, these are its rows.  For m = 3 every stored
    coefficient of No. 163 (16 per character) is checked to be the only integer in its ball ("m3_is_No_163")."""
    from ..vvmf import api, certify
    from . import glued, vvspace
    d = data.datum(ATLAS)
    row_of, reps = api.reduced_rows(d)
    h = glued.lowest_weight_bounds(ATLAS, {5: 1})
    j1, j2 = [i for i, s in enumerate(d["spins"]) if Fraction(s) == Fraction(1, 3)]
    exps = [x - Fraction(1, 3) for x in h]
    free = [(row_of[0], 0), (row_of[j1], 0)]
    res = certify.dimension_bound(data.modular_S(d, prec), exps, row_of, 2, free=free, N=N, prec=prec)
    low = certify.dimension_bound(data.modular_S(d, prec), exps, row_of, 1, free=free[:1], N=N, prec=prec)
    rec = {"h": [str(x) for x in h], "j1_j2": [j1, j2], "certificate": {k: v for k, v in certify.public(res).items()
                                                                       if k in ("certified", "d", "free", "N", "J", "prec",
                                                                                "inv_norm", "kappa_log10", "seconds")},
           "smaller_bound_fails": not low["certified"]}
    if not res["certified"]:
        raise ArithmeticError("the plane is not certified")
    rows_by_m, radius = {}, 0.0
    for m in range(7):
        enc = certify.enclose(res, {free[0]: 1, free[1]: m})
        rows = []
        for i in range(d["rank"]):
            shift = int(h[i])
            row = [0] * shift
            for n in range(levels - shift):
                z = enc[(row_of[i], n)]
                radius = max(radius, float(z.real.rad()), float(z.imag.rad()))
                u = z.real.unique_fmpz() if z.real.rad() < 0.5 and z.imag.contains(0) else None
                if u is None:
                    raise ArithmeticError(f"m = {m}: the ball of row {i}, level {n} does not determine an integer")
                row.append(int(u))
            rows.append(row)
        rows_by_m[m] = rows
    rec["max_radius"] = radius
    # X_0 + 3 X_1 = No. 163: every stored coefficient is the only integer in its ball; X_1 = v exactly
    cand = data.candidate(163)
    enc3 = certify.enclose(res, {free[0]: 1, free[1]: 3})
    ok, count, rad3 = True, 0, 0.0
    for i in range(d["rank"]):
        shift = vvspace.row_shift(cand["h"][i], h[i])          # a fractional or negative shift: the row is not in the space
        if shift is None:
            ok = False
            continue
        ch = [0] * shift + [int(x) for x in cand["characters"][i]]
        ok = ok and len(ch) <= N
        for n in range(min(len(ch), N)):
            z = enc3[(row_of[i], n)]
            rad3 = max(rad3, float(z.real.rad()), float(z.imag.rad()))
            ok = ok and certify.integer_in(z, ch[n])
            count += n >= shift
    rec["m3_is_No_163"] = ok and count == sum(len(x) for x in cand["characters"])
    rec["m3_stored_coefficients"], rec["m3_max_radius"] = count, rad3
    rec["differences_are_v"] = all(rows_by_m[m][i][n] - rows_by_m[0][i][n] == (m if (i, n) == (j1, 0) else -m if (i, n) == (j2, 0) else 0)
                                   for m in range(7) for i in range(d["rank"]) for n in range(levels))
    rec["constants_j1_j2"] = {str(m): [rows_by_m[m][j1][0], rows_by_m[m][j2][0]] for m in range(7)}
    return rec, rows_by_m


def run_certified(levels=10, N_forms=12, N_functions=12, prec=256):
    """Proposition ex163-cert in ball arithmetic (voaclass.residue.certified): the plane enclosed (plane_certificate), the
    residue equations from the certified basis of the 5 weight-2 forms, the certified superset of the principal parts allowed by
    (R) and (B), and for each of them the enclosure of its continuation, integrality, signs and the reassembled rows."""
    import time
    from ..residue import certified
    t0 = time.time()
    plane, rows_by_m = plane_certificate(levels=levels, prec=prec)
    U = extended_u()
    rep = Rep(U)
    eqs = certified.equation_balls(rep, N=N_forms, prec=prec)
    out = {"plane": plane, "rows": {str(m): r for m, r in rows_by_m.items()}, "n_forms": eqs["n_forms"],
           "forms": {k: v for k, v in eqs.items() if k != "matrix"}}
    if not eqs["certified"]:
        out["certified"] = False
        return out
    kc = certified.functions_certificate(rep, eqs, N=N_functions, prec=prec)
    out["functions"] = certified._public(kc)
    if not kc["certified"]:
        out["certified"] = False
        return out
    out["by_m"], parts = {}, []
    for m in range(7):
        res = certified.test(rep, eqs, kc, rows_by_m[m], levels=levels)
        out["by_m"][str(m)] = res
        for s in res["survivors"]:
            if s["principal_part"] not in parts:
                parts.append(s["principal_part"])
    out["principal_parts"] = parts
    out["passing"] = {m: sum(1 for s in r["survivors"] if not s["excluded"]) for m, r in out["by_m"].items()}
    out["excluded_m"] = [int(m) for m, r in out["by_m"].items() if r["excluded"]]
    out["certified"] = True
    out["seconds"] = round(time.time() - t0, 1)
    return out
